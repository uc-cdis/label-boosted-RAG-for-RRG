"""Stage ``generate``: one generation per prompt, from a model served by vLLM.

Writes ``generations/<prompt path>/<model>.<sampling>/<set>/generations.jsonl.gz``, one
record per target study, in prompt order: study_id, set, report (null if the output cap
hit during thinking), reasoning, finish_reason, prompt/completion tokens,
reasoning_tokens (re-tokenized, approximate), start_s and latency_s (batch-dependent,
not a cost; the manifest's gpu_seconds_per_request is). ``server_metrics.prom``: vLLM's
metrics at job end, shared by the job's artifacts.

One server and one request queue serve every prompt artifact of the job, so a long
thinking tail is paid once. Built artifacts are skipped (no server if all are). No
resume: a failed job publishes nothing. Configs: models, sampling, containers, weights.

``--adapter``: a tune checkpoint (``adapters/<...>/<model>.<recipe>/checkpoints/<step>``):
a LoRA adapter for --model, served with the model, or full weights, served in its
place. An adapter of the vision tower or connector is merged into a node-local copy of
the model's weights and served as full weights (lora_merge: vLLM's tower LoRA fails at
startup); the config records ``served: merged``. Its generations go to
``<model>.<recipe>-step<step>.<sampling>`` instead of ``<model>.<sampling>``.

Prompts with an image (a record's ``image``, relative to the CXR root) need a model
entry with ``vision``. Generate prepares the image (8-bit as for the encoder, shorter
side to the entry's ``short_edge``, none = native) and sends it inline as a PNG, so
every model and dataset gets the same pixels whatever the model's own processor does.
"""

import asyncio
import base64
import gzip
import io
import json
import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI
from tokenizers import Tokenizer
from tqdm import tqdm

from labrag import artifacts, lora_merge, paths, serving, weights
from labrag.encoders.images import load_8bit, resize_short_edge
from labrag.prompts import IMAGE_PART

ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")  # what vLLM reads
CONCURRENCY = 256  # requests in flight; vLLM batches them
# A dropped connection (no response) is resent: it got no output, so the resend is the
# request's only one (as any request, batch-dependent: the server isn't batch-invariant).
# Timeouts aren't resent: the client's own max_retries stays 0.
CONNECTION_RETRIES = 3
REQUEST_TIMEOUT_S = 3 * 3600
# vLLM is served without authentication, but the OpenAI client requires some value.
NO_AUTH = "none"
IMAGE = {
    "pixels": "min-max to 8-bit grayscale",
    "resize": "shorter side to short_edge, bicubic, no crop; null = native",
    "sent_as": "PNG data URL",
}


def run(
    prompts: list[str],
    target_set: str,
    model: str,
    sampling: str,
    overwrite: bool = False,
    cxr_root: Path | None = None,
    adapter: str | None = None,
) -> list[Path]:
    cxr_root = cxr_root or paths.CXR_ROOT
    model_cfg = serving.load_config("models")[model]
    sampling_cfg = serving.load_config("sampling")[sampling]
    container = serving.load_config("containers")[model_cfg["container"]]
    tuned, merged = model, False
    if adapter:
        adapter = adapter.strip("/")
        tune_dir, step, recipe = parse_adapter(adapter, model)
        tuned = f"{model}.{recipe}-step{step}"
        checkpoint = tune_dir / "checkpoints" / str(step)
        if not checkpoint.is_dir():
            raise SystemExit(f"MISSING: {checkpoint}")
        lora_dir = (checkpoint / "adapter_config.json").is_file()
        merged = lora_dir and lora_merge.adapts_image_side(checkpoint)

    todo, built = [], []  # todo: (prompt relpath, output relpath, config)
    for rel in prompts:
        rel = rel.strip("/").removeprefix("prompts/")
        config = {
            "stage": "generate",
            "prompts": f"prompts/{rel}",
            "set": target_set,
            "model": {"name": model, **model_cfg},
            "container": {k: container[k] for k in ("image", "tag", "digest")},
            "sampling": {"name": sampling, **sampling_cfg},
        }
        if adapter:
            config["adapter"] = {"path": adapter, "recipe": recipe, "step": step}
            if merged:
                config["adapter"]["served"] = "merged"
        prompt_manifest = artifacts.read_manifest(paths.SHARED_ROOT / "prompts" / rel)
        if prompt_manifest and "image" in prompt_manifest["config"]:
            if "vision" not in model_cfg:
                raise SystemExit(f"prompts/{rel} shows images; {model!r} has no vision")
            config["image"] = {**IMAGE, "short_edge": model_cfg["vision"]["short_edge"]}
        out = f"generations/{rel}/{tuned}.{sampling}/{target_set}"
        if artifacts.is_built(out, config, overwrite):
            built.append(paths.SHARED_ROOT / out)
        else:
            todo.append((f"prompts/{rel}", out, config))
    if not todo:
        return built

    # Check every input before taking the GPU.
    model_dir, weights_record = weights.resolve(model_cfg["weights"])
    image = serving.image_record(model_cfg["container"])
    lora, adapter_record, served_dir = None, None, model_dir
    if adapter:
        if lora_dir:
            files = [f"checkpoints/{step}/{n}" for n in ADAPTER_FILES]
            if not merged:
                lora = (tuned, checkpoint)
        else:  # full weights (tune's lora: null): all the checkpoint's files
            files = [f"checkpoints/{step}/{f.name}" for f in checkpoint.iterdir()]
            served_dir = checkpoint
        adapter_record = artifacts.artifact_record(tune_dir, only=files)
    loaded = []
    for prompt_rel, out, config in todo:
        prompt_dir = paths.SHARED_ROOT / prompt_rel
        record = artifacts.artifact_record(prompt_dir)
        with gzip.open(prompt_dir / "prompts.jsonl.gz", "rt") as f:  # one NFS read
            rows = [json.loads(line) for line in f]
        rows = [r for r in rows if r["set"] == target_set]
        if not rows:
            raise SystemExit(f"{prompt_rel}: no targets in set {target_set!r}")
        loaded.append((out, config, record, rows))

    everything = [row for _, _, _, rows in loaded for row in rows]
    missing = [r["image"] for r in everything if "image" in r]
    missing = [p for p in missing if not (cxr_root / p).is_file()]
    if missing:
        raise SystemExit(
            f"{len(missing)} images missing under {cxr_root}: {missing[:3]}"
        )

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    short_edge = model_cfg.get("vision", {}).get("short_edge")
    serving.raise_on_sigterm()  # so scancel during the merge still removes its copy
    with (
        (
            merged_model(model_dir, checkpoint) if merged else nullcontext(served_dir)
        ) as served_dir,
        serving.vllm_server(
            model if served_dir == model_dir else tuned,
            served_dir,
            image,
            model_cfg["serve_args"],
            lora,
        ) as server,
    ):
        started = artifacts.now()
        t0 = time.monotonic()
        results = asyncio.run(
            _generate(
                server["base_url"],
                tuned,  # the adapter's served name, or the model's
                sampling_cfg,
                everything,
                tokenizer,
                cxr_root,
                short_edge,
            )
        )
        seconds = time.monotonic() - t0
        metrics = serving.metrics_text(server["root_url"])  # job-level, for costs

    i = 0
    for out, config, record, rows in loaded:
        part, i = results[i : i + len(rows)], i + len(rows)
        inputs = {
            "prompts": record,
            "weights": weights_record,
            "container": {k: image[k] for k in ("ref", "image_id")},
        }
        if adapter_record:
            inputs["adapter"] = adapter_record
        if any("image" in r for r in rows):
            inputs["images"] = {"root": str(cxr_root)}  # paths in the prompts
        extra = {
            "server": {
                "vllm_version": server["version"],
                "devices": server["devices"],
                "gpus": server["gpus"],
                "startup_s": server["startup_s"],
                "concurrency": CONCURRENCY,
            },
            "generation": {
                "seconds": round(seconds),
                "n_requests_in_job": len(everything),
                # Cost: the job's GPU time shared over all its requests (one queue).
                "gpu_seconds": round(seconds * len(server["devices"])),
                "gpu_seconds_per_request": seconds
                * len(server["devices"])
                / len(everything),
                "vllm_counters": serving.counter_totals(metrics) if metrics else None,
            },
        }

        def build(dest: Path, part=part, extra=extra) -> dict:
            with open(dest / "generations.jsonl.gz", "wb") as raw:
                with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
                    for r in part:
                        f.write((json.dumps(r, ensure_ascii=False) + "\n").encode())
            if metrics:  # the same job-level snapshot in every artifact of the job
                (dest / "server_metrics.prom").write_text(metrics)
            summary = {**extra, "summary": summarize(part)}
            print(out, json.dumps(summary["summary"], indent=2))
            return summary

        built.append(
            artifacts.publish(out, config, inputs, build, overwrite, started=started)
        )
    return built


@contextmanager
def merged_model(model_dir: Path, adapter: Path) -> Iterator[Path]:
    """The adapter merged into a copy of the model's weights on node-local disk (the
    run root), removed on exit; killed jobs' copies go with clean-node.sh."""
    need = sum(f.stat().st_size for f in model_dir.glob("*.safetensors"))
    paths.RUN_ROOT.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(paths.RUN_ROOT).free
    if free < 1.1 * need:
        raise SystemExit(
            f"merge needs {need / 1e9:.0f} GB, {paths.RUN_ROOT} has {free / 1e9:.0f} GB"
        )
    with tempfile.TemporaryDirectory(dir=paths.RUN_ROOT, prefix="labrag-merge-") as d:
        t0 = time.monotonic()
        dest = lora_merge.merge(model_dir, adapter, Path(d) / "model")
        print(f"merged {adapter} in {time.monotonic() - t0:.0f} s", flush=True)
        yield dest


def parse_adapter(adapter: str, model: str) -> tuple[Path, int, str]:
    """A tune checkpoint's artifact dir, step and recipe (its manifest's)."""
    parts = adapter.split("/")
    if len(parts) != 9 or parts[0] != "adapters" or parts[7] != "checkpoints":
        raise SystemExit(
            "generate: --adapter is adapters/train/<datasets>/<section>/<condition>/"
            "<prompt>/<model>.<recipe>/checkpoints/<step>"
        )
    tune_dir = paths.SHARED_ROOT / "/".join(parts[:7])
    manifest = artifacts.read_manifest(tune_dir)
    if manifest is None:
        raise SystemExit(f"MISSING: {tune_dir} has no manifest; build it first")
    if manifest["config"]["model"]["name"] != model:
        raise SystemExit(
            f"generate: {adapter} tunes {manifest['config']['model']['name']!r}, "
            f"not {model!r}"
        )
    return tune_dir, int(parts[8]), manifest["config"]["recipe"]["name"]


def image_png(path: Path, short_edge: int | None) -> bytes:
    """The image as sent: 8-bit, resized (unless native), PNG bytes."""
    image = load_8bit(path)
    if short_edge is not None:
        image = resize_short_edge(image, short_edge)
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=1)  # lossless; level only sets speed
    return buf.getvalue()


def image_url(path: Path, short_edge: int | None) -> str:
    """image_png as a data URL."""
    return (
        "data:image/png;base64,"
        + base64.b64encode(image_png(path, short_edge)).decode()
    )


def request_messages(
    row: dict, cxr_root: Path, short_edge: int | None = None
) -> list[dict]:
    """The prompt's messages, with its image placeholder as the prepared image."""
    if "image" not in row:
        return row["messages"]
    url = {"url": image_url(cxr_root / row["image"], short_edge)}
    return [
        (
            {
                **m,
                "content": [
                    {"type": "image_url", "image_url": url} if p == IMAGE_PART else p
                    for p in m["content"]
                ],
            }
            if isinstance(m["content"], list)
            else m
        )
        for m in row["messages"]
    ]


async def _generate(
    base_url: str,
    model: str,
    sampling: dict,
    rows: list[dict],
    tokenizer: Tokenizer,
    cxr_root: Path = paths.CXR_ROOT,
    short_edge: int | None = None,
) -> list[dict]:
    client = AsyncOpenAI(
        base_url=base_url,
        api_key=NO_AUTH,
        timeout=REQUEST_TIMEOUT_S,
        max_retries=0,
    )
    params = dict(sampling["params"])
    # Parameters the OpenAI client knows go as arguments; vLLM's own go in the body.
    known = {
        k: params.pop(k)
        for k in ("temperature", "top_p", "presence_penalty", "max_tokens")
        if k in params
    }
    body = {**params, "chat_template_kwargs": sampling["chat_template_kwargs"]}
    gate = asyncio.Semaphore(CONCURRENCY)
    t0 = time.monotonic()
    bar = tqdm(total=len(rows), desc="generations", mininterval=30)

    async def one(row: dict) -> dict:
        async with gate:
            messages = await asyncio.to_thread(
                request_messages, row, cxr_root, short_edge
            )
            for attempt in range(CONNECTION_RETRIES + 1):
                sent = time.monotonic()
                try:
                    resp = await client.chat.completions.create(
                        model=model,
                        messages=messages,
                        n=1,
                        seed=sampling["seed"],
                        extra_body=body,
                        **known,
                    )
                    break
                except APITimeoutError:
                    raise
                except APIConnectionError as e:
                    if attempt == CONNECTION_RETRIES:
                        raise
                    print(
                        f"{row['study_id']}: connection error ({e.__cause__!r}), "
                        f"resending ({attempt + 1}/{CONNECTION_RETRIES})",
                        flush=True,
                    )
                    await asyncio.sleep(2**attempt)
            done = time.monotonic()
        bar.update()
        choice = resp.choices[0]
        reasoning = getattr(choice.message, "reasoning", None)
        if reasoning is None and choice.message.model_extra:
            reasoning = choice.message.model_extra.get("reasoning")
        return {
            "study_id": row["study_id"],
            "set": row["set"],
            "report": choice.message.content,
            "reasoning": reasoning,
            "finish_reason": choice.finish_reason,
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "start_s": round(sent - t0, 3),
            "latency_s": round(done - sent, 3),
            "reasoning_tokens": (
                len(tokenizer.encode(reasoning, add_special_tokens=False).ids)
                if reasoning
                else 0
            ),
        }

    try:
        return await asyncio.gather(*(one(r) for r in rows))
    finally:
        bar.close()
        await client.close()


def summarize(records: list[dict]) -> dict:
    """Counts and token statistics for the manifest."""

    def stats(values: list[int]) -> dict:
        v = np.asarray(values)
        return {
            "mean": float(v.mean()),
            "p50": float(np.percentile(v, 50)),
            "p95": float(np.percentile(v, 95)),
            "max": int(v.max()),
        }

    finish = {}
    for r in records:
        finish[r["finish_reason"]] = finish.get(r["finish_reason"], 0) + 1
    return {
        "n": len(records),
        "finish_reason": dict(sorted(finish.items())),
        "n_no_report": sum(not (r["report"] or "").strip() for r in records),
        "completion_tokens": stats([r["completion_tokens"] for r in records]),
        "reasoning_tokens": stats([r["reasoning_tokens"] for r in records]),
        "prompt_tokens": stats([r["prompt_tokens"] for r in records]),
    }
