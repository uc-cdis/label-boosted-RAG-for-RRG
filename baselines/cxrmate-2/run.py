"""CXRMate-2 (Nicolson et al. 2026) inside its image: upstream's data prep, its test
loop, and (patched) SFT continuing its training.

  docker compose -f baselines/compose.yaml run --rm cxrmate-2-prepare \
    prepare <dataset> <db_dir> <split>
  docker compose -f baselines/compose.yaml run --rm cxrmate-2 \
    generate <dataset> <db_dir> <split> <targets.txt> <out.csv> \
    [--checkpoint <model.safetensors> --context <context.jsonl>]
  docker compose -f baselines/compose.yaml run --rm cxrmate-2-train train <work_dir>

<dataset>: mimic, chexpertplus or rexgradient; <split>: train, val or test (our roles,
upstream's split names in SPLITS). ``prepare`` (CPU) runs upstream's prepare script on
the split into <db_dir>: its Hugging Face dataset, with every study's images (MIMIC-CXR
and CheXpert Plus: their paths, labrag.patch) and report sections. CheXpert Plus's
script always prepares its train and valid splits.

``generate`` (one GPU) writes out.csv (study_id, findings, impression: the columns of
upstream's published outputs, and n_images: the study's current + prior images) for
the upstream study ids in targets.txt (one per line), in that order; <out>.json holds
the timing. As upstream's test loop (stages_cxrmate2.py): CXRMate2Dataset with history 1
(the latest earlier study's images and Findings/Impression), its test collate, batch
size 1, float32, greedy with the checkpoint's generation config (max_new_tokens 320).
The processor gets mimic_cxr_normalisation=False, as upstream's training and test did:
the prepare scripts normalise where needed (the checkpoint's processor_config.json says
True, for raw DICOMs). Without --checkpoint: the released model and processor. With
it: those weights (a train checkpoint's), the processor upstream's SFT stages build
(labrag.patch: with the labrag sections), each target's sections from --context
(baseline.write_context's file; null = none). Two additions, for outputs that don't
depend on the run:
- MIMIC-CXR: each study's images in dicom_id order (upstream's DuckDB LIST() has none);
  ReXGradient's are sorted by path in labrag.patch.
- random.seed(TRIAL) before each study: the processor samples 5 images of a study that
  has more (current + prior), so a shard's other studies don't change the choice. Such
  studies match the published outputs only by chance (upstream's random state is
  unknown).

``train`` (every visible GPU, one DDP process each) runs upstream's SFT stages
(utils.py, accelerate's ddp.yaml) from the released weights with config/sft_public.yaml
updated by <work_dir>/config.json's "upstream" settings (its train datasets, their
labrag context files, learning rate, ...), on <work_dir>/db; no validation or test (the
checkpoints are scored outside). Upstream's checkpoints go under <work_dir>/exp.

OMP_NUM_THREADS must be set (prepare's workers, torch's threads).
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
import types

import yaml

MODEL = "/models/aehrc/cxrmate-2"
# what upstream's SFT stages build the processor and config from (hub ids upstream)
LANGUAGE_MODEL = "/models/meta-llama/Llama-3.2-3B"
VISION_MODEL = "/models/microsoft/rad-dino-maira-2"
UPSTREAM = "/opt/cxrmate-2"
# upstream's prepare script, its arguments and the dataset it saves, per dataset
PREPARE = {
    "mimic": (
        "prepare_mimic_cxr_jpg.py",
        ["--physionet_dir", "/physionet"],
        "mimic_cxr_jpg_dataset",
    ),
    "chexpertplus": (
        "prepare_chexpert_plus.py",
        ["--chexpert_plus_dir", "/data/chexpertplus"],
        "chexpert_plus_dataset",
    ),
    "rexgradient": (
        "prepare_rexgradient.py",
        ["--rexgradient_dir", "/data/rexgradient"],
        "rexgradient_160k_dataset",
    ),
}
# our role -> upstream's split name
SPLITS = {
    "mimic": {"train": "train", "val": "validate", "test": "test"},
    "chexpertplus": {"train": "train", "val": "valid"},
    "rexgradient": {"train": "train", "val": "validation", "test": "test"},
}
HISTORY = 1  # sft_public.yaml
TRIAL = 6  # the checkpoint's config.json; upstream seeds random with it
DEVICE = "cuda"  # "cpu" only for checks without a GPU


def threads() -> int:
    if not os.environ.get("OMP_NUM_THREADS", "").isdigit():
        raise SystemExit("set OMP_NUM_THREADS")
    return int(os.environ["OMP_NUM_THREADS"])


def prepare(dataset: str, db_dir: str, split: str) -> None:
    script, args, _ = PREPARE[dataset]
    # CheXpert Plus's script has no --splits: it prepares valid and train
    splits = [] if dataset == "chexpertplus" else ["--splits", SPLITS[dataset][split]]
    cmd = [
        sys.executable,
        f"{UPSTREAM}/prepare_datasets/{script}",
        *args,
        "--database_dir",
        db_dir,
        *splits,
        "--num_workers",
        str(threads()),
    ]
    start = time.time()
    # its directory first on sys.path: the scripts import their neighbours
    subprocess.run(cmd, check=True, cwd=f"{UPSTREAM}/prepare_datasets")
    print(f"prepared {dataset} {split} in {time.time() - start:.0f} s")


class ByDicomId:
    """A MIMIC-CXR split whose rows have their per-image lists in dicom_id order, sorted
    as read (no rewritten copy: the GPUs' containers share the prepared dataset)."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, key):
        study = self.dataset[key]
        if not isinstance(key, int):  # a column
            return study
        order = sorted(range(len(study["dicom_id"])), key=study["dicom_id"].__getitem__)
        for k in ("dicom_id", "images", "views"):
            study[k] = [study[k][i] for i in order]
        return study

    def __len__(self):
        return len(self.dataset)


def sft_processor():
    """The processor upstream's SFT stages build (Stages.init_processor, with
    labrag.patch's sections), from the local tokenizer and image processor."""
    from stages_cxrmate2 import Stages

    with open(f"{UPSTREAM}/config/sft_public.yaml") as f:
        sft = yaml.safe_load(f)
    stages = types.SimpleNamespace(
        language_model_ckpt_alias=LANGUAGE_MODEL,
        vision_model_ckpt_alias=VISION_MODEL,
        set_special_tokens=sft["set_special_tokens"],
        max_generated_tokens=sft["max_generated_tokens"],
        num_q_adapter_queries=sft["num_q_adapter_queries"],
        max_train_images_per_study=sft["max_train_images_per_study"],
        print=lambda *a: None,
    )
    Stages.init_processor(stages)
    return stages.processor


def load_checkpoint(model, state: dict) -> None:
    """A train checkpoint's weights (accelerate's save_state: DDP's ``module.`` key
    prefix, one name per tied tensor) into the released model; every other key must
    match."""
    state = {k.removeprefix("module."): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    own = model.state_dict()
    loaded = {own[k].data_ptr() for k in state if k in own}
    untied = [k for k in missing if own[k].data_ptr() not in loaded]
    if unexpected or untied:
        raise SystemExit(
            f"checkpoint: {len(unexpected)} unexpected keys (e.g. {unexpected[:1]}), "
            f"{len(untied)} missing (e.g. {untied[:1]})"
        )


def generate(
    dataset: str,
    db_dir: str,
    split: str,
    targets_txt: str,
    out_csv: str,
    checkpoint: str | None,
    context: str | None,
) -> None:
    torch_threads = threads()
    with open(targets_txt) as f:
        targets = [line.strip() for line in f if line.strip()]
    if len(set(targets)) != len(targets):
        raise SystemExit("duplicate target ids")

    import datasets
    import pandas as pd
    import safetensors.torch
    import torch
    import transformers

    sys.path.insert(0, UPSTREAM)
    from dataset import CXRMate2Dataset

    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no GPU visible: run with the job's GPU")
    torch.set_num_threads(torch_threads)

    upstream_split = SPLITS[dataset][split]
    test_set = datasets.load_from_disk(os.path.join(db_dir, PREPARE[dataset][2]))
    test_set = test_set[upstream_split]
    if dataset == "mimic":
        test_set = ByDicomId(test_set)
    ids = [str(i) for i in test_set["study_id"]]
    index = dict(zip(ids, range(len(ids)), strict=True))
    if missing := [t for t in targets if t not in index]:
        raise SystemExit(
            f"{len(missing)} targets not in the {upstream_split} split, e.g. {missing[0]}"
        )
    labrag_context = datasets.Dataset.from_json(context) if context else None
    test_set = CXRMate2Dataset(test_set, HISTORY, labrag_context)

    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, dtype=torch.float32
    )
    if checkpoint:
        load_checkpoint(model, safetensors.torch.load_file(checkpoint))
    model = model.to(device=DEVICE)
    model.eval()
    generation_config = transformers.GenerationConfig.from_pretrained(MODEL)
    if checkpoint:
        processor = sft_processor()
    else:
        processor = transformers.AutoProcessor.from_pretrained(
            MODEL, trust_remote_code=True, mimic_cxr_normalisation=False
        )
    if processor.mimic_cxr_normalisation:
        raise SystemExit("the processor kept mimic_cxr_normalisation=True")

    rows = []
    start = time.time()
    for n, target in enumerate(targets, 1):
        example = test_set[index[target]]
        # upstream's test_collate_fn, for a batch of one
        batch = {k: [v] for k, v in example.items()}
        n_images = len(example["images"])
        random.seed(TRIAL)
        processed = processor(train=False, **batch).to(device=DEVICE)
        with torch.no_grad():
            generated_ids = model.generate(
                **processed, generation_config=generation_config
            )
        findings, impression = processor.split_and_decode_sections(generated_ids)
        rows.append(
            {
                "study_id": target,
                "findings": findings[0],
                "impression": impression[0],
                "n_images": n_images,
            }
        )
        if n % 100 == 0 or n == len(targets):
            rate = n / (time.time() - start)
            print(f"{n}/{len(targets)} studies, {rate:.2f}/s", flush=True)
    seconds = time.time() - start

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    timing = {
        "studies": len(rows),
        "seconds": round(seconds, 1),
        "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else DEVICE,
        "torch_threads": torch.get_num_threads(),
    }
    with open(os.path.splitext(out_csv)[0] + ".json", "w") as f:
        json.dump(timing, f, indent=2)
    print(
        f"generated {len(rows)} reports in {timing['seconds']} s on {timing['device']}"
    )


def train(work_dir: str) -> None:
    """Upstream's SFT on every visible GPU (accelerate's ddp.yaml, one process each)."""
    import torch

    threads()
    with open(os.path.join(work_dir, "config.json")) as f:
        settings = json.load(f)["upstream"]
    with open(f"{UPSTREAM}/config/sft_public.yaml") as f:
        config = yaml.safe_load(f)
    # its command line's trial (default 0) wins over the config's
    trial = settings.pop("trial", 0)
    config.update(settings)
    config.update(
        database_dir=os.path.join(work_dir, "db"),
        exp_dir=os.path.join(work_dir, "exp"),
        language_model_ckpt_alias=LANGUAGE_MODEL,
        vision_model_ckpt_alias=VISION_MODEL,
        warm_start_ckpt_dir=MODEL,
        validate=False,
        test=False,
    )
    config_path = os.path.join(work_dir, "sft.yaml")
    with open(config_path, "w") as f:
        yaml.safe_dump(config, f)
    gpus = torch.cuda.device_count()
    if gpus == 0:
        raise SystemExit("no GPU visible: run with the job's GPUs")
    stages = ["utils.py", "-t", "cxrmate2", "-c", config_path, "--train"]
    stages += ["--trial", str(trial)]
    if gpus == 1:
        cmd = [sys.executable, *stages]
    else:
        cmd = [
            sys.executable, "-m", "accelerate.commands.launch",
            "--config_file", "config/accelerate_config/ddp.yaml",
            "--num_processes", str(gpus), "--num_machines", "1",
            "--main_process_port", "29500",
            *stages,
        ]  # fmt: skip
    start = time.time()
    # the container has no network but loopback (compose: network_mode none)
    env = {**os.environ, "NCCL_SOCKET_IFNAME": "lo"}
    subprocess.run(cmd, check=True, cwd=UPSTREAM, env=env)
    print(f"trained on {gpus} GPUs in {(time.time() - start) / 3600:.2f} h")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("dataset", choices=sorted(PREPARE))
    p.add_argument("db_dir")
    p.add_argument("split", choices=["train", "val", "test"])
    g = sub.add_parser("generate")
    g.add_argument("dataset", choices=sorted(PREPARE))
    g.add_argument("db_dir")
    g.add_argument("split", choices=["train", "val", "test"])
    g.add_argument("targets_txt")
    g.add_argument("out_csv")
    g.add_argument("--checkpoint")
    g.add_argument("--context")
    t = sub.add_parser("train")
    t.add_argument("work_dir")
    args = parser.parse_args()
    if args.command != "train" and args.split not in SPLITS[args.dataset]:
        raise SystemExit(f"{args.dataset} has no {args.split} split upstream")
    if args.command == "prepare":
        prepare(args.dataset, args.db_dir, args.split)
    elif args.command == "generate":
        if (args.checkpoint is None) != (args.context is None):
            raise SystemExit("--checkpoint and --context go together")
        generate(
            args.dataset,
            args.db_dir,
            args.split,
            args.targets_txt,
            args.out_csv,
            args.checkpoint,
            args.context,
        )
    else:
        train(args.work_dir)


if __name__ == "__main__":
    main()
