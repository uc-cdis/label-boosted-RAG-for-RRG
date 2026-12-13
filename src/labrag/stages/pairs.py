"""Stage ``pairs``: DPO preference pairs, from a generator's own reports under three
label prompts.

Writes ``pairs/<experiment>/<datasets>/<section>/<condition>/<prompt>/``
``<model>.<samplings>/pairs.jsonl.gz`` (datasets joined by ``-``, samplings by ``+``;
the labrag prompts' path otherwise): one record per pair: dataset, study_id, kind
(``wrong``: the rejected report writes a wrong label; ``correct``: it leaves out a
correct one), labels (those labels), messages and image (the labrag prompt's: DPO
trains under it), chosen and rejected (each: report, condition, sampling, label_f1).

``--prompts``: one labrag prompt artifact per dataset (build-prompts, predicted
labels), the same experiment, section, condition and prompt version. The candidates:
the generations by ``--model`` with each ``--sampling`` (generate, the experiment's
target set) of those prompts and of the same studies' ``labrag-drop-fp`` (the shown
labels without the wrong ones) and ``labrag-drop-tp`` (without the correct ones)
prompts, built with the same options. Each candidate is labelled as the reference is:
CheXbert-14, the device types and the incidental findings on each section, combined
per label (labels.combine); positive = 1 (uncertain = absent), No Finding left out.
A candidate counts only if it ended on its own (not at the output cap) with both
sections (reports.split_joint). Label F1: per study, F1 of the candidate's positive
labels against the reference's (both empty = 1).

Per study, against the labels the labrag prompt shows and the reference's: correct =
shown and in the reference, wrong = shown, not in it.
- chosen: a labrag or drop-fp candidate that writes every correct label and no wrong
  one, the highest label F1;
- ``wrong`` pair (the study has a wrong label): rejected = a labrag candidate that
  writes every correct label and a wrong one;
- ``correct`` pair (the study has a correct label): rejected = a drop-tp candidate that
  writes no wrong label and leaves out a correct one;
each rejected with a lower label F1 than the chosen, the highest such (the closest
pair). Then per dataset as many pairs of each kind (the smaller count, drawn with
SEED): DPO must learn to drop a wrong label and to keep a correct one alike, not to
drop labels (as SFT learned). Ties go to the first candidate (labrag, drop-fp, drop-tp;
samplings in the order given). Needs a GPU (CheXbert; CPU works, slowly).
"""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from labrag import artifacts, paths, serving, weights
from labrag.labelers import chexbert, devices, incidentals
from labrag.prompts import NO_POSITIVE
from labrag.reports import split_joint
from labrag.stages.build_prompts import EXPERIMENTS
from labrag.stages.classify import NO_FINDING
from labrag.stages.labels import DEVICES, INCIDENTALS, combine

LABRAG = "labrag"
DROP_FP, DROP_TP = "labrag-drop-fp", "labrag-drop-tp"
CONDITIONS = (LABRAG, DROP_FP, DROP_TP)  # the tie order
LABEL_SETS = ("chexbert14", DEVICES, INCIDENTALS)
NAMES = [*chexbert.CONDITIONS, *devices.NAMES, *incidentals.NAMES]
SCORED = [n for n in NAMES if n != NO_FINDING]  # derived, not a finding
SEED = 20261213
RULE = {
    "candidates": "ended on their own (finish_reason stop), both sections parsed",
    "labels": "CheXbert-14 + devices + incidentals per section, combined "
    "(labels.combine); positive = 1; No Finding left out",
    "label_f1": "per study, F1 of positive labels vs the reference's, both empty = 1",
    "chosen": f"{LABRAG} or {DROP_FP}: every correct shown label, no wrong one; "
    "highest label F1",
    "wrong": f"rejected = {LABRAG}: every correct shown label and a wrong one",
    "correct": f"rejected = {DROP_TP}: no wrong shown label, a correct one left out",
    "rejected": "label F1 below the chosen's, the highest such",
    "balance": f"per dataset, as many of each kind (the smaller count, seed {SEED})",
}


def plan(prompts: list[str], model: str, samplings: list[str]) -> dict:
    """The candidates' artifact paths and the output's (no data read)."""
    serving.load_config("models")[model]  # KeyError: unknown model
    sampling_cfg = serving.load_config("sampling")
    if unknown := [s for s in samplings if s not in sampling_cfg]:
        raise SystemExit(f"pairs: unknown sampling {unknown}")
    if len(set(samplings)) != len(samplings):
        raise SystemExit("pairs: a sampling given twice")
    rels = sorted(p.strip("/").removeprefix("prompts/") for p in prompts)
    parts = [r.split("/") for r in rels]
    if any(len(p) != 5 for p in parts):
        raise SystemExit("pairs: --prompts are <experiment>/<dataset>/<section>/...")
    experiment, section, condition, prompt = (parts[0][0], *parts[0][2:])
    datasets = [p[1] for p in parts]
    same = {(p[0], *p[2:]) for p in parts}
    if len(same) != 1 or len(set(datasets)) != len(parts):
        raise SystemExit("pairs: one prompt artifact per dataset, the same otherwise")
    if not condition.startswith(f"{LABRAG}."):
        raise SystemExit("pairs: --prompts are labrag prompts (predicted labels)")
    roles = {EXPERIMENTS[experiment][d]["targets"] for d in datasets}
    if len(roles) != 1 or len(next(iter(roles))) != 1:
        raise SystemExit(f"pairs: {experiment}'s targets aren't one set")
    target_set = next(iter(roles))[0]
    tail = condition.removeprefix(LABRAG)
    candidates = {  # dataset -> condition -> (prompt rel, sampling -> generations rel)
        d: {
            c: (
                p := f"{experiment}/{d}/{section}/{c}{tail}/{prompt}",
                {s: f"{p}/{model}.{s}/{target_set}" for s in samplings},
            )
            for c in CONDITIONS
        }
        for d in datasets
    }
    rel = (
        f"pairs/{experiment}/{'-'.join(datasets)}/{section}/{condition}/{prompt}/"
        f"{model}.{'+'.join(samplings)}"
    )
    config = {
        "stage": "pairs",
        "prompts": [f"prompts/{r}" for r in rels],
        "model": model,
        "samplings": list(samplings),
        "conditions": list(CONDITIONS),
        "rule": RULE,
    }
    return {
        "datasets": datasets,
        "section": section,
        "candidates": candidates,
        "rel": rel,
        "config": config,
    }


def run(
    prompts: list[str], model: str, samplings: list[str], overwrite: bool = False
) -> Path:
    p = plan(prompts, model, samplings)
    if artifacts.is_built(p["rel"], p["config"], overwrite):
        return paths.SHARED_ROOT / p["rel"]
    inputs = {"prompts": {}, "generations": {}, "labels": {}}
    for d, by_condition in p["candidates"].items():
        for prompt_rel, gens in by_condition.values():
            inputs["prompts"][prompt_rel] = artifacts.artifact_record(
                paths.SHARED_ROOT / "prompts" / prompt_rel
            )
            for g in gens.values():
                inputs["generations"][g] = artifacts.artifact_record(
                    paths.SHARED_ROOT / "generations" / g
                )
        check_siblings(d, by_condition)
        for name in LABEL_SETS:
            rel = f"{d}/{p['section']}/{name}"
            inputs["labels"][rel] = artifacts.artifact_record(
                paths.SHARED_ROOT / "labels" / rel
            )
    chexbert_dir, inputs["chexbert_weights"] = weights.resolve("chexbert")
    bert_dir, inputs["bert_weights"] = weights.resolve("bert-base-uncased")

    def build(out: Path) -> dict:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        labeler = chexbert.load_model(chexbert_dir / "chexbert.pth", bert_dir, device)
        rng = np.random.default_rng(SEED)
        records, summary = [], {"device": str(device)}
        for d, by_condition in p["candidates"].items():
            pairs, summary[d] = dataset_pairs(
                d, p["section"], by_condition, labeler, device
            )
            records += balance(pairs, rng, summary[d])
        with open(out / "pairs.jsonl.gz", "wb") as raw:  # reruns byte-identical
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
                for r in records:
                    f.write((json.dumps(r, ensure_ascii=False) + "\n").encode())
        summary["n_pairs"] = len(records)
        print(json.dumps(summary, indent=2))
        return summary

    return artifacts.publish(p["rel"], p["config"], inputs, build, overwrite)


def check_siblings(dataset: str, by_condition: dict) -> None:
    """The drop-fp and drop-tp prompts are the labrag prompts' own studies, built with
    the same options (their configs differ only in condition and target labels)."""
    configs = {
        c: artifacts.read_manifest(paths.SHARED_ROOT / "prompts" / rel)["config"]
        for c, (rel, _) in by_condition.items()
    }
    strip = lambda cfg: {  # noqa: E731
        k: v for k, v in cfg.items() if k not in ("condition", "target_labels")
    }
    for c in (DROP_FP, DROP_TP):
        if strip(configs[c]) != strip(configs[LABRAG]):
            raise SystemExit(f"pairs: {dataset} {c}'s prompts differ from labrag's")


def read_jsonl(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def dataset_pairs(
    dataset: str, section: str, by_condition: dict, labeler, device
) -> tuple[dict, dict]:
    """kind -> pair records of one dataset (before balancing), and its summary."""
    prompt_rows = {
        c: read_jsonl(paths.SHARED_ROOT / "prompts" / rel / "prompts.jsonl.gz")
        for c, (rel, _) in by_condition.items()
    }
    ids = [r["study_id"] for r in prompt_rows[LABRAG]]
    for c, rows in prompt_rows.items():
        if [r["study_id"] for r in rows] != ids:
            raise SystemExit(f"pairs: {dataset} {c}'s prompts aren't labrag's studies")
    ref = reference_labels(dataset, section).loc[ids, SCORED].to_numpy() == 1
    shown = {c: shown_matrix(rows) for c, rows in prompt_rows.items()}
    correct, wrong = shown[LABRAG] & ref, shown[LABRAG] & ~ref
    # the diagnostics' labels come from the same reference labels: a check on both
    if not ((shown[DROP_FP] == correct).all() and (shown[DROP_TP] == wrong).all()):
        raise SystemExit(f"pairs: {dataset}'s diagnostic labels disagree with labrag's")

    cands = []  # (condition, sampling, records by study_id)
    for c, (_, gens) in by_condition.items():
        for s, g in gens.items():
            gen_dir = paths.SHARED_ROOT / "generations" / g
            rows = read_jsonl(gen_dir / "generations.jsonl.gz")
            by_id = {r["study_id"]: r for r in rows}
            if sorted(by_id) != sorted(ids):
                raise SystemExit(f"pairs: generations/{g} aren't the prompts' studies")
            cands.append((c, s, [by_id[i] for i in ids]))
    reports = [r["report"] or "" for _, _, rows in cands for r in rows]
    valid = np.array(
        [
            r["finish_reason"] == "stop" and split_joint(r["report"] or "") is not None
            for _, _, rows in cands
            for r in rows
        ]
    )
    pos = label_reports(reports, labeler, device)[SCORED].to_numpy() == 1
    n = len(ids)
    pos = pos.reshape(len(cands), n, -1)
    valid = valid.reshape(len(cands), n)
    f1 = label_f1(pos, ref[None])

    conditions = [c for c, _, _ in cands]
    pairs = {"wrong": [], "correct": []}
    for i, kind, k, j in select(conditions, pos, valid, f1, correct, wrong):
        if kind == "wrong":  # the wrong labels it writes
            differs = pos[j, i] & wrong[i]
        else:  # the correct labels it leaves out
            differs = correct[i] & ~pos[j, i]
        labrag_row = prompt_rows[LABRAG][i]
        pairs[kind].append(
            {
                "dataset": dataset,
                "study_id": ids[i],
                "kind": kind,
                "labels": [nm for nm, v in zip(SCORED, differs) if v],
                "messages": labrag_row["messages"],
                "image": labrag_row["image"],
                "chosen": candidate(cands[k], i, f1[k, i]),
                "rejected": candidate(cands[j], i, f1[j, i]),
            }
        )
    summary = {
        "n_studies": n,
        "studies_with_wrong_label": int(wrong.any(1).sum()),
        "studies_with_correct_label": int(correct.any(1).sum()),
        "valid_candidates": {
            f"{c}.{s}": round(float(v.mean()), 4) for (c, s, _), v in zip(cands, valid)
        },
        "label_use": label_use(cands, pos, valid, shown[LABRAG], ref),
        "available": {kind: len(v) for kind, v in pairs.items()},
    }
    return pairs, summary


def select(
    conditions: list[str],
    pos: np.ndarray,
    valid: np.ndarray,
    f1: np.ndarray,
    correct: np.ndarray,
    wrong: np.ndarray,
) -> list[tuple[int, str, int, int]]:
    """The pairs by the module's rule: (study, kind, chosen, rejected candidate).
    ``conditions``: each candidate set's prompt condition; pos (sets, studies, labels):
    the labels each candidate writes; valid, f1 (sets, studies); correct, wrong
    (studies, labels): the shown labels in and not in the reference."""
    keeps_correct = (pos | ~correct[None]).all(-1)  # writes every correct label
    writes_wrong = (pos & wrong[None]).any(-1)
    is_c = {c: np.array([x == c for x in conditions])[:, None] for c in CONDITIONS}
    clean = valid & keeps_correct & ~writes_wrong
    ok = {
        "chosen": clean & (is_c[LABRAG] | is_c[DROP_FP]),
        "wrong": valid & keeps_correct & writes_wrong & is_c[LABRAG],
        "correct": valid & ~keeps_correct & ~writes_wrong & is_c[DROP_TP],
    }
    has = {"wrong": wrong.any(1), "correct": correct.any(1)}
    out = []
    for i in range(pos.shape[1]):
        if not ok["chosen"][:, i].any():
            continue
        k = best(f1[:, i], ok["chosen"][:, i])
        for kind in ("wrong", "correct"):
            below = ok[kind][:, i] & (f1[:, i] < f1[k, i])
            if has[kind][i] and below.any():
                out.append((i, kind, k, best(f1[:, i], below)))
    return out


def best(scores: np.ndarray, ok: np.ndarray) -> int:
    """The first index among ``ok`` with the highest score."""
    return int(np.flatnonzero(ok)[np.argmax(scores[ok])])


def candidate(cand: tuple, i: int, f1: float) -> dict:
    condition, sampling, rows = cand
    return {
        "report": rows[i]["report"],
        "condition": condition,
        "sampling": sampling,
        "label_f1": round(float(f1), 4),
    }


def balance(pairs: dict, rng: np.random.Generator, summary: dict) -> list[dict]:
    """As many pairs of each kind (the smaller count, a random draw of the larger), in
    study order, kinds alternating within a study."""
    n = min(len(v) for v in pairs.values())
    kept = []
    for kind, v in pairs.items():
        idx = np.sort(rng.choice(len(v), n, replace=False))
        kept += [v[j] for j in idx]
    summary["kept"] = {kind: n for kind in pairs}
    for kind in pairs:
        rows = [r for r in kept if r["kind"] == kind]
        mean_f1 = lambda side: (  # noqa: E731
            round(float(np.mean([r[side]["label_f1"] for r in rows])), 4)
            if rows
            else None
        )
        summary[f"{kind}_pairs"] = {
            "chosen_label_f1": mean_f1("chosen"),
            "rejected_label_f1": mean_f1("rejected"),
            "chosen_from": {
                c: sum(r["chosen"]["condition"] == c for r in rows)
                for c in (LABRAG, DROP_FP)
            },
        }
    order = {kind: k for k, kind in enumerate(pairs)}
    return sorted(kept, key=lambda r: (r["study_id"], order[r["kind"]]))


def label_f1(pos: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per study (last axis = labels), F1 of positive sets; both empty = 1."""
    tp, g, r = (pos & ref).sum(-1), pos.sum(-1), ref.sum(-1)
    return np.where(g + r == 0, 1.0, 2 * tp / np.maximum(g + r, 1))


def label_use(cands, pos, valid, shown, ref) -> dict:
    """Per candidate set (valid ones): kept-correct = P(written | shown, in reference),
    kept-wrong = P(written | shown, not in it), recovered = P(written | not shown, in
    it): how closely each prompt's reports follow its labels."""
    out = {}
    for (c, s, _), p, v in zip(cands, pos, valid):
        p, sh, rf = p[v], shown[v], ref[v]
        out[f"{c}.{s}"] = {
            "kept_correct": rate(p, sh & rf),
            "kept_wrong": rate(p, sh & ~rf),
            "recovered": rate(p, ~sh & rf),
        }
    return out


def rate(written: np.ndarray, mask: np.ndarray) -> float:
    return round(float((written & mask).sum() / max(mask.sum(), 1)), 4)


def reference_labels(dataset: str, section: str) -> pd.DataFrame:
    """The reference's labels (labels stage), the three label sets joined."""
    tables = [
        artifacts.read_table(
            paths.SHARED_ROOT / "labels" / dataset / section / name / "labels.csv"
        ).set_index("study_id")
        for name in LABEL_SETS
    ]
    return tables[0].join(tables[1:])[NAMES]


def shown_matrix(rows: list[dict]) -> np.ndarray:
    """(studies, SCORED): the labels each prompt shows."""
    out = np.zeros((len(rows), len(SCORED)), dtype=bool)
    for i, r in enumerate(rows):
        names = set(r["labels"] or []) - {NO_POSITIVE, NO_FINDING}
        if unknown := names - set(SCORED):
            raise SystemExit(f"pairs: {r['study_id']} shows unknown labels {unknown}")
        out[i] = [n in names for n in SCORED]
    return out


def label_reports(reports: list[str], labeler, device) -> pd.DataFrame:
    """NAMES per report (1 / 0 / -1 / NaN), as the labels stage labels references:
    each section labelled on its own, then combined; an unparsed report is all
    blank."""
    parts = [split_joint(r) or ("", "") for r in reports]
    tables = []
    for k in range(2):
        texts = [p[k] for p in parts]
        table = pd.DataFrame(np.nan, index=range(len(texts)), columns=NAMES)
        keep = [j for j, t in enumerate(texts) if t.strip()]
        if keep:
            kept = [texts[j] for j in keep]
            labels = chexbert.to_chexpert(chexbert.predict(kept, *labeler, device))
            labels = labels.join(devices.label_reports(kept))
            labels = labels.join(incidentals.label_reports(kept))
            table.loc[keep, NAMES] = labels[NAMES].to_numpy()
        table.insert(0, "study_id", range(len(texts)))
        tables.append(table)
    return combine(tables, multiclass=True)
