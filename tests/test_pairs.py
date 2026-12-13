"""pairs stage: the pair rule and paths (no data, no GPU)."""

import numpy as np
import pytest

from labrag.stages import pairs
from labrag.stages.pairs import DROP_FP, DROP_TP, LABRAG

# labels A, B, C: study 0 shows A (correct) and B (wrong); study 1 shows A (correct)
CORRECT = np.array([[1, 0, 0], [1, 0, 0]], bool)
WRONG = np.array([[0, 1, 0], [0, 0, 0]], bool)
CONDITIONS = [LABRAG, DROP_FP, DROP_TP]


def run_select(pos, valid=None, f1=None):
    pos = np.array(pos, bool)
    valid = np.ones(pos.shape[:2], bool) if valid is None else np.array(valid)
    ref = CORRECT | np.array([[0, 0, 1], [0, 0, 0]], bool)  # study 0 also has C
    f1 = pairs.label_f1(pos, ref[None]) if f1 is None else np.array(f1)
    return pairs.select(CONDITIONS, pos, valid, f1, CORRECT, WRONG)


def test_wrong_pair_contrasts_writing_a_wrong_label():
    got = run_select(
        [
            [[1, 1, 0], [1, 0, 0]],  # labrag: study 0 writes B (wrong)
            [[1, 0, 1], [1, 0, 0]],  # drop-fp: drops B, writes C (in the reference)
            [[0, 0, 0], [0, 0, 0]],  # drop-tp: leaves A out, writes nothing wrong
        ]
    )
    # study 0: chosen = drop-fp; both kinds. study 1: chosen = labrag (first of the
    # tie with drop-fp); only a correct label, so only a correct pair
    assert got == [(0, "wrong", 1, 0), (0, "correct", 1, 2), (1, "correct", 0, 2)]


def test_no_chosen_without_a_clean_candidate():
    # every labrag/drop-fp candidate of study 0 writes B; none of study 1 writes A
    got = run_select(
        [
            [[1, 1, 0], [0, 0, 0]],
            [[1, 1, 0], [0, 0, 0]],
            [[0, 0, 0], [0, 0, 0]],
        ]
    )
    assert got == []


def test_rejected_must_score_below_the_chosen():
    pos = [
        [[1, 1, 0], [1, 0, 0]],
        [[1, 0, 0], [1, 0, 0]],
        [[0, 0, 0], [0, 0, 0]],
    ]
    f1 = [[0.9, 0.9], [0.5, 0.5], [0.1, 0.1]]  # the wrong labrag report scores higher
    got = run_select(pos, f1=f1)
    assert (0, "wrong", 1, 0) not in got and (0, "correct", 1, 2) in got


def test_invalid_candidates_are_never_picked():
    pos = [
        [[1, 1, 0], [1, 0, 0]],
        [[1, 0, 1], [1, 0, 0]],
        [[0, 0, 0], [0, 0, 0]],
    ]
    valid = [[True, True], [False, False], [True, True]]  # drop-fp cut at the cap
    assert run_select(pos, valid) == [(1, "correct", 0, 2)]


def test_label_f1_counts_both_empty_as_agreement():
    pos = np.array([[1, 0], [0, 0], [1, 1]], bool)
    ref = np.array([[1, 1], [0, 0], [0, 0]], bool)
    assert pairs.label_f1(pos, ref).tolist() == pytest.approx([2 / 3, 1.0, 0.0])


def made_pair(study_id, kind, chosen_from):
    return {
        "study_id": study_id,
        "kind": kind,
        "chosen": {"label_f1": 1.0, "condition": chosen_from},
        "rejected": {"label_f1": 0.5},
    }


def test_balance_keeps_as_many_of_each_kind():
    made = {
        "wrong": [made_pair(s, "wrong", LABRAG) for s in "ab"],
        "correct": [made_pair(s, "correct", DROP_FP) for s in "abcd"],
    }
    summary = {}
    kept = pairs.balance(made, np.random.default_rng(0), summary)
    assert summary["kept"] == {"wrong": 2, "correct": 2}
    assert [r["kind"] for r in kept].count("correct") == 2
    keys = [(r["study_id"], r["kind"]) for r in kept]
    assert keys == sorted(keys, key=lambda k: (k[0], k[1] != "wrong"))


LABRAG_DIR = "labrag.pool.ft.findings-impression.chexbert14.mc"
MODEL = "medgemma-2-26b-a4b-vision"


def test_plan_finds_the_diagnostics_generations():
    labrag = LABRAG_DIR
    prompts = [
        f"train-sample/{d}/findings+impression/{labrag}/joint-simple"
        for d in ("mimic", "chexpertplus")
    ]
    model, samplings = MODEL, ["medgemma2-card", "medgemma2-card-seed2"]
    p = pairs.plan(prompts, model, samplings)
    assert p["rel"] == (
        f"pairs/train-sample/chexpertplus-mimic/findings+impression/{labrag}/"
        "joint-simple/medgemma-2-26b-a4b-vision.medgemma2-card+medgemma2-card-seed2"
    )
    prompt_rel, gens = p["candidates"]["mimic"][DROP_TP]
    assert prompt_rel == (
        f"train-sample/mimic/findings+impression/labrag-drop-tp{labrag[6:]}/"
        "joint-simple"
    )
    seed2 = f"{prompt_rel}/{model}.medgemma2-card-seed2/train"
    assert gens["medgemma2-card-seed2"] == seed2
    with pytest.raises(SystemExit, match="labrag prompts"):
        pairs.plan([p.replace(labrag, "no-context") for p in prompts], model, samplings)
    with pytest.raises(SystemExit, match="one prompt artifact per dataset"):
        pairs.plan([prompts[0], prompts[0]], model, samplings)
