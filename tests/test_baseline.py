import gzip
import json

import pandas as pd

from labrag import prompts
from labrag.stages import baseline


def test_rexgradient_upstream_id_is_the_study_instance_uid():
    to_upstream = baseline.MODELS["cxrmate-2"]["upstream_id"]["rexgradient"]
    assert to_upstream("pGRDN1_aGRDN2_s1.2.826.0.1") == "1.2.826.0.1"


def test_parity_counts_exact_sections_apart_for_sampled_studies(tmp_path):
    published = tmp_path / "published.csv"
    pd.DataFrame(
        {
            "findings": ["Clear.", "Effusion.", "Clear."],
            "impression": ["Normal.", "Effusion.", "Normal."],
            "study_id": ["1", "2", "3"],
        }
    ).to_csv(published, index=False)
    generated = pd.DataFrame(
        {
            "study_id": ["3", "1", "2"],
            "findings": ["Clear.", "Clear.", "Edema."],
            "impression": ["", "Normal.", "Effusion."],
            "n_images": ["2", "6", "1"],
        }
    ).set_index("study_id")
    assert baseline.parity(generated, published, max_images=5) == {
        "published": "published.csv",
        "all_images": {
            "n": 2,
            "findings_equal": 1,
            "impression_equal": 1,
            "both_equal": 0,
        },
        "sampled": {
            "n": 1,
            "findings_equal": 1,
            "impression_equal": 1,
            "both_equal": 1,
        },
    }


def test_write_context_takes_the_labels_and_examples_block_as_the_prompt_shows_them(
    tmp_path,
):
    name = "joint-simple-negatives-indication-prior-changes-image"
    version = prompts.load(name)
    examples = [
        ("Findings: Big heart. Impression: Cardiomegaly.", ["Cardiomegaly"]),
        ("Findings: Clear. Impression: Normal.", []),
    ]
    messages = prompts.render(
        version, examples, ["Cardiomegaly"], indication="Cough.", prior=""
    )
    prompt_dir = tmp_path / name
    prompt_dir.mkdir()
    record = {"study_id": "pGRDN1_aGRDN2_s1.2.3", "messages": messages}
    with gzip.open(prompt_dir / "prompts.jsonl.gz", "wt") as f:
        f.write(json.dumps({**record, "labels": ["Cardiomegaly"]}) + "\n")
        f.write(json.dumps({**record, "study_id": "pGRDN1_aGRDN3_s4.5", "labels": []}))
    out = tmp_path / "context.jsonl"
    assert (
        baseline.write_context(prompt_dir, "cxrmate-2", "rexgradient", out, True) == 2
    )
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0] == {
        "study_id": "1.2.3",
        "labels": "Cardiomegaly",
        "retrieved": "Example: 1\nLabel: Cardiomegaly\n"
        "Findings: Big heart. Impression: Cardiomegaly.\n\n"
        f"Example: 2\nLabel: {prompts.NO_POSITIVE}\n"
        "Findings: Clear. Impression: Normal.",
    }
    assert rows[1]["labels"] == prompts.NO_POSITIVE
    baseline.write_context(prompt_dir, "cxrmate-2", "rexgradient", out, False)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[1] == {"study_id": "4.5", "labels": None, "retrieved": None}
