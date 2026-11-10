"""Archived validation evidence for the click-loss ablation report."""

import csv
import gzip
import hashlib
import json
from itertools import islice
from pathlib import Path

import pytest

from report_click_loss_ablation import (
    ABLATION_RUN, RESULTS, SEEDS, extract_click_loss_ablation_payload,
)


def test_report_regenerates_from_archived_sources() -> None:
    """Saved figures and metrics must remain tied to the complete nine-run archive."""
    report_path = RESULTS / "click_loss_ablation_comparison.json"
    saved = json.loads(report_path.read_text())
    regenerated = extract_click_loss_ablation_payload()
    assert saved == regenerated
    assert set(saved["weights"]) == {"0", "0.25", "1"}
    assert saved["validation"] == {
        "rows": 150001, "joint_positives": 7217,
        "k": {"1_percent": 1501, "5_percent": 7501},
    }
    assert saved["weights"]["0.25"]["validation_joint"]["average_precision"][
        "mean"
    ] == pytest.approx(0.2753551446760493)
    assert saved["weights"]["0.25"]["paired_vs_unit"]["captured"] == {
        "1_percent": [-12, -4, 23], "5_percent": [-9, 17, 4],
    }
    assert all(delta < 0 for delta in saved["weights"]["0.25"][
        "paired_vs_unit"
    ]["log_loss"])
    assert saved["provenance"]["failed_probe_app"] == "ap-gKvVBw6YdnyOg1casvr7M5"
    assert "cause unresolved" in saved["scope"]["failed_probe"]
    assert "no click-label identification" in saved["scope"]["lambda_zero"]
    assert "test_joint" not in repr(saved)
    assert "test_click" not in repr(saved)


def test_source_hashes_and_unit_weight_reproduction() -> None:
    """Recheck archived bytes and exact prediction equality against the prior MMoE."""
    index = json.loads((ABLATION_RUN / "index.json").read_text())
    reference = RESULTS / "spike_3m" / "16367838e41322d7"
    reference_index = json.loads((reference / "index.json").read_text())
    for artifacts in index["completed"].values():
        for descriptor in artifacts.values():
            artifact_path = ABLATION_RUN / descriptor["path"]
            assert hashlib.sha256(artifact_path.read_bytes()).hexdigest() == descriptor["sha256"]
    for seed in SEEDS:
        current = ABLATION_RUN / index["completed"][f"click_weight_1_seed_{seed}"][
            "predictions"
        ]["path"]
        archived_descriptor = reference_index["completed"][f"mmoe_3_experts_seed_{seed}"][
            "predictions"
        ]
        archived = reference / archived_descriptor["path"]
        assert hashlib.sha256(archived.read_bytes()).hexdigest() == archived_descriptor["sha256"]
        with gzip.open(current, "rt", encoding="utf-8", newline="") as new_source, \
                gzip.open(archived, "rt", encoding="utf-8", newline="") as old_source:
            new_rows = csv.DictReader(new_source, delimiter="\t")
            old_rows = csv.DictReader(old_source, delimiter="\t")
            count = 0
            for new, old in zip(new_rows, islice(old_rows, 150001), strict=True):
                assert new == old
                assert new["split"] == "validation"
                count += 1
            assert count == 150001


def test_changed_source_is_rejected(tmp_path: Path) -> None:
    """The report must reject a changed run even if its index is untouched."""
    altered_run = tmp_path / ABLATION_RUN.name
    altered_run.mkdir()
    for source in ABLATION_RUN.iterdir():
        (altered_run / source.name).symlink_to(source)
    changed_name = "click_weight_0p25_seed_42_metrics.json"
    (altered_run / changed_name).unlink()
    (altered_run / changed_name).write_text("{}\n")
    with pytest.raises(ValueError, match="hash|changed"):
        extract_click_loss_ablation_payload(altered_run)


def test_changed_category_is_rejected_after_manifest_rehash(tmp_path: Path) -> None:
    """A locally rehashed context still must match the pinned evaluation rows."""
    altered_run = tmp_path / ABLATION_RUN.name
    altered_run.mkdir()
    for source in ABLATION_RUN.iterdir():
        (altered_run / source.name).symlink_to(source)
    context_path = altered_run / "validation_rows.tsv.gz"
    context_path.unlink()
    with gzip.open(ABLATION_RUN / context_path.name, "rt", encoding="utf-8") as source, \
            gzip.open(context_path, "wt", encoding="utf-8") as target:
        for line_number, line in enumerate(source):
            if line_number == 1:
                fields = line.rstrip("\n").split("\t")
                fields[5] = "tampered-category"
                line = "\t".join(fields) + "\n"
            target.write(line)
    manifest_path = altered_run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_path.unlink()
    manifest["validation_rows_sha256"] = hashlib.sha256(context_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="validation rows.*archived reference"):
        extract_click_loss_ablation_payload(altered_run)
