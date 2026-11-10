"""Checks that the fixed holdout evaluation refuses mismatched lineage."""

import csv
import gzip
import json
from pathlib import Path

import pytest

import evaluate_holdout as evaluation
import holdout
import spike
from train import Impression


def reference_artifacts(directory: Path, click_scores: list[float] | None) -> dict:
    metric_hash = spike.atomic_write_json(directory / "metrics.json", {"best_epoch": 3})
    prediction_hash = spike.atomic_write_tsv_gzip(
        directory / "predictions.tsv.gz",
        ("split", "row_index", "joint_probability", "click_probability"),
        (("validation", index, repr(joint),
          repr(click_scores[index]) if click_scores is not None else "")
         for index, joint in enumerate((0.1, 0.2))),
    )
    return {
        "metrics": {"path": "metrics.json", "sha256": metric_hash},
        "predictions": {"path": "predictions.tsv.gz", "sha256": prediction_hash},
    }


@pytest.mark.parametrize("click_scores", [[0.5, 0.6], None])
def test_validation_reproduction_checks_predictions_and_epoch(
    tmp_path: Path, click_scores: list[float] | None,
) -> None:
    artifacts = reference_artifacts(tmp_path, click_scores)
    match = evaluation.verify_reproduced_validation(
        tmp_path, artifacts, 3, [0.1, 0.2], click_scores,
    )
    assert match["maximum_absolute_joint_difference"] == 0.0
    with pytest.raises(ValueError, match="epoch"):
        evaluation.verify_reproduced_validation(
            tmp_path, artifacts, 2, [0.1, 0.2], click_scores,
        )
    with pytest.raises(ValueError, match="did not reproduce"):
        evaluation.verify_reproduced_validation(
            tmp_path, artifacts, 3, [0.1, 0.21], click_scores,
        )


def test_validation_reproduction_rejects_changed_archive(tmp_path: Path) -> None:
    artifacts = reference_artifacts(tmp_path, [0.5, 0.6])
    with gzip.open(tmp_path / "predictions.tsv.gz", "wt", encoding="utf-8") as output:
        output.write("altered\n")
    with pytest.raises(ValueError, match="hash differs"):
        evaluation.verify_reproduced_validation(
            tmp_path, artifacts, 3, [0.1, 0.2], [0.5, 0.6],
        )


def test_ablation_context_rejects_changed_validation_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(evaluation, "ABLATION_VOLUME", tmp_path)
    row = Impression(10, tuple("a" for _ in range(10)), 1, 1, "")
    context_hash = spike.atomic_write_tsv_gzip(
        tmp_path / "validation_rows.tsv.gz",
        ("row_index", "timestamp", "click", "joint", *evaluation.FEATURE_FIELDS),
        [(0, 10, 1, 1, *("a" for _ in range(10)))],
    )
    manifest_hash = spike.atomic_write_json(tmp_path / "manifest.json", {
        "config_sha256": evaluation.ABLATION_CONFIG_SHA256,
        "config": {"source_gzip_sha256": "source", "original_sample_gzip_sha256":
                   evaluation.LARGE_SAMPLE_SHA256, "features": list(evaluation.FEATURE_FIELDS),
                   "validation_rows": 1},
        "validation_rows_sha256": context_hash,
    })
    evaluation.verify_ablation_validation_context(manifest_hash, [row], "source")
    with pytest.raises(ValueError, match="context differs"):
        evaluation.verify_ablation_validation_context(
            manifest_hash, [Impression(11, row.categories, 1, 1, "")], "source"
        )


def test_locked_holdout_checks_hash_and_late_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_path = tmp_path / "holdout.tsv.gz"
    header = (
        "timestamp", "click", "conversion", "conversion_id", "uid",
        "conversion_timestamp", *evaluation.FEATURE_FIELDS,
    )
    with gzip.open(sample_path, "wt", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t")
        writer.writerow(header)
        writer.writerow((100, 1, 1, "", "", 101, *("a" for _ in range(10))))
        writer.writerow((101, 0, 0, "", "", -1, *("b" for _ in range(10))))
    manifest_path = tmp_path / "manifest.json"
    monkeypatch.setattr(holdout, "HOLDOUT_PATH", sample_path)
    monkeypatch.setattr(holdout, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(holdout, "HOLDOUT_ROWS", 2)
    manifest = {
        "source_revision": evaluation.SOURCE_REVISION,
        "source_gzip_sha256": "source",
        "original_sample_gzip_sha256": evaluation.LARGE_SAMPLE_SHA256,
        "late_window_start_seconds": 100,
        "holdout_rows": 2,
        "holdout_path": str(sample_path),
        "holdout_gzip_sha256": evaluation.sha256_file(sample_path),
        "click_positive_rows": 1,
        "joint_positive_rows": 1,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    manifest_hash = evaluation.sha256_file(manifest_path)
    rows, _ = evaluation.read_locked_holdout(manifest_hash, "source", 100)
    assert [row.joint for row in rows] == [1, 0]
    with pytest.raises(ValueError, match="lineage or time window"):
        evaluation.read_locked_holdout(manifest_hash, "source", 101)


def test_projected_requested_resource_spend_fits_budget() -> None:
    assert 0 < evaluation.projected_requested_resource_usd() < 20


def test_summary_uses_three_paired_seeds_and_records_cost(tmp_path: Path) -> None:
    completed = {}
    for arm in evaluation.ARMS:
        for seed in evaluation.LARGE_SEEDS:
            key = f"{arm}_seed_{seed}"
            average_precision = 0.3 if arm == "mmoe_click_weight_0p25" else 0.2
            log_loss = 0.1 if arm == "mmoe_click_weight_0p25" else 0.2
            spike.atomic_write_json(tmp_path / f"{key}.json", {
                "holdout_joint": {"average_precision": average_precision,
                                  "log_loss": log_loss},
                "holdout_click": None, "top_k": {},
                "validation_reproduction": {},
                "remote_wall_seconds_before_archive": 1.0,
                "process_peak_rss_mib_at_run_end": 100.0,
                "estimated_compute_usd_before_archive": 0.01,
            })
            completed[key] = {"metrics": {"path": f"{key}.json"}}
    summary = evaluation.summarize_completed_runs(tmp_path, completed)
    assert summary["criterion_met"] is True
    assert summary["estimated_compute_usd_before_archive"] == pytest.approx(0.09)
    assert "volume commit" in summary["estimated_compute_scope"]
