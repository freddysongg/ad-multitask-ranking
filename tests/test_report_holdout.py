"""Archive verification tests for the locked holdout report."""

import csv
import gzip
import hashlib
import json
import subprocess
import sys

import pytest

import report_holdout as report
from click_loss_ablation import top_k_capture
from evaluate_holdout import ARMS, LARGE_SEEDS, SOURCE_REVISION
from report_holdout import _binary_metrics, _file_sha256


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return _file_sha256(path)


def _write_gzip(path, fields, records):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, delimiter="\t")
        writer.writerow(fields)
        writer.writerows(records)
    return _file_sha256(path)


@pytest.fixture(name="synthetic_archive")
def build_synthetic_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "EXPECTED_HOLDOUT_ROWS", 5)
    click_labels = [0, 1, 1, 1, 0]
    joint_labels = [0, 1, 0, 1, 0]
    holdout_path = tmp_path / "holdout.tsv.gz"
    holdout_hash = _write_gzip(
        holdout_path, ("timestamp", "click", "conversion"),
        [(2_269_327 + index, click, joint)
         for index, (click, joint) in enumerate(zip(click_labels, joint_labels))],
    )
    config = {
        "arms": list(ARMS), "seeds": list(LARGE_SEEDS),
        "holdout_rows": 5, "training_rows": 3_000_000, "validation_rows": 150_001,
        "source_revision": SOURCE_REVISION, "source_gzip_sha256": "a" * 64,
        "holdout_manifest_sha256": "b" * 64, "holdout_gzip_sha256": holdout_hash,
        "split_boundaries_seconds": [1_848_783, 2_269_327],
        "reproduction_tolerance": 1e-6,
    }
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    run_directory = tmp_path / config_hash[:16]
    run_directory.mkdir()
    _write_json(run_directory / "manifest.json", {"config": config,
                                                  "config_sha256": config_hash})
    completed = {}
    variants = {}
    for arm_index, arm in enumerate(ARMS):
        variants[arm] = {"runs": {}}
        arm_metrics = []
        for seed in LARGE_SEEDS:
            key = f"{arm}_seed_{seed}"
            joint_scores = [0.1, 0.8 - arm_index * 0.03 + (seed - 42) * 0.001,
                            0.3, 0.7 - arm_index * 0.03 + (seed - 42) * 0.001, 0.05]
            click_scores = [0.1, 0.8, 0.7, 0.9, 0.05] if arm != "direct_joint_mlp" else None
            metrics = {
                "arm": arm, "seed": seed, "config_sha256": config_hash,
                "holdout_manifest_sha256": config["holdout_manifest_sha256"],
                "holdout_gzip_sha256": holdout_hash,
                "holdout_rows": 5, "training_rows": 3_000_000,
                "validation_rows": 150_001, "best_epoch": 2,
                "validation_reproduction": {
                    "best_epoch": 2, "validation_rows": 150_001, "tolerance": 1e-6,
                    "maximum_absolute_joint_difference": 0,
                    "maximum_absolute_click_difference": 0,
                },
                "holdout_joint": _binary_metrics(joint_labels, joint_scores),
                "holdout_click": (_binary_metrics(click_labels, click_scores)
                                  if click_scores is not None else None),
                "top_k": {budget: top_k_capture(joint_labels, joint_scores, fraction)
                          for budget, fraction in report.TOP_K_FRACTIONS.items()},
            }
            metric_name = f"{key}_metrics.json"
            prediction_name = f"{key}_predictions.tsv.gz"
            metric_hash = _write_json(run_directory / metric_name, metrics)
            prediction_hash = _write_gzip(
                run_directory / prediction_name,
                ("row_index", "joint_probability", "click_probability"),
                [(index, repr(score), repr(click_scores[index])
                  if click_scores is not None else "")
                 for index, score in enumerate(joint_scores)],
            )
            completed[key] = {
                "metrics": {"path": metric_name, "sha256": metric_hash},
                "predictions": {"path": prediction_name, "sha256": prediction_hash},
            }
            variants[arm]["runs"][str(seed)] = {
                "holdout_joint": metrics["holdout_joint"],
                "top_k": metrics["top_k"],
            }
            arm_metrics.append(metrics)
        variants[arm]["mean_joint_average_precision"] = sum(
            run["holdout_joint"]["average_precision"] for run in arm_metrics
        ) / len(arm_metrics)
        variants[arm]["mean_joint_log_loss"] = sum(
            run["holdout_joint"]["log_loss"] for run in arm_metrics
        ) / len(arm_metrics)
    _write_json(run_directory / "index.json", {
        "status": "complete", "config_sha256": config_hash, "completed": completed,
    })
    candidate = variants[ARMS[0]]
    criterion_met = all(
        candidate["mean_joint_average_precision"] > variants[arm]["mean_joint_average_precision"]
        and candidate["mean_joint_log_loss"] <= variants[arm]["mean_joint_log_loss"]
        for arm in ARMS[1:]
    )
    _write_json(run_directory / "summary.json", {
        "variants": variants, "criterion_met": criterion_met,
        "predeclared_descriptive_criterion": "synthetic criterion",
    })
    return run_directory, holdout_path


def test_complete_archive_recalculates_paired_results(synthetic_archive):
    run_directory, holdout_path = synthetic_archive
    payload = report.extract_holdout_payload(run_directory, holdout_path)
    assert payload["holdout"]["rows"] == 5
    assert payload["holdout"]["joint_positives"] == 2
    assert set(payload["variants"]) == set(ARMS)
    assert len(payload["paired_candidate_minus_control"][ARMS[1]][
        "joint_average_precision"]) == 3


def test_changed_prediction_hash_is_rejected(synthetic_archive):
    run_directory, holdout_path = synthetic_archive
    prediction_path = run_directory / f"{ARMS[0]}_seed_42_predictions.tsv.gz"
    prediction_path.write_bytes(prediction_path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="changed evaluation artifact"):
        report.extract_holdout_payload(run_directory, holdout_path)


def test_rehashed_false_metric_is_rejected(synthetic_archive):
    run_directory, holdout_path = synthetic_archive
    index_path = run_directory / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    key = f"{ARMS[0]}_seed_42"
    metric_path = run_directory / index["completed"][key]["metrics"]["path"]
    metrics = json.loads(metric_path.read_text(encoding="utf-8"))
    metrics["holdout_joint"]["average_precision"] -= 0.1
    index["completed"][key]["metrics"]["sha256"] = _write_json(metric_path, metrics)
    _write_json(index_path, index)
    with pytest.raises(ValueError, match="Joint metrics differ"):
        report.extract_holdout_payload(run_directory, holdout_path)


def test_changed_holdout_context_is_rejected(synthetic_archive):
    run_directory, holdout_path = synthetic_archive
    _write_gzip(holdout_path, ("timestamp", "click", "conversion"),
                [(2_269_327 + index, 0, 0) for index in range(5)])
    with pytest.raises(ValueError, match="Holdout source bytes differ"):
        report.extract_holdout_payload(run_directory, holdout_path)


def test_missing_run_is_rejected(synthetic_archive):
    run_directory, holdout_path = synthetic_archive
    index_path = run_directory / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["completed"].pop(f"{ARMS[2]}_seed_44")
    _write_json(index_path, index)
    with pytest.raises(ValueError, match="incomplete or changed"):
        report.extract_holdout_payload(run_directory, holdout_path)


def test_artifact_path_escape_is_rejected(synthetic_archive):
    run_directory, holdout_path = synthetic_archive
    index_path = run_directory / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["completed"][f"{ARMS[0]}_seed_42"]["metrics"]["path"] = "../outside.json"
    _write_json(index_path, index)
    with pytest.raises(ValueError, match="path escapes run"):
        report.extract_holdout_payload(run_directory, holdout_path)


def test_plot_module_imports_without_training_modules():
    source = """
import builtins
original_import = builtins.__import__
def block_training_modules(name, *args, **kwargs):
    if name.split('.')[0] in {'click_loss_ablation', 'diagnose_spike',
                              'evaluate_holdout', 'train', 'spike', 'models'}:
        raise ImportError('training module unavailable in plot image')
    return original_import(name, *args, **kwargs)
builtins.__import__ = block_training_modules
import report_holdout
"""
    result = subprocess.run([sys.executable, "-c", source], capture_output=True,
                            text=True, check=False)
    assert result.returncode == 0, result.stderr
