"""Check sealed archive verification and paired seven-day scale arithmetic."""

# pylint: disable=protected-access

import csv
import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import report_seven_day_scale as report
from click_loss_ablation import top_k_capture
from report_holdout import _binary_metrics, _file_sha256
from train import FEATURE_FIELDS


def _write_json(path: Path, payload: dict) -> str:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return _file_sha256(path)


def _write_predictions(path: Path, labels: tuple[list[int], list[int]],
                       probabilities: tuple[list[float], list[float]],
                       changed_row: int | None = None) -> str:
    clicks, joints = labels
    click_scores, joint_scores = probabilities
    with gzip.open(path, "wt", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, delimiter="\t")
        writer.writerow(report.PREDICTION_FIELDS)
        for position, joint in enumerate(joints):
            writer.writerow((position + int(position == changed_row), clicks[position],
                             joint, repr(click_scores[position]),
                             repr(joint_scores[position])))
    return _file_sha256(path)


@pytest.fixture(name="rescore_case")
def build_rescore_case(tmp_path: Path) -> tuple[Path, dict, tuple[list[int], list[int]]]:
    clicks = [int(index % 3 == 0) for index in range(100)]
    joints = [int(index in (0, 6, 12, 21)) for index in range(100)]
    click_scores = [0.15 + 0.6 * click + index % 7 * 0.01
                    for index, click in enumerate(clicks)]
    joint_scores = [0.08 + (index % 19) * 0.025 + 0.25 * joint
                    for index, joint in enumerate(joints)]
    metric_path = tmp_path / "linear_two_head_seed_42_metrics.json"
    prediction_path = tmp_path / "linear_two_head_seed_42_predictions.tsv.gz"
    checkpoint_sha256 = "a" * 64
    config_sha256 = "b" * 64
    metrics = {
        "arm": "linear_two_head", "seed": 42, "config_sha256": config_sha256,
        "frozen_checkpoint_sha256": checkpoint_sha256,
        "parameter_count": 20, "vocabulary_size": 10,
        "unknown_category_counts": dict.fromkeys(FEATURE_FIELDS, 0),
        "test_joint": _binary_metrics(joints, joint_scores),
        "test_click": _binary_metrics(clicks, click_scores),
        "test_top_k": {
            name: top_k_capture(joints, joint_scores, fraction)
            for name, fraction in report.TOP_K_FRACTIONS.items()
        },
    }
    artifact = {
        "metrics": {"path": metric_path.name,
                    "sha256": _write_json(metric_path, metrics)},
        "predictions": {"path": prediction_path.name,
                        "sha256": _write_predictions(
                            prediction_path, (clicks, joints),
                            (click_scores, joint_scores)
                        )},
        "frozen_checkpoint_sha256": checkpoint_sha256,
    }
    return tmp_path, artifact, (clicks, joints)


def test_rescored_predictions_recompute_from_ordered_labels(rescore_case) -> None:
    directory, artifact, labels = rescore_case
    result = report._validate_rescored_run(
        directory, "linear_two_head_seed_42", artifact, "b" * 64, labels
    )
    assert result["joint"]["average_precision"] > 0
    assert result["top_k"]["1_percent"]["positives_captured"] >= 0


def test_tampered_prediction_hash_fails_before_metric_use(rescore_case) -> None:
    directory, artifact, labels = rescore_case
    with (directory / artifact["predictions"]["path"]).open("ab") as destination:
        destination.write(b"tampered")
    with pytest.raises(ValueError, match="Missing or changed"):
        report._validate_rescored_run(
            directory, "linear_two_head_seed_42", artifact, "b" * 64, labels
        )


def test_rehashed_row_order_change_is_rejected(rescore_case) -> None:
    directory, artifact, labels = rescore_case
    prediction_path = directory / artifact["predictions"]["path"]
    with gzip.open(prediction_path, "rt", encoding="utf-8", newline="") as source:
        records = list(csv.reader(source, delimiter="\t"))
    records[1][0] = "1"
    with gzip.open(prediction_path, "wt", encoding="utf-8", newline="") as destination:
        csv.writer(destination, delimiter="\t").writerows(records)
    artifact["predictions"]["sha256"] = _file_sha256(prediction_path)
    with pytest.raises(ValueError, match="order or labels"):
        report._validate_rescored_run(
            directory, "linear_two_head_seed_42", artifact, "b" * 64, labels
        )


def test_rehashed_metric_and_checkpoint_reference_changes_are_rejected(
    rescore_case,
) -> None:
    directory, artifact, labels = rescore_case
    metric_path = directory / artifact["metrics"]["path"]
    metrics = json.loads(metric_path.read_text(encoding="utf-8"))
    metrics["test_joint"]["average_precision"] = 0.99
    artifact["metrics"]["sha256"] = _write_json(metric_path, metrics)
    with pytest.raises(ValueError, match="Rescored joint"):
        report._validate_rescored_run(
            directory, "linear_two_head_seed_42", artifact, "b" * 64, labels
        )
    metrics["test_joint"] = _binary_metrics(
        labels[1], [0.08 + (index % 19) * 0.025 + 0.25 * joint
                    for index, joint in enumerate(labels[1])]
    )
    artifact["metrics"]["sha256"] = _write_json(metric_path, metrics)
    artifact["frozen_checkpoint_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="identity differs"):
        report._validate_rescored_run(
            directory, "linear_two_head_seed_42", artifact, "b" * 64, labels
        )


def test_checkpoint_bytes_are_verified_before_loading(tmp_path: Path,
                                                       monkeypatch) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"saved-weights")
    artifact = {"path": checkpoint_path.name, "sha256": _file_sha256(checkpoint_path)}
    loads = []
    fake_torch = SimpleNamespace(load=lambda *args, **kwargs: loads.append((args, kwargs)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    report._load_verified_checkpoint(tmp_path, artifact)
    assert len(loads) == 1
    checkpoint_path.write_bytes(b"changed-weights")
    with pytest.raises(ValueError, match="Missing or changed"):
        report._load_verified_checkpoint(tmp_path, artifact)
    assert len(loads) == 1


def test_checkpoint_vocabulary_checks_identity_and_unique_ids() -> None:
    checkpoint = {
        "arm": "linear_two_head", "seed": 42, "config_sha256": "a" * 64,
        "selected_epoch": 3, "feature_fields": FEATURE_FIELDS,
        "vocabulary_mappings": tuple({f"category-{index}": index + 1}
                                     for index in range(len(FEATURE_FIELDS))),
        "vocabulary_unknown_ids": (0,) * len(FEATURE_FIELDS),
    }
    assert report._checkpoint_vocabulary(
        checkpoint, "linear_two_head", 42, "a" * 64, 3
    ).size == len(FEATURE_FIELDS) + 1
    changed = {**checkpoint, "vocabulary_mappings": (
        {"category-0": 1}, {"category-1": 1},
        *checkpoint["vocabulary_mappings"][2:],
    )}
    with pytest.raises(ValueError, match="vocabulary IDs"):
        report._checkpoint_vocabulary(changed, "linear_two_head", 42, "a" * 64, 3)


def test_primary_ap_crossover_requires_positive_and_improved_gap() -> None:
    small = {
        "linear_two_head": {"joint_average_precision": [0.20, 0.21, 0.22]},
        "mmoe_3_experts": {"joint_average_precision": [0.19, 0.20, 0.21]},
    }
    large = {
        "linear_two_head": {"joint_average_precision": [0.22, 0.23, 0.24]},
        "mmoe_3_experts": {"joint_average_precision": [0.23, 0.24, 0.25]},
    }
    crossed = report.scale_comparison(small, large)
    assert crossed["met"] is True
    assert crossed["mean_small_gap"] < 0 < crossed["mean_large_gap"]
    assert crossed["log_loss_and_top_k_veto"] is False
    large["mmoe_3_experts"]["joint_average_precision"] = [0.215, 0.225, 0.235]
    assert report.scale_comparison(small, large)["met"] is False
    large["mmoe_3_experts"]["joint_average_precision"] = [0.20, 0.21, 0.22]
    assert report.scale_comparison(small, large)["met"] is False


def test_variant_aggregation_does_not_emit_raw_identifier_fields() -> None:
    runs = {}
    for arm, seed in report.RUN_ORDER:
        runs[f"{arm}_seed_{seed}"] = {
            "joint": {"average_precision": 0.2, "log_loss": 0.1},
            "click": ({"average_precision": 0.5, "log_loss": 0.6}
                      if arm != "direct_joint_mlp" else None),
            "top_k": {"1_percent": {"positives_captured": 12},
                      "5_percent": {"positives_captured": 30}},
            "parameter_count": 100, "vocabulary_size": 10,
            "unknown_category_counts": dict.fromkeys(FEATURE_FIELDS, 0),
            "uid": "raw-user-identifier", "conversion_id": "raw-conversion-identifier",
        }
    payload = json.dumps(report._variants(runs, 100))
    assert "raw-user-identifier" not in payload
    assert "raw-conversion-identifier" not in payload
