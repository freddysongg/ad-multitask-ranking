"""Check fixed-data click-loss ablation contracts without cloud training."""

import csv
import gzip
import json
from types import SimpleNamespace

import pytest

import click_loss_ablation as ablation
import spike
from train import FEATURE_FIELDS, Impression, LARGE_SEEDS, SOURCE_REVISION


def make_impression(timestamp: int, click: int, joint: int) -> Impression:
    return Impression(
        timestamp, tuple(f"field-{position}-{timestamp}" for position in range(10)),
        click, joint, "-1", "user", timestamp + 1 if joint else -1,
    )


def create_reference(tmp_path):
    reference = tmp_path / "reference"
    reference.mkdir()
    splits = {
        "validation": [make_impression(11, 1, 1), make_impression(12, 0, 0)],
        "test": [make_impression(20, 0, 0)],
    }
    sampling = {
        "source_gzip_sha256": "source",
        "additional_train_gzip_sha256": "additional",
        "original_evaluation_rows_sha256": "evaluation",
        "split_boundaries_seconds": [10, 15],
    }
    code_hashes = {name: name for name in ("models.py", "train.py", "spike.py")}
    context_hash = spike.atomic_write_tsv_gzip(
        reference / "evaluation_rows.tsv.gz",
        ("split", "row_index", "timestamp", "click", "joint", *FEATURE_FIELDS),
        ((split_name, index, row.timestamp, row.click, row.joint, *row.categories)
         for split_name, members in splits.items()
         for index, row in enumerate(members)),
    )
    config = {
        "source_revision": SOURCE_REVISION,
        "source_gzip_sha256": sampling["source_gzip_sha256"],
        "original_sample_gzip_sha256": ablation.LARGE_SAMPLE_SHA256,
        "additional_train_gzip_sha256": sampling["additional_train_gzip_sha256"],
        "original_evaluation_rows_sha256": sampling["original_evaluation_rows_sha256"],
        "split_boundaries_seconds": sampling["split_boundaries_seconds"],
        "features": list(FEATURE_FIELDS),
        "code_sha256": code_hashes,
    }
    manifest_hash = spike.atomic_write_json(reference / "manifest.json", {
        "config_sha256": ablation.REFERENCE_CONFIG_SHA256,
        "config": config,
        "evaluation_rows_tsv_gzip_sha256": context_hash,
    })
    return reference, manifest_hash, sampling, splits, code_hashes


def test_objective_weight_and_factorization_are_explicit() -> None:
    assert ablation.factorized_joint_probability(0.4, 0.25) == pytest.approx(0.1)
    assert ablation.combine_task_losses(0.15, 0.6, 0.0) == pytest.approx(0.15)
    assert ablation.combine_task_losses(0.15, 0.6, 0.25) == pytest.approx(0.3)
    assert ablation.combine_task_losses(0.15, 0.6, 1.0) == pytest.approx(0.75)
    with pytest.raises(ValueError, match="Unsupported"):
        ablation.combine_task_losses(0.15, 0.6, 0.5)
    assert ablation.RUN_ORDER[0] == (1.0, 42)
    assert len(ablation.EXPECTED_RUN_KEYS) == 9


def test_top_k_capture_uses_ceiling_and_stable_ties() -> None:
    labels = [0] * 101
    labels[0] = 1
    labels[1] = 1
    scores = [0.5] * 101
    one = ablation.top_k_capture(labels, scores, 0.01)
    five = ablation.top_k_capture(labels, scores, 0.05)
    assert (one["k"], one["positives_captured"]) == (2, 2)
    assert (five["k"], five["positives_captured"]) == (6, 2)
    assert five["recall"] == 1
    with pytest.raises(ValueError, match="aligned"):
        ablation.top_k_capture(labels, scores[:-1], 0.05)


def test_reference_identity_and_order_reject_drift(tmp_path) -> None:
    reference, manifest_hash, sampling, splits, code_hashes = create_reference(tmp_path)
    result = ablation.verify_reference_alignment(
        reference, manifest_hash, sampling, splits, code_hashes
    )
    assert result["features"] == list(FEATURE_FIELDS)
    changed_sampling = {**sampling, "source_gzip_sha256": "changed"}
    with pytest.raises(ValueError, match="source_gzip_sha256"):
        ablation.verify_reference_alignment(
            reference, manifest_hash, changed_sampling, splits, code_hashes
        )
    switched = {**splits, "validation": list(reversed(splits["validation"]))}
    with pytest.raises(ValueError, match="row order"):
        ablation.verify_reference_alignment(
            reference, manifest_hash, sampling, switched, code_hashes
        )
    changed_code = {**code_hashes, "models.py": "changed"}
    with pytest.raises(ValueError, match="model code"):
        ablation.verify_reference_alignment(
            reference, manifest_hash, sampling, splits, changed_code
        )


def test_unit_weight_reproduction_checks_saved_predictions(tmp_path) -> None:
    metric_path = tmp_path / "old_metrics.json"
    metric_hash = spike.atomic_write_json(metric_path, {
        "best_epoch": 2,
        "epoch_history": [
            {"epoch": 1, "validation_joint_bce": 0.3},
            {"epoch": 2, "validation_joint_bce": 0.2},
        ],
    })
    prediction_path = tmp_path / "old_predictions.tsv.gz"
    prediction_hash = spike.atomic_write_tsv_gzip(
        prediction_path,
        ("split", "row_index", "joint_probability", "click_probability"),
        (("validation", 0, 0.1, 0.4), ("validation", 1, 0.2, 0.5),
         ("test", 0, 0.9, 0.9)),
    )
    artifacts = {
        "metrics": {"path": metric_path.name, "sha256": metric_hash},
        "predictions": {"path": prediction_path.name, "sha256": prediction_hash},
    }
    new_metrics = {
        "best_epoch": 1,
        "epoch_history": [
            {"epoch": 1, "validation_joint_bce": 0.31},
            {"epoch": 2, "validation_joint_bce": 0.21},
        ],
    }
    differences = ablation.compare_reference_predictions(
        tmp_path, artifacts, new_metrics, [0.4, 0.5], [0.1, 0.2]
    )
    assert differences["maximum_absolute_joint_difference"] == 0
    assert differences["first_tolerance_exceeding_validation_row_index"] is None
    assert differences["new_best_epoch"] == 1
    assert differences["archived_best_epoch"] == 2
    assert differences["per_epoch_joint_validation_bce"] == [
        {"epoch": 1, "new_validation_joint_bce": 0.31,
         "archived_validation_joint_bce": 0.3},
        {"epoch": 2, "new_validation_joint_bce": 0.21,
         "archived_validation_joint_bce": 0.2},
    ]
    with pytest.raises(ValueError, match="did not reproduce") as failure:
        ablation.compare_reference_predictions(
            tmp_path, artifacts, new_metrics, [0.4, 0.5], [0.1, 0.3]
        )
    reported = json.loads(str(failure.value).split(": ", 1)[1])
    assert reported["maximum_absolute_click_difference"] == 0
    assert reported["maximum_absolute_joint_difference"] == pytest.approx(0.1)
    assert reported["first_tolerance_exceeding_validation_row_index"] == 1
    assert reported["new_best_epoch"] == 1
    assert reported["archived_best_epoch"] == 2
    prediction_path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash differs"):
        ablation.compare_reference_predictions(
            tmp_path, artifacts, new_metrics, [0.4, 0.5], [0.1, 0.2]
        )


def test_resume_preserves_validation_only_archive(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ablation, "volume", SimpleNamespace(commit=lambda: None))
    rows = [make_impression(11, 1, 1), make_impression(12, 0, 0)]
    config = {"source": "fixed", "weights": ["1", "0", "0.25"]}
    index = ablation.prepare_ablation_record(tmp_path, "config-hash", config, rows)
    assert index == {"config_sha256": "config-hash", "status": "in_progress",
                     "completed": {}}
    with gzip.open(tmp_path / "validation_rows.tsv.gz", "rt", encoding="utf-8") as source:
        archived = list(csv.DictReader(source, delimiter="\t"))
    assert [record["row_index"] for record in archived] == ["0", "1"]
    assert all("split" not in record and "uid" not in record for record in archived)
    assert all("test" not in record for record in archived)
    assert ablation.prepare_ablation_record(tmp_path, "config-hash", config, rows) == index
    with pytest.raises(ValueError, match="manifest differs"):
        ablation.prepare_ablation_record(tmp_path, "config-hash", {"source": "other"}, rows)
    with pytest.raises(ValueError, match="manifest differs"):
        ablation.prepare_ablation_record(tmp_path, "other-hash", config, rows)
    (tmp_path / "validation_rows.tsv.gz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash differs"):
        ablation.prepare_ablation_record(tmp_path, "config-hash", config, rows)


def test_summary_aggregates_only_validation_metrics(tmp_path) -> None:
    completed = {}
    for click_weight in ablation.WEIGHTS:
        for seed in LARGE_SEEDS:
            key = ablation.run_key(click_weight, seed)
            name = f"{key}.json"
            spike.atomic_write_json(tmp_path / name, {
                "validation_click": {"average_precision": 0.4, "log_loss": 0.6},
                "validation_joint": {"average_precision": seed / 1000,
                                     "log_loss": 0.1},
                "top_k": {"1_percent": {"positives_captured": seed}},
                "best_epoch": 2,
                "training_seconds": 1.0,
            })
            completed[key] = {"metrics": {"path": name}}
    summary = ablation.summarize_ablation_runs(tmp_path, completed)
    assert summary["variants"]["0.25"]["aggregate"]["validation_joint"][
        "average_precision"
    ]["mean"] == pytest.approx(0.043)
    assert "test" not in json.dumps(summary)
    assert "exploratory" in summary["selection_scope"]
