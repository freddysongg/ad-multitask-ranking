"""Check the durable fixed-evaluation spike records."""

import csv
import gzip
import hashlib
import json
from types import SimpleNamespace

import pytest

import spike
from spike import (
    atomic_write_json, atomic_write_tsv_gzip, load_spike_index,
    ordered_evaluation_fingerprint, prepare_spike_record,
    summarize_saved_spike_runs, validate_spike_inputs,
)
from train import (
    FEATURE_FIELDS, LARGE_SAMPLE_ROWS, SOURCE_REVISION, Impression,
    TrainingSample, read_sample, training_sample,
)

def test_spike_evaluation_fingerprint_detects_row_changes(tmp_path) -> None:
    sample_path = tmp_path / "sample.tsv.gz"
    header = ("timestamp", "click", "conversion", "conversion_id", "uid",
              "conversion_timestamp", *FEATURE_FIELDS)
    rows = [
        ("1", "0", "0", "-1", "a", "-1", *("x",) * len(FEATURE_FIELDS)),
        ("10", "1", "1", "c", "b", "12", *("y",) * len(FEATURE_FIELDS)),
        ("11", "0", "0", "-1", "c", "-1", *("z",) * len(FEATURE_FIELDS)),
    ]
    with gzip.open(sample_path, "wt", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    expected = hashlib.sha256(
        "".join("\t".join(row) + "\n" for row in rows[1:]).encode("utf-8")
    ).hexdigest()
    assert ordered_evaluation_fingerprint(sample_path, 10) == (expected, 2)
    with sample_path.open("rb") as compressed:
        sample_hash = hashlib.file_digest(compressed, "sha256").hexdigest()
    sample = TrainingSample(sample_path, sample_hash, 3, (42,), tmp_path / "unused.json")
    assert len(read_sample(sample)[0]) == 3
    with pytest.raises(ValueError, match="SHA256"):
        read_sample(TrainingSample(sample_path, "0" * 64, 3, (42,), sample.result_path))


def test_spike_rejects_changed_evaluation_fingerprint_and_labels() -> None:
    splits = {
        name: [Impression(index, (name,) * len(FEATURE_FIELDS), 1, 1, name)]
        for index, name in enumerate(("train", "validation", "test"))
    }
    sample_audit = {
        "source_revision": SOURCE_REVISION,
        "split_boundaries_seconds": [1, 2],
        "splits": {
            name: {"rows": 1, "click": 1, "joint": 1} for name in splits
        },
    }
    source_audit = {
        "source_revision": SOURCE_REVISION,
        "source_gzip_sha256": "source-hash",
        "published_conversion_count_reconciliation": {"status": "unresolved"},
    }
    sampling = {
        "original_sample_gzip_sha256": training_sample(LARGE_SAMPLE_ROWS).sha256,
        "original_sample_rows": LARGE_SAMPLE_ROWS,
        "original_train_rows": 1,
        "original_evaluation_rows": 2,
        "original_evaluation_rows_sha256": "eval-hash",
        "expanded_train_rows": 3_000_000,
        "additional_train_rows": 2_999_999,
        "source_gzip_sha256": "source-hash",
        "source_revision": SOURCE_REVISION,
        "split_boundaries_seconds": [1, 2],
        "feature_inputs": list(FEATURE_FIELDS),
    }
    audits = {"sampling": sampling, "source": source_audit, "sample": sample_audit}
    validate_spike_inputs(audits, ("eval-hash", 2), (1, 2), splits)
    sampling["original_evaluation_rows_sha256"] = "changed"
    with pytest.raises(ValueError, match="original_evaluation_rows_sha256"):
        validate_spike_inputs(audits, ("eval-hash", 2), (1, 2), splits)
    sampling["original_evaluation_rows_sha256"] = "eval-hash"
    splits["test"][0] = Impression(2, ("test",) * len(FEATURE_FIELDS), 0, 0, "-1")
    with pytest.raises(ValueError, match="Original test rows or labels changed"):
        validate_spike_inputs(audits, ("eval-hash", 2), (1, 2), splits)


def test_spike_prediction_archive_round_trip_and_partial_resume(tmp_path) -> None:
    evaluation_path = tmp_path / "evaluation_rows.tsv.gz"
    prediction_path = tmp_path / "mmoe_seed_42_predictions.tsv.gz"
    evaluation_hash = atomic_write_tsv_gzip(
        evaluation_path, ("split", "row_index", "joint"),
        (("validation", 0, 0), ("validation", 1, 1)),
    )
    prediction_hash = atomic_write_tsv_gzip(
        prediction_path, ("split", "row_index", "joint_probability"),
        (("validation", 0, 0.1), ("validation", 1, 0.9)),
    )
    with gzip.open(evaluation_path, "rt", encoding="utf-8") as source:
        labels = [int(row["joint"]) for row in csv.DictReader(source, delimiter="\t")]
    with gzip.open(prediction_path, "rt", encoding="utf-8") as source:
        scores = [float(row["joint_probability"])
                  for row in csv.DictReader(source, delimiter="\t")]
    assert labels == [0, 1]
    assert scores == [0.1, 0.9]
    assert sum((label - score) ** 2 for label, score in zip(labels, scores)) / 2 == (
        pytest.approx(0.01)
    )
    metric_path = tmp_path / "mmoe_seed_42_metrics.json"
    metric_hash = atomic_write_json(metric_path, {"validation_joint": {"brier_score": 0.01}})
    index = {
        "config_sha256": "config-hash",
        "status": "in_progress",
        "completed": {
            "mmoe_seed_42": {
                "metrics": {"path": metric_path.name, "sha256": metric_hash},
                "predictions": {"path": prediction_path.name, "sha256": prediction_hash},
            },
        },
    }
    atomic_write_json(tmp_path / "index.json", index)
    assert load_spike_index(tmp_path, "config-hash") == index
    assert json.loads(metric_path.read_text())["validation_joint"]["brier_score"] == (
        pytest.approx(0.01)
    )
    assert len(evaluation_hash) == 64
    with pytest.raises(ValueError, match="configuration"):
        load_spike_index(tmp_path, "different")
    prediction_path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash differs"):
        load_spike_index(tmp_path, "config-hash")


def test_spike_context_keeps_diagnostics_without_raw_ids(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(spike, "volume", SimpleNamespace(commit=lambda: None))
    splits = {
        "validation": [Impression(
            10, ("campaign-a",) * len(FEATURE_FIELDS), 1, 1, "conversion-id",
            "seen-user", 15,
        )],
        "test": [Impression(
            20, ("campaign-b",) * len(FEATURE_FIELDS), 0, 0, "other-id",
            "unseen-user", -1,
        )],
    }
    index = prepare_spike_record(tmp_path, "config-hash", {"feature": "test"},
                                 splits, {"seen-user"})
    assert index["status"] == "in_progress"
    with gzip.open(tmp_path / "evaluation_rows.tsv.gz", "rt", encoding="utf-8") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    assert [row["seen_user_in_train"] for row in rows] == ["1", "0"]
    assert [row["conversion_delay_seconds"] for row in rows] == ["5", "-1"]
    assert "uid" not in rows[0]
    assert "conversion_id" not in rows[0]
    assert "seen-user" not in repr(rows)
    assert "conversion-id" not in repr(rows)
    assert prepare_spike_record(tmp_path, "config-hash", {"feature": "test"},
                                splits, {"seen-user"}) == index


def test_spike_summary_recovers_seed_means_from_saved_metrics(tmp_path) -> None:
    completed = {}
    for model_name in spike.CONTROL_RECIPES:
        for seed in spike.LARGE_SEEDS:
            run_key = f"{model_name}_seed_{seed}"
            metric_name = f"{run_key}.json"
            atomic_write_json(tmp_path / metric_name, {
                "best_epoch": 2,
                "training_seconds": 1.0,
                "validation_joint": {
                    "average_precision": seed / 1000,
                    "log_loss": 0.1,
                },
                "test_joint": {"average_precision": 0.2, "log_loss": 0.3},
            })
            completed[run_key] = {"metrics": {"path": metric_name}}
    summary = summarize_saved_spike_runs(tmp_path, completed)
    assert summary["models"]["mmoe_3_experts"]["aggregate"]["validation_joint"][
        "average_precision"
    ]["mean"] == pytest.approx(0.043)
    assert summary["test_scope"].startswith("exploratory")
