"""Verification tests for the fixed seven-day archive report."""

import csv
import gzip
import hashlib
import json

import pytest

import report_seven_day as report
from click_loss_ablation import top_k_capture
from report_holdout import _binary_metrics, _file_sha256
from seven_day_train import ARMS, LARGE_SEEDS, summarize_complete_runs


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return _file_sha256(path)


def _write_gzip(path, fields, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, delimiter="\t")
        writer.writerow(fields)
        writer.writerows(rows)
    return _file_sha256(path)


@pytest.fixture(name="synthetic_archive")
def build_synthetic_archive(tmp_path):
    fields = ["timestamp", "uid", "campaign", "conversion", "conversion_timestamp",
              "conversion_id", "attribution", "click", "click_pos", "click_nb",
              "cost", "cpo", "time_since_last_click",
              *(f"cat{number}" for number in range(1, 10))]
    clicks = [int(index % 3 == 0 or index in (1, 10)) for index in range(100)]
    conversions = {0: 604_800, 1: 604_801, 2: 86_400, 3: 0, 10: 345_600}
    joints = [int(index in (0, 3, 10)) for index in range(100)]
    test_path = tmp_path / "fresh_test.tsv.gz"
    test_rows = []
    for index in range(100):
        timestamp = 2_246_400 + index
        record = {field: "0" for field in fields}
        record.update({"timestamp": str(timestamp), "uid": f"user-{index}",
                       "campaign": "campaign", "conversion": str(int(index in conversions)),
                       "conversion_timestamp": str(timestamp + conversions[index]
                                                   if index in conversions else -1),
                       "conversion_id": "", "click": str(clicks[index])})
        test_rows.append([record[field] for field in fields])
    test_hash = _write_gzip(test_path, fields, test_rows)
    data_manifest = {
        "label": ("joint7 = click == 1 and conversion_timestamp >= 0 and "
                  "0 <= conversion_timestamp - timestamp <= 604800"),
        "label_horizon_seconds_inclusive": 604_800,
        "windows_seconds_half_open": {"train": [0, 604_800],
                                      "validation": [1_209_600, 1_641_600],
                                      "test": [2_246_400, 2_671_200]},
        "event_time_maturity": {"train_mature_by_validation_start": True,
                                "validation_mature_by_test_start": True},
        "limits": ["synthetic test fixture"],
        "source_gzip_sha256": "a" * 64,
        "original_sample_gzip_sha256": "b" * 64,
        "test_selection": {
            "volume_path": str(test_path), "rows": 100, "schema": fields,
            "gzip_sha256": test_hash, "click_positive_rows": sum(clicks),
            "joint7_positive_rows": sum(joints),
            "ordered_source_ordinals_sha256": "c" * 64,
        },
    }
    data_manifest_path = tmp_path / "data_manifest.json"
    data_manifest_hash = _write_json(data_manifest_path, data_manifest)
    config = {
        "arms": list(ARMS), "seeds": list(LARGE_SEEDS),
        "data_manifest_sha256": data_manifest_hash,
        "test_sha256": test_hash, "sample_sha256": "b" * 64,
        "windows_seconds_half_open": data_manifest["windows_seconds_half_open"],
        "label": data_manifest["label"],
        "resource_request": {"cpu_cores": 2, "memory_mib": 8192, "timeout_seconds": 3600},
        "requested_resource_timeout_estimate_usd_all_runs": 1.9,
    }
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    run_directory = tmp_path / config_hash[:16]
    run_directory.mkdir()
    _write_json(run_directory / "manifest.json", {"config": config,
                                                  "config_sha256": config_hash})
    completed = {}
    for arm in ARMS:
        for seed in LARGE_SEEDS:
            key = f"{arm}_seed_{seed}"
            bonus = {"linear_two_head": 0.04, "shared_bottom": 0.10,
                     "mmoe_3_experts": 0.40, "direct_joint_mlp": 0.15}[arm]
            joint_scores = [0.06 + ((index * 17) % 19) * 0.025
                            + (bonus if joint else 0) + (seed - 42) * 0.001
                            for index, joint in enumerate(joints)]
            click_scores = ([0.18 + 0.55 * click + (index % 5) * 0.01
                             for index, click in enumerate(clicks)]
                            if arm != "direct_joint_mlp" else None)
            metrics = {
                "arm": arm, "seed": seed, "config_sha256": config_hash,
                "selected_epoch": 1, "epochs_ran": 1,
                "history": [{"epoch": 1, "validation_joint_log_loss": 0.12}],
                "validation_joint": {"log_loss": 0.12},
                "test_joint": _binary_metrics(joints, joint_scores),
                "test_click": (_binary_metrics(clicks, click_scores)
                               if click_scores is not None else None),
                "test_top_k": {name: top_k_capture(joints, joint_scores, fraction)
                               for name, fraction in report.TOP_K_FRACTIONS.items()},
            }
            metric_name = f"{key}_metrics.json"
            prediction_name = f"{key}_predictions.tsv.gz"
            checkpoint_name = f"{key}_checkpoint.pt"
            metric_hash = _write_json(run_directory / metric_name, metrics)
            prediction_hash = _write_gzip(
                run_directory / prediction_name,
                ("row_index", "click_label", "joint7_label", "click_probability",
                 "joint_probability"),
                [(index, clicks[index], joints[index],
                  repr(click_scores[index]) if click_scores is not None else "",
                  repr(joint_scores[index])) for index in range(100)],
            )
            checkpoint_path = run_directory / checkpoint_name
            checkpoint_path.write_bytes(key.encode("utf-8"))
            completed[key] = {
                "metrics": {"path": metric_name, "sha256": metric_hash},
                "predictions": {"path": prediction_name, "sha256": prediction_hash},
                "checkpoint": {"path": checkpoint_name,
                               "sha256": _file_sha256(checkpoint_path)},
            }
    summary = summarize_complete_runs(run_directory, completed)
    summary["config_sha256"] = config_hash
    summary_hash = _write_json(run_directory / "summary.json", summary)
    _write_json(run_directory / "index.json", {
        "status": "complete", "config_sha256": config_hash, "completed": completed,
        "summary": {"path": "summary.json", "sha256": summary_hash},
    })
    return run_directory, test_path, data_manifest_path.read_text(encoding="utf-8"), config_hash


def test_complete_archive_recomputes_results(synthetic_archive):
    run_directory, test_path, data_manifest, config_hash = synthetic_archive
    payload = report.extract_seven_day_payload(run_directory, test_path,
                                                data_manifest, config_hash)
    assert payload["test"]["rows"] == 100
    assert payload["test"]["joint7_positive_rows"] == 3
    assert payload["test"]["click_positive_rows"] == 36
    assert payload["criterion"]["status"] == "met"
    assert payload["variants"]["direct_joint_mlp"]["click_log_loss"] is None
    assert len(payload["paired_mmoe_minus_control"]["shared_bottom"][
        "joint_average_precision"]) == 3


def test_prediction_label_changed_with_updated_hash_is_rejected(synthetic_archive):
    run_directory, test_path, data_manifest, config_hash = synthetic_archive
    index_path = run_directory / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    artifact = index["completed"]["linear_two_head_seed_42"]["predictions"]
    prediction_path = run_directory / artifact["path"]
    with gzip.open(prediction_path, "rt", encoding="utf-8", newline="") as source:
        rows = list(csv.reader(source, delimiter="\t"))
    rows[1][2] = "0"
    artifact["sha256"] = _write_gzip(prediction_path, rows[0], rows[1:])
    _write_json(index_path, index)
    with pytest.raises(ValueError, match="embedded labels differ"):
        report.extract_seven_day_payload(run_directory, test_path, data_manifest, config_hash)


def test_false_metric_with_updated_hash_is_rejected(synthetic_archive):
    run_directory, test_path, data_manifest, config_hash = synthetic_archive
    index_path = run_directory / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    artifact = index["completed"]["linear_two_head_seed_42"]["metrics"]
    metric_path = run_directory / artifact["path"]
    metrics = json.loads(metric_path.read_text(encoding="utf-8"))
    metrics["test_joint"]["average_precision"] -= 0.1
    artifact["sha256"] = _write_json(metric_path, metrics)
    _write_json(index_path, index)
    with pytest.raises(ValueError, match="Joint metrics differ"):
        report.extract_seven_day_payload(run_directory, test_path, data_manifest, config_hash)


def test_changed_test_source_is_rejected(synthetic_archive):
    run_directory, test_path, data_manifest, config_hash = synthetic_archive
    test_path.write_bytes(test_path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Fresh test source bytes differ"):
        report.extract_seven_day_payload(run_directory, test_path, data_manifest, config_hash)


def test_missing_run_is_indeterminate(synthetic_archive):
    run_directory, test_path, data_manifest, config_hash = synthetic_archive
    index_path = run_directory / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["completed"].pop("mmoe_3_experts_seed_44")
    _write_json(index_path, index)
    with pytest.raises(ValueError, match="archive is incomplete"):
        report.extract_seven_day_payload(run_directory, test_path, data_manifest, config_hash)


def test_false_summary_with_updated_hash_is_rejected(synthetic_archive):
    run_directory, test_path, data_manifest, config_hash = synthetic_archive
    index_path = run_directory / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    summary_path = run_directory / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["criterion_met"] = not summary["criterion_met"]
    index["summary"]["sha256"] = _write_json(summary_path, summary)
    _write_json(index_path, index)
    with pytest.raises(ValueError, match="Archived summary differs"):
        report.extract_seven_day_payload(run_directory, test_path, data_manifest, config_hash)


def test_artifact_path_escape_is_rejected(synthetic_archive):
    run_directory, test_path, data_manifest, config_hash = synthetic_archive
    index_path = run_directory / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["completed"]["linear_two_head_seed_42"]["metrics"]["path"] = "../escape.json"
    _write_json(index_path, index)
    with pytest.raises(ValueError, match="path escapes run"):
        report.extract_seven_day_payload(run_directory, test_path, data_manifest, config_hash)
