"""Check seven-day labels, fixed windows, lineage gates, and locked comparison."""

import csv
import gzip
import json
from pathlib import Path

import pytest

import seven_day_train as experiment
import spike
from train import Impression


def impression(timestamp: int, click: int, conversion: int,
               conversion_timestamp: int) -> Impression:
    return Impression(timestamp, tuple("a" for _ in experiment.FEATURE_FIELDS),
                      click, conversion, "", conversion_timestamp=conversion_timestamp)


@pytest.mark.parametrize(
    ("click", "conversion", "conversion_timestamp", "expected"),
    [(1, 1, 100, 1), (1, 1, 604900, 1), (1, 1, 604901, 0),
     (0, 1, 100, 0), (1, 0, -1, 0), (1, 1, 99, 0)],
)
def test_joint7_counts_only_recorded_clicked_conversions_within_inclusive_horizon(
    click: int, conversion: int, conversion_timestamp: int, expected: int,
) -> None:
    assert experiment.joint7_label(
        impression(100, click, conversion, conversion_timestamp)
    ) == expected


def test_window_reader_checks_hash_schema_counts_and_half_open_bounds(tmp_path: Path) -> None:
    source_path = tmp_path / "sample.tsv.gz"
    header = ["timestamp", "uid", "conversion", "conversion_timestamp",
              "conversion_id", "click", *experiment.FEATURE_FIELDS]
    timestamps = [0, 604799, 604800, 1209600, 1641599, 1641600]
    with gzip.open(source_path, "wt", encoding="utf-8", newline="") as source:
        writer = csv.writer(source, delimiter="\t")
        writer.writerow(header)
        for timestamp in timestamps:
            is_positive = timestamp != 604799
            writer.writerow((timestamp, "u", int(is_positive),
                             timestamp + 10 if is_positive else -1,
                             "c" if is_positive else "", int(is_positive),
                             *("a" for _ in experiment.FEATURE_FIELDS)))
    digest = experiment.sha256_file(source_path)
    rows = experiment.read_window_rows(
        source_path, digest, len(timestamps), header, ("train", "validation")
    )
    assert [row.timestamp for row in rows["train"]] == timestamps[:2]
    assert [row.timestamp for row in rows["validation"]] == timestamps[3:5]
    experiment.verify_window_counts(
        rows["train"], {"rows": 2, "click_positive_rows": 1,
                        "joint7_positive_rows": 1}, "train"
    )
    with pytest.raises(ValueError, match="hash differs"):
        experiment.read_window_rows(source_path, "0" * 64, len(timestamps), header,
                                    ("train",))
    with pytest.raises(ValueError, match="schema"):
        experiment.read_window_rows(source_path, digest, len(timestamps), header[:-1],
                                    ("train",))
    with pytest.raises(ValueError, match="row or label count"):
        experiment.verify_window_counts(
            rows["train"], {"rows": 2, "click_positive_rows": 1,
                            "joint7_positive_rows": 2}, "train"
        )


def test_manifest_locks_windows_and_fresh_test_source() -> None:
    manifest = json.loads(experiment.DATA_MANIFEST_PATH.read_text(encoding="utf-8"))
    experiment.validate_manifest(manifest)
    altered = json.loads(json.dumps(manifest))
    altered["windows_seconds_half_open"]["validation"][0] += 1
    with pytest.raises(ValueError, match="windows changed"):
        experiment.validate_manifest(altered)
    altered = json.loads(json.dumps(manifest))
    altered["test_selection"]["volume_path"] = "/data/old_holdout.tsv.gz"
    with pytest.raises(ValueError, match="Fresh test source"):
        experiment.validate_manifest(altered)


def test_timeout_preflight_for_all_fixed_runs_is_under_budget() -> None:
    assert len(experiment.RUN_ORDER) == 12
    assert experiment.projected_requested_resource_usd() == pytest.approx(1.899072)
    assert experiment.projected_requested_resource_usd() < experiment.MAX_ESTIMATED_USD


def test_summary_enforces_predeclared_ap_and_logloss_rule(tmp_path: Path) -> None:
    completed = {}
    for arm, seed in experiment.RUN_ORDER:
        key = f"{arm}_seed_{seed}"
        metrics = {
            "seed": seed,
            "test_joint": {"average_precision": 0.3 if arm == "mmoe_3_experts" else 0.2,
                           "log_loss": 0.1 if arm == "mmoe_3_experts" else 0.2},
        }
        filename = f"{key}.json"
        spike.atomic_write_json(tmp_path / filename, metrics)
        completed[key] = {"metrics": {"path": filename}}
    summary = experiment.summarize_complete_runs(tmp_path, completed)
    assert summary["criterion_met"] is True
    first = tmp_path / "mmoe_3_experts_seed_42.json"
    metrics = json.loads(first.read_text(encoding="utf-8"))
    metrics["test_joint"]["log_loss"] = 0.5
    spike.atomic_write_json(first, metrics)
    assert experiment.summarize_complete_runs(tmp_path, completed)["criterion_met"] is False


@pytest.mark.parametrize("index_status", ["complete", "in_progress"])
def test_complete_index_without_summary_recovers_verified_summary(
    tmp_path: Path, index_status: str,
) -> None:
    completed = {}
    for arm, seed in experiment.RUN_ORDER:
        key = f"{arm}_seed_{seed}"
        filename = f"{key}.json"
        digest = spike.atomic_write_json(tmp_path / filename, {
            "arm": arm, "seed": seed, "config_sha256": "locked",
            "test_joint": {"average_precision": 0.3, "log_loss": 0.1},
        })
        completed[key] = {"metrics": {"path": filename, "sha256": digest}}
    spike.atomic_write_json(tmp_path / "index.json", {
        "config_sha256": "locked", "status": index_status, "completed": completed,
    })
    stale_index = spike.load_spike_index(tmp_path, "locked")
    original_index = json.loads(json.dumps(stale_index))
    repaired = experiment.finalize_archive(tmp_path, stale_index, "locked")
    assert stale_index == original_index
    assert repaired is not stale_index
    assert repaired["status"] == "complete"
    assert repaired["summary"]["path"] == "summary.json"
    spike.verify_artifact(tmp_path / "summary.json", repaired["summary"]["sha256"])
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))[
        "config_sha256"
    ] == "locked"
    assert json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))[
        "summary"
    ] == repaired["summary"]
    spike.atomic_write_json(tmp_path / "summary.json", {"config_sha256": "tampered"})
    with pytest.raises(ValueError, match="summary hash"):
        experiment.finalize_archive(tmp_path, repaired, "locked")
