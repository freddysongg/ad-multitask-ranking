"""Prepare a disjoint event-time seven-day ranking backtest on Modal."""

import csv
import gzip
import hashlib
import json
import os
import random
import tempfile
import time
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import modal

import holdout
from pilot import LARGE_SAMPLE_PATH, SOURCE_REVISION, SOURCE_URL, validate_source_row


ROOT = Path(__file__).resolve().parent
SOURCE_AUDIT_PATH = ROOT / "results" / "source_validity_audit.json"
SAMPLE_AUDIT_PATH = ROOT / "results" / "pilot_1m_data.json"
EVALUATION_LOCK_PATH = (
    ROOT / "results" / "holdout_evaluation" / "6f8701a2f11a5e77" / "manifest.json"
)
RESULT_PATH = ROOT / "results" / "seven_day_data_manifest.json"
TEST_PATH = Path("/data/seven_day_test_500k_seed_2026.tsv.gz")
HORIZON_SECONDS = 604_800
TRAIN_WINDOW = (0, 604_800)
VALIDATION_WINDOW = (1_209_600, 1_641_600)
TEST_WINDOW = (2_246_400, 2_671_200)
TEST_ROWS = 500_000
TEST_SEED = 2026
CPU_CORES = 1.0
MEMORY_MIB = 8192
TIMEOUT_SECONDS = 1800
CPU_USD_PER_CORE_SECOND = 0.0000131
MEMORY_USD_PER_GIB_SECOND = 0.00000222

app = modal.App("ad-multitask-ranking-seven-day-data")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = modal.Image.debian_slim(python_version="3.11").add_local_python_source(
    "pilot", "holdout"
)


def verify_audit_lineage(
    source_audit: dict[str, object],
    sample_audit: dict[str, object],
    evaluation_lock: dict[str, object],
) -> None:
    for audit in (source_audit, sample_audit):
        if audit["source_revision"] != SOURCE_REVISION or audit["source_url"] != SOURCE_URL:
            raise ValueError("Source revision or URL differs from the pinned source")
        if audit["source_rows"] != source_audit["source_rows"]:
            raise ValueError("Source row counts disagree")
    if sample_audit["sample_rows"] != 1_000_000 or sample_audit["sample_seed"] != 42:
        raise ValueError("Original sample selection changed")
    if sample_audit["sample_volume_path"] != str(LARGE_SAMPLE_PATH):
        raise ValueError("Original sample path changed")
    if source_audit["source_gzip_sha256"] != evaluation_lock["source_gzip_sha256"]:
        raise ValueError("Evaluation source hash disagrees with source audit")
    if evaluation_lock["source_revision"] != SOURCE_REVISION:
        raise ValueError("Evaluation source revision changed")
    if sample_audit["sample_gzip_sha256"] != evaluation_lock["original_sample_gzip_sha256"]:
        raise ValueError("Evaluation sample hash disagrees with sample audit")
    if sample_audit["split_boundaries_seconds"] != evaluation_lock["split_boundaries_seconds"]:
        raise ValueError("Evaluation split boundaries disagree with sample audit")
    if evaluation_lock["holdout_rows"] != holdout.HOLDOUT_ROWS:
        raise ValueError("Evaluation holdout size changed")
    if TRAIN_WINDOW[1] + HORIZON_SECONDS > VALIDATION_WINDOW[0]:
        raise ValueError("Training outcomes are immature at validation start")
    if VALIDATION_WINDOW[1] + HORIZON_SECONDS > TEST_WINDOW[0]:
        raise ValueError("Validation outcomes are immature at test start")


def joint7(row: list[str], positions: dict[str, int]) -> int:
    impression_time = int(row[positions["timestamp"]])
    conversion_time = int(row[positions["conversion_timestamp"]])
    return int(
        row[positions["click"]] == "1"
        and conversion_time >= 0
        and 0 <= conversion_time - impression_time <= HORIZON_SECONDS
    )


def summarize_sample(
    sample_path: Path, expected_sha256: str, expected_rows: int
) -> dict[str, dict[str, int]]:
    if holdout.sha256_file(sample_path) != expected_sha256:
        raise ValueError("Original sample gzip hash differs from saved audit")
    summary = {"train": Counter(), "validation": Counter()}
    with gzip.open(sample_path, "rt", encoding="utf-8", newline="") as source_file:
        rows = csv.reader(source_file, delimiter="\t")
        header = next(rows)
        positions = {field: index for index, field in enumerate(header)}
        if not set(("timestamp", "click", "conversion_timestamp")).issubset(positions):
            raise ValueError("Original sample lacks seven-day label fields")
        row_count = 0
        for row_count, row in enumerate(rows, start=1):
            if len(row) != len(header):
                raise ValueError(f"Original sample row {row_count} has wrong field count")
            timestamp = int(row[positions["timestamp"]])
            if TRAIN_WINDOW[0] <= timestamp < TRAIN_WINDOW[1]:
                split = "train"
            elif VALIDATION_WINDOW[0] <= timestamp < VALIDATION_WINDOW[1]:
                split = "validation"
            else:
                continue
            summary[split]["rows"] += 1
            summary[split]["click_positive_rows"] += int(row[positions["click"]])
            summary[split]["joint7_positive_rows"] += joint7(row, positions)
    if row_count != expected_rows:
        raise ValueError("Original sample row count differs from saved audit")
    if any(not counts["rows"] for counts in summary.values()):
        raise ValueError("A seven-day training or validation window is empty")
    return {name: dict(counts) for name, counts in summary.items()}


def select_fresh_test_rows(
    rows: csv.reader,
    expected_header: list[str],
    excluded_ordinals: set[int],
    selection: holdout.HoldoutSelection,
) -> tuple[list[tuple[int, list[str]]], int]:
    if next(rows) != expected_header:
        raise ValueError("Source header changed between scans")
    positions = {field: index for index, field in enumerate(expected_header)}
    rng = random.Random(selection.seed)
    selected: list[tuple[int, list[str]]] = []
    eligible_count = 0
    source_count = 0
    for source_count, row in enumerate(rows, start=1):
        if len(row) != len(expected_header):
            raise ValueError(f"Source row {source_count} has wrong field count")
        timestamp = int(row[positions["timestamp"]])
        if (
            source_count in excluded_ordinals
            or not selection.cutoff_seconds <= timestamp < TEST_WINDOW[1]
        ):
            continue
        eligible_count += 1
        if eligible_count <= selection.sample_size:
            selected.append((source_count, row))
        else:
            replacement = rng.randrange(eligible_count)
            if replacement < selection.sample_size:
                selected[replacement] = (source_count, row)
    if source_count != selection.expected_source_count:
        raise ValueError("Source row count differs between scans")
    if eligible_count < selection.sample_size:
        raise ValueError(
            f"Only {eligible_count} eligible fresh test rows; need {selection.sample_size}"
        )
    selected.sort(key=lambda pair: (int(pair[1][positions["timestamp"]]), pair[0]))
    return selected, eligible_count


def verify_holdout_lineage(
    old_manifest: dict[str, object],
    expected: dict[str, object],
    selected_old: list[tuple[int, list[str]]],
    header: list[str],
    temporary_directory: Path,
) -> None:
    for field, expected_value in expected.items():
        if old_manifest[field] != expected_value:
            raise ValueError(f"Saved holdout lineage differs at {field}")
    if holdout.sha256_file(holdout.HOLDOUT_PATH) != old_manifest["holdout_gzip_sha256"]:
        raise ValueError("Saved holdout gzip hash differs from manifest")
    if holdout.ordinal_sha256([ordinal for ordinal, _ in selected_old]) != old_manifest[
        "holdout_ordered_ordinals_sha256"
    ]:
        raise ValueError("Replayed holdout ordinals differ from saved manifest")
    replay_path = temporary_directory / "replayed_holdout.tsv.gz"
    holdout.write_holdout([header, *(row for _, row in selected_old)], replay_path)
    if holdout.sha256_file(replay_path) != old_manifest["holdout_gzip_sha256"]:
        raise ValueError("Replayed holdout rows differ from saved artifact")


def load_locked_holdout_manifest(path: Path, expected_sha256: str) -> dict[str, object]:
    if holdout.sha256_file(path) != expected_sha256:
        raise ValueError("Saved holdout manifest hash differs from locked evaluation")
    return json.loads(path.read_text(encoding="utf-8"))


@app.function(
    cpu=CPU_CORES, memory=MEMORY_MIB, timeout=TIMEOUT_SECONDS,
    volumes={"/data": volume}, image=image,
)
def prepare_seven_day_data(
    source_audit: dict[str, object],
    sample_audit: dict[str, object],
    evaluation_lock: dict[str, object],
) -> dict[str, object]:
    started = time.perf_counter()
    verify_audit_lineage(source_audit, sample_audit, evaluation_lock)
    sample_summary = summarize_sample(
        LARGE_SAMPLE_PATH, str(sample_audit["sample_gzip_sha256"]), int(sample_audit["sample_rows"])
    )
    old_manifest = load_locked_holdout_manifest(
        holdout.MANIFEST_PATH, str(evaluation_lock["holdout_manifest_sha256"])
    )
    slots = holdout.replay_sample_ordinals(
        int(source_audit["source_rows"]), int(sample_audit["sample_rows"]),
        int(sample_audit["sample_seed"]),
    )
    source_hash = hashlib.sha256()
    with tempfile.TemporaryDirectory() as temporary_name:
        temporary_directory = Path(temporary_name)
        source_path = temporary_directory / "pinned_source.tsv.gz"
        with source_path.open("wb") as destination, urlopen(SOURCE_URL, timeout=120) as response:
            while chunk := response.read(1024 * 1024):
                source_hash.update(chunk)
                destination.write(chunk)
        if source_hash.hexdigest() != source_audit["source_gzip_sha256"]:
            raise ValueError("Downloaded source gzip hash differs from full-source audit")
        if source_path.stat().st_size != source_audit["source_gzip_bytes"]:
            raise ValueError("Downloaded source byte count differs from full-source audit")
        with source_path.open("r+b") as source_file:
            with holdout.source_rows(source_file) as rows:
                header, ordered_sample_hash = holdout.verify_replayed_sample(
                    rows, slots, LARGE_SAMPLE_PATH, int(source_audit["source_rows"])
                )
            if ordered_sample_hash != old_manifest["original_sample_ordered_ordinals_sha256"]:
                raise ValueError("Replayed sample ordinals differ from saved holdout manifest")
            with holdout.source_rows(source_file) as rows:
                selected_old, old_eligible_count = holdout.select_unused_late_rows(
                    rows, header, set(slots), holdout.HoldoutSelection(
                        int(sample_audit["split_boundaries_seconds"][1]),
                        holdout.HOLDOUT_ROWS, holdout.HOLDOUT_SEED,
                        int(source_audit["source_rows"]),
                    ),
                )
            if old_eligible_count != old_manifest["eligible_unused_late_rows"]:
                raise ValueError("Replayed holdout eligible count differs from saved manifest")
            expected_holdout = {
                "source_revision": SOURCE_REVISION,
                "source_gzip_sha256": source_audit["source_gzip_sha256"],
                "source_rows": source_audit["source_rows"],
                "original_sample_path": str(LARGE_SAMPLE_PATH),
                "original_sample_gzip_sha256": sample_audit["sample_gzip_sha256"],
                "original_sample_seed": sample_audit["sample_seed"],
                "original_sample_rows": sample_audit["sample_rows"],
                "original_sample_ordered_ordinals_sha256": ordered_sample_hash,
                "late_window_start_seconds": sample_audit["split_boundaries_seconds"][1],
                "selection_seed": holdout.HOLDOUT_SEED,
                "holdout_rows": holdout.HOLDOUT_ROWS,
                "holdout_gzip_sha256": evaluation_lock["holdout_gzip_sha256"],
                "holdout_ordered_ordinals_sha256": evaluation_lock[
                    "holdout_ordered_ordinals_sha256"
                ],
            }
            verify_holdout_lineage(
                old_manifest, expected_holdout, selected_old, header, temporary_directory,
            )
            excluded_ordinals = set(slots) | {ordinal for ordinal, _ in selected_old}
            del selected_old
            with holdout.source_rows(source_file) as rows:
                selected_test, eligible_count = select_fresh_test_rows(
                    rows, header, excluded_ordinals,
                    holdout.HoldoutSelection(
                        TEST_WINDOW[0], TEST_ROWS, TEST_SEED,
                        int(source_audit["source_rows"]),
                    ),
                )
        if len({ordinal for ordinal, _ in selected_test}) != TEST_ROWS:
            raise ValueError("Fresh test source ordinals are duplicated")
        if any(ordinal in excluded_ordinals for ordinal, _ in selected_test):
            raise ValueError("Fresh test overlaps previous artifacts")
        positions = {field: index for index, field in enumerate(header)}
        test_summary: Counter[str] = Counter()
        for ordinal, row in selected_test:
            click, _, _, _, _, _ = validate_source_row(row, positions, ordinal)
            test_summary["click_positive_rows"] += int(click)
            test_summary["joint7_positive_rows"] += joint7(row, positions)
        with tempfile.TemporaryDirectory(dir="/data") as output_temporary_name:
            temporary_test_path = Path(output_temporary_name) / "seven_day_test.tsv.gz"
            holdout.write_holdout(
                [header, *(row for _, row in selected_test)], temporary_test_path
            )
            test_hash = holdout.sha256_file(temporary_test_path)
            if TEST_PATH.exists() and holdout.sha256_file(TEST_PATH) != test_hash:
                raise ValueError("Existing seven-day test artifact has different bytes")
            if not TEST_PATH.exists():
                os.replace(temporary_test_path, TEST_PATH)
        volume.commit()
        result: dict[str, object] = {
            "source_revision": SOURCE_REVISION,
            "source_url": SOURCE_URL,
            "source_gzip_sha256": source_hash.hexdigest(),
            "source_rows": source_audit["source_rows"],
            "original_sample_gzip_sha256": sample_audit["sample_gzip_sha256"],
            "original_sample_seed": sample_audit["sample_seed"],
            "original_sample_rows": sample_audit["sample_rows"],
            "original_sample_ordered_ordinals_sha256": ordered_sample_hash,
            "old_holdout_manifest_sha256": evaluation_lock["holdout_manifest_sha256"],
            "old_holdout_gzip_sha256": old_manifest["holdout_gzip_sha256"],
            "old_holdout_ordered_ordinals_sha256": old_manifest[
                "holdout_ordered_ordinals_sha256"
            ],
            "label": (
                "joint7 = click == 1 and conversion_timestamp >= 0 and "
                "0 <= conversion_timestamp - timestamp <= 604800"
            ),
            "label_horizon_seconds_inclusive": HORIZON_SECONDS,
            "windows_seconds_half_open": {
                "train": list(TRAIN_WINDOW),
                "validation": list(VALIDATION_WINDOW),
                "test": list(TEST_WINDOW),
            },
            "event_time_maturity": {
                "train_end_plus_horizon_seconds": TRAIN_WINDOW[1] + HORIZON_SECONDS,
                "train_mature_by_validation_start": (
                    TRAIN_WINDOW[1] + HORIZON_SECONDS <= VALIDATION_WINDOW[0]
                ),
                "validation_end_plus_horizon_seconds": VALIDATION_WINDOW[1] + HORIZON_SECONDS,
                "validation_mature_by_test_start": (
                    VALIDATION_WINDOW[1] + HORIZON_SECONDS <= TEST_WINDOW[0]
                ),
            },
            "sample_window_counts": sample_summary,
            "test_selection": {
                "algorithm": (
                    "reservoir over eligible source ordinals, "
                    "sorted by timestamp and ordinal"
                ),
                "seed": TEST_SEED,
                "requested_rows": TEST_ROWS,
                "eligible_rows_after_excluding_original_sample_and_old_holdout": eligible_count,
                "rows": len(selected_test),
                "click_positive_rows": test_summary["click_positive_rows"],
                "joint7_positive_rows": test_summary["joint7_positive_rows"],
                "ordered_source_ordinals_sha256": holdout.ordinal_sha256(
                    [ordinal for ordinal, _ in selected_test]
                ),
                "volume_path": str(TEST_PATH),
                "gzip_sha256": test_hash,
                "gzip_bytes": TEST_PATH.stat().st_size,
                "schema": header,
            },
            "resources": {
                "requested_cpu_cores": CPU_CORES,
                "requested_memory_mib": MEMORY_MIB,
                "function_timeout_seconds": TIMEOUT_SECONDS,
                "observed_worker_seconds": time.perf_counter() - started,
                "max_requested_compute_usd_at_timeout": round(
                    TIMEOUT_SECONDS * (
                        CPU_CORES * CPU_USD_PER_CORE_SECOND
                        + MEMORY_MIB / 1024 * MEMORY_USD_PER_GIB_SECOND
                    ), 4,
                ),
                "pricing_source": "https://modal.com/pricing",
                "estimate_scope": (
                    "requested function CPU and memory; excludes idle grace, "
                    "startup, retries, volume, and egress"
                ),
            },
            "limits": [
                "No ingestion timestamps; event-time gaps do not establish "
                "actual label arrival times.",
                "Publisher-defined negative labels and attribution remain unverified.",
                "Conversion horizon is measured after impression, not after click; "
                "click timestamp is unavailable.",
                "Logged impressions only; no unshown-ad candidates or online lift.",
                "Full source is transient on Modal; test TSV remains on Modal Volume, "
                "not in this repository.",
            ],
        }
    return result


@app.local_entrypoint()
def main() -> None:
    source_audit = json.loads(SOURCE_AUDIT_PATH.read_text(encoding="utf-8"))
    sample_audit = json.loads(SAMPLE_AUDIT_PATH.read_text(encoding="utf-8"))
    evaluation_lock = json.loads(EVALUATION_LOCK_PATH.read_text(encoding="utf-8"))["config"]
    verify_audit_lineage(source_audit, sample_audit, evaluation_lock)
    result = prepare_seven_day_data.remote(source_audit, sample_audit, evaluation_lock)
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    RESULT_PATH.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
