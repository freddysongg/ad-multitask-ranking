"""Prepare nested seven-day training rows and an unused late-window test."""

import csv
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
import seven_day_data as previous
from pilot import LARGE_SAMPLE_PATH, SOURCE_REVISION, SOURCE_URL, validate_source_row


ROOT = Path(__file__).resolve().parent
RESULT_PATH = ROOT / "results" / "seven_day_scale_data_manifest.json"
TRAIN_PATH = Path("/data/seven_day_train_1m_seed_2027.tsv.gz")
TEST_PATH = Path("/data/seven_day_scale_test_500k_seed_2027.tsv.gz")
TRAIN_ROWS = 1_000_000
TRAIN_SEED = 2027
TEST_ROWS = 500_000
TEST_SEED = 2027
CPU_CORES = 1.0
MEMORY_MIB = 8192
TIMEOUT_SECONDS = 3600

app = modal.App("ad-multitask-ranking-seven-day-scale-data")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = modal.Image.debian_slim(python_version="3.11").add_local_python_source(
    "pilot", "holdout", "seven_day_data"
)


def select_nested_train_rows(
    rows: csv.reader,
    *,
    expected_header: list[str],
    original_ordinals: set[int],
    original_train_count: int,
    selection: holdout.HoldoutSelection,
) -> tuple[list[tuple[int, list[str]]], int]:
    if next(rows) != expected_header:
        raise ValueError("Source header changed between scans")
    if not 0 < original_train_count < selection.sample_size:
        raise ValueError("Original first-week count is outside the scale target")
    timestamp_column = expected_header.index("timestamp")
    additional_needed = selection.sample_size - original_train_count
    rng = random.Random(selection.seed)
    original: list[tuple[int, list[str]]] = []
    additional: list[tuple[int, list[str]]] = []
    eligible_additional = 0
    source_count = 0
    for source_count, row in enumerate(rows, start=1):
        if len(row) != len(expected_header):
            raise ValueError(f"Source row {source_count} has wrong field count")
        timestamp = int(row[timestamp_column])
        if not previous.TRAIN_WINDOW[0] <= timestamp < previous.TRAIN_WINDOW[1]:
            continue
        if source_count in original_ordinals:
            original.append((source_count, row))
            continue
        eligible_additional += 1
        if eligible_additional <= additional_needed:
            additional.append((source_count, row))
        else:
            replacement = rng.randrange(eligible_additional)
            if replacement < additional_needed:
                additional[replacement] = (source_count, row)
    if source_count != selection.expected_source_count:
        raise ValueError("Source row count differs between scans")
    if len(original) != original_train_count:
        raise ValueError("Original first-week rows differ from saved sample")
    if eligible_additional < additional_needed:
        raise ValueError(
            f"Only {eligible_additional} additional first-week rows; need {additional_needed}"
        )
    selected = sorted(
        [*original, *additional], key=lambda pair: (int(pair[1][timestamp_column]), pair[0])
    )
    if len(selected) != selection.sample_size or len({ordinal for ordinal, _ in selected}) != len(
        selected
    ):
        raise ValueError("Nested training selection size or ordinals differ")
    return selected, eligible_additional


def summarize_selected_rows(
    selected: list[tuple[int, list[str]]], header: list[str]
) -> dict[str, int]:
    positions = {field: index for index, field in enumerate(header)}
    counts: Counter[str] = Counter({
        "rows": 0, "click_positive_rows": 0, "joint7_positive_rows": 0,
    })
    for ordinal, row in selected:
        click, _, _, _, _, _ = validate_source_row(row, positions, ordinal)
        counts["rows"] += 1
        counts["click_positive_rows"] += int(click)
        counts["joint7_positive_rows"] += previous.joint7(row, positions)
    return dict(counts)


def verify_previous_test(
    selected: list[tuple[int, list[str]]],
    *,
    header: list[str],
    previous_manifest: dict[str, object],
    previous_test_path: Path,
    expected_selection: holdout.HoldoutSelection,
) -> None:
    selection = previous_manifest["test_selection"]
    if (
        selection["seed"] != expected_selection.seed
        or selection["requested_rows"] != expected_selection.sample_size
        or selection["rows"] != len(selected)
        or len(selected) != expected_selection.sample_size
    ):
        raise ValueError("Previous seven-day test selection changed")
    if selection["volume_path"] != str(previous_test_path) or selection["schema"] != header:
        raise ValueError("Previous seven-day test source changed")
    if holdout.ordinal_sha256([ordinal for ordinal, _ in selected]) != selection[
        "ordered_source_ordinals_sha256"
    ]:
        raise ValueError("Replayed seven-day test ordinals differ")
    if holdout.sha256_file(previous_test_path) != selection["gzip_sha256"]:
        raise ValueError("Saved seven-day test gzip hash differs")
    with tempfile.TemporaryDirectory() as replay_directory_name:
        replay_path = Path(replay_directory_name) / "seven_day_test.tsv.gz"
        holdout.write_holdout([header, *(row for _, row in selected)], replay_path)
        if holdout.sha256_file(replay_path) != selection["gzip_sha256"]:
            raise ValueError("Replayed seven-day test rows differ")


def write_volume_artifact(
    selected: list[tuple[int, list[str]]], header: list[str], path: Path,
    temporary_directory: Path,
) -> str:
    temporary_path = temporary_directory / path.name
    holdout.write_holdout([header, *(row for _, row in selected)], temporary_path)
    digest = holdout.sha256_file(temporary_path)
    if path.exists() and holdout.sha256_file(path) != digest:
        raise ValueError(f"Existing {path.name} artifact has different bytes")
    if not path.exists():
        os.replace(temporary_path, path)
    return digest


@app.function(
    cpu=CPU_CORES, memory=MEMORY_MIB, timeout=TIMEOUT_SECONDS,
    volumes={"/data": volume}, image=image,
)
def prepare_scale_data(
    source_audit: dict[str, object],
    sample_audit: dict[str, object],
    evaluation_lock: dict[str, object],
    previous_manifest_text: str,
) -> dict[str, object]:
    started = time.perf_counter()
    previous_manifest = json.loads(previous_manifest_text)
    previous_manifest_sha256 = hashlib.sha256(
        previous_manifest_text.encode("utf-8")
    ).hexdigest()
    previous.verify_audit_lineage(source_audit, sample_audit, evaluation_lock)
    if previous_manifest["source_gzip_sha256"] != source_audit["source_gzip_sha256"]:
        raise ValueError("Previous seven-day source hash changed")
    if previous_manifest["original_sample_gzip_sha256"] != sample_audit["sample_gzip_sha256"]:
        raise ValueError("Previous seven-day sample hash changed")
    if previous_manifest["old_holdout_gzip_sha256"] != evaluation_lock["holdout_gzip_sha256"]:
        raise ValueError("Previous seven-day holdout hash changed")
    if (
        previous_manifest["label_horizon_seconds_inclusive"] != previous.HORIZON_SECONDS
        or previous_manifest["windows_seconds_half_open"] != {
            "train": list(previous.TRAIN_WINDOW),
            "validation": list(previous.VALIDATION_WINDOW),
            "test": list(previous.TEST_WINDOW),
        }
    ):
        raise ValueError("Previous seven-day label or windows changed")
    if previous_manifest["event_time_maturity"] != {
        "train_end_plus_horizon_seconds": previous.TRAIN_WINDOW[1] + previous.HORIZON_SECONDS,
        "train_mature_by_validation_start": True,
        "validation_end_plus_horizon_seconds": (
            previous.VALIDATION_WINDOW[1] + previous.HORIZON_SECONDS
        ),
        "validation_mature_by_test_start": True,
    }:
        raise ValueError("Previous seven-day maturity evidence changed")
    sample_summary = previous.summarize_sample(
        LARGE_SAMPLE_PATH, str(sample_audit["sample_gzip_sha256"]),
        int(sample_audit["sample_rows"]),
    )
    if sample_summary != previous_manifest["sample_window_counts"]:
        raise ValueError("Previous seven-day training or validation counts changed")
    original_slots = holdout.replay_sample_ordinals(
        int(source_audit["source_rows"]), int(sample_audit["sample_rows"]),
        int(sample_audit["sample_seed"]),
    )
    original_ordinal_set = set(original_slots)
    source_hash = hashlib.sha256()
    source_bytes = 0
    with tempfile.TemporaryFile() as source_file:
        with urlopen(SOURCE_URL, timeout=120) as response:
            while chunk := response.read(1024 * 1024):
                source_hash.update(chunk)
                source_bytes += len(chunk)
                source_file.write(chunk)
        if (
            source_hash.hexdigest() != source_audit["source_gzip_sha256"]
            or source_bytes != source_audit["source_gzip_bytes"]
        ):
            raise ValueError("Downloaded source differs from pinned full-source audit")
        with holdout.source_rows(source_file) as rows:
            header, original_ordinal_hash = holdout.verify_replayed_sample(
                rows, original_slots, LARGE_SAMPLE_PATH, int(source_audit["source_rows"])
            )
        if original_ordinal_hash != previous_manifest["original_sample_ordered_ordinals_sha256"]:
            raise ValueError("Replayed original sample ordinals differ")
        old_manifest = previous.load_locked_holdout_manifest(
            holdout.MANIFEST_PATH, str(evaluation_lock["holdout_manifest_sha256"])
        )
        with holdout.source_rows(source_file) as rows:
            selected_old, old_eligible_count = holdout.select_unused_late_rows(
                rows, header, original_ordinal_set,
                holdout.HoldoutSelection(
                    int(sample_audit["split_boundaries_seconds"][1]),
                    holdout.HOLDOUT_ROWS, holdout.HOLDOUT_SEED,
                    int(source_audit["source_rows"]),
                ),
            )
        if old_eligible_count != old_manifest["eligible_unused_late_rows"]:
            raise ValueError("Replayed holdout eligible count differs")
        with tempfile.TemporaryDirectory() as replay_directory_name:
            previous.verify_holdout_lineage(
                old_manifest,
                {
                    "source_gzip_sha256": source_audit["source_gzip_sha256"],
                    "original_sample_gzip_sha256": sample_audit["sample_gzip_sha256"],
                    "original_sample_ordered_ordinals_sha256": original_ordinal_hash,
                    "holdout_rows": holdout.HOLDOUT_ROWS,
                    "holdout_gzip_sha256": evaluation_lock["holdout_gzip_sha256"],
                    "holdout_ordered_ordinals_sha256": evaluation_lock[
                        "holdout_ordered_ordinals_sha256"
                    ],
                    "selection_seed": holdout.HOLDOUT_SEED,
                },
                selected_old, header, Path(replay_directory_name),
            )
        old_excluded = original_ordinal_set | {ordinal for ordinal, _ in selected_old}
        del selected_old
        previous_selection = holdout.HoldoutSelection(
            previous.TEST_WINDOW[0], previous.TEST_ROWS, previous.TEST_SEED,
            int(source_audit["source_rows"]),
        )
        with holdout.source_rows(source_file) as rows:
            selected_previous, previous_eligible_count = previous.select_fresh_test_rows(
                rows, header, old_excluded, previous_selection,
            )
        if previous_eligible_count != previous_manifest["test_selection"][
            "eligible_rows_after_excluding_original_sample_and_old_holdout"
        ]:
            raise ValueError("Replayed seven-day test eligible count differs")
        verify_previous_test(
            selected_previous, header=header, previous_manifest=previous_manifest,
            previous_test_path=previous.TEST_PATH, expected_selection=previous_selection,
        )
        test_excluded = old_excluded | {ordinal for ordinal, _ in selected_previous}
        if len(test_excluded) != len(old_excluded) + previous.TEST_ROWS:
            raise ValueError("Previous seven-day test ordinals overlap excluded rows")
        del selected_previous, old_excluded
        with holdout.source_rows(source_file) as rows:
            selected_train, eligible_additional = select_nested_train_rows(
                rows, expected_header=header, original_ordinals=original_ordinal_set,
                original_train_count=sample_summary["train"]["rows"],
                selection=holdout.HoldoutSelection(
                    previous.TRAIN_WINDOW[0], TRAIN_ROWS, TRAIN_SEED,
                    int(source_audit["source_rows"]),
                ),
            )
        original_train_selected = [
            (ordinal, row) for ordinal, row in selected_train if ordinal in original_ordinal_set
        ]
        if summarize_selected_rows(original_train_selected, header) != sample_summary["train"]:
            raise ValueError("Nested original training labels differ from saved sample")
        train_summary = summarize_selected_rows(selected_train, header)
        if train_summary["joint7_positive_rows"] < 1:
            raise ValueError("Scaled training sample has no seven-day positives")
        if any(ordinal in test_excluded and ordinal not in original_ordinal_set
               for ordinal, _ in selected_train):
            raise ValueError("New training rows overlap previous late test artifacts")
        with tempfile.TemporaryDirectory(dir="/data") as output_directory_name:
            train_hash = write_volume_artifact(
                selected_train, header, TRAIN_PATH, Path(output_directory_name)
            )
        train_selection = {
            "algorithm": "original first-week rows plus reservoir over other first-week ordinals",
            "seed": TRAIN_SEED,
            "requested_rows": TRAIN_ROWS,
            "rows": len(selected_train),
            "nested_original_first_week_rows": len(original_train_selected),
            "nested_original_first_week_ordinals_sha256": holdout.ordinal_sha256(
                [ordinal for ordinal, _ in original_train_selected]
            ),
            "additional_rows": len(selected_train) - len(original_train_selected),
            "eligible_additional_early_rows": eligible_additional,
            "click_positive_rows": train_summary["click_positive_rows"],
            "joint7_positive_rows": train_summary["joint7_positive_rows"],
            "ordered_source_ordinals_sha256": holdout.ordinal_sha256(
                [ordinal for ordinal, _ in selected_train]
            ),
            "volume_path": str(TRAIN_PATH),
            "gzip_sha256": train_hash,
            "gzip_bytes": TRAIN_PATH.stat().st_size,
            "schema": header,
        }
        del selected_train, original_train_selected
        with holdout.source_rows(source_file) as rows:
            selected_test, eligible_test = previous.select_fresh_test_rows(
                rows, header, test_excluded,
                holdout.HoldoutSelection(
                    previous.TEST_WINDOW[0], TEST_ROWS, TEST_SEED,
                    int(source_audit["source_rows"]),
                ),
            )
        if eligible_test != previous_eligible_count - previous.TEST_ROWS:
            raise ValueError("New test eligible count differs from disjoint pool")
        if any(ordinal in test_excluded for ordinal, _ in selected_test):
            raise ValueError("New test overlaps prior artifacts")
        test_summary = summarize_selected_rows(selected_test, header)
        if test_summary["joint7_positive_rows"] < 1:
            raise ValueError("New test sample has no seven-day positives")
        with tempfile.TemporaryDirectory(dir="/data") as output_directory_name:
            test_hash = write_volume_artifact(
                selected_test, header, TEST_PATH, Path(output_directory_name)
            )
        test_selection = {
            "algorithm": "fixed reservoir over unused late-window source ordinals",
            "seed": TEST_SEED,
            "requested_rows": TEST_ROWS,
            "rows": len(selected_test),
            "eligible_rows_after_prior_exclusions": eligible_test,
            "click_positive_rows": test_summary["click_positive_rows"],
            "joint7_positive_rows": test_summary["joint7_positive_rows"],
            "ordered_source_ordinals_sha256": holdout.ordinal_sha256(
                [ordinal for ordinal, _ in selected_test]
            ),
            "volume_path": str(TEST_PATH),
            "gzip_sha256": test_hash,
            "gzip_bytes": TEST_PATH.stat().st_size,
            "schema": header,
            "disjoint_from": ["original_sample", "old_holdout", "previous_seven_day_test"],
        }
    volume.commit()
    return {
        "source_revision": SOURCE_REVISION,
        "source_url": SOURCE_URL,
        "source_gzip_sha256": source_hash.hexdigest(),
        "source_rows": source_audit["source_rows"],
        "original_sample_gzip_sha256": sample_audit["sample_gzip_sha256"],
        "original_sample_ordered_ordinals_sha256": original_ordinal_hash,
        "old_holdout_manifest_sha256": evaluation_lock["holdout_manifest_sha256"],
        "old_holdout_gzip_sha256": evaluation_lock["holdout_gzip_sha256"],
        "old_holdout_ordered_ordinals_sha256": evaluation_lock[
            "holdout_ordered_ordinals_sha256"
        ],
        "previous_seven_day_manifest_sha256": previous_manifest_sha256,
        "previous_seven_day_test_gzip_sha256": previous_manifest["test_selection"]["gzip_sha256"],
        "previous_seven_day_test_ordered_ordinals_sha256": previous_manifest[
            "test_selection"
        ]["ordered_source_ordinals_sha256"],
        "label": previous_manifest["label"],
        "label_horizon_seconds_inclusive": previous.HORIZON_SECONDS,
        "windows_seconds_half_open": {
            "train": list(previous.TRAIN_WINDOW),
            "validation": list(previous.VALIDATION_WINDOW),
            "test": list(previous.TEST_WINDOW),
        },
        "event_time_maturity": previous_manifest["event_time_maturity"],
        "original_sample_window_counts": sample_summary,
        "train_selection": train_selection,
        "test_selection": test_selection,
        "resources": {
            "requested_cpu_cores": CPU_CORES,
            "requested_memory_mib": MEMORY_MIB,
            "function_timeout_seconds": TIMEOUT_SECONDS,
            "observed_worker_seconds": time.perf_counter() - started,
            "max_requested_compute_usd_at_timeout": round(
                TIMEOUT_SECONDS * (
                    CPU_CORES * previous.CPU_USD_PER_CORE_SECOND
                    + MEMORY_MIB / 1024 * previous.MEMORY_USD_PER_GIB_SECOND
                ), 4,
            ),
            "pricing_source": "https://modal.com/pricing",
            "estimate_scope": (
                "requested function CPU and memory; excludes idle grace, "
                "startup, retries, volume, and egress"
            ),
        },
        "limits": previous_manifest["limits"],
    }


@app.local_entrypoint()
def main() -> None:
    source_audit = json.loads(previous.SOURCE_AUDIT_PATH.read_text(encoding="utf-8"))
    sample_audit = json.loads(previous.SAMPLE_AUDIT_PATH.read_text(encoding="utf-8"))
    evaluation_lock = json.loads(
        previous.EVALUATION_LOCK_PATH.read_text(encoding="utf-8")
    )["config"]
    previous_manifest_text = previous.RESULT_PATH.read_text(encoding="utf-8")
    previous.verify_audit_lineage(source_audit, sample_audit, evaluation_lock)
    result = prepare_scale_data.remote(
        source_audit, sample_audit, evaluation_lock, previous_manifest_text,
    )
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    RESULT_PATH.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
