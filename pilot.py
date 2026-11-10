"""Sample and inspect Criteo impression data on Modal."""

import csv
import gzip
import hashlib
import io
import json
import os
import random
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import modal


SOURCE_REVISION = "904188a63cbad78bee43cd26ff5ee4ac77903986"
SOURCE_URL = (
    "https://huggingface.co/datasets/criteo/criteo-attribution-dataset/resolve/"
    f"{SOURCE_REVISION}/"
    "criteo_attribution_dataset.tsv.gz"
)
SAMPLE_SIZE = 100_000
SAMPLE_SEED = 42
SAMPLE_PATH = Path("/data/pilot_100k.tsv.gz")
LARGE_SAMPLE_SIZE = 1_000_000
LARGE_SAMPLE_PATH = Path("/data/pilot_1m.tsv.gz")
LARGE_RESULT_PATH = Path(__file__).resolve().parent / "results" / "pilot_1m_data.json"
SOURCE_AUDIT_PATH = Path(__file__).resolve().parent / "results" / "source_validity_audit.json"
EXPANSION_RESULT_PATH = Path(__file__).resolve().parent / "results" / "train_3m_sampling.json"
EXPANDED_TRAIN_ROWS = 3_000_000
EXPANSION_SEED = 43
CONVERSION_WINDOW_SECONDS = 30 * 24 * 60 * 60
CATEGORICAL_FEATURES = ("campaign", *(f"cat{number}" for number in range(1, 10)))
LABEL_FIELDS = ("click", "conversion", "attribution")
REQUIRED_FIELDS = (
    "timestamp",
    "uid",
    "conversion_timestamp",
    "conversion_id",
    *CATEGORICAL_FEATURES,
    *LABEL_FIELDS,
)

app = modal.App("ad-multitask-ranking-pilot")
volume = modal.Volume.from_name("ad-multitask-ranking-data", create_if_missing=True)


@dataclass(frozen=True)
class ExpansionSpec:
    expected_header: tuple[str, ...]
    train_cutoff: int
    additional_rows: int
    seed: int


def validate_source_row(
    row: list[str], positions: dict[str, int], row_number: int
) -> tuple[str, str, str, int, int, str]:
    """Validate one impression's observed labels and timing."""
    click, conversion, attribution = (row[positions[field]] for field in LABEL_FIELDS)
    if any(label not in ("0", "1") for label in (click, conversion, attribution)):
        raise ValueError(f"Row {row_number} has a non-binary label")
    if attribution == "1" and conversion == "0":
        raise ValueError(f"Row {row_number} has attribution without conversion")
    impression_time = int(row[positions["timestamp"]])
    conversion_time = int(row[positions["conversion_timestamp"]])
    conversion_id = row[positions["conversion_id"]]
    if impression_time < 0:
        raise ValueError(f"Row {row_number} has a negative impression timestamp")
    if conversion == "1":
        if not impression_time <= conversion_time <= impression_time + CONVERSION_WINDOW_SECONDS:
            raise ValueError(f"Row {row_number} has a conversion outside the 30-day window")
        if conversion_id in ("", "-1"):
            raise ValueError(f"Row {row_number} lacks a positive conversion ID")
    elif conversion_time != -1 or conversion_id != "-1":
        raise ValueError(f"Row {row_number} has inconsistent negative conversion sentinels")
    return click, conversion, attribution, impression_time, conversion_time, conversion_id


def select_sample(
    rows: csv.reader, sample_size: int, seed: int
) -> tuple[list[list[str]], dict[str, object]]:
    """Uniformly sample rows while counting labels over the full source."""
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    header = next(rows)
    positions = {field: offset for offset, field in enumerate(header)}
    missing = set(REQUIRED_FIELDS) - positions.keys()
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    rng = random.Random(seed)
    sample: list[list[str]] = []
    labels: Counter[tuple[str, str, str]] = Counter()
    max_impression_time = -1
    max_conversion_time = -1
    unique_positive_conversion_ids: set[str] = set()
    conversion_without_click_rows = 0
    source_count = 0
    for source_count, row in enumerate(rows, start=1):
        if len(row) != len(header):
            raise ValueError(f"Row {source_count} has {len(row)} fields, expected {len(header)}")
        click, conversion, attribution, impression_time, conversion_time, conversion_id = (
            validate_source_row(row, positions, source_count)
        )
        if conversion == "1":
            unique_positive_conversion_ids.add(conversion_id)
            if click == "0":
                conversion_without_click_rows += 1
        labels[(click, conversion, attribution)] += 1
        max_impression_time = max(max_impression_time, impression_time)
        max_conversion_time = max(max_conversion_time, conversion_time)
        if source_count <= sample_size:
            sample.append(row)
        else:
            replacement = rng.randrange(source_count)
            if replacement < sample_size:
                sample[replacement] = row

    if len(sample) < sample_size:
        raise ValueError(f"Only {len(sample)} source rows; expected at least {sample_size}")
    if conversion_without_click_rows:
        raise ValueError(
            f"Source has {conversion_without_click_rows} conversion-positive unclicked rows"
        )
    sample.sort(key=lambda row: int(row[positions["timestamp"]]))
    return [header, *sample], {
        "source_rows": source_count,
        "source_label_counts": {
            ",".join(label): count for label, count in sorted(labels.items())
        },
        "source_max_impression_time_seconds": max_impression_time,
        "source_max_conversion_time_seconds": max_conversion_time,
        "source_distinct_positive_conversion_ids": len(unique_positive_conversion_ids),
        "source_conversion_without_click_rows": conversion_without_click_rows,
        "source_label_validation": "passed",
    }


def summarize_source_validity(rows: csv.reader) -> dict[str, object]:
    """Count observed conversion IDs and check consistency across impressions."""
    header = next(rows)
    positions = {field: offset for offset, field in enumerate(header)}
    missing = set(REQUIRED_FIELDS) - positions.keys()
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    labels: Counter[tuple[str, str, str]] = Counter()
    conversion_counts: Counter[str] = Counter()
    ids_by_attribution: dict[str, set[str]] = {"0": set(), "1": set()}
    first_identity: dict[str, tuple[str, int]] = {}
    conflicting_users: set[str] = set()
    conflicting_times: set[str] = set()
    conversion_without_click_rows = 0
    min_delay = CONVERSION_WINDOW_SECONDS
    max_delay = 0
    max_impression_time = -1
    max_conversion_time = -1
    source_count = 0
    for source_count, row in enumerate(rows, start=1):
        if len(row) != len(header):
            raise ValueError(f"Row {source_count} has {len(row)} fields, expected {len(header)}")
        click, conversion, attribution, impression_time, conversion_time, conversion_id = (
            validate_source_row(row, positions, source_count)
        )
        labels[(click, conversion, attribution)] += 1
        max_impression_time = max(max_impression_time, impression_time)
        max_conversion_time = max(max_conversion_time, conversion_time)
        if conversion != "1":
            continue
        if click == "0":
            conversion_without_click_rows += 1
        ids_by_attribution[attribution].add(conversion_id)
        conversion_counts[conversion_id] += 1
        delay = conversion_time - impression_time
        min_delay = min(min_delay, delay)
        max_delay = max(max_delay, delay)
        identity = (row[positions["uid"]], conversion_time)
        first = first_identity.setdefault(conversion_id, identity)
        if first[0] != identity[0]:
            conflicting_users.add(conversion_id)
        if first[1] != identity[1]:
            conflicting_times.add(conversion_id)

    if not conversion_counts:
        raise ValueError("Source has no conversion-positive rows")
    impressions_per_id = sorted(conversion_counts.values())
    positive_rows = sum(conversion_counts.values())
    return {
        "source_rows": source_count,
        "source_label_counts": {
            ",".join(label): count for label, count in sorted(labels.items())
        },
        "source_max_impression_time_seconds": max_impression_time,
        "source_max_conversion_time_seconds": max_conversion_time,
        "source_conversion_positive_impression_rows": positive_rows,
        "source_conversion_without_click_rows": conversion_without_click_rows,
        "source_distinct_positive_conversion_ids": len(conversion_counts),
        "distinct_positive_conversion_ids_by_attribution": {
            attribution: len(ids) for attribution, ids in ids_by_attribution.items()
        },
        "positive_conversion_ids_with_both_attribution_labels": len(
            ids_by_attribution["0"] & ids_by_attribution["1"]
        ),
        "conversion_ids_with_multiple_users": len(conflicting_users),
        "conversion_ids_with_multiple_conversion_timestamps": len(conflicting_times),
        "impressions_per_positive_conversion_id": {
            "min": impressions_per_id[0],
            "median": impressions_per_id[len(impressions_per_id) // 2],
            "p90": impressions_per_id[int(len(impressions_per_id) * 0.90)],
            "p99": impressions_per_id[int(len(impressions_per_id) * 0.99)],
            "max": impressions_per_id[-1],
            "single_impression_ids": sum(count == 1 for count in impressions_per_id),
            "multiple_impression_ids": sum(count > 1 for count in impressions_per_id),
        },
        "positive_conversion_delay_seconds": {"min": min_delay, "max": max_delay},
        "label_timing_validation": "passed",
        "feature_inputs": list(CATEGORICAL_FEATURES),
        "excluded_source_fields": [
            field for field in header if field not in CATEGORICAL_FEATURES
        ],
        "evaluation_scope": (
            "retrospective impression-time split; outcomes can occur up to 30 days later"
        ),
        "published_conversion_count_reconciliation": {
            "source": "https://ailab.criteo.com/criteo-attribution-modeling-bidding-dataset/",
            "published_headline": "45K conversions",
            "status": "unresolved",
            "reason": (
                "Observed conversion_id values exceed the headline count and some values "
                "occur with multiple users or conversion timestamps"
            ),
        },
    }


def original_train_multiset(
    rows: csv.reader, train_cutoff: int
) -> tuple[list[str], Counter[tuple[str, ...]], int, int, str]:
    """Retain the original rank-split train rows, including boundary ties."""
    header = next(rows)
    positions = {field: offset for offset, field in enumerate(header)}
    if set(REQUIRED_FIELDS) - positions.keys():
        raise ValueError("Original sample is missing required columns")
    retained: Counter[tuple[str, ...]] = Counter()
    evaluation_hash = hashlib.sha256()
    prior_timestamp = -1
    sample_rows = 0
    evaluation_rows = 0
    for sample_rows, row in enumerate(rows, start=1):
        if len(row) != len(header):
            raise ValueError(f"Original sample row {sample_rows} has wrong column count")
        timestamp = int(row[positions["timestamp"]])
        if timestamp < prior_timestamp:
            raise ValueError("Original sample is not sorted by impression time")
        prior_timestamp = timestamp
        if timestamp < train_cutoff:
            retained[tuple(row)] += 1
        else:
            evaluation_hash.update("\t".join(row).encode("utf-8") + b"\n")
            evaluation_rows += 1
    return header, retained, sample_rows, evaluation_rows, evaluation_hash.hexdigest()


def select_additional_train_rows(
    rows: csv.reader,
    original_train: Counter[tuple[str, ...]],
    spec: ExpansionSpec,
) -> tuple[list[list[str]], dict[str, int]]:
    """Sample earlier source impressions after removing the original train multiset."""
    if spec.additional_rows < 1:
        raise ValueError("Additional training row count must be positive")
    header = next(rows)
    if tuple(header) != spec.expected_header:
        raise ValueError("Source and original sample columns differ")
    positions = {field: offset for offset, field in enumerate(header)}
    unmatched_original = original_train.copy()
    sampled: list[list[str]] = []
    rng = random.Random(spec.seed)
    eligible_rows = 0
    candidate_rows = 0
    matched_original_rows = 0
    source_rows = 0
    for source_rows, row in enumerate(rows, start=1):
        if len(row) != len(header):
            raise ValueError(f"Source row {source_rows} has wrong column count")
        _, _, _, timestamp, _, _ = validate_source_row(row, positions, source_rows)
        if timestamp >= spec.train_cutoff:
            continue
        eligible_rows += 1
        raw_row = tuple(row)
        if unmatched_original[raw_row]:
            unmatched_original[raw_row] -= 1
            matched_original_rows += 1
            continue
        candidate_rows += 1
        if candidate_rows <= spec.additional_rows:
            sampled.append(row)
        else:
            replacement = rng.randrange(candidate_rows)
            if replacement < spec.additional_rows:
                sampled[replacement] = row
    if any(unmatched_original.values()):
        raise ValueError("Not all original training rows were found in the source")
    if len(sampled) != spec.additional_rows:
        raise ValueError(f"Only {len(sampled)} extra rows; expected {spec.additional_rows}")
    sampled.sort(key=lambda row: int(row[positions["timestamp"]]))
    return sampled, {
        "source_rows_scanned": source_rows,
        "eligible_source_train_rows": eligible_rows,
        "eligible_source_rows_excluding_original": candidate_rows,
        "original_train_rows_matched": matched_original_rows,
    }


def inspect_sample(rows: list[list[str]]) -> dict[str, object]:
    """Summarize time splits and categorical features without training a model."""
    header, *sample = rows
    positions = {field: offset for offset, field in enumerate(header)}
    timestamps = [int(row[positions["timestamp"]]) for row in sample]
    train_end = timestamps[int(len(sample) * 0.70)]
    validation_end = timestamps[int(len(sample) * 0.85)]
    splits: dict[str, Counter[str]] = {
        "train": Counter(),
        "validation": Counter(),
        "test": Counter(),
    }
    split_user_ids: dict[str, set[str]] = {name: set() for name in splits}
    split_positive_conversion_ids: dict[str, set[str]] = {name: set() for name in splits}
    unique_categories = {field: set() for field in CATEGORICAL_FEATURES}
    missing_categories: Counter[str] = Counter()
    conversion_ids: set[str] = set()
    conversion_rows = 0
    conversion_delays: list[int] = []
    for row in sample:
        impression_time = int(row[positions["timestamp"]])
        split = (
            "train"
            if impression_time < train_end
            else "validation"
            if impression_time < validation_end
            else "test"
        )
        splits[split]["rows"] += 1
        split_user_ids[split].add(row[positions["uid"]])
        for field in LABEL_FIELDS:
            splits[split][field] += int(row[positions[field]])
        splits[split]["joint"] += int(row[positions["click"]]) * int(
            row[positions["conversion"]]
        )
        if row[positions["conversion"]] == "1":
            conversion_rows += 1
            conversion_id = row[positions["conversion_id"]]
            conversion_ids.add(conversion_id)
            split_positive_conversion_ids[split].add(conversion_id)
            conversion_delays.append(
                int(row[positions["conversion_timestamp"]]) - impression_time
            )
        for field in CATEGORICAL_FEATURES:
            category = row[positions[field]]
            unique_categories[field].add(category)
            if category in ("", "-1"):
                missing_categories[field] += 1

    if any(counts["rows"] == 0 for counts in splits.values()):
        raise ValueError("Temporal sample contains an empty split")
    if not conversion_delays:
        raise ValueError("Sample contains no conversion-positive rows")
    conversion_delays.sort()
    split_pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    return {
        "columns": header,
        "sample_rows": len(sample),
        "sample_time_range_seconds": [timestamps[0], timestamps[-1]],
        "split_boundaries_seconds": [train_end, validation_end],
        "splits": {
            name: {
                **dict(counts),
                "click_prevalence": counts["click"] / counts["rows"],
                "joint_prevalence": counts["joint"] / counts["rows"],
                "distinct_users": len(split_user_ids[name]),
                "distinct_positive_conversion_ids": len(split_positive_conversion_ids[name]),
            }
            for name, counts in splits.items()
        },
        "positive_conversion_id_overlap": {
            f"{first}_{second}": len(
                split_positive_conversion_ids[first] & split_positive_conversion_ids[second]
            )
            for first, second in split_pairs
        },
        "user_id_overlap": {
            f"{first}_{second}": len(split_user_ids[first] & split_user_ids[second])
            for first, second in split_pairs
        },
        "test_user_seen_in_train_rate": len(
            split_user_ids["train"] & split_user_ids["test"]
        ) / len(split_user_ids["test"]),
        "categorical_distinct_counts": {
            name: len(categories) for name, categories in unique_categories.items()
        },
        "categorical_missing_counts": {
            field: missing_categories[field] for field in CATEGORICAL_FEATURES
        },
        "categorical_missing_rates": {
            field: missing_categories[field] / len(sample) for field in CATEGORICAL_FEATURES
        },
        "conversion_positive_rows": conversion_rows,
        "conversion_without_click_rows": sum(
            counts["conversion"] - counts["joint"] for counts in splits.values()
        ),
        "distinct_positive_conversion_ids": len(conversion_ids),
        "conversion_delay_seconds": {
            "min": conversion_delays[0],
            "median": conversion_delays[len(conversion_delays) // 2],
            "p90": conversion_delays[int(len(conversion_delays) * 0.90)],
            "max": conversion_delays[-1],
        },
    }


@app.function(cpu=1.0, memory=8192, timeout=1200, volumes={"/data": volume})
def run_pilot(sample_size: int = SAMPLE_SIZE) -> dict[str, object]:
    if sample_size == SAMPLE_SIZE:
        sample_path = SAMPLE_PATH
    elif sample_size == LARGE_SAMPLE_SIZE:
        sample_path = LARGE_SAMPLE_PATH
    else:
        raise ValueError(f"Unsupported sample size: {sample_size}")

    with urlopen(SOURCE_URL, timeout=120) as response:
        with gzip.GzipFile(fileobj=response) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as decoded:
                rows, source_summary = (
                    select_sample(csv.reader(decoded, delimiter="\t"), sample_size, SAMPLE_SEED)
                )

    summary = inspect_sample(rows)
    with sample_path.open("wb") as destination:
        with gzip.GzipFile(fileobj=destination, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as encoded:
                writer = csv.writer(encoded, delimiter="\t", lineterminator="\n")
                writer.writerows(rows)
    volume.commit()
    with sample_path.open("rb") as sample_file:
        sample_sha256 = hashlib.file_digest(sample_file, "sha256").hexdigest()

    summary.update(source_summary)
    summary.update(
        {
            "source_url": SOURCE_URL,
            "source_revision": SOURCE_REVISION,
            "sample_volume_path": str(sample_path),
            "sample_gzip_bytes": sample_path.stat().st_size,
            "sample_gzip_sha256": sample_sha256,
            "sample_seed": SAMPLE_SEED,
        }
    )
    return summary


@app.function(cpu=1.0, memory=4096, timeout=1800)
def run_source_validity_audit() -> dict[str, object]:
    start = time.perf_counter()
    source_hash = hashlib.sha256()
    with tempfile.TemporaryFile() as source_file:
        with urlopen(SOURCE_URL, timeout=120) as response:
            while chunk := response.read(1024 * 1024):
                source_hash.update(chunk)
                source_file.write(chunk)
        source_bytes = source_file.tell()
        source_file.seek(0)
        with gzip.GzipFile(fileobj=source_file) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as decoded:
                summary = summarize_source_validity(csv.reader(decoded, delimiter="\t"))
    summary.update(
        {
            "source_url": SOURCE_URL,
            "source_revision": SOURCE_REVISION,
            "source_gzip_sha256": source_hash.hexdigest(),
            "source_gzip_bytes": source_bytes,
            "audit_utc": datetime.now(timezone.utc).isoformat(),
            "audit_elapsed_seconds": time.perf_counter() - start,
        }
    )
    return summary


@app.function(cpu=1.0, memory=16384, timeout=1800, volumes={"/data": volume})
def run_train_expansion(
    train_cutoff: int,
    original_train_rows: int,
    expected_sample_sha256: str,
    expected_source_sha256: str,
    expected_source_rows: int,
) -> dict[str, object]:
    start = time.perf_counter()
    with LARGE_SAMPLE_PATH.open("rb") as sample_file:
        sample_sha256 = hashlib.file_digest(sample_file, "sha256").hexdigest()
    if sample_sha256 != expected_sample_sha256:
        raise ValueError("Original sample hash differs from the saved audit")
    with gzip.open(LARGE_SAMPLE_PATH, "rt", encoding="utf-8", newline="") as decoded:
        header, retained, sample_rows, evaluation_rows, evaluation_sha256 = (
            original_train_multiset(csv.reader(decoded, delimiter="\t"), train_cutoff)
        )
    if sample_rows != LARGE_SAMPLE_SIZE or sum(retained.values()) != original_train_rows:
        raise ValueError("Original sample split differs from the saved audit")

    source_hash = hashlib.sha256()
    with tempfile.TemporaryFile() as source_file:
        with urlopen(SOURCE_URL, timeout=120) as response:
            while chunk := response.read(1024 * 1024):
                source_hash.update(chunk)
                source_file.write(chunk)
        if source_hash.hexdigest() != expected_source_sha256:
            raise ValueError("Pinned source bytes differ from the full-source audit")
        source_file.seek(0)
        with gzip.GzipFile(fileobj=source_file) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as decoded:
                additional, scan = select_additional_train_rows(
                    csv.reader(decoded, delimiter="\t"),
                    retained,
                    ExpansionSpec(
                        tuple(header), train_cutoff,
                        EXPANDED_TRAIN_ROWS - original_train_rows, EXPANSION_SEED,
                    ),
                )
    if scan["source_rows_scanned"] != expected_source_rows:
        raise ValueError("Pinned source row count differs from the full-source audit")

    temporary_fd, temporary_name = tempfile.mkstemp(
        prefix=".train_extra_", suffix=".tsv.gz", dir="/data"
    )
    os.close(temporary_fd)
    temporary_path = Path(temporary_name)
    try:
        with temporary_path.open("wb") as destination:
            with gzip.GzipFile(filename="", fileobj=destination, mode="wb", mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as encoded:
                    writer = csv.writer(encoded, delimiter="\t", lineterminator="\n")
                    writer.writerow(header)
                    writer.writerows(additional)
        with temporary_path.open("rb") as extra_file:
            additional_sha256 = hashlib.file_digest(extra_file, "sha256").hexdigest()
        output_path = Path("/data") / (
            f"train_extra_{len(additional)}_seed_{EXPANSION_SEED}_"
            f"{additional_sha256[:16]}.tsv.gz"
        )
        if output_path.exists():
            with output_path.open("rb") as existing_file:
                if hashlib.file_digest(existing_file, "sha256").hexdigest() != additional_sha256:
                    raise ValueError("Existing training artifact has different bytes")
        else:
            os.replace(temporary_path, output_path)
        volume.commit()
    finally:
        temporary_path.unlink(missing_ok=True)

    return {
        **scan,
        "source_url": SOURCE_URL,
        "source_revision": SOURCE_REVISION,
        "source_gzip_sha256": source_hash.hexdigest(),
        "original_sample_volume_path": str(LARGE_SAMPLE_PATH),
        "original_sample_gzip_sha256": sample_sha256,
        "original_sample_rows": sample_rows,
        "original_train_rows": original_train_rows,
        "original_evaluation_rows": evaluation_rows,
        "original_evaluation_rows_sha256": evaluation_sha256,
        "train_cutoff_seconds": train_cutoff,
        "additional_train_rows": len(additional),
        "expanded_train_rows": original_train_rows + len(additional),
        "additional_train_seed": EXPANSION_SEED,
        "additional_train_volume_path": str(output_path),
        "additional_train_gzip_sha256": additional_sha256,
        "additional_train_gzip_bytes": output_path.stat().st_size,
        "feature_inputs": list(CATEGORICAL_FEATURES),
        "label_definition": "click * conversion within 30 days of impression",
        "evaluation_scope": "retrospective fixed validation and test rows from original sample",
        "sampled_utc": datetime.now(timezone.utc).isoformat(),
        "sampling_elapsed_seconds": time.perf_counter() - start,
    }


@app.local_entrypoint()
def audit() -> None:
    summary = run_source_validity_audit.remote()
    summary["audit_code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    SOURCE_AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SOURCE_AUDIT_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


@app.local_entrypoint()
def expand_train() -> None:
    sample_audit = json.loads(LARGE_RESULT_PATH.read_text())
    source_audit = json.loads(SOURCE_AUDIT_PATH.read_text())
    if sample_audit["source_revision"] != source_audit["source_revision"]:
        raise ValueError("Original sample and source audit use different source revisions")
    summary = run_train_expansion.remote(
        sample_audit["split_boundaries_seconds"][0],
        sample_audit["splits"]["train"]["rows"],
        sample_audit["sample_gzip_sha256"],
        source_audit["source_gzip_sha256"],
        source_audit["source_rows"],
    )
    summary["split_boundaries_seconds"] = sample_audit["split_boundaries_seconds"]
    summary["sampling_code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    EXPANSION_RESULT_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


@app.local_entrypoint()
def main(sample_size: int = SAMPLE_SIZE) -> None:
    if sample_size not in (SAMPLE_SIZE, LARGE_SAMPLE_SIZE):
        raise ValueError(f"Unsupported sample size: {sample_size}")
    summary = run_pilot.remote(sample_size)
    if sample_size == LARGE_SAMPLE_SIZE:
        summary["sampler_code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        LARGE_RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
        LARGE_RESULT_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


def self_check() -> None:
    header = [
        "timestamp",
        "uid",
        "conversion_timestamp",
        "conversion_id",
        *CATEGORICAL_FEATURES,
        *LABEL_FIELDS,
    ]
    rows = [
        [str(index), f"user-{index}", str(index + 10), str(index), *(["a"] * 10), "1", "1", "0"]
        for index in range(10)
    ]
    selected, source_summary = select_sample(
        iter([header, *rows]), 4, 42
    )
    assert source_summary["source_rows"] == 10
    assert len(selected) == 5
    assert source_summary["source_label_counts"] == {"1,1,0": 10}
    assert source_summary["source_distinct_positive_conversion_ids"] == 10
    assert (
        source_summary["source_max_impression_time_seconds"],
        source_summary["source_max_conversion_time_seconds"],
    ) == (9, 19)
    assert inspect_sample(selected)["conversion_positive_rows"] == 4


if __name__ == "__main__" and sys.argv[1:] == ["--self-check"]:
    self_check()
