"""Sample and inspect Criteo impression data on Modal."""

import csv
import gzip
import hashlib
import io
import json
import random
import sys
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import modal


SOURCE_URL = (
    "https://huggingface.co/datasets/criteo/criteo-attribution-dataset/resolve/"
    "904188a63cbad78bee43cd26ff5ee4ac77903986/"
    "criteo_attribution_dataset.tsv.gz"
)
SAMPLE_SIZE = 100_000
SAMPLE_SEED = 42
SAMPLE_PATH = Path("/data/pilot_100k.tsv.gz")
CATEGORICAL_FEATURES = ("campaign", *(f"cat{number}" for number in range(1, 10)))
LABEL_FIELDS = ("click", "conversion", "attribution")
REQUIRED_FIELDS = (
    "timestamp",
    "conversion_timestamp",
    "conversion_id",
    *CATEGORICAL_FEATURES,
    *LABEL_FIELDS,
)

app = modal.App("ad-multitask-ranking-pilot")
volume = modal.Volume.from_name("ad-multitask-ranking-data", create_if_missing=True)


def select_sample(
    rows: csv.reader, sample_size: int, seed: int
) -> tuple[list[list[str]], int, Counter[tuple[str, str, str]], int, int]:
    """Uniformly sample rows while counting labels over the full source."""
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
    for row_number, row in enumerate(rows, start=1):
        if len(row) != len(header):
            raise ValueError(f"Row {row_number} has {len(row)} fields, expected {len(header)}")
        labels[tuple(row[positions[field]] for field in LABEL_FIELDS)] += 1
        max_impression_time = max(max_impression_time, int(row[positions["timestamp"]]))
        max_conversion_time = max(
            max_conversion_time, int(row[positions["conversion_timestamp"]])
        )
        if row_number <= sample_size:
            sample.append(row)
        else:
            replacement = rng.randrange(row_number)
            if replacement < sample_size:
                sample[replacement] = row

    if len(sample) < sample_size:
        raise ValueError(f"Only {len(sample)} source rows; expected at least {sample_size}")
    sample.sort(key=lambda row: int(row[positions["timestamp"]]))
    return [header, *sample], row_number, labels, max_impression_time, max_conversion_time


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
        for field in LABEL_FIELDS:
            splits[split][field] += int(row[positions[field]])
        if row[positions["conversion"]] == "1":
            conversion_rows += 1
            conversion_ids.add(row[positions["conversion_id"]])
            conversion_delays.append(
                int(row[positions["conversion_timestamp"]]) - impression_time
            )
        for field in CATEGORICAL_FEATURES:
            category = row[positions[field]]
            unique_categories[field].add(category)
            if category in ("", "-1"):
                missing_categories[field] += 1

    conversion_delays.sort()
    return {
        "columns": header,
        "sample_rows": len(sample),
        "sample_time_range_seconds": [timestamps[0], timestamps[-1]],
        "split_boundaries_seconds": [train_end, validation_end],
        "splits": {name: dict(counts) for name, counts in splits.items()},
        "categorical_distinct_counts": {
            name: len(categories) for name, categories in unique_categories.items()
        },
        "categorical_missing_counts": dict(missing_categories),
        "conversion_positive_rows": conversion_rows,
        "distinct_positive_conversion_ids": len(conversion_ids),
        "conversion_delay_seconds": {
            "min": conversion_delays[0],
            "median": conversion_delays[len(conversion_delays) // 2],
            "p90": conversion_delays[int(len(conversion_delays) * 0.90)],
            "max": conversion_delays[-1],
        },
    }


@app.function(cpu=1.0, memory=1024, timeout=1200, volumes={"/data": volume})
def run_pilot() -> dict[str, object]:
    with urlopen(SOURCE_URL, timeout=120) as response:
        with gzip.GzipFile(fileobj=response) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as decoded:
                rows, source_count, full_labels, max_impression, max_conversion = (
                    select_sample(csv.reader(decoded, delimiter="\t"), SAMPLE_SIZE, SAMPLE_SEED)
                )

    with SAMPLE_PATH.open("wb") as destination:
        with gzip.GzipFile(fileobj=destination, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as encoded:
                writer = csv.writer(encoded, delimiter="\t", lineterminator="\n")
                writer.writerows(rows)
    volume.commit()
    with SAMPLE_PATH.open("rb") as sample_file:
        sample_sha256 = hashlib.file_digest(sample_file, "sha256").hexdigest()

    summary = inspect_sample(rows)
    summary.update(
        {
            "source_url": SOURCE_URL,
            "source_rows": source_count,
            "source_label_counts": {
                ",".join(label): count for label, count in sorted(full_labels.items())
            },
            "source_max_impression_time_seconds": max_impression,
            "source_max_conversion_time_seconds": max_conversion,
            "sample_volume_path": str(SAMPLE_PATH),
            "sample_gzip_bytes": SAMPLE_PATH.stat().st_size,
            "sample_gzip_sha256": sample_sha256,
            "sample_seed": SAMPLE_SEED,
        }
    )
    return summary


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(run_pilot.remote(), indent=2, sort_keys=True))


def self_check() -> None:
    header = ["timestamp", "conversion_timestamp", "conversion_id", *CATEGORICAL_FEATURES, *LABEL_FIELDS]
    rows = [
        [str(index), str(index + 10), str(index), *(["a"] * 10), "1", "1", "0"]
        for index in range(10)
    ]
    selected, count, labels, max_impression, max_conversion = select_sample(
        iter([header, *rows]), 4, 42
    )
    assert count == 10
    assert len(selected) == 5
    assert labels[("1", "1", "0")] == 10
    assert (max_impression, max_conversion) == (9, 19)
    assert inspect_sample(selected)["conversion_positive_rows"] == 4


if __name__ == "__main__" and sys.argv[1:] == ["--self-check"]:
    self_check()
