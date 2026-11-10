"""Select an unused late-window Criteo holdout with source-row lineage."""

import csv
import gzip
import hashlib
import io
import json
import os
import random
import tempfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from urllib.request import urlopen

import modal

from pilot import (
    LARGE_SAMPLE_PATH,
    REQUIRED_FIELDS,
    SOURCE_REVISION,
    SOURCE_URL,
    validate_source_row,
)


SOURCE_AUDIT_PATH = Path(__file__).resolve().parent / "results" / "source_validity_audit.json"
SAMPLE_AUDIT_PATH = Path(__file__).resolve().parent / "results" / "pilot_1m_data.json"
HOLDOUT_ROWS = 500_000
HOLDOUT_SEED = 1729
HOLDOUT_PATH = Path("/data/holdout_500k_seed_1729.tsv.gz")
MANIFEST_PATH = Path("/data/holdout_500k_seed_1729.json")

app = modal.App("ad-multitask-ranking-holdout")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = modal.Image.debian_slim(python_version="3.11").add_local_python_source("pilot")


@dataclass(frozen=True)
class HoldoutSelection:
    cutoff_seconds: int
    sample_size: int
    seed: int
    expected_source_count: int


def sha256_file(path: Path) -> str:
    with path.open("rb") as source_file:
        return hashlib.file_digest(source_file, "sha256").hexdigest()


def ordinal_sha256(ordinals: list[int]) -> str:
    digest = hashlib.sha256()
    for ordinal in ordinals:
        digest.update(f"{ordinal}\n".encode("ascii"))
    return digest.hexdigest()


def replay_sample_ordinals(source_count: int, sample_size: int, seed: int) -> list[int]:
    if source_count < sample_size or sample_size < 1:
        raise ValueError("Source has fewer rows than the original sample")
    rng = random.Random(seed)
    slots = list(range(1, sample_size + 1))
    for source_ordinal in range(sample_size + 1, source_count + 1):
        replacement = rng.randrange(source_ordinal)
        if replacement < sample_size:
            slots[replacement] = source_ordinal
    return slots


def verify_replayed_sample(
    rows: csv.reader,
    slots: list[int],
    sample_path: Path,
    expected_source_count: int,
) -> tuple[list[str], str]:
    header = next(rows)
    if not set(REQUIRED_FIELDS).issubset(header):
        raise ValueError("Source is missing required fields")
    timestamp_column = header.index("timestamp")
    source_to_slot = {source_ordinal: slot for slot, source_ordinal in enumerate(slots)}
    selected: list[list[str] | None] = [None] * len(slots)
    source_count = 0
    for source_count, row in enumerate(rows, start=1):
        if len(row) != len(header):
            raise ValueError(f"Source row {source_count} has the wrong field count")
        slot = source_to_slot.get(source_count)
        if slot is not None:
            selected[slot] = row
    if source_count != expected_source_count or any(row is None for row in selected):
        raise ValueError("Source row count differs from the audited source")
    replayed = sorted(selected, key=lambda row: int(row[timestamp_column]))
    with gzip.open(sample_path, "rt", encoding="utf-8", newline="") as sample_file:
        saved_rows = csv.reader(sample_file, delimiter="\t")
        if next(saved_rows) != header:
            raise ValueError("Original sample header differs from the source")
        for row_number, replayed_row in enumerate(replayed, start=1):
            if next(saved_rows, None) != replayed_row:
                raise ValueError(f"Original sample differs from replay at row {row_number}")
        if next(saved_rows, None) is not None:
            raise ValueError("Original sample has extra rows")
    ordered_ordinals = sorted(slots, key=lambda ordinal: int(
        selected[source_to_slot[ordinal]][timestamp_column]
    ))
    return header, ordinal_sha256(ordered_ordinals)


def select_unused_late_rows(
    rows: csv.reader,
    expected_header: list[str],
    excluded_ordinals: set[int],
    selection: HoldoutSelection,
) -> tuple[list[tuple[int, list[str]]], int]:
    if next(rows) != expected_header:
        raise ValueError("Source header changed between scans")
    timestamp_column = expected_header.index("timestamp")
    rng = random.Random(selection.seed)
    selected: list[tuple[int, list[str]]] = []
    eligible_count = 0
    source_count = 0
    for source_count, row in enumerate(rows, start=1):
        if len(row) != len(expected_header):
            raise ValueError(f"Source row {source_count} has the wrong field count")
        if (
            source_count in excluded_ordinals
            or int(row[timestamp_column]) < selection.cutoff_seconds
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
        raise ValueError(f"Only {eligible_count} unused late rows; need {selection.sample_size}")
    selected.sort(key=lambda pair: (int(pair[1][timestamp_column]), pair[0]))
    return selected, eligible_count


@contextmanager
def source_rows(source_file: io.BufferedRandom) -> Iterator[csv.reader]:
    source_file.seek(0)
    with gzip.GzipFile(fileobj=source_file) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as decoded:
            yield csv.reader(decoded, delimiter="\t")


def write_holdout(rows: list[list[str]], path: Path) -> None:
    with path.open("wb") as destination:
        with gzip.GzipFile(filename="", fileobj=destination, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as encoded:
                csv.writer(encoded, delimiter="\t", lineterminator="\n").writerows(rows)


@app.function(cpu=1.0, memory=8192, timeout=1800, volumes={"/data": volume}, image=image)
def build_holdout(
    source_audit: dict[str, object],
    sample_audit: dict[str, object],
) -> dict[str, object]:
    expected_source_sha256 = str(source_audit["source_gzip_sha256"])
    expected_source_count = int(source_audit["source_rows"])
    expected_sample_sha256 = str(sample_audit["sample_gzip_sha256"])
    original_sample_size = int(sample_audit["sample_rows"])
    original_sample_seed = int(sample_audit["sample_seed"])
    cutoff_seconds = int(sample_audit["split_boundaries_seconds"][1])
    if sha256_file(LARGE_SAMPLE_PATH) != expected_sample_sha256:
        raise ValueError("Original sample hash differs from the saved audit")
    slots = replay_sample_ordinals(
        expected_source_count, original_sample_size, original_sample_seed
    )
    source_hash = hashlib.sha256()
    with tempfile.TemporaryFile() as source_file:
        with urlopen(SOURCE_URL, timeout=120) as response:
            while chunk := response.read(1024 * 1024):
                source_hash.update(chunk)
                source_file.write(chunk)
        if source_hash.hexdigest() != expected_source_sha256:
            raise ValueError("Pinned source bytes differ from the full-source audit")
        with source_rows(source_file) as rows:
            header, original_ordinals_hash = verify_replayed_sample(
                rows, slots, LARGE_SAMPLE_PATH, expected_source_count
            )
        with source_rows(source_file) as rows:
            selected, eligible_count = select_unused_late_rows(
                rows, header, set(slots), HoldoutSelection(
                    cutoff_seconds, HOLDOUT_ROWS, HOLDOUT_SEED, expected_source_count
                ),
            )

    positions = {field: index for index, field in enumerate(header)}
    labels: Counter[str] = Counter()
    for source_ordinal, row in selected:
        click, conversion, _, _, _, _ = validate_source_row(row, positions, source_ordinal)
        labels["click"] += int(click)
        labels["joint"] += int(click) * int(conversion)

    temporary_fd, temporary_name = tempfile.mkstemp(
        prefix=".holdout_", suffix=".tsv.gz", dir="/data"
    )
    os.close(temporary_fd)
    temporary_path = Path(temporary_name)
    try:
        write_holdout([header, *(row for _, row in selected)], temporary_path)
        holdout_hash = sha256_file(temporary_path)
        if HOLDOUT_PATH.exists() and sha256_file(HOLDOUT_PATH) != holdout_hash:
            raise ValueError("Existing holdout has different bytes")
        manifest: dict[str, object] = {
            "source_revision": SOURCE_REVISION,
            "source_gzip_sha256": source_hash.hexdigest(),
            "source_rows": expected_source_count,
            "original_sample_path": str(LARGE_SAMPLE_PATH),
            "original_sample_gzip_sha256": expected_sample_sha256,
            "original_sample_seed": original_sample_seed,
            "original_sample_rows": original_sample_size,
            "original_sample_ordered_ordinals_sha256": original_ordinals_hash,
            "late_window_start_seconds": cutoff_seconds,
            "eligible_unused_late_rows": eligible_count,
            "selection_algorithm": (
                "reservoir over eligible source ordinals, sorted by timestamp and ordinal"
            ),
            "selection_seed": HOLDOUT_SEED,
            "holdout_rows": len(selected),
            "holdout_path": str(HOLDOUT_PATH),
            "holdout_gzip_sha256": holdout_hash,
            "holdout_gzip_bytes": temporary_path.stat().st_size,
            "holdout_ordered_ordinals_sha256": ordinal_sha256(
                [source_ordinal for source_ordinal, _ in selected]
            ),
            "holdout_time_range_seconds": [
                int(selected[0][1][positions["timestamp"]]),
                int(selected[-1][1][positions["timestamp"]]),
            ],
            "click_positive_rows": labels["click"],
            "joint_positive_rows": labels["joint"],
            "scope": "unused logged impressions in the existing late time window",
        }
        encoded_manifest = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        if MANIFEST_PATH.exists():
            if MANIFEST_PATH.read_text(encoding="utf-8") != encoded_manifest:
                raise ValueError("Existing holdout manifest differs")
        if not HOLDOUT_PATH.exists():
            os.replace(temporary_path, HOLDOUT_PATH)
        if not MANIFEST_PATH.exists():
            manifest_fd, manifest_name = tempfile.mkstemp(
                prefix=".holdout_manifest_", suffix=".json", dir="/data"
            )
            os.close(manifest_fd)
            temporary_manifest = Path(manifest_name)
            try:
                temporary_manifest.write_text(encoded_manifest, encoding="utf-8")
                os.replace(temporary_manifest, MANIFEST_PATH)
            finally:
                temporary_manifest.unlink(missing_ok=True)
        volume.commit()
    finally:
        temporary_path.unlink(missing_ok=True)
    return manifest


@app.local_entrypoint()
def main() -> None:
    source_audit = json.loads(SOURCE_AUDIT_PATH.read_text(encoding="utf-8"))
    sample_audit = json.loads(SAMPLE_AUDIT_PATH.read_text(encoding="utf-8"))
    if source_audit["source_revision"] != SOURCE_REVISION:
        raise ValueError("Audited source revision changed")
    if sample_audit["source_revision"] != SOURCE_REVISION:
        raise ValueError("Sampled source revision changed")
    if source_audit["source_url"] != SOURCE_URL or sample_audit["source_url"] != SOURCE_URL:
        raise ValueError("Sample and source audits disagree on source URL")
    if sample_audit["source_rows"] != source_audit["source_rows"]:
        raise ValueError("Sample and source audits disagree on source row count")
    result = build_holdout.remote(source_audit, sample_audit)
    print(json.dumps(result, indent=2, sort_keys=True))
