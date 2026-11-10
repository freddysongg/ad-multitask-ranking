"""Audit feature provenance and delayed-label timing for the fixed MTL split."""

from __future__ import annotations

import csv
import gzip
import hashlib
import importlib
import json
import os
import resource
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import modal


ROOT = Path(__file__).resolve().parent
RESULT_PATH = ROOT / "results" / "temporal_validity_audit.json"
PLOT_PATH = ROOT / "results" / "temporal_validity_audit.png"
SAMPLE_AUDIT_PATH = ROOT / "results" / "pilot_1m_data.json"
SOURCE_AUDIT_PATH = ROOT / "results" / "source_validity_audit.json"
EXPANSION_AUDIT_PATH = ROOT / "results" / "train_3m_sampling.json"
SPIKE_MANIFEST_PATH = ROOT / "results" / "spike_3m" / "16367838e41322d7" / "manifest.json"
OFFICIAL_DATASET_URL = "https://ailab.criteo.com/criteo-attribution-modeling-bidding-dataset/"
PRICING_URL = "https://modal.com/pricing"
CPU_RATE = 0.0000131
MEMORY_RATE = 0.00000222
CPU_CORES = 1.0
MEMORY_MIB = 4096
TIMEOUT_SECONDS = 1800
PLOT_MEMORY_MIB = 1024
PLOT_TIMEOUT_SECONDS = 300
SECONDS_PER_DAY = 86400
WINDOW_SECONDS = 30 * SECONDS_PER_DAY
DELAY_BUCKETS = ("under_1_day", "1_to_7_days", "7_to_14_days", "14_to_30_days")

app = modal.App("ad-ranking-temporal-validity-audit")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
data_image = modal.Image.debian_slim(python_version="3.11").add_local_python_source(
    "pilot", "train"
)
plot_image = modal.Image.debian_slim(python_version="3.11").uv_pip_install(
    "matplotlib==3.11.2"
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def delay_bucket(delay_seconds: int) -> str:
    if not 0 <= delay_seconds <= WINDOW_SECONDS:
        raise ValueError("Positive conversion delay is outside 30 days")
    if delay_seconds < SECONDS_PER_DAY:
        return DELAY_BUCKETS[0]
    if delay_seconds < 7 * SECONDS_PER_DAY:
        return DELAY_BUCKETS[1]
    if delay_seconds < 14 * SECONDS_PER_DAY:
        return DELAY_BUCKETS[2]
    return DELAY_BUCKETS[3]


def scan_rows(
    rows: Iterable[list[str]], boundaries: tuple[int, int], *, extra_train: bool = False
) -> dict[str, dict[str, object]]:
    from pilot import REQUIRED_FIELDS, validate_source_row

    iterator = iter(rows)
    header = next(iterator)
    if not set(REQUIRED_FIELDS).issubset(header):
        raise ValueError("Selected file is missing audited source columns")
    positions = {field: header.index(field) for field in REQUIRED_FIELDS}
    counts: dict[str, Counter[str]] = {
        name: Counter() for name in ("train", "validation", "test")
    }
    for row_number, row in enumerate(iterator, start=1):
        if len(row) != len(header):
            raise ValueError(f"Selected row {row_number} has the wrong field count")
        click, conversion, _, impression_time, conversion_time, _ = validate_source_row(
            row, positions, row_number
        )
        if conversion == "1" and click != "1":
            raise ValueError(f"Selected row {row_number} has conversion without click")
        split = (
            "train" if impression_time < boundaries[0] else
            "validation" if impression_time < boundaries[1] else "test"
        )
        if extra_train and split != "train":
            raise ValueError("Expanded training row crosses the fixed train cutoff")
        summary = counts[split]
        summary["rows"] += 1
        summary["click_positive"] += int(click)
        summary["joint_positive"] += int(click == "1" and conversion == "1")
        summary["window_mature_by_validation_start"] += int(
            impression_time + WINDOW_SECONDS <= boundaries[0]
        )
        summary["window_mature_by_test_start"] += int(
            impression_time + WINDOW_SECONDS <= boundaries[1]
        )
        if conversion == "1":
            summary["positive_conversion_at_or_after_validation_start"] += int(
                conversion_time >= boundaries[0]
            )
            summary["positive_conversion_at_or_after_test_start"] += int(
                conversion_time >= boundaries[1]
            )
            summary[delay_bucket(conversion_time - impression_time)] += 1
    return {
        split: {
            **{field: summary[field] for field in (
                "rows", "click_positive", "joint_positive",
                "window_mature_by_validation_start", "window_mature_by_test_start",
                "positive_conversion_at_or_after_validation_start",
                "positive_conversion_at_or_after_test_start",
            )},
            "positive_delay_buckets": {bucket: summary[bucket] for bucket in DELAY_BUCKETS},
        }
        for split, summary in counts.items()
    }


def add_counts(first: dict[str, object], second: dict[str, object]) -> dict[str, object]:
    return {
        **{
            field: int(first[field]) + int(second[field])
            for field in (
                "rows", "click_positive", "joint_positive",
                "window_mature_by_validation_start", "window_mature_by_test_start",
                "positive_conversion_at_or_after_validation_start",
                "positive_conversion_at_or_after_test_start",
            )
        },
        "positive_delay_buckets": {
            bucket: first["positive_delay_buckets"][bucket]
            + second["positive_delay_buckets"][bucket]
            for bucket in DELAY_BUCKETS
        },
    }


def verify_saved_audits(
    sample_audit: dict, source_audit: dict, expansion: dict, spike_manifest: dict
) -> tuple[int, int]:
    from pilot import CATEGORICAL_FEATURES, SOURCE_REVISION, SOURCE_URL
    from train import FEATURE_FIELDS

    boundaries = tuple(sample_audit["split_boundaries_seconds"])
    if len(boundaries) != 2 or list(boundaries) != expansion["split_boundaries_seconds"]:
        raise ValueError("Fixed split boundaries differ across audits")
    if (
        source_audit["source_revision"] != SOURCE_REVISION
        or expansion["source_revision"] != SOURCE_REVISION
        or sample_audit["source_revision"] != SOURCE_REVISION
        or expansion["source_url"] != SOURCE_URL
        or source_audit["source_url"] != SOURCE_URL
    ):
        raise ValueError("Pinned source lineage differs")
    if expansion["source_gzip_sha256"] != source_audit["source_gzip_sha256"]:
        raise ValueError("Source hashes differ")
    if (
        expansion["original_sample_gzip_sha256"] != sample_audit["sample_gzip_sha256"]
        or expansion["original_sample_rows"] != sample_audit["sample_rows"]
        or expansion["original_train_rows"] != sample_audit["splits"]["train"]["rows"]
        or expansion["expanded_train_rows"] != (
            expansion["original_train_rows"] + expansion["additional_train_rows"]
        )
    ):
        raise ValueError("Selected-row lineage differs")
    spike_config = spike_manifest["config"]
    expected_spike_fields = {
        "source_revision": SOURCE_REVISION,
        "source_gzip_sha256": source_audit["source_gzip_sha256"],
        "original_sample_gzip_sha256": sample_audit["sample_gzip_sha256"],
        "additional_train_gzip_sha256": expansion["additional_train_gzip_sha256"],
        "original_evaluation_rows_sha256": expansion["original_evaluation_rows_sha256"],
        "split_boundaries_seconds": list(boundaries),
    }
    if any(
        spike_config.get(field) != expected
        for field, expected in expected_spike_fields.items()
    ):
        raise ValueError("Spike manifest differs from audited inputs")
    expected_features = ("campaign", *(f"cat{index}" for index in range(1, 10)))
    if (
        tuple(FEATURE_FIELDS) != expected_features
        or tuple(CATEGORICAL_FEATURES) != expected_features
        or tuple(expansion["feature_inputs"]) != expected_features
        or tuple(source_audit["feature_inputs"]) != expected_features
        or tuple(spike_config["features"]) != expected_features
    ):
        raise ValueError("Training features differ from display-context fields")
    for filename in ("train.py", "spike.py"):
        if sha256_file(ROOT / filename) != spike_config["code_sha256"][filename]:
            raise ValueError(f"Recorded {filename} code hash differs")
    return boundaries


@app.function(
    image=data_image, cpu=CPU_CORES, memory=MEMORY_MIB,
    timeout=TIMEOUT_SECONDS, volumes={"/data": volume},
)
def scan_selected_files(
    sample_audit: dict, expansion: dict, boundaries: tuple[int, int]
) -> dict[str, object]:
    started = time.perf_counter()
    original_path = Path(sample_audit["sample_volume_path"])
    extra_path = Path(expansion["additional_train_volume_path"])
    if (
        sha256_file(original_path) != sample_audit["sample_gzip_sha256"]
        or sha256_file(extra_path) != expansion["additional_train_gzip_sha256"]
    ):
        raise ValueError("Selected input bytes differ from saved audits")
    with gzip.open(original_path, "rt", encoding="utf-8", newline="") as source:
        original = scan_rows(csv.reader(source, delimiter="\t"), boundaries)
    with gzip.open(extra_path, "rt", encoding="utf-8", newline="") as source:
        extra = scan_rows(csv.reader(source, delimiter="\t"), boundaries, extra_train=True)
    for split in ("train", "validation", "test"):
        expected = sample_audit["splits"][split]
        observed = original[split]
        if (
            observed["rows"] != expected["rows"]
            or observed["click_positive"] != expected["click"]
            or observed["joint_positive"] != expected["joint"]
        ):
            raise ValueError(f"Original {split} labels differ from sample audit")
    if (
        extra["train"]["rows"] != expansion["additional_train_rows"]
        or extra["validation"]["rows"] != 0
        or extra["test"]["rows"] != 0
    ):
        raise ValueError("Expanded train row count differs")
    train = add_counts(original["train"], extra["train"])
    if train["rows"] != expansion["expanded_train_rows"]:
        raise ValueError("Three-million-row training set differs")
    elapsed = time.perf_counter() - started
    return {
        "original_sample": original,
        "extra_train": extra["train"],
        "expanded_train": train,
        "validation": original["validation"],
        "remote_wall_seconds": elapsed,
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


@app.function(
    image=plot_image, cpu=1, memory=PLOT_MEMORY_MIB, timeout=PLOT_TIMEOUT_SECONDS
)
def render_timing_chart(counts: dict[str, object]) -> tuple[bytes, float]:
    import io

    started = time.perf_counter()
    matplotlib = importlib.import_module("matplotlib")
    matplotlib.use("Agg")
    plt = importlib.import_module("matplotlib.pyplot")

    train = counts["expanded_train"]
    validation = counts["validation"]
    groups = (
        (
            "Train positives\nby validation start", train,
            "positive_conversion_at_or_after_validation_start",
        ),
        ("Train positives\nby test start", train, "positive_conversion_at_or_after_test_start"),
        (
            "Validation positives\nby test start", validation,
            "positive_conversion_at_or_after_test_start",
        ),
    )
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(left=0.25, right=0.97, bottom=0.24, top=0.88)
    positions = range(len(groups))
    before = [group[1]["joint_positive"] - group[1][group[2]] for group in groups]
    after = [group[1][group[2]] for group in groups]
    ax.barh(positions, before, color="#355c7d", label="event before boundary")
    ax.barh(positions, after, left=before, color="#de704a", label="event at/after boundary")
    ax.set_yticks(list(positions), [group[0] for group in groups])
    ax.invert_yaxis()
    ax.set_xlabel("Joint-positive impression rows")
    ax.set_title("When did recorded conversion events occur?")
    ax.legend(loc="lower right")
    ax.set_xlim(0, max(earlier + later for earlier, later in zip(before, after)) * 1.18)
    for position, (earlier, later) in enumerate(zip(before, after)):
        ax.text(earlier + later, position, f"  {later:,} after", va="center")
    fig.text(
        0.5, 0.04,
        "Conversion timestamps are event times, not log-arrival times. "
        "No training row has a mature 30-day window at validation start.",
        fontsize=9, color="#374151", ha="center",
    )
    output = io.BytesIO()
    fig.savefig(output, format="png", dpi=160)
    plt.close(fig)
    return output.getvalue(), time.perf_counter() - started


@app.local_entrypoint()
def main() -> None:
    sample_audit = json.loads(SAMPLE_AUDIT_PATH.read_text(encoding="utf-8"))
    source_audit = json.loads(SOURCE_AUDIT_PATH.read_text(encoding="utf-8"))
    expansion = json.loads(EXPANSION_AUDIT_PATH.read_text(encoding="utf-8"))
    spike_manifest = json.loads(SPIKE_MANIFEST_PATH.read_text(encoding="utf-8"))
    boundaries = verify_saved_audits(sample_audit, source_audit, expansion, spike_manifest)
    scan_cost_per_second = CPU_CORES * CPU_RATE + MEMORY_MIB / 1024 * MEMORY_RATE
    plot_cost_per_second = CPU_RATE + PLOT_MEMORY_MIB / 1024 * MEMORY_RATE
    worst_requested_compute = (
        TIMEOUT_SECONDS * scan_cost_per_second
        + PLOT_TIMEOUT_SECONDS * plot_cost_per_second
    )
    if worst_requested_compute >= 1:
        raise ValueError("Audit exceeds its requested-compute budget")
    counts = scan_selected_files.remote(sample_audit, expansion, boundaries)
    if counts["expanded_train"]["window_mature_by_validation_start"] != 0:
        raise ValueError("Expected no fully mature 30-day training labels at validation start")
    png, plot_wall_seconds = render_timing_chart.remote(counts)
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Temporal timing chart is not a PNG")
    result = {
        "audited_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "retrospective impression-time split, not live walk-forward training",
        "source_description_url": OFFICIAL_DATASET_URL,
        "source_revision": source_audit["source_revision"],
        "source_gzip_sha256": source_audit["source_gzip_sha256"],
        "source_rows": source_audit["source_rows"],
        "source_max_impression_time_seconds": source_audit["source_max_impression_time_seconds"],
        "source_max_conversion_time_seconds": source_audit["source_max_conversion_time_seconds"],
        "source_positive_delay_seconds": source_audit["positive_conversion_delay_seconds"],
        "sample_gzip_sha256": sample_audit["sample_gzip_sha256"],
        "extra_train_gzip_sha256": expansion["additional_train_gzip_sha256"],
        "split_boundaries_seconds": list(boundaries),
        "conversion_window_seconds": WINDOW_SECONDS,
        "feature_inputs": spike_manifest["config"]["features"],
        "feature_evidence": (
            "Criteo describes cat1-cat9 as display context; "
            "no per-field as-of logs are supplied"
        ),
        "vocabulary_evidence": (
            "pinned spike.py fits vocabulary on train only; archived code hash verified"
        ),
        "negative_label_completeness": (
            "publisher-defined 30-day label; no independent negative-row observation cutoff"
        ),
        "conversion_timestamp_scope": (
            "event time, not evidence of log ingestion or model-training availability"
        ),
        "positive_delay_scope": (
            "observed positive timestamps only; does not prove negative follow-up"
        ),
        "input_audit_sha256": {
            "pilot_1m_data.json": sha256_file(SAMPLE_AUDIT_PATH),
            "source_validity_audit.json": sha256_file(SOURCE_AUDIT_PATH),
            "train_3m_sampling.json": sha256_file(EXPANSION_AUDIT_PATH),
            "spike_manifest.json": sha256_file(SPIKE_MANIFEST_PATH),
        },
        "code_sha256": sha256_file(Path(__file__)),
        "counts": counts,
        "cost": {
            "pricing_url": PRICING_URL,
            "estimate_scope": (
                "requested CPU and memory times remote function wall time; "
                "actual billing unverified"
            ),
            "cpu_cores_requested": CPU_CORES,
            "memory_mib_requested": MEMORY_MIB,
            "timeout_seconds": TIMEOUT_SECONDS,
            "plot_memory_mib_requested": PLOT_MEMORY_MIB,
            "plot_timeout_seconds": PLOT_TIMEOUT_SECONDS,
            "plot_wall_seconds": plot_wall_seconds,
            "worst_requested_compute_usd": worst_requested_compute,
            "observed_requested_compute_usd": (
                counts["remote_wall_seconds"] * scan_cost_per_second
                + plot_wall_seconds * plot_cost_per_second
            ),
            "actual_billing_verified": False,
        },
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=RESULT_PATH.parent,
                                     delete=False) as output:
        json.dump(result, output, indent=2, sort_keys=True)
        output.write("\n")
        temporary_result = Path(output.name)
    with tempfile.NamedTemporaryFile("wb", dir=PLOT_PATH.parent, delete=False) as output:
        output.write(png)
        temporary_plot = Path(output.name)
    os.replace(temporary_result, RESULT_PATH)
    os.replace(temporary_plot, PLOT_PATH)
    print(json.dumps({
        "result_path": str(RESULT_PATH), "plot_path": str(PLOT_PATH),
        "train_rows": result["counts"]["expanded_train"]["rows"],
        "training_positives_after_validation_start": (
            result["counts"]["expanded_train"]["positive_conversion_at_or_after_validation_start"]
        ),
        "train_labels_mature_at_validation_start": (
            result["counts"]["expanded_train"]["window_mature_by_validation_start"]
        ),
    }, indent=2))
