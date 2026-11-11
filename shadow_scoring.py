"""Replay fixed seven-day models from feature-only logged impressions."""

from __future__ import annotations

import csv
import gzip
import hashlib
import itertools
import json
import math
import resource
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import modal

import horizon_study
import spike
from seven_day_train import WINDOWS, sha256_file
from train import BATCH_SIZE, FEATURE_FIELDS, encode_impressions

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
STATUS_PATH = RESULTS / "shadow_scoring_status.json"
DATA_MANIFEST_PATH = RESULTS / "seven_day_scale_data_manifest.json"
COMPARISON_PATH = RESULTS / "seven_day_scale_comparison.json"
DATA_MANIFEST_SHA256 = "4945a277648bd2eef82ea987b2b173fbfc71d2578e9770aa83bec39ba004b343"
COMPARISON_SHA256 = "ae77cfc78e4242ceca1884129302faa3eb28948534870535c791b69826b3fe9d"
ARCHIVE_CONFIG_SHA256 = "87c6d1ffbbc4fdfb686097dd883c78c88886ff9cbd0f99ce6c871d0b3e8e6d6d"
ARCHIVE_ROOT = Path("/data/seven_day_scale_experiment/87c6d1ffbbc4fdfb")
RUN_ROOT = Path("/data/shadow_scoring")
SOURCE_PATH = Path("/data/seven_day_scale_test_500k_seed_2027.tsv.gz")
MODEL_ARMS = ("direct_joint_mlp", "mmoe_3_experts")
SEED = 42
ROWS = 500_000
FEATURE_ONLY_FIELDS = ("row_index", "timestamp", *FEATURE_FIELDS)
SCORE_FIELDS = ("row_index", "direct_joint_probability", "mmoe_joint_probability")
BATCH_TIMINGS_NAME = "batch_timings.json"
REFERENCE_FIELDS = (
    "row_index", "click_label", "joint7_label", "click_probability", "joint_probability",
)
PARITY_ABS_TOLERANCE = 1e-6
CPU_CORES = 2.0
MEMORY_MIB = 8192
TIMEOUT_SECONDS = 900
CPU_USD_PER_CORE_SECOND = 0.0000131
MEMORY_USD_PER_GIB_SECOND = 0.00000222
CODE_FILES = (
    "shadow_scoring.py", "horizon_study.py", "models.py", "train.py", "spike.py",
    "seven_day_train.py", "seven_day_scale_train.py", "seven_day_data.py",
    "seven_day_scale_data.py", "pilot.py", "holdout.py", "audit_mtl_value.py",
    "click_loss_ablation.py",
)

app = modal.App("ad-multitask-ranking-shadow-scoring")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = horizon_study.image.add_local_python_source("horizon_study")


@dataclass(frozen=True)
class FeatureRow:
    row_index: int
    timestamp: int
    categories: tuple[str, ...]


def percentile_nearest(values: list[float], fraction: float) -> float:
    if not values or not 0 <= fraction <= 1:
        raise ValueError("Percentile input is invalid")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def summarize_batch_timings(samples: dict[str, list[float]]) -> dict[str, dict]:
    if set(samples) != set(MODEL_ARMS) or any(not values for values in samples.values()):
        raise ValueError("Both arms require recorded batch timings")
    if len({len(values) for values in samples.values()}) != 1:
        raise ValueError("Both arms must have the same number of batches")
    if any(not math.isfinite(sample) or sample < 0
           for values in samples.values() for sample in values):
        raise ValueError("Batch timing samples must be finite and nonnegative")
    return {
        arm: {
            "batch_count": len(samples[arm]), "batch_size": BATCH_SIZE,
            "p50_encode_and_forward_ms": 1000 * percentile_nearest(samples[arm], 0.5),
            "p95_encode_and_forward_ms": 1000 * percentile_nearest(samples[arm], 0.95),
            "scope": (
                "CPU batches up to fixed size; includes final partial batch, "
                "not per-request latency"
            ),
        }
        for arm in MODEL_ARMS
    }


def requested_compute_at_timeout_usd() -> float:
    return TIMEOUT_SECONDS * (
        CPU_CORES * CPU_USD_PER_CORE_SECOND
        + MEMORY_MIB / 1024 * MEMORY_USD_PER_GIB_SECOND
    )


def _verified_context(context: dict[str, object]) -> tuple[dict, dict, Path, str]:
    manifest_text = str(context["data_manifest_text"])
    comparison_text = str(context["comparison_text"])
    if (
        hashlib.sha256(manifest_text.encode("utf-8")).hexdigest() != DATA_MANIFEST_SHA256
        or hashlib.sha256(comparison_text.encode("utf-8")).hexdigest()
        != COMPARISON_SHA256
    ):
        raise ValueError("Pinned input manifest or comparison changed")
    code_hashes = context["code_sha256"]
    if not isinstance(code_hashes, dict) or set(code_hashes) != set(CODE_FILES):
        raise ValueError("Code identity is incomplete")
    for name, expected_hash in code_hashes.items():
        if sha256_file(ROOT / name) != expected_hash:
            raise ValueError(f"Code bytes changed in transit: {name}")
    data_manifest = json.loads(manifest_text)
    comparison = json.loads(comparison_text)
    source = data_manifest["test_selection"]
    provenance = comparison["provenance"]
    if (source["volume_path"] != str(SOURCE_PATH) or source["rows"] != ROWS
            or source["requested_rows"] != ROWS):
        raise ValueError("Pinned seven-day source or model recipe changed")
    if (provenance["data_manifest_sha256"] != DATA_MANIFEST_SHA256
            or provenance["expanded_config_sha256"] != ARCHIVE_CONFIG_SHA256
            or tuple(FEATURE_FIELDS) != FEATURE_ONLY_FIELDS[2:]):
        raise ValueError("Pinned seven-day source or model recipe changed")
    configuration = {
        "purpose": "offline feature-only shadow scoring on logged impressions",
        "working_objective": "click and conversion within seven days after impression",
        "source_sha256": source["gzip_sha256"],
        "data_manifest_sha256": DATA_MANIFEST_SHA256,
        "comparison_sha256": COMPARISON_SHA256,
        "archive_index_sha256": provenance["expanded_archive_index_sha256"],
        "archive_config_sha256": ARCHIVE_CONFIG_SHA256,
        "arms": list(MODEL_ARMS), "seed": SEED,
        "feature_fields": list(FEATURE_ONLY_FIELDS),
        "score_fields": list(SCORE_FIELDS),
        "batch_size": BATCH_SIZE, "parity_abs_tolerance": PARITY_ABS_TOLERANCE,
        "code_sha256": code_hashes,
        "resource_request": {
            "cpu_cores": CPU_CORES, "memory_mib": MEMORY_MIB,
            "timeout_seconds": TIMEOUT_SECONDS,
        },
    }
    config_hash = hashlib.sha256(
        json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return data_manifest, comparison, RUN_ROOT / config_hash[:16], config_hash


def project_feature_snapshot(
    raw_path: Path, expected_raw_hash: str, expected_schema: list[str],
    output_path: Path, expected_rows: int,
) -> dict[str, object]:
    spike.verify_artifact(raw_path, expected_raw_hash)
    count = 0
    missing = dict.fromkeys(FEATURE_FIELDS, 0)
    start, end = WINDOWS["test"]
    with gzip.open(raw_path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if reader.fieldnames != expected_schema:
            raise ValueError("Raw source schema differs from the pinned manifest")

        def feature_rows():
            nonlocal count
            for record in reader:
                if None in record or any(field is None for field in record.values()):
                    raise ValueError("Raw source row has a wrong field count")
                timestamp = int(record["timestamp"])
                if not start <= timestamp < end:
                    raise ValueError("Raw source impression is outside the pinned window")
                for field in FEATURE_FIELDS:
                    missing[field] += not bool(record[field])
                yield (count, timestamp, *(record[field] for field in FEATURE_FIELDS))
                count += 1
            if count != expected_rows:
                raise ValueError("Raw source row count differs from the pinned manifest")

        snapshot_hash = spike.atomic_write_tsv_gzip(
            output_path, FEATURE_ONLY_FIELDS, feature_rows()
        )
    return {"path": output_path.name, "sha256": snapshot_hash,
            "rows": count, "missing_feature_counts": missing}


def read_feature_snapshot(
    path: Path, expected_hash: str, expected_rows: int,
):
    spike.verify_artifact(path, expected_hash)
    count = 0
    start, end = WINDOWS["test"]
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if reader.fieldnames != list(FEATURE_ONLY_FIELDS):
            raise ValueError("Scoring input must contain feature-only columns")
        for record in reader:
            if None in record or any(field is None for field in record.values()):
                raise ValueError("Feature snapshot row has a wrong field count")
            row_index = int(record["row_index"])
            timestamp = int(record["timestamp"])
            if row_index != count or not start <= timestamp < end:
                raise ValueError("Feature snapshot order or window changed")
            yield FeatureRow(
                row_index, timestamp,
                tuple(record[field] for field in FEATURE_FIELDS),
            )
            count += 1
    if count != expected_rows:
        raise ValueError("Feature snapshot row count changed")


def score_feature_snapshot(
    snapshot: dict[str, object], output_path: Path,
    checkpoints: dict[str, tuple[Path, str]], archive_config_hash: str,
) -> dict[str, object]:
    import torch

    torch.set_num_threads(2)
    models = {
        arm: horizon_study._restore_checkpoint(
            checkpoints[arm][0], checkpoints[arm][1], archive_config_hash, arm, SEED
        )
        for arm in MODEL_ARMS
    }
    unknown_counts = {arm: dict.fromkeys(FEATURE_FIELDS, 0) for arm in MODEL_ARMS}
    scores: dict[str, list[float]] = {arm: [] for arm in MODEL_ARMS}
    batch_seconds: dict[str, list[float]] = {arm: [] for arm in MODEL_ARMS}
    count = 0
    expected_rows = int(snapshot["rows"])
    snapshot_path = output_path.parent / str(snapshot["path"])
    rows = read_feature_snapshot(snapshot_path, str(snapshot["sha256"]), expected_rows)

    def scored_rows():
        nonlocal count
        while batch := list(itertools.islice(rows, BATCH_SIZE)):
            probabilities: dict[str, list[float]] = {}
            for arm in MODEL_ARMS:
                model, vocabulary = models[arm]
                started = time.perf_counter()
                encoded, unknowns = encode_impressions(batch, vocabulary)
                features = torch.tensor(encoded, dtype=torch.long)
                with torch.inference_mode():
                    if arm == "direct_joint_mlp":
                        joint_probability = model(features)
                    else:
                        click_probability, conditional_probability = model(features)
                        joint_probability = click_probability * conditional_probability
                probabilities[arm] = joint_probability.tolist()
                batch_seconds[arm].append(time.perf_counter() - started)
                for field, missing_count in unknowns.items():
                    unknown_counts[arm][field] += missing_count
                if any(not math.isfinite(score) or not 0 <= score <= 1
                       for score in probabilities[arm]):
                    raise ValueError("Shadow model produced an invalid probability")
                scores[arm].extend(probabilities[arm])
            for position, row in enumerate(batch):
                count += 1
                yield (
                    row.row_index,
                    repr(probabilities["direct_joint_mlp"][position]),
                    repr(probabilities["mmoe_3_experts"][position]),
                )

    scores_hash = spike.atomic_write_tsv_gzip(output_path, SCORE_FIELDS, scored_rows())
    if count != expected_rows:
        raise ValueError("Shadow score row count differs from the snapshot")
    timing = summarize_batch_timings(batch_seconds)
    timing_path = output_path.parent / BATCH_TIMINGS_NAME
    timing_hash = spike.atomic_write_json(timing_path, {
        "unit": "seconds", "batch_size": BATCH_SIZE, "rows": count,
        "scope": "encode and forward on CPU batches up to fixed size; includes final partial batch",
        "samples_by_arm": batch_seconds,
    })
    distributions = {
        arm: {
            "min": min(scores[arm]), "p50": percentile_nearest(scores[arm], 0.5),
            "p95": percentile_nearest(scores[arm], 0.95), "max": max(scores[arm]),
        }
        for arm in MODEL_ARMS
    }
    return {
        "path": output_path.name, "sha256": scores_hash, "rows": count,
        "unknown_category_counts": unknown_counts,
        "score_distributions": distributions, "batch_latency": timing,
        "batch_timings": {"path": timing_path.name, "sha256": timing_hash},
    }


def verify_prediction_parity(
    score_path: Path, score_hash: str, references: dict[str, tuple[Path, str]],
    expected_rows: int,
) -> dict[str, object]:
    for path, expected_hash in references.values():
        spike.verify_artifact(path, expected_hash)
    spike.verify_artifact(score_path, score_hash)
    max_differences = dict.fromkeys(MODEL_ARMS, 0.0)
    with (
        gzip.open(score_path, "rt", encoding="utf-8", newline="") as scores,
        gzip.open(references[MODEL_ARMS[0]][0], "rt", encoding="utf-8", newline="") as direct,
        gzip.open(references[MODEL_ARMS[1]][0], "rt", encoding="utf-8", newline="") as mmoe,
    ):
        readers = [csv.DictReader(source, delimiter="\t")
                   for source in (scores, direct, mmoe)]
        if (readers[0].fieldnames != list(SCORE_FIELDS)
                or any(reader.fieldnames != list(REFERENCE_FIELDS)
                       for reader in readers[1:])):
            raise ValueError("Shadow or archived prediction schema changed")
        count = 0
        for score_row, direct_row, mmoe_row in itertools.zip_longest(*readers):
            if any(row is None for row in (score_row, direct_row, mmoe_row)):
                raise ValueError("Shadow and archived prediction counts differ")
            if any(int(row["row_index"]) != count
                   for row in (score_row, direct_row, mmoe_row)):
                raise ValueError("Shadow and archived prediction indices differ")
            differences = {
                MODEL_ARMS[0]: abs(float(score_row[SCORE_FIELDS[1]])
                                   - float(direct_row["joint_probability"])),
                MODEL_ARMS[1]: abs(float(score_row[SCORE_FIELDS[2]])
                                   - float(mmoe_row["joint_probability"])),
            }
            for arm, difference in differences.items():
                if not math.isfinite(difference):
                    raise ValueError("Archived prediction comparison is not finite")
                max_differences[arm] = max(max_differences[arm], difference)
            count += 1
    if count != expected_rows or any(
        difference > PARITY_ABS_TOLERANCE for difference in max_differences.values()
    ):
        raise ValueError("Shadow probabilities differ from archived predictions")
    return {"rows": count, "absolute_tolerance": PARITY_ABS_TOLERANCE,
            "max_absolute_difference": max_differences}


def complete_manifest(run_directory: Path, config_sha256: str) -> dict | None:
    manifest_path = run_directory / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["status"] != "complete" or manifest["config_sha256"] != config_sha256:
        raise ValueError("Existing shadow manifest differs from fixed configuration")
    if set(manifest["artifacts"]) != {"features", "scores", "batch_timings"}:
        raise ValueError("Existing shadow manifest is missing a required artifact")
    for artifact in manifest["artifacts"].values():
        path = run_directory / artifact["path"]
        if not path.resolve().is_relative_to(run_directory.resolve()):
            raise ValueError("Shadow manifest artifact escapes run directory")
        spike.verify_artifact(path, artifact["sha256"])
    timings = json.loads(
        (run_directory / manifest["artifacts"]["batch_timings"]["path"])
        .read_text(encoding="utf-8")
    )
    latency = summarize_batch_timings(timings["samples_by_arm"])
    if (timings["unit"] != "seconds" or timings["batch_size"] != BATCH_SIZE
            or timings["rows"] != manifest["summary"]["rows"]
            or latency[MODEL_ARMS[0]]["batch_count"]
            != math.ceil(timings["rows"] / BATCH_SIZE)
            or latency != manifest["summary"]["batch_latency"]):
        raise ValueError("Recorded batch timings do not reproduce reported latency")
    return manifest


@app.function(
    image=image, cpu=CPU_CORES, memory=MEMORY_MIB, timeout=TIMEOUT_SECONDS,
    volumes={"/data": volume},
)
def run_remote(context: dict[str, object]) -> dict[str, object]:
    started = time.perf_counter()
    if requested_compute_at_timeout_usd() > 20:
        raise ValueError("Shadow compute request exceeds the project budget")
    data_manifest, comparison, run_directory, config_sha256 = _verified_context(context)
    existing = complete_manifest(run_directory, config_sha256)
    if existing is not None:
        return {
            **existing["summary"],
            "manifest_sha256": sha256_file(run_directory / "manifest.json"),
        }
    run_directory.mkdir(parents=True, exist_ok=True)
    attempt_directory = run_directory / "attempts" / uuid.uuid4().hex
    attempt_directory.mkdir(parents=True)
    selection = data_manifest["test_selection"]
    snapshot = project_feature_snapshot(
        SOURCE_PATH, selection["gzip_sha256"], selection["schema"],
        attempt_directory / "features.tsv.gz", ROWS,
    )
    comparison_provenance = comparison["provenance"]
    spike.verify_artifact(
        ARCHIVE_ROOT / "index.json",
        comparison_provenance["expanded_archive_index_sha256"],
    )
    spike.verify_artifact(
        ARCHIVE_ROOT / "manifest.json",
        comparison_provenance["expanded_archive_manifest_sha256"],
    )
    archive_index = json.loads((ARCHIVE_ROOT / "index.json").read_text(encoding="utf-8"))
    if (archive_index["status"] != "complete"
            or archive_index["config_sha256"] != ARCHIVE_CONFIG_SHA256):
        raise ValueError("Archived seven-day experiment is incomplete or changed")
    artifacts = {
        arm: archive_index["completed"][f"{arm}_seed_{SEED}"]
        for arm in MODEL_ARMS
    }
    checkpoints = {
        arm: (ARCHIVE_ROOT / artifacts[arm]["checkpoint"]["path"],
              artifacts[arm]["checkpoint"]["sha256"])
        for arm in MODEL_ARMS
    }
    predictions = {
        arm: (ARCHIVE_ROOT / artifacts[arm]["predictions"]["path"],
              artifacts[arm]["predictions"]["sha256"])
        for arm in MODEL_ARMS
    }
    scored = score_feature_snapshot(snapshot, attempt_directory / "scores.tsv.gz",
                                    checkpoints, ARCHIVE_CONFIG_SHA256)
    parity = verify_prediction_parity(
        attempt_directory / scored["path"], str(scored["sha256"]), predictions, ROWS
    )
    elapsed = time.perf_counter() - started
    summary = {
        "status": "complete",
        "scope": "offline shadow replay of displayed impressions",
        "working_objective": "click and conversion within seven days after impression",
        "default_arm": MODEL_ARMS[0], "challenger_arm": MODEL_ARMS[1],
        "rows": ROWS, "batch_latency": scored["batch_latency"],
        "unknown_category_counts": scored["unknown_category_counts"],
        "missing_feature_counts": snapshot["missing_feature_counts"],
        "score_distributions": scored["score_distributions"],
        "parity": parity,
        "source_sha256": selection["gzip_sha256"],
        "feature_snapshot_sha256": snapshot["sha256"],
        "scores_sha256": scored["sha256"],
        "batch_timings_sha256": scored["batch_timings"]["sha256"],
        "batch_timings_volume_path": str(
            attempt_directory / scored["batch_timings"]["path"]
        ),
        "checkpoint_sha256": {arm: checkpoints[arm][1] for arm in MODEL_ARMS},
        "archive_config_sha256": ARCHIVE_CONFIG_SHA256,
        "code_sha256": context["code_sha256"],
        "config_sha256": config_sha256,
        "remote_wall_seconds": elapsed,
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "requested_compute_estimate_usd": elapsed * (
            CPU_CORES * CPU_USD_PER_CORE_SECOND
            + MEMORY_MIB / 1024 * MEMORY_USD_PER_GIB_SECOND
        ),
        "estimate_scope": "requested CPU and memory; excludes startup, idle, storage, egress",
        "actual_billing_verified": False,
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "volume_path": str(run_directory),
    }
    manifest = {
        "status": "complete", "config_sha256": config_sha256,
        "artifacts": {
            "features": {
                "path": str((attempt_directory / snapshot["path"]).relative_to(run_directory)),
                "sha256": snapshot["sha256"],
            },
            "scores": {
                "path": str((attempt_directory / scored["path"]).relative_to(run_directory)),
                "sha256": scored["sha256"],
            },
            "batch_timings": {
                "path": str((attempt_directory / scored["batch_timings"]["path"])
                            .relative_to(run_directory)),
                "sha256": scored["batch_timings"]["sha256"],
            },
        },
        "summary": summary,
    }
    for artifact in manifest["artifacts"].values():
        spike.verify_artifact(run_directory / artifact["path"], artifact["sha256"])
    spike.atomic_write_json(run_directory / "manifest.json", manifest)
    volume.commit()
    return {**summary, "manifest_sha256": sha256_file(run_directory / "manifest.json")}


@app.local_entrypoint()
def run() -> None:
    context: dict[str, object] = {
        "data_manifest_text": DATA_MANIFEST_PATH.read_text(encoding="utf-8"),
        "comparison_text": COMPARISON_PATH.read_text(encoding="utf-8"),
        "code_sha256": {name: sha256_file(ROOT / name) for name in CODE_FILES},
    }
    summary = run_remote.remote(context)
    spike.atomic_write_json(STATUS_PATH, summary)
    print(json.dumps({
        "status": summary["status"], "rows": summary["rows"],
        "parity": summary["parity"], "volume_path": summary["volume_path"],
        "requested_compute_estimate_usd": summary["requested_compute_estimate_usd"],
        "actual_billing_verified": False,
    }, indent=2, sort_keys=True))
