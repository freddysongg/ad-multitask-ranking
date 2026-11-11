"""Reconstruct fixed seven-day feedback maturity for saved shadow scores."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import itertools
import json
import math
from pathlib import Path

import modal

import horizon_study
import shadow_scoring as shadow
import spike
from click_loss_ablation import top_k_capture
from report_holdout import _binary_metrics as binary_metrics
from seven_day_train import HORIZON_SECONDS, WINDOWS, joint7_label, sha256_file
from train import FEATURE_FIELDS, Vocabulary, encode_impressions, parse_impression

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULT_PATH = RESULTS / "feedback_replay.json"
PLOT_PATH = RESULTS / "feedback_replay.png"
STATUS_PATH = RESULTS / "shadow_scoring_status.json"
DATA_MANIFEST_PATH = RESULTS / "seven_day_scale_data_manifest.json"
COMPARISON_PATH = RESULTS / "seven_day_scale_comparison.json"
STATUS_SHA256 = "1068a275f15fede71ed32b161155cc3df076a8ed31a17777de1203aaf8c937a5"
RUN_DIRECTORY = Path("/data/shadow_scoring/a0c38149d0b8ea3b")
CUTOFFS = (2_937_599, 3_110_399, 3_276_000)
DAY_SECONDS = 86_400
ROWS = 500_000
CPU_CORES = 2.0
MEMORY_MIB = 8192
TIMEOUT_SECONDS = 900
CODE_FILES = (
    "feedback_replay.py", "shadow_scoring.py", "horizon_study.py",
    "seven_day_train.py", "train.py", "click_loss_ablation.py", "spike.py",
    "report_holdout.py", "diagnose_spike.py",
)

app = modal.App("ad-multitask-ranking-feedback-replay")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = horizon_study.image.add_local_python_source("horizon_study", "shadow_scoring")


def verified_relative_path(directory: Path, artifact: dict[str, str]) -> Path:
    path = directory / artifact["path"]
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Artifact path escapes its run directory")
    spike.verify_artifact(path, artifact["sha256"])
    return path


def read_vocabulary(path: Path, expected_hash: str, arm: str,
                    selected_epoch: int) -> Vocabulary:
    import torch

    spike.verify_artifact(path, expected_hash)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["arm"] != arm or checkpoint["seed"] != shadow.SEED
            or checkpoint["config_sha256"] != shadow.ARCHIVE_CONFIG_SHA256
            or checkpoint["selected_epoch"] != selected_epoch
            or tuple(checkpoint["feature_fields"]) != FEATURE_FIELDS):
        raise ValueError("Checkpoint vocabulary identity changed")
    mappings = tuple(checkpoint["vocabulary_mappings"])
    unknown_ids = tuple(checkpoint["vocabulary_unknown_ids"])
    if (len(mappings) != len(FEATURE_FIELDS)
            or len(unknown_ids) != len(FEATURE_FIELDS)
            or any(unknown_id != 0 for unknown_id in unknown_ids)):
        raise ValueError("Checkpoint vocabulary fields changed")
    ids = [category_id for mapping in mappings for category_id in mapping.values()]
    if not ids or sorted(ids) != list(range(1, len(ids) + 1)):
        raise ValueError("Checkpoint vocabulary IDs changed")
    return Vocabulary(mappings, unknown_ids, len(ids) + 1)


def _valid_record(record: dict[str, str] | None) -> bool:
    return record is not None and None not in record and all(
        field is not None for field in record.values()
    )


def read_source_and_features(
    source_artifact: tuple[Path, str, list[str]],
    feature_artifact: tuple[Path, str],
    vocabularies: dict[str, Vocabulary], expected_rows: int,
) -> tuple[list[int], list[int], dict[int, dict]]:
    """Validate source projection before scores can be joined to labels."""
    source_path, source_hash, source_schema = source_artifact
    feature_path, feature_hash = feature_artifact
    spike.verify_artifact(source_path, source_hash)
    spike.verify_artifact(feature_path, feature_hash)
    timestamps: list[int] = []
    labels: list[int] = []
    daily: dict[int, dict] = {}
    with (gzip.open(source_path, "rt", encoding="utf-8", newline="") as raw_file,
          gzip.open(feature_path, "rt", encoding="utf-8", newline="") as feature_file):
        raw_reader = csv.DictReader(raw_file, delimiter="\t")
        feature_reader = csv.DictReader(feature_file, delimiter="\t")
        if raw_reader.fieldnames != source_schema:
            raise ValueError("Raw source schema changed")
        if feature_reader.fieldnames != list(shadow.FEATURE_ONLY_FIELDS):
            raise ValueError("Feature snapshot schema changed")
        for row_index, (raw, feature) in enumerate(
            itertools.zip_longest(raw_reader, feature_reader)
        ):
            if not _valid_record(raw) or not _valid_record(feature):
                raise ValueError("Source or feature row count/width changed")
            if row_index >= expected_rows or int(feature["row_index"]) != row_index:
                raise ValueError("Feature row_index changed")
            impression = parse_impression(raw)
            timestamp = int(feature["timestamp"])
            if (timestamp != impression.timestamp
                    or tuple(feature[field] for field in FEATURE_FIELDS)
                    != impression.categories
                    or not WINDOWS["test"][0] <= timestamp < WINDOWS["test"][1]
                    or timestamps and timestamp < timestamps[-1]):
                raise ValueError("Raw source and feature snapshot differ")
            if impression.conversion == 1 and impression.conversion_timestamp < timestamp:
                raise ValueError("Positive conversion predates impression")
            day = timestamp // DAY_SECONDS
            if day not in daily:
                daily[day] = {
                    "rows": 0, "missing_feature_counts": dict.fromkeys(FEATURE_FIELDS, 0),
                    "unknown_category_counts": {
                        arm: dict.fromkeys(FEATURE_FIELDS, 0) for arm in shadow.MODEL_ARMS
                    },
                    "score_distributions": {},
                }
            daily[day]["rows"] += 1
            for field in FEATURE_FIELDS:
                daily[day]["missing_feature_counts"][field] += not bool(feature[field])
            for arm in shadow.MODEL_ARMS:
                _, counts = encode_impressions([shadow.FeatureRow(
                    row_index, timestamp, impression.categories
                )], vocabularies[arm])
                for field, count in counts.items():
                    daily[day]["unknown_category_counts"][arm][field] += count
            timestamps.append(timestamp)
            labels.append(joint7_label(impression))
    if len(timestamps) != expected_rows:
        raise ValueError("Raw source row count changed")
    return timestamps, labels, daily


def read_scores(score_path: Path, score_hash: str, expected_rows: int,
                timestamps: list[int], daily: dict[int, dict]) -> dict[str, list[float]]:
    spike.verify_artifact(score_path, score_hash)
    scores: dict[str, list[float]] = {arm: [] for arm in shadow.MODEL_ARMS}
    day_scores: dict[int, dict[str, list[float]]] = {
        day: {arm: [] for arm in shadow.MODEL_ARMS} for day in daily
    }
    with gzip.open(score_path, "rt", encoding="utf-8", newline="") as score_file:
        reader = csv.DictReader(score_file, delimiter="\t")
        if reader.fieldnames != list(shadow.SCORE_FIELDS):
            raise ValueError("Saved score schema changed")
        for row_index, record in enumerate(reader):
            if (not _valid_record(record) or row_index >= expected_rows
                    or int(record["row_index"]) != row_index):
                raise ValueError("Saved score row_index or width changed")
            day = timestamps[row_index] // DAY_SECONDS
            for arm, field in zip(shadow.MODEL_ARMS, shadow.SCORE_FIELDS[1:]):
                probability = float(record[field])
                if not math.isfinite(probability) or not 0 <= probability <= 1:
                    raise ValueError("Saved score probability changed")
                scores[arm].append(probability)
                day_scores[day][arm].append(probability)
    if any(len(values) != expected_rows for values in scores.values()):
        raise ValueError("Saved score row count changed")
    for day, arm_scores in day_scores.items():
        for arm, values in arm_scores.items():
            daily[day]["score_distributions"][arm] = {
                "min": min(values), "p50": shadow.percentile_nearest(values, 0.5),
                "p95": shadow.percentile_nearest(values, 0.95), "max": max(values),
            }
    return scores


def summarize_cutoffs(timestamps: list[int], labels: list[int],
                      scores: dict[str, list[float]],
                      cutoffs: tuple[int, ...] = CUTOFFS) -> list[dict]:
    """Apply the same fixed scores to successively mature impression cohorts."""
    if (len(timestamps) != len(labels) or not timestamps
            or any(len(values) != len(labels) for values in scores.values())
            or set(scores) != set(shadow.MODEL_ARMS)):
        raise ValueError("Maturity inputs are not aligned")
    summaries = []
    for cutoff in cutoffs:
        mature_indices = [index for index, timestamp in enumerate(timestamps)
                          if timestamp + HORIZON_SECONDS <= cutoff]
        mature_labels = [labels[index] for index in mature_indices]
        if not 0 < sum(mature_labels) < len(mature_labels):
            raise ValueError("Mature cohort lacks both joint7 classes")
        quality = {}
        for arm in shadow.MODEL_ARMS:
            mature_scores = [scores[arm][index] for index in mature_indices]
            quality[arm] = {
                **binary_metrics(mature_labels, mature_scores),
                "top_k": {
                    "1_percent": top_k_capture(mature_labels, mature_scores, 0.01),
                    "5_percent": top_k_capture(mature_labels, mature_scores, 0.05),
                },
            }
        summaries.append({
            "cutoff_seconds_inclusive": cutoff,
            "mature_rows": len(mature_indices),
            "pending_rows": len(labels) - len(mature_indices),
            "joint7_positive_rows": sum(mature_labels),
            "joint7_prevalence": sum(mature_labels) / len(mature_labels),
            "quality_on_mature_rows": quality,
        })
    return summaries


def verify_daily_totals(daily: dict[int, dict], status: dict) -> None:
    if sum(day["rows"] for day in daily.values()) != status["rows"]:
        raise ValueError("Daily row totals differ from shadow status")
    for field in FEATURE_FIELDS:
        if sum(day["missing_feature_counts"][field] for day in daily.values()) != (
            status["missing_feature_counts"][field]
        ):
            raise ValueError("Daily missingness differs from shadow status")
        for arm in shadow.MODEL_ARMS:
            if sum(day["unknown_category_counts"][arm][field]
                   for day in daily.values()) != status["unknown_category_counts"][arm][field]:
                raise ValueError("Daily OOV differs from shadow status")


def verify_full_maturity(full: dict, archive_metrics: dict[str, dict],
                         comparison: dict) -> None:
    if (full["pending_rows"] != 0 or full["mature_rows"] != ROWS
            or full["joint7_positive_rows"] != comparison["test"]["joint7_positive_rows"]):
        raise ValueError("Final cohort differs from the seven-day scale test")
    for arm in shadow.MODEL_ARMS:
        saved = archive_metrics[arm]
        computed = full["quality_on_mature_rows"][arm]
        for metric in ("average_precision", "log_loss", "brier_score", "ece_10_bins"):
            if not math.isclose(computed[metric], saved["test_joint"][metric],
                                rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError(f"{arm} final {metric} differs from archived test")
        for fraction in ("1_percent", "5_percent"):
            if computed["top_k"][fraction] != saved["test_top_k"][fraction]:
                raise ValueError(f"{arm} final top-{fraction} differs from archived test")


def plot_cutoffs(cutoffs: list[dict]) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    cohort_labels = [f"{point['mature_rows']:,} mature" for point in cutoffs]
    positions = list(range(len(cutoffs)))
    for arm, label in ((shadow.MODEL_ARMS[0], "Direct joint"),
                       (shadow.MODEL_ARMS[1], "MMoE")):
        for axis, metric in zip(axes, ("average_precision", "log_loss")):
            axis.plot(positions, [point["quality_on_mature_rows"][arm][metric]
                                  for point in cutoffs], marker="o", label=label)
    axes[0].set_ylabel("Joint7 average precision")
    axes[1].set_ylabel("Joint7 log loss")
    axes[1].set_xticks(positions, cohort_labels)
    axes[0].legend()
    axes[0].set_title("Fixed saved scores; changing mature cohorts (event-time reconstruction)")
    axes[1].set_xlabel("Cutoff cohort; not model training progress or online lift")
    figure.tight_layout()
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=150)
    plt.close(figure)
    return output.getvalue()


def build_result(status: dict, daily: dict[int, dict], cutoffs: list[dict],
                 provenance: dict) -> dict:
    protocol = {
        "cutoffs_seconds_inclusive": list(CUTOFFS),
        "maturity_horizon_seconds_inclusive": HORIZON_SECONDS,
        "target": "joint7",
    }
    return {
        "status": "complete",
        "scope": "fixed retrospective event-time label-maturity reconstruction",
        "target": "joint7: clicked and converted within 604800 seconds of impression, inclusive",
        "limits": [
            "No ingestion timestamps; cutoffs simulate event-time maturity, not observed arrival.",
            "Click timestamp unavailable; click itself has no seven-day metric.",
            "Logged impressions only; no candidate-set or online lift claim.",
            "Same saved scores at every cutoff; changing cohorts are not model improvement.",
            "Top-K lift_vs_prevalence is within-cohort enrichment, not online lift.",
        ],
        "rows": status["rows"], "protocol": protocol, "cutoffs": cutoffs,
        "protocol_sha256": hashlib.sha256(
            json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "missing_feature_counts_all_rows": status["missing_feature_counts"],
        "unknown_category_counts_all_rows": status["unknown_category_counts"],
        "score_distributions_all_rows": status["score_distributions"],
        "impression_day_health_all_rows": {
            str(day): health for day, health in sorted(daily.items())
        },
        "provenance": provenance,
        "full_maturity_archive_parity": "passed",
        "resource_request": {"cpu_cores": CPU_CORES, "memory_mib": MEMORY_MIB,
                             "timeout_seconds": TIMEOUT_SECONDS},
    }


def verified_context(context: dict[str, object]) -> tuple[dict, dict, dict]:
    for name, expected_hash in context["code_sha256"].items():
        if name not in CODE_FILES or sha256_file(ROOT / name) != expected_hash:
            raise ValueError("Replay code hash changed in transit")
    if set(context["code_sha256"]) != set(CODE_FILES):
        raise ValueError("Replay code identity is incomplete")
    for field, expected_hash in (
        ("status_text", STATUS_SHA256),
        ("data_manifest_text", shadow.DATA_MANIFEST_SHA256),
        ("comparison_text", shadow.COMPARISON_SHA256),
    ):
        if hashlib.sha256(context[field].encode("utf-8")).hexdigest() != expected_hash:
            raise ValueError(f"Pinned {field} changed")
    status = json.loads(context["status_text"])
    data_manifest = json.loads(context["data_manifest_text"])
    comparison = json.loads(context["comparison_text"])
    for name, expected_hash in status["code_sha256"].items():
        if sha256_file(ROOT / name) != expected_hash:
            raise ValueError("Original shadow code changed")
    is_shadow_run = (status["status"] == "complete"
                     and status["volume_path"] == str(RUN_DIRECTORY)
                     and status["rows"] == ROWS)
    is_pinned_source = (
        status["source_sha256"] == data_manifest["test_selection"]["gzip_sha256"]
        and data_manifest["test_selection"]["volume_path"] == str(shadow.SOURCE_PATH)
    )
    is_pinned_archive = (comparison["provenance"]["expanded_config_sha256"]
                         == shadow.ARCHIVE_CONFIG_SHA256)
    if not (is_shadow_run and is_pinned_source and is_pinned_archive):
        raise ValueError("Pinned replay source or shadow status changed")
    return status, data_manifest, comparison


@app.function(image=image, cpu=CPU_CORES, memory=MEMORY_MIB,
              timeout=TIMEOUT_SECONDS, volumes={"/data": volume})
def run_remote(context: dict[str, object]) -> tuple[dict, bytes]:
    import torch

    torch.set_num_threads(2)
    status, data_manifest, comparison = verified_context(context)
    manifest_path = RUN_DIRECTORY / "manifest.json"
    spike.verify_artifact(manifest_path, status["manifest_sha256"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["status"] != "complete"
            or manifest["config_sha256"] != status["config_sha256"]
            or manifest["summary"] != {key: value for key, value in status.items()
                                       if key != "manifest_sha256"}
            or set(manifest["artifacts"]) != {"features", "scores", "batch_timings"}):
        raise ValueError("Shadow manifest and status differ")
    artifact_paths = {name: verified_relative_path(RUN_DIRECTORY, artifact)
                      for name, artifact in manifest["artifacts"].items()}
    if (manifest["artifacts"]["features"]["sha256"]
            != status["feature_snapshot_sha256"]
            or manifest["artifacts"]["scores"]["sha256"] != status["scores_sha256"]
            or manifest["artifacts"]["batch_timings"]["sha256"]
            != status["batch_timings_sha256"]):
        raise ValueError("Shadow artifacts differ from status")
    archive = shadow.ARCHIVE_ROOT
    provenance = comparison["provenance"]
    spike.verify_artifact(archive / "index.json", provenance["expanded_archive_index_sha256"])
    spike.verify_artifact(archive / "manifest.json", provenance["expanded_archive_manifest_sha256"])
    archive_index = json.loads((archive / "index.json").read_text(encoding="utf-8"))
    if (archive_index["status"] != "complete"
            or archive_index["config_sha256"] != shadow.ARCHIVE_CONFIG_SHA256):
        raise ValueError("Seven-day scale archive changed")
    vocabularies = {}
    archive_metrics = {}
    for arm in shadow.MODEL_ARMS:
        artifacts = archive_index["completed"][f"{arm}_seed_{shadow.SEED}"]
        checkpoint = artifacts["checkpoint"]
        metrics_path = verified_relative_path(archive, artifacts["metrics"])
        archive_metrics[arm] = json.loads(metrics_path.read_text(encoding="utf-8"))
        if (checkpoint["sha256"] != status["checkpoint_sha256"][arm]
                or archive_metrics[arm]["arm"] != arm
                or archive_metrics[arm]["seed"] != shadow.SEED
                or archive_metrics[arm]["config_sha256"]
                != shadow.ARCHIVE_CONFIG_SHA256):
            raise ValueError("Archived checkpoint or metrics identity changed")
        vocabularies[arm] = read_vocabulary(
            verified_relative_path(archive, checkpoint), checkpoint["sha256"],
            arm, archive_metrics[arm]["selected_epoch"],
        )
    selection = data_manifest["test_selection"]
    timestamps, labels, daily = read_source_and_features(
        (shadow.SOURCE_PATH, selection["gzip_sha256"], selection["schema"]),
        (artifact_paths["features"], status["feature_snapshot_sha256"]),
        vocabularies, ROWS)
    verify_daily_totals(daily, status)
    scores = read_scores(artifact_paths["scores"], status["scores_sha256"],
                         ROWS, timestamps, daily)
    cutoffs = summarize_cutoffs(timestamps, labels, scores)
    verify_full_maturity(cutoffs[-1], archive_metrics, comparison)
    result = build_result(
        status, daily, cutoffs,
        {
            "source_sha256": status["source_sha256"],
            "shadow_status_sha256": STATUS_SHA256,
            "shadow_manifest_sha256": status["manifest_sha256"],
            "feature_snapshot_sha256": status["feature_snapshot_sha256"],
            "scores_sha256": status["scores_sha256"],
            "checkpoint_sha256": status["checkpoint_sha256"],
            "archive_index_sha256": provenance["expanded_archive_index_sha256"],
            "archive_manifest_sha256": provenance["expanded_archive_manifest_sha256"],
            "archive_metrics_sha256": {
                arm: archive_index["completed"][f"{arm}_seed_42"]["metrics"]["sha256"]
                for arm in shadow.MODEL_ARMS
            },
            "data_manifest_sha256": shadow.DATA_MANIFEST_SHA256,
            "comparison_sha256": shadow.COMPARISON_SHA256,
            "code_sha256": context["code_sha256"],
        },
    )
    return result, plot_cutoffs(cutoffs)


@app.local_entrypoint()
def run() -> None:
    context = {
        "status_text": STATUS_PATH.read_text(encoding="utf-8"),
        "data_manifest_text": DATA_MANIFEST_PATH.read_text(encoding="utf-8"),
        "comparison_text": COMPARISON_PATH.read_text(encoding="utf-8"),
        "code_sha256": {name: sha256_file(ROOT / name) for name in CODE_FILES},
    }
    result, plot = run_remote.remote(context)
    spike.atomic_write_json(RESULT_PATH, result)
    PLOT_PATH.write_bytes(plot)
    print(json.dumps({"status": result["status"],
                      "mature_rows": [point["mature_rows"] for point in result["cutoffs"]],
                      "full_maturity_archive_parity": result["full_maturity_archive_parity"]},
                     indent=2))
