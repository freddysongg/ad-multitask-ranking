"""Inspect saved validation predictions without training another model."""

import csv
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import modal


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
STATUS_PATH = RESULTS / "spike_3m_status.json"
OUTPUT_PATH = RESULTS / "spike_3m_diagnostics.json"
VOLUME_ROOT = Path("/data/spike_3m")
MODEL_NAMES = (
    "linear_two_head", "shared_bottom", "mmoe_3_experts",
    "shared_bottom_joint_only", "direct_joint_mlp",
)
SEEDS = (42, 43, 44)
TOP_FRACTIONS = (0.01, 0.05)
CAMPAIGN_MIN_ROWS = 1000
CAMPAIGN_MIN_POSITIVES = 30
CALIBRATION_BINS = 10
PR_DISPLAY_POINTS = 1500
SECONDS_PER_DAY = 86400

app = modal.App("ad-ranking-saved-prediction-diagnostics")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = modal.Image.debian_slim(python_version="3.11")


@dataclass(frozen=True)
class EvaluationRow:
    row_index: int
    label: int
    campaign: str
    is_seen_user: bool
    conversion_delay_seconds: int


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_hash(path: Path, expected_sha256: str) -> None:
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise ValueError(f"Missing or changed saved artifact: {path.name}")


def load_context(path: Path, expected_rows: int, expected_positives: int) -> list[EvaluationRow]:
    """Read only the fixed validation rows; reject a changed row order or labels."""
    rows = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        required = {
            "split", "row_index", "joint", "campaign", "seen_user_in_train",
            "conversion_delay_seconds",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Evaluation context is missing diagnostic fields")
        for record in reader:
            if record["split"] != "validation":
                continue
            row_index = int(record["row_index"])
            label = int(record["joint"])
            seen_user = int(record["seen_user_in_train"])
            delay = int(record["conversion_delay_seconds"])
            if row_index != len(rows) or label not in (0, 1) or seen_user not in (0, 1):
                raise ValueError("Evaluation rows or labels changed")
            if (label == 0 and delay != -1) or (label == 1 and delay < 0):
                raise ValueError("Conversion delay is inconsistent with the label")
            rows.append(EvaluationRow(
                row_index, label, record["campaign"], bool(seen_user), delay
            ))
    if len(rows) != expected_rows or sum(row.label for row in rows) != expected_positives:
        raise ValueError("Validation support differs from the saved manifest")
    return rows


def load_scores(path: Path, expected_rows: int) -> list[float]:
    scores = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        required = {"split", "row_index", "joint_probability"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Prediction artifact is missing score fields")
        for record in reader:
            if record["split"] != "validation":
                continue
            row_index = int(record["row_index"])
            score = float(record["joint_probability"])
            if row_index != len(scores) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Prediction rows or probabilities changed")
            scores.append(score)
    if len(scores) != expected_rows:
        raise ValueError("Prediction rows do not join to evaluation context")
    return scores


def selected_indices(
    rows: list[EvaluationRow], scores: list[float], fraction: float,
    subset: list[int] | None = None,
) -> list[int]:
    if not 0 < fraction <= 1 or len(rows) != len(scores):
        raise ValueError("Invalid top-K input")
    candidates = list(range(len(rows))) if subset is None else subset
    if not candidates:
        raise ValueError("Top-K cohort is empty")
    k = math.ceil(fraction * len(candidates))
    return sorted(candidates, key=lambda index: (-scores[index], rows[index].row_index))[:k]


def topk_metrics(
    rows: list[EvaluationRow], scores: list[float], fraction: float,
    subset: list[int] | None = None,
) -> dict[str, float | int]:
    candidates = list(range(len(rows))) if subset is None else subset
    positives = sum(rows[index].label for index in candidates)
    if not positives:
        raise ValueError("Top-K cohort has no positive labels")
    selected = selected_indices(rows, scores, fraction, candidates)
    captured = sum(rows[index].label for index in selected)
    precision = captured / len(selected)
    prevalence = positives / len(candidates)
    return {
        "fraction": fraction, "k": len(selected), "positives_captured": captured,
        "precision": precision, "recall": captured / positives,
        "lift_vs_prevalence": precision / prevalence,
    }


def precision_recall_points(
    labels: list[int], scores: list[float]
) -> tuple[float, list[tuple[float, float]]]:
    """Group tied thresholds so average precision matches sklearn's definition."""
    positives = sum(labels)
    if not 0 < positives < len(labels) or len(labels) != len(scores):
        raise ValueError("PR metrics require both label classes")
    ordering = sorted(range(len(scores)), key=lambda index: -scores[index])
    points = [(0.0, 1.0)]
    true_positive = 0
    false_positive = 0
    average_precision = 0.0
    offset = 0
    while offset < len(ordering):
        threshold = scores[ordering[offset]]
        while offset < len(ordering) and scores[ordering[offset]] == threshold:
            if labels[ordering[offset]]:
                true_positive += 1
            else:
                false_positive += 1
            offset += 1
        precision = true_positive / (true_positive + false_positive)
        recall = true_positive / positives
        average_precision += (recall - points[-1][0]) * precision
        points.append((recall, precision))
    return average_precision, points


def binary_log_loss(labels: list[int], scores: list[float]) -> float:
    if len(labels) != len(scores) or not labels:
        raise ValueError("LogLoss needs aligned nonempty labels and scores")
    epsilon = 2.220446049250313e-16
    return math.fsum(
        -math.log(max(min(score, 1 - epsilon), epsilon)) if label
        else -math.log1p(-max(min(score, 1 - epsilon), epsilon))
        for label, score in zip(labels, scores)
    ) / len(labels)


def downsample_points(points: list[tuple[float, float]]) -> list[list[float]]:
    if len(points) <= PR_DISPLAY_POINTS:
        return [[recall, precision] for recall, precision in points]
    positions = sorted({
        round(index * (len(points) - 1) / (PR_DISPLAY_POINTS - 1))
        for index in range(PR_DISPLAY_POINTS)
    })
    return [[points[index][0], points[index][1]] for index in positions]


def calibration_deciles(rows: list[EvaluationRow], scores: list[float]) -> list[dict]:
    if len(rows) < CALIBRATION_BINS or len(rows) != len(scores):
        raise ValueError("Calibration requires aligned rows for every decile")
    ordering = sorted(range(len(rows)), key=lambda index: (scores[index], rows[index].row_index))
    base_size, larger_bins = divmod(len(ordering), CALIBRATION_BINS)
    bins = []
    start = 0
    for bin_index in range(CALIBRATION_BINS):
        end = start + base_size + (bin_index < larger_bins)
        members = ordering[start:end]
        bins.append({
            "bin": bin_index + 1,
            "rows": len(members),
            "mean_predicted": statistics.fmean(scores[index] for index in members),
            "observed_rate": statistics.fmean(rows[index].label for index in members),
            "min_score": scores[members[0]],
            "max_score": scores[members[-1]],
        })
        start = end
    return bins


def delay_capture(
    rows: list[EvaluationRow], scores: list[float], fraction: float
) -> dict[str, dict[str, int | float]]:
    selected = set(selected_indices(rows, scores, fraction))
    buckets = {
        "at_most_1_day": [], "over_1_to_7_days": [], "over_7_days": [],
    }
    for index, row in enumerate(rows):
        if not row.label:
            continue
        if row.conversion_delay_seconds <= SECONDS_PER_DAY:
            bucket = "at_most_1_day"
        elif row.conversion_delay_seconds <= 7 * SECONDS_PER_DAY:
            bucket = "over_1_to_7_days"
        else:
            bucket = "over_7_days"
        buckets[bucket].append(index)
    return {
        bucket: {
            "positive_rows": len(indices),
            "captured_in_global_top_k": sum(index in selected for index in indices),
            "recall_among_bucket_positives": (
                sum(index in selected for index in indices) / len(indices)
                if indices else 0.0
            ),
        }
        for bucket, indices in buckets.items()
    }


def summarize(values: list[float]) -> dict[str, float]:
    return {"mean": statistics.fmean(values), "sample_sd": statistics.stdev(values)}


def cohort_metrics(
    rows: list[EvaluationRow], scores: list[float], indices: list[int]
) -> dict[str, object]:
    labels = [rows[index].label for index in indices]
    cohort_scores = [scores[index] for index in indices]
    average_precision, _ = precision_recall_points(labels, cohort_scores)
    return {
        "rows": len(indices), "positives": sum(labels),
        "average_precision": average_precision,
        "log_loss": binary_log_loss(labels, cohort_scores),
        "top_5_percent": topk_metrics(rows, scores, 0.05, indices),
    }


def eligible_campaign_members(rows: list[EvaluationRow]) -> tuple[int, dict[str, list[int]]]:
    campaigns = defaultdict(list)
    for position, row in enumerate(rows):
        campaigns[row.campaign].append(position)
    eligible = {
        campaign: members for campaign, members in campaigns.items()
        if len(members) >= CAMPAIGN_MIN_ROWS
        and sum(rows[position].label for position in members) >= CAMPAIGN_MIN_POSITIVES
    }
    return len(campaigns), eligible


def analyze_validation(
    run_directory: Path, expected_hashes: dict[str, str], analysis_code_sha256: str
) -> dict[str, object]:
    """Verify the complete immutable run, then inspect saved validation scores."""
    started = time.perf_counter()
    for name in ("manifest.json", "index.json", "summary.json"):
        verify_hash(run_directory / name, expected_hashes[name])
    manifest = json.loads((run_directory / "manifest.json").read_text())
    index = json.loads((run_directory / "index.json").read_text())
    summary = json.loads((run_directory / "summary.json").read_text())
    config = manifest["config"]
    config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    expected_run_keys = {
        f"{model_name}_seed_{seed}" for model_name in MODEL_NAMES for seed in SEEDS
    }
    if (
        index["status"] != "complete" or set(index["completed"]) != expected_run_keys
        or not manifest["config_sha256"] == index["config_sha256"] == config_sha256
        or tuple(config["seeds"]) != SEEDS
        or set(config["model_recipes"]) != set(MODEL_NAMES)
    ):
        raise ValueError("Saved spike run is incomplete or has changed configuration")
    if expected_hashes["summary.json"] != expected_hashes["status_summary_sha256"]:
        raise ValueError("Completed status does not match the saved summary")
    context_path = run_directory / "evaluation_rows.tsv.gz"
    verify_hash(context_path, manifest["evaluation_rows_tsv_gzip_sha256"])
    expected_validation = config["splits"]["validation"]
    rows = load_context(
        context_path, expected_validation["rows"], expected_validation["joint_positive"]
    )
    labels = [row.label for row in rows]
    campaign_count, eligible_campaigns = eligible_campaign_members(rows)
    cohorts = {
        "seen_user_in_3m_train": [
            position for position, row in enumerate(rows) if row.is_seen_user
        ],
        "unseen_user_in_3m_train": [
            position for position, row in enumerate(rows) if not row.is_seen_user
        ],
    }
    model_results = {}
    curves = {}
    for model_name in MODEL_NAMES:
        runs = {}
        for seed in SEEDS:
            run_key = f"{model_name}_seed_{seed}"
            artifacts = index["completed"][run_key]
            for artifact in artifacts.values():
                verify_hash(run_directory / artifact["path"], artifact["sha256"])
            saved_metrics = json.loads(
                (run_directory / artifacts["metrics"]["path"]).read_text()
            )
            scores = load_scores(run_directory / artifacts["predictions"]["path"], len(rows))
            average_precision, pr_points = precision_recall_points(labels, scores)
            log_loss = binary_log_loss(labels, scores)
            archived = saved_metrics["validation_joint"]
            summarized = summary["models"][model_name]["runs"][str(seed)][
                "validation_joint"
            ]
            if (
                abs(average_precision - archived["average_precision"]) > 1e-8
                or abs(log_loss - archived["log_loss"]) > 1e-8
                or archived != summarized
            ):
                raise ValueError(f"Saved validation metrics differ from predictions: {run_key}")
            top_k = {
                "1_percent": topk_metrics(rows, scores, 0.01),
                "5_percent": topk_metrics(rows, scores, 0.05),
            }
            run_result = {
                "average_precision": average_precision,
                "log_loss": log_loss,
                "top_k": top_k,
                "cohorts": {
                    name: cohort_metrics(rows, scores, members)
                    for name, members in cohorts.items()
                },
                "delay_capture": {
                    name: delay_capture(rows, scores, fraction)
                    for name, fraction in (("1_percent", 0.01), ("5_percent", 0.05))
                },
            }
            if model_name in ("mmoe_3_experts", "direct_joint_mlp"):
                run_result["campaigns"] = {
                    campaign: cohort_metrics(rows, scores, members)
                    for campaign, members in eligible_campaigns.items()
                }
                curves[run_key] = {
                    "pr_display_points": downsample_points(pr_points),
                    "calibration_equal_count_deciles": calibration_deciles(rows, scores),
                }
            runs[str(seed)] = run_result
        model_results[model_name] = {
            "runs": runs,
            "aggregate": {
                metric: summarize([runs[str(seed)][metric] for seed in SEEDS])
                for metric in ("average_precision", "log_loss")
            } | {
                top_name: {
                    metric: summarize([
                        runs[str(seed)]["top_k"][top_name][metric] for seed in SEEDS
                    ])
                    for metric in ("precision", "recall", "lift_vs_prevalence")
                }
                for top_name in ("1_percent", "5_percent")
            },
        }
    pairs = {}
    for pair_name, first_model, second_model in (
        ("mmoe_minus_direct", "mmoe_3_experts", "direct_joint_mlp"),
        ("shared_mtl_minus_joint_only", "shared_bottom", "shared_bottom_joint_only"),
    ):
        seed_differences = {}
        for seed in SEEDS:
            first = model_results[first_model]["runs"][str(seed)]
            second = model_results[second_model]["runs"][str(seed)]
            seed_differences[str(seed)] = {
                "average_precision": first["average_precision"] - second["average_precision"],
                "log_loss": first["log_loss"] - second["log_loss"],
                "top_k": {
                    top_name: {
                        metric: first["top_k"][top_name][metric]
                        - second["top_k"][top_name][metric]
                        for metric in ("precision", "recall", "lift_vs_prevalence")
                    }
                    for top_name in ("1_percent", "5_percent")
                },
            }
        pairs[pair_name] = {
            "first_model": first_model, "second_model": second_model,
            "signed_difference": (
                "first minus second; higher AP/recall/precision/lift and lower "
                "LogLoss are better"
            ),
            "runs": seed_differences,
            "aggregate": {
                metric: summarize([
                    seed_differences[str(seed)][metric] for seed in SEEDS
                ]) for metric in ("average_precision", "log_loss")
            } | {
                top_name: {
                    metric: summarize([
                        seed_differences[str(seed)]["top_k"][top_name][metric]
                        for seed in SEEDS
                    ]) for metric in ("precision", "recall", "lift_vs_prevalence")
                }
                for top_name in ("1_percent", "5_percent")
            },
        }
    return {
        "provenance": {
            "analysis_code_sha256": analysis_code_sha256,
            "run_config_sha256": config_sha256,
            "manifest_sha256": expected_hashes["manifest.json"],
            "index_sha256": expected_hashes["index.json"],
            "summary_sha256": expected_hashes["summary.json"],
            "evaluation_context_sha256": manifest["evaluation_rows_tsv_gzip_sha256"],
            "input_artifact_hashes": index["completed"],
            "source_revision": config["source_revision"],
            "features": config["features"],
            "feature_timing_scope": config["feature_timing_scope"],
            "evaluation_scope": config["evaluation_scope"],
            "test_scope": "excluded from diagnostics; previously viewed test remains exploratory",
            "ranking_scope": "offline ranking among logged impressions only",
            "positive_label": config["label_definition"],
            "top_k_rule": (
                "ceil(fraction * eligible rows), joint score descending, "
                "row_index ascending on ties"
            ),
            "fractions": list(TOP_FRACTIONS),
            "campaign_eligibility": {
                "min_rows": CAMPAIGN_MIN_ROWS,
                "min_positives": CAMPAIGN_MIN_POSITIVES,
                "total_campaigns": campaign_count,
                "eligible_campaigns": len(eligible_campaigns),
                "selection": "support only, not model gain",
            },
            "pr_curve_display": (
                "threshold points downsampled to at most 1500 for plotting; "
                "AP computed from every distinct threshold; exact scores remain archived"
            ),
            "calibration_view": (
                "equal-count score deciles; distinct from archived equal-width 10-bin ECE"
            ),
            "seed_variation_scope": "three training seeds on fixed rows, not confidence intervals",
            "computed_utc": datetime.now(timezone.utc).isoformat(),
            "packages": {"python": platform.python_version()},
            "modal_task_id": os.environ.get("MODAL_TASK_ID", "unavailable"),
            "remote_wall_seconds": time.perf_counter() - started,
        },
        "validation": {
            "rows": len(rows), "positives": sum(labels),
            "prevalence": statistics.fmean(labels),
            "cohort_support": {
                name: {
                    "rows": len(members),
                    "positives": sum(rows[index].label for index in members),
                }
                for name, members in cohorts.items()
            },
            "eligible_campaign_support": {
                campaign: {
                    "rows": len(members),
                    "positives": sum(rows[index].label for index in members),
                }
                for campaign, members in eligible_campaigns.items()
            },
            "models": model_results,
            "paired_differences": pairs,
            "display_curves": curves,
        },
    }


@app.function(image=image, cpu=2, memory=4096, timeout=1200, volumes={"/data": volume})
def run_diagnostics(expected_hashes: dict[str, str], analysis_code_sha256: str) -> dict:
    return analyze_validation(
        VOLUME_ROOT / expected_hashes["config_sha256"][:16],
        expected_hashes, analysis_code_sha256,
    )


@app.local_entrypoint()
def main() -> None:
    status = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    if status["status"] != "complete":
        raise ValueError("Saved spike run is incomplete")
    run_directory = RESULTS / "spike_3m" / status["config_sha256"][:16]
    expected_hashes = {
        name: sha256_file(run_directory / name)
        for name in ("manifest.json", "index.json", "summary.json")
    }
    expected_hashes["config_sha256"] = status["config_sha256"]
    expected_hashes["status_summary_sha256"] = status["summary_sha256"]
    code_sha256 = sha256_file(Path(__file__))
    result = run_diagnostics.remote(expected_hashes, code_sha256)
    if sha256_file(Path(__file__)) != code_sha256:
        raise ValueError("Analysis source changed during the remote run")
    result["provenance"]["packages"]["modal_client"] = importlib.metadata.version("modal")
    OUTPUT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {OUTPUT_PATH} from {result['validation']['rows']:,} validation rows")
