"""Audit fixed seven-day MTL value on the opened logged-impression test."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean

import modal

from report_holdout import _binary_metrics, _file_sha256, _require, _verified_artifact
from report_seven_day import _validate_run
from report_seven_day_scale import (
    PREDICTION_FIELDS, _config_sha256, _verified_expanded_archive,
)
from seven_day_scale_train import ARMS, LARGE_SEEDS, RUN_KEYS, RUN_ORDER
from seven_day_train import HORIZON_SECONDS, WINDOWS

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATA_MANIFEST_PATH = RESULTS / "seven_day_scale_data_manifest.json"
SCALE_RESULT_PATH = RESULTS / "seven_day_scale_comparison.json"
AUDIT_PATH = RESULTS / "mtl_value_audit.json"
PLOT_PATH = RESULTS / "mtl_value_audit.png"
RESCORE_ROOT = Path("/data/seven_day_scale_frozen_rescore")
EXPANDED_CONFIG_SHA256 = (
    "87c6d1ffbbc4fdfb686097dd883c78c88886ff9cbd0f99ce6c871d0b3e8e6d6d"
)
RESCORE_CONFIG_SHA256 = (
    "ec46cbaca93db7e80dbd606d701c827e062410d62285b473e8775679c1c3d81d"
)
BOOTSTRAP_SEED = 2028
BOOTSTRAP_REPLICATES = 200
DAY_WINDOWS = tuple((day * 86400, (day + 1) * 86400) for day in range(26, 31))
PRIMARY_PAIR = ("mmoe_3_experts", "direct_joint_mlp")
SECONDARY_PAIR = ("mmoe_3_experts", "shared_bottom")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

app = modal.App("ad-multitask-ranking-mtl-value-audit")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("matplotlib==3.11.2")
    .add_local_python_source(
        "audit_mtl_value", "report_holdout", "report_seven_day",
        "report_seven_day_scale", "seven_day_scale_train", "seven_day_train",
        "diagnose_spike", "click_loss_ablation", "spike", "train",
    )
)


def _read_test(
    test_path: Path, selection: dict,
) -> tuple[list[int], list[int], list[str], list[int]]:
    _require(test_path.is_file() and _file_sha256(test_path) == selection["gzip_sha256"],
             "Opened test bytes differ from the data manifest")
    click_labels: list[int] = []
    joint_labels: list[int] = []
    user_ids: list[str] = []
    timestamps: list[int] = []
    with gzip.open(test_path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        _require(reader.fieldnames == selection["schema"], "Opened test schema differs")
        for record in reader:
            timestamp = int(record["timestamp"])
            click = int(record["click"])
            conversion = int(record["conversion"])
            conversion_timestamp = int(record["conversion_timestamp"])
            user_id = record["uid"]
            _require(
                WINDOWS["test"][0] <= timestamp < WINDOWS["test"][1]
                and (not timestamps or timestamp >= timestamps[-1])
                and click in (0, 1) and conversion in (0, 1)
                and (conversion == 0 or conversion_timestamp >= timestamp)
                and bool(user_id),
                "Opened test timestamp, label, or UID differs",
            )
            timestamps.append(timestamp)
            click_labels.append(click)
            joint_labels.append(int(
                click == 1 and conversion == 1
                and 0 <= conversion_timestamp - timestamp <= HORIZON_SECONDS
            ))
            user_ids.append(user_id)
    _require(
        len(click_labels) == selection["rows"]
        and sum(click_labels) == selection["click_positive_rows"]
        and sum(joint_labels) == selection["joint7_positive_rows"],
        "Opened test support differs from the data manifest",
    )
    return click_labels, joint_labels, user_ids, timestamps


def _verify_rescore_provenance(
    scale_result: dict, manifest_text: str, expanded_config_sha256: str,
) -> dict:
    provenance = scale_result["provenance"]
    _require(provenance["frozen_rescore_config_sha256"] == RESCORE_CONFIG_SHA256,
             "Frozen rescore config differs from the fixed archive")
    run_directory = RESCORE_ROOT / provenance["frozen_rescore_config_sha256"][:16]
    _require(
        _file_sha256(run_directory / "manifest.json")
        == provenance["frozen_rescore_manifest_sha256"]
        and _file_sha256(run_directory / "index.json")
        == provenance["frozen_rescore_index_sha256"],
        "Frozen rescore archive differs from its published provenance",
    )
    manifest = json.loads((run_directory / "manifest.json").read_text(encoding="utf-8"))
    index = json.loads((run_directory / "index.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    _require(
        manifest["config_sha256"] == provenance["frozen_rescore_config_sha256"]
        == _config_sha256(config)
        and index["config_sha256"] == manifest["config_sha256"]
        and index["status"] == "complete" and set(index["completed"]) == RUN_KEYS
        and config["expanded_config_sha256"] == expanded_config_sha256
        and config["data_manifest_sha256"]
        == hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
        and config["fresh_test_sha256"]
        == json.loads(manifest_text)["test_selection"]["gzip_sha256"]
        and config["frozen_config_sha256"] == provenance["frozen_config_sha256"]
        and config["frozen_index_sha256"] == provenance["frozen_archive_index_sha256"],
        "Frozen rescore lineage or completion differs",
    )
    for key, artifacts in index["completed"].items():
        _require(
            artifacts["frozen_checkpoint_sha256"]
            == provenance["frozen_checkpoint_sha256"][key],
            "Frozen rescore checkpoint lineage differs",
        )
        _verified_artifact(run_directory, artifacts["metrics"])
        _verified_artifact(run_directory, artifacts["predictions"])
    return {
        "config_sha256": manifest["config_sha256"],
        "manifest_sha256": provenance["frozen_rescore_manifest_sha256"],
        "index_sha256": provenance["frozen_rescore_index_sha256"],
    }


def _read_scores(
    prediction_path: Path, arm: str, labels: tuple[list[int], list[int]],
) -> tuple[list[float] | None, list[float]]:
    click_labels, joint_labels = labels
    click_scores: list[float] | None = [] if arm != "direct_joint_mlp" else None
    joint_scores: list[float] = []
    with gzip.open(prediction_path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        _require(reader.fieldnames == list(PREDICTION_FIELDS), "Prediction schema differs")
        for position, record in enumerate(reader):
            _require(
                position < len(joint_labels)
                and int(record["row_index"]) == position
                and int(record["click_label"]) == click_labels[position]
                and int(record["joint7_label"]) == joint_labels[position],
                "Prediction order or labels differ from the opened test",
            )
            joint_probability = float(record["joint_probability"])
            _require(math.isfinite(joint_probability) and 0 <= joint_probability <= 1,
                     "Joint probability differs")
            joint_scores.append(joint_probability)
            if click_scores is None:
                _require(record["click_probability"] == "",
                         "Direct joint unexpectedly has click predictions")
            else:
                click_probability = float(record["click_probability"])
                _require(math.isfinite(click_probability) and 0 <= click_probability <= 1,
                         "Click probability differs")
                click_scores.append(click_probability)
    _require(len(joint_scores) == len(joint_labels), "Prediction count differs")
    return click_scores, joint_scores


def _prepare_weighted_ap(labels, scores):
    import numpy as np

    label_array = np.asarray(labels, dtype=np.int8)
    score_array = np.asarray(scores, dtype=np.float64)
    _require(label_array.ndim == score_array.ndim == 1
             and len(label_array) == len(score_array) and len(label_array) > 0,
             "Weighted AP requires aligned rows")
    _require(np.isin(label_array, (0, 1)).all() and np.isfinite(score_array).all(),
             "Weighted AP requires binary labels and finite scores")
    order = np.argsort(-score_array, kind="stable")
    sorted_scores = score_array[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores) != 0) + 1]
    return order, label_array[order], starts


def _weighted_ap_prepared(prepared, weights) -> float:
    import numpy as np

    order, sorted_labels, starts = prepared
    weight_array = np.asarray(weights, dtype=np.float64)
    _require(len(weight_array) == len(order) and np.isfinite(weight_array).all()
             and (weight_array >= 0).all(), "Weighted AP weights differ")
    sorted_weights = weight_array[order]
    true_by_group = np.add.reduceat(sorted_weights * sorted_labels, starts)
    total_by_group = np.add.reduceat(sorted_weights, starts)
    cumulative_true = np.cumsum(true_by_group)
    cumulative_total = np.cumsum(total_by_group)
    positives = cumulative_true[-1]
    _require(0 < positives < cumulative_total[-1],
             "Weighted AP replicate has no usable class balance")
    precision = np.divide(cumulative_true, cumulative_total,
                          out=np.zeros_like(cumulative_true), where=cumulative_total > 0)
    return float(np.sum(true_by_group * precision) / positives)


def weighted_average_precision(labels, scores, weights) -> float:
    """Tie-grouped AP with integer or nonnegative fractional row weights."""
    return _weighted_ap_prepared(_prepare_weighted_ap(labels, scores), weights)


def _paired_bootstrap(joint_labels: list[int], user_ids: list[str],
                      joint_scores: dict[str, list[float]]) -> dict:
    import numpy as np

    _require(len(joint_labels) == len(user_ids) and all(user_ids),
             "Bootstrap UID alignment differs")
    _, row_clusters = np.unique(np.asarray(user_ids), return_inverse=True)
    cluster_count = int(row_clusters.max()) + 1
    prepared = {
        key: _prepare_weighted_ap(joint_labels, scores)
        for key, scores in joint_scores.items() if key.startswith(PRIMARY_PAIR)
    }
    _require(len(prepared) == 2 * len(LARGE_SEEDS),
             "Paired bootstrap lacks a fixed-seed score set")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    differences = []
    for _ in range(BOOTSTRAP_REPLICATES):
        cluster_draws = rng.integers(cluster_count, size=cluster_count)
        cluster_weights = np.bincount(cluster_draws, minlength=cluster_count)
        row_weights = cluster_weights[row_clusters]
        difference = fmean(
            _weighted_ap_prepared(prepared[f"{PRIMARY_PAIR[0]}_seed_{seed}"], row_weights)
            - _weighted_ap_prepared(prepared[f"{PRIMARY_PAIR[1]}_seed_{seed}"], row_weights)
            for seed in LARGE_SEEDS
        )
        differences.append(difference)
    return {
        "unit": "published uid unique user identifier",
        "uid_source": "https://ailab.criteo.com/criteo-attribution-modeling-bidding-dataset/",
        "distinct_uids": cluster_count,
        "replicates": BOOTSTRAP_REPLICATES,
        "rng_seed": BOOTSTRAP_SEED,
        "mean_fixed_seed_ap_difference_95_percentile_interval": [
            float(bound) for bound in np.percentile(differences, [2.5, 97.5])
        ],
        "interpretation": (
            "conditional on this sampled test and published UID semantics; excludes "
            "traffic drift, training-seed uncertainty, and online lift"
        ),
    }


def _paired_deltas(metrics: dict[str, dict], pair: tuple[str, str]) -> dict:
    per_seed = []
    for seed in LARGE_SEEDS:
        left = metrics[f"{pair[0]}_seed_{seed}"]
        right = metrics[f"{pair[1]}_seed_{seed}"]
        per_seed.append({
            "seed": seed,
            "joint_ap": left["joint"]["average_precision"] - right["joint"]["average_precision"],
            "joint_log_loss": left["joint"]["log_loss"] - right["joint"]["log_loss"],
        })
    return {
        "left": pair[0], "right": pair[1], "per_seed": per_seed,
        "mean_joint_ap": fmean(row["joint_ap"] for row in per_seed),
        "mean_joint_log_loss": fmean(row["joint_log_loss"] for row in per_seed),
    }


def _day_slices(joint_labels: list[int], timestamps: list[int],
                joint_scores: dict[str, list[float]]) -> list[dict]:
    slices = []
    for start, end in DAY_WINDOWS:
        positions = [position for position, stamp in enumerate(timestamps)
                     if start <= stamp < end]
        slice_labels = [joint_labels[position] for position in positions]
        _require(0 < sum(slice_labels) < len(slice_labels),
                 f"Day {start // 86400} lacks both joint classes")
        metrics = {
            key: {"joint": _binary_metrics(
                slice_labels, [scores[position] for position in positions]
            )}
            for key, scores in joint_scores.items()
        }
        slices.append({
            "day_after_source_start": start // 86400,
            "seconds_half_open": [start, end],
            "source_window_overlap_seconds_half_open": [
                start, min(end, WINDOWS["test"][1])
            ],
            "is_complete_day_in_source_window": end <= WINDOWS["test"][1],
            "rows": len(positions), "joint7_positive_rows": sum(slice_labels),
            "runs": metrics,
            "primary_mmoe_minus_direct": _paired_deltas(metrics, PRIMARY_PAIR),
            "secondary_mmoe_minus_shared": _paired_deltas(metrics, SECONDARY_PAIR),
        })
    _require(sum(row["rows"] for row in slices) == len(joint_labels),
             "Fixed day slices do not partition the opened test")
    return slices


def extract_audit(manifest_text: str, scale_result_text: str) -> dict:
    """Verify published artifacts and compute descriptive paired diagnostics."""
    manifest = json.loads(manifest_text)
    scale_result = json.loads(scale_result_text)
    selection = manifest["test_selection"]
    provenance = scale_result["provenance"]
    _require(selection["seed"] == 2027 and selection["rows"] == 500_000
             and manifest["label_horizon_seconds_inclusive"] == HORIZON_SECONDS
             and manifest["windows_seconds_half_open"]["test"] == list(WINDOWS["test"])
             and scale_result["arms"] == list(ARMS)
             and scale_result["seeds"] == list(LARGE_SEEDS)
             and provenance["data_manifest_sha256"]
             == hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
             and provenance["fresh_test_gzip_sha256"] == selection["gzip_sha256"],
             "Opened test or published audit protocol differs")
    labels = _read_test(Path(selection["volume_path"]), selection)
    expanded_config_sha256 = provenance["expanded_config_sha256"]
    _require(expanded_config_sha256 == EXPANDED_CONFIG_SHA256,
             "Expanded config differs from the fixed archive")
    run_directory, _, index = _verified_expanded_archive(
        expanded_config_sha256, manifest_text
    )
    _require(
        _file_sha256(run_directory / "manifest.json")
        == provenance["expanded_archive_manifest_sha256"]
        and _file_sha256(run_directory / "index.json")
        == provenance["expanded_archive_index_sha256"]
        and _file_sha256(run_directory / "summary.json")
        == provenance["expanded_archive_summary_sha256"],
        "Expanded archive differs from its published provenance",
    )
    rescore_provenance = _verify_rescore_provenance(
        scale_result, manifest_text, expanded_config_sha256
    )
    run_metrics = {}
    joint_scores = {}
    for arm, seed in RUN_ORDER:
        key = f"{arm}_seed_{seed}"
        artifacts = index["completed"][key]
        run_metrics[key] = _validate_run(
            run_directory, key, artifacts, expanded_config_sha256, labels[:2]
        )
        prediction_path = _verified_artifact(run_directory, artifacts["predictions"])
        _, joint_scores[key] = _read_scores(prediction_path, arm, labels[:2])
    primary = _paired_deltas(run_metrics, PRIMARY_PAIR)
    bootstrap = _paired_bootstrap(labels[1], labels[2], joint_scores)
    lower, upper = bootstrap["mean_fixed_seed_ap_difference_95_percentile_interval"]
    bootstrap["status"] = (
        "spans_zero_inconclusive" if lower <= 0 <= upper
        else "excludes_zero_descriptive"
    )
    return {
        "scope": "opened seed-2027 500k logged-impression test, fixed 1M runs",
        "joint_target": "click and conversion within seven days after impression",
        "label_assumption": (
            "publisher conversion follows an impression for 30 days; no ingestion "
            "timestamps or proof that negative labels are complete"
        ),
        "test": {"rows": len(labels[1]), "click_positive_rows": sum(labels[0]),
                 "joint7_positive_rows": sum(labels[1])},
        "arms": list(ARMS), "seeds": list(LARGE_SEEDS),
        "runs": run_metrics,
        "primary_mmoe_minus_direct": primary,
        "secondary_mmoe_minus_shared": _paired_deltas(run_metrics, SECONDARY_PAIR),
        "bootstrap": bootstrap,
        "day_slices": _day_slices(labels[1], labels[3], joint_scores),
        "provenance": {
            "data_manifest_sha256": provenance["data_manifest_sha256"],
            "test_gzip_sha256": selection["gzip_sha256"],
            "expanded_config_sha256": expanded_config_sha256,
            "expanded_manifest_sha256": provenance["expanded_archive_manifest_sha256"],
            "expanded_index_sha256": provenance["expanded_archive_index_sha256"],
            "expanded_summary_sha256": provenance["expanded_archive_summary_sha256"],
            "prediction_sha256": {
                key: index["completed"][key]["predictions"]["sha256"]
                for key in sorted(RUN_KEYS)
            },
            "frozen_rescore": rescore_provenance,
        },
        "limits": [
            "The day-30 bin is partial: source test window ends at 2671200 exclusive.",
            "One sampled offline test; descriptive differences do not establish "
            "causal or online lift.",
            *manifest["limits"],
        ],
    }


def _plot_audit(payload: dict) -> bytes:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    seeds = payload["seeds"]
    primary = payload["primary_mmoe_minus_direct"]
    slices = payload["day_slices"]
    axes[0].axhline(0, color="#64748B", linewidth=1)
    axes[0].plot(seeds, [row["joint_ap"] for row in primary["per_seed"]],
                 marker="o", label="AP", color="#2563EB")
    axes[0].plot(seeds, [row["joint_log_loss"] for row in primary["per_seed"]],
                 marker="s", label="LogLoss", color="#DC2626")
    lower, upper = payload["bootstrap"]["mean_fixed_seed_ap_difference_95_percentile_interval"]
    axes[0].vlines(45, lower, upper, color="#2563EB", linewidth=2)
    axes[0].plot(45, primary["mean_joint_ap"], marker="D", color="#2563EB")
    axes[0].set_title("MMoE minus direct joint, by seed")
    axes[0].set_xticks([*seeds, 45], [*map(str, seeds), "mean/CI"])
    axes[0].legend(frameon=False)
    axes[1].axhline(0, color="#64748B", linewidth=1)
    axes[1].plot([row["day_after_source_start"] for row in slices],
                 [row["primary_mmoe_minus_direct"]["mean_joint_ap"] for row in slices],
                 marker="o", color="#2563EB")
    axes[1].set_title("Mean joint AP difference by fixed day (30 partial)")
    axes[1].set_xlabel("Day after source start")
    figure.suptitle("Opened 500k test · 1M training rows · three fixed seeds")
    figure.text(0.02, 0.01, "Offline descriptive audit; day slices are not tuning targets.",
                fontsize=8, color="#475569")
    figure.tight_layout(rect=(0, 0.05, 1, 0.93))
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=160, facecolor="white")
    plt.close(figure)
    return output.getvalue()


@app.function(image=image, cpu=2, memory=8192, timeout=1800, volumes={"/data": volume})
def audit_on_volume(manifest_text: str, scale_result_text: str) -> tuple[dict, bytes]:
    import matplotlib

    matplotlib.use("Agg")
    payload = extract_audit(manifest_text, scale_result_text)
    return payload, _plot_audit(payload)


@app.local_entrypoint()
def audit() -> None:
    """Write only aggregate JSON and PNG after archive verification."""
    payload, png = audit_on_volume.remote(
        DATA_MANIFEST_PATH.read_text(encoding="utf-8"),
        SCALE_RESULT_PATH.read_text(encoding="utf-8"),
    )
    _require(png.startswith(PNG_SIGNATURE), "Audit plot is not a PNG")
    PLOT_PATH.write_bytes(png)
    AUDIT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                          encoding="utf-8")
    print(f"Wrote {AUDIT_PATH} and {PLOT_PATH}")
