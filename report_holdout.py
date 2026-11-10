"""Verify and plot the locked, same-period holdout comparison."""

# pylint: disable=import-error

import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean

import modal

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TOP_K_FRACTIONS = {"1_percent": 0.01, "5_percent": 0.05}
METRIC_NAMES = ("average_precision", "log_loss", "brier_score", "ece_10_bins")
EXPECTED_HOLDOUT_ROWS = 500_000
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

plot_image = modal.Image.debian_slim(python_version="3.11").uv_pip_install(
    "matplotlib==3.11.2"
)
app = modal.App("ad-ranking-holdout-plots")


def _file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _verified_artifact(run_directory: Path, record: dict) -> Path:
    artifact_path = run_directory / record["path"]
    _require(artifact_path.resolve().parent == run_directory.resolve(),
             "Evaluation artifact path escapes run")
    _require(artifact_path.is_file() and _file_sha256(artifact_path) == record["sha256"],
             f"Missing or changed evaluation artifact: {artifact_path.name}")
    return artifact_path


def _holdout_labels(holdout_path: Path, config: dict) -> tuple[list[int], list[int]]:
    _require(holdout_path.is_file()
             and _file_sha256(holdout_path) == config["holdout_gzip_sha256"],
             "Holdout source bytes differ from evaluation manifest")
    clicks = []
    joints = []
    with gzip.open(holdout_path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        _require(reader.fieldnames is not None
                 and {"timestamp", "click", "conversion"}.issubset(reader.fieldnames),
                 "Holdout label fields differ")
        for record in reader:
            click = int(record["click"])
            conversion = int(record["conversion"])
            _require(click in (0, 1) and conversion in (0, 1)
                     and int(record["timestamp"]) >= config["split_boundaries_seconds"][1],
                     "Holdout label or timestamp differs")
            clicks.append(click)
            joints.append(click * conversion)
    _require(len(joints) == config["holdout_rows"] and 0 < sum(joints) < len(joints),
             "Holdout row count or joint class support differs")
    return clicks, joints


def _binary_metrics(labels: list[int], scores: list[float]) -> dict[str, float]:
    from diagnose_spike import binary_log_loss, precision_recall_points
    from train import expected_calibration_error

    _require(len(labels) == len(scores) and 0 < sum(labels) < len(labels),
             "Prediction labels or class support differ")
    return {
        "average_precision": precision_recall_points(labels, scores)[0],
        "log_loss": binary_log_loss(labels, scores),
        "brier_score": math.fsum((label - score) ** 2
                                  for label, score in zip(labels, scores)) / len(labels),
        "ece_10_bins": expected_calibration_error(labels, scores),
    }


def _check_metric_group(saved: dict, recalculated: dict, name: str) -> None:
    _require(set(saved) == set(METRIC_NAMES), f"{name} metric fields differ")
    _require(all(math.isclose(saved[key], recalculated[key], rel_tol=1e-6, abs_tol=1e-8)
                 for key in METRIC_NAMES), f"{name} metrics differ from saved predictions")


def _validate_run(run_directory: Path, run_key: str, artifacts: dict, config: dict,
                  labels: tuple[list[int], list[int]]) -> dict:
    from click_loss_ablation import top_k_capture

    click_labels, joint_labels = labels
    metric_path = _verified_artifact(run_directory, artifacts["metrics"])
    prediction_path = _verified_artifact(run_directory, artifacts["predictions"])
    metrics = json.loads(metric_path.read_text(encoding="utf-8"))
    arm, seed_text = run_key.rsplit("_seed_", 1)
    _require(metrics["arm"] == arm and metrics["seed"] == int(seed_text)
             and metrics["config_sha256"] == config["config_sha256"]
             and metrics["holdout_manifest_sha256"] == config["holdout_manifest_sha256"]
             and metrics["holdout_gzip_sha256"] == config["holdout_gzip_sha256"]
             and metrics["holdout_rows"] == len(joint_labels)
             and metrics["training_rows"] == config["training_rows"]
             and metrics["validation_rows"] == config["validation_rows"],
             "Evaluation run identity or row counts differ")
    reproduction = metrics["validation_reproduction"]
    _require(reproduction["best_epoch"] == metrics["best_epoch"]
             and reproduction["validation_rows"] == config["validation_rows"]
             and reproduction["tolerance"] == config["reproduction_tolerance"]
             and max(reproduction["maximum_absolute_joint_difference"],
                     reproduction["maximum_absolute_click_difference"])
             <= reproduction["tolerance"],
             "Saved validation reproduction gate differs")
    joint_scores = []
    click_scores = []
    with gzip.open(prediction_path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        _require(reader.fieldnames == ["row_index", "joint_probability",
                                        "click_probability"],
                 "Evaluation prediction fields differ")
        for row_index, record in enumerate(reader):
            joint_probability = float(record["joint_probability"])
            _require(int(record["row_index"]) == row_index
                     and math.isfinite(joint_probability)
                     and 0 <= joint_probability <= 1,
                     "Evaluation joint prediction order or range differs")
            joint_scores.append(joint_probability)
            if arm == "direct_joint_mlp":
                _require(record["click_probability"] == "",
                         "Direct-joint run has a click prediction")
            else:
                click_probability = float(record["click_probability"])
                _require(math.isfinite(click_probability) and 0 <= click_probability <= 1,
                         "Evaluation click prediction range differs")
                click_scores.append(click_probability)
    _require(len(joint_scores) == len(joint_labels), "Evaluation prediction count differs")
    _check_metric_group(metrics["holdout_joint"], _binary_metrics(joint_labels, joint_scores),
                        "Joint")
    if arm == "direct_joint_mlp":
        _require(metrics["holdout_click"] is None, "Direct-joint click metrics differ")
    else:
        _check_metric_group(metrics["holdout_click"],
                            _binary_metrics(click_labels, click_scores), "Click")
    for budget, fraction in TOP_K_FRACTIONS.items():
        expected_capture = top_k_capture(joint_labels, joint_scores, fraction)
        _require(set(metrics["top_k"][budget]) == set(expected_capture)
                 and all(math.isclose(metrics["top_k"][budget][field], expected,
                                      rel_tol=1e-9, abs_tol=1e-9)
                         for field, expected in expected_capture.items()),
                 f"{budget} capture differs from saved predictions")
    return metrics


def extract_holdout_payload(run_directory: Path, holdout_path: Path) -> dict:
    """Recalculate metrics from a complete archive and its locked holdout rows."""
    from evaluate_holdout import ARMS, EXPECTED_RUN_KEYS, LARGE_SEEDS, SOURCE_REVISION

    manifest_path = run_directory / "manifest.json"
    index_path = run_directory / "index.json"
    summary_path = run_directory / "summary.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index = json.loads(index_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    config = manifest["config"]
    config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    _require(manifest["config_sha256"] == index["config_sha256"] == config_sha256
             and run_directory.name == config_sha256[:16]
             and index["status"] == "complete"
             and set(index["completed"]) == EXPECTED_RUN_KEYS
             and config["arms"] == list(ARMS)
             and config["seeds"] == list(LARGE_SEEDS)
             and config["holdout_rows"] == EXPECTED_HOLDOUT_ROWS
             and config["source_revision"] == SOURCE_REVISION,
             "Evaluation archive is incomplete or changed")
    _require(set(summary["variants"]) == set(ARMS)
             and all(set(summary["variants"][arm]["runs"])
                     == {str(seed) for seed in LARGE_SEEDS} for arm in ARMS),
             "Evaluation summary arm or seed set differs")
    click_labels, joint_labels = _holdout_labels(holdout_path, config)
    runs = {
        run_key: _validate_run(run_directory, run_key, artifacts,
                               {**config, "config_sha256": config_sha256},
                               (click_labels, joint_labels))
        for run_key, artifacts in index["completed"].items()
    }
    variants = {}
    for arm in ARMS:
        arm_runs = [runs[f"{arm}_seed_{seed}"] for seed in LARGE_SEEDS]
        variants[arm] = {
            "seeds": list(LARGE_SEEDS),
            "joint_average_precision": [run["holdout_joint"]["average_precision"]
                                        for run in arm_runs],
            "joint_log_loss": [run["holdout_joint"]["log_loss"] for run in arm_runs],
            "top_1_percent_captured": [run["top_k"]["1_percent"]["positives_captured"]
                                       for run in arm_runs],
            "top_5_percent_captured": [run["top_k"]["5_percent"]["positives_captured"]
                                       for run in arm_runs],
        }
        _require(math.isclose(fmean(variants[arm]["joint_average_precision"]),
                              summary["variants"][arm]["mean_joint_average_precision"],
                              abs_tol=1e-12)
                 and math.isclose(fmean(variants[arm]["joint_log_loss"]),
                                  summary["variants"][arm]["mean_joint_log_loss"],
                                  abs_tol=1e-12),
                 "Evaluation summary differs from saved runs")
        for seed, run in zip(LARGE_SEEDS, arm_runs):
            saved = summary["variants"][arm]["runs"][str(seed)]
            _require(saved["holdout_joint"] == run["holdout_joint"]
                     and saved["top_k"] == run["top_k"],
                     "Evaluation summary run differs from saved metrics")
    candidate = variants["mmoe_click_weight_0p25"]
    controls = {arm: variants[arm] for arm in ARMS[1:]}
    criterion_met = all(
        fmean(candidate["joint_average_precision"])
        > fmean(control["joint_average_precision"])
        and fmean(candidate["joint_log_loss"]) <= fmean(control["joint_log_loss"])
        for control in controls.values()
    )
    _require(summary["criterion_met"] == criterion_met,
             "Evaluation criterion differs from saved metrics")
    return {
        "arms": list(ARMS),
        "seeds": list(LARGE_SEEDS),
        "scope": "descriptive on row-disjoint unused impressions from the same late source period",
        "selection": "click weight 0.25 chosen on earlier validation; holdout scored once",
        "uncertainty": (
            "three paired training seeds on one fixed holdout; "
            "no traffic or policy lift claim"
        ),
        "holdout": {"rows": len(joint_labels), "joint_positives": sum(joint_labels),
                    "click_positives": sum(click_labels),
                    "top_1_percent_k": math.ceil(len(joint_labels) * 0.01),
                    "top_5_percent_k": math.ceil(len(joint_labels) * 0.05)},
        "provenance": {"config_sha256": config_sha256,
                       "manifest_sha256": _file_sha256(manifest_path),
                       "index_sha256": _file_sha256(index_path),
                       "summary_sha256": _file_sha256(summary_path),
                       "source_gzip_sha256": config["source_gzip_sha256"],
                       "holdout_gzip_sha256": config["holdout_gzip_sha256"],
                       "holdout_manifest_sha256": config["holdout_manifest_sha256"]},
        "variants": variants,
        "paired_candidate_minus_control": {
            arm: {"joint_average_precision": [new - old for new, old in zip(
                      candidate["joint_average_precision"], control["joint_average_precision"])],
                  "joint_log_loss": [new - old for new, old in zip(
                      candidate["joint_log_loss"], control["joint_log_loss"])],
                  "top_1_percent_captured": [new - old for new, old in zip(
                      candidate["top_1_percent_captured"],
                      control["top_1_percent_captured"])],
                  "top_5_percent_captured": [new - old for new, old in zip(
                      candidate["top_5_percent_captured"],
                      control["top_5_percent_captured"])]}
            for arm, control in controls.items()
        },
        "criterion_met": criterion_met,
        "criterion": summary["predeclared_descriptive_criterion"],
    }


def _save_png(figure) -> bytes:
    import matplotlib.pyplot as plt

    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=160, facecolor="white")
    plt.close(figure)
    return output.getvalue()


def _plot_outcomes(payload: dict) -> bytes:
    import matplotlib.pyplot as plt

    arms = payload["arms"]
    seeds = payload["seeds"]
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    figure.suptitle("Locked holdout: joint ranking and probability quality",
                    x=0.07, ha="left", fontsize=17)
    figure.text(0.07, 0.92,
                "500k unused late-window impressions · three paired seeds · same source period",
                fontsize=10, color="#40515F")
    panels = (("joint_average_precision", "Joint average precision ↑"),
              ("joint_log_loss", "Joint LogLoss ↓"),
              ("top_1_percent_captured", "Joint positives captured in top 1% ↑"),
              ("top_5_percent_captured", "Joint positives captured in top 5% ↑"))
    labels = ("MMoE λ=.25", "MMoE λ=1", "Direct joint")
    for axis, (metric, title) in zip(axes.flat, panels):
        for seed_index, seed in enumerate(seeds):
            axis.plot(range(3), [payload["variants"][arm][metric][seed_index]
                                      for arm in arms], marker="o", linewidth=1.2,
                      color=("#0072B2", "#D55E00", "#009E73")[seed_index],
                      label=f"Seed {seed}" if metric == "joint_average_precision" else None)
        axis.scatter(range(3), [fmean(payload["variants"][arm][metric]) for arm in arms],
                     marker="D", s=55, color="#17232D",
                     label="Mean" if metric == "joint_average_precision" else None, zorder=5)
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xticks(range(3), labels)
        axis.grid(axis="y", color="#DEE5E9")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.text(0.07, 0.025,
                "Y-axes are zoomed. Click weight was selected on validation; "
                "this is descriptive offline evidence, not online lift.",
                fontsize=9, color="#40515F")
    figure.subplots_adjust(left=0.09, right=0.97, top=0.87, bottom=0.11,
                           wspace=0.25, hspace=0.34)
    return _save_png(figure)


def _plot_paired_deltas(payload: dict) -> bytes:
    import matplotlib.pyplot as plt

    arms = payload["arms"]
    seeds = payload["seeds"]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    figure.suptitle("MMoE λ=.25 versus locked controls: paired seed deltas",
                    x=0.07, ha="left", fontsize=17)
    figure.text(0.07, 0.87,
                "Positive AP and negative LogLoss favor λ=.25 · "
                "same 500k rows for each seed", fontsize=10, color="#40515F")
    for axis, metric, title in zip(
        axes, ("joint_average_precision", "joint_log_loss"),
        ("Joint average precision difference", "Joint LogLoss difference"),
    ):
        for control_index, control in enumerate(arms[1:]):
            deltas = payload["paired_candidate_minus_control"][control][metric]
            axis.plot(range(3), deltas, marker="o", linewidth=1.7,
                      color=("#0072B2", "#D55E00")[control_index],
                      label=("vs MMoE λ=1", "vs direct joint")[control_index])
        axis.axhline(0, color="#75828C", linewidth=1)
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xticks(range(3), [f"Seed {seed}" for seed in seeds])
        axis.grid(axis="y", color="#DEE5E9")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    figure.text(0.07, 0.055,
                "The three seeds measure training variation on one fixed holdout; "
                "they are not an uncertainty interval.", fontsize=9, color="#40515F")
    figure.subplots_adjust(left=0.09, right=0.97, top=0.78, bottom=0.18, wspace=0.23)
    return _save_png(figure)


@app.function(image=plot_image, cpu=1, memory=1024, timeout=180)
def render_holdout(payload: dict) -> tuple[bytes, bytes]:
    """Render the verified payload without reading model artifacts on the plot worker."""
    import matplotlib

    matplotlib.use("Agg")
    return _plot_outcomes(payload), _plot_paired_deltas(payload)


@app.local_entrypoint()
def report(run_directory: str, holdout_path: str) -> None:
    """Verify the local complete archive and save a comparison plus PNG plots."""
    payload = extract_holdout_payload(Path(run_directory), Path(holdout_path))
    outcomes_png, deltas_png = render_holdout.remote(payload)
    for filename, png_bytes in (("holdout_evaluation_outcomes.png", outcomes_png),
                                ("holdout_evaluation_paired_deltas.png", deltas_png)):
        _require(png_bytes.startswith(PNG_SIGNATURE), f"Invalid plot PNG: {filename}")
        output_path = RESULTS / filename
        output_path.write_bytes(png_bytes)
        print(f"Wrote {output_path} ({len(png_bytes):,} bytes)")
    comparison_path = RESULTS / "holdout_evaluation_comparison.json"
    comparison_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
    print(f"Wrote {comparison_path}")
