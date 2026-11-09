"""Render validation-only ranking comparisons on a Modal CPU container.

Matplotlib is installed only in the remote image, so local import checks skip it.
"""

# pylint: disable=import-error

import io
import json
import math
from pathlib import Path
from statistics import fmean, stdev

import modal


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEEDS = (42, 43, 44)
TRAIN_SIZES = (70000, 175000, 350000, 699999)
CURVE_MODELS = ("linear_two_head", "shared_bottom", "mmoe_3_experts")
CONTROL_MODELS = (
    "linear_two_head",
    "shared_bottom",
    "mmoe_3_experts",
    "shared_bottom_joint_only",
    "direct_joint_mlp",
)
METRICS = ("average_precision", "log_loss")
CURVE_SELECTION = "minimum validation click BCE plus joint BCE"
CONTROL_SELECTION = "minimum validation joint BCE (LogLoss)"
COLORS = {
    "linear_two_head": "#0072B2",
    "shared_bottom": "#E69F00",
    "mmoe_3_experts": "#009E73",
    "shared_bottom_joint_only": "#CC79A7",
    "direct_joint_mlp": "#D55E00",
}
LABELS = {
    "linear_two_head": "Linear two-head · MTL",
    "shared_bottom": "Shared-bottom · MTL",
    "mmoe_3_experts": "MMoE · MTL",
    "shared_bottom_joint_only": "Shared-bottom joint-only · matched ablation",
    "direct_joint_mlp": "Direct joint MLP · single task",
}

plot_image = modal.Image.debian_slim(python_version="3.11").uv_pip_install(
    "matplotlib==3.11.2"
)
app = modal.App("ad-ranking-validation-plots")


def _summarize_validation(model_result: dict, aggregate_key: str) -> dict:
    """Extract only validation joint values and verify stored summaries."""
    if set(model_result["runs"]) != {str(seed) for seed in SEEDS}:
        raise ValueError("Expected exactly three model seeds: 42, 43, 44")

    metrics = {}
    for metric_name in METRICS:
        seed_values = [
            model_result["runs"][str(seed)]["validation_joint"][metric_name]
            for seed in SEEDS
        ]
        if not all(math.isfinite(metric) for metric in seed_values):
            raise ValueError(f"Non-finite validation {metric_name}")
        summary = model_result[aggregate_key]["validation_joint"][metric_name]
        mean = fmean(seed_values)
        sample_sd = stdev(seed_values)
        if not math.isclose(mean, summary["mean"], abs_tol=1e-10):
            raise ValueError(f"Stored validation {metric_name} mean differs from seeds")
        if not math.isclose(sample_sd, summary["sample_sd"], abs_tol=1e-10):
            raise ValueError(f"Stored validation {metric_name} SD differs from seeds")
        metrics[metric_name] = {"mean": mean, "sample_sd": sample_sd, "seeds": seed_values}
    return metrics


def _validate_sources(curve_result: dict, control_result: dict) -> None:
    if curve_result["sample_sha256"] != control_result["sample_sha256"]:
        raise ValueError("Results are from different sampled impressions")
    if tuple(curve_result["training_sizes"]) != TRAIN_SIZES:
        raise ValueError("Unexpected learning-curve training sizes")
    if tuple(curve_result["model_seeds"]) != SEEDS:
        raise ValueError("Unexpected learning-curve seeds")
    if tuple(control_result["seeds"]) != SEEDS:
        raise ValueError("Unexpected control seeds")
    if curve_result["points"][str(TRAIN_SIZES[-1])]["splits"]["train"]["rows"] != (
        control_result["splits"]["train"]["rows"]
    ):
        raise ValueError("Full-size training splits differ")
    if control_result["hyperparameters"]["selection"] != CONTROL_SELECTION:
        raise ValueError("Unexpected control checkpoint rule")


def extract_plot_payload(curve_result: dict, control_result: dict) -> dict:
    """Validate comparable source files and produce a validation-only payload."""
    _validate_sources(curve_result, control_result)
    curve_rows = []
    for train_rows in TRAIN_SIZES:
        point = curve_result["points"][str(train_rows)]
        if point["sample_sha256"] != curve_result["sample_sha256"]:
            raise ValueError("Learning-curve point uses a different sample")
        if point["splits"]["train"]["rows"] != train_rows:
            raise ValueError("Learning-curve train size differs from split")
        if point["hyperparameters"]["selection"] != CURVE_SELECTION:
            raise ValueError("Unexpected historical checkpoint rule")
        if set(point["models"]) != set(CURVE_MODELS):
            raise ValueError("Unexpected learning-curve models")
        for model_name in CURVE_MODELS:
            curve_rows.append(
                {
                    "model": model_name,
                    "train_rows": train_rows,
                    "metrics": _summarize_validation(
                        point["models"][model_name], "aggregate_curve"
                    ),
                }
            )

    if set(control_result["models"]) != set(CONTROL_MODELS):
        raise ValueError("Unexpected control models")
    control_rows = [
        {
            "model": model_name,
            "metrics": _summarize_validation(control_result["models"][model_name], "aggregate"),
        }
        for model_name in CONTROL_MODELS
    ]
    return {"curve": curve_rows, "control": control_rows}


def _set_zoomed_limits(axis, summaries: list[dict], metric_name: str, is_horizontal: bool) -> None:
    low = min(row["metrics"][metric_name]["mean"] - row["metrics"][metric_name]["sample_sd"]
              for row in summaries)
    high = max(row["metrics"][metric_name]["mean"] + row["metrics"][metric_name]["sample_sd"]
               for row in summaries)
    padding = (high - low) * 0.11
    if is_horizontal:
        axis.set_xlim(low - padding, high + padding)
    else:
        axis.set_ylim(low - padding, high + padding)


def _save_png(figure) -> bytes:
    import matplotlib.pyplot as plt

    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=160, facecolor="white")
    plt.close(figure)
    return output.getvalue()


def _plot_learning_curve(curve_rows: list[dict]) -> bytes:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    figure, axes = plt.subplots(1, 2, figsize=(14, 6.4))
    figure.patch.set_facecolor("white")
    figure.suptitle("Validation joint conversion by training size", x=0.08, ha="left",
                    fontsize=18, fontweight="bold", color="#17232D")
    figure.text(0.08, 0.885,
                "Historical checkpoints: minimum validation (click BCE + joint BCE)",
                fontsize=11, color="#40515F")
    for axis, metric_name, title in zip(
        axes, METRICS, ("Average precision ↑", "LogLoss ↓")
    ):
        for model_name in CURVE_MODELS:
            summaries = [row for row in curve_rows if row["model"] == model_name]
            axis.errorbar(
                range(len(TRAIN_SIZES)),
                [row["metrics"][metric_name]["mean"] for row in summaries],
                yerr=[row["metrics"][metric_name]["sample_sd"] for row in summaries],
                color=COLORS[model_name], marker="o", markersize=6, linewidth=2.2,
                capsize=4, label=LABELS[model_name].replace(" · MTL", ""),
            )
        axis.set_title(title, loc="left", fontsize=13, pad=12)
        axis.set_xticks(
            range(len(TRAIN_SIZES)), ("70,000", "175,000", "350,000", "699,999")
        )
        axis.set_xlabel("Nested training rows")
        axis.set_ylabel(f"Validation joint {title}")
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        axis.grid(axis="y", color="#DEE5E9", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        _set_zoomed_limits(axis, curve_rows, metric_name, is_horizontal=False)
    axes[0].legend(loc="upper left", fontsize=9, frameon=False)
    figure.text(
        0.08, 0.065,
        "One subsampled retrospective sample · 3 training seeds (42–44) · "
        "error bars = seed SD, not confidence intervals\n"
        "Vertical axes are zoomed; previously viewed test results are not shown.",
        fontsize=9, color="#40515F", linespacing=1.6,
    )
    figure.subplots_adjust(left=0.08, right=0.97, top=0.83, bottom=0.20, wspace=0.22)
    return _save_png(figure)


def _plot_control(control_rows: list[dict]) -> bytes:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    figure, axes = plt.subplots(1, 2, figsize=(16, 7.3))
    figure.patch.set_facecolor("white")
    figure.suptitle("Validation joint conversion · 699,999 training rows", x=0.055,
                    ha="left", fontsize=18, fontweight="bold", color="#17232D")
    figure.text(0.055, 0.89,
                "Control checkpoints: minimum validation joint BCE (LogLoss) for all five models",
                fontsize=11, color="#40515F")
    for axis, metric_name, title in zip(
        axes, METRICS, ("Average precision ↑", "LogLoss ↓")
    ):
        for position, row in enumerate(control_rows):
            model_name = row["model"]
            metric = row["metrics"][metric_name]
            color = COLORS[model_name]
            for offset, seed_metric in zip((-0.18, 0, 0.18), metric["seeds"]):
                axis.scatter(seed_metric, position + offset, color=color, marker="o",
                             s=30, alpha=0.63, zorder=3)
            axis.errorbar(metric["mean"], position, xerr=metric["sample_sd"],
                          color=color, marker="D", markersize=7, markeredgecolor="white",
                          markeredgewidth=0.8, capsize=5, linewidth=2.3, zorder=4)
        axis.set_title(title, loc="left", fontsize=13, pad=12)
        axis.set_xlabel(f"Validation joint {title} (zoomed axis)")
        axis.set_yticks(range(len(CONTROL_MODELS)),
                        [LABELS[model_name] for model_name in CONTROL_MODELS])
        axis.invert_yaxis()
        axis.axhline(2.5, color="#C5CED5", linestyle="--", linewidth=1)
        axis.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        axis.grid(axis="x", color="#DEE5E9", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        _set_zoomed_limits(axis, control_rows, metric_name, is_horizontal=True)
    axes[1].tick_params(axis="y", labelleft=False)
    figure.text(0.055, 0.12, "Circles: individual seeds    ◆: mean    whiskers: ±1 seed SD",
                fontsize=10, color="#17232D")
    figure.text(
        0.055, 0.055,
        "One subsampled retrospective sample · 3 training seeds (42–44) · "
        "seed SD is not a confidence interval\n"
        "Horizontal axes are zoomed; previously viewed test results are not shown.",
        fontsize=9, color="#40515F", linespacing=1.6,
    )
    figure.subplots_adjust(left=0.27, right=0.97, top=0.83, bottom=0.24, wspace=0.16)
    return _save_png(figure)


@app.function(image=plot_image, cpu=1, memory=1024, timeout=180)
def render_plots(payload: dict) -> tuple[bytes, bytes]:
    """Render both plots without installing plotting packages on the laptop."""
    import matplotlib

    matplotlib.use("Agg")
    return _plot_learning_curve(payload["curve"]), _plot_control(payload["control"])


@app.local_entrypoint()
def main() -> None:
    """Read committed experiment data and save validation-only PNGs."""
    curve_result = json.loads((RESULTS / "pilot_1m_learning_curve.json").read_text())
    control_result = json.loads((RESULTS / "pilot_1m_single_task_control.json").read_text())
    payload = extract_plot_payload(curve_result, control_result)
    curve_png, control_png = render_plots.remote(payload)
    for filename, png_bytes in (
        ("validation_learning_curve.png", curve_png),
        ("validation_single_task_control.png", control_png),
    ):
        if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Modal returned invalid PNG for {filename}")
        output_path = RESULTS / filename
        output_path.write_bytes(png_bytes)
        print(f"Wrote {output_path} ({len(png_bytes):,} bytes)")
