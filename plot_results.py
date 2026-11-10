"""Render validation-only ranking comparisons on a Modal CPU container.

Matplotlib is installed only in the remote image, so local import checks skip it.
"""

# pylint: disable=import-error

import io
import hashlib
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
SCALE_TRAIN_SIZES = (699999, 3000000)
TOP_K_FRACTIONS = {"1_percent": 0.01, "5_percent": 0.05}
DIAGNOSTIC_CURVE_MODELS = ("mmoe_3_experts", "direct_joint_mlp")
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


def extract_scale_plot_payload(
    control_result: dict,
    sampling_result: dict,
    spike_record: dict,
    summary_sha256: str,
) -> list[dict]:
    """Read validation scores only after proving the two runs share evaluation rows."""
    status = spike_record["status"]
    manifest = spike_record["manifest"]
    summary = spike_record["summary"]
    expected_runs = {
        f"{model_name}_seed_{seed}"
        for model_name in CONTROL_MODELS for seed in SEEDS
    }
    config = manifest["config"]
    config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    checks = (
        (
            status["status"] == "complete" and set(status["completed_runs"]) == expected_runs,
            "Scale spike is incomplete",
        ),
        (status["summary_sha256"] == summary_sha256,
         "Scale summary hash differs from completed run"),
        (status["config_sha256"] == config_sha256 == manifest["config_sha256"],
         "Scale run configuration hash differs"),
        (
            config["original_evaluation_rows_sha256"]
            == sampling_result["original_evaluation_rows_sha256"]
            and config["original_sample_gzip_sha256"] == control_result["sample_sha256"]
            and sampling_result["original_sample_gzip_sha256"] == control_result["sample_sha256"],
            "Scale spike evaluation fingerprint differs",
        ),
        (
            config["source_revision"] == control_result["source_revision"]
            == sampling_result["source_revision"]
            and config["source_gzip_sha256"] == sampling_result["source_gzip_sha256"]
            and config["split_boundaries_seconds"] == control_result["split_boundaries_seconds"]
            == sampling_result["split_boundaries_seconds"],
            "Scale spike source or time split differs",
        ),
        (
            config["checkpoint_selection"] == CONTROL_SELECTION
            == control_result["hyperparameters"]["selection"],
            "Scale spike checkpoint rule differs",
        ),
        (
            tuple(config["seeds"]) == SEEDS == tuple(control_result["seeds"])
            and config["features"] == control_result["features"]
            and set(config["model_recipes"]) == set(CONTROL_MODELS)
            == set(control_result["models"]) == set(summary["models"]),
            "Scale spike models, seeds, or features differ",
        ),
    )
    for is_valid, error_message in checks:
        if not is_valid:
            raise ValueError(error_message)
    for model_name in CONTROL_MODELS:
        if (config["model_recipes"][model_name]
                != control_result["models"][model_name]["training_loss"]):
            raise ValueError("Scale spike training recipe differs")
    for parameter, old_setting in control_result["hyperparameters"].items():
        if parameter != "selection" and config["hyperparameters"].get(parameter) != old_setting:
            raise ValueError("Scale spike hyperparameters differ")
    if (sampling_result["original_train_rows"], sampling_result["expanded_train_rows"],
            config["splits"]["train"]["rows"]) != (
                SCALE_TRAIN_SIZES[0], SCALE_TRAIN_SIZES[1], SCALE_TRAIN_SIZES[1]
            ):
        raise ValueError("Scale spike training size differs")
    for split_name in ("validation", "test"):
        for field in ("rows", "click_positive", "joint_positive"):
            if config["splits"][split_name][field] != control_result["splits"][split_name][field]:
                raise ValueError("Scale spike evaluation labels differ")
    if summary["primary_comparison"] != "validation joint average_precision":
        raise ValueError("Scale spike primary comparison differs")

    return [
        {
            "model": model_name,
            "train_rows": train_rows,
            "metrics": _summarize_validation(models[model_name], "aggregate"),
        }
        for train_rows, models in (
            (SCALE_TRAIN_SIZES[0], control_result["models"]),
            (SCALE_TRAIN_SIZES[1], summary["models"]),
        )
        for model_name in CONTROL_MODELS
    ]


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


def _plot_scale_spike(scale_rows: list[dict]) -> bytes:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    figure, axes = plt.subplots(1, 2, figsize=(15, 6.8))
    figure.patch.set_facecolor("white")
    figure.suptitle("Validation joint conversion · training scale", x=0.075,
                    ha="left", fontsize=18, fontweight="bold", color="#17232D")
    figure.text(0.075, 0.885,
                "Same fixed validation rows · all checkpoints selected by validation joint LogLoss",
                fontsize=11, color="#40515F")
    for axis, metric_name, title in zip(
        axes, METRICS, ("Average precision ↑", "LogLoss ↓")
    ):
        for position, model_name in enumerate(CONTROL_MODELS):
            summaries = [row for row in scale_rows if row["model"] == model_name]
            x_positions = [index + (position - 2) * 0.035 for index in range(2)]
            means = [row["metrics"][metric_name]["mean"] for row in summaries]
            deviations = [row["metrics"][metric_name]["sample_sd"] for row in summaries]
            axis.errorbar(
                x_positions, means, yerr=deviations, color=COLORS[model_name],
                marker="D", markersize=6, markeredgecolor="white", markeredgewidth=0.6,
                linewidth=2, capsize=4, label=LABELS[model_name], zorder=3,
            )
            for x_position, row in zip(x_positions, summaries):
                axis.scatter(
                    [x_position] * len(SEEDS), row["metrics"][metric_name]["seeds"],
                    color=COLORS[model_name], alpha=0.38, s=20, zorder=2,
                )
        axis.set_title(title, loc="left", fontsize=13, pad=12)
        axis.set_xticks((0, 1), ("699,999", "3,000,000"))
        axis.set_xlabel("Training impressions")
        axis.set_ylabel(f"Validation joint {title}")
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        axis.grid(axis="y", color="#DEE5E9", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        _set_zoomed_limits(axis, scale_rows, metric_name, is_horizontal=False)
    axes[1].legend(loc="best", fontsize=8, frameon=False)
    figure.text(
        0.075, 0.07,
        "One retrospective source month · 3 training seeds (42–44) · "
        "circles = seeds, diamonds = means, whiskers = ±1 seed SD (not confidence intervals)\n"
        "Vertical axes are zoomed; previously viewed test results are not shown.",
        fontsize=9, color="#40515F", linespacing=1.6,
    )
    figure.subplots_adjust(left=0.075, right=0.97, top=0.83, bottom=0.23, wspace=0.23)
    return _save_png(figure)


@app.function(image=plot_image, cpu=1, memory=1024, timeout=180)
def render_plots(payload: dict) -> tuple[bytes, bytes]:
    """Render both plots without installing plotting packages on the laptop."""
    import matplotlib

    matplotlib.use("Agg")
    return _plot_learning_curve(payload["curve"]), _plot_control(payload["control"])


@app.function(image=plot_image, cpu=1, memory=1024, timeout=180)
def render_scale_spike(scale_rows: list[dict]) -> bytes:
    """Draw the fixed-evaluation scaling comparison on Modal."""
    import matplotlib

    matplotlib.use("Agg")
    return _plot_scale_spike(scale_rows)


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


@app.local_entrypoint()
def scale_spike() -> None:
    """Render a completed scale spike from saved validation summaries."""
    control = json.loads((RESULTS / "pilot_1m_single_task_control.json").read_text())
    sampling = json.loads((RESULTS / "train_3m_sampling.json").read_text())
    status = json.loads((RESULTS / "spike_3m_status.json").read_text())
    if status["status"] != "complete":
        raise ValueError("Scale spike is incomplete")
    run_directory = RESULTS / "spike_3m" / status["config_sha256"][:16]
    manifest = json.loads((run_directory / "manifest.json").read_text())
    summary_bytes = (run_directory / "summary.json").read_bytes()
    summary = json.loads(summary_bytes)
    rows = extract_scale_plot_payload(
        control, sampling, {"status": status, "manifest": manifest, "summary": summary},
        hashlib.sha256(summary_bytes).hexdigest(),
    )
    png_bytes = render_scale_spike.remote(rows)
    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Modal returned invalid scale-spike PNG")
    output_path = RESULTS / "validation_scale_spike.png"
    output_path.write_bytes(png_bytes)
    print(f"Wrote {output_path} ({len(png_bytes):,} bytes)")


def _validate_diagnostic_sources(
    diagnostic_result: dict,
    status: dict,
    manifest: dict,
    index: dict,
    actual_hashes: dict[str, str],
) -> None:
    provenance = diagnostic_result["provenance"]
    validation = diagnostic_result["validation"]
    config = manifest["config"]
    expected_runs = {
        f"{model_name}_seed_{seed}"
        for model_name in CONTROL_MODELS for seed in SEEDS
    }
    if (status["status"] != "complete" or index["status"] != "complete"
            or set(index["completed"]) != expected_runs):
        raise ValueError("Diagnostic source run is incomplete")
    if (status["config_sha256"] != manifest["config_sha256"]
            or status["config_sha256"] != index["config_sha256"]
            or status["config_sha256"] != provenance["run_config_sha256"]):
        raise ValueError("Diagnostic run configuration differs")
    for provenance_field, hash_name in (
        ("analysis_code_sha256", "analysis_code"),
        ("manifest_sha256", "manifest"),
        ("summary_sha256", "summary"),
        ("index_sha256", "index"),
        ("evaluation_context_sha256", "evaluation_context"),
    ):
        if provenance[provenance_field] != actual_hashes[hash_name]:
            raise ValueError(f"Diagnostic {provenance_field} differs from input")
    if (status["summary_sha256"] != actual_hashes["summary"]
            or manifest["evaluation_rows_tsv_gzip_sha256"]
            != actual_hashes["evaluation_context"]
            or provenance["input_artifact_hashes"] != index["completed"]):
        raise ValueError("Diagnostic input artifact hashes differ")
    if (provenance["ranking_scope"] != "offline ranking among logged impressions only"
            or not provenance["test_scope"].startswith("excluded from diagnostics")
            or not provenance["pr_curve_display"].startswith(
                "threshold points downsampled to at most 1500 for plotting"
            )
            or tuple(provenance["fractions"]) != tuple(TOP_K_FRACTIONS.values())):
        raise ValueError("Diagnostic scope or top-K fractions differ")
    if (validation["rows"] != config["splits"]["validation"]["rows"]
            or validation["positives"] != config["splits"]["validation"]["joint_positive"]
            or set(validation["models"]) != set(CONTROL_MODELS)):
        raise ValueError("Diagnostic validation labels or models differ")


def _extract_diagnostic_curves(validation: dict) -> dict:
    curves = {}
    expected_curves = {
        f"{model_name}_seed_{seed}"
        for model_name in DIAGNOSTIC_CURVE_MODELS for seed in SEEDS
    }
    if set(validation["display_curves"]) != expected_curves:
        raise ValueError("Diagnostic display curves differ")
    for model_name in DIAGNOSTIC_CURVE_MODELS:
        for seed in SEEDS:
            run_name = f"{model_name}_seed_{seed}"
            curve = validation["display_curves"][run_name]
            pr_points = curve["pr_display_points"]
            deciles = curve["calibration_equal_count_deciles"]
            if (not pr_points or len(deciles) != 10
                    or any(right[0] < left[0] for left, right in zip(pr_points, pr_points[1:]))
                    or any(not 0 <= coordinate <= 1 for point in pr_points
                           for coordinate in point)
                    or sum(decile["rows"] for decile in deciles) != validation["rows"]):
                raise ValueError("Diagnostic PR or calibration coordinates differ")
            curves[run_name] = {"pr": pr_points, "calibration": deciles}
    return curves


def extract_diagnostic_plot_payload(
    diagnostic_result: dict,
    status: dict,
    manifest: dict,
    index: dict,
    actual_hashes: dict[str, str],
) -> dict:
    """Validate archived inputs and isolate the plotted validation statistics."""
    _validate_diagnostic_sources(diagnostic_result, status, manifest, index, actual_hashes)
    validation = diagnostic_result["validation"]
    model_rows = []
    for model_name in CONTROL_MODELS:
        model_result = validation["models"][model_name]
        if set(model_result["runs"]) != {str(seed) for seed in SEEDS}:
            raise ValueError("Diagnostic model seeds differ")
        captures = {}
        for fraction_name, fraction in TOP_K_FRACTIONS.items():
            seed_recalls = []
            for seed in SEEDS:
                top_k = model_result["runs"][str(seed)]["top_k"][fraction_name]
                expected_k = math.ceil(fraction * validation["rows"])
                if top_k["k"] != expected_k or top_k["fraction"] != fraction:
                    raise ValueError("Diagnostic top-K count differs")
                if not 0 <= top_k["positives_captured"] <= expected_k:
                    raise ValueError("Diagnostic top-K positive count is invalid")
                expected_recall = top_k["positives_captured"] / validation["positives"]
                if not math.isclose(top_k["recall"], expected_recall, abs_tol=1e-12):
                    raise ValueError("Diagnostic top-K capture differs from counts")
                seed_recalls.append(top_k["recall"])
            stored = model_result["aggregate"][fraction_name]["recall"]
            if (not math.isclose(stored["mean"], fmean(seed_recalls), abs_tol=1e-12)
                    or not math.isclose(stored["sample_sd"], stdev(seed_recalls), abs_tol=1e-12)):
                raise ValueError("Diagnostic capture summary differs from seeds")
            captures[fraction_name] = {
                "k": expected_k, "mean": stored["mean"],
                "sample_sd": stored["sample_sd"], "seeds": seed_recalls,
            }
        model_rows.append({"model": model_name, "captures": captures})
        seed_average_precision = [
            model_result["runs"][str(seed)]["average_precision"] for seed in SEEDS
        ]
        stored_ap = model_result["aggregate"]["average_precision"]
        if (not math.isclose(stored_ap["mean"], fmean(seed_average_precision), abs_tol=1e-12)
                or not math.isclose(stored_ap["sample_sd"],
                                    stdev(seed_average_precision), abs_tol=1e-12)):
            raise ValueError("Diagnostic AP summary differs from seeds")

    curves = _extract_diagnostic_curves(validation)

    pair_differences = {}
    for fraction_name in TOP_K_FRACTIONS:
        pair_differences[fraction_name] = [
            validation["models"]["mmoe_3_experts"]["runs"][str(seed)]["top_k"]
            [fraction_name]["positives_captured"]
            - validation["models"]["direct_joint_mlp"]["runs"][str(seed)]["top_k"]
            [fraction_name]["positives_captured"]
            for seed in SEEDS
        ]
    return {
        "rows": validation["rows"],
        "positives": validation["positives"],
        "models": model_rows,
        "curves": curves,
        "pair_differences": pair_differences,
        "mean_ap": {
            model_name: validation["models"][model_name]["aggregate"]["average_precision"]["mean"]
            for model_name in DIAGNOSTIC_CURVE_MODELS
        },
    }


def _plot_topk_capture(payload: dict) -> bytes:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    figure, axes = plt.subplots(1, 2, figsize=(16, 7.3))
    figure.suptitle("Validation conversion capture among top-ranked impressions",
                    x=0.055, ha="left", fontsize=18, fontweight="bold", color="#17232D")
    figure.text(0.055, 0.89,
                f"Fixed logged validation set · {payload['rows']:,} impressions · "
                f"{payload['positives']:,} joint positives",
                fontsize=11, color="#40515F")
    for axis, fraction_name in zip(axes, TOP_K_FRACTIONS):
        fraction = TOP_K_FRACTIONS[fraction_name]
        title = f"Top {fraction:.0%} (K = {math.ceil(fraction * payload['rows']):,})"
        for position, row in enumerate(payload["models"]):
            capture = row["captures"][fraction_name]
            color = COLORS[row["model"]]
            for offset, seed_capture in zip((-0.18, 0, 0.18), capture["seeds"]):
                axis.scatter(seed_capture * 100, position + offset, color=color,
                             s=32, alpha=0.63, zorder=3)
            axis.errorbar(capture["mean"] * 100, position,
                          xerr=capture["sample_sd"] * 100, color=color, marker="D",
                          markersize=7, markeredgecolor="white", markeredgewidth=0.8,
                          capsize=5, linewidth=2.3, zorder=4)
        axis.set_title(title, loc="left", fontsize=13, pad=12)
        axis.set_xlabel("Share of validation conversions captured (%) · zoomed axis")
        axis.set_yticks(range(len(CONTROL_MODELS)),
                        [LABELS[model_name] for model_name in CONTROL_MODELS])
        axis.invert_yaxis()
        axis.grid(axis="x", color="#DEE5E9", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        values = [seed * 100 for row in payload["models"]
                  for seed in row["captures"][fraction_name]["seeds"]]
        spread = max(values) - min(values)
        axis.set_xlim(min(values) - max(spread * 0.12, 0.1),
                      max(values) + max(spread * 0.12, 0.1))
    axes[1].tick_params(axis="y", labelleft=False)
    top_one = payload["pair_differences"]["1_percent"]
    top_five = payload["pair_differences"]["5_percent"]
    figure.text(0.055, 0.115,
                f"MMoE − direct positives captured, seeds 42/43/44: "
                f"top 1% {top_one} · top 5% {top_five}",
                fontsize=10, color="#17232D")
    figure.text(0.055, 0.052,
                "K = ceil(fraction × rows); random selection expects 1% / 5% capture. "
                "Circles = seeds, diamonds = means, whiskers = ±1 seed SD "
                "(not confidence intervals).\n"
                "Horizontal axes are zoomed; only logged validation impressions are ranked.",
                fontsize=9, color="#40515F", linespacing=1.5)
    figure.subplots_adjust(left=0.27, right=0.97, top=0.82, bottom=0.23, wspace=0.16)
    return _save_png(figure)


def _plot_pr_calibration(payload: dict) -> bytes:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(15, 6.8))
    figure.suptitle("Validation ranking and probability diagnostics",
                    x=0.075, ha="left", fontsize=18, fontweight="bold", color="#17232D")
    figure.text(0.075, 0.885,
                f"MMoE vs direct joint MLP · same {payload['rows']:,} "
                "logged impressions · 3 training seeds",
                fontsize=11, color="#40515F")
    for model_name in DIAGNOSTIC_CURVE_MODELS:
        color = COLORS[model_name]
        for seed in SEEDS:
            curve = payload["curves"][f"{model_name}_seed_{seed}"]
            pr_points = curve["pr"]
            axes[0].plot([point[0] for point in pr_points],
                         [point[1] for point in pr_points], color=color,
                         linewidth=1.15, alpha=0.42)
            deciles = curve["calibration"]
            axes[1].plot([entry["mean_predicted"] for entry in deciles],
                         [entry["observed_rate"] for entry in deciles],
                         color=color, linewidth=1.1, alpha=0.36, marker="o", markersize=3)
        exact_ap_label = (
            f"{LABELS[model_name]} · exact mean AP {payload['mean_ap'][model_name]:.4f}"
        )
        axes[0].plot([], [], color=color, linewidth=2.5, label=exact_ap_label)
        mean_x = [fmean(payload["curves"][f"{model_name}_seed_{seed}"]["calibration"][bin_index]
                        ["mean_predicted"] for seed in SEEDS) for bin_index in range(10)]
        mean_y = [fmean(payload["curves"][f"{model_name}_seed_{seed}"]["calibration"][bin_index]
                        ["observed_rate"] for seed in SEEDS) for bin_index in range(10)]
        axes[1].plot(mean_x, mean_y, color=color, linewidth=2.1, marker="D",
                     markersize=4, label=LABELS[model_name])
    axes[0].axhline(payload["positives"] / payload["rows"],
                    color="#798894", linestyle="--", linewidth=1, label="Validation prevalence")
    axes[0].set_xlim(0, 0.40)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Precision–recall · early recall detail", loc="left", fontsize=13, pad=12)
    axes[0].set_xlabel("Recall (0–0.40 shown)")
    axes[0].set_ylabel("Precision")
    axes[0].legend(loc="upper right", fontsize=8, frameon=False)
    axes[0].grid(color="#DEE5E9", linewidth=0.8)
    axes[0].set_axisbelow(True)
    axes[0].spines[["top", "right"]].set_visible(False)
    calibration_values = [entry[key]
                          for curve in payload["curves"].values()
                          for entry in curve["calibration"]
                          for key in ("mean_predicted", "observed_rate")]
    limit = max(calibration_values) * 1.1
    axes[1].plot([0, limit], [0, limit], color="#798894",
                 linestyle="--", linewidth=1, label="Perfect calibration")
    axes[1].set_xlim(0, limit)
    axes[1].set_ylim(0, limit)
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].set_title("Calibration · equal-count deciles", loc="left", fontsize=13, pad=12)
    axes[1].set_xlabel("Mean predicted joint probability")
    axes[1].set_ylabel("Observed joint conversion rate")
    axes[1].legend(loc="upper left", fontsize=8, frameon=False)
    axes[1].grid(color="#DEE5E9", linewidth=0.8)
    axes[1].set_axisbelow(True)
    axes[1].spines[["top", "right"]].set_visible(False)
    figure.text(0.075, 0.055,
                "PR display curves are downsampled; legend AP uses every threshold. "
                "Calibration bins contain equal row counts, unlike the archived equal-width ECE.\n"
                "Seed traces are translucent; calibration diamonds are seed means. "
                "Test rows are not shown.",
                fontsize=9, color="#40515F", linespacing=1.5)
    figure.subplots_adjust(left=0.075, right=0.97, top=0.82, bottom=0.21, wspace=0.24)
    return _save_png(figure)


@app.function(image=plot_image, cpu=1, memory=1024, timeout=180)
def render_diagnostics(payload: dict) -> tuple[bytes, bytes]:
    """Render saved-prediction diagnostics on Modal."""
    import matplotlib

    matplotlib.use("Agg")
    return _plot_topk_capture(payload), _plot_pr_calibration(payload)


@app.local_entrypoint()
def diagnostic_plots() -> None:
    """Plot validated archived diagnostics without retraining a model."""
    diagnosis_path = RESULTS / "spike_3m_diagnostics.json"
    diagnosis = json.loads(diagnosis_path.read_text())
    status = json.loads((RESULTS / "spike_3m_status.json").read_text())
    run_directory = RESULTS / "spike_3m" / status["config_sha256"][:16]
    manifest_path = run_directory / "manifest.json"
    index_path = run_directory / "index.json"
    summary_path = run_directory / "summary.json"
    evaluation_path = run_directory / "evaluation_rows.tsv.gz"
    hashes = {
        "analysis_code": hashlib.sha256((ROOT / "diagnose_spike.py").read_bytes()).hexdigest(),
        "manifest": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "summary": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        "index": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        "evaluation_context": hashlib.sha256(evaluation_path.read_bytes()).hexdigest(),
    }
    payload = extract_diagnostic_plot_payload(
        diagnosis, status, json.loads(manifest_path.read_text()),
        json.loads(index_path.read_text()), hashes,
    )
    capture_png, curves_png = render_diagnostics.remote(payload)
    for filename, png_bytes in (
        ("validation_topk_capture.png", capture_png),
        ("validation_pr_calibration.png", curves_png),
    ):
        if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Modal returned invalid diagnostic PNG: {filename}")
        output_path = RESULTS / filename
        output_path.write_bytes(png_bytes)
        print(f"Wrote {output_path} ({len(png_bytes):,} bytes)")
