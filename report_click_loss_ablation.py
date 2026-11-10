"""Verify and visualize the fixed-data click-loss ablation from saved runs."""

# pylint: disable=import-error

import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean, stdev

import modal

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEEDS = (42, 43, 44)
TOP_K_FRACTIONS = {"1_percent": 0.01, "5_percent": 0.05}
ABLATION_WEIGHTS = ("0", "0.25", "1")
ABLATION_RUN = RESULTS / "click_loss_ablation" / "623d89b5ff1c47d1"
ABLATION_SUMMARY_SHA256 = "33f7e36a9af59d40087622db2d9559f4f8c0e175d734c57435020a82aba709ed"

plot_image = modal.Image.debian_slim(python_version="3.11").uv_pip_install(
    "matplotlib==3.11.2"
)
app = modal.App("ad-ranking-click-ablation-plots")


def _save_png(figure) -> bytes:
    import matplotlib.pyplot as plt

    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=160, facecolor="white")
    plt.close(figure)
    return output.getvalue()


def _file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _require_ablation(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_ablation_rows(run_directory: Path, manifest: dict, reference: dict) -> list:
    from diagnose_spike import load_context, verify_hash

    reference_path = RESULTS / "spike_3m" / "16367838e41322d7" / "evaluation_rows.tsv.gz"
    verify_hash(reference_path, reference["evaluation_rows_tsv_gzip_sha256"])
    rows = load_context(
        reference_path, manifest["config"]["validation_rows"],
        reference["config"]["splits"]["validation"]["joint_positive"],
    )
    context_path = run_directory / "validation_rows.tsv.gz"
    verify_hash(context_path, manifest["validation_rows_sha256"])
    feature_fields = ("timestamp", "click", *(f"cat{index}" for index in range(1, 10)))
    with gzip.open(context_path, "rt", encoding="utf-8", newline="") as source, \
            gzip.open(reference_path, "rt", encoding="utf-8", newline="") as archived_source:
        reader = csv.DictReader(source, delimiter="\t")
        archived_rows = (
            record for record in csv.DictReader(archived_source, delimiter="\t")
            if record["split"] == "validation"
        )
        _require_ablation(
            reader.fieldnames is not None
            and {"row_index", "joint", "campaign", *feature_fields}.issubset(reader.fieldnames),
            "Ablation validation context fields differ",
        )
        click_positives = 0
        for reference_row in rows:
            record = next(reader, None)
            archived_record = next(archived_rows, None)
            _require_ablation(record is not None, "Ablation validation context is short")
            _require_ablation(archived_record is not None, "Archived validation context is short")
            click = int(record["click"])
            _require_ablation(
                int(record["row_index"]) == reference_row.row_index
                and int(record["joint"]) == reference_row.label
                and record["campaign"] == reference_row.campaign
                and all(record[field] == archived_record[field] for field in feature_fields)
                and click in (0, 1) and reference_row.label <= click,
                "Ablation validation rows or labels differ from archived reference",
            )
            click_positives += click
        _require_ablation(next(reader, None) is None, "Ablation validation context has extra rows")
    _require_ablation(
        click_positives == reference["config"]["splits"]["validation"]["click_positive"],
        "Ablation click label count differs from archived reference",
    )
    return rows


def _validate_ablation_run(
    run_directory: Path, run_key: str, artifacts: dict, manifest: dict, rows: list,
) -> dict:
    from diagnose_spike import selected_indices, verify_hash

    for artifact_name in ("metrics", "predictions"):
        artifact = artifacts[artifact_name]
        artifact_path = run_directory / artifact["path"]
        _require_ablation(
            artifact_path.parent == run_directory, "Ablation artifact path escapes its run",
        )
        verify_hash(artifact_path, artifact["sha256"])
    metrics = json.loads((run_directory / artifacts["metrics"]["path"]).read_text())
    weight_token, seed_token = run_key.removeprefix("click_weight_").split("_seed_")
    weight = weight_token.replace("p", ".")
    _require_ablation(
        metrics["config_sha256"] == manifest["config_sha256"]
        and metrics["seed"] == int(seed_token)
        and metrics["click_weight"] == float(weight)
        and metrics["validation_rows"] == len(rows)
        and metrics["training_rows"] == manifest["config"]["training_rows"]
        and "test_joint" not in metrics and "test_click" not in metrics,
        "Ablation run identity or validation-only scope differs",
    )
    scores = []
    with gzip.open(run_directory / artifacts["predictions"]["path"],
                   "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        _require_ablation(
            reader.fieldnames == ["split", "row_index", "joint_probability",
                                  "click_probability"],
            "Ablation prediction fields differ",
        )
        for row_index, record in enumerate(reader):
            joint_probability = float(record["joint_probability"])
            click_probability = float(record["click_probability"])
            _require_ablation(
                record["split"] == "validation" and int(record["row_index"]) == row_index
                and all(math.isfinite(score) and 0 <= score <= 1
                        for score in (joint_probability, click_probability)),
                "Ablation prediction row, split, or score differs",
            )
            scores.append(joint_probability)
    _require_ablation(len(scores) == len(rows), "Ablation prediction count differs")
    for budget, fraction in TOP_K_FRACTIONS.items():
        top_k = metrics["top_k"][budget]
        selected = selected_indices(rows, scores, fraction)
        captured = sum(rows[row_index].label for row_index in selected)
        _require_ablation(
            top_k["k"] == math.ceil(fraction * len(rows))
            and top_k["positives_captured"] == captured
            and math.isclose(top_k["recall"], captured / sum(row.label for row in rows),
                             abs_tol=1e-12),
            "Ablation top-K capture differs from saved predictions",
        )
    if weight == "1":
        reproduction = metrics["reference_reproduction"]
        _require_ablation(
            reproduction["maximum_absolute_joint_difference"] == 0
            and reproduction["maximum_absolute_click_difference"] == 0
            and reproduction["first_tolerance_exceeding_validation_row_index"] is None
            and reproduction["new_best_epoch"] == reproduction["archived_best_epoch"]
            and all(epoch["new_validation_joint_bce"]
                    == epoch["archived_validation_joint_bce"]
                    for epoch in reproduction["per_epoch_joint_validation_bce"]),
            "Ablation unit-weight reproduction differs from reference",
        )
    return metrics


def extract_click_loss_ablation_payload(run_directory: Path = ABLATION_RUN) -> dict:
    """Verify saved validation artifacts and build a paired, reproducible report."""
    manifest_path = run_directory / "manifest.json"
    index_path = run_directory / "index.json"
    summary_path = run_directory / "summary.json"
    manifest = json.loads(manifest_path.read_text())
    index = json.loads(index_path.read_text())
    summary = json.loads(summary_path.read_text())
    status_path = RESULTS / "click_loss_ablation_status.json"
    status = json.loads(status_path.read_text())
    config = manifest["config"]
    reference_directory = RESULTS / "spike_3m" / "16367838e41322d7"
    reference_manifest_path = reference_directory / "manifest.json"
    reference_summary_path = reference_directory / "summary.json"
    reference_manifest = json.loads(reference_manifest_path.read_text())
    reference_summary = json.loads(reference_summary_path.read_text())
    diagnostics = json.loads((RESULTS / "spike_3m_diagnostics.json").read_text())
    expected_runs = {
        f"click_weight_{weight.replace('.', 'p')}_seed_{seed}"
        for weight in ABLATION_WEIGHTS for seed in SEEDS
    }
    computed_config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    _require_ablation(
        index["status"] == status["status"] == "complete"
        and set(index["completed"]) == set(status["completed_runs"]) == expected_runs
        and set(summary["variants"]) == set(ABLATION_WEIGHTS)
        and computed_config_sha256 == manifest["config_sha256"]
        == index["config_sha256"] == status["config_sha256"]
        and run_directory.name == computed_config_sha256[:16]
        and _file_sha256(summary_path) == status["summary_sha256"]
        == ABLATION_SUMMARY_SHA256,
        "Ablation archive is incomplete or changed",
    )
    reference_config = reference_manifest["config"]
    for field in ("source_gzip_sha256", "source_revision", "features",
                  "split_boundaries_seconds", "original_evaluation_rows_sha256",
                  "original_sample_gzip_sha256", "additional_train_gzip_sha256",
                  "hyperparameters"):
        _require_ablation(config[field] == reference_config[field],
                          f"Ablation {field} differs from archived reference")
    _require_ablation(
        config["reference_config_sha256"] == reference_manifest["config_sha256"]
        and config["reference_manifest_sha256"] == _file_sha256(reference_manifest_path)
        and config["checkpoint_selection"] == reference_config["checkpoint_selection"]
        and config["training_rows"] == reference_config["splits"]["train"]["rows"]
        and config["validation_rows"] == reference_config["splits"]["validation"]["rows"]
        and config["validation_only"] is True
        and set(config["weights"]) == set(ABLATION_WEIGHTS)
        and tuple(config["seeds"]) == SEEDS
        and diagnostics["provenance"]["summary_sha256"]
        == _file_sha256(reference_summary_path),
        "Ablation reference identity or evaluation scope differs",
    )
    rows = _validate_ablation_rows(run_directory, manifest, reference_manifest)
    runs = {
        run_key: _validate_ablation_run(run_directory, run_key, artifacts, manifest, rows)
        for run_key, artifacts in index["completed"].items()
    }
    direct = reference_summary["models"]["direct_joint_mlp"]["runs"]
    direct_diagnosis = diagnostics["validation"]["models"]["direct_joint_mlp"]["runs"]
    report = {
        "scope": {
            "evaluation": "fixed validation logged impressions only",
            "selection": "exploratory: validation selects checkpoints and click weight",
            "lambda_zero": "click and conditional heads have no click-label identification",
            "top_k": "descriptive across three seeds; no confidence interval or online lift",
            "failed_probe": (
                "initial unit-weight Modal probe raised ValueError in strict reproduction; "
                "cause unresolved; no run saved"
            ),
            "unit_reproduction": (
                "all three accepted unit-weight seeds exactly match archived validation "
                "predictions and per-epoch joint BCE"
            ),
        },
        "provenance": {
            "run_config_sha256": computed_config_sha256,
            "manifest_sha256": _file_sha256(manifest_path),
            "index_sha256": _file_sha256(index_path),
            "summary_sha256": _file_sha256(summary_path),
            "status_sha256": _file_sha256(status_path),
            "validation_rows_sha256": manifest["validation_rows_sha256"],
            "reference_config_sha256": reference_manifest["config_sha256"],
            "source_gzip_sha256": config["source_gzip_sha256"],
            "failed_probe_app": "ap-gKvVBw6YdnyOg1casvr7M5",
        },
        "validation": {
            "rows": len(rows),
            "joint_positives": sum(row.label for row in rows),
            "k": {budget: math.ceil(fraction * len(rows))
                  for budget, fraction in TOP_K_FRACTIONS.items()},
        },
        "direct_joint_reference": {
            "average_precision": [direct[str(seed)]["validation_joint"]["average_precision"]
                                  for seed in SEEDS],
            "log_loss": [direct[str(seed)]["validation_joint"]["log_loss"]
                         for seed in SEEDS],
            "captured": {budget: [direct_diagnosis[str(seed)]["top_k"][budget]
                                  ["positives_captured"] for seed in SEEDS]
                         for budget in TOP_K_FRACTIONS},
        },
        "weights": {},
    }
    for weight in ABLATION_WEIGHTS:
        variant = summary["variants"][weight]
        run_values = [runs[f"click_weight_{weight.replace('.', 'p')}_seed_{seed}"]
                      for seed in SEEDS]
        _require_ablation(set(variant["runs"]) == {str(seed) for seed in SEEDS},
                          "Ablation summary seed set differs")
        task_metrics = {}
        for task in ("validation_click", "validation_joint"):
            task_metrics[task] = {}
            for metric_name in ("average_precision", "log_loss", "brier_score",
                                "ece_10_bins"):
                values = [run[task][metric_name] for run in run_values]
                stored = variant["aggregate"][task][metric_name]
                _require_ablation(
                    all(math.isclose(value, variant["runs"][str(seed)][task][metric_name],
                                     abs_tol=1e-12) for seed, value in zip(SEEDS, values))
                    and math.isclose(fmean(values), stored["mean"], abs_tol=1e-12)
                    and math.isclose(stdev(values), stored["sample_sd"], abs_tol=1e-12),
                    "Ablation metric summary differs from saved runs",
                )
                task_metrics[task][metric_name] = {
                    "mean": stored["mean"], "sample_sd": stored["sample_sd"],
                    "seeds": values,
                }
        top_k = {}
        for budget in TOP_K_FRACTIONS:
            captures = [run["top_k"][budget]["positives_captured"] for run in run_values]
            _require_ablation(
                all(capture == variant["runs"][str(seed)]["top_k"][budget]
                    ["positives_captured"] for seed, capture in zip(SEEDS, captures)),
                "Ablation top-K summary differs from saved runs",
            )
            top_k[budget] = {"captured": captures, "mean": fmean(captures),
                             "sample_sd": stdev(captures)}
        unit = [runs[f"click_weight_1_seed_{seed}"] for seed in SEEDS]
        report["weights"][weight] = {
            **task_metrics,
            "top_k": top_k,
            "best_epoch": [run["best_epoch"] for run in run_values],
            "training_curves": [[{"epoch": epoch["epoch"],
                                  "click_bce": epoch["train_click_bce"],
                                  "joint_bce": epoch["train_joint_bce"]}
                                 for epoch in run["epoch_history"]]
                                for run in run_values],
            "paired_vs_unit": {
                "average_precision": [run["validation_joint"]["average_precision"]
                                      - old["validation_joint"]["average_precision"]
                                      for run, old in zip(run_values, unit)],
                "log_loss": [run["validation_joint"]["log_loss"]
                             - old["validation_joint"]["log_loss"]
                             for run, old in zip(run_values, unit)],
                "captured": {budget: [new["top_k"][budget]["positives_captured"]
                                      - old["top_k"][budget]["positives_captured"]
                                      for new, old in zip(run_values, unit)]
                             for budget in TOP_K_FRACTIONS},
            },
            "paired_vs_direct": {
                "average_precision": [run["validation_joint"]["average_precision"]
                                      - old for run, old in zip(
                                          run_values,
                                          report["direct_joint_reference"]["average_precision"],
                                      )],
                "log_loss": [run["validation_joint"]["log_loss"] - old
                             for run, old in zip(
                                 run_values, report["direct_joint_reference"]["log_loss"],
                             )],
                "captured": {budget: [new - old for new, old in zip(
                    top_k[budget]["captured"],
                    report["direct_joint_reference"]["captured"][budget],
                )] for budget in TOP_K_FRACTIONS},
            },
        }
    return report


def _plot_click_loss_outcomes(payload: dict) -> bytes:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 2, figsize=(15, 13))
    figure.suptitle("Click-loss weight: validation ranking and probability quality",
                    x=0.07, ha="left", fontsize=18, fontweight="bold", color="#17232D")
    figure.text(0.07, 0.93,
                "Same 3M training rows and 150,001 validation impressions · "
                "MMoE · seeds 42/43/44",
                fontsize=11, color="#40515F")
    panels = (
        ("average_precision", "Joint average precision ↑", "validation_joint", None),
        ("log_loss", "Joint LogLoss ↓", "validation_joint", None),
        ("average_precision", "Click average precision ↑", "validation_click", None),
        ("log_loss", "Click LogLoss ↓", "validation_click", None),
        ("1_percent", "Joint positives captured · top 1% ↑", "top_k", "captured"),
        ("5_percent", "Joint positives captured · top 5% ↑", "top_k", "captured"),
    )
    for axis, (metric, title, group, field) in zip(axes.flat, panels):
        for seed_position, seed in enumerate(SEEDS):
            values = [payload["weights"][weight][group][metric][field or "seeds"][seed_position]
                      for weight in ABLATION_WEIGHTS]
            axis.plot(range(3), values, marker="o", linewidth=1.4,
                      color=("#0072B2", "#D55E00", "#009E73")[seed_position],
                      label=f"Seed {seed}" if metric == "average_precision" else None)
        means = [payload["weights"][weight][group][metric]["mean"]
                 for weight in ABLATION_WEIGHTS]
        sample_sds = [payload["weights"][weight][group][metric]["sample_sd"]
                      for weight in ABLATION_WEIGHTS]
        axis.errorbar(range(3), means, yerr=sample_sds, marker="D", markersize=7,
                      linewidth=2.2, capsize=3, color="#17232D",
                      label="Mean ± sample SD" if group == "validation_joint"
                      and metric == "average_precision" else None)
        if group != "validation_click":
            direct = payload["direct_joint_reference"]
            direct_values = direct["captured"][metric] if group == "top_k" else direct[metric]
            axis.axhline(fmean(direct_values), color="#7D8790", linestyle="--",
                         linewidth=1.2,
                         label="Direct joint mean" if group == "validation_joint"
                         and metric == "average_precision" else None)
        axis.set_title(title, loc="left", fontsize=12, pad=10)
        axis.set_xticks(range(3), ABLATION_WEIGHTS)
        axis.set_xlabel("Click BCE weight λ")
        axis.grid(axis="y", color="#DEE5E9", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(axis="y", labelsize=9)
    axes[0, 0].legend(loc="best", frameon=False, fontsize=8)
    figure.text(0.07, 0.025,
                "Mean diamonds show sample SD; dashed line = direct-joint mean. "
                "λ=0 click head is diagnostic. Y-axes are zoomed. Top-K signs vary "
                "by seed. Validation selects checkpoints and λ; no online lift.",
                fontsize=9, color="#40515F")
    figure.subplots_adjust(left=0.09, right=0.97, top=0.89, bottom=0.09,
                           wspace=0.24, hspace=0.47)
    return _save_png(figure)


def _plot_click_loss_curves(payload: dict) -> bytes:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(15, 6.7))
    figure.suptitle("Task losses during the click-weight ablation", x=0.07, ha="left",
                    fontsize=18, fontweight="bold", color="#17232D")
    figure.text(0.07, 0.88,
                "Training BCE before weighting · three seeds per λ · checkpoint "
                "selected by validation joint BCE",
                fontsize=11, color="#40515F")
    for weight, color in zip(ABLATION_WEIGHTS, ("#D55E00", "#0072B2", "#009E73")):
        for seed_position, history in enumerate(payload["weights"][weight]["training_curves"]):
            for axis, metric in zip(axes, ("click_bce", "joint_bce")):
                axis.plot([epoch["epoch"] for epoch in history],
                          [epoch[metric] for epoch in history], color=color,
                          linewidth=1.7, alpha=0.65,
                          label=f"λ={weight}" if seed_position == 0 else None)
    for axis, title in zip(axes, ("Click BCE", "Joint BCE")):
        axis.set_title(title, loc="left", fontsize=13, pad=12)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Mean training BCE")
        axis.set_xlim(1, 12)
        axis.grid(color="#DEE5E9", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    figure.text(0.07, 0.065,
                "λ=0 has no direct click-label supervision, so its click-head "
                "curve is diagnostic only. "
                "Traces are separate seeds; later epochs are absent when early stopping fired.",
                fontsize=9, color="#40515F")
    figure.subplots_adjust(left=0.08, right=0.97, top=0.8, bottom=0.2, wspace=0.25)
    return _save_png(figure)


@app.function(image=plot_image, cpu=1, memory=1024, timeout=180)
def render_click_loss_ablation(payload: dict) -> tuple[bytes, bytes]:
    """Render archived click-loss comparisons without retraining."""
    import matplotlib

    matplotlib.use("Agg")
    return _plot_click_loss_outcomes(payload), _plot_click_loss_curves(payload)


@app.local_entrypoint()
def click_loss_ablation_plots() -> None:
    """Validate the complete ablation archive, then save its report and plots."""
    payload = extract_click_loss_ablation_payload()
    outcomes_png, curves_png = render_click_loss_ablation.remote(payload)
    for filename, png_bytes in (
        ("validation_click_loss_ablation.png", outcomes_png),
        ("validation_click_loss_ablation_losses.png", curves_png),
    ):
        if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Modal returned invalid ablation PNG: {filename}")
        output_path = RESULTS / filename
        output_path.write_bytes(png_bytes)
        print(f"Wrote {output_path} ({len(png_bytes):,} bytes)")
    report_path = RESULTS / "click_loss_ablation_comparison.json"
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {report_path}")
