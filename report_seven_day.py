"""Verify and plot the fixed seven-day event-time ranking experiment."""

import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean

import modal

from report_holdout import (
    _binary_metrics, _check_metric_group, _file_sha256, _require, _verified_artifact,
)
from seven_day_train import ARMS, HORIZON_SECONDS, LARGE_SEEDS, RUN_KEYS, WINDOWS

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATA_MANIFEST_PATH = RESULTS / "seven_day_data_manifest.json"
STATUS_PATH = RESULTS / "seven_day_experiment_status.json"
ARCHIVE_ROOT = Path("/data/seven_day_experiment")
TOP_K_FRACTIONS = {"1_percent": 0.01, "5_percent": 0.05}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
INVALIDATED_PROBES = (
    "914653a9313b325d56327aba1596b3577703c66355ccc19c79da902ff767414f",
    "6d2d8f113915fc5a668c227495927cab3d7951f90f2c6e98fe1105a8e3a54ad7",
)

app = modal.App("ad-multitask-ranking-seven-day-report")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("matplotlib==3.11.2")
    .add_local_python_source(
        "report_holdout", "seven_day_train", "diagnose_spike", "train",
        "click_loss_ablation", "spike",
    )
)


def _read_test_labels(test_path: Path, data_manifest: dict) -> tuple[list[int], list[int]]:
    selection = data_manifest["test_selection"]
    _require(test_path.is_file() and _file_sha256(test_path) == selection["gzip_sha256"],
             "Fresh test source bytes differ from data manifest")
    clicks = []
    joints = []
    last_timestamp = -1
    with gzip.open(test_path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        _require(reader.fieldnames == selection["schema"], "Fresh test schema differs")
        for record in reader:
            timestamp = int(record["timestamp"])
            click = int(record["click"])
            conversion = int(record["conversion"])
            conversion_timestamp = int(record["conversion_timestamp"])
            _require(WINDOWS["test"][0] <= timestamp < WINDOWS["test"][1]
                     and timestamp >= last_timestamp
                     and click in (0, 1) and conversion in (0, 1),
                     "Fresh test timestamp or label differs")
            _require(conversion == 0 or conversion_timestamp >= timestamp,
                     "Fresh test conversion predates impression")
            last_timestamp = timestamp
            clicks.append(click)
            joints.append(int(click == 1 and conversion == 1
                              and 0 <= conversion_timestamp - timestamp <= HORIZON_SECONDS))
    _require(len(clicks) == selection["rows"]
             and sum(clicks) == selection["click_positive_rows"]
             and sum(joints) == selection["joint7_positive_rows"]
             and 0 < sum(joints) < len(joints),
             "Fresh test row or label counts differ")
    return clicks, joints


def _validate_run(run_directory: Path, key: str, artifacts: dict,
                  config_sha256: str, labels: tuple[list[int], list[int]]) -> dict:
    from click_loss_ablation import top_k_capture

    click_labels, joint_labels = labels
    metric_path = _verified_artifact(run_directory, artifacts["metrics"])
    prediction_path = _verified_artifact(run_directory, artifacts["predictions"])
    _verified_artifact(run_directory, artifacts["checkpoint"])
    metrics = json.loads(metric_path.read_text(encoding="utf-8"))
    arm, seed_text = key.rsplit("_seed_", 1)
    _require((metrics["arm"], metrics["seed"], metrics["config_sha256"])
             == (arm, int(seed_text), config_sha256), "Run identity differs")
    selected_epoch = metrics["selected_epoch"]
    _require(1 <= selected_epoch <= metrics["epochs_ran"]
             and any(row["epoch"] == selected_epoch
                     and math.isclose(row["validation_joint_log_loss"],
                                      metrics["validation_joint"]["log_loss"], abs_tol=1e-6)
                     for row in metrics["history"]), "Validation checkpoint differs")
    joint_scores = []
    click_scores = []
    with gzip.open(prediction_path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        _require(reader.fieldnames == ["row_index", "click_label", "joint7_label",
                                        "click_probability", "joint_probability"],
                 "Prediction schema differs")
        for row_index, record in enumerate(reader):
            _require(row_index < len(joint_labels)
                     and int(record["row_index"]) == row_index
                     and int(record["click_label"]) == click_labels[row_index]
                     and int(record["joint7_label"]) == joint_labels[row_index],
                     "Prediction order or embedded labels differ")
            joint_probability = float(record["joint_probability"])
            _require(math.isfinite(joint_probability) and 0 <= joint_probability <= 1,
                     "Joint probability is outside [0, 1]")
            joint_scores.append(joint_probability)
            if arm == "direct_joint_mlp":
                _require(record["click_probability"] == "",
                         "Direct joint has a click probability")
            else:
                click_probability = float(record["click_probability"])
                _require(math.isfinite(click_probability) and 0 <= click_probability <= 1,
                         "Click probability is outside [0, 1]")
                click_scores.append(click_probability)
    _require(len(joint_scores) == len(joint_labels), "Prediction row count differs")
    joint_metrics = _binary_metrics(joint_labels, joint_scores)
    _check_metric_group(metrics["test_joint"], joint_metrics, "Joint")
    click_metrics = None
    if arm == "direct_joint_mlp":
        _require(metrics["test_click"] is None, "Direct joint click metrics differ")
    else:
        click_metrics = _binary_metrics(click_labels, click_scores)
        _check_metric_group(metrics["test_click"], click_metrics, "Click")
    top_k = {}
    for name, fraction in TOP_K_FRACTIONS.items():
        recalculated = top_k_capture(joint_labels, joint_scores, fraction)
        saved = metrics["test_top_k"][name]
        _require(set(saved) == set(recalculated)
                 and all(math.isclose(saved[field], result, rel_tol=1e-9, abs_tol=1e-9)
                         for field, result in recalculated.items()),
                 f"{name} capture differs from predictions")
        top_k[name] = recalculated
    return {"joint": joint_metrics, "click": click_metrics, "top_k": top_k}


def extract_seven_day_payload(run_directory: Path, test_path: Path,
                              data_manifest_text: str, expected_config_sha256: str) -> dict:
    """Independently recompute a complete archive against the fresh source labels."""
    from seven_day_train import summarize_complete_runs

    data_manifest = json.loads(data_manifest_text)
    manifest_path = run_directory / "manifest.json"
    index_path = run_directory / "index.json"
    archive_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index = json.loads(index_path.read_text(encoding="utf-8"))
    config = archive_manifest["config"]
    config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    _require(config_sha256 == expected_config_sha256
             and archive_manifest["config_sha256"] == config_sha256
             and index["config_sha256"] == config_sha256
             and run_directory.name == config_sha256[:16]
             and index["status"] == "complete"
             and set(index["completed"]) == RUN_KEYS
             and config["arms"] == list(ARMS)
             and config["seeds"] == list(LARGE_SEEDS),
             "Seven-day archive is incomplete or changed")
    data_manifest_hash = hashlib.sha256(data_manifest_text.encode("utf-8")).hexdigest()
    selection = data_manifest["test_selection"]
    _require(config["data_manifest_sha256"] == data_manifest_hash
             and config["test_sha256"] == selection["gzip_sha256"]
             and config["sample_sha256"] == data_manifest["original_sample_gzip_sha256"]
             and config["windows_seconds_half_open"] == data_manifest["windows_seconds_half_open"]
             and config["label"] == data_manifest["label"]
             and data_manifest["label_horizon_seconds_inclusive"] == HORIZON_SECONDS,
             "Seven-day data lineage or label differs")
    labels = _read_test_labels(test_path, data_manifest)
    runs = {
        key: _validate_run(run_directory, key, index["completed"][key], config_sha256,
                           labels)
        for key in sorted(RUN_KEYS)
    }
    summary_path = _verified_artifact(run_directory, index["summary"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_summary = summarize_complete_runs(run_directory, index["completed"])
    expected_summary["config_sha256"] = config_sha256
    _require(summary == expected_summary, "Archived summary differs from verified runs")
    variants = {}
    for arm in ARMS:
        arm_runs = [runs[f"{arm}_seed_{seed}"] for seed in LARGE_SEEDS]
        variants[arm] = {
            "joint_average_precision": [run["joint"]["average_precision"]
                                        for run in arm_runs],
            "joint_log_loss": [run["joint"]["log_loss"] for run in arm_runs],
            "joint_brier_score": [run["joint"]["brier_score"] for run in arm_runs],
            "joint_ece_10_bins": [run["joint"]["ece_10_bins"] for run in arm_runs],
            "top_1_percent_captured": [run["top_k"]["1_percent"]["positives_captured"]
                                       for run in arm_runs],
            "top_5_percent_captured": [run["top_k"]["5_percent"]["positives_captured"]
                                       for run in arm_runs],
            "click_average_precision": ([run["click"]["average_precision"]
                                          for run in arm_runs] if arm != "direct_joint_mlp"
                                         else None),
            "click_log_loss": ([run["click"]["log_loss"] for run in arm_runs]
                               if arm != "direct_joint_mlp" else None),
        }
        _require(math.isclose(fmean(variants[arm]["joint_average_precision"]),
                              summary["models"][arm]["mean_test_joint_average_precision"],
                              abs_tol=1e-12)
                 and math.isclose(fmean(variants[arm]["joint_log_loss"]),
                                  summary["models"][arm]["mean_test_joint_log_loss"],
                                  abs_tol=1e-12),
                 "Summary differs from independently recomputed metrics")
    candidate = variants["mmoe_3_experts"]
    controls = ("shared_bottom", "direct_joint_mlp")
    pairwise = {
        arm: {
            "mean_joint_ap_delta": fmean(candidate["joint_average_precision"])
                                   - fmean(variants[arm]["joint_average_precision"]),
            "mean_joint_log_loss_delta": fmean(candidate["joint_log_loss"])
                                         - fmean(variants[arm]["joint_log_loss"]),
            "joint_ap_higher": (fmean(candidate["joint_average_precision"])
                                > fmean(variants[arm]["joint_average_precision"])),
            "joint_log_loss_no_worse": (fmean(candidate["joint_log_loss"])
                                        <= fmean(variants[arm]["joint_log_loss"])),
        }
        for arm in controls
    }
    criterion_met = all(result["joint_ap_higher"] and result["joint_log_loss_no_worse"]
                        for result in pairwise.values())
    _require(criterion_met == summary["criterion_met"],
             "Locked criterion differs from archived summary")
    paired = {
        arm: {
            metric: [new - old for new, old in zip(candidate[metric], variants[arm][metric])]
            for metric in ("joint_average_precision", "joint_log_loss",
                           "top_1_percent_captured", "top_5_percent_captured")
        }
        for arm in ARMS if arm != "mmoe_3_experts"
    }
    return {
        "scope": "fresh source-ordinal-disjoint logged impressions; descriptive offline comparison",
        "label": data_manifest["label"],
        "label_semantics": "conversion within seven days after impression; click time unavailable",
        "event_time_maturity": data_manifest["event_time_maturity"],
        "limits": data_manifest["limits"],
        "arms": list(ARMS), "seeds": list(LARGE_SEEDS),
        "test": {"rows": len(labels[1]), "click_positive_rows": sum(labels[0]),
                 "joint7_positive_rows": sum(labels[1]),
                 "top_1_percent_k": math.ceil(len(labels[1]) * 0.01),
                 "top_5_percent_k": math.ceil(len(labels[1]) * 0.05)},
        "provenance": {
            "config_sha256": config_sha256,
            "data_manifest_sha256": data_manifest_hash,
            "archive_manifest_sha256": _file_sha256(manifest_path),
            "archive_index_sha256": _file_sha256(index_path),
            "archive_summary_sha256": _file_sha256(summary_path),
            "source_gzip_sha256": data_manifest["source_gzip_sha256"],
            "fresh_test_gzip_sha256": selection["gzip_sha256"],
            "fresh_test_source_ordinals_sha256": selection["ordered_source_ordinals_sha256"],
            "invalidated_probe_config_sha256": list(INVALIDATED_PROBES),
        },
        "variants": variants,
        "paired_mmoe_minus_control": paired,
        "criterion": {"definition": summary["criterion"], "pairwise": pairwise,
                      "met": criterion_met, "status": "met" if criterion_met else "not_met"},
        "resource_request": config["resource_request"],
        "requested_resource_timeout_estimate_usd_all_runs": (
            config["requested_resource_timeout_estimate_usd_all_runs"]
        ),
        "actual_billing_verified": False,
        "uncertainty": (
            "three training seeds on one fixed fresh test; "
            "no confidence interval or online lift"
        ),
    }


def _plot_comparison(payload: dict) -> bytes:
    import matplotlib.pyplot as plt

    arms = payload["arms"]
    seeds = payload["seeds"]
    labels = ("Linear", "Shared", "MMoE", "Direct")
    panels = (("joint_average_precision", "Joint average precision ↑"),
              ("joint_log_loss", "Joint LogLoss ↓"),
              ("top_1_percent_captured", "Joint positives in top 1% ↑"),
              ("top_5_percent_captured", "Joint positives in top 5% ↑"))
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    figure.suptitle("Seven-day event-time ranking on fresh impressions",
                    x=0.07, ha="left", fontsize=17)
    figure.text(0.07, 0.92,
                "500k source-ordinal-disjoint impressions · three training seeds · "
                "seven days after impression", fontsize=10, color="#40515F")
    for axis, (metric, title) in zip(axes.flat, panels):
        for seed_index, seed in enumerate(seeds):
            axis.plot(range(len(arms)),
                      [payload["variants"][arm][metric][seed_index] for arm in arms],
                      marker="o", linewidth=1.2,
                      color=("#0072B2", "#D55E00", "#009E73")[seed_index],
                      label=f"Seed {seed}" if metric == "joint_average_precision" else None)
        axis.scatter(range(len(arms)),
                     [fmean(payload["variants"][arm][metric]) for arm in arms],
                     marker="D", s=55, color="#17232D",
                     label="Mean" if metric == "joint_average_precision" else None,
                     zorder=5)
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xticks(range(len(arms)), labels)
        axis.grid(axis="y", color="#DEE5E9")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.text(0.07, 0.025,
                "Y-axes are zoomed. Offline logged-impression results do not measure online lift.",
                fontsize=9, color="#40515F")
    figure.subplots_adjust(left=0.09, right=0.97, top=0.87, bottom=0.11,
                           wspace=0.25, hspace=0.34)
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=160, facecolor="white")
    plt.close(figure)
    return output.getvalue()


@app.function(image=image, cpu=2, memory=8192, timeout=1800, volumes={"/data": volume})
def verify_and_render(data_manifest_text: str,
                      expected_config_sha256: str) -> tuple[dict, bytes]:
    """Keep full-source verification and 12 large metric calculations off the laptop."""
    import matplotlib

    matplotlib.use("Agg")
    data_manifest = json.loads(data_manifest_text)
    run_directory = ARCHIVE_ROOT / expected_config_sha256[:16]
    test_path = Path(data_manifest["test_selection"]["volume_path"])
    payload = extract_seven_day_payload(run_directory, test_path, data_manifest_text,
                                        expected_config_sha256)
    return payload, _plot_comparison(payload)


@app.local_entrypoint()
def report() -> None:
    """Save a verified comparison and plot only after the fixed archive completes."""
    status = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    _require(status["status"] == "complete" and status["completed_count"] == len(RUN_KEYS),
             "Seven-day archive is not complete")
    data_manifest_text = DATA_MANIFEST_PATH.read_text(encoding="utf-8")
    payload, png = verify_and_render.remote(data_manifest_text, status["config_sha256"])
    _require(png.startswith(PNG_SIGNATURE), "Seven-day comparison plot is not a PNG")
    plot_path = RESULTS / "seven_day_comparison.png"
    plot_path.write_bytes(png)
    comparison_path = RESULTS / "seven_day_comparison.json"
    comparison_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
    print(f"Wrote {comparison_path} and {plot_path}")
