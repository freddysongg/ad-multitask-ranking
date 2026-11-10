"""Compare frozen and expanded seven-day models on one fresh test sample."""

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

import spike
from report_holdout import (
    _binary_metrics, _check_metric_group, _file_sha256, _require, _verified_artifact,
)
from report_seven_day import TOP_K_FRACTIONS, _read_test_labels, _validate_run
from seven_day_scale_train import (
    ARMS, LARGE_SEEDS, RUN_KEYS, RUN_ORDER, summarize_complete_runs,
)
from seven_day_train import read_window_rows
from train import BATCH_SIZE, FEATURE_FIELDS, Vocabulary, encode_impressions

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATA_MANIFEST_PATH = RESULTS / "seven_day_scale_data_manifest.json"
STATUS_PATH = RESULTS / "seven_day_scale_experiment_status.json"
FROZEN_RESULT_PATH = RESULTS / "seven_day_comparison.json"
FROZEN_CONFIG_SHA256 = (
    "145db93ec9eb5e5e28da80d9f928c31f1e18665a59db5255c594b27790517952"
)
FROZEN_ARCHIVE_ROOT = Path("/data/seven_day_experiment")
EXPANDED_ARCHIVE_ROOT = Path("/data/seven_day_scale_experiment")
RESCORE_ROOT = Path("/data/seven_day_scale_frozen_rescore")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PREDICTION_FIELDS = (
    "row_index", "click_label", "joint7_label", "click_probability", "joint_probability"
)

app = modal.App("ad-multitask-ranking-seven-day-scale-report")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("scikit-learn==1.9.1")
    .uv_pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install("matplotlib==3.11.2")
    .add_local_python_source(
        "models", "train", "spike", "report_holdout", "report_seven_day",
        "seven_day_train", "seven_day_scale_train", "diagnose_spike",
        "click_loss_ablation",
    )
)


def _config_sha256(config: dict) -> str:
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _archive(run_directory: Path, expected_config_sha256: str) -> tuple[dict, dict]:
    manifest = json.loads((run_directory / "manifest.json").read_text(encoding="utf-8"))
    index = json.loads((run_directory / "index.json").read_text(encoding="utf-8"))
    _require(
        run_directory.name == expected_config_sha256[:16]
        and manifest["config_sha256"] == expected_config_sha256
        and _config_sha256(manifest["config"]) == expected_config_sha256
        and index["config_sha256"] == expected_config_sha256
        and index["status"] == "complete"
        and set(index["completed"]) == RUN_KEYS
        and manifest["config"]["arms"] == list(ARMS)
        and manifest["config"]["seeds"] == list(LARGE_SEEDS),
        "Archive identity or completion differs from fixed protocol",
    )
    _verified_artifact(run_directory, index["summary"])
    return manifest, index


def _verified_frozen_archive(frozen_result: dict) -> tuple[Path, dict, dict]:
    provenance = frozen_result["provenance"]
    _require(provenance["config_sha256"] == FROZEN_CONFIG_SHA256,
             "Frozen result identifies a different checkpoint set")
    run_directory = FROZEN_ARCHIVE_ROOT / FROZEN_CONFIG_SHA256[:16]
    manifest, index = _archive(run_directory, FROZEN_CONFIG_SHA256)
    _require(
        _file_sha256(run_directory / "manifest.json")
        == provenance["archive_manifest_sha256"]
        and _file_sha256(run_directory / "index.json")
        == provenance["archive_index_sha256"]
        and _file_sha256(run_directory / "summary.json")
        == provenance["archive_summary_sha256"],
        "Frozen archive differs from its published result",
    )
    for name in ("models.py", "train.py"):
        _require(_file_sha256(ROOT / name) == manifest["config"]["code_sha256"][name],
                 f"Frozen checkpoint model dependency changed: {name}")
    for artifacts in index["completed"].values():
        for artifact in artifacts.values():
            _verified_artifact(run_directory, artifact)
    return run_directory, manifest, index


def _verified_expanded_archive(
    expected_config_sha256: str, data_manifest_text: str,
) -> tuple[Path, dict, dict]:
    run_directory = EXPANDED_ARCHIVE_ROOT / expected_config_sha256[:16]
    manifest, index = _archive(run_directory, expected_config_sha256)
    config = manifest["config"]
    data_manifest = json.loads(data_manifest_text)
    _require(
        config["data_manifest_sha256"]
        == hashlib.sha256(data_manifest_text.encode("utf-8")).hexdigest()
        and config["train_sha256"] == data_manifest["train_selection"]["gzip_sha256"]
        and config["test_sha256"] == data_manifest["test_selection"]["gzip_sha256"]
        and config["validation_sample_sha256"]
        == data_manifest["original_sample_gzip_sha256"]
        and config["label"] == data_manifest["label"]
        and config["windows_seconds_half_open"]
        == data_manifest["windows_seconds_half_open"],
        "Expanded archive data lineage differs",
    )
    _require(
        json.loads((run_directory / "summary.json").read_text(encoding="utf-8"))
        == {**summarize_complete_runs(run_directory, index["completed"]),
            "config_sha256": expected_config_sha256},
        "Expanded summary differs from verified runs",
    )
    return run_directory, manifest, index


def _checkpoint_vocabulary(checkpoint: dict, arm: str, seed: int,
                           config_sha256: str, selected_epoch: int) -> Vocabulary:
    _require(
        checkpoint["arm"] == arm and checkpoint["seed"] == seed
        and checkpoint["config_sha256"] == config_sha256
        and checkpoint["selected_epoch"] == selected_epoch
        and tuple(checkpoint["feature_fields"]) == FEATURE_FIELDS,
        "Checkpoint identity or feature fields differ",
    )
    mappings = tuple(checkpoint["vocabulary_mappings"])
    unknown_ids = tuple(checkpoint["vocabulary_unknown_ids"])
    _require(len(mappings) == len(FEATURE_FIELDS)
             and len(unknown_ids) == len(FEATURE_FIELDS)
             and all(unknown_id == 0 for unknown_id in unknown_ids),
             "Checkpoint vocabulary fields differ")
    ids = [category_id for mapping in mappings for category_id in mapping.values()]
    _require(bool(ids) and sorted(ids) == list(range(1, len(ids) + 1)),
             "Checkpoint vocabulary IDs differ")
    return Vocabulary(mappings, unknown_ids, len(ids) + 1)


def _load_verified_checkpoint(run_directory: Path, artifact: dict) -> dict:
    import torch

    return torch.load(_verified_artifact(run_directory, artifact),
                      map_location="cpu", weights_only=True)


def _score_checkpoint(checkpoint: dict, vocabulary_size: int, arm: str,
                      feature_tensor) -> tuple[list[float] | None, list[float]]:
    import torch
    from models import DirectJoint, LinearTwoHead, MultiGateMixtureOfExperts, SharedBottom

    factories = {
        "linear_two_head": lambda: LinearTwoHead(vocabulary_size),
        "shared_bottom": lambda: SharedBottom(vocabulary_size, len(FEATURE_FIELDS)),
        "mmoe_3_experts": lambda: MultiGateMixtureOfExperts(
            vocabulary_size, len(FEATURE_FIELDS)
        ),
        "direct_joint_mlp": lambda: DirectJoint(vocabulary_size, len(FEATURE_FIELDS)),
    }
    model = factories[arm]()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    click_scores = [] if arm != "direct_joint_mlp" else None
    joint_scores = []
    with torch.inference_mode():
        for offset in range(0, len(feature_tensor), BATCH_SIZE):
            batch = feature_tensor[offset:offset + BATCH_SIZE]
            if arm == "direct_joint_mlp":
                joint_probability = model(batch)
            else:
                click_probability, conditional_probability = model(batch)
                joint_probability = click_probability * conditional_probability
                click_scores.extend(click_probability.tolist())
            joint_scores.extend(joint_probability.tolist())
    return click_scores, joint_scores


def _validate_rescored_run(
    run_directory: Path, key: str, artifacts: dict, config_sha256: str,
    labels: tuple[list[int], list[int]],
) -> dict:
    from click_loss_ablation import top_k_capture

    click_labels, joint_labels = labels
    metrics = json.loads(_verified_artifact(run_directory, artifacts["metrics"])
                         .read_text(encoding="utf-8"))
    predictions = _verified_artifact(run_directory, artifacts["predictions"])
    arm, seed_text = key.rsplit("_seed_", 1)
    _require(
        (metrics["arm"], metrics["seed"], metrics["config_sha256"],
         metrics["frozen_checkpoint_sha256"])
        == (arm, int(seed_text), config_sha256,
            artifacts["frozen_checkpoint_sha256"]),
        "Rescored run identity differs",
    )
    joint_scores = []
    click_scores = []
    with gzip.open(predictions, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        _require(reader.fieldnames == list(PREDICTION_FIELDS),
                 "Rescored prediction schema differs")
        for row_index, record in enumerate(reader):
            _require(row_index < len(joint_labels)
                     and int(record["row_index"]) == row_index
                     and int(record["click_label"]) == click_labels[row_index]
                     and int(record["joint7_label"]) == joint_labels[row_index],
                     "Rescored prediction order or labels differ")
            joint_probability = float(record["joint_probability"])
            _require(math.isfinite(joint_probability) and 0 <= joint_probability <= 1,
                     "Rescored joint probability differs")
            joint_scores.append(joint_probability)
            if arm == "direct_joint_mlp":
                _require(record["click_probability"] == "",
                         "Direct joint unexpectedly has click predictions")
            else:
                click_probability = float(record["click_probability"])
                _require(math.isfinite(click_probability) and 0 <= click_probability <= 1,
                         "Rescored click probability differs")
                click_scores.append(click_probability)
    _require(len(joint_scores) == len(joint_labels), "Rescored prediction count differs")
    joint_metrics = _binary_metrics(joint_labels, joint_scores)
    _check_metric_group(metrics["test_joint"], joint_metrics, "Rescored joint")
    click_metrics = None
    if arm == "direct_joint_mlp":
        _require(metrics["test_click"] is None, "Direct joint click metrics differ")
    else:
        click_metrics = _binary_metrics(click_labels, click_scores)
        _check_metric_group(metrics["test_click"], click_metrics, "Rescored click")
    for name, fraction in TOP_K_FRACTIONS.items():
        recalculated = top_k_capture(joint_labels, joint_scores, fraction)
        saved = metrics["test_top_k"][name]
        _require(set(saved) == set(recalculated)
                 and all(math.isclose(saved[field], result, rel_tol=1e-9, abs_tol=1e-9)
                         for field, result in recalculated.items()),
                 f"Rescored {name} capture differs")
    return {"joint": joint_metrics, "click": click_metrics,
            "top_k": metrics["test_top_k"], "parameter_count": metrics["parameter_count"],
            "vocabulary_size": metrics["vocabulary_size"],
            "unknown_category_counts": metrics["unknown_category_counts"]}


def _rescore_frozen(
    frozen_index: dict, expanded_config_sha256: str,
    data_manifest_text: str, test_rows: list,
    labels: tuple[list[int], list[int]],
) -> tuple[Path, dict[str, dict], str]:
    import torch
    from click_loss_ablation import top_k_capture

    frozen_directory = FROZEN_ARCHIVE_ROOT / FROZEN_CONFIG_SHA256[:16]
    data_manifest = json.loads(data_manifest_text)
    config = {
        "frozen_config_sha256": FROZEN_CONFIG_SHA256,
        "frozen_index_sha256": _file_sha256(frozen_directory / "index.json"),
        "expanded_config_sha256": expanded_config_sha256,
        "data_manifest_sha256": hashlib.sha256(data_manifest_text.encode("utf-8")).hexdigest(),
        "fresh_test_sha256": data_manifest["test_selection"]["gzip_sha256"],
        "report_code_sha256": _file_sha256(ROOT / "report_seven_day_scale.py"),
        "model_code_sha256": _file_sha256(ROOT / "models.py"),
        "encoding_code_sha256": _file_sha256(ROOT / "train.py"),
        "arms": list(ARMS), "seeds": list(LARGE_SEEDS),
    }
    config_sha256 = _config_sha256(config)
    run_directory = RESCORE_ROOT / config_sha256[:16]
    run_directory.mkdir(parents=True, exist_ok=True)
    manifest_path = run_directory / "manifest.json"
    index_path = run_directory / "index.json"
    expected_manifest = {"config_sha256": config_sha256, "config": config}
    if manifest_path.exists():
        _require(json.loads(manifest_path.read_text(encoding="utf-8")) == expected_manifest,
                 "Frozen rescore configuration differs")
    else:
        spike.atomic_write_json(manifest_path, expected_manifest)
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        _require(index["config_sha256"] == config_sha256
                 and index["status"] == "complete"
                 and set(index["completed"]) == RUN_KEYS,
                 "Frozen rescore archive is incomplete or changed")
    else:
        torch.set_num_threads(2)
        vocabulary = None
        feature_tensor = None
        unknown_counts = None
        completed = {}
        for arm, seed in RUN_ORDER:
            key = f"{arm}_seed_{seed}"
            frozen_artifacts = frozen_index["completed"][key]
            frozen_metrics = json.loads(
                _verified_artifact(frozen_directory, frozen_artifacts["metrics"])
                .read_text(encoding="utf-8")
            )
            checkpoint = _load_verified_checkpoint(
                frozen_directory, frozen_artifacts["checkpoint"]
            )
            current_vocabulary = _checkpoint_vocabulary(
                checkpoint, arm, seed, FROZEN_CONFIG_SHA256, frozen_metrics["selected_epoch"]
            )
            _require(
                frozen_metrics["parameter_count"]
                == sum(parameter.numel() for parameter in checkpoint["state_dict"].values()),
                "Frozen checkpoint parameter count differs",
            )
            if vocabulary is None:
                vocabulary = current_vocabulary
                encoded, unknown_counts = encode_impressions(test_rows, vocabulary)
                feature_tensor = torch.tensor(encoded, dtype=torch.long)
            else:
                _require(current_vocabulary == vocabulary,
                         "Frozen checkpoint vocabularies differ across fixed runs")
            click_scores, joint_scores = _score_checkpoint(
                checkpoint, vocabulary.size, arm, feature_tensor
            )
            _require(len(joint_scores) == len(labels[1])
                     and (click_scores is None or len(click_scores) == len(labels[0])),
                     "Frozen checkpoint prediction count differs")
            metrics = {
                "arm": arm, "seed": seed, "config_sha256": config_sha256,
                "frozen_checkpoint_sha256": frozen_artifacts["checkpoint"]["sha256"],
                "parameter_count": frozen_metrics["parameter_count"],
                "vocabulary_size": vocabulary.size,
                "unknown_category_counts": unknown_counts,
                "test_joint": _binary_metrics(labels[1], joint_scores),
                "test_click": (_binary_metrics(labels[0], click_scores)
                               if click_scores is not None else None),
                "test_top_k": {
                    name: top_k_capture(labels[1], joint_scores, fraction)
                    for name, fraction in TOP_K_FRACTIONS.items()
                },
            }
            metric_name = f"{key}_metrics.json"
            prediction_name = f"{key}_predictions.tsv.gz"
            metric_sha256 = spike.atomic_write_json(run_directory / metric_name, metrics)
            prediction_sha256 = spike.atomic_write_tsv_gzip(
                run_directory / prediction_name, PREDICTION_FIELDS,
                ((position, labels[0][position], labels[1][position],
                  repr(click_scores[position]) if click_scores is not None else "",
                  repr(joint_scores[position]))
                 for position in range(len(joint_scores))),
            )
            completed[key] = {
                "metrics": {"path": metric_name, "sha256": metric_sha256},
                "predictions": {"path": prediction_name, "sha256": prediction_sha256},
                "frozen_checkpoint_sha256": frozen_artifacts["checkpoint"]["sha256"],
            }
        index = {"config_sha256": config_sha256, "status": "complete",
                 "completed": completed}
        volume.commit()
        spike.atomic_write_json(index_path, index)
        volume.commit()
    runs = {
        key: _validate_rescored_run(
            run_directory, key, index["completed"][key], config_sha256, labels,
        )
        for key in sorted(RUN_KEYS)
    }
    return run_directory, runs, config_sha256


def _verify_expanded_runs(
    run_directory: Path, index: dict, config_sha256: str,
    test_rows: list, labels: tuple[list[int], list[int]],
) -> dict[str, dict]:
    runs = {}
    common_vocabulary = None
    common_unknown_counts = None
    for arm, seed in RUN_ORDER:
        key = f"{arm}_seed_{seed}"
        artifacts = index["completed"][key]
        verified = _validate_run(run_directory, key, artifacts, config_sha256, labels)
        metric_path = _verified_artifact(run_directory, artifacts["metrics"])
        metrics = json.loads(metric_path.read_text(encoding="utf-8"))
        checkpoint = _load_verified_checkpoint(run_directory, artifacts["checkpoint"])
        vocabulary = _checkpoint_vocabulary(
            checkpoint, arm, seed, config_sha256, metrics["selected_epoch"]
        )
        _require(metrics["parameter_count"]
                 == sum(parameter.numel() for parameter in checkpoint["state_dict"].values()),
                 "Expanded checkpoint parameter count differs")
        if common_vocabulary is None:
            common_vocabulary = vocabulary
            _, common_unknown_counts = encode_impressions(test_rows, vocabulary)
        else:
            _require(vocabulary == common_vocabulary,
                     "Expanded checkpoint vocabularies differ across fixed runs")
        _require(metrics["unknown_category_counts"]["test"] == common_unknown_counts,
                 "Expanded test unknown-category counts differ")
        runs[key] = {
            **verified,
            "parameter_count": metrics["parameter_count"],
            "vocabulary_size": vocabulary.size,
            "unknown_category_counts": common_unknown_counts,
        }
    return runs


def _variants(runs: dict[str, dict], test_rows: int) -> dict[str, dict]:
    _require(test_rows > 0, "Test row count must be positive")
    variants = {}
    for arm in ARMS:
        arm_runs = [runs[f"{arm}_seed_{seed}"] for seed in LARGE_SEEDS]
        variants[arm] = {
            "joint_average_precision": [run["joint"]["average_precision"] for run in arm_runs],
            "joint_log_loss": [run["joint"]["log_loss"] for run in arm_runs],
            "click_average_precision": (
                [run["click"]["average_precision"] for run in arm_runs]
                if arm != "direct_joint_mlp" else None
            ),
            "click_log_loss": (
                [run["click"]["log_loss"] for run in arm_runs]
                if arm != "direct_joint_mlp" else None
            ),
            "top_1_percent_captured": [
                run["top_k"]["1_percent"]["positives_captured"] for run in arm_runs
            ],
            "top_5_percent_captured": [
                run["top_k"]["5_percent"]["positives_captured"] for run in arm_runs
            ],
            "parameter_count": [run["parameter_count"] for run in arm_runs],
            "vocabulary_size": [run["vocabulary_size"] for run in arm_runs],
            "unknown_category_counts": [
                run["unknown_category_counts"] for run in arm_runs
            ],
            "unknown_category_rates": [
                {field: count / test_rows
                 for field, count in run["unknown_category_counts"].items()}
                for run in arm_runs
            ],
        }
    return variants


def scale_comparison(small: dict[str, dict], large: dict[str, dict]) -> dict:
    """Apply the predeclared descriptive AP crossover rule to paired seeds."""
    small_gap = [
        mmoe - linear for mmoe, linear in zip(
            small["mmoe_3_experts"]["joint_average_precision"],
            small["linear_two_head"]["joint_average_precision"],
        )
    ]
    large_gap = [
        mmoe - linear for mmoe, linear in zip(
            large["mmoe_3_experts"]["joint_average_precision"],
            large["linear_two_head"]["joint_average_precision"],
        )
    ]
    _require(len(small_gap) == len(large_gap) == len(LARGE_SEEDS),
             "Paired seed count differs")
    mean_small_gap = fmean(small_gap)
    mean_large_gap = fmean(large_gap)
    mean_change = mean_large_gap - mean_small_gap
    crossed = mean_large_gap > 0 and mean_change > 0
    return {
        "definition": (
            "AP crossover iff MMoE 1M mean joint AP exceeds linear 1M and its "
            "MMoE-minus-linear AP gap improves over frozen 240k on the same new test"
        ),
        "met": crossed,
        "status": "met" if crossed else "not_met",
        "small_per_seed_mmoe_minus_linear_ap": small_gap,
        "large_per_seed_mmoe_minus_linear_ap": large_gap,
        "per_seed_gap_change": [large - old for large, old in zip(large_gap, small_gap)],
        "mean_small_gap": mean_small_gap,
        "mean_large_gap": mean_large_gap,
        "mean_gap_change": mean_change,
        "log_loss_and_top_k_veto": False,
    }


def extract_scale_payload(data_manifest_text: str, expanded_config_sha256: str,
                          frozen_result_text: str) -> dict:
    """Verify both archives and compare their predictions on one test source."""
    data_manifest = json.loads(data_manifest_text)
    frozen_result = json.loads(frozen_result_text)
    test_source = data_manifest["test_selection"]
    test_path = Path(test_source["volume_path"])
    labels = _read_test_labels(test_path, data_manifest)
    test_rows = read_window_rows(
        test_path, test_source["gzip_sha256"], test_source["rows"],
        test_source["schema"], ("test",),
    )["test"]
    _require(all(row.click == click for row, click in zip(test_rows, labels[0]))
             and len(test_rows) == len(labels[1]),
             "Fresh test features and labels differ")
    frozen_directory, frozen_manifest, frozen_index = _verified_frozen_archive(
        frozen_result
    )
    expanded_directory, expanded_manifest, expanded_index = _verified_expanded_archive(
        expanded_config_sha256, data_manifest_text
    )
    rescore_directory, frozen_runs, rescore_config_sha256 = _rescore_frozen(
        frozen_index, expanded_config_sha256, data_manifest_text, test_rows, labels,
    )
    expanded_runs = _verify_expanded_runs(
        expanded_directory, expanded_index, expanded_config_sha256, test_rows, labels
    )
    frozen_variants = _variants(frozen_runs, len(labels[1]))
    expanded_variants = _variants(expanded_runs, len(labels[1]))
    comparison = scale_comparison(frozen_variants, expanded_variants)
    old_train = data_manifest["original_sample_window_counts"]["train"]
    new_train = data_manifest["train_selection"]
    return {
        "scope": "fixed-recipe seven-day scale comparison on one unused logged-impression test",
        "label": data_manifest["label"],
        "label_semantics": "conversion within seven days after impression; click time unavailable",
        "event_time_maturity": data_manifest["event_time_maturity"],
        "training": {
            "frozen_240k": {
                "rows": old_train["rows"],
                "joint7_positive_rows": old_train["joint7_positive_rows"],
                "click_positive_rows": old_train["click_positive_rows"],
            },
            "expanded_1m": {
                "rows": new_train["rows"],
                "joint7_positive_rows": new_train["joint7_positive_rows"],
                "click_positive_rows": new_train["click_positive_rows"],
            },
            "nested_original_first_week_rows": new_train[
                "nested_original_first_week_rows"
            ],
            "validation_rows": data_manifest["original_sample_window_counts"][
                "validation"
            ]["rows"],
        },
        "test": {
            "rows": len(labels[1]),
            "click_positive_rows": sum(labels[0]),
            "joint7_positive_rows": sum(labels[1]),
            "top_1_percent_k": math.ceil(len(labels[1]) * 0.01),
            "top_5_percent_k": math.ceil(len(labels[1]) * 0.05),
        },
        "arms": list(ARMS), "seeds": list(LARGE_SEEDS),
        "variants": {"frozen_240k": frozen_variants, "expanded_1m": expanded_variants},
        "primary_ap_crossover": comparison,
        "provenance": {
            "data_manifest_sha256": hashlib.sha256(
                data_manifest_text.encode("utf-8")
            ).hexdigest(),
            "source_gzip_sha256": data_manifest["source_gzip_sha256"],
            "fresh_test_gzip_sha256": test_source["gzip_sha256"],
            "fresh_test_source_ordinals_sha256": test_source[
                "ordered_source_ordinals_sha256"
            ],
            "frozen_config_sha256": FROZEN_CONFIG_SHA256,
            "frozen_archive_manifest_sha256": _file_sha256(
                frozen_directory / "manifest.json"
            ),
            "frozen_archive_index_sha256": _file_sha256(
                frozen_directory / "index.json"
            ),
            "frozen_checkpoint_sha256": {
                key: frozen_index["completed"][key]["checkpoint"]["sha256"]
                for key in sorted(RUN_KEYS)
            },
            "expanded_config_sha256": expanded_config_sha256,
            "expanded_archive_manifest_sha256": _file_sha256(
                expanded_directory / "manifest.json"
            ),
            "expanded_archive_index_sha256": _file_sha256(
                expanded_directory / "index.json"
            ),
            "expanded_archive_summary_sha256": _file_sha256(
                expanded_directory / "summary.json"
            ),
            "frozen_rescore_config_sha256": rescore_config_sha256,
            "frozen_rescore_manifest_sha256": _file_sha256(
                rescore_directory / "manifest.json"
            ),
            "frozen_rescore_index_sha256": _file_sha256(
                rescore_directory / "index.json"
            ),
            "frozen_source_config_sha256": frozen_manifest["config_sha256"],
            "expanded_source_config_sha256": expanded_manifest["config_sha256"],
        },
        "requested_resource_timeout_estimate_usd_expanded_training": (
            expanded_manifest["config"]["requested_resource_timeout_estimate_usd_all_runs"]
        ),
        "actual_billing_verified": False,
        "uncertainty": (
            "Three training seeds on one fixed test; mean sign is descriptive, "
            "not a confidence interval or online lift"
        ),
        "limits": [
            *data_manifest["limits"],
            "More rows also change optimizer steps, train-only vocabulary coverage, "
            "and embedding parameter counts under the fixed recipe.",
            "Frozen 240k checkpoints were selected on the same unchanged validation "
            "window and rescored on the new test without retraining.",
        ],
    }


def _plot_comparison(payload: dict) -> bytes:
    import matplotlib.pyplot as plt

    arms = payload["arms"]
    labels = ("Linear", "Shared", "MMoE", "Direct")
    colors = ("#0072B2", "#D55E00")
    sizes = ("frozen_240k", "expanded_1m")
    captions = ("240k", "1M")
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    figure.suptitle("Does more seven-day training data change the ranking?",
                    x=0.07, ha="left", fontsize=17)
    figure.text(0.07, 0.92,
                "Same new 500k impressions · nested early training rows · three seeds",
                fontsize=10, color="#40515F")
    for axis, metric, title in (
        (axes[0, 0], "joint_average_precision", "Joint average precision ↑"),
        (axes[0, 1], "joint_log_loss", "Joint LogLoss ↓"),
        (axes[1, 1], "top_1_percent_captured", "Joint positives in top 1% ↑"),
    ):
        for size, caption, color in zip(sizes, captions, colors):
            values = [fmean(payload["variants"][size][arm][metric]) for arm in arms]
            axis.plot(range(len(arms)), values, marker="D", linewidth=1.5,
                      color=color, label=caption)
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xticks(range(len(arms)), labels)
        axis.grid(axis="y", color="#DEE5E9")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    primary = payload["primary_ap_crossover"]
    gap_axis = axes[1, 0]
    gap_axis.axhline(0, color="#71808C", linewidth=1)
    for index, seed in enumerate(payload["seeds"]):
        gap_axis.plot(range(2), [
            primary["small_per_seed_mmoe_minus_linear_ap"][index],
            primary["large_per_seed_mmoe_minus_linear_ap"][index],
        ], marker="o", color=("#56B4E9", "#E69F00", "#009E73")[index],
                      linewidth=1.2, label=f"Seed {seed}")
    gap_axis.plot(range(2), [primary["mean_small_gap"], primary["mean_large_gap"]],
                  marker="D", color="#17232D", linewidth=2, label="Mean")
    gap_axis.set_title("MMoE minus linear joint AP ↑", loc="left", fontsize=11)
    gap_axis.set_xticks(range(2), captions)
    gap_axis.grid(axis="y", color="#DEE5E9")
    gap_axis.set_axisbelow(True)
    gap_axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=9)
    gap_axis.legend(frameon=False, fontsize=8)
    figure.text(0.07, 0.025,
                "Y-axes are zoomed. One offline test and three seeds; no online-lift claim.",
                fontsize=9, color="#40515F")
    figure.subplots_adjust(left=0.09, right=0.97, top=0.87, bottom=0.11,
                           wspace=0.26, hspace=0.34)
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=160, facecolor="white")
    plt.close(figure)
    return output.getvalue()


@app.function(image=image, cpu=2, memory=8192, timeout=1800, volumes={"/data": volume})
def verify_rescore_and_render(data_manifest_text: str,
                              expanded_config_sha256: str,
                              frozen_result_text: str) -> tuple[dict, bytes]:
    import matplotlib

    matplotlib.use("Agg")
    payload = extract_scale_payload(
        data_manifest_text, expanded_config_sha256, frozen_result_text
    )
    return payload, _plot_comparison(payload)


@app.local_entrypoint()
def report() -> None:
    """Unseal and save aggregate results only after the fixed archive is complete."""
    status = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    _require(status["status"] == "complete" and status["completed_count"] == len(RUN_KEYS),
             "Expanded seven-day archive is not complete")
    payload, png = verify_rescore_and_render.remote(
        DATA_MANIFEST_PATH.read_text(encoding="utf-8"),
        status["config_sha256"],
        FROZEN_RESULT_PATH.read_text(encoding="utf-8"),
    )
    _require(png.startswith(PNG_SIGNATURE), "Scale comparison plot is not a PNG")
    plot_path = RESULTS / "seven_day_scale_comparison.png"
    plot_path.write_bytes(png)
    comparison_path = RESULTS / "seven_day_scale_comparison.json"
    comparison_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {comparison_path} and {plot_path}")
