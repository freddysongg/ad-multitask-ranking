"""Check fixed ranking recipes on unused late-window impressions."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import platform
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

import click_loss_ablation as ablation
import holdout
import spike
from train import (
    BATCH_SIZE, DATA_AUDIT_PATH, FEATURE_FIELDS, LARGE_SAMPLE_PATH,
    LARGE_SAMPLE_ROWS, LARGE_SAMPLE_SHA256, LARGE_SEEDS, LEARNING_RATE,
    MAX_EPOCHS, PATIENCE, SOURCE_REVISION, WEIGHT_DECAY, Impression,
    TrainingSample, encode_impressions, expected_calibration_error,
    fit_vocabulary, parse_impression, read_sample, should_select_joint_checkpoint,
    split_impressions, training_sample,
)

ROOT = Path(__file__).resolve().parent
ABLATION_CONFIG_SHA256 = "623d89b5ff1c47d199c4d2245e8d81179334c1de9d059a685833433ffb05a0f8"
ABLATION_VOLUME = ablation.VOLUME_ROOT / ABLATION_CONFIG_SHA256[:16]
ABLATION_LOCAL_MANIFEST = (
    ROOT / "results" / "click_loss_ablation" / ABLATION_CONFIG_SHA256[:16] / "manifest.json"
)
VOLUME_ROOT = Path("/data/holdout_evaluation")
STATUS_PATH = ROOT / "results" / "holdout_evaluation_status.json"
ARMS = ("mmoe_click_weight_0p25", "mmoe_click_weight_1", "direct_joint_mlp")
RUN_ORDER = tuple((arm, seed) for arm in ARMS for seed in LARGE_SEEDS)
EXPECTED_RUN_KEYS = frozenset(f"{arm}_seed_{seed}" for arm, seed in RUN_ORDER)
MAX_ESTIMATED_COMPUTE_USD = 20.0
REPRODUCTION_TOLERANCE = 1e-6

app = modal.App("ad-multitask-ranking-holdout-evaluation")
volume = spike.volume
image = spike.image.add_local_python_source(
    "spike", "click_loss_ablation", "holdout", "pilot"
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as source_file:
        return hashlib.file_digest(source_file, "sha256").hexdigest()


def projected_requested_resource_usd() -> float:
    """Conservative timeout-based function estimate; excludes storage and transfer."""
    training_rate = (
        spike.SPIKE_CPU_CORES * spike.SPIKE_CPU_USD_PER_CORE_SECOND
        + spike.SPIKE_MEMORY_MIB / 1024 * spike.SPIKE_MEMORY_USD_PER_GIB_SECOND
    )
    sampling_rate = (
        1.0 * spike.SPIKE_CPU_USD_PER_CORE_SECOND
        + 8.0 * spike.SPIKE_MEMORY_USD_PER_GIB_SECOND
    )
    return (len(RUN_ORDER) * spike.SPIKE_TIMEOUT_SECONDS * training_rate
            + 1800 * sampling_rate)


def verify_reproduced_validation(
    reference_directory: Path, reference_artifacts: dict,
    expected_best_epoch: int, joint_scores: list[float],
    click_scores: list[float] | None,
) -> dict[str, object]:
    """Reject a retrained model unless its selected validation predictions match."""
    metric_artifact = reference_artifacts["metrics"]
    metric_path = reference_directory / metric_artifact["path"]
    spike.verify_artifact(metric_path, metric_artifact["sha256"])
    archived_metrics = json.loads(metric_path.read_text(encoding="utf-8"))
    if archived_metrics["best_epoch"] != expected_best_epoch:
        raise ValueError("Selected validation epoch differs from archive")
    prediction_artifact = reference_artifacts["predictions"]
    prediction_path = reference_directory / prediction_artifact["path"]
    spike.verify_artifact(prediction_path, prediction_artifact["sha256"])
    if click_scores is not None and len(click_scores) != len(joint_scores):
        raise ValueError("Validation click and joint prediction counts differ")
    maximum_joint_difference = 0.0
    maximum_click_difference = 0.0
    count = 0
    with gzip.open(prediction_path, "rt", encoding="utf-8", newline="") as source:
        for record in csv.DictReader(source, delimiter="\t"):
            if record["split"] != "validation":
                continue
            if count >= len(joint_scores) or int(record["row_index"]) != count:
                raise ValueError("Archived validation prediction order changed")
            archived_joint = float(record["joint_probability"])
            if not math.isfinite(archived_joint) or not math.isfinite(joint_scores[count]):
                raise ValueError("Nonfinite validation joint prediction")
            maximum_joint_difference = max(
                maximum_joint_difference, abs(archived_joint - joint_scores[count])
            )
            if click_scores is None:
                if record["click_probability"]:
                    raise ValueError("Direct-joint archive unexpectedly has a click head")
            else:
                archived_click = float(record["click_probability"])
                if not math.isfinite(archived_click) or not math.isfinite(click_scores[count]):
                    raise ValueError("Nonfinite validation click prediction")
                maximum_click_difference = max(
                    maximum_click_difference, abs(archived_click - click_scores[count])
                )
            count += 1
    if count != len(joint_scores):
        raise ValueError("Archived validation prediction count changed")
    if max(maximum_joint_difference, maximum_click_difference) > REPRODUCTION_TOLERANCE:
        raise ValueError(
            "Retraining did not reproduce archived validation predictions: "
            f"joint={maximum_joint_difference}, click={maximum_click_difference}"
        )
    return {
        "best_epoch": expected_best_epoch,
        "validation_rows": count,
        "maximum_absolute_joint_difference": maximum_joint_difference,
        "maximum_absolute_click_difference": maximum_click_difference,
        "tolerance": REPRODUCTION_TOLERANCE,
        "reference_metrics_sha256": metric_artifact["sha256"],
        "reference_predictions_sha256": prediction_artifact["sha256"],
    }


def verify_ablation_validation_context(
    manifest_sha256: str, validation_rows: list[Impression],
    source_gzip_sha256: str,
) -> dict:
    manifest_path = ABLATION_VOLUME / "manifest.json"
    spike.verify_artifact(manifest_path, manifest_sha256)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["config_sha256"] != ABLATION_CONFIG_SHA256:
        raise ValueError("Ablation configuration changed")
    config = manifest["config"]
    if (
        config["source_gzip_sha256"] != source_gzip_sha256
        or config["original_sample_gzip_sha256"] != LARGE_SAMPLE_SHA256
        or config["features"] != list(FEATURE_FIELDS)
        or config["validation_rows"] != len(validation_rows)
    ):
        raise ValueError("Ablation data or feature definition changed")
    context_path = ABLATION_VOLUME / "validation_rows.tsv.gz"
    spike.verify_artifact(context_path, manifest["validation_rows_sha256"])
    count = 0
    with gzip.open(context_path, "rt", encoding="utf-8", newline="") as source:
        for record in csv.DictReader(source, delimiter="\t"):
            if count >= len(validation_rows) or int(record["row_index"]) != count:
                raise ValueError("Ablation validation row order changed")
            row = validation_rows[count]
            if (
                int(record["timestamp"]) != row.timestamp
                or int(record["click"]) != row.click
                or int(record["joint"]) != row.joint
                or tuple(record[field] for field in FEATURE_FIELDS) != row.categories
            ):
                raise ValueError(f"Ablation validation context differs at row {count}")
            count += 1
    if count != len(validation_rows):
        raise ValueError("Ablation validation row count changed")
    return config


def read_locked_holdout(
    expected_manifest_sha256: str, source_gzip_sha256: str,
    cutoff_seconds: int,
) -> tuple[list[Impression], dict]:
    spike.verify_artifact(holdout.MANIFEST_PATH, expected_manifest_sha256)
    manifest = json.loads(holdout.MANIFEST_PATH.read_text(encoding="utf-8"))
    expected = {
        "source_revision": SOURCE_REVISION,
        "source_gzip_sha256": source_gzip_sha256,
        "original_sample_gzip_sha256": LARGE_SAMPLE_SHA256,
        "late_window_start_seconds": cutoff_seconds,
        "holdout_rows": holdout.HOLDOUT_ROWS,
        "holdout_path": str(holdout.HOLDOUT_PATH),
    }
    if any(manifest[field] != expected_value for field, expected_value in expected.items()):
        raise ValueError("Holdout lineage or time window changed")
    spike.verify_artifact(holdout.HOLDOUT_PATH, manifest["holdout_gzip_sha256"])
    with gzip.open(holdout.HOLDOUT_PATH, "rt", encoding="utf-8", newline="") as source:
        rows = [parse_impression(row) for row in csv.DictReader(source, delimiter="\t")]
    if (
        len(rows) != holdout.HOLDOUT_ROWS
        or any(row.timestamp < cutoff_seconds for row in rows)
        or sum(row.click for row in rows) != manifest["click_positive_rows"]
        or sum(row.joint for row in rows) != manifest["joint_positive_rows"]
    ):
        raise ValueError("Holdout rows or labels differ from locked manifest")
    return rows, manifest


def summarize_completed_runs(run_directory: Path, completed: dict) -> dict:
    variants = {}
    for arm in ARMS:
        runs = {
            str(seed): json.loads(
                (run_directory / completed[f"{arm}_seed_{seed}"]["metrics"]["path"])
                .read_text(encoding="utf-8")
            )
            for seed in LARGE_SEEDS
        }
        variants[arm] = {
            "runs": {seed: {
                "holdout_joint": record["holdout_joint"],
                "holdout_click": record["holdout_click"],
                "top_k": record["top_k"],
                "reproduction": record["validation_reproduction"],
                "remote_wall_seconds_before_archive": record[
                    "remote_wall_seconds_before_archive"
                ],
                "process_peak_rss_mib_at_run_end": record[
                    "process_peak_rss_mib_at_run_end"
                ],
                "estimated_compute_usd_before_archive": record[
                    "estimated_compute_usd_before_archive"
                ],
            } for seed, record in runs.items()},
            "mean_joint_average_precision": sum(
                record["holdout_joint"]["average_precision"] for record in runs.values()
            ) / len(runs),
            "mean_joint_log_loss": sum(
                record["holdout_joint"]["log_loss"] for record in runs.values()
            ) / len(runs),
        }
    candidate = variants["mmoe_click_weight_0p25"]
    controls = (variants["mmoe_click_weight_1"], variants["direct_joint_mlp"])
    return {
        "variants": variants,
        "predeclared_descriptive_criterion": (
            "mean holdout joint AP of MMoE weight 0.25 exceeds both weight 1 and "
            "direct joint, with mean joint LogLoss no worse than either"
        ),
        "criterion_met": all(
            candidate["mean_joint_average_precision"] > control["mean_joint_average_precision"]
            and candidate["mean_joint_log_loss"] <= control["mean_joint_log_loss"]
            for control in controls
        ),
        "scope": "descriptive on unused rows from the same late source period",
        "seed_scope": "three paired training seeds on one fixed holdout, not uncertainty bounds",
        "estimated_compute_usd_before_archive": sum(
            record["estimated_compute_usd_before_archive"]
            for arm in variants.values() for record in arm["runs"].values()
        ),
        "estimated_compute_scope": (
            "requested resources through metric calculation, excluding artifact writes "
            "and volume commit; full remote elapsed estimate is in launcher status"
        ),
        "actual_billing_verified": False,
    }


# pylint: disable=too-many-branches
@app.function(
    image=image, cpu=spike.SPIKE_CPU_CORES, memory=spike.SPIKE_MEMORY_MIB,
    timeout=spike.SPIKE_TIMEOUT_SECONDS, volumes={"/data": volume},
)
def run_one_evaluation(
    audits: dict[str, dict], holdout_manifest_sha256: str,
    spike_manifest_sha256: str, ablation_manifest_sha256: str,
    code_sha256: dict[str, str],
) -> dict:
    """Retrain one missing fixed arm, gate it on validation, then score holdout."""
    import sklearn
    import torch
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
    from torch.nn import functional as torch_functional

    from models import DirectJoint, MultiGateMixtureOfExperts

    if projected_requested_resource_usd() >= MAX_ESTIMATED_COMPUTE_USD:
        raise ValueError("Projected requested-resource compute exceeds the budget")
    started = time.perf_counter()
    torch.set_num_threads(2)
    original, _ = read_sample(training_sample(LARGE_SAMPLE_ROWS))
    splits, boundaries = split_impressions(original)
    evaluation = spike.ordered_evaluation_fingerprint(LARGE_SAMPLE_PATH, boundaries[0])
    spike.validate_spike_inputs(audits, evaluation, boundaries, splits)
    reference = ablation.verify_reference_alignment(
        ablation.REFERENCE_VOLUME, spike_manifest_sha256,
        audits["sampling"], splits, code_sha256,
    )
    verify_ablation_validation_context(
        ablation_manifest_sha256, splits["validation"],
        audits["source"]["source_gzip_sha256"],
    )
    holdout_rows, holdout_manifest = read_locked_holdout(
        holdout_manifest_sha256, audits["source"]["source_gzip_sha256"], boundaries[1]
    )
    reference_index = spike.load_spike_index(
        ablation.REFERENCE_VOLUME, ablation.REFERENCE_CONFIG_SHA256
    )
    ablation_index = spike.load_spike_index(ABLATION_VOLUME, ABLATION_CONFIG_SHA256)
    expanded = TrainingSample(
        Path(audits["sampling"]["additional_train_volume_path"]),
        audits["sampling"]["additional_train_gzip_sha256"],
        audits["sampling"]["additional_train_rows"], LARGE_SEEDS, Path(),
    )
    additional, _ = read_sample(expanded)
    if any(row.timestamp >= boundaries[0] for row in additional):
        raise ValueError("Expanded training rows cross the original cutoff")
    splits["train"].extend(additional)
    if len(splits["train"]) != 3_000_000:
        raise ValueError("Expanded training row count changed")
    vocabulary = fit_vocabulary(splits["train"])
    if vocabulary.size != reference["vocabulary_size"]:
        raise ValueError("Training vocabulary changed")
    tensors = {}
    for split_name, members in (
        ("train", splits["train"]), ("validation", splits["validation"]),
        ("holdout", holdout_rows),
    ):
        encoded, unknown_counts = encode_impressions(members, vocabulary)
        if split_name != "holdout":
            if unknown_counts != reference["splits"][split_name]["unknown_category_counts"]:
                raise ValueError(f"{split_name} vocabulary mapping changed")
        tensors[split_name] = (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor([row.click for row in members], dtype=torch.float32),
            torch.tensor([row.joint for row in members], dtype=torch.float32),
        )
    del original, additional

    config = {
        "experiment": "locked same-period unused-row holdout",
        "arms": list(ARMS), "seeds": list(LARGE_SEEDS),
        "training_rows": len(splits["train"]),
        "validation_rows": len(splits["validation"]),
        "holdout_rows": len(holdout_rows),
        "features": list(FEATURE_FIELDS),
        "source_revision": SOURCE_REVISION,
        "source_gzip_sha256": audits["source"]["source_gzip_sha256"],
        "original_sample_gzip_sha256": LARGE_SAMPLE_SHA256,
        "additional_train_gzip_sha256": audits["sampling"]["additional_train_gzip_sha256"],
        "original_evaluation_rows_sha256": evaluation[0],
        "split_boundaries_seconds": list(boundaries),
        "holdout_manifest_sha256": holdout_manifest_sha256,
        "holdout_gzip_sha256": holdout_manifest["holdout_gzip_sha256"],
        "holdout_ordered_ordinals_sha256": holdout_manifest["holdout_ordered_ordinals_sha256"],
        "spike_manifest_sha256": spike_manifest_sha256,
        "ablation_manifest_sha256": ablation_manifest_sha256,
        "code_sha256": code_sha256,
        "hyperparameters": reference["hyperparameters"],
        "checkpoint_selection": reference["checkpoint_selection"],
        "predeclared_primary": (
            "mean joint average_precision over paired seeds; MMoE click weight 0.25 "
            "vs weight 1 and direct joint"
        ),
        "predeclared_guardrail": "mean joint LogLoss no worse than either control",
        "reproduction_tolerance": REPRODUCTION_TOLERANCE,
        "packages": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "scikit_learn": sklearn.__version__},
        "resources": reference["resources"],
        "estimated_max_requested_resource_compute_usd": projected_requested_resource_usd(),
        "actual_billing_verified": False,
    }
    config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    run_directory = VOLUME_ROOT / config_sha256[:16]
    run_directory.mkdir(parents=True, exist_ok=True)
    manifest_path = run_directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["config_sha256"] != config_sha256 or manifest["config"] != config:
            raise ValueError("Existing holdout evaluation manifest differs")
    else:
        spike.atomic_write_json(manifest_path, {
            "config_sha256": config_sha256,
            "config": config,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "unused late-window rows from the pinned source, not future traffic",
        })
        volume.commit()
    index = spike.load_spike_index(run_directory, config_sha256)
    if set(index["completed"]) - EXPECTED_RUN_KEYS:
        raise ValueError("Holdout evaluation index has an unexpected arm or seed")
    if index["status"] == "complete" and set(index["completed"]) != EXPECTED_RUN_KEYS:
        raise ValueError("Holdout evaluation index claims missing runs")
    pending = next(
        ((arm, seed) for arm, seed in RUN_ORDER if f"{arm}_seed_{seed}" not in index["completed"]),
        None,
    )
    if pending is None:
        return {"status": "complete", "new_runs": 0, "config_sha256": config_sha256,
                "volume_path": str(run_directory)}
    arm, seed = pending
    model_name = "direct_joint_mlp" if arm == "direct_joint_mlp" else "mmoe_3_experts"
    click_weight = 0.25 if arm == "mmoe_click_weight_0p25" else 1.0
    torch.manual_seed(seed)
    if model_name == "direct_joint_mlp":
        model = DirectJoint(vocabulary.size, len(FEATURE_FIELDS))
    else:
        model = MultiGateMixtureOfExperts(vocabulary.size, len(FEATURE_FIELDS))
    for embedding in model.modules():
        if isinstance(embedding, torch.nn.Embedding) and (
            embedding.padding_idx != 0 or torch.any(embedding.weight[0] != 0)
        ):
            raise AssertionError("Unknown category embedding must stay zero")
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    generator = torch.Generator().manual_seed(seed)

    def predict(split_name: str) -> tuple[list[float] | None, list[float]]:
        feature_tensor = tensors[split_name][0]
        click_scores = [] if model_name != "direct_joint_mlp" else None
        joint_scores = []
        with torch.inference_mode():
            for offset in range(0, len(feature_tensor), BATCH_SIZE):
                batch = feature_tensor[offset:offset + BATCH_SIZE]
                if model_name == "direct_joint_mlp":
                    joint_probability = model(batch)
                else:
                    click_probability, conditional_probability = model(batch)
                    joint_probability = click_probability * conditional_probability
                    click_scores.extend(click_probability.tolist())
                joint_scores.extend(joint_probability.tolist())
        return click_scores, joint_scores

    best_validation = float("inf")
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    run_started = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        ordering = torch.randperm(len(splits["train"]), generator=generator)
        for offset in range(0, len(ordering), BATCH_SIZE):
            selected = ordering[offset:offset + BATCH_SIZE]
            optimizer.zero_grad()
            if model_name == "direct_joint_mlp":
                joint_probability = model(tensors["train"][0][selected])
                loss = torch_functional.binary_cross_entropy(
                    joint_probability, tensors["train"][2][selected]
                )
            else:
                click_probability, conditional_probability = model(
                    tensors["train"][0][selected]
                )
                joint_probability = click_probability * conditional_probability
                joint_bce = torch_functional.binary_cross_entropy(
                    joint_probability, tensors["train"][2][selected]
                )
                click_bce = torch_functional.binary_cross_entropy(
                    click_probability, tensors["train"][1][selected]
                )
                loss = ablation.combine_task_losses(joint_bce, click_bce, click_weight)
            loss.backward()
            optimizer.step()
        model.eval()
        _, validation_joint = predict("validation")
        validation_bce = float(torch_functional.binary_cross_entropy(
            torch.tensor(validation_joint), tensors["validation"][2]
        ))
        if should_select_joint_checkpoint(validation_bce, best_validation):
            best_validation = validation_bce
            best_epoch = epoch
            best_state = {
                key: parameter.detach().clone()
                for key, parameter in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                break
    if best_state is None:
        raise RuntimeError(f"No checkpoint selected for {arm} seed {seed}")
    model.load_state_dict(best_state)
    model.eval()
    training_seconds = time.perf_counter() - run_started
    validation_click, validation_joint = predict("validation")
    if model_name == "direct_joint_mlp":
        reference_directory = ablation.REFERENCE_VOLUME
        reference_artifacts = reference_index["completed"][f"direct_joint_mlp_seed_{seed}"]
    else:
        reference_directory = ABLATION_VOLUME
        reference_artifacts = ablation_index["completed"][ablation.run_key(click_weight, seed)]
    reproduction = verify_reproduced_validation(
        reference_directory, reference_artifacts, best_epoch,
        validation_joint, validation_click,
    )
    holdout_click, holdout_joint = predict("holdout")
    joint_labels = [row.joint for row in holdout_rows]
    click_labels = [row.click for row in holdout_rows]

    def binary_metrics(labels: list[int], probabilities: list[float]) -> dict[str, float]:
        return {
            "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
            "average_precision": float(average_precision_score(labels, probabilities)),
            "brier_score": float(brier_score_loss(labels, probabilities)),
            "ece_10_bins": expected_calibration_error(labels, probabilities),
        }

    run_seconds = time.perf_counter() - run_started
    remote_seconds = time.perf_counter() - started
    metrics = {
        "arm": arm, "seed": seed,
        "config_sha256": config_sha256,
        "holdout_manifest_sha256": holdout_manifest_sha256,
        "holdout_gzip_sha256": holdout_manifest["holdout_gzip_sha256"],
        "training_rows": len(splits["train"]),
        "validation_rows": len(splits["validation"]),
        "holdout_rows": len(holdout_rows),
        "best_epoch": best_epoch,
        "epochs_ran": epoch,
        "validation_reproduction": reproduction,
        "holdout_joint": binary_metrics(joint_labels, holdout_joint),
        "holdout_click": (
            binary_metrics(click_labels, holdout_click) if holdout_click is not None else None
        ),
        "top_k": {
            "1_percent": ablation.top_k_capture(joint_labels, holdout_joint, 0.01),
            "5_percent": ablation.top_k_capture(joint_labels, holdout_joint, 0.05),
        },
        "training_seconds": training_seconds,
        "run_wall_seconds": run_seconds,
        "remote_wall_seconds_before_archive": remote_seconds,
        "estimated_compute_usd_before_archive": remote_seconds * (
            spike.SPIKE_CPU_CORES * spike.SPIKE_CPU_USD_PER_CORE_SECOND
            + spike.SPIKE_MEMORY_MIB / 1024 * spike.SPIKE_MEMORY_USD_PER_GIB_SECOND
        ),
        "estimated_compute_scope": (
            "requested resources through metric calculation, excluding artifact writes "
            "and volume commit"
        ),
        "process_peak_rss_mib_at_run_end": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        ),
    }
    key = f"{arm}_seed_{seed}"
    metric_name = f"{key}_metrics.json"
    prediction_name = f"{key}_predictions.tsv.gz"
    metric_hash = spike.atomic_write_json(run_directory / metric_name, metrics)
    prediction_hash = spike.atomic_write_tsv_gzip(
        run_directory / prediction_name,
        ("row_index", "joint_probability", "click_probability"),
        ((index_number, repr(joint_score),
          repr(holdout_click[index_number]) if holdout_click is not None else "")
         for index_number, joint_score in enumerate(holdout_joint)),
    )
    index["completed"][key] = {
        "metrics": {"path": metric_name, "sha256": metric_hash},
        "predictions": {"path": prediction_name, "sha256": prediction_hash},
    }
    index["status"] = (
        "complete" if set(index["completed"]) == EXPECTED_RUN_KEYS else "in_progress"
    )
    spike.atomic_write_json(run_directory / "index.json", index)
    summary_sha256 = ""
    if index["status"] == "complete":
        summary_sha256 = spike.atomic_write_json(
            run_directory / "summary.json",
            summarize_completed_runs(run_directory, index["completed"]),
        )
    volume.commit()
    elapsed_seconds = time.perf_counter() - started
    return {
        "status": index["status"],
        "config_sha256": config_sha256,
        "volume_path": str(run_directory),
        "completed_runs": sorted(index["completed"]),
        "new_runs": 1,
        "summary_sha256": summary_sha256,
        "remote_wall_seconds": elapsed_seconds,
        "estimated_compute_usd_requested_resources": elapsed_seconds * (
            spike.SPIKE_CPU_CORES * spike.SPIKE_CPU_USD_PER_CORE_SECOND
            + spike.SPIKE_MEMORY_MIB / 1024 * spike.SPIKE_MEMORY_USD_PER_GIB_SECOND
        ),
        "estimated_compute_scope": (
            "requested resources times full remote function wall time, including "
            "artifact writes and volume commit"
        ),
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "modal_task_id": os.environ.get("MODAL_TASK_ID", "unavailable"),
        "actual_billing_verified": False,
    }


@app.local_entrypoint()
def evaluate(holdout_manifest_sha256: str, run_limit: int = 1) -> None:
    """Run one fixed seed first, then resume the remaining arms after inspection."""
    if not 1 <= run_limit <= len(RUN_ORDER):
        raise ValueError("Run limit is outside the fixed arm/seed count")
    if projected_requested_resource_usd() >= MAX_ESTIMATED_COMPUTE_USD:
        raise ValueError("Projected requested-resource compute exceeds the budget")
    audits = {
        "sampling": json.loads(spike.SPIKE_SAMPLING_PATH.read_text(encoding="utf-8")),
        "source": json.loads(spike.SOURCE_AUDIT_PATH.read_text(encoding="utf-8")),
        "sample": json.loads(DATA_AUDIT_PATH.read_text(encoding="utf-8")),
    }
    code_sha256 = {
        name: sha256_file(ROOT / name)
        for name in (
            "evaluate_holdout.py", "click_loss_ablation.py", "spike.py",
            "train.py", "models.py", "holdout.py", "pilot.py",
        )
    }
    spike_manifest_sha256 = sha256_file(ablation.REFERENCE_LOCAL_MANIFEST)
    ablation_manifest_sha256 = sha256_file(ABLATION_LOCAL_MANIFEST)
    for _ in range(run_limit):
        status = run_one_evaluation.remote(
            audits, holdout_manifest_sha256, spike_manifest_sha256,
            ablation_manifest_sha256, code_sha256,
        )
        status["invocation_utc"] = datetime.now(timezone.utc).isoformat()
        STATUS_PATH.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
        print(json.dumps(status, indent=2, sort_keys=True))
        if status["status"] == "complete":
            break
