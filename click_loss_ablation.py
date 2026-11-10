"""Compare auxiliary click-loss weights on the fixed three-million-row MMoE study."""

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

import spike
from train import (
    BATCH_SIZE, DATA_AUDIT_PATH, FEATURE_FIELDS, LARGE_SAMPLE_PATH,
    LARGE_SAMPLE_ROWS, LARGE_SAMPLE_SHA256, LARGE_SEEDS, LEARNING_RATE,
    MAX_EPOCHS, PATIENCE, SOURCE_REVISION, WEIGHT_DECAY, Impression,
    TrainingSample, encode_impressions, expected_calibration_error,
    fit_vocabulary, read_sample, should_select_joint_checkpoint,
    split_impressions, summarize_metric_runs, training_sample,
)

ROOT = Path(__file__).resolve().parent
WEIGHTS = (1.0, 0.0, 0.25)
RUN_ORDER = tuple((weight, seed) for weight in WEIGHTS for seed in LARGE_SEEDS)
EXPECTED_RUN_KEYS = frozenset(
    f"click_weight_{format(weight, 'g').replace('.', 'p')}_seed_{seed}"
    for weight, seed in RUN_ORDER
)
VOLUME_ROOT = Path("/data/click_loss_ablation")
REFERENCE_CONFIG_SHA256 = "16367838e41322d78a5a09cbffeab2739a88a0ea25e2d5ddd845a87947a7a1e5"
REFERENCE_VOLUME = spike.SPIKE_VOLUME_ROOT / REFERENCE_CONFIG_SHA256[:16]
REFERENCE_LOCAL_MANIFEST = (
    ROOT / "results" / "spike_3m" / REFERENCE_CONFIG_SHA256[:16] / "manifest.json"
)
STATUS_PATH = ROOT / "results" / "click_loss_ablation_status.json"

app = modal.App("ad-multitask-ranking-click-loss-ablation")
volume = spike.volume
image = spike.image.add_local_python_source("spike")


def weight_key(click_weight: float) -> str:
    if click_weight not in WEIGHTS:
        raise ValueError(f"Unsupported click-loss weight: {click_weight}")
    return format(click_weight, "g")


def run_key(click_weight: float, seed: int) -> str:
    if seed not in LARGE_SEEDS:
        raise ValueError(f"Unsupported training seed: {seed}")
    return f"click_weight_{weight_key(click_weight).replace('.', 'p')}_seed_{seed}"


def combine_task_losses(joint_loss, click_loss, click_weight: float):
    """Keep the archived unit-weight operation unchanged."""
    weight_key(click_weight)
    if click_weight == 0:
        return joint_loss
    if click_weight == 1:
        return joint_loss + click_loss
    return joint_loss + click_weight * click_loss


def factorized_joint_probability(click_probability, conditional_probability):
    return click_probability * conditional_probability


def top_k_capture(labels: list[int], scores: list[float], fraction: float) -> dict:
    if len(labels) != len(scores) or not labels or any(label not in (0, 1) for label in labels):
        raise ValueError("Top-K labels and scores must be aligned binary rows")
    if fraction not in (0.01, 0.05):
        raise ValueError("Unsupported top-K fraction")
    if any(not math.isfinite(score) for score in scores):
        raise ValueError("Top-K scores must be finite")
    count = math.ceil(len(labels) * fraction)
    ranking = sorted(range(len(labels)), key=lambda index: (-scores[index], index))
    captured = sum(labels[index] for index in ranking[:count])
    positives = sum(labels)
    prevalence = positives / len(labels)
    return {
        "k": count,
        "positives_captured": captured,
        "precision": captured / count,
        "recall": captured / positives if positives else 0.0,
        "lift_vs_prevalence": captured / count / prevalence if positives else 0.0,
    }


def verify_reference_alignment(
    reference_directory: Path, expected_manifest_sha256: str,
    sampling: dict, splits: dict[str, list[Impression]],
    code_sha256: dict[str, str],
) -> dict:
    """Match every ordered validation row to the archived scale-spike context."""
    manifest_path = reference_directory / "manifest.json"
    spike.verify_artifact(manifest_path, expected_manifest_sha256)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["config_sha256"] != REFERENCE_CONFIG_SHA256:
        raise ValueError("Reference scale-spike configuration changed")
    reference = manifest["config"]
    expected = {
        "source_revision": SOURCE_REVISION,
        "source_gzip_sha256": sampling["source_gzip_sha256"],
        "original_sample_gzip_sha256": LARGE_SAMPLE_SHA256,
        "additional_train_gzip_sha256": sampling["additional_train_gzip_sha256"],
        "original_evaluation_rows_sha256": sampling["original_evaluation_rows_sha256"],
        "split_boundaries_seconds": sampling["split_boundaries_seconds"],
        "features": list(FEATURE_FIELDS),
    }
    for field, expected_value in expected.items():
        if reference[field] != expected_value:
            raise ValueError(f"Reference scale-spike {field} differs")
    for module_name in ("models.py", "train.py", "spike.py"):
        if reference["code_sha256"][module_name] != code_sha256[module_name]:
            raise ValueError(f"Reference model code changed: {module_name}")
    context_path = reference_directory / "evaluation_rows.tsv.gz"
    spike.verify_artifact(context_path, manifest["evaluation_rows_tsv_gzip_sha256"])
    validation_rows = splits["validation"]
    seen_validation = 0
    seen_test = 0
    with gzip.open(context_path, "rt", encoding="utf-8", newline="") as source:
        for record in csv.DictReader(source, delimiter="\t"):
            if record["split"] == "test":
                seen_test += 1
                continue
            if record["split"] != "validation" or seen_validation >= len(validation_rows):
                raise ValueError("Reference evaluation split or row count changed")
            row = validation_rows[seen_validation]
            if (
                int(record["row_index"]) != seen_validation
                or int(record["timestamp"]) != row.timestamp
                or int(record["click"]) != row.click
                or int(record["joint"]) != row.joint
                or tuple(record[field] for field in FEATURE_FIELDS) != row.categories
            ):
                raise ValueError(f"Reference validation row order changed at {seen_validation}")
            seen_validation += 1
    if seen_validation != len(validation_rows) or seen_test != len(splits["test"]):
        raise ValueError("Reference evaluation row counts changed")
    return reference


def compare_reference_predictions(
    reference_directory: Path, reference_artifacts: dict,
    new_metrics: dict, click_scores: list[float], joint_scores: list[float],
) -> dict[str, object]:
    """Refuse a unit-weight rerun that no longer reproduces the saved model."""
    if len(click_scores) != len(joint_scores):
        raise ValueError("New click and joint prediction counts differ")
    metric_artifact = reference_artifacts["metrics"]
    metric_path = reference_directory / metric_artifact["path"]
    spike.verify_artifact(metric_path, metric_artifact["sha256"])
    archived_metrics = json.loads(metric_path.read_text(encoding="utf-8"))
    prediction_artifact = reference_artifacts["predictions"]
    prediction_path = reference_directory / prediction_artifact["path"]
    spike.verify_artifact(prediction_path, prediction_artifact["sha256"])
    max_click_difference = 0.0
    max_joint_difference = 0.0
    first_differing_row_index = None
    row_count = 0
    with gzip.open(prediction_path, "rt", encoding="utf-8", newline="") as source:
        for record in csv.DictReader(source, delimiter="\t"):
            if record["split"] != "validation":
                continue
            if int(record["row_index"]) != row_count or row_count >= len(joint_scores):
                raise ValueError("Reference prediction row order changed")
            click_difference = abs(
                float(record["click_probability"]) - click_scores[row_count]
            )
            joint_difference = abs(
                float(record["joint_probability"]) - joint_scores[row_count]
            )
            max_click_difference = max(max_click_difference, click_difference)
            max_joint_difference = max(max_joint_difference, joint_difference)
            if first_differing_row_index is None and max(
                click_difference, joint_difference
            ) > 1e-6:
                first_differing_row_index = row_count
            row_count += 1
    if row_count != len(joint_scores):
        raise ValueError("Reference prediction row count changed")
    new_epochs = {
        row["epoch"]: row["validation_joint_bce"]
        for row in new_metrics["epoch_history"]
    }
    archived_epochs = {
        row["epoch"]: row["validation_joint_bce"]
        for row in archived_metrics["epoch_history"]
    }
    comparison = [{
        "epoch": epoch,
        "new_validation_joint_bce": new_epochs.get(epoch),
        "archived_validation_joint_bce": archived_epochs.get(epoch),
    } for epoch in sorted(new_epochs.keys() | archived_epochs.keys())]
    diagnostics = {
        "maximum_absolute_click_difference": max_click_difference,
        "maximum_absolute_joint_difference": max_joint_difference,
        "first_tolerance_exceeding_validation_row_index": first_differing_row_index,
        "new_best_epoch": new_metrics["best_epoch"],
        "archived_best_epoch": archived_metrics["best_epoch"],
        "per_epoch_joint_validation_bce": comparison,
    }
    if max(max_click_difference, max_joint_difference) > 1e-6:
        raise ValueError(
            "Unit click-loss weight did not reproduce archived predictions: "
            + json.dumps(diagnostics, sort_keys=True)
        )
    return diagnostics


def prepare_ablation_record(
    run_directory: Path, config_sha256: str, config: dict,
    validation_rows: list[Impression],
) -> dict:
    run_directory.mkdir(parents=True, exist_ok=True)
    manifest_path = run_directory / "manifest.json"
    context_path = run_directory / "validation_rows.tsv.gz"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["config_sha256"] != config_sha256 or manifest["config"] != config:
            raise ValueError("Existing click-loss ablation manifest differs")
        spike.verify_artifact(context_path, manifest["validation_rows_sha256"])
    else:
        context_hash = spike.atomic_write_tsv_gzip(
            context_path,
            ("row_index", "timestamp", "click", "joint", *FEATURE_FIELDS),
            ((index, row.timestamp, row.click, row.joint, *row.categories)
             for index, row in enumerate(validation_rows)),
        )
        spike.atomic_write_json(manifest_path, {
            "config_sha256": config_sha256,
            "config": config,
            "validation_rows_sha256": context_hash,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "fixed logged-impression validation only; no test evaluation",
        })
        volume.commit()
    index = spike.load_spike_index(run_directory, config_sha256)
    if set(index["completed"]) - EXPECTED_RUN_KEYS:
        raise ValueError("Ablation index contains an unexpected weight or seed")
    if index["status"] == "complete" and set(index["completed"]) != EXPECTED_RUN_KEYS:
        raise ValueError("Ablation index claims completion with missing runs")
    return index


def summarize_ablation_runs(run_directory: Path, completed: dict) -> dict:
    variants = {}
    for click_weight in WEIGHTS:
        runs = {
            str(seed): json.loads(
                (run_directory / completed[run_key(click_weight, seed)]["metrics"]["path"])
                .read_text(encoding="utf-8")
            )
            for seed in LARGE_SEEDS
        }
        variants[weight_key(click_weight)] = {
            "runs": {seed: {
                "validation_click": run["validation_click"],
                "validation_joint": run["validation_joint"],
                "top_k": run["top_k"],
                "best_epoch": run["best_epoch"],
                "training_seconds": run["training_seconds"],
            } for seed, run in runs.items()},
            "aggregate": summarize_metric_runs([
                {"validation_click": run["validation_click"],
                 "validation_joint": run["validation_joint"]}
                for run in runs.values()
            ]),
        }
    return {
        "variants": variants,
        "primary_metric": "validation joint average_precision",
        "checkpoint_metric": "validation joint BCE with improvement tolerance > 0.00001",
        "probability_guardrail": "validation joint log_loss",
        "top_k_scope": "descriptive on fixed validation rows and three training seeds",
        "selection_scope": "exploratory; validation also selects checkpoints and weights",
        "lambda_zero_scope": "click and conditional heads are not identified by click labels",
    }


@app.function(
    image=image, cpu=spike.SPIKE_CPU_CORES, memory=spike.SPIKE_MEMORY_MIB,
    timeout=spike.SPIKE_TIMEOUT_SECONDS, volumes={"/data": volume},
)
def run_click_loss_ablation(
    audits: dict[str, dict], code_sha256: dict[str, str],
    reference_manifest_sha256: str, max_new_runs: int,
) -> dict:
    """Run at most the requested number of new weight-seed jobs, then commit each."""
    import sklearn
    import torch
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
    from torch.nn import functional as torch_functional

    from models import MultiGateMixtureOfExperts

    if not 1 <= max_new_runs <= len(RUN_ORDER):
        raise ValueError("Ablation run limit is outside the weight/seed count")
    sampling = audits["sampling"]
    source_audit = audits["source"]
    started = time.perf_counter()
    torch.set_num_threads(2)
    original, _ = read_sample(training_sample(LARGE_SAMPLE_ROWS))
    splits, boundaries = split_impressions(original)
    evaluation = spike.ordered_evaluation_fingerprint(LARGE_SAMPLE_PATH, boundaries[0])
    spike.validate_spike_inputs(audits, evaluation, boundaries, splits)
    reference = verify_reference_alignment(
        REFERENCE_VOLUME, reference_manifest_sha256, sampling, splits, code_sha256,
    )
    reference_index = spike.load_spike_index(
        REFERENCE_VOLUME, REFERENCE_CONFIG_SHA256
    )
    extra_sample = TrainingSample(
        Path(sampling["additional_train_volume_path"]),
        sampling["additional_train_gzip_sha256"],
        sampling["additional_train_rows"], LARGE_SEEDS, Path(),
    )
    additional, _ = read_sample(extra_sample)
    if any(row.timestamp >= boundaries[0] for row in additional):
        raise ValueError("Expanded training data crosses the original time cutoff")
    splits["train"].extend(additional)
    if len(splits["train"]) != sampling["expanded_train_rows"]:
        raise ValueError("Expanded training row count changed")
    vocabulary = fit_vocabulary(splits["train"])
    if vocabulary.size != reference["vocabulary_size"]:
        raise ValueError("Training vocabulary differs from the archived run")
    features = {}
    clicks = {}
    joints = {}
    for split_name in ("train", "validation"):
        members = splits[split_name]
        encoded, unknown_counts = encode_impressions(members, vocabulary)
        if unknown_counts != reference["splits"][split_name]["unknown_category_counts"]:
            raise ValueError(f"{split_name} category mapping changed")
        features[split_name] = torch.tensor(encoded, dtype=torch.long)
        clicks[split_name] = torch.tensor([row.click for row in members], dtype=torch.float32)
        joints[split_name] = torch.tensor([row.joint for row in members], dtype=torch.float32)
    del original, additional

    config = {
        "experiment": "fixed-data mmoe auxiliary click-loss ablation",
        "weights": [weight_key(weight) for weight in WEIGHTS],
        "seeds": list(LARGE_SEEDS),
        "training_rows": len(splits["train"]),
        "validation_rows": len(splits["validation"]),
        "features": list(FEATURE_FIELDS),
        "source_revision": SOURCE_REVISION,
        "source_gzip_sha256": source_audit["source_gzip_sha256"],
        "original_sample_gzip_sha256": LARGE_SAMPLE_SHA256,
        "additional_train_gzip_sha256": sampling["additional_train_gzip_sha256"],
        "original_evaluation_rows_sha256": evaluation[0],
        "reference_config_sha256": REFERENCE_CONFIG_SHA256,
        "reference_manifest_sha256": reference_manifest_sha256,
        "code_sha256": code_sha256,
        "split_boundaries_seconds": list(boundaries),
        "label_definition": reference["label_definition"],
        "model": "mmoe_3_experts",
        "output_factorization": "click_times_conditional",
        "loss": "joint_bce + click_weight * click_bce",
        "hyperparameters": reference["hyperparameters"],
        "checkpoint_selection": reference["checkpoint_selection"],
        "validation_only": True,
        "packages": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "scikit_learn": sklearn.__version__},
        "resources": reference["resources"],
        "cost_estimate_basis": reference["cost_estimate_basis"],
    }
    config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    run_directory = VOLUME_ROOT / config_sha256[:16]
    index = prepare_ablation_record(
        run_directory, config_sha256, config, splits["validation"],
    )
    validation_click_labels = [row.click for row in splits["validation"]]
    validation_joint_labels = [row.joint for row in splits["validation"]]

    def predict_validation(model):
        click_scores = []
        joint_scores = []
        with torch.inference_mode():
            for offset in range(0, len(splits["validation"]), BATCH_SIZE):
                click_probability, conditional_probability = model(
                    features["validation"][offset:offset + BATCH_SIZE]
                )
                click_scores.extend(click_probability.tolist())
                joint_scores.extend(factorized_joint_probability(
                    click_probability, conditional_probability
                ).tolist())
        return click_scores, joint_scores

    def score_binary(labels, probabilities):
        return {
            "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
            "average_precision": float(average_precision_score(labels, probabilities)),
            "brier_score": float(brier_score_loss(labels, probabilities)),
            "ece_10_bins": expected_calibration_error(labels, probabilities),
        }

    def fit_one(click_weight, seed):
        torch.manual_seed(seed)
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
        best_validation = float("inf")
        best_epoch = 0
        best_state = None
        stale_epochs = 0
        history = []
        run_started = time.perf_counter()
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            ordering = torch.randperm(len(splits["train"]), generator=generator)
            train_click_sum = 0.0
            train_joint_sum = 0.0
            for offset in range(0, len(ordering), BATCH_SIZE):
                selected = ordering[offset:offset + BATCH_SIZE]
                optimizer.zero_grad()
                click_probability, conditional_probability = model(
                    features["train"][selected]
                )
                joint_probability = factorized_joint_probability(
                    click_probability, conditional_probability
                )
                joint_bce = torch_functional.binary_cross_entropy(
                    joint_probability, joints["train"][selected]
                )
                click_bce = torch_functional.binary_cross_entropy(
                    click_probability, clicks["train"][selected]
                )
                loss = combine_task_losses(joint_bce, click_bce, click_weight)
                loss.backward()
                optimizer.step()
                train_click_sum += click_bce.detach().item() * len(selected)
                train_joint_sum += joint_bce.detach().item() * len(selected)
            model.eval()
            validation_click, validation_joint = predict_validation(model)
            validation_click_metrics = score_binary(
                validation_click_labels, validation_click
            )
            validation_joint_metrics = score_binary(
                validation_joint_labels, validation_joint
            )
            validation_bce = float(torch_functional.binary_cross_entropy(
                torch.tensor(validation_joint), joints["validation"]
            ))
            history.append({
                "epoch": epoch,
                "train_click_bce": train_click_sum / len(splits["train"]),
                "train_joint_bce": train_joint_sum / len(splits["train"]),
                "train_objective_mean": (
                    train_joint_sum + click_weight * train_click_sum
                ) / len(splits["train"]),
                "validation_click_bce": validation_click_metrics["log_loss"],
                "validation_click_average_precision": (
                    validation_click_metrics["average_precision"]
                ),
                "validation_joint_bce": validation_bce,
                "validation_joint_average_precision": (
                    validation_joint_metrics["average_precision"]
                ),
            })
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
            raise RuntimeError(f"No checkpoint selected for weight {click_weight} seed {seed}")
        model.load_state_dict(best_state)
        model.eval()
        training_seconds = time.perf_counter() - run_started
        validation_click, validation_joint = predict_validation(model)
        run_seconds = time.perf_counter() - run_started
        metrics = {
            "click_weight": click_weight,
            "seed": seed,
            "training_rows": len(splits["train"]),
            "validation_rows": len(splits["validation"]),
            "config_sha256": config_sha256,
            "reference_config_sha256": REFERENCE_CONFIG_SHA256,
            "source_gzip_sha256": source_audit["source_gzip_sha256"],
            "code_sha256": code_sha256,
            "output_factorization": "click_times_conditional",
            "click_head_scope": (
                "diagnostic only; not independently identified by click labels"
                if click_weight == 0 else "click-supervised"
            ),
            "best_epoch": best_epoch,
            "epochs_ran": epoch,
            "best_validation_joint_bce": best_validation,
            "epoch_history": history,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "training_seconds": training_seconds,
            "run_wall_seconds": run_seconds,
            "process_peak_rss_mib_at_run_end": (
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            ),
            "estimated_compute_usd_requested_resources": run_seconds * (
                spike.SPIKE_CPU_CORES * spike.SPIKE_CPU_USD_PER_CORE_SECOND
                + spike.SPIKE_MEMORY_MIB / 1024 * spike.SPIKE_MEMORY_USD_PER_GIB_SECOND
            ),
            "validation_click": score_binary(validation_click_labels, validation_click),
            "validation_joint": score_binary(validation_joint_labels, validation_joint),
            "top_k": {
                "1_percent": top_k_capture(validation_joint_labels, validation_joint, 0.01),
                "5_percent": top_k_capture(validation_joint_labels, validation_joint, 0.05),
            },
        }
        return metrics, validation_click, validation_joint

    new_runs = 0
    for click_weight, seed in RUN_ORDER:
        key = run_key(click_weight, seed)
        if key in index["completed"]:
            continue
        if new_runs >= max_new_runs:
            break
        metrics, click_scores, joint_scores = fit_one(click_weight, seed)
        if click_weight == 1:
            reference_key = f"mmoe_3_experts_seed_{seed}"
            metrics["reference_reproduction"] = compare_reference_predictions(
                REFERENCE_VOLUME,
                reference_index["completed"][reference_key],
                metrics, click_scores, joint_scores,
            )
        metric_name = f"{key}_metrics.json"
        prediction_name = f"{key}_predictions.tsv.gz"
        metric_hash = spike.atomic_write_json(run_directory / metric_name, metrics)
        prediction_hash = spike.atomic_write_tsv_gzip(
            run_directory / prediction_name,
            ("split", "row_index", "joint_probability", "click_probability"),
            (("validation", index_number, repr(joint_score), repr(click_scores[index_number]))
             for index_number, joint_score in enumerate(joint_scores)),
        )
        index["completed"][key] = {
            "metrics": {"path": metric_name, "sha256": metric_hash},
            "predictions": {"path": prediction_name, "sha256": prediction_hash},
        }
        index["status"] = (
            "complete" if set(index["completed"]) == EXPECTED_RUN_KEYS
            else "in_progress"
        )
        spike.atomic_write_json(run_directory / "index.json", index)
        volume.commit()
        new_runs += 1
    summary_sha256 = ""
    if index["status"] == "complete":
        summary = summarize_ablation_runs(run_directory, index["completed"])
        summary_sha256 = spike.atomic_write_json(run_directory / "summary.json", summary)
        volume.commit()
    elapsed_seconds = time.perf_counter() - started
    return {
        "config_sha256": config_sha256,
        "volume_path": str(run_directory),
        "status": index["status"],
        "completed_runs": sorted(index["completed"]),
        "new_runs_this_invocation": new_runs,
        "summary_sha256": summary_sha256,
        "remote_wall_seconds": elapsed_seconds,
        "estimated_compute_usd_requested_resources": elapsed_seconds * (
            spike.SPIKE_CPU_CORES * spike.SPIKE_CPU_USD_PER_CORE_SECOND
            + spike.SPIKE_MEMORY_MIB / 1024 * spike.SPIKE_MEMORY_USD_PER_GIB_SECOND
        ),
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "modal_task_id": os.environ.get("MODAL_TASK_ID", "unavailable"),
        "actual_billing_verified": False,
    }


@app.local_entrypoint()
def ablate(run_limit: int = 1) -> None:
    """Run one seed first; repeat with a higher limit after inspecting its status."""
    sampling = json.loads(spike.SPIKE_SAMPLING_PATH.read_text(encoding="utf-8"))
    source_audit = json.loads(spike.SOURCE_AUDIT_PATH.read_text(encoding="utf-8"))
    sample_audit = json.loads(DATA_AUDIT_PATH.read_text(encoding="utf-8"))
    with REFERENCE_LOCAL_MANIFEST.open("rb") as reference_file:
        reference_manifest_sha256 = hashlib.file_digest(reference_file, "sha256").hexdigest()
    code_sha256 = {}
    for module_name in ("click_loss_ablation.py", "spike.py", "train.py", "models.py"):
        with (ROOT / module_name).open("rb") as module_file:
            code_sha256[module_name] = hashlib.file_digest(module_file, "sha256").hexdigest()
    status = run_click_loss_ablation.remote(
        {"sampling": sampling, "source": source_audit, "sample": sample_audit},
        code_sha256, reference_manifest_sha256, run_limit,
    )
    status["invocation_utc"] = datetime.now(timezone.utc).isoformat()
    STATUS_PATH.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps(status, indent=2, sort_keys=True))
