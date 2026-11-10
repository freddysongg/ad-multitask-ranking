"""Run a fixed-evaluation spike while preserving historical control code.

The training recipes intentionally match the existing control without altering it.
"""

# pylint: disable=duplicate-code

import csv
import gzip
import hashlib
import io
import json
import os
import resource
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import modal

from train import (
    BATCH_SIZE, CONTROL_RECIPES, DATA_AUDIT_PATH, FEATURE_FIELDS,
    LARGE_SAMPLE_PATH, LARGE_SAMPLE_ROWS, LARGE_SAMPLE_SHA256, LARGE_SEEDS,
    LEARNING_RATE, MAX_EPOCHS, PATIENCE, SOURCE_REVISION, WEIGHT_DECAY,
    Impression, TrainingSample, encode_impressions, expected_calibration_error,
    fit_vocabulary, read_sample, should_select_joint_checkpoint, split_impressions,
    summarize_metric_runs, training_sample,
)

SPIKE_SAMPLING_PATH = Path(__file__).resolve().parent / "results" / "train_3m_sampling.json"
SOURCE_AUDIT_PATH = Path(__file__).resolve().parent / "results" / "source_validity_audit.json"
SPIKE_VOLUME_ROOT = Path("/data/spike_3m")
SPIKE_CPU_CORES = 2.0
SPIKE_MEMORY_MIB = 16_384
SPIKE_TIMEOUT_SECONDS = 7_200
SPIKE_CPU_USD_PER_CORE_SECOND = 0.0000131
SPIKE_MEMORY_USD_PER_GIB_SECOND = 0.00000222
SPIKE_RUN_KEYS = frozenset(
    f"{model_name}_seed_{seed}"
    for model_name in CONTROL_RECIPES for seed in LARGE_SEEDS
)

app = modal.App("ad-multitask-ranking-scale-spike")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("scikit-learn==1.9.1")
    .uv_pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .add_local_python_source("models", "train")
)

def ordered_evaluation_fingerprint(sample_path: Path, train_cutoff: int) -> tuple[str, int]:
    """Hash the original evaluation rows in their saved TSV order."""
    digest = hashlib.sha256()
    evaluation_rows = 0
    with gzip.open(sample_path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.reader(source, delimiter="\t")
        header = next(reader)
        timestamp_position = header.index("timestamp")
        for row in reader:
            if int(row[timestamp_position]) >= train_cutoff:
                digest.update("\t".join(row).encode("utf-8") + b"\n")
                evaluation_rows += 1
    return digest.hexdigest(), evaluation_rows


def validate_spike_inputs(
    audits: dict[str, dict[str, object]], evaluation: tuple[str, int],
    boundaries: tuple[int, int], splits: dict[str, list[Impression]],
) -> None:
    """Reject drift between the fixed evaluation anchor and expanded training data."""
    sampling = audits["sampling"]
    source_audit = audits["source"]
    sample_audit = audits["sample"]
    evaluation_sha256, evaluation_rows = evaluation
    expected = {
        "original_sample_gzip_sha256": LARGE_SAMPLE_SHA256,
        "original_sample_rows": LARGE_SAMPLE_ROWS,
        "original_train_rows": sample_audit["splits"]["train"]["rows"],
        "original_evaluation_rows": evaluation_rows,
        "original_evaluation_rows_sha256": evaluation_sha256,
        "expanded_train_rows": 3_000_000,
        "source_gzip_sha256": source_audit["source_gzip_sha256"],
        "source_revision": SOURCE_REVISION,
    }
    for field, expected_value in expected.items():
        if sampling.get(field) != expected_value:
            raise ValueError(f"Spike sampling {field} differs from the verified source")
    if tuple(sampling["split_boundaries_seconds"]) != boundaries:
        raise ValueError("Spike evaluation time cutoffs changed")
    if tuple(sample_audit["split_boundaries_seconds"]) != boundaries:
        raise ValueError("Original data audit time cutoffs changed")
    if sampling["additional_train_rows"] + len(splits["train"]) != 3_000_000:
        raise ValueError("Expanded training count differs from the sampling manifest")
    if sampling["feature_inputs"] != list(FEATURE_FIELDS):
        raise ValueError("Spike feature list differs from the validated context fields")
    if source_audit["published_conversion_count_reconciliation"]["status"] != "unresolved":
        raise ValueError("Unexpected conversion-count interpretation")
    if source_audit["source_revision"] != sample_audit["source_revision"]:
        raise ValueError("Source revisions differ")
    for name in ("train", "validation", "test"):
        expected_split = sample_audit["splits"][name]
        observed = splits[name]
        if (
            len(observed), sum(row.click for row in observed),
            sum(row.joint for row in observed),
        ) != (
            expected_split["rows"], expected_split["click"], expected_split["joint"]
        ):
            raise ValueError(f"Original {name} rows or labels changed")


def atomic_write_bytes(path: Path, contents: bytes) -> str:
    """Replace one artifact only after its full content has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(temporary_fd, "wb") as destination:
            destination.write(contents)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return hashlib.sha256(contents).hexdigest()


def atomic_write_json(path: Path, contents: dict[str, object]) -> str:
    return atomic_write_bytes(
        path, (json.dumps(contents, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )


def atomic_write_tsv_gzip(
    path: Path, header: tuple[str, ...], rows: Iterable[tuple[object, ...]]
) -> str:
    """Write portable tabular evidence without importing ML packages locally."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(temporary_fd, "wb") as destination:
            with gzip.GzipFile(filename="", fileobj=destination, mode="wb", mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text_output:
                    writer = csv.writer(text_output, delimiter="\t", lineterminator="\n")
                    writer.writerow(header)
                    writer.writerows(rows)
        with temporary_path.open("rb") as completed:
            digest = hashlib.file_digest(completed, "sha256").hexdigest()
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return digest


def verify_artifact(path: Path, expected_sha256: str) -> None:
    if not path.is_file():
        raise ValueError(f"Missing spike artifact: {path.name}")
    with path.open("rb") as artifact:
        observed = hashlib.file_digest(artifact, "sha256").hexdigest()
    if observed != expected_sha256:
        raise ValueError(f"Spike artifact hash differs: {path.name}")


def load_spike_index(run_directory: Path, config_sha256: str) -> dict[str, object]:
    index_path = run_directory / "index.json"
    if not index_path.exists():
        return {"config_sha256": config_sha256, "status": "in_progress", "completed": {}}
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index["config_sha256"] != config_sha256:
        raise ValueError("Existing spike run uses different configuration")
    for artifacts in index["completed"].values():
        for artifact in artifacts.values():
            verify_artifact(run_directory / artifact["path"], artifact["sha256"])
    return index


def summarize_saved_spike_runs(
    run_directory: Path, completed: dict[str, object]
) -> dict[str, object]:
    models = {}
    for model_name in CONTROL_RECIPES:
        runs = {
            str(seed): json.loads(
                (run_directory / completed[f"{model_name}_seed_{seed}"]["metrics"]["path"])
                .read_text(encoding="utf-8")
            )
            for seed in LARGE_SEEDS
        }
        models[model_name] = {
            "runs": {
                seed: {
                    "validation_joint": run["validation_joint"],
                    "test_joint": run["test_joint"],
                    "best_epoch": run["best_epoch"],
                    "training_seconds": run["training_seconds"],
                }
                for seed, run in runs.items()
            },
            "aggregate": summarize_metric_runs([
                {"validation_joint": run["validation_joint"],
                 "test_joint": run["test_joint"]}
                for run in runs.values()
            ]),
        }
    return {
        "models": models,
        "primary_comparison": "validation joint average_precision",
        "probability_guardrail": "validation joint log_loss",
        "test_scope": "exploratory; previously viewed fixed slice",
        "seed_variation_scope": (
            "three training seeds on one fixed data sample, not confidence intervals"
        ),
    }


def prepare_spike_record(
    run_directory: Path, config_sha256: str, config: dict[str, object],
    splits: dict[str, list[Impression]], train_user_ids: set[str],
) -> dict[str, object]:
    run_directory.mkdir(parents=True, exist_ok=True)
    context_path = run_directory / "evaluation_rows.tsv.gz"
    manifest_path = run_directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["config_sha256"] != config_sha256 or manifest["config"] != config:
            raise ValueError("Existing spike manifest differs from the current run")
        verify_artifact(context_path, manifest["evaluation_rows_tsv_gzip_sha256"])
    else:
        context_header = (
            "split", "row_index", "timestamp", "click", "conversion", "joint",
            "conversion_delay_seconds", "seen_user_in_train", *FEATURE_FIELDS,
        )
        context_rows = (
            (
                split_name, index, row.timestamp, row.click, row.conversion,
                row.joint,
                row.conversion_timestamp - row.timestamp if row.conversion else -1,
                int(row.uid in train_user_ids), *row.categories,
            )
            for split_name in ("validation", "test")
            for index, row in enumerate(splits[split_name])
        )
        context_sha256 = atomic_write_tsv_gzip(
            context_path, context_header, context_rows
        )
        manifest = {
            "config_sha256": config_sha256,
            "config": config,
            "evaluation_rows_tsv_gzip_sha256": context_sha256,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "artifact_scope": (
                "Saved evaluation rows and predictions support new metrics and slices "
                "on these rows and fields without retraining"
            ),
        }
        atomic_write_json(manifest_path, manifest)
        volume.commit()
    index = load_spike_index(run_directory, config_sha256)
    if set(index["completed"]) - SPIKE_RUN_KEYS:
        raise ValueError("Spike index contains an unexpected model or seed")
    if index["status"] == "complete" and set(index["completed"]) != SPIKE_RUN_KEYS:
        raise ValueError("Spike index claims completion with missing model seeds")
    return index


@app.function(
    image=image, cpu=SPIKE_CPU_CORES, memory=SPIKE_MEMORY_MIB,
    timeout=SPIKE_TIMEOUT_SECONDS, volumes={"/data": volume},
)
def run_scale_spike(
    sampling: dict[str, object], source_audit: dict[str, object],
    sample_audit: dict[str, object], code_sha256: dict[str, str],
    max_new_runs: int,
) -> dict[str, object]:
    """Train against fixed old evaluation rows and persist every completed run."""
    import platform

    import sklearn
    import torch
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
    from torch.nn import functional as torch_functional

    from models import DirectJoint, LinearTwoHead, MultiGateMixtureOfExperts, SharedBottom

    if not 1 <= max_new_runs <= len(CONTROL_RECIPES) * len(LARGE_SEEDS):
        raise ValueError("Spike run limit is outside the model/seed count")
    torch.set_num_threads(2)
    started = time.perf_counter()
    original, _ = read_sample(training_sample(LARGE_SAMPLE_ROWS))
    splits, boundaries = split_impressions(original)
    evaluation_sha256, evaluation_rows = ordered_evaluation_fingerprint(
        LARGE_SAMPLE_PATH, boundaries[0]
    )
    validate_spike_inputs(
        {"sampling": sampling, "source": source_audit, "sample": sample_audit},
        (evaluation_sha256, evaluation_rows), boundaries, splits,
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
    train_user_ids = {row.uid for row in splits["train"]}
    vocabulary = fit_vocabulary(splits["train"])

    features = {}
    clicks = {}
    joints = {}
    split_details = {}
    for split_name, members in splits.items():
        encoded, unknown_counts = encode_impressions(members, vocabulary)
        features[split_name] = torch.tensor(encoded, dtype=torch.long)
        clicks[split_name] = torch.tensor([row.click for row in members], dtype=torch.float32)
        joints[split_name] = torch.tensor([row.joint for row in members], dtype=torch.float32)
        split_details[split_name] = {
            "rows": len(members),
            "click_positive": sum(row.click for row in members),
            "joint_positive": sum(row.joint for row in members),
            "click_prevalence": sum(row.click for row in members) / len(members),
            "joint_prevalence": sum(row.joint for row in members) / len(members),
            "unknown_category_counts": unknown_counts,
            "unknown_category_rates": {
                field: count / len(members) for field, count in unknown_counts.items()
            },
        }
        del encoded
    del additional, original

    config = {
        "experiment": "three-million-row training-only scale spike",
        "code_sha256": code_sha256,
        "source_revision": SOURCE_REVISION,
        "source_gzip_sha256": source_audit["source_gzip_sha256"],
        "source_audit_code_sha256": source_audit["audit_code_sha256"],
        "original_sample_gzip_sha256": LARGE_SAMPLE_SHA256,
        "additional_train_gzip_sha256": sampling["additional_train_gzip_sha256"],
        "sampling_code_sha256": sampling["sampling_code_sha256"],
        "additional_train_volume_path": sampling["additional_train_volume_path"],
        "original_evaluation_rows_sha256": evaluation_sha256,
        "split_boundaries_seconds": list(boundaries),
        "splits": split_details,
        "features": list(FEATURE_FIELDS),
        "feature_timing_scope": (
            "Criteo describes campaign and cat1-cat9 as display context usable for "
            "prediction; anonymization prevents independent proof of construction time"
        ),
        "label_definition": "joint = click * conversion within 30 days after impression",
        "conversion_id_scope": source_audit["published_conversion_count_reconciliation"],
        "evaluation_scope": "retrospective impression-time split on one subsampled month",
        "test_scope": "exploratory; this fixed test slice was viewed in prior runs",
        "primary_comparison": "validation joint average_precision",
        "probability_guardrail": "validation joint log_loss",
        "secondary_metrics": ["brier_score", "ece_10_bins"],
        "checkpoint_selection": "minimum validation joint BCE (LogLoss)",
        "seeds": list(LARGE_SEEDS),
        "model_recipes": CONTROL_RECIPES,
        "hyperparameters": {
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "embedding_dimension": 8,
            "shared_bottom_widths": [64, 32],
            "mmoe_experts": 3,
            "mmoe_expert_width": 32,
        },
        "vocabulary_size": vocabulary.size,
        "vocabulary_field_sizes": {
            field: len(vocabulary.mappings[position])
            for position, field in enumerate(FEATURE_FIELDS)
        },
        "unknown_embedding_strategy": "shared fixed zero index 0",
        "packages": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "scikit_learn": sklearn.__version__,
        },
        "resources": {
            "cpu_cores_requested": SPIKE_CPU_CORES,
            "memory_mib_requested": SPIKE_MEMORY_MIB,
            "function_timeout_seconds": SPIKE_TIMEOUT_SECONDS,
        },
        "cost_estimate_basis": {
            "pricing_url": "https://modal.com/pricing",
            "cpu_usd_per_core_second": SPIKE_CPU_USD_PER_CORE_SECOND,
            "memory_usd_per_gib_second": SPIKE_MEMORY_USD_PER_GIB_SECOND,
            "actual_billing_verified": False,
            "estimate_scope": (
                "requested resources times function wall time; actual usage and "
                "billing may differ"
            ),
        },
    }
    config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    run_directory = SPIKE_VOLUME_ROOT / config_sha256[:16]
    index = prepare_spike_record(
        run_directory, config_sha256, config, splits, train_user_ids
    )
    expected_run_keys = {
        f"{model_name}_seed_{seed}"
        for model_name in CONTROL_RECIPES for seed in LARGE_SEEDS
    }
    if set(index["completed"]) - expected_run_keys:
        raise ValueError("Spike index contains an unexpected model or seed")
    if index["status"] == "complete" and set(index["completed"]) != expected_run_keys:
        raise ValueError("Spike index claims completion with missing model seeds")

    def joint_prediction(model, batch, model_name):
        if model_name == "direct_joint_mlp":
            return None, model(batch)
        click_probability, conditional_probability = model(batch)
        return click_probability, click_probability * conditional_probability

    def predict_partition(model, split_name, model_name):
        click_scores = []
        joint_scores = []
        with torch.inference_mode():
            for offset in range(0, len(splits[split_name]), BATCH_SIZE):
                click_probability, joint_probability = joint_prediction(
                    model, features[split_name][offset:offset + BATCH_SIZE], model_name
                )
                joint_scores.extend(joint_probability.tolist())
                if click_probability is not None:
                    click_scores.extend(click_probability.tolist())
        return click_scores, joint_scores

    def score_partition(split_name, probabilities):
        labels = [row.joint for row in splits[split_name]]
        return {
            "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
            "average_precision": float(average_precision_score(labels, probabilities)),
            "brier_score": float(brier_score_loss(labels, probabilities)),
            "ece_10_bins": expected_calibration_error(labels, probabilities),
        }

    def fit_model(model_name, build_model, seed):
        torch.manual_seed(seed)
        model = build_model()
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
        epoch_history = []
        run_started = time.perf_counter()
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            ordering = torch.randperm(len(splits["train"]), generator=generator)
            epoch_loss_sum = 0.0
            for offset in range(0, len(ordering), BATCH_SIZE):
                selected = ordering[offset:offset + BATCH_SIZE]
                optimizer.zero_grad()
                click_probability, joint_probability = joint_prediction(
                    model, features["train"][selected], model_name
                )
                loss = torch_functional.binary_cross_entropy(
                    joint_probability, joints["train"][selected]
                )
                if CONTROL_RECIPES[model_name] == "click_bce_plus_joint_bce":
                    loss = loss + torch_functional.binary_cross_entropy(
                        click_probability, clicks["train"][selected]
                    )
                loss.backward()
                optimizer.step()
                epoch_loss_sum += loss.detach().item() * len(selected)
            model.eval()
            _, validation_joint = predict_partition(model, "validation", model_name)
            validation_bce = float(torch_functional.binary_cross_entropy(
                torch.tensor(validation_joint), joints["validation"]
            ))
            validation_metrics = score_partition("validation", validation_joint)
            epoch_history.append({
                "epoch": epoch,
                "train_objective_mean": epoch_loss_sum / len(splits["train"]),
                "validation_joint_bce": validation_bce,
                "validation_joint_average_precision": validation_metrics["average_precision"],
                "validation_joint_log_loss": validation_metrics["log_loss"],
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
            raise RuntimeError(f"No checkpoint selected for {model_name} seed {seed}")
        model.load_state_dict(best_state)
        model.eval()
        training_seconds = time.perf_counter() - run_started
        validation_click, validation_joint = predict_partition(
            model, "validation", model_name
        )
        test_click, test_joint = predict_partition(model, "test", model_name)
        run_seconds = time.perf_counter() - run_started
        run_metrics = {
            "model": model_name,
            "seed": seed,
            "training_loss": CONTROL_RECIPES[model_name],
            "output_factorization": (
                "direct_joint" if model_name == "direct_joint_mlp"
                else "click_times_conditional"
            ),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "best_epoch": best_epoch,
            "epochs_ran": epoch,
            "hit_epoch_cap": epoch == MAX_EPOCHS,
            "best_validation_joint_bce": best_validation,
            "epoch_history": epoch_history,
            "training_seconds": training_seconds,
            "run_wall_seconds": run_seconds,
            "process_peak_rss_mib_at_run_end": (
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            ),
            "estimated_compute_usd_requested_resources": run_seconds * (
                SPIKE_CPU_CORES * SPIKE_CPU_USD_PER_CORE_SECOND
                + SPIKE_MEMORY_MIB / 1024 * SPIKE_MEMORY_USD_PER_GIB_SECOND
            ),
            "validation_joint": score_partition("validation", validation_joint),
            "test_joint": score_partition("test", test_joint),
        }
        probabilities = {
            "validation": (validation_click, validation_joint),
            "test": (test_click, test_joint),
        }
        return run_metrics, probabilities

    factories = {
        "linear_two_head": lambda: LinearTwoHead(vocabulary.size),
        "shared_bottom": lambda: SharedBottom(vocabulary.size, len(FEATURE_FIELDS)),
        "mmoe_3_experts": lambda: MultiGateMixtureOfExperts(
            vocabulary.size, len(FEATURE_FIELDS)
        ),
        "shared_bottom_joint_only": lambda: SharedBottom(
            vocabulary.size, len(FEATURE_FIELDS)
        ),
        "direct_joint_mlp": lambda: DirectJoint(vocabulary.size, len(FEATURE_FIELDS)),
    }
    run_order = ("mmoe_3_experts", *(
        name for name in CONTROL_RECIPES if name != "mmoe_3_experts"
    ))
    new_runs = 0
    for model_name in run_order:
        for seed in LARGE_SEEDS:
            run_key = f"{model_name}_seed_{seed}"
            if run_key in index["completed"]:
                continue
            if new_runs >= max_new_runs:
                break
            run_metrics, probabilities = fit_model(model_name, factories[model_name], seed)
            metric_name = f"{run_key}_metrics.json"
            prediction_name = f"{run_key}_predictions.tsv.gz"
            metric_hash = atomic_write_json(run_directory / metric_name, run_metrics)
            prediction_rows = (
                (split_name, row_index, repr(joint_score),
                 repr(click_scores[row_index]) if click_scores else "")
                for split_name in ("validation", "test")
                for click_scores, joint_scores in (probabilities[split_name],)
                for row_index, joint_score in enumerate(joint_scores)
            )
            prediction_hash = atomic_write_tsv_gzip(
                run_directory / prediction_name,
                ("split", "row_index", "joint_probability", "click_probability"),
                prediction_rows,
            )
            index["completed"][run_key] = {
                "metrics": {"path": metric_name, "sha256": metric_hash},
                "predictions": {"path": prediction_name, "sha256": prediction_hash},
            }
            index["status"] = (
                "complete" if set(index["completed"]) == SPIKE_RUN_KEYS
                else "in_progress"
            )
            atomic_write_json(run_directory / "index.json", index)
            volume.commit()
            new_runs += 1
        if new_runs >= max_new_runs:
            break
    summary_sha256 = ""
    validation_summary = {}
    if index["status"] == "complete":
        summary = summarize_saved_spike_runs(run_directory, index["completed"])
        summary_sha256 = atomic_write_json(run_directory / "summary.json", summary)
        volume.commit()
        validation_summary = {
            model_name: details["aggregate"]["validation_joint"]
            for model_name, details in summary["models"].items()
        }
    return {
        "config_sha256": config_sha256,
        "volume_path": str(run_directory),
        "status": index["status"],
        "completed_runs": sorted(index["completed"]),
        "new_runs_this_invocation": new_runs,
        "summary_sha256": summary_sha256,
        "validation_summary": validation_summary,
        "modal_task_id": os.environ.get("MODAL_TASK_ID", "unavailable"),
        "remote_wall_seconds": time.perf_counter() - started,
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "estimated_compute_usd_requested_resources": (
            (time.perf_counter() - started)
            * (SPIKE_CPU_CORES * SPIKE_CPU_USD_PER_CORE_SECOND
               + SPIKE_MEMORY_MIB / 1024 * SPIKE_MEMORY_USD_PER_GIB_SECOND)
        ),
        "actual_billing_verified": False,
    }


@app.local_entrypoint()
def spike(probe: bool = False) -> None:
    """Run one memory probe or resume all remaining fixed-evaluation model seeds."""
    sampling = json.loads(SPIKE_SAMPLING_PATH.read_text(encoding="utf-8"))
    source_audit = json.loads(SOURCE_AUDIT_PATH.read_text(encoding="utf-8"))
    sample_audit = json.loads(DATA_AUDIT_PATH.read_text(encoding="utf-8"))
    code_sha256 = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("spike.py", "train.py", "models.py")
    }
    status = run_scale_spike.remote(
        sampling, source_audit, sample_audit, code_sha256,
        1 if probe else len(CONTROL_RECIPES) * len(LARGE_SEEDS),
    )
    status["invocation_utc"] = datetime.now(timezone.utc).isoformat()
    status_path = Path(__file__).resolve().parent / "results" / "spike_3m_status.json"
    status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    print(json.dumps(status, indent=2, sort_keys=True))
