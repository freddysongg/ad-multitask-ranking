"""Run a locked seven-day event-time ranking comparison on Modal."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import platform
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

import spike
from train import (
    BATCH_SIZE, FEATURE_FIELDS, LARGE_SAMPLE_PATH, LARGE_SAMPLE_ROWS,
    LARGE_SAMPLE_SHA256, LARGE_SEEDS, LEARNING_RATE, MAX_EPOCHS, PATIENCE,
    WEIGHT_DECAY, Impression, encode_impressions, expected_calibration_error,
    fit_vocabulary, parse_impression, should_select_joint_checkpoint,
)

ROOT = Path(__file__).resolve().parent
DATA_MANIFEST_PATH = ROOT / "results" / "seven_day_data_manifest.json"
STATUS_PATH = ROOT / "results" / "seven_day_experiment_status.json"
VOLUME_ROOT = Path("/data/seven_day_experiment")
HORIZON_SECONDS = 604_800
WINDOWS = {"train": (0, 604_800), "validation": (1_209_600, 1_641_600),
           "test": (2_246_400, 2_671_200)}
ARMS = ("linear_two_head", "shared_bottom", "mmoe_3_experts", "direct_joint_mlp")
RUN_ORDER = tuple((arm, seed) for arm in ARMS for seed in LARGE_SEEDS)
RUN_KEYS = frozenset(f"{arm}_seed_{seed}" for arm, seed in RUN_ORDER)
CPU_CORES = 2.0
MEMORY_MIB = 8192
TIMEOUT_SECONDS = 3600
CPU_USD_PER_CORE_SECOND = 0.0000131
MEMORY_USD_PER_GIB_SECOND = 0.00000222
MAX_ESTIMATED_USD = 20.0

app = modal.App("ad-multitask-ranking-seven-day")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("scikit-learn==1.9.1")
    .uv_pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .add_local_python_source("models", "train", "spike", "click_loss_ablation")
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def projected_requested_resource_usd() -> float:
    return len(RUN_ORDER) * TIMEOUT_SECONDS * (
        CPU_CORES * CPU_USD_PER_CORE_SECOND
        + MEMORY_MIB / 1024 * MEMORY_USD_PER_GIB_SECOND
    )


def joint7_label(impression: Impression) -> int:
    delay = impression.conversion_timestamp - impression.timestamp
    return int(
        impression.click == 1 and impression.conversion == 1
        and 0 <= delay <= HORIZON_SECONDS
    )


def read_window_rows(
    path: Path, expected_sha256: str, expected_total: int,
    expected_schema: list[str] | None, selected_windows: tuple[str, ...],
) -> dict[str, list[Impression]]:
    """Verify a whole gzip before parsing selected event-time windows."""
    spike.verify_artifact(path, expected_sha256)
    selected = {name: [] for name in selected_windows}
    count = 0
    last_timestamp = -1
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        required = {"timestamp", "uid", "conversion", "conversion_timestamp",
                    "conversion_id", "click", *FEATURE_FIELDS}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Seven-day source is missing required fields")
        if expected_schema is not None and reader.fieldnames != expected_schema:
            raise ValueError("Seven-day source schema differs from manifest")
        for record in reader:
            count += 1
            timestamp = int(record["timestamp"])
            if timestamp < last_timestamp:
                raise ValueError("Seven-day source timestamps are not ordered")
            last_timestamp = timestamp
            for name in selected_windows:
                start, end = WINDOWS[name]
                if start <= timestamp < end:
                    impression = parse_impression(record)
                    if impression.conversion == 1 and not (
                        impression.timestamp <= impression.conversion_timestamp
                    ):
                        raise ValueError("Positive conversion predates its impression")
                    selected[name].append(impression)
                    break
    if count != expected_total:
        raise ValueError(f"Expected {expected_total} source rows, found {count}")
    return selected


def verify_window_counts(
    rows: list[Impression], expected: dict[str, int], name: str,
) -> None:
    observed = (len(rows), sum(row.click for row in rows),
                sum(joint7_label(row) for row in rows))
    recorded = (expected["rows"], expected["click_positive_rows"],
                expected["joint7_positive_rows"])
    if observed != recorded:
        raise ValueError(f"{name} row or label count differs from data manifest")
    if not 0 < observed[2] < observed[0]:
        raise ValueError(f"{name} has no usable joint7 class balance")


def validate_manifest(manifest: dict[str, object]) -> None:
    if manifest["original_sample_gzip_sha256"] != LARGE_SAMPLE_SHA256:
        raise ValueError("Original sample lineage changed")
    if manifest["original_sample_rows"] != LARGE_SAMPLE_ROWS:
        raise ValueError("Original sample row count changed")
    if manifest["label_horizon_seconds_inclusive"] != HORIZON_SECONDS:
        raise ValueError("Seven-day horizon changed")
    if manifest["windows_seconds_half_open"] != {name: list(window)
                                                  for name, window in WINDOWS.items()}:
        raise ValueError("Seven-day event-time windows changed")
    if manifest["test_selection"]["volume_path"] != (
        "/data/seven_day_test_500k_seed_2026.tsv.gz"
    ) or manifest["test_selection"]["rows"] != 500_000:
        raise ValueError("Fresh test source changed")
    if not manifest["event_time_maturity"]["train_mature_by_validation_start"]:
        raise ValueError("Training labels are not event-time mature")
    if not manifest["event_time_maturity"]["validation_mature_by_test_start"]:
        raise ValueError("Validation labels are not event-time mature")


def summarize_complete_runs(run_directory: Path, completed: dict) -> dict:
    models = {}
    for arm in ARMS:
        runs = [json.loads((run_directory / completed[f"{arm}_seed_{seed}"]["metrics"]["path"])
                           .read_text(encoding="utf-8")) for seed in LARGE_SEEDS]
        models[arm] = {
            "mean_test_joint_average_precision": sum(
                run["test_joint"]["average_precision"] for run in runs
            ) / len(runs),
            "mean_test_joint_log_loss": sum(
                run["test_joint"]["log_loss"] for run in runs
            ) / len(runs),
            "runs": {str(run["seed"]): run for run in runs},
        }
    candidate = models["mmoe_3_experts"]
    controls = (models["shared_bottom"], models["direct_joint_mlp"])
    return {
        "models": models,
        "criterion": (
            "MMoE mean test joint AP above both controls and mean test joint "
            "LogLoss no worse than either"
        ),
        "criterion_met": all(
            candidate["mean_test_joint_average_precision"]
            > control["mean_test_joint_average_precision"]
            and candidate["mean_test_joint_log_loss"] <= control["mean_test_joint_log_loss"]
            for control in controls
        ),
        "scope": (
            "descriptive on fixed logged impressions; three training seeds, "
            "not confidence bounds"
        ),
    }


def finalize_archive(run_directory: Path, index: dict, config_sha256: str) -> dict:
    """Recover interrupted finalization and verify the summary before completion."""
    if index["config_sha256"] != config_sha256 or set(index["completed"]) != RUN_KEYS:
        raise ValueError("Archive completion metadata differs from fixed runs")
    for arm, seed in RUN_ORDER:
        artifacts = index["completed"][f"{arm}_seed_{seed}"]
        for artifact in artifacts.values():
            spike.verify_artifact(run_directory / artifact["path"], artifact["sha256"])
        run_metrics = json.loads(
            (run_directory / artifacts["metrics"]["path"]).read_text(encoding="utf-8")
        )
        if (run_metrics["arm"], run_metrics["seed"], run_metrics["config_sha256"]) != (
            arm, seed, config_sha256
        ):
            raise ValueError("Archived run metadata differs from fixed protocol")
    summary = summarize_complete_runs(run_directory, index["completed"])
    summary["config_sha256"] = config_sha256
    summary_path = run_directory / "summary.json"
    reference = index.get("summary")
    if reference is not None and reference["path"] != "summary.json":
        raise ValueError("Archive summary path differs from fixed protocol")
    if summary_path.exists():
        summary_sha256 = sha256_file(summary_path)
        if reference is not None and summary_sha256 != reference["sha256"]:
            raise ValueError("Archived summary hash differs from index")
        if json.loads(summary_path.read_text(encoding="utf-8")) != summary:
            raise ValueError("Archived summary differs from verified runs")
    else:
        summary_sha256 = spike.atomic_write_json(summary_path, summary)
        if reference is not None and summary_sha256 != reference["sha256"]:
            raise ValueError("Reconstructed summary hash differs from index")
    spike.verify_artifact(summary_path, summary_sha256)
    if reference is None or index["status"] != "complete":
        completed_index = {
            **index,
            "summary": {"path": "summary.json", "sha256": summary_sha256},
            "status": "complete",
        }
        spike.atomic_write_json(run_directory / "index.json", completed_index)
        return completed_index
    return index


@app.function(
    image=image, cpu=CPU_CORES, memory=MEMORY_MIB, timeout=TIMEOUT_SECONDS,
    volumes={"/data": volume},
)
def run_one(manifest_text: str, manifest_sha256: str,
            code_sha256: dict[str, str]) -> dict[str, object]:
    """Append one fixed run; return only integrity and resource status."""
    import sklearn
    import torch
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
    from torch.nn import functional as torch_functional

    from click_loss_ablation import top_k_capture
    from models import DirectJoint, LinearTwoHead, MultiGateMixtureOfExperts, SharedBottom

    started = time.perf_counter()
    torch.set_num_threads(2)
    if projected_requested_resource_usd() >= MAX_ESTIMATED_USD:
        raise ValueError("Requested-resource timeout estimate exceeds budget")
    if hashlib.sha256(manifest_text.encode("utf-8")).hexdigest() != manifest_sha256:
        raise ValueError("Data manifest hash changed in transit")
    manifest = json.loads(manifest_text)
    validate_manifest(manifest)
    test_source = manifest["test_selection"]
    spike.verify_artifact(Path(test_source["volume_path"]), test_source["gzip_sha256"])
    splits = read_window_rows(
        LARGE_SAMPLE_PATH, LARGE_SAMPLE_SHA256, LARGE_SAMPLE_ROWS, None,
        ("train", "validation"),
    )
    for name in ("train", "validation"):
        verify_window_counts(splits[name], manifest["sample_window_counts"][name], name)
    vocabulary = fit_vocabulary(splits["train"])
    tensors = {}
    unknown_counts = {}
    for name, rows in splits.items():
        encoded, unknown_counts[name] = encode_impressions(rows, vocabulary)
        tensors[name] = (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor([row.click for row in rows], dtype=torch.float32),
            torch.tensor([joint7_label(row) for row in rows], dtype=torch.float32),
        )
    config = {
        "label": manifest["label"],
        "windows_seconds_half_open": manifest["windows_seconds_half_open"],
        "arms": list(ARMS), "seeds": list(LARGE_SEEDS),
        "criterion": "MMoE mean test joint AP above shared and direct; mean LogLoss no worse",
        "features": list(FEATURE_FIELDS), "vocabulary_fit": "train only",
        "training": {"batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS,
                     "patience": PATIENCE, "learning_rate": LEARNING_RATE,
                     "weight_decay": WEIGHT_DECAY, "click_loss_weight": 1,
                     "checkpoint_selection": "validation joint LogLoss only"},
        "data_manifest_sha256": manifest_sha256,
        "sample_sha256": LARGE_SAMPLE_SHA256,
        "test_sha256": test_source["gzip_sha256"],
        "code_sha256": code_sha256,
        "packages": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "scikit_learn": sklearn.__version__},
        "resource_request": {"cpu_cores": CPU_CORES, "memory_mib": MEMORY_MIB,
                             "timeout_seconds": TIMEOUT_SECONDS},
        "requested_resource_timeout_estimate_usd_all_runs": projected_requested_resource_usd(),
        "pricing_source": "https://modal.com/pricing",
    }
    config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    run_directory = VOLUME_ROOT / config_sha256[:16]
    run_directory.mkdir(parents=True, exist_ok=True)
    manifest_path = run_directory / "manifest.json"
    if manifest_path.exists():
        archive_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if archive_manifest != {"config_sha256": config_sha256, "config": config}:
            raise ValueError("Existing experiment configuration differs")
    else:
        spike.atomic_write_json(manifest_path, {"config_sha256": config_sha256,
                                               "config": config})
        volume.commit()
    index = spike.load_spike_index(run_directory, config_sha256)
    if set(index["completed"]) - RUN_KEYS:
        raise ValueError("Archive has an unexpected arm or seed")
    if index["status"] == "complete" and set(index["completed"]) != RUN_KEYS:
        raise ValueError("Archive claims completion with missing runs")
    pending = next(((arm, seed) for arm, seed in RUN_ORDER
                    if f"{arm}_seed_{seed}" not in index["completed"]), None)
    if pending is None:
        index = finalize_archive(run_directory, index, config_sha256)
        volume.commit()
        return {"status": index["status"], "completed_count": len(index["completed"]),
                "config_sha256": config_sha256, "volume_path": str(run_directory)}
    arm, seed = pending
    factories = {
        "linear_two_head": lambda: LinearTwoHead(vocabulary.size),
        "shared_bottom": lambda: SharedBottom(vocabulary.size, len(FEATURE_FIELDS)),
        "mmoe_3_experts": lambda: MultiGateMixtureOfExperts(vocabulary.size, len(FEATURE_FIELDS)),
        "direct_joint_mlp": lambda: DirectJoint(vocabulary.size, len(FEATURE_FIELDS)),
    }
    torch.manual_seed(seed)
    model = factories[arm]()
    for embedding in model.modules():
        if isinstance(embedding, torch.nn.Embedding) and (
            embedding.padding_idx != 0 or torch.any(embedding.weight[0] != 0)
        ):
            raise AssertionError("Unknown embedding must remain zero")
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                                 weight_decay=WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(seed)

    def predict(feature_tensor: torch.Tensor) -> tuple[list[float] | None, list[float]]:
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

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    history = []
    training_started = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        ordering = torch.randperm(len(splits["train"]), generator=generator)
        accumulated_loss = 0.0
        for offset in range(0, len(ordering), BATCH_SIZE):
            selected = ordering[offset:offset + BATCH_SIZE]
            optimizer.zero_grad()
            features, clicks, joints = tensors["train"]
            if arm == "direct_joint_mlp":
                joint_probability = model(features[selected])
                loss = torch_functional.binary_cross_entropy(joint_probability, joints[selected])
            else:
                click_probability, conditional_probability = model(features[selected])
                joint_probability = click_probability * conditional_probability
                loss = (
                    torch_functional.binary_cross_entropy(joint_probability, joints[selected])
                    + torch_functional.binary_cross_entropy(click_probability, clicks[selected])
                )
            loss.backward()
            optimizer.step()
            accumulated_loss += float(loss.detach()) * len(selected)
        model.eval()
        _, validation_joint = predict(tensors["validation"][0])
        validation_loss = float(log_loss(
            tensors["validation"][2].tolist(), validation_joint, labels=[0, 1]
        ))
        history.append({"epoch": epoch, "train_objective": accumulated_loss / len(ordering),
                        "validation_joint_log_loss": validation_loss})
        if should_select_joint_checkpoint(validation_loss, best_loss):
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {key: parameter.detach().clone()
                          for key, parameter in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                break
    if best_state is None:
        raise RuntimeError("No validation checkpoint selected")
    model.load_state_dict(best_state)
    model.eval()
    training_seconds = time.perf_counter() - training_started

    def binary_metrics(labels: list[int], probabilities: list[float]) -> dict[str, float]:
        return {"log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
                "average_precision": float(average_precision_score(labels, probabilities)),
                "brier_score": float(brier_score_loss(labels, probabilities)),
                "ece_10_bins": expected_calibration_error(labels, probabilities)}

    validation_click, validation_joint = predict(tensors["validation"][0])
    validation_rows = splits["validation"]
    validation_joint_metrics = binary_metrics(
        [joint7_label(row) for row in validation_rows], validation_joint
    )
    if abs(validation_joint_metrics["log_loss"] - best_loss) > 1e-6:
        raise ValueError("Selected checkpoint failed validation reproduction")

    test_rows = read_window_rows(
        Path(test_source["volume_path"]), test_source["gzip_sha256"],
        test_source["rows"], test_source["schema"], ("test",),
    )["test"]
    verify_window_counts(test_rows, test_source, "test")
    test_encoded, test_unknown_counts = encode_impressions(test_rows, vocabulary)
    test_click, test_joint = predict(torch.tensor(test_encoded, dtype=torch.long))
    test_joint_labels = [joint7_label(row) for row in test_rows]
    metrics = {
        "arm": arm, "seed": seed, "config_sha256": config_sha256,
        "selected_epoch": best_epoch, "epochs_ran": epoch,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "history": history, "training_seconds": training_seconds,
        "validation_joint": validation_joint_metrics,
        "validation_click": (binary_metrics([row.click for row in validation_rows],
                                            validation_click)
                             if validation_click is not None else None),
        "test_joint": binary_metrics(test_joint_labels, test_joint),
        "test_click": (binary_metrics([row.click for row in test_rows], test_click)
                       if test_click is not None else None),
        "test_top_k": {"1_percent": top_k_capture(test_joint_labels, test_joint, 0.01),
                       "5_percent": top_k_capture(test_joint_labels, test_joint, 0.05)},
        "unknown_category_counts": {**unknown_counts, "test": test_unknown_counts},
        "wall_seconds_before_archive": time.perf_counter() - started,
        "process_peak_rss_mib_before_archive": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        ),
        "actual_billing_verified": False,
    }
    key = f"{arm}_seed_{seed}"
    metric_name = f"{key}_metrics.json"
    prediction_name = f"{key}_predictions.tsv.gz"
    checkpoint_name = f"{key}_checkpoint.pt"
    metric_hash = spike.atomic_write_json(run_directory / metric_name, metrics)
    prediction_hash = spike.atomic_write_tsv_gzip(
        run_directory / prediction_name,
        ("row_index", "click_label", "joint7_label", "click_probability", "joint_probability"),
        ((position, row.click, test_joint_labels[position],
          repr(test_click[position]) if test_click is not None else "", repr(test_joint[position]))
         for position, row in enumerate(test_rows)),
    )
    checkpoint = io.BytesIO()
    torch.save({"arm": arm, "seed": seed, "selected_epoch": best_epoch,
                "state_dict": model.state_dict(), "vocabulary_mappings": vocabulary.mappings,
                "vocabulary_unknown_ids": vocabulary.unknown_ids,
                "feature_fields": FEATURE_FIELDS, "config_sha256": config_sha256}, checkpoint)
    checkpoint_hash = spike.atomic_write_bytes(run_directory / checkpoint_name,
                                                checkpoint.getvalue())
    index["completed"][key] = {
        "metrics": {"path": metric_name, "sha256": metric_hash},
        "predictions": {"path": prediction_name, "sha256": prediction_hash},
        "checkpoint": {"path": checkpoint_name, "sha256": checkpoint_hash},
    }
    index["status"] = "in_progress"
    spike.atomic_write_json(run_directory / "index.json", index)
    if set(index["completed"]) == RUN_KEYS:
        index = finalize_archive(run_directory, index, config_sha256)
    volume.commit()
    elapsed = time.perf_counter() - started
    return {
        "status": index["status"], "completed_count": len(index["completed"]),
        "config_sha256": config_sha256, "volume_path": str(run_directory),
        "artifact_integrity": "verified", "validation_checkpoint": "selected_and_reproduced",
        "remote_wall_seconds": elapsed,
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "estimated_requested_compute_usd": elapsed * (
            CPU_CORES * CPU_USD_PER_CORE_SECOND
            + MEMORY_MIB / 1024 * MEMORY_USD_PER_GIB_SECOND
        ),
        "estimate_scope": "requested CPU and memory, excludes startup idle storage and egress",
        "modal_task_id": os.environ.get("MODAL_TASK_ID", "unavailable"),
        "actual_billing_verified": False,
    }


@app.local_entrypoint()
def train(run_limit: int = 1) -> None:
    if not 1 <= run_limit <= len(RUN_ORDER):
        raise ValueError("Run limit is outside the fixed twelve-run protocol")
    if projected_requested_resource_usd() >= MAX_ESTIMATED_USD:
        raise ValueError("Requested-resource timeout estimate exceeds budget")
    manifest_text = DATA_MANIFEST_PATH.read_text(encoding="utf-8")
    manifest = json.loads(manifest_text)
    validate_manifest(manifest)
    manifest_hash = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()
    code_hashes = {name: sha256_file(ROOT / name) for name in (
        "seven_day_train.py", "models.py", "train.py", "spike.py", "click_loss_ablation.py"
    )}
    for _ in range(run_limit):
        status = run_one.remote(manifest_text, manifest_hash, code_hashes)
        status["invocation_utc"] = datetime.now(timezone.utc).isoformat()
        status["estimated_timeout_usd_all_twelve"] = projected_requested_resource_usd()
        spike.atomic_write_json(STATUS_PATH, status)
        print(json.dumps(status, indent=2, sort_keys=True))
        if status["status"] == "complete":
            break
