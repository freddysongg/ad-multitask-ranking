"""Rebuild one fixed seven-day MMoE run from event-time feature snapshots."""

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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import modal

import spike
from seven_day_scale_train import validate_manifest
from seven_day_train import (
    HORIZON_SECONDS, WINDOWS, joint7_label, read_window_rows, sha256_file,
    verify_window_counts,
)
from train import (
    BATCH_SIZE, FEATURE_FIELDS, LARGE_SAMPLE_PATH, LARGE_SAMPLE_ROWS,
    LARGE_SAMPLE_SHA256, LEARNING_RATE, MAX_EPOCHS, PATIENCE, WEIGHT_DECAY,
    Impression, Vocabulary, encode_impressions, expected_calibration_error,
    fit_vocabulary, should_select_joint_checkpoint,
)

ROOT = Path(__file__).resolve().parent
DATA_MANIFEST_PATH = ROOT / "results" / "seven_day_scale_data_manifest.json"
PREVIOUS_MANIFEST_PATH = ROOT / "results" / "seven_day_data_manifest.json"
STATUS_PATH = ROOT / "results" / "seven_day_pipeline_status.json"
VOLUME_ROOT = Path("/data/seven_day_pipeline")
SNAPSHOT_FIELDS = ("row_index", "timestamp", *FEATURE_FIELDS, "click", "joint7")
CUTOFFS = {"train": 1_209_600, "validation": 2_246_400, "test": 3_276_000}
SEED = 42
CPU_CORES = 2.0
MEMORY_MIB = 8192
TIMEOUT_SECONDS = 1800
CPU_USD_PER_CORE_SECOND = 0.0000131
MEMORY_USD_PER_GIB_SECOND = 0.00000222

app = modal.App("ad-multitask-ranking-seven-day-pipeline")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("scikit-learn==1.9.1")
    .uv_pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .add_local_python_source(
        "models", "train", "spike", "click_loss_ablation", "seven_day_train",
        "seven_day_scale_train",
    )
)


@dataclass(frozen=True)
class SnapshotRow:
    row_index: int
    timestamp: int
    categories: tuple[str, ...]
    click: int
    joint7: int


def materialize_split(rows: list[Impression], name: str, path: Path) -> dict[str, object]:
    if name not in WINDOWS or not rows:
        raise ValueError("Unknown or empty snapshot split")
    start, end = WINDOWS[name]
    if end + HORIZON_SECONDS > CUTOFFS[name]:
        raise ValueError(f"{name} outcomes are not mature at snapshot cutoff")
    if any(not start <= row.timestamp < end for row in rows):
        raise ValueError(f"{name} contains an impression outside its window")
    snapshot_hash = spike.atomic_write_tsv_gzip(
        path,
        SNAPSHOT_FIELDS,
        (
            (index, row.timestamp, *row.categories, row.click, joint7_label(row))
            for index, row in enumerate(rows)
        ),
    )
    return {
        "path": path.name,
        "sha256": snapshot_hash,
        "rows": len(rows),
        "click_positive_rows": sum(row.click for row in rows),
        "joint7_positive_rows": sum(joint7_label(row) for row in rows),
        "window_seconds_half_open": [start, end],
        "label_as_of_second": CUTOFFS[name],
    }


def read_snapshot(path: Path, expected: dict[str, object], name: str) -> list[SnapshotRow]:
    spike.verify_artifact(path, str(expected["sha256"]))
    start, end = WINDOWS[name]
    if expected["window_seconds_half_open"] != [start, end] or (
        expected["label_as_of_second"] != CUTOFFS[name]
    ):
        raise ValueError(f"{name} snapshot boundary changed")
    rows = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if reader.fieldnames != list(SNAPSHOT_FIELDS):
            raise ValueError("Snapshot field allowlist changed")
        for record in reader:
            index = int(record["row_index"])
            timestamp = int(record["timestamp"])
            click = int(record["click"])
            joint = int(record["joint7"])
            if index != len(rows) or not start <= timestamp < end:
                raise ValueError("Snapshot order or split membership changed")
            if click not in (0, 1) or joint not in (0, 1) or joint > click:
                raise ValueError("Snapshot labels are invalid")
            rows.append(SnapshotRow(
                index, timestamp, tuple(record[field] for field in FEATURE_FIELDS),
                click, joint,
            ))
    counts = (len(rows), sum(row.click for row in rows), sum(row.joint7 for row in rows))
    recorded = (expected["rows"], expected["click_positive_rows"],
                expected["joint7_positive_rows"])
    if counts != recorded:
        raise ValueError(f"{name} snapshot row or label counts changed")
    return rows


def encode_snapshot(
    rows: list[SnapshotRow], vocabulary: Vocabulary,
) -> tuple[list[list[int]], list[int], list[int], dict[str, int]]:
    features, unknown_counts = encode_impressions(rows, vocabulary)
    return (
        features,
        [row.click for row in rows],
        [row.joint7 for row in rows],
        unknown_counts,
    )


def requested_compute_at_timeout_usd() -> float:
    return TIMEOUT_SECONDS * (
        CPU_CORES * CPU_USD_PER_CORE_SECOND
        + MEMORY_MIB / 1024 * MEMORY_USD_PER_GIB_SECOND
    )


@app.function(
    image=image, cpu=CPU_CORES, memory=MEMORY_MIB, timeout=TIMEOUT_SECONDS,
    volumes={"/data": volume},
)
def run_remote(
    manifest_text: str, manifest_sha256: str, previous_manifest_text: str,
    code_hashes: dict[str, str],
) -> dict[str, object]:
    import sklearn
    import torch
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
    from torch.nn import functional as torch_functional

    from click_loss_ablation import top_k_capture
    from models import MultiGateMixtureOfExperts

    started = time.perf_counter()
    torch.set_num_threads(2)
    if requested_compute_at_timeout_usd() > 20:
        raise ValueError("Requested compute exceeds the project budget")
    if hashlib.sha256(manifest_text.encode("utf-8")).hexdigest() != manifest_sha256:
        raise ValueError("Data manifest hash changed in transit")
    for name, expected_hash in code_hashes.items():
        if sha256_file(ROOT / name) != expected_hash:
            raise ValueError(f"Code hash changed in transit: {name}")
    manifest = json.loads(manifest_text)
    validate_manifest(manifest, previous_manifest_text)
    config = {
        "purpose": "event-time snapshot to model integration smoke, opened test",
        "arm": "mmoe_3_experts", "seed": SEED,
        "features": list(FEATURE_FIELDS), "snapshot_fields": list(SNAPSHOT_FIELDS),
        "windows_seconds_half_open": {key: list(window) for key, window in WINDOWS.items()},
        "label_as_of_seconds": CUTOFFS,
        "label_horizon_seconds_inclusive": HORIZON_SECONDS,
        "training": {
            "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "click_loss_weight": 1, "checkpoint_selection": "validation joint LogLoss",
        },
        "data_manifest_sha256": manifest_sha256,
        "source_sha256": {
            "train": manifest["train_selection"]["gzip_sha256"],
            "validation": LARGE_SAMPLE_SHA256,
            "test": manifest["test_selection"]["gzip_sha256"],
        },
        "code_sha256": code_hashes,
        "packages": {"python": platform.python_version(), "torch": torch.__version__,
                     "scikit_learn": sklearn.__version__},
        "resource_request": {"cpu_cores": CPU_CORES, "memory_mib": MEMORY_MIB,
                             "timeout_seconds": TIMEOUT_SECONDS},
    }
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    run_directory = VOLUME_ROOT / config_hash[:16]
    if run_directory.exists():
        raise ValueError("Fixed pipeline run already exists; inspect its archive")
    run_directory.mkdir(parents=True)

    train_source = manifest["train_selection"]
    raw_train = read_window_rows(
        Path(train_source["volume_path"]), train_source["gzip_sha256"],
        train_source["rows"], train_source["schema"], ("train",),
    )["train"]
    verify_window_counts(raw_train, train_source, "train")
    train_snapshot = materialize_split(raw_train, "train", run_directory / "train.tsv.gz")
    del raw_train

    raw_validation = read_window_rows(
        LARGE_SAMPLE_PATH, LARGE_SAMPLE_SHA256, LARGE_SAMPLE_ROWS, None,
        ("validation",),
    )["validation"]
    verify_window_counts(
        raw_validation, manifest["original_sample_window_counts"]["validation"],
        "validation",
    )
    validation_snapshot = materialize_split(
        raw_validation, "validation", run_directory / "validation.tsv.gz",
    )
    del raw_validation
    train_rows = read_snapshot(run_directory / "train.tsv.gz", train_snapshot, "train")
    validation_rows = read_snapshot(
        run_directory / "validation.tsv.gz", validation_snapshot, "validation",
    )
    vocabulary = fit_vocabulary(train_rows)
    encoded_train = encode_snapshot(train_rows, vocabulary)
    encoded_validation = encode_snapshot(validation_rows, vocabulary)
    del train_rows
    train_features = torch.tensor(encoded_train[0], dtype=torch.long)
    train_clicks = torch.tensor(encoded_train[1], dtype=torch.float32)
    train_joints = torch.tensor(encoded_train[2], dtype=torch.float32)
    validation_features = torch.tensor(encoded_validation[0], dtype=torch.long)
    validation_joints = torch.tensor(encoded_validation[2], dtype=torch.float32)
    del encoded_train

    torch.manual_seed(SEED)
    model = MultiGateMixtureOfExperts(vocabulary.size, len(FEATURE_FIELDS))
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
    )
    generator = torch.Generator().manual_seed(SEED)

    def predict(feature_tensor: torch.Tensor) -> tuple[list[float], list[float]]:
        clicks = []
        joints = []
        with torch.inference_mode():
            for offset in range(0, len(feature_tensor), BATCH_SIZE):
                click_probability, conditional_probability = model(
                    feature_tensor[offset:offset + BATCH_SIZE]
                )
                clicks.extend(click_probability.tolist())
                joints.extend((click_probability * conditional_probability).tolist())
        return clicks, joints

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    history = []
    training_started = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        ordering = torch.randperm(len(train_features), generator=generator)
        objective = 0.0
        for offset in range(0, len(ordering), BATCH_SIZE):
            selected = ordering[offset:offset + BATCH_SIZE]
            optimizer.zero_grad()
            click_probability, conditional_probability = model(train_features[selected])
            joint_probability = click_probability * conditional_probability
            loss = (
                torch_functional.binary_cross_entropy(joint_probability, train_joints[selected])
                + torch_functional.binary_cross_entropy(click_probability, train_clicks[selected])
            )
            loss.backward()
            optimizer.step()
            objective += float(loss.detach()) * len(selected)
        model.eval()
        _, validation_joint = predict(validation_features)
        validation_loss = float(log_loss(
            validation_joints.tolist(), validation_joint, labels=[0, 1],
        ))
        history.append({"epoch": epoch, "train_objective": objective / len(ordering),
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
        return {
            "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
            "average_precision": float(average_precision_score(labels, probabilities)),
            "brier_score": float(brier_score_loss(labels, probabilities)),
            "ece_10_bins": expected_calibration_error(labels, probabilities),
        }

    validation_click, validation_joint = predict(validation_features)
    validation_metrics = binary_metrics(encoded_validation[2], validation_joint)
    if abs(validation_metrics["log_loss"] - best_loss) > 1e-6:
        raise ValueError("Selected checkpoint failed validation reproduction")

    test_source = manifest["test_selection"]
    raw_test = read_window_rows(
        Path(test_source["volume_path"]), test_source["gzip_sha256"],
        test_source["rows"], test_source["schema"], ("test",),
    )["test"]
    verify_window_counts(raw_test, test_source, "test")
    test_snapshot = materialize_split(raw_test, "test", run_directory / "test.tsv.gz")
    del raw_test
    test_rows = read_snapshot(run_directory / "test.tsv.gz", test_snapshot, "test")
    encoded_test = encode_snapshot(test_rows, vocabulary)
    test_click, test_joint = predict(torch.tensor(encoded_test[0], dtype=torch.long))

    checkpoint = io.BytesIO()
    torch.save({
        "arm": "mmoe_3_experts", "seed": SEED, "selected_epoch": best_epoch,
        "state_dict": model.state_dict(), "vocabulary_mappings": vocabulary.mappings,
        "vocabulary_unknown_ids": vocabulary.unknown_ids,
        "feature_fields": FEATURE_FIELDS, "config_sha256": config_hash,
    }, checkpoint)
    checkpoint_hash = spike.atomic_write_bytes(
        run_directory / "checkpoint.pt", checkpoint.getvalue(),
    )
    predictions_hash = spike.atomic_write_tsv_gzip(
        run_directory / "test_predictions.tsv.gz",
        ("row_index", "click_label", "joint7_label", "click_probability", "joint_probability"),
        (
            (row.row_index, row.click, row.joint7, repr(test_click[index]),
             repr(test_joint[index]))
            for index, row in enumerate(test_rows)
        ),
    )
    metrics = {
        "selected_epoch": best_epoch, "epochs_ran": epoch,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "training_seconds": training_seconds, "history": history,
        "validation_joint": validation_metrics,
        "validation_click": binary_metrics(encoded_validation[1], validation_click),
        "test_joint": binary_metrics(encoded_test[2], test_joint),
        "test_click": binary_metrics(encoded_test[1], test_click),
        "test_top_k": {
            "1_percent": top_k_capture(encoded_test[2], test_joint, 0.01),
            "5_percent": top_k_capture(encoded_test[2], test_joint, 0.05),
        },
        "unknown_category_counts": {
            "validation": encoded_validation[3], "test": encoded_test[3],
        },
        "checkpoint_sha256": checkpoint_hash,
        "actual_billing_verified": False,
    }
    metrics_hash = spike.atomic_write_json(run_directory / "metrics.json", metrics)
    archive = {
        "config_sha256": config_hash, "config": config,
        "snapshots": {"train": train_snapshot, "validation": validation_snapshot,
                      "test": test_snapshot},
        "artifacts": {
            "checkpoint": {"path": "checkpoint.pt", "sha256": checkpoint_hash},
            "predictions": {"path": "test_predictions.tsv.gz", "sha256": predictions_hash},
            "metrics": {"path": "metrics.json", "sha256": metrics_hash},
        },
    }
    archive_hash = spike.atomic_write_json(run_directory / "manifest.json", archive)
    for artifact in (*archive["snapshots"].values(), *archive["artifacts"].values()):
        spike.verify_artifact(run_directory / artifact["path"], artifact["sha256"])
    volume.commit()
    elapsed = time.perf_counter() - started
    return {
        "status": "complete", "config_sha256": config_hash,
        "archive_sha256": archive_hash, "volume_path": str(run_directory),
        "snapshot_sha256": {name: snapshot["sha256"]
                            for name, snapshot in archive["snapshots"].items()},
        "checkpoint_sha256": checkpoint_hash,
        "selected_epoch": best_epoch,
        "validation_joint": validation_metrics,
        "test_joint": metrics["test_joint"],
        "test_top_k": metrics["test_top_k"],
        "remote_wall_seconds": elapsed,
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "estimated_requested_compute_usd": elapsed * (
            CPU_CORES * CPU_USD_PER_CORE_SECOND
            + MEMORY_MIB / 1024 * MEMORY_USD_PER_GIB_SECOND
        ),
        "estimate_scope": "requested CPU and memory; excludes startup, idle, storage, egress",
        "modal_task_id": os.environ.get("MODAL_TASK_ID", "unavailable"),
        "actual_billing_verified": False,
    }


@app.local_entrypoint()
def run() -> None:
    manifest_text = DATA_MANIFEST_PATH.read_text(encoding="utf-8")
    previous_manifest_text = PREVIOUS_MANIFEST_PATH.read_text(encoding="utf-8")
    validate_manifest(json.loads(manifest_text), previous_manifest_text)
    code_hashes = {
        name: sha256_file(ROOT / name)
        for name in (
            "seven_day_pipeline.py", "seven_day_scale_train.py", "seven_day_train.py",
            "models.py", "train.py", "spike.py", "click_loss_ablation.py",
        )
    }
    status = run_remote.remote(
        manifest_text, hashlib.sha256(manifest_text.encode("utf-8")).hexdigest(),
        previous_manifest_text, code_hashes,
    )
    public_status = {**status, "invocation_utc": datetime.now(timezone.utc).isoformat()}
    spike.atomic_write_json(STATUS_PATH, public_status)
    print(json.dumps(public_status, indent=2, sort_keys=True))
