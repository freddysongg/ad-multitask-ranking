"""Compare fixed seven- and thirty-day joint ranking targets retrospectively."""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import resource
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import modal

import holdout
import seven_day_data as previous_data
import seven_day_scale_data as scale_data
import spike
from audit_mtl_value import _prepare_weighted_ap, _weighted_ap_prepared
from pilot import LARGE_SAMPLE_PATH, SOURCE_URL
from seven_day_scale_train import load_training_splits, validate_manifest
from seven_day_train import sha256_file
from train import (
    BATCH_SIZE, FEATURE_FIELDS, LARGE_SEEDS, LEARNING_RATE, MAX_EPOCHS,
    PATIENCE, WEIGHT_DECAY, Impression, Vocabulary, encode_impressions,
    expected_calibration_error, fit_vocabulary, parse_impression,
    should_select_joint_checkpoint,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PROTOCOL_PATH = RESULTS / "horizon_study_protocol.json"
PROTOCOL_SHA256 = "6d8b0dce76b371d606f249915d9285310710ba58cf6ea2278d49ed787a69c421"
STATUS_PATH = RESULTS / "horizon_study_status.json"
RESULT_PATH = RESULTS / "horizon_study_results.json"
PLOT_PATH = RESULTS / "horizon_study_results.png"
VOLUME_ROOT = Path("/data/horizon_study")
SEVEN_DAY_ROOT = Path("/data/seven_day_scale_experiment")
ARMS = ("mmoe_3_experts", "direct_joint_mlp")
HORIZONS = (604_800, 2_592_000)
TEST_ROWS = 500_000
TEST_SEED = 2029
TRAIN_TIMEOUT = 1800
EVALUATION_TIMEOUT = 3600
CPU_CORES = 2.0
MEMORY_MIB = 8192
CPU_USD_PER_CORE_SECOND = 0.0000131
MEMORY_USD_PER_GIB_SECOND = 0.00000222
RUN_ORDER = tuple((arm, seed) for arm in ARMS for seed in LARGE_SEEDS)
RUN_KEYS = frozenset(f"{arm}_seed_{seed}" for arm, seed in RUN_ORDER)
CODE_FILES = (
    "horizon_study.py", "models.py", "train.py", "spike.py", "holdout.py",
    "pilot.py",
    "seven_day_data.py", "seven_day_scale_data.py", "seven_day_train.py",
    "seven_day_scale_train.py", "audit_mtl_value.py", "click_loss_ablation.py",
)

app = modal.App("ad-multitask-ranking-horizon-study")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("scikit-learn==1.9.1", "matplotlib==3.11.2")
    .uv_pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .add_local_python_source(
        "models", "train", "spike", "holdout", "pilot", "seven_day_data",
        "seven_day_scale_data", "seven_day_train", "seven_day_scale_train",
        "audit_mtl_value", "click_loss_ablation", "report_holdout",
        "report_seven_day", "report_seven_day_scale", "diagnose_spike",
    )
)


def joint_label(impression: Impression, horizon_seconds: int) -> int:
    if horizon_seconds not in HORIZONS:
        raise ValueError("Horizon differs from the fixed study")
    delay = impression.conversion_timestamp - impression.timestamp
    return int(
        impression.click == 1 and impression.conversion == 1
        and 0 <= delay <= horizon_seconds
    )


def validate_protocol(protocol_text: str) -> dict[str, object]:
    if hashlib.sha256(protocol_text.encode("utf-8")).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Protocol bytes differ from the frozen decision")
    protocol = json.loads(protocol_text)
    expected_training = {
            "batch_size": BATCH_SIZE, "click_loss_weight": 1,
            "learning_rate": LEARNING_RATE, "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE, "vocabulary_fit": "train only",
            "weight_decay": WEIGHT_DECAY,
    }
    checks = (
        protocol["label"]["horizons_seconds_inclusive"] == list(HORIZONS),
        protocol["feature_fields"] == list(FEATURE_FIELDS),
        protocol["model"]["arms"] == list(ARMS),
        protocol["model"]["seeds"] == list(LARGE_SEEDS),
        protocol["model"]["training"] == expected_training,
        protocol["test_selection"]["rows"] == TEST_ROWS,
        protocol["test_selection"]["seed"] == TEST_SEED,
        protocol["test_selection"]["window_seconds_half_open"]
        == list(previous_data.TEST_WINDOW),
        protocol["resource_cap"]["cpu_cores"] == CPU_CORES,
        protocol["resource_cap"]["memory_mib"] == MEMORY_MIB,
        protocol["resource_cap"]["training_timeout_seconds_per_run"] == TRAIN_TIMEOUT,
        protocol["resource_cap"]["evaluation_timeout_seconds"] == EVALUATION_TIMEOUT,
    )
    if not all(checks):
        raise ValueError("Code and frozen protocol disagree")
    return protocol


def validate_selected_test(
    selected: list[tuple[int, list[str]]], excluded: set[int], eligible_count: int,
    expected_eligible: int,
) -> None:
    ordinals = [ordinal for ordinal, _ in selected]
    if (
        eligible_count != expected_eligible or len(selected) != TEST_ROWS
        or len(set(ordinals)) != TEST_ROWS or set(ordinals) & excluded
    ):
        raise ValueError("New test selection overlaps prior samples or changed size")


def requested_compute_at_timeout_usd() -> float:
    rate = (
        CPU_CORES * CPU_USD_PER_CORE_SECOND
        + MEMORY_MIB / 1024 * MEMORY_USD_PER_GIB_SECOND
    )
    return (len(RUN_ORDER) * TRAIN_TIMEOUT + EVALUATION_TIMEOUT) * rate


def _context_hash(context: dict, key: str, expected: str) -> dict:
    contents = context[key]
    if hashlib.sha256(contents.encode("utf-8")).hexdigest() != expected:
        raise ValueError(f"Pinned {key} bytes changed")
    return json.loads(contents)


def _run_context(context: dict) -> tuple[dict, dict, Path, str]:
    protocol = validate_protocol(context["protocol"])
    if requested_compute_at_timeout_usd() > 20:
        raise ValueError("Requested compute exceeds the project budget")
    for name, expected_sha256 in context["code_sha256"].items():
        if sha256_file(ROOT / name) != expected_sha256:
            raise ValueError(f"Code hash changed in transit: {name}")
    source = protocol["source"]
    manifest = _context_hash(
        context, "expanded_manifest", source["expanded_data_manifest_sha256"]
    )
    _context_hash(context, "prior_manifest", source["prior_seven_day_manifest_sha256"])
    _context_hash(context, "source_audit", source["source_audit_sha256"])
    _context_hash(context, "sample_audit", source["original_sample_manifest_sha256"])
    _context_hash(
        context, "scale_result", source["seven_day_scale_comparison_sha256"]
    )
    validate_manifest(manifest, context["prior_manifest"])
    if (
        manifest["source_gzip_sha256"] != source["source_gzip_sha256"]
        or manifest["source_rows"] != source["source_rows"]
    ):
        raise ValueError("Study source differs from the pinned manifest")
    config = {
        "protocol_sha256": PROTOCOL_SHA256,
        "expanded_data_manifest_sha256": source["expanded_data_manifest_sha256"],
        "code_sha256": context["code_sha256"],
        "seven_day_checkpoint_config_sha256": protocol["model"][
            "seven_day_checkpoint_config_sha256"
        ],
        "packages": {"python": platform.python_version()},
    }
    config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return protocol, manifest, VOLUME_ROOT / config_sha256[:16], config_sha256


def _binary_metrics(labels: list[int], probabilities: list[float]) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

    return {
        "average_precision": float(average_precision_score(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "ece_10_bins": expected_calibration_error(labels, probabilities),
    }


def _predict(model, features, arm: str) -> tuple[list[float] | None, list[float]]:
    import torch

    clicks = [] if arm != "direct_joint_mlp" else None
    joints: list[float] = []
    with torch.inference_mode():
        for offset in range(0, len(features), BATCH_SIZE):
            batch = features[offset:offset + BATCH_SIZE]
            if arm == "direct_joint_mlp":
                joint_probability = model(batch)
            else:
                click_probability, conditional_probability = model(batch)
                joint_probability = click_probability * conditional_probability
                clicks.extend(click_probability.tolist())
            joints.extend(joint_probability.tolist())
    return clicks, joints


@app.function(
    image=image, cpu=CPU_CORES, memory=MEMORY_MIB, timeout=TRAIN_TIMEOUT,
    volumes={"/data": volume},
)
def train_one(context: dict) -> dict[str, object]:
    import sklearn
    import torch
    from sklearn.metrics import log_loss
    from torch.nn import functional as torch_functional

    from models import DirectJoint, MultiGateMixtureOfExperts

    started = time.perf_counter()
    torch.set_num_threads(2)
    protocol, manifest, run_directory, config_sha256 = _run_context(context)
    run_directory.mkdir(parents=True, exist_ok=True)
    manifest_path = run_directory / "manifest.json"
    configuration = {
        "config_sha256": config_sha256, "protocol_sha256": PROTOCOL_SHA256,
        "source_manifest_sha256": protocol["source"]["expanded_data_manifest_sha256"],
        "code_sha256": context["code_sha256"],
        "packages": {"torch": torch.__version__, "scikit_learn": sklearn.__version__},
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != configuration:
            raise ValueError("Existing study archive uses another configuration")
    else:
        spike.atomic_write_json(manifest_path, configuration)
        volume.commit()
    index = spike.load_spike_index(run_directory, config_sha256)
    if set(index["completed"]) - RUN_KEYS:
        raise ValueError("Study archive contains an unplanned model")
    pending = next(
        ((arm, seed) for arm, seed in RUN_ORDER
         if f"{arm}_seed_{seed}" not in index["completed"]), None
    )
    if pending is None:
        return {"status": "training_complete", "completed": len(index["completed"]),
                "config_sha256": config_sha256, "volume_path": str(run_directory)}
    arm, seed = pending
    splits = load_training_splits(manifest)
    vocabulary = fit_vocabulary(splits["train"])
    tensors = {}
    for split_name, rows in splits.items():
        encoded, _ = encode_impressions(rows, vocabulary)
        tensors[split_name] = (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor([row.click for row in rows], dtype=torch.float32),
            torch.tensor([joint_label(row, HORIZONS[1]) for row in rows],
                         dtype=torch.float32),
        )
    torch.manual_seed(seed)
    factories = {
        "mmoe_3_experts": lambda: MultiGateMixtureOfExperts(
            vocabulary.size, len(FEATURE_FIELDS)
        ),
        "direct_joint_mlp": lambda: DirectJoint(
            vocabulary.size, len(FEATURE_FIELDS)
        ),
    }
    model = factories[arm]()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    generator = torch.Generator().manual_seed(seed)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        ordering = torch.randperm(len(splits["train"]), generator=generator)
        objective = 0.0
        for offset in range(0, len(ordering), BATCH_SIZE):
            selected = ordering[offset:offset + BATCH_SIZE]
            features, clicks, joints = tensors["train"]
            optimizer.zero_grad()
            if arm == "direct_joint_mlp":
                joint_probability = model(features[selected])
                loss = torch_functional.binary_cross_entropy(
                    joint_probability, joints[selected]
                )
            else:
                click_probability, conditional_probability = model(features[selected])
                joint_probability = click_probability * conditional_probability
                loss = (
                    torch_functional.binary_cross_entropy(joint_probability, joints[selected])
                    + torch_functional.binary_cross_entropy(click_probability, clicks[selected])
                )
            loss.backward()
            optimizer.step()
            objective += float(loss.detach()) * len(selected)
        model.eval()
        _, validation_joint = _predict(model, tensors["validation"][0], arm)
        validation_loss = float(log_loss(
            tensors["validation"][2].tolist(), validation_joint, labels=[0, 1]
        ))
        history.append({"epoch": epoch, "train_objective": objective / len(ordering),
                        "validation_joint_log_loss": validation_loss})
        if should_select_joint_checkpoint(validation_loss, best_loss):
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {name: parameter.detach().clone()
                          for name, parameter in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                break
    if best_state is None:
        raise RuntimeError("No validation checkpoint selected")
    model.load_state_dict(best_state)
    model.eval()
    validation_click, validation_joint = _predict(model, tensors["validation"][0], arm)
    validation_labels = tensors["validation"][2].int().tolist()
    validation_metrics = _binary_metrics(validation_labels, validation_joint)
    if abs(validation_metrics["log_loss"] - best_loss) > 1e-6:
        raise ValueError("Selected checkpoint failed validation reproduction")
    metrics = {
        "arm": arm, "seed": seed, "horizon_seconds": HORIZONS[1],
        "selected_epoch": best_epoch, "epochs_ran": epoch,
        "train_rows": len(splits["train"]),
        "train_joint_positive_rows": int(tensors["train"][2].sum()),
        "validation_rows": len(splits["validation"]),
        "validation_joint_positive_rows": sum(validation_labels),
        "validation_joint": validation_metrics,
        "validation_click": (
            _binary_metrics([row.click for row in splits["validation"]], validation_click)
            if validation_click is not None else None
        ),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "history": history, "training_seconds": time.perf_counter() - started,
    }
    checkpoint_buffer = io.BytesIO()
    torch.save({
        "arm": arm, "seed": seed, "selected_epoch": best_epoch,
        "state_dict": model.state_dict(),
        "vocabulary_mappings": vocabulary.mappings,
        "vocabulary_unknown_ids": vocabulary.unknown_ids,
        "feature_fields": FEATURE_FIELDS, "config_sha256": config_sha256,
    }, checkpoint_buffer)
    key = f"{arm}_seed_{seed}"
    metrics_name = f"{key}_30d_metrics.json"
    checkpoint_name = f"{key}_30d_checkpoint.pt"
    index["completed"][key] = {
        "metrics": {"path": metrics_name,
                    "sha256": spike.atomic_write_json(run_directory / metrics_name, metrics)},
        "checkpoint": {"path": checkpoint_name, "sha256": spike.atomic_write_bytes(
            run_directory / checkpoint_name, checkpoint_buffer.getvalue()
        )},
    }
    index["status"] = (
        "training_complete" if set(index["completed"]) == RUN_KEYS else "in_progress"
    )
    spike.atomic_write_json(run_directory / "index.json", index)
    volume.commit()
    elapsed = time.perf_counter() - started
    return {
        "status": index["status"], "completed": len(index["completed"]),
        "last_run": key, "config_sha256": config_sha256,
        "volume_path": str(run_directory), "selected_epoch": best_epoch,
        "validation_joint": validation_metrics,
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


def validate_source_lineage(
    protocol: dict, manifest: dict, source_audit: dict, sample_audit: dict,
) -> None:
    lineage_checks = (
        source_audit["source_gzip_sha256"]
        == protocol["source"]["source_gzip_sha256"],
        sample_audit["source_revision"] == source_audit["source_revision"],
        sample_audit["source_url"] == SOURCE_URL,
        sample_audit["source_rows"] == source_audit["source_rows"],
        sample_audit["sample_gzip_sha256"] == manifest["original_sample_gzip_sha256"],
        sample_audit["sample_rows"] == 1_000_000,
        sample_audit["sample_seed"] == 42,
    )
    if not all(lineage_checks):
        raise ValueError("Original sample lineage differs from the protocol")


def _select_new_test(
    protocol: dict, manifest: dict, prior_manifest: dict,
    source_audit: dict, sample_audit: dict,
) -> tuple[list[tuple[int, list[str]]], list[str], dict[str, object]]:
    validate_source_lineage(protocol, manifest, source_audit, sample_audit)
    original_slots = holdout.replay_sample_ordinals(
        int(source_audit["source_rows"]), int(sample_audit["sample_rows"]),
        int(sample_audit["sample_seed"]),
    )
    original_ordinals = set(original_slots)
    source_hash = hashlib.sha256()
    source_bytes = 0
    with tempfile.TemporaryFile() as source_file:
        with urlopen(SOURCE_URL, timeout=120) as response:
            while chunk := response.read(1024 * 1024):
                source_hash.update(chunk)
                source_bytes += len(chunk)
                source_file.write(chunk)
        if (
            source_hash.hexdigest() != protocol["source"]["source_gzip_sha256"]
            or source_bytes != source_audit["source_gzip_bytes"]
        ):
            raise ValueError("Downloaded source differs from the pinned source")
        with holdout.source_rows(source_file) as rows:
            header, original_hash = holdout.verify_replayed_sample(
                rows, original_slots, LARGE_SAMPLE_PATH,
                int(source_audit["source_rows"]),
            )
        if original_hash != manifest["original_sample_ordered_ordinals_sha256"]:
            raise ValueError("Original sample ordinal lineage changed")
        old_manifest = previous_data.load_locked_holdout_manifest(
            holdout.MANIFEST_PATH, str(manifest["old_holdout_manifest_sha256"])
        )
        with holdout.source_rows(source_file) as rows:
            selected_old, old_eligible = holdout.select_unused_late_rows(
                rows, header, original_ordinals,
                holdout.HoldoutSelection(
                    int(sample_audit["split_boundaries_seconds"][1]),
                    holdout.HOLDOUT_ROWS, holdout.HOLDOUT_SEED,
                    int(source_audit["source_rows"]),
                ),
            )
        if old_eligible != old_manifest["eligible_unused_late_rows"]:
            raise ValueError("Old holdout eligible count changed")
        with tempfile.TemporaryDirectory() as directory_name:
            previous_data.verify_holdout_lineage(
                old_manifest,
                {
                    "source_gzip_sha256": source_audit["source_gzip_sha256"],
                    "original_sample_gzip_sha256": sample_audit["sample_gzip_sha256"],
                    "original_sample_ordered_ordinals_sha256": original_hash,
                    "holdout_rows": holdout.HOLDOUT_ROWS,
                    "holdout_gzip_sha256": manifest["old_holdout_gzip_sha256"],
                    "holdout_ordered_ordinals_sha256": manifest[
                        "old_holdout_ordered_ordinals_sha256"
                    ],
                    "selection_seed": holdout.HOLDOUT_SEED,
                },
                selected_old, header, Path(directory_name),
            )
        old_excluded = original_ordinals | {ordinal for ordinal, _ in selected_old}
        del selected_old
        with holdout.source_rows(source_file) as rows:
            selected_previous, eligible_previous = previous_data.select_fresh_test_rows(
                rows, header, old_excluded,
                holdout.HoldoutSelection(
                    previous_data.TEST_WINDOW[0], previous_data.TEST_ROWS,
                    previous_data.TEST_SEED, int(source_audit["source_rows"]),
                ),
            )
        if eligible_previous != prior_manifest["test_selection"][
            "eligible_rows_after_excluding_original_sample_and_old_holdout"
        ]:
            raise ValueError("Previous seven-day test eligible count changed")
        scale_data.verify_previous_test(
            selected_previous, header=header, previous_manifest=prior_manifest,
            previous_test_path=previous_data.TEST_PATH,
            expected_selection=holdout.HoldoutSelection(
                previous_data.TEST_WINDOW[0], previous_data.TEST_ROWS,
                previous_data.TEST_SEED, int(source_audit["source_rows"]),
            ),
        )
        previous_excluded = old_excluded | {
            ordinal for ordinal, _ in selected_previous
        }
        del selected_previous, old_excluded
        with holdout.source_rows(source_file) as rows:
            selected_scale, eligible_scale = previous_data.select_fresh_test_rows(
                rows, header, previous_excluded,
                holdout.HoldoutSelection(
                    previous_data.TEST_WINDOW[0], scale_data.TEST_ROWS,
                    scale_data.TEST_SEED, int(source_audit["source_rows"]),
                ),
            )
        if eligible_scale != manifest["test_selection"][
            "eligible_rows_after_prior_exclusions"
        ]:
            raise ValueError("Expanded seven-day test eligible count changed")
        scale_data.verify_previous_test(
            selected_scale, header=header, previous_manifest=manifest,
            previous_test_path=scale_data.TEST_PATH,
            expected_selection=holdout.HoldoutSelection(
                previous_data.TEST_WINDOW[0], scale_data.TEST_ROWS,
                scale_data.TEST_SEED, int(source_audit["source_rows"]),
            ),
        )
        excluded = previous_excluded | {ordinal for ordinal, _ in selected_scale}
        del selected_scale, previous_excluded
        with holdout.source_rows(source_file) as rows:
            selected_new, eligible_new = previous_data.select_fresh_test_rows(
                rows, header, excluded,
                holdout.HoldoutSelection(
                    previous_data.TEST_WINDOW[0], TEST_ROWS, TEST_SEED,
                    int(source_audit["source_rows"]),
                ),
            )
    validate_selected_test(
        selected_new, excluded, eligible_new,
        int(protocol["test_selection"]["expected_eligible_rows_after_exclusion"]),
    )
    positions = {field: index for index, field in enumerate(header)}
    if any(
        not previous_data.TEST_WINDOW[0] <= int(row[positions["timestamp"]])
        < previous_data.TEST_WINDOW[1]
        for _, row in selected_new
    ):
        raise ValueError("New test contains impressions outside the locked window")
    return selected_new, header, {
        "eligible_rows_after_prior_exclusions": eligible_new,
        "ordered_source_ordinals_sha256": holdout.ordinal_sha256(
            [ordinal for ordinal, _ in selected_new]
        ),
        "source_gzip_sha256": source_hash.hexdigest(),
    }


def _restore_checkpoint(path: Path, expected_hash: str, config_sha256: str,
                        arm: str, seed: int):
    import torch

    from models import DirectJoint, MultiGateMixtureOfExperts

    spike.verify_artifact(path, expected_hash)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        checkpoint["arm"] != arm or checkpoint["seed"] != seed
        or checkpoint["config_sha256"] != config_sha256
        or tuple(checkpoint["feature_fields"]) != FEATURE_FIELDS
    ):
        raise ValueError("Checkpoint metadata differs from the fixed recipe")
    mappings = tuple(checkpoint["vocabulary_mappings"])
    unknown_ids = tuple(checkpoint["vocabulary_unknown_ids"])
    if len(mappings) != len(FEATURE_FIELDS) or len(unknown_ids) != len(FEATURE_FIELDS):
        raise ValueError("Checkpoint feature vocabulary differs")
    vocabulary = Vocabulary(
        mappings, unknown_ids,
        max(category_id for mapping in mappings for category_id in mapping.values()) + 1,
    )
    if arm == "mmoe_3_experts":
        model = MultiGateMixtureOfExperts(vocabulary.size, len(FEATURE_FIELDS))
    else:
        model = DirectJoint(vocabulary.size, len(FEATURE_FIELDS))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, vocabulary


def paired_horizon_bootstrap(
    labels: dict[int, list[int]], user_ids: list[str],
    scores: dict[str, list[float]], replicates: int = 200, seed: int = 2029,
) -> dict[str, object]:
    import numpy as np

    if (
        any(len(labels[horizon]) != len(user_ids) for horizon in HORIZONS)
        or not user_ids or not all(user_ids)
    ):
        raise ValueError("Bootstrap labels or user IDs are not aligned")
    _, row_clusters = np.unique(np.asarray(user_ids), return_inverse=True)
    cluster_count = int(row_clusters.max()) + 1
    prepared = {
        (horizon, arm, seed_value): _prepare_weighted_ap(
            labels[horizon], scores[f"h{horizon // 86400}_{arm}_seed_{seed_value}"]
        )
        for horizon in HORIZONS for arm in ARMS for seed_value in LARGE_SEEDS
    }
    rng = np.random.default_rng(seed)
    deltas = {horizon: [] for horizon in HORIZONS}
    interactions = []
    for _ in range(replicates):
        draws = rng.integers(cluster_count, size=cluster_count)
        weights = np.bincount(draws, minlength=cluster_count)[row_clusters]
        replicate_deltas = {}
        for horizon in HORIZONS:
            replicate_deltas[horizon] = statistics.fmean(
                _weighted_ap_prepared(
                    prepared[(horizon, ARMS[0], seed_value)], weights
                ) - _weighted_ap_prepared(
                    prepared[(horizon, ARMS[1], seed_value)], weights
                )
                for seed_value in LARGE_SEEDS
            )
            deltas[horizon].append(replicate_deltas[horizon])
        interactions.append(replicate_deltas[HORIZONS[1]] - replicate_deltas[HORIZONS[0]])
    return {
        "unit": "published uid unique user identifier",
        "distinct_uids": cluster_count, "replicates": replicates, "seed": seed,
        "seven_day_ap_gap_95_percentile_interval": [
            float(bound) for bound in np.percentile(deltas[HORIZONS[0]], [2.5, 97.5])
        ],
        "thirty_day_ap_gap_95_percentile_interval": [
            float(bound) for bound in np.percentile(deltas[HORIZONS[1]], [2.5, 97.5])
        ],
        "interaction_ap_gap_95_percentile_interval": [
            float(bound) for bound in np.percentile(interactions, [2.5, 97.5])
        ],
        "scope": "fixed training seeds and one same-period test; excludes seed and traffic drift",
    }


def _plot_result(summary: dict[str, object]) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comparisons = summary["comparisons"]
    bootstrap = summary["bootstrap"]
    horizons = (7, 30)
    gaps = [comparisons[str(day)]["mean_ap_gap"] for day in horizons]
    intervals = [
        bootstrap["seven_day_ap_gap_95_percentile_interval"],
        bootstrap["thirty_day_ap_gap_95_percentile_interval"],
    ]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    axes[0].plot(horizons, gaps, "o-")
    axes[0].vlines(
        horizons, [bounds[0] for bounds in intervals],
        [bounds[1] for bounds in intervals], linewidth=2,
    )
    axes[0].axhline(0, color="gray", linewidth=1)
    axes[0].set_xticks(horizons, ["7 days", "30 days"])
    axes[0].set_title("MMoE minus direct joint AP")
    axes[0].set_ylabel("Average precision difference")
    axes[1].bar(
        ["7 days", "30 days"],
        [comparisons[str(day)]["prevalence"] for day in horizons],
        color=["#577bd4", "#77a889"],
    )
    axes[1].set_title("Positive-label prevalence")
    axes[1].set_ylabel("Share of logged impressions")
    figure.suptitle("Retrospective same-period study · fixed 1M train · three seeds")
    figure.text(
        0.5, 0.01,
        "UID intervals condition on one test; 30-day training labels "
        "were not mature in the historical windows.",
        ha="center", fontsize=9,
    )
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output.getvalue()


def require_training_complete(index: dict) -> None:
    if set(index["completed"]) != RUN_KEYS or index["status"] != "training_complete":
        raise ValueError("All six 30-day validation checkpoints must precede test selection")


@app.function(
    image=image, cpu=CPU_CORES, memory=MEMORY_MIB, timeout=EVALUATION_TIMEOUT,
    volumes={"/data": volume},
)
def evaluate(context: dict) -> tuple[dict[str, object], bytes, str]:
    import torch

    from click_loss_ablation import top_k_capture

    started = time.perf_counter()
    torch.set_num_threads(2)
    protocol, manifest, run_directory, config_sha256 = _run_context(context)
    index = spike.load_spike_index(run_directory, config_sha256)
    require_training_complete(index)
    if (run_directory / "evaluation_manifest.json").exists():
        raise ValueError("This fixed test has already been evaluated")
    for artifacts in index["completed"].values():
        for artifact in artifacts.values():
            spike.verify_artifact(run_directory / artifact["path"], artifact["sha256"])
    scale_result = json.loads(context["scale_result"])
    provenance = scale_result["provenance"]
    seven_day_config_sha256 = protocol["model"]["seven_day_checkpoint_config_sha256"]
    if (
        provenance["expanded_config_sha256"] != seven_day_config_sha256
        or provenance["data_manifest_sha256"]
        != protocol["source"]["expanded_data_manifest_sha256"]
        or provenance["source_gzip_sha256"] != protocol["source"]["source_gzip_sha256"]
    ):
        raise ValueError("Saved seven-day model lineage differs")
    seven_day_directory = SEVEN_DAY_ROOT / seven_day_config_sha256[:16]
    spike.verify_artifact(
        seven_day_directory / "manifest.json",
        provenance["expanded_archive_manifest_sha256"],
    )
    spike.verify_artifact(
        seven_day_directory / "index.json", provenance["expanded_archive_index_sha256"]
    )
    seven_day_manifest = json.loads(
        (seven_day_directory / "manifest.json").read_text(encoding="utf-8")
    )
    seven_day_index = json.loads(
        (seven_day_directory / "index.json").read_text(encoding="utf-8")
    )
    seven_day_config = seven_day_manifest["config"]
    lineage_checks = (
        seven_day_manifest["config_sha256"] == seven_day_config_sha256,
        seven_day_index["config_sha256"] == seven_day_config_sha256,
        seven_day_index["status"] == "complete",
        set(seven_day_index["completed"]) & RUN_KEYS == RUN_KEYS,
        seven_day_config["training"]["click_loss_weight"] == 1,
        seven_day_config["features"] == list(FEATURE_FIELDS),
        seven_day_config["train_sha256"] == manifest["train_selection"]["gzip_sha256"],
        seven_day_config["validation_sample_sha256"]
        == manifest["original_sample_gzip_sha256"],
    )
    if not all(lineage_checks):
        raise ValueError("Seven-day checkpoint recipe or training rows changed")

    source_audit = json.loads(context["source_audit"])
    sample_audit = json.loads(context["sample_audit"])
    prior_manifest = json.loads(context["prior_manifest"])
    selected, header, selection_lineage = _select_new_test(
        protocol, manifest, prior_manifest, source_audit, sample_audit
    )
    test_path = run_directory / "test_500k_seed_2029.tsv.gz"
    with tempfile.TemporaryDirectory(dir="/data") as directory_name:
        test_hash = scale_data.write_volume_artifact(
            selected, header, test_path, Path(directory_name)
        )
    test_rows = [
        parse_impression(dict(zip(header, source_row)))
        for _, source_row in selected
    ]
    if not all(row.uid for row in test_rows):
        raise ValueError("Selected test rows lack user-cluster identifiers")
    labels = {
        horizon: [joint_label(row, horizon) for row in test_rows]
        for horizon in HORIZONS
    }
    if (
        any(not 0 < sum(labels[horizon]) < TEST_ROWS for horizon in HORIZONS)
        or any(short > long for short, long in zip(*labels.values()))
    ):
        raise ValueError("New test horizon labels lack valid nested class balance")
    scores: dict[str, list[float]] = {}
    runs: dict[str, dict[str, object]] = {}
    checkpoint_hashes: dict[str, str] = {}
    for horizon in HORIZONS:
        archive = seven_day_index if horizon == HORIZONS[0] else index
        archive_directory = seven_day_directory if horizon == HORIZONS[0] else run_directory
        expected_config = (
            seven_day_config_sha256 if horizon == HORIZONS[0] else config_sha256
        )
        for arm, seed in RUN_ORDER:
            key = f"{arm}_seed_{seed}"
            artifact = archive["completed"][key]["checkpoint"]
            checkpoint_path = archive_directory / artifact["path"]
            model, vocabulary = _restore_checkpoint(
                checkpoint_path, artifact["sha256"], expected_config, arm, seed
            )
            features, unknown_categories = encode_impressions(test_rows, vocabulary)
            clicks, joints = _predict(
                model, torch.tensor(features, dtype=torch.long), arm
            )
            score_key = f"h{horizon // 86400}_{arm}_seed_{seed}"
            scores[score_key] = joints
            checkpoint_hashes[score_key] = artifact["sha256"]
            runs[score_key] = {
                "joint": _binary_metrics(labels[horizon], joints),
                "click": (
                    _binary_metrics([row.click for row in test_rows], clicks)
                    if clicks is not None else None
                ),
                "top_k": {
                    "1_percent": top_k_capture(labels[horizon], joints, 0.01),
                    "5_percent": top_k_capture(labels[horizon], joints, 0.05),
                },
                "unknown_category_counts": unknown_categories,
            }
            del model, features
    comparisons: dict[str, dict[str, object]] = {}
    for horizon, horizon_labels in labels.items():
        day = str(horizon // 86400)
        per_seed = []
        for seed in LARGE_SEEDS:
            mmoe = runs[f"h{day}_{ARMS[0]}_seed_{seed}"]["joint"]
            direct = runs[f"h{day}_{ARMS[1]}_seed_{seed}"]["joint"]
            per_seed.append({
                "seed": seed,
                "ap_gap": mmoe["average_precision"] - direct["average_precision"],
                "log_loss_gap": mmoe["log_loss"] - direct["log_loss"],
            })
        comparisons[day] = {
            "rows": TEST_ROWS, "joint_positive_rows": sum(horizon_labels),
            "prevalence": sum(horizon_labels) / TEST_ROWS,
            "mean_ap_gap": statistics.fmean(row["ap_gap"] for row in per_seed),
            "mean_log_loss_gap": statistics.fmean(
                row["log_loss_gap"] for row in per_seed
            ),
            "per_seed": per_seed,
        }
    bootstrap = paired_horizon_bootstrap(
        labels, [row.uid for row in test_rows], scores,
        protocol["bootstrap"]["replicates"], protocol["bootstrap"]["seed"],
    )
    interaction = comparisons["30"]["mean_ap_gap"] - comparisons["7"]["mean_ap_gap"]
    is_supported = (
        bootstrap["thirty_day_ap_gap_95_percentile_interval"][0] > 0
        and bootstrap["interaction_ap_gap_95_percentile_interval"][0] > 0
    )
    predictions_header = (
        "row_index", "click_label", "joint7_label", "joint30_label",
        *tuple(f"{key}_joint_probability" for key in scores),
    )
    prediction_hash = spike.atomic_write_tsv_gzip(
        run_directory / "test_predictions.tsv.gz", predictions_header,
        (
            (index_value, row.click, labels[HORIZONS[0]][index_value],
             labels[HORIZONS[1]][index_value],
             *(repr(score_values[index_value]) for score_values in scores.values()))
            for index_value, row in enumerate(test_rows)
        ),
    )
    summary = {
        "scope": "retrospective unused same-period logged impressions",
        "target": "click and conversion within 7 or 30 days after impression",
        "comparisons": comparisons, "runs": runs,
        "interaction_mean_ap_gap": interaction,
        "bootstrap": bootstrap,
        "ap_hypothesis_supported_conditional_on_fixed_seeds": is_supported,
        "provenance": {
            "protocol_sha256": PROTOCOL_SHA256, "config_sha256": config_sha256,
            "source_gzip_sha256": selection_lineage["source_gzip_sha256"],
            "source_ordinal_selection_sha256": selection_lineage[
                "ordered_source_ordinals_sha256"
            ],
            "test_gzip_sha256": test_hash,
            "eligible_rows_after_prior_exclusions": selection_lineage[
                "eligible_rows_after_prior_exclusions"
            ],
            "seven_day_archive_manifest_sha256": provenance[
                "expanded_archive_manifest_sha256"
            ],
            "seven_day_archive_index_sha256": provenance[
                "expanded_archive_index_sha256"
            ],
            "thirty_day_archive_index_sha256": sha256_file(run_directory / "index.json"),
            "checkpoint_sha256": checkpoint_hashes,
            "code_sha256": context["code_sha256"],
        },
        "limits": [
            "Thirty-day training labels were not mature before validation/test "
            "impressions in historical event time.",
            "Publisher-defined negative-label follow-up is independently unverified.",
            "Click time and ingestion time are unavailable; horizons start at impression.",
            "AP prevalence differs across horizons, so a larger gap alone does not "
            "identify a delay mechanism.",
            "UID intervals condition on this sampled test and fixed three seeds; "
            "no retraining or traffic-drift uncertainty.",
            "Logged impressions only; no candidate generation, online, causal, "
            "or future-period lift.",
        ],
    }
    summary["runtime"] = {
        "evaluation_seconds_before_archive": time.perf_counter() - started,
        "process_peak_rss_mib_before_archive": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        ),
        "actual_billing_verified": False,
    }
    summary_hash = spike.atomic_write_json(run_directory / "summary.json", summary)
    plot_bytes = _plot_result(summary)
    plot_hash = spike.atomic_write_bytes(run_directory / "plot.png", plot_bytes)
    archive = {
        "config_sha256": config_sha256, "protocol_sha256": PROTOCOL_SHA256,
        "test": {"path": test_path.name, "sha256": test_hash,
                 "ordered_source_ordinals_sha256": selection_lineage[
                     "ordered_source_ordinals_sha256"
                 ], "rows": TEST_ROWS},
        "artifacts": {
            "predictions": {"path": "test_predictions.tsv.gz", "sha256": prediction_hash},
            "summary": {"path": "summary.json", "sha256": summary_hash},
            "plot": {"path": "plot.png", "sha256": plot_hash},
            "training_index": {"path": "index.json",
                               "sha256": sha256_file(run_directory / "index.json")},
        },
    }
    archive_hash = spike.atomic_write_json(run_directory / "evaluation_manifest.json", archive)
    for artifact in (archive["test"], *archive["artifacts"].values()):
        spike.verify_artifact(run_directory / artifact["path"], artifact["sha256"])
    volume.commit()
    return summary, plot_bytes, archive_hash


@app.local_entrypoint()
def main(phase: str = "train", run_limit: int = 6) -> None:
    protocol_text = PROTOCOL_PATH.read_text(encoding="utf-8")
    protocol = validate_protocol(protocol_text)
    context = {
        "protocol": protocol_text,
        "expanded_manifest": scale_data.RESULT_PATH.read_text(encoding="utf-8"),
        "prior_manifest": previous_data.RESULT_PATH.read_text(encoding="utf-8"),
        "source_audit": previous_data.SOURCE_AUDIT_PATH.read_text(encoding="utf-8"),
        "sample_audit": previous_data.SAMPLE_AUDIT_PATH.read_text(encoding="utf-8"),
        "scale_result": (RESULTS / "seven_day_scale_comparison.json").read_text(
            encoding="utf-8"
        ),
        "code_sha256": {name: sha256_file(ROOT / name) for name in CODE_FILES},
    }
    _run_context(context)
    if requested_compute_at_timeout_usd() != protocol["resource_cap"][
        "max_requested_compute_usd_at_recorded_rates"
    ]:
        raise ValueError("Requested compute cap differs from the frozen protocol")
    if phase == "train":
        if not 1 <= run_limit <= len(RUN_ORDER):
            raise ValueError("Training run limit differs from the fixed study")
        for _ in range(run_limit):
            status = train_one.remote(context)
            spike.atomic_write_json(STATUS_PATH, {
                **status, "invocation_utc": datetime.now(timezone.utc).isoformat(),
            })
            print(json.dumps(status, indent=2, sort_keys=True))
            if status["status"] == "training_complete":
                break
    elif phase == "evaluate":
        summary, plot_bytes, archive_hash = evaluate.remote(context)
        spike.atomic_write_json(RESULT_PATH, summary)
        spike.atomic_write_bytes(PLOT_PATH, plot_bytes)
        status = {
            "status": "complete", "config_sha256": summary["provenance"]["config_sha256"],
            "protocol_sha256": PROTOCOL_SHA256,
            "evaluation_manifest_sha256": archive_hash,
            "test_rows": TEST_ROWS,
            "ap_hypothesis_supported_conditional_on_fixed_seeds": summary[
                "ap_hypothesis_supported_conditional_on_fixed_seeds"
            ],
            "invocation_utc": datetime.now(timezone.utc).isoformat(),
        }
        spike.atomic_write_json(STATUS_PATH, status)
        print(json.dumps(status, indent=2, sort_keys=True))
    else:
        raise ValueError("Phase must be train or evaluate")
