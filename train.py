"""Train three small CTR and conversion models on the saved Modal pilot sample."""

import csv
import gzip
import hashlib
import json
import random
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import modal


FEATURE_FIELDS = ("campaign", *(f"cat{number}" for number in range(1, 10)))
SAMPLE_PATH = Path("/data/pilot_100k.tsv.gz")
EXPECTED_SAMPLE_SHA256 = "036453c65ae4aca4c754d2020c8018fe0be7a5afe4b9257f102743d1b3027c69"
SAMPLE_ROWS = 100_000
LARGE_SAMPLE_PATH = Path("/data/pilot_1m.tsv.gz")
LARGE_SAMPLE_SHA256 = "175d5ec4018b840a3048783acd347879984b1f7e0e3e6d89319744889b09a2b5"
LARGE_SAMPLE_ROWS = 1_000_000
LARGE_SEEDS = (42, 43, 44)
DATA_AUDIT_PATH = Path(__file__).resolve().parent / "results" / "pilot_1m_data.json"
SOURCE_REVISION = "904188a63cbad78bee43cd26ff5ee4ac77903986"
SEED = 42
BATCH_SIZE = 1024
MAX_EPOCHS = 12
PATIENCE = 3
LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.00001
RESULT_PATH = Path(__file__).resolve().parent / "results" / "pilot_100k.json"
LARGE_RESULT_PATH = Path(__file__).resolve().parent / "results" / "pilot_1m_3seeds.json"
CURVE_RESULT_PATH = Path(__file__).resolve().parent / "results" / "pilot_1m_learning_curve.json"
CONTROL_RESULT_PATH = (
    Path(__file__).resolve().parent / "results" / "pilot_1m_single_task_control.json"
)
CURVE_TRAIN_SIZES = (70_000, 175_000, 350_000, 699_999)
SUBSET_SEED = 1729
CONTROL_RECIPES = {
    "linear_two_head": "click_bce_plus_joint_bce",
    "shared_bottom": "click_bce_plus_joint_bce",
    "mmoe_3_experts": "click_bce_plus_joint_bce",
    "shared_bottom_joint_only": "joint_bce_only",
    "direct_joint_mlp": "joint_bce_only",
}

app = modal.App("ad-multitask-ranking-training")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("scikit-learn==1.9.1")
    .uv_pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .add_local_python_source("models")
)


@dataclass(frozen=True)
class Impression:
    timestamp: int
    categories: tuple[str, ...]
    click: int
    conversion: int
    conversion_id: str
    uid: str = ""
    conversion_timestamp: int = -1

    @property
    def joint(self) -> int:
        return self.click * self.conversion


@dataclass(frozen=True)
class Vocabulary:
    mappings: tuple[dict[str, int], ...]
    unknown_ids: tuple[int, ...]
    size: int


@dataclass(frozen=True)
class TrainingSample:
    path: Path
    sha256: str
    rows: int
    seeds: tuple[int, ...]
    result_path: Path


def training_sample(sample_size: int) -> TrainingSample:
    if sample_size == SAMPLE_ROWS:
        return TrainingSample(
            SAMPLE_PATH, EXPECTED_SAMPLE_SHA256, SAMPLE_ROWS, (SEED,), RESULT_PATH
        )
    if sample_size == LARGE_SAMPLE_ROWS:
        return TrainingSample(
            LARGE_SAMPLE_PATH,
            LARGE_SAMPLE_SHA256,
            LARGE_SAMPLE_ROWS,
            LARGE_SEEDS,
            LARGE_RESULT_PATH,
        )
    raise ValueError(f"Unsupported sample size: {sample_size}")


def parse_impression(row: dict[str, str]) -> Impression:
    click = int(row["click"])
    conversion = int(row["conversion"])
    if click not in (0, 1) or conversion not in (0, 1):
        raise ValueError("Click and conversion labels must be binary")
    return Impression(
        timestamp=int(row["timestamp"]),
        categories=tuple(row[field] for field in FEATURE_FIELDS),
        click=click,
        conversion=conversion,
        conversion_id=row["conversion_id"],
        uid=row["uid"],
        conversion_timestamp=int(row["conversion_timestamp"]),
    )


def split_impressions(
    impressions: list[Impression],
) -> tuple[dict[str, list[Impression]], tuple[int, int]]:
    if len(impressions) < 7:
        raise ValueError("At least seven impressions are needed for nonempty splits")
    ordered = sorted(impressions, key=lambda impression: impression.timestamp)
    train_end = ordered[int(len(ordered) * 0.70)].timestamp
    validation_end = ordered[int(len(ordered) * 0.85)].timestamp
    splits: dict[str, list[Impression]] = {"train": [], "validation": [], "test": []}
    for impression in ordered:
        if impression.timestamp < train_end:
            splits["train"].append(impression)
        elif impression.timestamp < validation_end:
            splits["validation"].append(impression)
        else:
            splits["test"].append(impression)
    if any(not members for members in splits.values()):
        raise ValueError("Timestamp ties left an empty split")
    return splits, (train_end, validation_end)


def nested_training_indices(total_rows: int, size: int, subset_seed: int) -> list[int]:
    """Select a nested, label-independent training subset in original row order."""
    if total_rows < 1 or size < 1 or size > total_rows:
        raise ValueError("Learning-curve training size is invalid")
    ordering = list(range(total_rows))
    random.Random(subset_seed).shuffle(ordering)
    return sorted(ordering[:size])


def fingerprint_indices(indices: list[int]) -> str:
    """Identify the exact ordered rows used for one curve point."""
    digest = hashlib.sha256()
    for index in indices:
        digest.update(index.to_bytes(4, "big"))
    return digest.hexdigest()


def fit_vocabulary(impressions: Iterable[Impression]) -> Vocabulary:
    train_rows = list(impressions)
    if not train_rows:
        raise ValueError("Training split is empty")
    mappings: list[dict[str, int]] = []
    unknown_ids: list[int] = []
    next_id = 1
    for position in range(len(FEATURE_FIELDS)):
        categories = sorted({row.categories[position] for row in train_rows})
        unknown_ids.append(0)
        mappings.append(
            {category: next_id + offset for offset, category in enumerate(categories)}
        )
        next_id += len(categories)
    return Vocabulary(tuple(mappings), tuple(unknown_ids), next_id)


def encode_impressions(
    impressions: Iterable[Impression], vocabulary: Vocabulary
) -> tuple[list[list[int]], dict[str, int]]:
    encoded: list[list[int]] = []
    unknown_counts = dict.fromkeys(FEATURE_FIELDS, 0)
    for impression in impressions:
        category_ids = []
        for position, field in enumerate(FEATURE_FIELDS):
            category = impression.categories[position]
            mapping = vocabulary.mappings[position]
            if category not in mapping:
                unknown_counts[field] += 1
            category_ids.append(mapping.get(category, vocabulary.unknown_ids[position]))
        encoded.append(category_ids)
    return encoded, unknown_counts


def expected_calibration_error(
    labels: list[int], probabilities: list[float], bins: int = 10
) -> float:
    if not labels or len(labels) != len(probabilities) or bins < 1:
        raise ValueError("Labels, probabilities, and bin count must be valid")
    counts = [0] * bins
    label_sums = [0.0] * bins
    probability_sums = [0.0] * bins
    for label, probability in zip(labels, probabilities):
        if label not in (0, 1) or not 0.0 <= probability <= 1.0:
            raise ValueError("Labels must be binary and probabilities must be in [0, 1]")
        index = min(int(probability * bins), bins - 1)
        counts[index] += 1
        label_sums[index] += label
        probability_sums[index] += probability
    return sum(
        abs(label_sums[index] - probability_sums[index]) / len(labels)
        for index in range(bins)
    )


def summarize_metric_runs(
    metric_runs: list[dict[str, dict[str, float]]],
) -> dict[str, dict[str, dict[str, float]]]:
    if not metric_runs:
        raise ValueError("At least one metric run is needed")
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for group, first_scores in metric_runs[0].items():
        summary[group] = {}
        for metric in first_scores:
            values = [run[group][metric] for run in metric_runs]
            summary[group][metric] = {
                "mean": statistics.fmean(values),
                "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
                "min": min(values),
                "max": max(values),
            }
    return summary


def validate_control_request(
    sample_size: int, learning_curve: bool, single_task_control: bool
) -> None:
    if single_task_control and (sample_size != LARGE_SAMPLE_ROWS or learning_curve):
        raise ValueError("Single-task control requires only the audited million-row sample")


def should_select_joint_checkpoint(validation_loss: float, best_loss: float) -> bool:
    return validation_loss < best_loss - 0.00001


def read_sample(sample: TrainingSample) -> tuple[list[Impression], str]:
    with sample.path.open("rb") as sample_file:
        sample_sha256 = hashlib.file_digest(sample_file, "sha256").hexdigest()
    if sample_sha256 != sample.sha256:
        raise ValueError(f"Unexpected pilot sample SHA256: {sample_sha256}")
    with gzip.open(sample.path, "rt", encoding="utf-8", newline="") as sample_file:
        reader = csv.DictReader(sample_file, delimiter="\t")
        required = {
            "timestamp", "click", "conversion", "conversion_id", "uid",
            "conversion_timestamp", *FEATURE_FIELDS,
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Pilot sample is missing required fields")
        impressions = [parse_impression(row) for row in reader]
    if len(impressions) != sample.rows:
        raise ValueError(f"Expected {sample.rows} impressions, found {len(impressions)}")
    return impressions, sample_sha256


def validate_large_sample_audit(
    audit: dict[str, object], sample: TrainingSample, sampler_sha256: str
) -> None:
    expected = {
        "source_label_validation": "passed",
        "source_revision": SOURCE_REVISION,
        "sample_seed": SEED,
        "sample_rows": sample.rows,
        "sample_gzip_sha256": sample.sha256,
        "sample_volume_path": str(sample.path),
        "sampler_code_sha256": sampler_sha256,
    }
    for field, expected_value in expected.items():
        if audit.get(field) != expected_value:
            raise ValueError(f"Data audit {field} does not match the saved sample")


def validate_training_splits(
    result: dict[str, object], audit: dict[str, object]
) -> None:
    if list(result["split_boundaries_seconds"]) != audit["split_boundaries_seconds"]:
        raise ValueError("Training split boundaries differ from the data audit")
    if result["conversion_without_click_rows"] != audit["conversion_without_click_rows"]:
        raise ValueError("Training joint labels differ from the data audit")
    for name in ("train", "validation", "test"):
        observed = result["splits"][name]
        expected = audit["splits"][name]
        for observed_field, expected_field in (
            ("rows", "rows"),
            ("click_positive", "click"),
            ("joint_positive", "joint"),
        ):
            if observed[observed_field] != expected[expected_field]:
                raise ValueError(f"Training {name} {observed_field} differs from the data audit")


def validate_curve_result(
    result: dict[str, object], audit: dict[str, object], training_rows: int
) -> None:
    if result["sample_sha256"] != audit["sample_gzip_sha256"]:
        raise ValueError("Learning curve sample hash differs from the data audit")
    if list(result["split_boundaries_seconds"]) != audit["split_boundaries_seconds"]:
        raise ValueError("Learning curve time boundaries differ from the data audit")
    if result["conversion_without_click_rows"] != audit["conversion_without_click_rows"]:
        raise ValueError("Learning curve joint labels differ from the data audit")
    if result["splits"]["train"]["rows"] != training_rows:
        raise ValueError("Learning curve training row count differs from the selected size")
    if result["subset_selection"]["seed"] != SUBSET_SEED:
        raise ValueError("Learning curve subset seed changed")
    if result["subset_selection"]["train_rows"] != training_rows:
        raise ValueError("Learning curve subset metadata differs from the selected size")
    if len(result["subset_selection"]["index_sha256"]) != 64:
        raise ValueError("Learning curve subset fingerprint is missing")
    for name in ("validation", "test"):
        observed = result["splits"][name]
        expected = audit["splits"][name]
        for observed_field, expected_field in (
            ("rows", "rows"),
            ("click_positive", "click"),
            ("joint_positive", "joint"),
        ):
            if observed[observed_field] != expected[expected_field]:
                raise ValueError(f"Learning curve {name} {observed_field} changed")


@app.function(image=image, cpu=2.0, memory=8192, timeout=1800, volumes={"/data": volume})
def run_training(
    sample_size: int = SAMPLE_ROWS, training_rows: int = 0,
    single_task_control: bool = False,
) -> dict[str, object]:
    import sklearn
    import torch
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
    from torch.nn import functional as torch_functional

    from models import DirectJoint, LinearTwoHead, MultiGateMixtureOfExperts, SharedBottom

    torch.set_num_threads(2)
    validate_control_request(sample_size, bool(training_rows), single_task_control)
    sample = training_sample(sample_size)
    impressions, sample_sha256 = read_sample(sample)
    splits, boundaries = split_impressions(impressions)
    selected_indices: list[int] = []
    if training_rows:
        if sample_size != LARGE_SAMPLE_ROWS:
            raise ValueError("Learning curve requires the audited million-row sample")
        if len(splits["train"]) != CURVE_TRAIN_SIZES[-1] or training_rows not in CURVE_TRAIN_SIZES:
            raise ValueError("Learning-curve training size does not match the audited split")
        selected_indices = nested_training_indices(
            len(splits["train"]), training_rows, SUBSET_SEED
        )
        splits["train"] = [splits["train"][index] for index in selected_indices]
    vocabulary = fit_vocabulary(splits["train"])
    torch_features = {}
    torch_clicks = {}
    torch_joints = {}
    split_details = {}
    for name, members in splits.items():
        encoded, unknown_counts = encode_impressions(members, vocabulary)
        torch_features[name] = torch.tensor(encoded, dtype=torch.long)
        torch_clicks[name] = torch.tensor([row.click for row in members], dtype=torch.float32)
        torch_joints[name] = torch.tensor([row.joint for row in members], dtype=torch.float32)
        split_details[name] = {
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

    def objective(model: torch.nn.Module, split_name: str) -> torch.Tensor:
        click_probability, conditional_probability = model(torch_features[split_name])
        joint_probability = click_probability * conditional_probability
        return torch_functional.binary_cross_entropy(
            click_probability, torch_clicks[split_name]
        ) + torch_functional.binary_cross_entropy(joint_probability, torch_joints[split_name])

    def score_binary(labels: list[int], probabilities: list[float]) -> dict[str, float]:
        return {
            "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
            "average_precision": float(average_precision_score(labels, probabilities)),
            "brier_score": float(brier_score_loss(labels, probabilities)),
            "ece_10_bins": expected_calibration_error(labels, probabilities),
        }

    def check_unknown_embedding(model: torch.nn.Module) -> None:
        for embedding in model.modules():
            if isinstance(embedding, torch.nn.Embedding):
                if embedding.padding_idx != 0 or torch.any(embedding.weight[0] != 0):
                    raise AssertionError("Unknown category embedding must stay zero")

    def run_control() -> dict[str, object]:
        control_factories = {
            "linear_two_head": lambda: LinearTwoHead(vocabulary.size),
            "shared_bottom": lambda: SharedBottom(vocabulary.size, len(FEATURE_FIELDS)),
            "mmoe_3_experts": lambda: MultiGateMixtureOfExperts(
                vocabulary.size, len(FEATURE_FIELDS)
            ),
            "shared_bottom_joint_only": lambda: SharedBottom(
                vocabulary.size, len(FEATURE_FIELDS)
            ),
            "direct_joint_mlp": lambda: DirectJoint(
                vocabulary.size, len(FEATURE_FIELDS)
            ),
        }

        def joint_prediction(
            model: torch.nn.Module, categories: torch.Tensor, name: str
        ) -> tuple[torch.Tensor | None, torch.Tensor]:
            if name == "direct_joint_mlp":
                return None, model(categories)
            click_probability, conditional_probability = model(categories)
            return click_probability, click_probability * conditional_probability

        def control_training_loss(
            model: torch.nn.Module, categories: torch.Tensor,
            click_targets: torch.Tensor, joint_targets: torch.Tensor, name: str,
        ) -> torch.Tensor:
            click_probability, joint_probability = joint_prediction(model, categories, name)
            loss = torch_functional.binary_cross_entropy(joint_probability, joint_targets)
            if CONTROL_RECIPES[name] == "click_bce_plus_joint_bce":
                if click_probability is None:
                    raise AssertionError("Click-supervised recipe has no click output")
                loss = loss + torch_functional.binary_cross_entropy(
                    click_probability, click_targets
                )
            return loss

        def verify_loss_routes() -> None:
            categories = torch.tensor([[1], [2]], dtype=torch.long)
            joint_targets = torch.zeros(2)
            no_clicks = torch.zeros(2)
            all_clicks = torch.ones(2)
            direct = DirectJoint(3, 1)
            factorized = SharedBottom(3, 1)
            with torch.no_grad():
                for model in (direct, factorized):
                    for parameter in model.parameters():
                        parameter.zero_()
                direct.joint_head.bias.fill_(-1.0)
                factorized.click_head.bias.fill_(1.0)
                factorized.conversion_head.bias.fill_(-1.0)
                direct_scores = direct(categories)
                click_scores, conditional_scores = factorized(categories)
                expected_direct = torch_functional.binary_cross_entropy(
                    direct_scores, joint_targets
                )
                expected_joint_only = torch_functional.binary_cross_entropy(
                    click_scores * conditional_scores, joint_targets
                )
                expected_click_change = (
                    torch_functional.binary_cross_entropy(click_scores, all_clicks)
                    - torch_functional.binary_cross_entropy(click_scores, no_clicks)
                )
                direct_no_clicks = control_training_loss(
                    direct, categories, no_clicks, joint_targets, "direct_joint_mlp"
                )
                direct_all_clicks = control_training_loss(
                    direct, categories, all_clicks, joint_targets, "direct_joint_mlp"
                )
                joint_only_no_clicks = control_training_loss(
                    factorized, categories, no_clicks, joint_targets,
                    "shared_bottom_joint_only",
                )
                joint_only_all_clicks = control_training_loss(
                    factorized, categories, all_clicks, joint_targets,
                    "shared_bottom_joint_only",
                )
                multitask_no_clicks = control_training_loss(
                    factorized, categories, no_clicks, joint_targets, "shared_bottom"
                )
                multitask_all_clicks = control_training_loss(
                    factorized, categories, all_clicks, joint_targets, "shared_bottom"
                )
            if not torch.allclose(direct_no_clicks, expected_direct):
                raise AssertionError("Direct model did not use its joint head")
            if not torch.allclose(joint_only_no_clicks, expected_joint_only):
                raise AssertionError("Joint-only factorized loss differs from joint BCE")
            if not torch.allclose(direct_no_clicks, direct_all_clicks):
                raise AssertionError("Direct joint loss depends on click labels")
            if not torch.allclose(joint_only_no_clicks, joint_only_all_clicks):
                raise AssertionError("Joint-only factorized loss depends on click labels")
            if torch.allclose(multitask_no_clicks, multitask_all_clicks):
                raise AssertionError("Multitask loss ignored click labels")
            if not torch.allclose(
                multitask_all_clicks - multitask_no_clicks, expected_click_change
            ):
                raise AssertionError("Multitask click-loss contribution is incorrect")

        def score_control_partition(
            model: torch.nn.Module, split_name: str, name: str
        ) -> dict[str, float]:
            joint_scores: list[float] = []
            with torch.inference_mode():
                for start in range(0, len(splits[split_name]), BATCH_SIZE):
                    _, joint_probability = joint_prediction(
                        model, torch_features[split_name][start : start + BATCH_SIZE], name
                    )
                    joint_scores.extend(joint_probability.tolist())
            return score_binary(
                [row.joint for row in splits[split_name]], joint_scores
            )

        def fit_control_model(
            name: str, build_model: Callable[[], torch.nn.Module], seed: int
        ) -> dict[str, object]:
            torch.manual_seed(seed)
            model = build_model()
            check_unknown_embedding(model)
            started = time.perf_counter()
            optimizer = torch.optim.Adam(
                model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
            )
            generator = torch.Generator().manual_seed(seed)
            best_validation = float("inf")
            best_epoch = 0
            best_state = None
            stale_epochs = 0
            for epoch in range(1, MAX_EPOCHS + 1):
                model.train()
                ordering = torch.randperm(len(splits["train"]), generator=generator)
                for start in range(0, len(ordering), BATCH_SIZE):
                    selected = ordering[start : start + BATCH_SIZE]
                    optimizer.zero_grad()
                    loss = control_training_loss(
                        model, torch_features["train"][selected],
                        torch_clicks["train"][selected],
                        torch_joints["train"][selected], name,
                    )
                    loss.backward()
                    optimizer.step()
                model.eval()
                with torch.inference_mode():
                    _, validation_probability = joint_prediction(
                        model, torch_features["validation"], name
                    )
                    validation_loss = float(torch_functional.binary_cross_entropy(
                        validation_probability, torch_joints["validation"]
                    ))
                if should_select_joint_checkpoint(validation_loss, best_validation):
                    best_validation = validation_loss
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
                raise RuntimeError(f"No checkpoint selected for {name} seed {seed}")
            model.load_state_dict(best_state)
            check_unknown_embedding(model)
            training_seconds = time.perf_counter() - started
            model.eval()
            return {
                "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                "best_epoch": best_epoch,
                "epochs_ran": epoch,
                "hit_epoch_cap": epoch == MAX_EPOCHS,
                "best_validation_joint_bce": best_validation,
                "training_seconds": training_seconds,
                "train_joint": score_control_partition(model, "train", name),
                "validation_joint": score_control_partition(model, "validation", name),
                "test_joint": score_control_partition(model, "test", name),
            }

        verify_loss_routes()
        control_results = {}
        for name, build_model in control_factories.items():
            runs = {
                str(seed): fit_control_model(name, build_model, seed)
                for seed in sample.seeds
            }
            parameter_counts = {run["parameter_count"] for run in runs.values()}
            if len(parameter_counts) != 1:
                raise AssertionError(f"Parameter count changed across seeds for {name}")
            control_results[name] = {
                "training_loss": CONTROL_RECIPES[name],
                "output_factorization": (
                    "direct_joint" if name == "direct_joint_mlp" else "click_times_conditional"
                ),
                "parameter_count": parameter_counts.pop(),
                "runs": runs,
                "aggregate": summarize_metric_runs([
                    {group: run[group] for group in (
                        "train_joint", "validation_joint", "test_joint"
                    )}
                    for run in runs.values()
                ]),
            }

        positive_ids = {
            name: {row.conversion_id for row in members if row.joint == 1}
            for name, members in splits.items()
        }
        return {
            "experiment": "single-task joint-conversion control",
            "loss_route_self_check": "passed",
            "sample_sha256": sample_sha256,
            "sample_rows": len(impressions),
            "features": FEATURE_FIELDS,
            "label_definition": (
                "joint = click * conversion; conversion within 30 days after impression"
            ),
            "conversion_without_click_rows": sum(
                row.conversion == 1 and row.click == 0 for row in impressions
            ),
            "split_boundaries_seconds": boundaries,
            "splits": split_details,
            "positive_conversion_id_overlap": {
                "train_validation": len(positive_ids["train"] & positive_ids["validation"]),
                "train_test": len(positive_ids["train"] & positive_ids["test"]),
                "validation_test": len(positive_ids["validation"] & positive_ids["test"]),
            },
            "vocabulary_size": vocabulary.size,
            "unknown_embedding_strategy": "shared fixed zero index 0",
            "vocabulary_field_sizes": {
                field: len(vocabulary.mappings[position])
                for position, field in enumerate(FEATURE_FIELDS)
            },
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
                "selection": "minimum validation joint BCE (LogLoss)",
            },
            "packages": {"torch": str(torch.__version__), "scikit_learn": sklearn.__version__},
            "models": control_results,
            "seeds": sample.seeds,
            "seed_scope": "model initialization and training order on one fixed sample",
            "primary_comparison": "validation joint LogLoss and average precision",
            "secondary_metrics": "validation joint Brier score and 10-bin ECE",
            "comparison_scope": (
                "direct_joint_mlp versus shared_bottom is a recipe comparison; "
                "shared_bottom_joint_only versus shared_bottom isolates the click-loss term"
            ),
            "test_scope": "supplementary exploratory; already viewed in earlier experiments",
            "train_scope": "supplementary in-sample diagnostic",
            "evaluation_scope": "retrospective time-slice holdout on subsampled Criteo impressions",
        }

    if single_task_control:
        return run_control()

    model_factories = {
        "linear_two_head": lambda: LinearTwoHead(vocabulary.size),
        "shared_bottom": lambda: SharedBottom(vocabulary.size, len(FEATURE_FIELDS)),
        "mmoe_3_experts": lambda: MultiGateMixtureOfExperts(
            vocabulary.size, len(FEATURE_FIELDS)
        ),
    }
    model_results = {}

    click_labels = [row.click for row in splits["test"]]
    joint_labels = [row.joint for row in splits["test"]]
    clicked_positions = [index for index, label in enumerate(click_labels) if label == 1]
    clicked_conversion_labels = [
        splits["test"][index].conversion for index in clicked_positions
    ]
    curve_labels = {
        name: {
            "click": [row.click for row in splits[name]],
            "joint": [row.joint for row in splits[name]],
        }
        for name in ("train", "validation")
    } if training_rows else {}

    def score_partition(
        model: torch.nn.Module, split_name: str
    ) -> dict[str, dict[str, float]]:
        click_scores: list[float] = []
        joint_scores: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(splits[split_name]), BATCH_SIZE):
                click_probability, conditional_probability = model(
                    torch_features[split_name][start : start + BATCH_SIZE]
                )
                click_scores.extend(click_probability.tolist())
                joint_scores.extend(
                    (click_probability * conditional_probability).tolist()
                )
        return {
            f"{split_name}_click": score_binary(
                curve_labels[split_name]["click"], click_scores
            ),
            f"{split_name}_joint": score_binary(
                curve_labels[split_name]["joint"], joint_scores
            ),
        }

    def fit_and_score(
        name: str, build_model: Callable[[], torch.nn.Module], seed: int
    ) -> dict[str, object]:
        torch.manual_seed(seed)
        model = build_model()
        check_unknown_embedding(model)
        started = time.perf_counter()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
        generator = torch.Generator().manual_seed(seed)
        best_validation = float("inf")
        best_epoch = 0
        best_state = None
        stale_epochs = 0
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            ordering = torch.randperm(len(splits["train"]), generator=generator)
            for start in range(0, len(ordering), BATCH_SIZE):
                selected = ordering[start : start + BATCH_SIZE]
                optimizer.zero_grad()
                click_probability, conditional_probability = model(
                    torch_features["train"][selected]
                )
                joint_probability = click_probability * conditional_probability
                loss = torch_functional.binary_cross_entropy(
                    click_probability, torch_clicks["train"][selected]
                ) + torch_functional.binary_cross_entropy(
                    joint_probability, torch_joints["train"][selected]
                )
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.inference_mode():
                validation_loss = float(objective(model, "validation"))
            if validation_loss < best_validation - 0.00001:
                best_validation = validation_loss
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
            raise RuntimeError(f"No checkpoint selected for {name} seed {seed}")
        model.load_state_dict(best_state)
        check_unknown_embedding(model)
        training_seconds = time.perf_counter() - started
        model.eval()
        with torch.inference_mode():
            click_probability, conditional_probability = model(torch_features["test"])
        click_scores = click_probability.tolist()
        conditional_scores = conditional_probability.tolist()
        joint_scores = (click_probability * conditional_probability).tolist()
        run_result = {
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "best_epoch": best_epoch,
            "epochs_ran": epoch,
            "best_validation_objective": best_validation,
            "training_seconds": training_seconds,
            "test_click": score_binary(click_labels, click_scores),
            "test_joint": score_binary(joint_labels, joint_scores),
            "test_conditional_on_clicked": score_binary(
                clicked_conversion_labels,
                [conditional_scores[index] for index in clicked_positions],
            ),
        }
        if training_rows:
            run_result["hit_epoch_cap"] = epoch == MAX_EPOCHS
            run_result.update(score_partition(model, "train"))
            run_result.update(score_partition(model, "validation"))
        return run_result

    for name, build_model in model_factories.items():
        runs = {str(seed): fit_and_score(name, build_model, seed) for seed in sample.seeds}
        if len(sample.seeds) == 1:
            model_results[name] = runs[str(sample.seeds[0])]
            continue
        parameter_counts = {run["parameter_count"] for run in runs.values()}
        if len(parameter_counts) != 1:
            raise AssertionError(f"Parameter count changed across seeds for {name}")
        metric_runs = [
            {
                group: run[group]
                for group in ("test_click", "test_joint", "test_conditional_on_clicked")
            }
            for run in runs.values()
        ]
        model_results[name] = {
            "parameter_count": parameter_counts.pop(),
            "runs": runs,
            "aggregate_test": summarize_metric_runs(metric_runs),
        }
        if training_rows:
            curve_metric_runs = [
                {
                    group: run[group]
                    for group in (
                        "train_click",
                        "train_joint",
                        "validation_click",
                        "validation_joint",
                    )
                }
                for run in runs.values()
            ]
            model_results[name]["aggregate_curve"] = summarize_metric_runs(
                curve_metric_runs
            )

    positive_ids = {
        name: {row.conversion_id for row in members if row.joint == 1}
        for name, members in splits.items()
    }
    result = {
        "sample_sha256": sample_sha256,
        "sample_rows": len(impressions),
        "features": FEATURE_FIELDS,
        "label_definition": (
            "joint = click * conversion; conversion within 30 days after impression"
        ),
        "conversion_without_click_rows": sum(
            row.conversion == 1 and row.click == 0 for row in impressions
        ),
        "split_boundaries_seconds": boundaries,
        "splits": split_details,
        "positive_conversion_id_overlap": {
            "train_validation": len(positive_ids["train"] & positive_ids["validation"]),
            "train_test": len(positive_ids["train"] & positive_ids["test"]),
            "validation_test": len(positive_ids["validation"] & positive_ids["test"]),
        },
        "vocabulary_size": vocabulary.size,
        "unknown_embedding_strategy": "shared fixed zero index 0",
        "vocabulary_field_sizes": {
            field: len(vocabulary.mappings[position])
            for position, field in enumerate(FEATURE_FIELDS)
        },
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
            "selection": "minimum validation click BCE plus joint BCE",
        },
        "packages": {"torch": str(torch.__version__), "scikit_learn": sklearn.__version__},
        "models": model_results,
        "evaluation_scope": "retrospective time-slice holdout on subsampled Criteo impressions",
    }
    if len(sample.seeds) == 1:
        result["seed"] = sample.seeds[0]
    else:
        result["seeds"] = sample.seeds
        result["seed_scope"] = "model initialization and training order on one fixed sample"
    if training_rows:
        result["subset_selection"] = {
            "seed": SUBSET_SEED,
            "train_rows": training_rows,
            "index_sha256": fingerprint_indices(selected_indices),
            "selected_from_train_rows": CURVE_TRAIN_SIZES[-1],
            "label_independent": True,
        }
        result["test_scope"] = "supplementary exploratory; already viewed in earlier experiments"
    return result


@app.local_entrypoint()
def main(
    sample_size: int = SAMPLE_ROWS, learning_curve: bool = False,
    single_task_control: bool = False,
) -> None:
    sample = training_sample(sample_size)
    validate_control_request(sample_size, learning_curve, single_task_control)
    if learning_curve and sample_size != LARGE_SAMPLE_ROWS:
        raise ValueError("Learning curve requires the audited million-row sample")
    audit: dict[str, object] | None = None
    audit_bytes = b""
    if sample_size == LARGE_SAMPLE_ROWS:
        audit_bytes = DATA_AUDIT_PATH.read_bytes()
        audit = json.loads(audit_bytes)
        sampler_sha256 = hashlib.sha256(
            Path(__file__).with_name("pilot.py").read_bytes()
        ).hexdigest()
        validate_large_sample_audit(audit, sample, sampler_sha256)

    if learning_curve:
        started = time.perf_counter()
        points = {}
        for size in CURVE_TRAIN_SIZES:
            remote_started = time.perf_counter()
            point = run_training.remote(sample_size, size)
            validate_curve_result(point, audit, size)
            point["remote_call_wall_seconds"] = time.perf_counter() - remote_started
            points[str(size)] = point
        result = {
            "experiment": "nested training size with fixed validation and test slices",
            "training_sizes": CURVE_TRAIN_SIZES,
            "subset_seed": SUBSET_SEED,
            "model_seeds": LARGE_SEEDS,
            "primary_curve_metrics": ("train_joint", "validation_joint"),
            "test_scope": "supplementary exploratory; already viewed in earlier experiments",
            "evaluation_scope": "retrospective on one subsampled Criteo sample",
            "sample_sha256": sample.sha256,
            "data_audit_sha256": hashlib.sha256(audit_bytes).hexdigest(),
            "sampler_code_sha256": audit["sampler_code_sha256"],
            "source_revision": audit["source_revision"],
            "points": points,
            "local_entrypoint_wall_seconds": time.perf_counter() - started,
            "code_sha256": {
                name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ("train.py", "models.py")
            },
        }
        CURVE_RESULT_PATH.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"Saved {CURVE_RESULT_PATH}")
        return

    result = run_training.remote(sample_size, 0, single_task_control)
    if audit is not None:
        validate_training_splits(result, audit)
        result["data_audit_sha256"] = hashlib.sha256(audit_bytes).hexdigest()
        result["sampler_code_sha256"] = audit["sampler_code_sha256"]
        result["source_revision"] = audit["source_revision"]
    result["code_sha256"] = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("train.py", "models.py")
    }
    result_path = CONTROL_RESULT_PATH if single_task_control else sample.result_path
    result_path.parent.mkdir(exist_ok=True)
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Saved {result_path}")
    if single_task_control:
        print(json.dumps(
            {
                name: details["aggregate"]["validation_joint"]
                for name, details in result["models"].items()
            },
            indent=2,
            sort_keys=True,
        ))
        return
    if len(sample.seeds) == 1:
        print(json.dumps(result["models"], indent=2, sort_keys=True))
    else:
        print(
            json.dumps(
                {
                    name: details["aggregate_test"]["test_joint"]
                    for name, details in result["models"].items()
                },
                indent=2,
                sort_keys=True,
            )
        )
