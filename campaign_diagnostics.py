"""Diagnose archived click and post-click conversion predictions by campaign."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import modal


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results" / "click_loss_ablation" / "623d89b5ff1c47d1"
OUTPUT = ROOT / "results" / "validation_campaign_diagnostics.json"
PLOT = ROOT / "results" / "validation_campaign_diagnostics.png"
WEIGHTS = ("0.25", "1")
SEEDS = (42, 43, 44)
TOP_CAMPAIGNS = 10
MIN_CLICKS = 100
MIN_POST_CLICK_CONVERSIONS = 50

app = modal.App("ad-ranking-campaign-diagnostics")
plot_image = modal.Image.debian_slim(python_version="3.11").uv_pip_install(
    "matplotlib==3.11.2"
)


@dataclass(frozen=True)
class ValidationScores:
    click: list[float]
    joint: list[float]
    conditional: list[float]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _select_campaigns(campaigns: list[str]) -> list[str]:
    counts = Counter(campaigns)
    return [campaign for campaign, _ in sorted(
        counts.items(), key=lambda entry: (-entry[1], entry[0])
    )[:TOP_CAMPAIGNS]]


def _read_context(
    path: Path, expected_sha256: str, expected_rows: int,
) -> tuple[list[str], list[int], list[int]]:
    _require(_sha256(path) == expected_sha256, "Validation context hash changed")
    campaigns: list[str] = []
    clicks: list[int] = []
    joints: list[int] = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        _require(reader.fieldnames is not None and {
            "row_index", "campaign", "click", "joint"
        }.issubset(reader.fieldnames), "Validation context fields changed")
        for row_index, record in enumerate(reader):
            click = int(record["click"])
            joint = int(record["joint"])
            _require(
                int(record["row_index"]) == row_index
                and click in (0, 1) and joint in (0, 1) and joint <= click,
                "Validation context row or labels changed",
            )
            campaigns.append(record["campaign"])
            clicks.append(click)
            joints.append(joint)
    _require(len(campaigns) == expected_rows, "Validation context row count changed")
    return campaigns, clicks, joints


def _read_predictions(
    path: Path, expected_sha256: str, expected_rows: int,
) -> ValidationScores:
    _require(_sha256(path) == expected_sha256, "Validation prediction hash changed")
    click_scores: list[float] = []
    joint_scores: list[float] = []
    conditional_scores: list[float] = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        _require(reader.fieldnames == [
            "split", "row_index", "joint_probability", "click_probability"
        ], "Validation prediction fields changed")
        for row_index, record in enumerate(reader):
            click_score = float(record["click_probability"])
            joint_score = float(record["joint_probability"])
            _require(
                record["split"] == "validation"
                and int(record["row_index"]) == row_index
                and math.isfinite(click_score) and 0 < click_score <= 1
                and math.isfinite(joint_score) and 0 <= joint_score <= click_score,
                "Validation prediction row or probability changed",
            )
            conditional_score = joint_score / click_score
            _require(
                math.isfinite(conditional_score) and 0 <= conditional_score <= 1,
                "Conditional probability is invalid",
            )
            click_scores.append(click_score)
            joint_scores.append(joint_score)
            conditional_scores.append(conditional_score)
    _require(len(click_scores) == expected_rows, "Validation prediction count changed")
    return ValidationScores(click_scores, joint_scores, conditional_scores)


def _binary_metrics(labels: list[int], probabilities: list[float]) -> dict[str, float]:
    from diagnose_spike import binary_log_loss, precision_recall_points

    _require(0 < sum(labels) < len(labels), "Campaign metric needs both label classes")
    return {
        "average_precision": precision_recall_points(labels, probabilities)[0],
        "log_loss": binary_log_loss(labels, probabilities),
        "mean_predicted_probability": fmean(probabilities),
    }


def _group_metrics(
    indices: list[int], clicks: list[int], joints: list[int],
    scores: ValidationScores,
) -> dict:
    group_clicks = [clicks[index] for index in indices]
    group_joints = [joints[index] for index in indices]
    click_probabilities = [scores.click[index] for index in indices]
    joint_probabilities = [scores.joint[index] for index in indices]
    clicked_indices = [index for index in indices if clicks[index]]
    click_count = sum(group_clicks)
    conversion_count = sum(group_joints)
    post_click = {"status": "suppressed", "reason": "insufficient_clicked_or_conversion_support"}
    if click_count >= MIN_CLICKS and conversion_count >= MIN_POST_CLICK_CONVERSIONS:
        post_click = {
            "status": "computed",
            **_binary_metrics(
                [joints[index] for index in clicked_indices],
                [scores.conditional[index] for index in clicked_indices],
            ),
        }
    return {
        "impressions": len(indices),
        "clicks": click_count,
        "joint_positives": conversion_count,
        "click_prevalence": click_count / len(indices),
        "joint_prevalence": conversion_count / len(indices),
        "post_click_conversion_prevalence": conversion_count / click_count if click_count else None,
        "click": _binary_metrics(group_clicks, click_probabilities),
        "joint": _binary_metrics(group_joints, joint_probabilities),
        "post_click_conversion": post_click,
    }


def extract_campaign_diagnostics(run_directory: Path = ARCHIVE) -> dict:
    """Recalculate fixed validation campaign slices from six archived runs."""
    manifest_path = run_directory / "manifest.json"
    index_path = run_directory / "index.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index = json.loads(index_path.read_text(encoding="utf-8"))
    config = manifest["config"]
    config_sha256 = hashlib.sha256(json.dumps(
        config, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    _require(
        index["status"] == "complete"
        and manifest["config_sha256"] == index["config_sha256"] == config_sha256
        and run_directory.name == config_sha256[:16]
        and config["validation_only"] is True
        and tuple(config["seeds"]) == SEEDS
        and set(WEIGHTS).issubset(config["weights"]),
        "Ablation archive identity or scope changed",
    )
    context_path = run_directory / "validation_rows.tsv.gz"
    campaigns, clicks, joints = _read_context(
        context_path, manifest["validation_rows_sha256"], config["validation_rows"]
    )
    top_campaigns = _select_campaigns(campaigns)
    groups = {campaign: [] for campaign in top_campaigns}
    groups["other"] = []
    for row_index, campaign in enumerate(campaigns):
        groups[campaign if campaign in groups else "other"].append(row_index)
    expected_keys = {
        f"click_weight_{weight.replace('.', 'p')}_seed_{seed}"
        for weight in WEIGHTS for seed in SEEDS
    }
    _require(expected_keys.issubset(index["completed"]), "Ablation runs are missing")
    runs: dict[str, dict] = {}
    for run_key in sorted(expected_keys):
        artifacts = index["completed"][run_key]
        for artifact in artifacts.values():
            _require(
                (run_directory / artifact["path"]).parent == run_directory,
                "Ablation artifact path escapes archive",
            )
            _require(_sha256(run_directory / artifact["path"]) == artifact["sha256"],
                     "Ablation artifact hash changed")
        saved_metrics = json.loads(
            (run_directory / artifacts["metrics"]["path"]).read_text(encoding="utf-8")
        )
        weight_token, seed_token = run_key.removeprefix("click_weight_").split("_seed_")
        weight = weight_token.replace("p", ".")
        _require(
            saved_metrics["config_sha256"] == config_sha256
            and saved_metrics["click_weight"] == float(weight)
            and saved_metrics["seed"] == int(seed_token)
            and saved_metrics["validation_rows"] == len(campaigns),
            "Ablation run identity changed",
        )
        scores = _read_predictions(
            run_directory / artifacts["predictions"]["path"],
            artifacts["predictions"]["sha256"], len(campaigns),
        )
        overall_click = _binary_metrics(clicks, scores.click)
        overall_joint = _binary_metrics(joints, scores.joint)
        for task, calculated in (("validation_click", overall_click),
                                 ("validation_joint", overall_joint)):
            for metric in ("average_precision", "log_loss"):
                _require(math.isclose(
                    calculated[metric], saved_metrics[task][metric], abs_tol=1e-10
                ), "Recomputed validation metric differs from archive")
        runs[run_key] = {
            group: _group_metrics(indices, clicks, joints, scores)
            for group, indices in groups.items()
        }
    paired: dict[str, dict] = {}
    for group in groups:
        candidate = [runs[f"click_weight_0p25_seed_{seed}"][group] for seed in SEEDS]
        reference = [runs[f"click_weight_1_seed_{seed}"][group] for seed in SEEDS]
        paired[group] = {
            "click_log_loss": [new["click"]["log_loss"] - old["click"]["log_loss"]
                               for new, old in zip(candidate, reference)],
            "joint_average_precision": [new["joint"]["average_precision"]
                                        - old["joint"]["average_precision"]
                                        for new, old in zip(candidate, reference)],
            "joint_log_loss": [new["joint"]["log_loss"] - old["joint"]["log_loss"]
                               for new, old in zip(candidate, reference)],
            "post_click_conversion_log_loss": [
                new["post_click_conversion"]["log_loss"]
                - old["post_click_conversion"]["log_loss"]
                if new["post_click_conversion"]["status"] == "computed"
                and old["post_click_conversion"]["status"] == "computed" else None
                for new, old in zip(candidate, reference)
            ],
        }
    return {
        "scope": "descriptive reused validation; no holdout or online-lift claim",
        "selection": (
            "top 10 campaigns by validation impression count before model outcomes; "
            "other = remainder"
        ),
        "comparison": "click weight 0.25 minus click weight 1 within each campaign and paired seed",
        "conditional_scope": (
            "post-click conversion among clicked impressions only; "
            "not full-space conversion"
        ),
        "support_gate": {
            "minimum_clicks": MIN_CLICKS,
            "minimum_post_click_conversions": MIN_POST_CLICK_CONVERSIONS,
        },
        "seeds": list(SEEDS),
        "campaigns": [*top_campaigns, "other"],
        "coverage": {
            "validation_impressions": len(campaigns),
            "top_10_impressions": sum(len(groups[group]) for group in top_campaigns),
            "other_impressions": len(groups["other"]),
            "total_clicks": sum(clicks),
            "total_joint_positives": sum(joints),
        },
        "provenance": {
            "ablation_config_sha256": config_sha256,
            "ablation_manifest_sha256": _sha256(manifest_path),
            "ablation_index_sha256": _sha256(index_path),
            "validation_rows_sha256": manifest["validation_rows_sha256"],
            "code_sha256": _sha256(Path(__file__)),
        },
        "runs": runs,
        "paired_candidate_minus_reference": paired,
    }


def _plot_campaign_diagnostics(payload: dict) -> bytes:
    import matplotlib.pyplot as plt

    campaigns = payload["campaigns"]
    paired = payload["paired_candidate_minus_reference"]
    labels = [
        f"{group} · n={payload['runs']['click_weight_1_seed_42'][group]['impressions']:,}"
        f" · conv={payload['runs']['click_weight_1_seed_42'][group]['joint_positives']:,}"
        for group in campaigns
    ]
    panels = (
        ("click_log_loss", "Click LogLoss Δ ↓"),
        ("post_click_conversion_log_loss", "Post-click conversion LogLoss Δ ↓"),
        ("joint_average_precision", "Joint AP Δ ↑"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(18, 9), sharey=True)
    figure.suptitle("Where does click-loss weight change campaign performance?",
                    x=0.06, ha="left", fontsize=18, color="#17232D")
    figure.text(0.06, 0.91,
                "Validation only · λ=.25 minus λ=1 · paired seeds 42/43/44 · "
                "campaigns selected by impression volume",
                fontsize=10, color="#40515F")
    for axis, (metric, title) in zip(axes, panels):
        for index, group in enumerate(campaigns):
            values = paired[group][metric]
            if any(value is None for value in values):
                continue
            for seed_index, (delta, color) in enumerate(
                zip(values, ("#0072B2", "#D55E00", "#009E73"))
            ):
                axis.scatter(delta, index + (seed_index - 1) * 0.14,
                             s=24, color=color, zorder=3,
                             label=f"Seed {SEEDS[seed_index]}"
                             if axis is axes[0] and index == 0 else None)
            axis.scatter(fmean(values), index, marker="D", s=34,
                         color="#17232D", zorder=4,
                         label="Mean" if axis is axes[0] and index == 0 else None)
        axis.axvline(0, color="#7D8790", linewidth=1)
        axis.set_title(title, loc="left", fontsize=11, pad=12)
        axis.set_xlabel("Difference (.25 − 1)")
        axis.grid(axis="x", color="#DEE5E9", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(campaigns)), labels)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.04), ncol=4,
                   frameon=False, fontsize=9)
    figure.text(0.06, 0.03,
                "Colored dots = seeds; black diamonds = three-seed means. "
                "Within-campaign differences only. Post-click metric uses clicked impressions; "
                "three seeds are not confidence intervals.",
                fontsize=9, color="#40515F")
    figure.subplots_adjust(left=0.23, right=0.97, top=0.83, bottom=0.11, wspace=0.25)
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=160, facecolor="white")
    plt.close(figure)
    return output.getvalue()


@app.function(image=plot_image, cpu=1, memory=1024, timeout=180)
def render_campaign_diagnostics(payload: dict) -> bytes:
    """Render saved validation diagnostics without training or source data."""
    import matplotlib

    matplotlib.use("Agg")
    return _plot_campaign_diagnostics(payload)


@app.local_entrypoint()
def main() -> None:
    """Verify archived validation predictions and save campaign diagnostics."""
    payload = extract_campaign_diagnostics()
    image_bytes = render_campaign_diagnostics.remote(payload)
    _require(image_bytes.startswith(b"\x89PNG\r\n\x1a\n"), "Modal returned invalid PNG")
    PLOT.write_bytes(image_bytes)
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {PLOT} ({len(image_bytes):,} bytes)")
