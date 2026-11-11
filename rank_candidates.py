"""Score bounded candidate sets with the frozen seven-day MMoE checkpoint."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import time
from pathlib import Path

import modal

import horizon_study
import shadow_scoring as shadow
import spike
from seven_day_train import sha256_file
from train import FEATURE_FIELDS, encode_impressions

ROOT = Path(__file__).resolve().parent
RESULT_PATH = ROOT / "results" / "rank_candidates.json"
STATUS_PATH = ROOT / "results" / "shadow_scoring_status.json"
COMPARISON_PATH = ROOT / "results" / "seven_day_scale_comparison.json"
STATUS_SHA256 = "1068a275f15fede71ed32b161155cc3df076a8ed31a17777de1203aaf8c937a5"
ARCHIVE_INDEX_SHA256 = "7e2b9abf417d9a5aae7ac71d49f7c2c63351c947e0b6f9043004a7378ea95f5d"
CHECKPOINT_SHA256 = "f176b37b33a6524049e2fe0feb3c1996ff58fe1179bcb591bbaf9f1a62cb9a9d"
RUN_DIRECTORY = Path("/data/shadow_scoring/a0c38149d0b8ea3b")
MODEL_ARM = "mmoe_3_experts"
SAMPLE_COUNT = 50
WARM_REPETITIONS = 128
MAX_CANDIDATES = 500
CPU_CORES = 2.0
MEMORY_MIB = 2048
TIMEOUT_SECONDS = 300
CODE_FILES = ("rank_candidates.py", "horizon_study.py", "shadow_scoring.py",
              "train.py", "models.py", "spike.py", "seven_day_train.py")
REQUEST_FIELDS = frozenset(("candidate_id", *FEATURE_FIELDS))

app = modal.App("ad-multitask-ranking-candidate-request")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = horizon_study.image.add_local_python_source("horizon_study", "shadow_scoring")


def requested_compute_at_timeout_usd() -> float:
    return TIMEOUT_SECONDS * (
        CPU_CORES * shadow.CPU_USD_PER_CORE_SECOND
        + MEMORY_MIB / 1024 * shadow.MEMORY_USD_PER_GIB_SECOND
    )


def validate_request(candidates: object, top_k: object) -> list[dict[str, str]]:
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= MAX_CANDIDATES:
        raise ValueError("Candidates must be a list of 1 to 500 rows")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= len(candidates):
        raise ValueError("top_k must be an integer from 1 through candidate count")
    candidate_ids: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, dict) or candidate.keys() != REQUEST_FIELDS:
            raise ValueError("Each candidate needs only candidate_id and the ten feature fields")
        if any(not isinstance(candidate[field], str) or not candidate[field]
               for field in REQUEST_FIELDS):
            raise ValueError("Candidate IDs and feature categories must be nonempty strings")
        candidate_id = candidate["candidate_id"]
        if candidate_id in candidate_ids:
            raise ValueError("Candidate IDs must be unique")
        candidate_ids.add(candidate_id)
    return candidates


def rank_probabilities(candidate_ids: list[str], clicks: list[float],
                       conditionals: list[float], top_k: int) -> list[dict[str, float | str]]:
    if not (len(candidate_ids) == len(clicks) == len(conditionals)
            and 1 <= top_k <= len(candidate_ids)):
        raise ValueError("Candidate IDs and model outputs must have matching lengths")
    ranked = []
    for candidate_id, click, conditional in zip(candidate_ids, clicks, conditionals):
        if not (math.isfinite(click) and math.isfinite(conditional)
                and 0 <= click <= 1 and 0 <= conditional <= 1):
            raise ValueError("Model produced an invalid probability")
        ranked.append({
            "candidate_id": candidate_id,
            "p_click": click,
            "p_conversion_given_click_7d_after_impression": conditional,
            "p_joint": click * conditional,
        })
    ranked.sort(key=lambda score: (-score["p_joint"], score["candidate_id"]))
    return ranked[:top_k]


def verify_sample_parity(scores: list[dict[str, float | str]],
                         expected: dict[str, tuple[float, float, float]],
                         tolerance: float = shadow.PARITY_ABS_TOLERANCE) -> dict[str, float]:
    if len(scores) != len(expected) or {score["candidate_id"] for score in scores} != set(expected):
        raise ValueError("Sample parity candidates differ")
    max_click = 0.0
    max_joint_shadow = 0.0
    max_joint_archive = 0.0
    for score in scores:
        click, joint_shadow, joint_archive = expected[score["candidate_id"]]
        max_click = max(max_click, abs(score["p_click"] - click))
        max_joint_shadow = max(max_joint_shadow, abs(score["p_joint"] - joint_shadow))
        max_joint_archive = max(max_joint_archive, abs(score["p_joint"] - joint_archive))
    if max(max_click, max_joint_shadow, max_joint_archive) > tolerance:
        raise ValueError("Request scores differ from pinned shadow or archive predictions")
    return {"max_click_absolute_difference": max_click,
            "max_joint_shadow_absolute_difference": max_joint_shadow,
            "max_joint_archive_absolute_difference": max_joint_archive}


def sample_candidates(feature_path: Path, feature_hash: str,
                      expected_rows: int) -> tuple[list[dict[str, str]], dict[str, int]]:
    indices = set(range(0, expected_rows, expected_rows // SAMPLE_COUNT))
    candidates = []
    private_indices = {}
    for row in shadow.read_feature_snapshot(feature_path, feature_hash, expected_rows):
        if row.row_index in indices:
            candidate_id = f"candidate_{len(candidates):03d}"
            candidates.append({"candidate_id": candidate_id,
                               **dict(zip(FEATURE_FIELDS, row.categories))})
            private_indices[candidate_id] = row.row_index
    if len(candidates) != SAMPLE_COUNT:
        raise ValueError("Pinned snapshot did not supply the sample")
    return candidates, private_indices


def selected_reference_rows(path: Path, expected_hash: str, fields: tuple[str, ...],
                            score_field: str, indices: set[int]) -> dict[int, dict[str, float]]:
    spike.verify_artifact(path, expected_hash)
    selected = {}
    row_count = 0
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if reader.fieldnames != list(fields):
            raise ValueError("Pinned score schema changed")
        for position, row in enumerate(reader):
            if int(row["row_index"]) != position:
                raise ValueError("Pinned score order changed")
            if position in indices:
                selected[position] = {score_field: float(row[score_field])}
                if "click_probability" in row:
                    selected[position]["click_probability"] = float(row["click_probability"])
            row_count += 1
    if len(selected) != len(indices) or row_count != shadow.ROWS:
        raise ValueError("Pinned score row count changed")
    return selected


def validate_aggregate_report(summary: dict) -> None:
    forbidden = {"row_index", "timestamp", "click_label", "joint7_label",
                 "user", "user_id", "source_id", "candidate_id",
                 "ranked_candidates", "example_top_k"}

    def check(node: object, parent: str = "") -> None:
        if isinstance(node, dict):
            if (forbidden.intersection(node)
                    or (parent != "unknown_category_counts"
                        and set(FEATURE_FIELDS).intersection(node))):
                raise ValueError("Aggregate report contains private source fields")
            for key, child in node.items():
                check(child, key)
        elif isinstance(node, list):
            for child in node:
                check(child)

    check(summary)


def verified_demo_context(context: dict[str, object]) -> tuple[dict, dict]:
    if (hashlib.sha256(context["status_text"].encode()).hexdigest() != STATUS_SHA256
            or hashlib.sha256(context["comparison_text"].encode()).hexdigest()
            != shadow.COMPARISON_SHA256):
        raise ValueError("Pinned status or comparison changed")
    if set(context["code_sha256"]) != set(CODE_FILES):
        raise ValueError("Code identity is incomplete")
    for filename, expected_hash in context["code_sha256"].items():
        if sha256_file(ROOT / filename) != expected_hash:
            raise ValueError("Code changed in transit")
    status = json.loads(context["status_text"])
    comparison = json.loads(context["comparison_text"])
    if (status["status"] != "complete" or status["rows"] != shadow.ROWS
            or status["volume_path"] != str(RUN_DIRECTORY)
            or status["checkpoint_sha256"][MODEL_ARM] != CHECKPOINT_SHA256
            or comparison["provenance"]["expanded_archive_index_sha256"]
            != ARCHIVE_INDEX_SHA256):
        raise ValueError("Pinned shadow or archive identity changed")
    return status, comparison


@app.cls(image=image, cpu=CPU_CORES, memory=MEMORY_MIB, timeout=TIMEOUT_SECONDS,
         volumes={"/data": volume})
class CandidateRanker:
    @modal.enter()
    def load_model(self) -> None:
        import torch

        if requested_compute_at_timeout_usd() > 20:
            raise ValueError("Requested compute exceeds the project budget")
        torch.set_num_threads(2)
        started = time.perf_counter()
        index_path = shadow.ARCHIVE_ROOT / "index.json"
        spike.verify_artifact(index_path, ARCHIVE_INDEX_SHA256)
        archive_index = json.loads(index_path.read_text(encoding="utf-8"))
        if (archive_index["status"] != "complete"
                or archive_index["config_sha256"] != shadow.ARCHIVE_CONFIG_SHA256):
            raise ValueError("Pinned archive changed")
        checkpoint = archive_index["completed"][f"{MODEL_ARM}_seed_{shadow.SEED}"]["checkpoint"]
        checkpoint_path = (shadow.ARCHIVE_ROOT / checkpoint["path"]).resolve()
        if (not checkpoint_path.is_relative_to(shadow.ARCHIVE_ROOT.resolve())
                or checkpoint["sha256"] != CHECKPOINT_SHA256):
            raise ValueError("Pinned checkpoint changed")
        self.model, self.vocabulary = horizon_study._restore_checkpoint(
            checkpoint_path, CHECKPOINT_SHA256, shadow.ARCHIVE_CONFIG_SHA256,
            MODEL_ARM, shadow.SEED,
        )
        self.model_load_seconds = time.perf_counter() - started
        self.prediction_path = shadow.ARCHIVE_ROOT / archive_index["completed"][
            f"{MODEL_ARM}_seed_{shadow.SEED}"]["predictions"]["path"]
        self.prediction_hash = archive_index["completed"][
            f"{MODEL_ARM}_seed_{shadow.SEED}"]["predictions"]["sha256"]

    def _score(self, candidates: object, top_k: object) -> tuple[dict, dict[str, int]]:
        import torch

        rows = validate_request(candidates, top_k)
        impressions = [shadow.FeatureRow(0, 0, tuple(row[field] for field in FEATURE_FIELDS))
                       for row in rows]
        encoded, unknown_counts = encode_impressions(impressions, self.vocabulary)
        features = torch.tensor(encoded, dtype=torch.long)
        with torch.inference_mode():
            click, conditional = self.model(features)
        ranked = rank_probabilities(
            [row["candidate_id"] for row in rows], click.tolist(),
            conditional.tolist(), top_k,
        )
        return {
            "ranked_candidates": ranked,
            "conversion_horizon": "seven days after impression; click time is unavailable",
        }, unknown_counts

    @modal.method()
    def rank_candidates(self, candidates: object, top_k: object) -> dict:
        result, _ = self._score(candidates, top_k)
        return result

    @modal.method()
    def smoke(self, context: dict[str, object]) -> dict:
        status, _ = verified_demo_context(context)
        manifest_path = RUN_DIRECTORY / "manifest.json"
        spike.verify_artifact(manifest_path, status["manifest_sha256"])
        manifest = shadow.complete_manifest(RUN_DIRECTORY, status["config_sha256"])
        feature_artifact = manifest["artifacts"]["features"]
        score_artifact = manifest["artifacts"]["scores"]
        if (feature_artifact["sha256"] != status["feature_snapshot_sha256"]
                or score_artifact["sha256"] != status["scores_sha256"]):
            raise ValueError("Pinned shadow artifacts changed")
        feature_path = RUN_DIRECTORY / feature_artifact["path"]
        candidates, private_indices = sample_candidates(
            feature_path, feature_artifact["sha256"], shadow.ROWS,
        )
        score_path = RUN_DIRECTORY / score_artifact["path"]
        score_rows = selected_reference_rows(
            score_path, score_artifact["sha256"], shadow.SCORE_FIELDS,
            "mmoe_joint_probability", set(private_indices.values()),
        )
        prediction_path = self.prediction_path.resolve()
        if not prediction_path.is_relative_to(shadow.ARCHIVE_ROOT.resolve()):
            raise ValueError("Pinned prediction path changed")
        prediction_rows = selected_reference_rows(
            prediction_path, self.prediction_hash, shadow.REFERENCE_FIELDS,
            "joint_probability", set(private_indices.values()),
        )
        result, unknown_counts = self._score(candidates, SAMPLE_COUNT)
        expected = {
            candidate_id: (
                prediction_rows[index]["click_probability"],
                score_rows[index]["mmoe_joint_probability"],
                prediction_rows[index]["joint_probability"],
            )
            for candidate_id, index in private_indices.items()
        }
        parity = verify_sample_parity(result["ranked_candidates"], expected)
        trials = []
        for _ in range(WARM_REPETITIONS):
            started = time.perf_counter()
            self._score(candidates, 5)
            trials.append(time.perf_counter() - started)
        summary = {
            "status": "complete", "arm": MODEL_ARM, "seed": shadow.SEED,
            "sample_count": SAMPLE_COUNT,
            "sample_scope": (
                "deterministic logged impressions used as mechanics-only inputs; "
                "not one real candidate set"
            ),
            "conversion_horizon": result["conversion_horizon"],
            "parity": {"absolute_tolerance": shadow.PARITY_ABS_TOLERANCE, **parity},
            "unknown_category_counts": unknown_counts,
            "model_load_ms": 1000 * self.model_load_seconds,
            "warm_request": {
                "repetitions": len(trials), "candidate_count": SAMPLE_COUNT, "top_k": 5,
                "p50_encode_forward_sort_ms": 1000 * shadow.percentile_nearest(trials, 0.5),
                "p95_encode_forward_sort_ms": 1000 * shadow.percentile_nearest(trials, 0.95),
                "scope": (
                    "one loaded CPU container; excludes network RTT, cold start, "
                    "and production latency"
                ),
            },
            "provenance": {
                "source_sha256": status["source_sha256"],
                "shadow_status_sha256": STATUS_SHA256,
                "shadow_manifest_sha256": status["manifest_sha256"],
                "feature_snapshot_sha256": feature_artifact["sha256"],
                "shadow_scores_sha256": score_artifact["sha256"],
                "archive_index_sha256": ARCHIVE_INDEX_SHA256,
                "archive_config_sha256": shadow.ARCHIVE_CONFIG_SHA256,
                "checkpoint_sha256": CHECKPOINT_SHA256,
                "archive_predictions_sha256": self.prediction_hash,
                "comparison_sha256": shadow.COMPARISON_SHA256,
                "code_sha256": context["code_sha256"],
            },
            "resource_request": {"cpu_cores": CPU_CORES, "memory_mib": MEMORY_MIB,
                                 "timeout_seconds": TIMEOUT_SECONDS},
            "requested_compute_at_timeout_usd": requested_compute_at_timeout_usd(),
            "estimate_scope": (
                "requested CPU and memory only; excludes startup, idle, storage, egress"
            ),
            "actual_billing_verified": False,
        }
        validate_aggregate_report(summary)
        return summary


@app.local_entrypoint()
def run() -> None:
    context = {
        "status_text": STATUS_PATH.read_text(encoding="utf-8"),
        "comparison_text": COMPARISON_PATH.read_text(encoding="utf-8"),
        "code_sha256": {name: sha256_file(ROOT / name) for name in CODE_FILES},
    }
    summary = CandidateRanker().smoke.remote(context)
    spike.atomic_write_json(RESULT_PATH, summary)
    print(json.dumps({"status": summary["status"], "sample_count": summary["sample_count"],
                      "parity": summary["parity"], "warm_request": summary["warm_request"]},
                     indent=2, sort_keys=True))
