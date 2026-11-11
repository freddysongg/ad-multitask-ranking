"""Request validation, ranking semantics, and pinned parity checks."""

from __future__ import annotations

import copy
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

import rank_candidates as ranking
from train import FEATURE_FIELDS, Vocabulary, encode_impressions


def candidate(candidate_id: str = "candidate_000") -> dict[str, str]:
    return {"candidate_id": candidate_id,
            **{field: "known" for field in FEATURE_FIELDS}}


@pytest.mark.parametrize("candidates,top_k", [
    ([], 1),
    ([candidate()] * 501, 1),
    ([candidate(), candidate()], 1),
    ([candidate()], 0),
    ([candidate()], 2),
    ([candidate()], True),
    ([candidate()], 1.0),
    ([candidate()], "1"),
    (candidate(), 1),
    ([None], 1),
])
def test_rejects_invalid_request(candidates: object, top_k: object) -> None:
    with pytest.raises(ValueError):
        ranking.validate_request(candidates, top_k)


@pytest.mark.parametrize("change", [
    lambda row: row.pop("cat9"),
    lambda row: row.update({"click_label": "1"}),
    lambda row: row.update({"campaign": 1}),
    lambda row: row.update({"candidate_id": ""}),
    lambda row: row.update({"cat1": ""}),
])
def test_rejects_malformed_candidate(change) -> None:
    row = candidate()
    change(row)
    with pytest.raises(ValueError):
        ranking.validate_request([row], 1)


def test_unknown_category_uses_frozen_unknown_ids() -> None:
    row = candidate()
    row["cat3"] = "unseen"
    ranking.validate_request([row], 1)
    vocabulary = Vocabulary(
        tuple({"known": position + 1} for position in range(len(FEATURE_FIELDS))),
        tuple(0 for _ in FEATURE_FIELDS), len(FEATURE_FIELDS) + 1,
    )
    impression = ranking.shadow.FeatureRow(
        0, 0, tuple(row[field] for field in FEATURE_FIELDS),
    )
    encoded, unknown_counts = encode_impressions([impression], vocabulary)
    assert encoded[0][FEATURE_FIELDS.index("cat3")] == 0
    assert unknown_counts["cat3"] == 1
    assert sum(unknown_counts.values()) == 1


def test_joint_product_and_ties_ignore_input_order() -> None:
    first = ranking.rank_probabilities(
        ["b", "a", "c"], [0.5, 0.25, 0.9], [0.4, 0.8, 0.1], 3,
    )
    second = ranking.rank_probabilities(
        ["c", "a", "b"], [0.9, 0.25, 0.5], [0.1, 0.8, 0.4], 3,
    )
    assert first == second
    assert [score["candidate_id"] for score in first] == ["a", "b", "c"]
    assert first[0]["p_joint"] == first[0]["p_click"] * first[0][
        "p_conversion_given_click_7d_after_impression"]


def test_request_adapter_encodes_field_order_and_ranks_model_outputs(monkeypatch) -> None:
    seen_features = []

    def tensor(features: list[list[int]], dtype: object) -> list[list[int]]:
        assert dtype == "long"
        seen_features.extend(features)
        return features

    def model(features: list[list[int]]) -> tuple[SimpleNamespace, SimpleNamespace]:
        assert features == [list(range(1, 11)), list(range(11, 21))]
        return (SimpleNamespace(tolist=lambda: [0.2, 0.9]),
                SimpleNamespace(tolist=lambda: [0.5, 0.5]))

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        long="long", tensor=tensor, inference_mode=nullcontext,
    ))
    first = {field: f"first_{field}" for field in reversed(FEATURE_FIELDS)}
    second = {field: f"second_{field}" for field in reversed(FEATURE_FIELDS)}
    vocabulary = Vocabulary(
        tuple({f"first_{field}": position + 1,
               f"second_{field}": position + 11}
              for position, field in enumerate(FEATURE_FIELDS)),
        tuple(0 for _ in FEATURE_FIELDS), 21,
    )
    ranker = SimpleNamespace(model=model, vocabulary=vocabulary)
    response, unknown_counts = ranking.CandidateRanker._score(
        ranker, [{"candidate_id": "first", **first},
                 {"candidate_id": "second", **second}], 1,
    )
    assert seen_features == [list(range(1, 11)), list(range(11, 21))]
    assert response["ranked_candidates"] == [{
        "candidate_id": "second", "p_click": 0.9,
        "p_conversion_given_click_7d_after_impression": 0.5,
        "p_joint": 0.45,
    }]
    assert response["conversion_horizon"] == (
        "seven days after impression; click time is unavailable"
    )
    assert sum(unknown_counts.values()) == 0


def test_load_model_accepts_symlinked_archive_root(tmp_path, monkeypatch) -> None:
    archive = tmp_path / "archive"
    archive.mkdir()
    alias = tmp_path / "mounted_archive"
    alias.symlink_to(archive, target_is_directory=True)
    (archive / "checkpoint.pt").touch()
    (archive / "index.json").write_text(json.dumps({
        "status": "complete",
        "config_sha256": ranking.shadow.ARCHIVE_CONFIG_SHA256,
        "completed": {f"{ranking.MODEL_ARM}_seed_{ranking.shadow.SEED}": {
            "checkpoint": {"path": "checkpoint.pt", "sha256": ranking.CHECKPOINT_SHA256},
            "predictions": {"path": "predictions.tsv.gz", "sha256": "prediction-hash"},
        }},
    }), encoding="utf-8")
    verified = []
    restored = []
    monkeypatch.setattr(ranking.shadow, "ARCHIVE_ROOT", alias)
    monkeypatch.setattr(ranking.spike, "verify_artifact",
                        lambda path, digest: verified.append((path, digest)))
    monkeypatch.setattr(ranking.horizon_study, "_restore_checkpoint",
                        lambda *args: restored.append(args) or ("model", "vocabulary"))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda _: None))
    ranker = SimpleNamespace()
    getattr(ranking.CandidateRanker, "_get_user_cls")().load_model._get_raw_f()(ranker)
    assert verified == [(alias / "index.json", ranking.ARCHIVE_INDEX_SHA256)]
    assert restored[0][:2] == (archive / "checkpoint.pt", ranking.CHECKPOINT_SHA256)
    assert ranker.model == "model"


def test_smoke_accepts_prediction_under_symlinked_archive_root(tmp_path, monkeypatch) -> None:
    archive = tmp_path / "archive"
    archive.mkdir()
    alias = tmp_path / "mounted_archive"
    alias.symlink_to(archive, target_is_directory=True)
    monkeypatch.setattr(ranking.shadow, "ARCHIVE_ROOT", alias)
    status = {"manifest_sha256": "manifest", "config_sha256": "config",
              "feature_snapshot_sha256": "features", "scores_sha256": "scores",
              "source_sha256": "source"}
    manifest = {"artifacts": {
        "features": {"path": "features.tsv.gz", "sha256": "features"},
        "scores": {"path": "scores.tsv.gz", "sha256": "scores"},
    }}
    monkeypatch.setattr(ranking, "verified_demo_context", lambda _: (status, {}))
    monkeypatch.setattr(ranking.spike, "verify_artifact", lambda *_: None)
    monkeypatch.setattr(ranking.shadow, "complete_manifest", lambda *_: manifest)
    monkeypatch.setattr(ranking, "sample_candidates",
                        lambda *_: ([candidate()], {"candidate_000": 0}))
    monkeypatch.setattr(ranking, "selected_reference_rows",
                        lambda *args: {0: {args[3]: 0.1, "click_probability": 0.5}})
    monkeypatch.setattr(ranking, "WARM_REPETITIONS", 1)
    ranker = SimpleNamespace(
        prediction_path=alias / "predictions.tsv.gz", prediction_hash="predictions",
        model_load_seconds=0.01,
        _score=lambda *_: ({
            "ranked_candidates": [{"candidate_id": "candidate_000",
                                   "p_click": 0.5, "p_joint": 0.1}],
            "conversion_horizon": "seven days after impression; click time is unavailable",
        }, {field: 0 for field in FEATURE_FIELDS}),
    )
    result = getattr(ranking.CandidateRanker, "_get_user_cls")().smoke._get_raw_f()(
        ranker, {"code_sha256": {}},
    )
    assert result["parity"]["max_joint_archive_absolute_difference"] == 0


def test_parity_checks_click_and_both_joint_references() -> None:
    scores = ranking.rank_probabilities(["candidate_000"], [0.4], [0.2], 1)
    expected = {"candidate_000": (0.4, 0.08, 0.08)}
    assert ranking.verify_sample_parity(scores, expected)[
        "max_joint_archive_absolute_difference"] < 1e-6
    for changed in [(0.41, 0.08, 0.08), (0.4, 0.09, 0.08), (0.4, 0.08, 0.09)]:
        with pytest.raises(ValueError):
            ranking.verify_sample_parity(scores, {"candidate_000": changed})


def test_aggregate_report_rejects_private_fields() -> None:
    report = {"status": "complete", "sample_count": 50,
              "parity": {"max_click_absolute_difference": 0.0},
              "unknown_category_counts": {"campaign": 1},
              "provenance": {"source_sha256": "abc"}}
    ranking.validate_aggregate_report(report)
    for private_key in ("row_index", "campaign", "user_id", "click_label",
                        "candidate_id", "example_top_k", "ranked_candidates"):
        invalid = copy.deepcopy(report)
        invalid[private_key] = "private"
        with pytest.raises(ValueError):
            ranking.validate_aggregate_report(invalid)
