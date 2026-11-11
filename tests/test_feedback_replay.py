"""Boundary and integrity checks for the fixed feedback replay."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import feedback_replay as replay
import shadow_scoring as shadow
import spike
from train import FEATURE_FIELDS, Vocabulary


RAW_FIELDS = (
    "timestamp", "uid", "campaign", "conversion", "conversion_timestamp",
    "conversion_id", "attribution", "click", "click_pos", "click_nb",
    "cost", "cpo", "time_since_last_click", *FEATURE_FIELDS[1:],
)


def source_row(timestamp: int, click: int, conversion: int,
               category: str = "known") -> tuple:
    return (timestamp, "private-user", category, conversion,
            timestamp + 604_800 if conversion else -1, "private-conversion",
            "", click, "", "", "", "", "", *([category] * 9))


def fixture_artifacts(tmp_path: Path, rows: list[tuple]) -> tuple[tuple, tuple, Path, str]:
    raw_path = tmp_path / "raw.tsv.gz"
    raw_hash = spike.atomic_write_tsv_gzip(raw_path, RAW_FIELDS, rows)
    feature_path = tmp_path / "features.tsv.gz"
    features = [(index, row[0], row[2], *row[13:])
                for index, row in enumerate(rows)]
    feature_hash = spike.atomic_write_tsv_gzip(
        feature_path, shadow.FEATURE_ONLY_FIELDS, features
    )
    score_path = tmp_path / "scores.tsv.gz"
    score_hash = spike.atomic_write_tsv_gzip(
        score_path, shadow.SCORE_FIELDS,
        [(index, 0.1 + index * 0.1, 0.2 + index * 0.1)
         for index in range(len(rows))],
    )
    return ((raw_path, raw_hash, list(RAW_FIELDS)),
            (feature_path, feature_hash), score_path, score_hash)


def vocabularies() -> dict[str, Vocabulary]:
    known = tuple({"known": index + 1} for index in range(len(FEATURE_FIELDS)))
    vocabulary = Vocabulary(known, (0,) * len(FEATURE_FIELDS), len(FEATURE_FIELDS) + 1)
    return {arm: vocabulary for arm in shadow.MODEL_ARMS}


def test_inclusive_maturity_boundary_and_pending_label_invariance() -> None:
    timestamps = [2_246_400, 2_332_799, 2_332_800, 2_505_599, 2_505_600]
    labels = [1, 0, 1, 0, 1]
    scores = {arm: [0.7, 0.1, 0.6, 0.2, 0.9] for arm in shadow.MODEL_ARMS}
    cutoffs = replay.summarize_cutoffs(timestamps, labels, scores)
    assert [(point["mature_rows"], point["pending_rows"])
            for point in cutoffs] == [(2, 3), (4, 1), (5, 0)]
    changed_pending = replay.summarize_cutoffs(
        timestamps, [1, 0, 0, 1, 0], scores
    )
    assert changed_pending[0] == cutoffs[0]
    assert changed_pending[1] != cutoffs[1]


def test_source_feature_day_bins_oov_and_score_integrity(tmp_path: Path) -> None:
    rows = [source_row(2_332_799, 1, 1),
            source_row(2_332_800, 0, 0, "new")]
    source, feature, score_path, score_hash = fixture_artifacts(tmp_path, rows)
    timestamps, labels, daily = replay.read_source_and_features(
        source, feature, vocabularies(), 2
    )
    assert timestamps == [2_332_799, 2_332_800]
    assert labels == [1, 0]
    assert list(daily) == [26, 27]
    assert daily[26]["unknown_category_counts"][shadow.MODEL_ARMS[0]]["campaign"] == 0
    assert daily[27]["unknown_category_counts"][shadow.MODEL_ARMS[1]]["campaign"] == 1
    scores = replay.read_scores(score_path, score_hash, 2, timestamps, daily)
    assert scores[shadow.MODEL_ARMS[0]] == [0.1, 0.2]
    status = {"rows": 2, "missing_feature_counts": dict.fromkeys(FEATURE_FIELDS, 0),
              "unknown_category_counts": {
                  arm: dict.fromkeys(FEATURE_FIELDS, 1) for arm in shadow.MODEL_ARMS
              }}
    replay.verify_daily_totals(daily, status)
    status["unknown_category_counts"][shadow.MODEL_ARMS[0]]["campaign"] = 2
    with pytest.raises(ValueError, match="OOV"):
        replay.verify_daily_totals(daily, status)


def test_hash_schema_projection_and_row_mismatch_rejected(tmp_path: Path) -> None:
    rows = [source_row(2_246_400, 1, 1), source_row(2_246_401, 0, 0)]
    source, feature, score_path, _score_hash = fixture_artifacts(tmp_path, rows)
    with pytest.raises(ValueError, match="hash"):
        replay.read_source_and_features(
            (source[0], "0" * 64, source[2]), feature, vocabularies(), 2
        )
    with pytest.raises(ValueError, match="schema"):
        replay.read_source_and_features(
            (source[0], source[1], list(reversed(RAW_FIELDS))),
            feature, vocabularies(), 2,
        )
    with pytest.raises(ValueError, match="hash"):
        replay.read_source_and_features(
            source, (feature[0], "0" * 64), vocabularies(), 2
        )
    wrong_schema_features = tmp_path / "wrong_schema_features.tsv.gz"
    wrong_schema_feature_hash = spike.atomic_write_tsv_gzip(
        wrong_schema_features, shadow.FEATURE_ONLY_FIELDS[:-1],
        [(0, rows[0][0], rows[0][2], *rows[0][13:-1]),
         (1, rows[1][0], rows[1][2], *rows[1][13:-1])],
    )
    with pytest.raises(ValueError, match="schema"):
        replay.read_source_and_features(
            source, (wrong_schema_features, wrong_schema_feature_hash),
            vocabularies(), 2,
        )
    wrong_features = tmp_path / "wrong_features.tsv.gz"
    wrong_hash = spike.atomic_write_tsv_gzip(
        wrong_features, shadow.FEATURE_ONLY_FIELDS,
        [(1, rows[0][0], rows[0][2], *rows[0][13:]),
         (0, rows[1][0], rows[1][2], *rows[1][13:])],
    )
    with pytest.raises(ValueError, match="row_index"):
        replay.read_source_and_features(
            source, (wrong_features, wrong_hash), vocabularies(), 2
        )
    changed_features = tmp_path / "changed_features.tsv.gz"
    changed_hash = spike.atomic_write_tsv_gzip(
        changed_features, shadow.FEATURE_ONLY_FIELDS,
        [(0, rows[0][0], "new", *rows[0][13:]),
         (1, rows[1][0], rows[1][2], *rows[1][13:])],
    )
    with pytest.raises(ValueError, match="differ"):
        replay.read_source_and_features(
            source, (changed_features, changed_hash), vocabularies(), 2
        )
    timestamps, _, daily = replay.read_source_and_features(
        source, feature, vocabularies(), 2
    )
    with pytest.raises(ValueError, match="hash"):
        replay.read_scores(score_path, "0" * 64, 2, timestamps, daily)
    wrong_scores = tmp_path / "wrong_scores.tsv.gz"
    wrong_score_hash = spike.atomic_write_tsv_gzip(
        wrong_scores, shadow.SCORE_FIELDS, [(0, 0.1, 0.2), (0, 0.2, 0.3)]
    )
    with pytest.raises(ValueError, match="row_index"):
        replay.read_scores(wrong_scores, wrong_score_hash, 2, timestamps, daily)
    wrong_schema_scores = tmp_path / "wrong_schema_scores.tsv.gz"
    wrong_schema_hash = spike.atomic_write_tsv_gzip(
        wrong_schema_scores, shadow.SCORE_FIELDS[:-1], [(0, 0.1), (1, 0.2)]
    )
    with pytest.raises(ValueError, match="schema"):
        replay.read_scores(wrong_schema_scores, wrong_schema_hash, 2, timestamps, daily)
    with pytest.raises(ValueError, match="row count"):
        replay.read_source_and_features(source, feature, vocabularies(), 3)


def test_full_cohort_archive_parity_and_aggregate_is_private() -> None:
    timestamps = [2_246_400, 2_246_401, 2_246_402]
    labels = [1, 0, 1]
    scores = {arm: [0.5, 0.1, 0.6] for arm in shadow.MODEL_ARMS}
    full = replay.summarize_cutoffs(timestamps, labels, scores,
                                    (replay.CUTOFFS[-1],))[0]
    saved = {arm: {"test_joint": {
        metric: full["quality_on_mature_rows"][arm][metric]
        for metric in ("average_precision", "log_loss", "brier_score", "ece_10_bins")
    }, "test_top_k": full["quality_on_mature_rows"][arm]["top_k"]}
             for arm in shadow.MODEL_ARMS}
    original_rows = replay.ROWS
    try:
        replay.ROWS = 3
        replay.verify_full_maturity(full, saved, {"test": {"joint7_positive_rows": 2}})
        changed = copy.deepcopy(saved)
        changed[shadow.MODEL_ARMS[0]]["test_joint"]["log_loss"] += 0.01
        with pytest.raises(ValueError, match="archived test"):
            replay.verify_full_maturity(
                full, changed, {"test": {"joint7_positive_rows": 2}}
            )
    finally:
        replay.ROWS = original_rows
    report = replay.build_result(
        {"rows": 3, "missing_feature_counts": {},
         "unknown_category_counts": {}, "score_distributions": {}},
        {}, [full], {"source_sha256": "a" * 64},
    )
    serialized = json.dumps(report)
    assert "private-user" not in serialized
    assert "private-conversion" not in serialized
    assert "row_index" not in serialized
    assert '"scores":' not in serialized
