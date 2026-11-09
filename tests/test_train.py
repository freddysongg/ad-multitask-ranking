"""Checks for the lightweight, leakage-sensitive preparation code."""

import pytest

from pilot import CATEGORICAL_FEATURES
from train import (
    LARGE_SAMPLE_ROWS,
    SAMPLE_ROWS,
    SOURCE_REVISION,
    FEATURE_FIELDS,
    Impression,
    encode_impressions,
    expected_calibration_error,
    fit_vocabulary,
    parse_impression,
    split_impressions,
    summarize_metric_runs,
    training_sample,
    validate_large_sample_audit,
    validate_training_splits,
)


def test_feature_contract_matches_saved_sample() -> None:
    assert FEATURE_FIELDS == CATEGORICAL_FEATURES


def test_joint_target_requires_both_click_and_conversion() -> None:
    impression = parse_impression(
        {
            "timestamp": "17",
            "click": "0",
            "conversion": "1",
            "conversion_id": "42",
            **dict.fromkeys(FEATURE_FIELDS, "category"),
        }
    )
    assert impression.joint == 0
    with pytest.raises(ValueError, match="binary"):
        parse_impression(
            {
                "timestamp": "17",
                "click": "2",
                "conversion": "0",
                "conversion_id": "42",
                **dict.fromkeys(FEATURE_FIELDS, "category"),
            }
        )


def test_time_split_and_train_only_vocabulary() -> None:
    impressions = [
        Impression(
            timestamp=timestamp,
            categories=("future" if timestamp >= 14 else "known",) * len(FEATURE_FIELDS),
            click=timestamp % 2,
            conversion=timestamp % 2,
            conversion_id=str(timestamp),
        )
        for timestamp in range(20)
    ]
    splits, boundaries = split_impressions(impressions)
    assert boundaries == (14, 17)
    assert [len(splits[name]) for name in ("train", "validation", "test")] == [14, 3, 3]
    vocabulary = fit_vocabulary(splits["train"])
    encoded, unknown_counts = encode_impressions(splits["validation"], vocabulary)
    assert unknown_counts == dict.fromkeys(FEATURE_FIELDS, 3)
    assert vocabulary.unknown_ids == (0,) * len(FEATURE_FIELDS)
    assert encoded[0] == [0] * len(FEATURE_FIELDS)
    train_encoded, _ = encode_impressions(splits["train"], vocabulary)
    assert all(category_id > 0 for category_id in train_encoded[0])
    assert "future" not in vocabulary.mappings[0]


def test_tied_timestamps_that_empty_a_split_are_rejected() -> None:
    impressions = [
        Impression(0, ("known",) * len(FEATURE_FIELDS), 0, 0, "-1") for _ in range(10)
    ]
    with pytest.raises(ValueError, match="empty split"):
        split_impressions(impressions)


def test_calibration_error_uses_empirical_bin_rates() -> None:
    assert expected_calibration_error([0, 1], [0.0, 1.0]) == 0.0
    assert expected_calibration_error([0, 1], [0.2, 0.8]) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="probabilities"):
        expected_calibration_error([0], [1.1])


def test_training_sample_preserves_default_and_adds_three_fixed_seeds() -> None:
    default = training_sample(SAMPLE_ROWS)
    large = training_sample(LARGE_SAMPLE_ROWS)
    assert default.seeds == (42,)
    assert default.path.name == "pilot_100k.tsv.gz"
    assert large.seeds == (42, 43, 44)
    assert large.path.name == "pilot_1m.tsv.gz"
    assert large.result_path.name == "pilot_1m_3seeds.json"
    with pytest.raises(ValueError, match="Unsupported sample size"):
        training_sample(500_000)


def test_seed_summary_reports_sample_spread_without_confidence_claims() -> None:
    metric_runs = [
        {"test_joint": {"average_precision": score, "log_loss": 1.0 - score}}
        for score in (0.1, 0.3, 0.5)
    ]
    summary = summarize_metric_runs(metric_runs)
    precision = summary["test_joint"]["average_precision"]
    assert precision == pytest.approx(
        {"mean": 0.3, "sample_sd": 0.2, "min": 0.1, "max": 0.5}
    )
    assert summarize_metric_runs(metric_runs[:1])["test_joint"]["average_precision"][
        "sample_sd"
    ] == 0.0


def test_large_sample_requires_passing_matching_data_audit() -> None:
    sample = training_sample(LARGE_SAMPLE_ROWS)
    audit = {
        "source_label_validation": "passed",
        "source_revision": SOURCE_REVISION,
        "sample_seed": 42,
        "sample_rows": LARGE_SAMPLE_ROWS,
        "sample_gzip_sha256": sample.sha256,
        "sample_volume_path": str(sample.path),
        "sampler_code_sha256": "sampler-hash",
    }
    validate_large_sample_audit(audit, sample, "sampler-hash")
    audit["source_label_validation"] = "failed"
    with pytest.raises(ValueError, match="source_label_validation"):
        validate_large_sample_audit(audit, sample, "sampler-hash")


def test_training_must_match_audited_time_split_and_labels() -> None:
    audit = {
        "split_boundaries_seconds": [10, 20],
        "conversion_without_click_rows": 0,
        "splits": {
            name: {"rows": 2, "click": 1, "joint": 1}
            for name in ("train", "validation", "test")
        },
    }
    result = {
        "split_boundaries_seconds": (10, 20),
        "conversion_without_click_rows": 0,
        "splits": {
            name: {"rows": 2, "click_positive": 1, "joint_positive": 1}
            for name in ("train", "validation", "test")
        },
    }
    validate_training_splits(result, audit)
    result["splits"]["test"]["joint_positive"] = 0
    with pytest.raises(ValueError, match="test joint_positive"):
        validate_training_splits(result, audit)
