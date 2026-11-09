"""Checks for the lightweight, leakage-sensitive preparation code."""

import pytest

from pilot import CATEGORICAL_FEATURES
from train import (
    FEATURE_FIELDS,
    Impression,
    encode_impressions,
    expected_calibration_error,
    fit_vocabulary,
    parse_impression,
    split_impressions,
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
