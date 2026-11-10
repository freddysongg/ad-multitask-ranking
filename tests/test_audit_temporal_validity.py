"""Verify delayed-label boundary accounting on selected impression rows."""

import json

import pytest

from audit_temporal_validity import (
    EXPANSION_AUDIT_PATH,
    SAMPLE_AUDIT_PATH,
    SOURCE_AUDIT_PATH,
    SPIKE_MANIFEST_PATH,
    WINDOW_SECONDS,
    delay_bucket,
    scan_rows,
    verify_saved_audits,
)
from pilot import REQUIRED_FIELDS


HEADER = list(REQUIRED_FIELDS)


def impression(timestamp: int, conversion_timestamp: int = -1) -> list[str]:
    fields = dict.fromkeys(HEADER, "category")
    fields.update({
        "timestamp": str(timestamp),
        "uid": "synthetic-user",
        "click": "1" if conversion_timestamp >= 0 else "0",
        "conversion": "1" if conversion_timestamp >= 0 else "0",
        "conversion_timestamp": str(conversion_timestamp),
        "conversion_id": "synthetic-conversion" if conversion_timestamp >= 0 else "-1",
        "attribution": "0",
    })
    return [fields[field] for field in HEADER]


def test_recorded_positives_cross_boundaries_but_windows_are_unmatured() -> None:
    rows = [
        HEADER,
        impression(0, 10),
        impression(9, 20),
        impression(1),
        impression(10, 20),
        impression(20, 20),
    ]

    summary = scan_rows(iter(rows), (10, 20))

    assert summary["train"]["rows"] == 3
    assert summary["train"]["joint_positive"] == 2
    assert summary["train"]["positive_conversion_at_or_after_validation_start"] == 2
    assert summary["train"]["positive_conversion_at_or_after_test_start"] == 1
    assert summary["train"]["window_mature_by_validation_start"] == 0
    assert summary["train"]["window_mature_by_test_start"] == 0
    assert summary["validation"]["positive_conversion_at_or_after_test_start"] == 1
    assert summary["test"]["rows"] == 1
    assert summary["train"]["positive_delay_buckets"]["under_1_day"] == 2


def test_maturity_at_exact_boundary_is_counted() -> None:
    summary = scan_rows(iter([HEADER, impression(0)]), (WINDOW_SECONDS, WINDOW_SECONDS + 1))

    assert summary["train"]["window_mature_by_validation_start"] == 1
    assert summary["train"]["window_mature_by_test_start"] == 1


@pytest.mark.parametrize("conversion_time", [0, WINDOW_SECONDS + 1])
def test_invalid_negative_sentinel_fails(conversion_time: int) -> None:
    row = impression(0)
    row[HEADER.index("conversion_timestamp")] = str(conversion_time)
    with pytest.raises(ValueError):
        scan_rows(iter([HEADER, row]), (10, 20))


def test_positive_after_30_days_fails() -> None:
    with pytest.raises(ValueError, match="outside the 30-day window"):
        scan_rows(iter([HEADER, impression(0, WINDOW_SECONDS + 1)]), (10, 20))


def test_extra_training_row_cannot_enter_validation() -> None:
    with pytest.raises(ValueError, match="crosses"):
        scan_rows(iter([HEADER, impression(10)]), (10, 20), extra_train=True)


def test_delay_buckets_include_exact_30_day_boundary() -> None:
    assert delay_bucket(0) == "under_1_day"
    assert delay_bucket(86400) == "1_to_7_days"
    assert delay_bucket(7 * 86400) == "7_to_14_days"
    assert delay_bucket(14 * 86400) == "14_to_30_days"
    assert delay_bucket(WINDOW_SECONDS) == "14_to_30_days"
    with pytest.raises(ValueError, match="outside"):
        delay_bucket(WINDOW_SECONDS + 1)


def test_saved_lineage_and_feature_contract_match_current_code() -> None:
    audits = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (
            SAMPLE_AUDIT_PATH, SOURCE_AUDIT_PATH,
            EXPANSION_AUDIT_PATH, SPIKE_MANIFEST_PATH,
        )
    ]

    assert verify_saved_audits(*audits) == (1848783, 2269327)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("split_boundaries_seconds", [1, 2]),
        ("source_gzip_sha256", "0" * 64),
        ("original_sample_gzip_sha256", "0" * 64),
        ("additional_train_gzip_sha256", "0" * 64),
    ],
)
def test_spike_manifest_must_match_audited_inputs(field: str, replacement: object) -> None:
    audits = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (
            SAMPLE_AUDIT_PATH, SOURCE_AUDIT_PATH,
            EXPANSION_AUDIT_PATH, SPIKE_MANIFEST_PATH,
        )
    ]
    audits[3]["config"][field] = replacement

    with pytest.raises(ValueError, match="Spike manifest"):
        verify_saved_audits(*audits)
