"""Check the data audit that runs before the larger Modal experiment."""

import pytest

from pilot import CATEGORICAL_FEATURES, REQUIRED_FIELDS, inspect_sample, select_sample


HEADER = list(REQUIRED_FIELDS)


def source_row(timestamp: int, **updates: str) -> list[str]:
    fields = {
        "timestamp": str(timestamp),
        "uid": "one-user",
        "conversion_timestamp": str(timestamp + 10),
        "conversion_id": "repeated-conversion",
        "click": "1",
        "conversion": "1",
        "attribution": "0",
        **dict.fromkeys(CATEGORICAL_FEATURES, "category"),
    }
    fields.update(updates)
    return [fields[field] for field in HEADER]


def test_sampler_is_deterministic_and_counts_distinct_conversion_events() -> None:
    source_rows = [source_row(index, conversion_id=str(index // 2)) for index in range(20)]
    first_sample, first_audit = select_sample(iter([HEADER, *source_rows]), 5, 42)
    second_sample, second_audit = select_sample(iter([HEADER, *source_rows]), 5, 42)

    assert first_sample == second_sample
    assert first_audit == second_audit
    assert len(first_sample) == 6
    assert first_audit["source_rows"] == 20
    assert first_audit["source_distinct_positive_conversion_ids"] == 10
    assert first_audit["source_label_counts"] == {"1,1,0": 20}


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"click": "2"}, "non-binary"),
        ({"conversion_timestamp": "2592001"}, "outside the 30-day window"),
        ({"conversion_timestamp": "-1"}, "outside the 30-day window"),
        ({"conversion_id": "-1"}, "lacks a positive conversion ID"),
        ({"click": "0"}, "conversion-positive unclicked"),
        (
            {"conversion": "0", "conversion_timestamp": "10"},
            "inconsistent negative conversion sentinels",
        ),
    ],
)
def test_sampler_rejects_invalid_labels(updates: dict[str, str], message: str) -> None:
    row = source_row(0)
    for field, replacement in updates.items():
        row[HEADER.index(field)] = replacement
    with pytest.raises(ValueError, match=message):
        select_sample(iter([HEADER, row]), 1, 42)


def test_inspection_reports_time_split_prevalence_and_repeated_ids() -> None:
    rows = [source_row(index, uid=f"user-{index}", conversion_id=str(index)) for index in range(20)]
    rows[14] = source_row(14, uid="user-0", conversion_id="0")
    rows[17] = source_row(17, uid="user-0", conversion_id="0")

    summary = inspect_sample([HEADER, *rows])

    assert summary["split_boundaries_seconds"] == [14, 17]
    assert summary["splits"]["train"]["rows"] == 14
    assert summary["splits"]["validation"]["joint_prevalence"] == 1.0
    assert summary["positive_conversion_id_overlap"]["train_test"] == 1
    assert summary["user_id_overlap"]["train_test"] == 1
    assert summary["categorical_missing_counts"] == dict.fromkeys(CATEGORICAL_FEATURES, 0)
