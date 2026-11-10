"""Check the data audit that runs before the larger Modal experiment."""

from collections import Counter

import pytest

from pilot import (
    CATEGORICAL_FEATURES,
    ExpansionSpec,
    REQUIRED_FIELDS,
    inspect_sample,
    original_train_multiset,
    select_sample,
    select_additional_train_rows,
    summarize_source_validity,
)
from train import parse_impression, split_impressions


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


def test_source_audit_groups_conversion_ids_without_exposing_identities() -> None:
    rows = [
        source_row(0, uid="first-user", conversion_id="first-id", conversion_timestamp="10"),
        source_row(
            1, uid="first-user", conversion_id="first-id", conversion_timestamp="10",
            attribution="1",
        ),
        source_row(2, uid="second-user", conversion_id="second-id", conversion_timestamp="20"),
        source_row(3, uid="third-user", conversion_id="second-id", conversion_timestamp="21"),
        source_row(
            4, uid="fourth-user", conversion_id="third-id", conversion_timestamp="30",
            attribution="1",
        ),
        source_row(5, click="0", conversion="0", conversion_id="-1", conversion_timestamp="-1"),
    ]

    summary = summarize_source_validity(iter([HEADER, *rows]))

    assert summary["source_rows"] == 6
    assert summary["source_conversion_positive_impression_rows"] == 5
    assert summary["source_label_counts"] == {"0,0,0": 1, "1,1,0": 3, "1,1,1": 2}
    assert summary["source_distinct_positive_conversion_ids"] == 3
    assert summary["distinct_positive_conversion_ids_by_attribution"] == {"0": 2, "1": 2}
    assert summary["positive_conversion_ids_with_both_attribution_labels"] == 1
    assert summary["conversion_ids_with_multiple_users"] == 1
    assert summary["conversion_ids_with_multiple_conversion_timestamps"] == 1
    assert summary["impressions_per_positive_conversion_id"]["single_impression_ids"] == 1
    assert summary["impressions_per_positive_conversion_id"]["multiple_impression_ids"] == 2
    assert summary["positive_conversion_delay_seconds"] == {"min": 9, "max": 26}
    assert summary["published_conversion_count_reconciliation"]["status"] == "unresolved"
    assert "45K" in summary["published_conversion_count_reconciliation"]["published_headline"]
    assert "first-user" not in repr(summary)
    assert "first-id" not in repr(summary)


def test_source_audit_rejects_conversion_outside_window() -> None:
    row = source_row(0, conversion_timestamp="2592001")

    with pytest.raises(ValueError, match="outside the 30-day window"):
        summarize_source_validity(iter([HEADER, row]))


def test_original_train_rows_match_rank_split_with_boundary_ties() -> None:
    timestamps = (0, 1, 2, 3, 4, 5, 7, 7, 8, 9)
    sample_rows = [source_row(timestamp, uid=f"user-{index}")
                   for index, timestamp in enumerate(timestamps)]
    parsed = [parse_impression(dict(zip(HEADER, row))) for row in sample_rows]
    splits, (train_cutoff, _) = split_impressions(parsed)

    _, retained, total, evaluation_rows, _ = original_train_multiset(
        iter([HEADER, *sample_rows]), train_cutoff
    )

    assert train_cutoff == 7
    assert total == 10
    assert evaluation_rows == 4
    assert sum(retained.values()) == len(splits["train"]) == 6
    assert Counter(parse_impression(dict(zip(HEADER, row))) for row, count in
                   retained.items() for _ in range(count)) == Counter(splits["train"])


def test_additional_sampler_excludes_only_original_row_multiplicities() -> None:
    first = source_row(0, uid="first")
    repeated = source_row(1, uid="repeated")
    third = source_row(2, uid="third")
    future = source_row(3, uid="future")
    original = Counter((tuple(first), tuple(repeated), tuple(third)))
    source = [HEADER, first, repeated, repeated, third, future]

    sampled, summary = select_additional_train_rows(
        iter(source), original, ExpansionSpec(tuple(HEADER), 3, 1, 43)
    )

    assert sampled == [repeated]
    assert summary == {
        "source_rows_scanned": 5,
        "eligible_source_train_rows": 4,
        "eligible_source_rows_excluding_original": 1,
        "original_train_rows_matched": 3,
    }


def test_additional_sampler_is_deterministic_and_rejects_missing_original() -> None:
    source = [HEADER, *[source_row(index, uid=f"user-{index}") for index in range(20)]]
    original = Counter((tuple(source[1]),))
    spec = ExpansionSpec(tuple(HEADER), 18, 4, 43)
    first, _ = select_additional_train_rows(iter(source), original, spec)
    second, _ = select_additional_train_rows(iter(source), original, spec)
    assert first == second
    assert all(int(row[0]) < 18 for row in first)

    with pytest.raises(ValueError, match="Not all original training rows"):
        select_additional_train_rows(
            iter(source), Counter({("absent",): 1}), ExpansionSpec(tuple(HEADER), 18, 1, 43)
        )
