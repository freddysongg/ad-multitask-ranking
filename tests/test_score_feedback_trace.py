"""Link request identities to replayed delayed conversion states."""

from __future__ import annotations

from pathlib import Path

import pytest

import feedback_delivery_replay as delivery
import score_feedback_trace as trace
import shadow_scoring as shadow
import spike
from train import FEATURE_FIELDS

SOURCE_FIELDS = ("timestamp", "uid", "conversion", "conversion_timestamp",
                 "conversion_id", "click", *FEATURE_FIELDS)


def source_row(timestamp: int, click: int, conversion: int) -> tuple[str, ...]:
    conversion_timestamp = timestamp + 100 if conversion else -1
    return tuple(map(str, (timestamp, "private-user", conversion,
                           conversion_timestamp, "private-conversion" if conversion
                           else "-1", click, *(["known"] * len(FEATURE_FIELDS)))))


def fixture_row(index: int, joint7: int, click: int) -> trace.TraceRow:
    return trace.TraceRow(index, 100, tuple(["known"] * len(FEATURE_FIELDS)),
                          click, joint7)


def test_fixture_is_bounded_and_outcome_selected(tmp_path: Path) -> None:
    source_path = tmp_path / "source.tsv.gz"
    source_hash = spike.atomic_write_tsv_gzip(source_path, SOURCE_FIELDS, [
        source_row(100, 1, 1), source_row(101, 1, 0), source_row(102, 0, 0),
    ])
    timestamps, selected = trace.read_fixture(
        source_path, source_hash, list(SOURCE_FIELDS), 3, 1,
    )
    assert timestamps == [100, 101, 102]
    assert [(row.row_index, row.click, row.joint7) for row in selected] == [
        (0, 1, 1), (1, 1, 0), (2, 0, 0),
    ]
    assert len(trace.request_links(selected)) == 3
    with pytest.raises(ValueError, match="unique"):
        trace.request_links([selected[0], selected[0]])
    with pytest.raises(ValueError, match="hash"):
        trace.read_fixture(source_path, "0" * 64, list(SOURCE_FIELDS), 3, 1)


def test_feature_snapshot_must_match_selected_displayed_source(tmp_path: Path) -> None:
    feature_path = tmp_path / "features.tsv.gz"
    row = trace.TraceRow(0, 2_246_500, tuple(["known"] * len(FEATURE_FIELDS)), 1, 1)
    feature_hash = spike.atomic_write_tsv_gzip(feature_path, shadow.FEATURE_ONLY_FIELDS,
                                                [(0, row.impression_seconds, *row.categories)])
    trace.verify_feature_rows(feature_path, feature_hash, 1, [row])
    wrong = trace.TraceRow(0, row.impression_seconds + 1, row.categories, 1, 1)
    with pytest.raises(ValueError, match="differ"):
        trace.verify_feature_rows(feature_path, feature_hash, 1, [wrong])


def test_swapped_rank_response_identity_fails() -> None:
    response = {
        "conversion_horizon": "seven days after impression; click time is unavailable",
        "ranked_candidates": [{
            "candidate_id": "candidate_001", "p_click": 0.5,
            "p_conversion_given_click_7d_after_impression": 0.2,
            "p_joint": 0.1,
        }],
    }
    with pytest.raises(ValueError, match="linked"):
        trace.verify_rank_response(response, "candidate_000")
    assert trace.verify_rank_response(response, "candidate_001")["p_joint"] == 0.1
    response["ranked_candidates"][0]["p_joint"] = 0.9
    with pytest.raises(ValueError, match="probabilities"):
        trace.verify_rank_response(response, "candidate_001")


def test_replay_cutoffs_show_pending_positive_and_negative() -> None:
    fixture = [fixture_row(0, 1, 1), fixture_row(1, 0, 1), fixture_row(2, 0, 0)]
    report = delivery.ConversionReport(0, 200, 86_600, (0,))
    cutoffs = trace.trace_cutoffs([100, 100, 100], fixture, [report])
    assert cutoffs == (100, 86_599, 86_600, 691_299, 691_300)
    _, states = delivery.replay_delivery([100, 100, 100], [report], cutoffs)
    timeline = trace.selected_timeline(fixture, cutoffs, states)
    assert timeline[0]["pending_rows"] == 3
    assert timeline[2]["known_positive_rows"] == 1
    assert timeline[-1]["closed_negative_rows"] == 2
    swapped = list(states)
    swapped[-1] = bytes([delivery.NEGATIVE, delivery.POSITIVE, delivery.NEGATIVE])
    with pytest.raises(ValueError, match="diverges"):
        trace.selected_timeline(fixture, cutoffs, swapped)


def test_missing_positive_report_fails() -> None:
    with pytest.raises(ValueError, match="reports differ"):
        trace.trace_cutoffs([100], [fixture_row(0, 1, 1)], [])
