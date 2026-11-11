"""State-transition checks for synthetic conversion-report delivery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import feedback_delivery_replay as delivery
import feedback_replay as prior
import shadow_scoring as shadow
import spike
from train import FEATURE_FIELDS


RAW_FIELDS = (
    "timestamp", "uid", "campaign", "conversion", "conversion_timestamp",
    "conversion_id", "attribution", "click", "click_pos", "click_nb",
    "cost", "cpo", "time_since_last_click", *FEATURE_FIELDS[1:],
)


def source_row(timestamp: int, uid: str, conversion_timestamp: int,
               conversion_id: str, conversion: int = 1) -> tuple:
    return (timestamp, uid, "campaign", conversion,
            conversion_timestamp if conversion else -1,
            conversion_id if conversion else "-1", "0", int(conversion > 0),
            "", "", "", "", "", *(["category"] * 9))


def test_early_positive_and_exact_horizon_tie_precede_closure() -> None:
    early = delivery.ConversionReport(0, 86_400, 172_800, (0,))
    boundary = delivery.ConversionReport(1, 604_800, 691_200, (1,))
    cutoffs = (172_799, 172_800, 691_199, 691_200)
    snapshots, states = delivery.replay_delivery([0, 0], [early, boundary], cutoffs)
    assert states[0] == bytes([delivery.PENDING, delivery.PENDING])
    assert states[1] == bytes([delivery.POSITIVE, delivery.PENDING])
    assert snapshots[1]["known_positive_before_maturity_rows"] == 1
    assert states[2] == bytes([delivery.POSITIVE, delivery.PENDING])
    assert states[3] == bytes([delivery.POSITIVE, delivery.POSITIVE])
    assert snapshots[3]["mature_positive_rows"] == 2
    assert snapshots[3]["closed_negative_rows"] == 0


def test_shared_report_checks_each_impression_and_late_conversion_is_ignored() -> None:
    report = delivery.ConversionReport(3, 1_000_000, 1_086_400, (0, 1))
    snapshots, states = delivery.replay_delivery(
        [0, 800_000], [report], (691_200, 1_086_400, 1_491_200)
    )
    assert states[0] == bytes([delivery.NEGATIVE, delivery.PENDING])
    assert states[1] == bytes([delivery.NEGATIVE, delivery.POSITIVE])
    assert snapshots[1]["out_of_window_links_ignored"] == 1
    assert snapshots[1]["eligible_links_delivered"] == 1
    assert states[2] == bytes([delivery.NEGATIVE, delivery.POSITIVE])


def test_duplicate_delivery_is_idempotent_and_conflicts_fail() -> None:
    report = delivery.ConversionReport(7, 10, 86_410, (0,))
    snapshots, states = delivery.replay_delivery(
        [0], [report, report], (86_410, 691_200)
    )
    assert states[-1] == bytes([delivery.POSITIVE])
    assert snapshots[-1]["known_positive_rows"] == 1
    assert snapshots[-1]["unique_reports_delivered"] == 1
    assert snapshots[-1]["duplicate_deliveries_ignored"] == 1
    conflicting = delivery.ConversionReport(7, 11, 86_411, (0,))
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        delivery.replay_delivery([0], [report, conflicting], (86_411,))


def test_unresolved_label_closes_negative_after_one_day_grace() -> None:
    snapshots, states = delivery.replay_delivery(
        [0], [], (691_199, 691_200)
    )
    assert states == [bytes([delivery.PENDING]), bytes([delivery.NEGATIVE])]
    assert snapshots[0]["mature_rows"] == 0
    assert snapshots[1]["mature_rows"] == 1
    assert snapshots[1]["pending_rows"] == 0


def test_labels_close_while_later_reports_remain_undelivered() -> None:
    late_report = delivery.ConversionReport(0, 700_000, 786_400, (0,))
    snapshots, states = delivery.replay_delivery(
        [0], [late_report], (691_200, 786_400)
    )
    assert states == [bytes([delivery.NEGATIVE]), bytes([delivery.NEGATIVE])]
    assert snapshots[0]["pending_rows"] == 0
    assert snapshots[0]["reports_not_yet_delivered"] == 1
    assert snapshots[1]["reports_not_yet_delivered"] == 0
    assert snapshots[1]["out_of_window_links_ignored"] == 1
    report = delivery.build_result(
        snapshots, {"unique_conversion_reports": 1},
        {"rows": 1, "source_sha256": "a" * 64, "manifest_sha256": "b" * 64,
         "feature_snapshot_sha256": "c" * 64, "scores_sha256": "d" * 64},
        {"feedback_delivery_replay.py": "e" * 64},
    )
    assert any("labels can close before later" in limit for limit in report["limits"])


def test_projection_groups_composite_identity_and_rejects_changed_source(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "source.tsv.gz"
    rows = [source_row(0, "private-user-a", 100, "reused-id"),
            source_row(1, "private-user-a", 100, "reused-id"),
            source_row(2, "private-user-b", 200, "reused-id"),
            source_row(3, "private-user-c", -1, "-1", conversion=0)]
    source_hash = spike.atomic_write_tsv_gzip(source_path, RAW_FIELDS, rows)
    reports, summary = delivery.project_conversion_reports(
        source_path, source_hash, list(RAW_FIELDS), [0, 1, 2, 3]
    )
    assert summary == {
        "positive_conversion_rows": 3,
        "unique_conversion_reports": 2,
        "reports_linked_to_multiple_impressions": 1,
        "max_impressions_per_report": 2,
    }
    assert [report.linked_impression_indices for report in reports] == [(0, 1), (2,)]
    with pytest.raises(ValueError, match="hash"):
        delivery.project_conversion_reports(
            source_path, "0" * 64, list(RAW_FIELDS), [0, 1, 2, 3]
        )
    with pytest.raises(ValueError, match="row order"):
        delivery.project_conversion_reports(
            source_path, source_hash, list(RAW_FIELDS), [0, 2, 1, 3]
        )


def test_reference_parity_detects_wrong_intermediate_transition() -> None:
    timestamps = [0, 0, 0, 2]
    scores = {arm: [0.8, 0.1, 0.6, 0.2] for arm in shadow.MODEL_ARMS}
    reports = [delivery.ConversionReport(0, 10, 86_410, (0,)),
               delivery.ConversionReport(1, 20, 86_420, (2,))]
    cutoffs = (691_200, 691_201, 691_202)
    snapshots, states = delivery.replay_delivery(timestamps, reports, cutoffs)
    labels = [1, 0, 1, 0]
    reference = {
        "full_maturity_archive_parity": "passed",
        "cutoffs": [prior.summarize_cutoffs(
            timestamps, labels, scores, (cutoff - delivery.DELIVERY_DELAY_SECONDS,)
        )[0] for cutoff in cutoffs],
    }
    delivery.verify_reference_parity(timestamps, labels, scores,
                                     (snapshots, states), reference)
    wrong_states = list(states)
    wrong_states[0] = bytes([delivery.POSITIVE, delivery.NEGATIVE,
                             delivery.NEGATIVE, delivery.PENDING])
    with pytest.raises(ValueError, match="differ"):
        delivery.verify_reference_parity(timestamps, labels, scores,
                                         (snapshots, wrong_states), reference)


def test_aggregate_result_excludes_private_identity_and_row_scores() -> None:
    report = delivery.build_result(
        [{"pending_rows": 0, "known_positive_rows": 1}],
        {"unique_conversion_reports": 1},
        {"rows": 1, "source_sha256": "a" * 64, "manifest_sha256": "b" * 64,
         "feature_snapshot_sha256": "c" * 64, "scores_sha256": "d" * 64},
        {"feedback_delivery_replay.py": "e" * 64},
    )
    serialized = json.dumps(report)
    assert "private-user" not in serialized
    assert "reused-id" not in serialized
    assert "row_index" not in serialized
    assert '"scores":' not in serialized
    assert report["limits"][1].startswith("One-day arrival delay is synthetic")
