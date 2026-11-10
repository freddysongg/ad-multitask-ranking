"""Check saved-prediction diagnostics without loading the full archive."""

import csv
import gzip
import hashlib
import math

import pytest

from diagnose_spike import (
    EvaluationRow, binary_log_loss, calibration_deciles, delay_capture,
    eligible_campaign_members, load_context, load_scores, precision_recall_points,
    selected_indices, topk_metrics, verify_hash,
)


def make_row(index: int, label: int, campaign: str = "campaign") -> EvaluationRow:
    return EvaluationRow(index, label, campaign, False, 1 if label else -1)


def test_top_k_uses_ceil_and_stable_row_index_ties() -> None:
    rows = [make_row(index, label) for index, label in enumerate((1, 0, 1, 0, 0))]
    scores = [0.5, 0.5, 0.4, 0.2, 0.1]
    assert selected_indices(rows, scores, 0.01) == [0]
    result = topk_metrics(rows, scores, 0.20)
    assert result == {
        "fraction": 0.20, "k": 1, "positives_captured": 1,
        "precision": 1.0, "recall": 0.5, "lift_vs_prevalence": 2.5,
    }
    assert topk_metrics(rows, scores, 0.21)["k"] == 2
    with pytest.raises(ValueError, match="Invalid top-K"):
        selected_indices(rows, scores, 0)


def test_average_precision_groups_tied_scores_and_log_loss_matches_formula() -> None:
    labels = [1, 0, 1, 0]
    scores = [0.9, 0.9, 0.5, 0.1]
    average_precision, points = precision_recall_points(labels, scores)
    assert average_precision == pytest.approx(7 / 12)
    assert points[0] == (0.0, 1.0)
    assert points[-1][0] == 1.0
    expected = -sum(
        math.log(score) if label else math.log1p(-score)
        for label, score in zip(labels, scores)
    ) / len(labels)
    assert binary_log_loss(labels, scores) == pytest.approx(expected)
    with pytest.raises(ValueError, match="both label classes"):
        precision_recall_points([0, 0], [0.1, 0.2])


def test_context_and_prediction_join_validation_only(tmp_path) -> None:
    context_path = tmp_path / "context.tsv.gz"
    with gzip.open(context_path, "wt", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(("split", "row_index", "joint", "campaign",
                         "seen_user_in_train", "conversion_delay_seconds"))
        writer.writerows((
            ("validation", 0, 1, "campaign-a", 1, 10),
            ("validation", 1, 0, "campaign-b", 0, -1),
            ("test", 0, 1, "test-campaign", 0, 100),
        ))
    prediction_path = tmp_path / "predictions.tsv.gz"
    with gzip.open(prediction_path, "wt", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(("split", "row_index", "joint_probability"))
        writer.writerows((
            ("validation", 0, 0.8), ("validation", 1, 0.2), ("test", 0, 0.99),
        ))
    rows = load_context(context_path, 2, 1)
    assert [(row.row_index, row.label, row.campaign) for row in rows] == [
        (0, 1, "campaign-a"), (1, 0, "campaign-b")
    ]
    assert load_scores(prediction_path, 2) == [0.8, 0.2]
    verify_hash(prediction_path, hashlib.sha256(prediction_path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="changed saved artifact"):
        verify_hash(prediction_path, "0" * 64)
    with pytest.raises(ValueError, match="do not join"):
        load_scores(prediction_path, 3)


def test_context_and_prediction_reject_changed_row_order(tmp_path) -> None:
    context_path = tmp_path / "context.tsv.gz"
    with gzip.open(context_path, "wt", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(("split", "row_index", "joint", "campaign",
                         "seen_user_in_train", "conversion_delay_seconds"))
        writer.writerows((("validation", 1, 1, "c", 0, 1),))
    with pytest.raises(ValueError, match="rows or labels changed"):
        load_context(context_path, 1, 1)
    prediction_path = tmp_path / "predictions.tsv.gz"
    with gzip.open(prediction_path, "wt", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(("split", "row_index", "joint_probability"))
        writer.writerows((("validation", 1, 0.5),))
    with pytest.raises(ValueError, match="rows or probabilities changed"):
        load_scores(prediction_path, 1)


def test_campaign_eligibility_and_positive_only_delay_capture() -> None:
    rows = [make_row(index, int(index < 30), "eligible") for index in range(1000)]
    rows.extend(make_row(index + 1000, 1, "too-small") for index in range(29))
    campaign_count, eligible = eligible_campaign_members(rows)
    assert campaign_count == 2
    assert list(eligible) == ["eligible"]
    assert len(eligible["eligible"]) == 1000

    delayed_rows = [
        EvaluationRow(0, 1, "c", False, 1),
        EvaluationRow(1, 1, "c", False, 2 * 86400),
        EvaluationRow(2, 1, "c", False, 8 * 86400),
        EvaluationRow(3, 0, "c", False, -1),
    ]
    captured = delay_capture(delayed_rows, [0.9, 0.8, 0.7, 0.1], 0.25)
    assert captured["at_most_1_day"]["captured_in_global_top_k"] == 1
    assert captured["over_1_to_7_days"]["positive_rows"] == 1
    assert captured["over_7_days"]["recall_among_bucket_positives"] == 0.0


def test_equal_count_calibration_bins_keep_support() -> None:
    rows = [make_row(index, int(index == 9)) for index in range(10)]
    bins = calibration_deciles(rows, [index / 10 for index in range(10)])
    assert len(bins) == 10
    assert sum(group["rows"] for group in bins) == 10
    assert bins[-1]["observed_rate"] == 1.0
    assert bins[0]["mean_predicted"] == 0.0
    with pytest.raises(ValueError, match="every decile"):
        calibration_deciles(rows[:9], [index / 10 for index in range(9)])
