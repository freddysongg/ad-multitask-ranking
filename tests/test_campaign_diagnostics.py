"""Check validation campaign grouping, conditional scores, and archive guards."""

import csv
import gzip

import pytest

from campaign_diagnostics import (
    ValidationScores,
    _group_metrics,
    _read_predictions,
    _select_campaigns,
    _sha256,
)


def test_campaign_selection_uses_only_impression_count_and_stable_ties():
    campaigns = ["b", "a", "b", "a", "c", "c", "d"]

    assert _select_campaigns(campaigns) == ["a", "b", "c", "d"]


def test_post_click_metrics_use_only_clicked_rows_and_support_gate():
    clicks = [1] * 110 + [0] * 10
    joints = [1] * 50 + [0] * 70
    scores = ValidationScores(
        click=[0.8] * 110 + [0.2] * 10,
        joint=[0.4] * 50 + [0.1] * 60 + [0.05] * 10,
        conditional=[0.5] * 50 + [0.125] * 60 + [0.25] * 10,
    )

    metrics = _group_metrics(list(range(120)), clicks, joints, scores)
    assert metrics["impressions"] == 120
    assert metrics["clicks"] == 110
    assert metrics["joint_positives"] == 50
    assert metrics["post_click_conversion"]["status"] == "computed"
    assert metrics["post_click_conversion"]["mean_predicted_probability"] == pytest.approx(
        (50 * 0.5 + 60 * 0.125) / 110
    )
    assert metrics["post_click_conversion_prevalence"] == pytest.approx(50 / 110)

    fewer_than_100_clicks = _group_metrics(
        list(range(99)) + list(range(110, 120)), clicks, joints, scores
    )
    assert fewer_than_100_clicks["clicks"] == 99
    assert fewer_than_100_clicks["post_click_conversion"]["status"] == "suppressed"
    too_few_conversions = _group_metrics(list(range(49)) + list(range(50, 120)), clicks, joints,
                                         scores)
    assert too_few_conversions["post_click_conversion"]["status"] == "suppressed"
    assert too_few_conversions["post_click_conversion"]["reason"] == (
        "insufficient_clicked_or_conversion_support"
    )


def test_prediction_reader_rejects_misaligned_rows_and_invalid_factorization(tmp_path):
    path = tmp_path / "predictions.tsv.gz"

    def write_prediction(row_index: int, joint: float, click: float) -> str:
        with gzip.open(path, "wt", encoding="utf-8", newline="") as destination:
            writer = csv.writer(destination, delimiter="\t")
            writer.writerow(("split", "row_index", "joint_probability", "click_probability"))
            writer.writerow(("validation", row_index, joint, click))
        return _sha256(path)

    checksum = write_prediction(0, 0.2, 0.5)
    scores = _read_predictions(path, checksum, 1)
    assert scores.conditional == pytest.approx([0.4])

    with pytest.raises(ValueError, match="hash"):
        _read_predictions(path, "0" * 64, 1)
    with pytest.raises(ValueError, match="row or probability"):
        _read_predictions(path, write_prediction(1, 0.2, 0.5), 1)
    with pytest.raises(ValueError, match="row or probability"):
        _read_predictions(path, write_prediction(0, 0.6, 0.5), 1)
    with pytest.raises(ValueError, match="row or probability"):
        _read_predictions(path, write_prediction(0, 0.0, 0.0), 1)
