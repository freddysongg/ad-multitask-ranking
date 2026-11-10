"""Checks for the read-only MTL value audit."""

import csv
import gzip
import hashlib
import math

import numpy as np
import pytest

from audit_mtl_value import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, LARGE_SEEDS, PRIMARY_PAIR,
    ARMS, _day_slices, _paired_bootstrap, _read_scores, _read_test,
    weighted_average_precision,
)
from diagnose_spike import precision_recall_points


@pytest.mark.parametrize(
    ("labels", "scores"),
    [([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]),
     ([1, 0, 1, 0, 1], [0.8, 0.8, 0.5, 0.5, 0.5])],
)
def test_equal_weights_match_repository_ap(labels: list[int], scores: list[float]) -> None:
    assert weighted_average_precision(labels, scores, [1] * len(labels)) == pytest.approx(
        precision_recall_points(labels, scores)[0]
    )


def test_weighted_ap_groups_tied_scores_and_ignores_zero_weight() -> None:
    labels = [1, 0, 1, 0]
    scores = [0.9, 0.9, 0.5, 0.2]
    weights = [2, 1, 1, 0]
    replicated_labels = [1, 1, 0, 1]
    replicated_scores = [0.9, 0.9, 0.9, 0.5]
    assert weighted_average_precision(labels, scores, weights) == pytest.approx(
        precision_recall_points(replicated_labels, replicated_scores)[0]
    )
    with pytest.raises(ValueError, match="no usable class balance"):
        weighted_average_precision(labels, scores, [0, 0, 1, 0])


def test_uid_bootstrap_uses_one_paired_draw_for_all_seeds() -> None:
    labels = [1, 0] * 4
    user_ids = ["a", "a", "b", "b", "c", "c", "d", "d"]
    mmoe = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
    direct = [0.8, 0.9, 0.7, 0.4, 0.5, 0.6, 0.2, 0.3]
    scores = {
        f"{arm}_seed_{seed}": model_scores
        for seed in LARGE_SEEDS
        for arm, model_scores in ((PRIMARY_PAIR[0], mmoe), (PRIMARY_PAIR[1], direct))
    }
    actual = _paired_bootstrap(labels, user_ids, scores)
    assert actual["distinct_uids"] == 4
    assert actual["replicates"] == BOOTSTRAP_REPLICATES
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    expected = []
    row_clusters = [0, 0, 1, 1, 2, 2, 3, 3]
    for _ in range(BOOTSTRAP_REPLICATES):
        draws = rng.integers(4, size=4)
        cluster_weights = np.bincount(draws, minlength=4)
        row_weights = [cluster_weights[cluster] for cluster in row_clusters]
        expected.append(
            weighted_average_precision(labels, mmoe, row_weights)
            - weighted_average_precision(labels, direct, row_weights)
        )
    assert actual["mean_fixed_seed_ap_difference_95_percentile_interval"] == pytest.approx(
        np.percentile(expected, [2.5, 97.5])
    )


def test_prediction_reader_rejects_row_order_and_label_changes(tmp_path) -> None:
    prediction_path = tmp_path / "predictions.tsv.gz"
    fields = ["row_index", "click_label", "joint7_label",
              "click_probability", "joint_probability"]
    for records in (
        [[1, 1, 1, 0.8, 0.7], [0, 0, 0, 0.2, 0.1]],
        [[0, 0, 1, 0.8, 0.7], [1, 0, 0, 0.2, 0.1]],
    ):
        with gzip.open(prediction_path, "wt", encoding="utf-8", newline="") as target:
            writer = csv.writer(target, delimiter="\t")
            writer.writerow(fields)
            writer.writerows(records)
        with pytest.raises(ValueError, match="order or labels"):
            _read_scores(prediction_path, "mmoe_3_experts", ([1, 0], [1, 0]))


def test_prediction_reader_preserves_valid_click_and_joint_scores(tmp_path) -> None:
    prediction_path = tmp_path / "predictions.tsv.gz"
    with gzip.open(prediction_path, "wt", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, delimiter="\t")
        writer.writerow(["row_index", "click_label", "joint7_label",
                         "click_probability", "joint_probability"])
        writer.writerows([[0, 1, 1, 0.9, 0.4], [1, 0, 0, 0.2, 0.1]])
    click_scores, joint_scores = _read_scores(
        prediction_path, "mmoe_3_experts", ([1, 0], [1, 0])
    )
    assert click_scores == [0.9, 0.2]
    assert joint_scores == [0.4, 0.1]
    assert all(math.isfinite(score) for score in joint_scores)


def test_opened_test_verifies_source_hash_and_seven_day_label(tmp_path) -> None:
    test_path = tmp_path / "test.tsv.gz"
    fields = ["timestamp", "uid", "click", "conversion", "conversion_timestamp"]
    with gzip.open(test_path, "wt", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, delimiter="\t")
        writer.writerow(fields)
        writer.writerows([
            [26 * 86400, "user-a", 1, 1, 26 * 86400 + 604800],
            [27 * 86400, "user-b", 1, 1, 27 * 86400 + 604801],
        ])
    selection = {
        "gzip_sha256": hashlib.sha256(test_path.read_bytes()).hexdigest(),
        "schema": fields, "rows": 2, "click_positive_rows": 2,
        "joint7_positive_rows": 1,
    }
    clicks, joints, users, timestamps = _read_test(test_path, selection)
    assert (clicks, joints, users, timestamps) == (
        [1, 1], [1, 0], ["user-a", "user-b"], [26 * 86400, 27 * 86400]
    )
    selection["gzip_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="bytes differ"):
        _read_test(test_path, selection)


def test_fixed_day_bins_mark_final_source_day_as_partial() -> None:
    labels = [1, 0] * 5
    timestamps = [day * 86400 + offset for day in range(26, 31)
                  for offset in (0, 1)]
    timestamps[-1] = 2671199
    scores = {
        f"{arm}_seed_{seed}": [0.8, 0.2] * 5
        for arm in ARMS for seed in LARGE_SEEDS
    }
    slices = _day_slices(labels, timestamps, scores)
    assert [row["is_complete_day_in_source_window"] for row in slices] == [
        True, True, True, True, False
    ]
    assert slices[-1]["seconds_half_open"] == [2592000, 2678400]
    assert slices[-1]["source_window_overlap_seconds_half_open"] == [
        2592000, 2671200
    ]
    assert slices[-1]["rows"] == 2
