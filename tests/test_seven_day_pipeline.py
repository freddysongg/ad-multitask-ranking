"""Boundary and lineage checks for strict seven-day training snapshots."""

import csv
import gzip
from dataclasses import replace

import pytest

from seven_day_pipeline import (
    CUTOFFS, SNAPSHOT_FIELDS, encode_snapshot, materialize_split, read_snapshot,
)
from train import FEATURE_FIELDS, Impression, fit_vocabulary


def impression(timestamp: int, conversion_timestamp: int) -> Impression:
    return Impression(
        timestamp=timestamp,
        categories=tuple(f"field-{index}" for index in range(len(FEATURE_FIELDS))),
        click=1,
        conversion=1,
        conversion_id="private-conversion-id",
        uid="private-user-id",
        conversion_timestamp=conversion_timestamp,
    )


def test_snapshot_contains_only_allowed_fields_and_reopened_labels(tmp_path):
    source_row = impression(100, 604_900)
    path = tmp_path / "train.tsv.gz"
    expected = materialize_split([source_row], "train", path)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        assert reader.fieldnames == list(SNAPSHOT_FIELDS)
        assert "uid" not in reader.fieldnames
        assert "conversion_timestamp" not in reader.fieldnames
        assert "conversion_id" not in reader.fieldnames
        assert next(reader)["joint7"] == "1"

    reopened = read_snapshot(path, expected, "train")
    vocabulary = fit_vocabulary(reopened)
    encoded = encode_snapshot(reopened, vocabulary)
    assert encoded[1:3] == ([1], [1])
    assert encoded[0] == [[vocabulary.mappings[index][category]
                           for index, category in enumerate(source_row.categories)]]
    assert source_row.uid not in repr(reopened)


def test_conversion_after_day_seven_is_negative(tmp_path):
    path = tmp_path / "train.tsv.gz"
    materialized = materialize_split([impression(100, 604_901)], "train", path)
    assert read_snapshot(path, materialized, "train")[0].joint7 == 0


@pytest.mark.parametrize("timestamp", [-1, 604_800])
def test_impression_outside_window_is_rejected(tmp_path, timestamp):
    with pytest.raises(ValueError, match="outside its window"):
        materialize_split(
            [impression(timestamp, timestamp + 10)], "train", tmp_path / "bad.tsv.gz",
        )


def test_immature_cutoff_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setitem(CUTOFFS, "train", 1_209_599)
    with pytest.raises(ValueError, match="not mature"):
        materialize_split([impression(604_799, 604_800)], "train", tmp_path / "bad.tsv.gz")


def test_snapshot_hash_mismatch_fails_before_read(tmp_path):
    path = tmp_path / "train.tsv.gz"
    expected = materialize_split([impression(100, 200)], "train", path)
    with pytest.raises(ValueError, match="hash differs"):
        read_snapshot(path, {**expected, "sha256": "0" * 64}, "train")


def test_reopened_snapshot_controls_model_labels(tmp_path):
    source_row = impression(100, 604_901)
    path = tmp_path / "train.tsv.gz"
    expected = materialize_split([source_row], "train", path)
    changed_source = replace(source_row, conversion_timestamp=604_900)
    assert changed_source.conversion_timestamp != source_row.conversion_timestamp
    reopened = read_snapshot(path, expected, "train")
    assert encode_snapshot(reopened, fit_vocabulary(reopened))[2] == [0]


def test_reopened_snapshot_rejects_label_counts(tmp_path):
    path = tmp_path / "train.tsv.gz"
    expected = materialize_split([impression(100, 200)], "train", path)
    with pytest.raises(ValueError, match="row or label counts"):
        read_snapshot(path, {**expected, "joint7_positive_rows": 0}, "train")
