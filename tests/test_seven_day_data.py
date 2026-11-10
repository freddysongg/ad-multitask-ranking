"""Check seven-day labels, mature windows, and disjoint source selection."""

import csv
import gzip
import json
from pathlib import Path

import pytest

import seven_day_data as seven_day
import seven_day_scale_data as scale
from holdout import HoldoutSelection
from pilot import REQUIRED_FIELDS


HEADER = list(REQUIRED_FIELDS)
POSITIONS = {field: index for index, field in enumerate(HEADER)}


def impression(
    timestamp: int,
    click: int = 1,
    conversion_timestamp: int = -1,
    uid: str = "duplicate",
) -> list[str]:
    fields = dict.fromkeys(HEADER, "category")
    fields.update({
        "timestamp": str(timestamp),
        "uid": uid,
        "conversion_timestamp": str(conversion_timestamp),
        "conversion_id": "-1" if conversion_timestamp < 0 else "conversion",
        "click": str(click),
        "conversion": "0" if conversion_timestamp < 0 else "1",
        "attribution": "0",
    })
    return [fields[field] for field in HEADER]


def write_sample(path: Path, rows: list[list[str]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as destination:
        csv.writer(destination, delimiter="\t", lineterminator="\n").writerows(
            [HEADER, *rows]
        )


def test_joint7_uses_inclusive_impression_horizon() -> None:
    timestamp = 10
    assert seven_day.joint7(
        impression(timestamp, conversion_timestamp=timestamp + seven_day.HORIZON_SECONDS),
        POSITIONS,
    ) == 1
    assert seven_day.joint7(
        impression(timestamp, conversion_timestamp=timestamp + seven_day.HORIZON_SECONDS + 1),
        POSITIONS,
    ) == 0
    assert seven_day.joint7(
        impression(timestamp, conversion_timestamp=timestamp - 1), POSITIONS
    ) == 0
    assert seven_day.joint7(
        impression(timestamp, click=0, conversion_timestamp=timestamp), POSITIONS
    ) == 0


def test_sample_summary_respects_half_open_windows_and_hash(tmp_path: Path) -> None:
    rows = [
        impression(0, conversion_timestamp=604_800),
        impression(604_799, conversion_timestamp=604_800),
        impression(604_800),
        impression(1_209_600, conversion_timestamp=1_814_400),
        impression(1_641_599, conversion_timestamp=2_246_400),
        impression(1_641_600),
    ]
    path = tmp_path / "sample.tsv.gz"
    write_sample(path, rows)
    digest = seven_day.holdout.sha256_file(path)

    assert seven_day.summarize_sample(path, digest, len(rows)) == {
        "train": {"rows": 2, "click_positive_rows": 2, "joint7_positive_rows": 2},
        "validation": {"rows": 2, "click_positive_rows": 2, "joint7_positive_rows": 1},
    }
    with pytest.raises(ValueError, match="gzip hash"):
        seven_day.summarize_sample(path, "0" * 64, len(rows))
    with pytest.raises(ValueError, match="row count"):
        seven_day.summarize_sample(path, digest, len(rows) + 1)


def test_test_reservoir_excludes_both_old_artifacts_by_ordinal() -> None:
    source = [impression(2_246_399)]
    source.extend(impression(2_246_400, uid="identical") for _ in range(10))
    source.append(impression(2_671_200))
    excluded = {2, 4, 6, 8}
    first, eligible = seven_day.select_fresh_test_rows(
        iter([HEADER, *source]), HEADER, excluded,
        HoldoutSelection(seven_day.TEST_WINDOW[0], 4, 2026, len(source)),
    )
    repeated, repeated_eligible = seven_day.select_fresh_test_rows(
        iter([HEADER, *source]), HEADER, excluded,
        HoldoutSelection(seven_day.TEST_WINDOW[0], 4, 2026, len(source)),
    )

    assert first == repeated
    assert eligible == repeated_eligible == 6
    assert len(first) == 4
    assert {ordinal for ordinal, _ in first}.isdisjoint(excluded)
    assert len({ordinal for ordinal, _ in first}) == 4
    assert len({tuple(row) for _, row in first}) == 1


def test_test_reservoir_requires_enough_rows_and_fixed_source_count() -> None:
    rows = [impression(2_246_400) for _ in range(3)]
    with pytest.raises(ValueError, match="Only 3 eligible"):
        seven_day.select_fresh_test_rows(
            iter([HEADER, *rows]), HEADER, set(),
            HoldoutSelection(seven_day.TEST_WINDOW[0], 4, 2026, 3),
        )
    with pytest.raises(ValueError, match="Source row count"):
        seven_day.select_fresh_test_rows(
            iter([HEADER, *rows]), HEADER, set(),
            HoldoutSelection(seven_day.TEST_WINDOW[0], 2, 2026, 4),
        )


def test_changed_saved_holdout_manifest_hash_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "holdout.json"
    path.write_text(json.dumps({"selection_seed": 1729}), encoding="utf-8")
    original_hash = seven_day.holdout.sha256_file(path)
    assert seven_day.load_locked_holdout_manifest(path, original_hash)["selection_seed"] == 1729
    path.write_text(json.dumps({"selection_seed": 2026}), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash"):
        seven_day.load_locked_holdout_manifest(path, original_hash)


def test_saved_audits_reject_changed_source_and_sample() -> None:
    source_audit = json.loads(seven_day.SOURCE_AUDIT_PATH.read_text(encoding="utf-8"))
    sample_audit = json.loads(seven_day.SAMPLE_AUDIT_PATH.read_text(encoding="utf-8"))
    evaluation_lock = json.loads(
        seven_day.EVALUATION_LOCK_PATH.read_text(encoding="utf-8")
    )["config"]
    seven_day.verify_audit_lineage(source_audit, sample_audit, evaluation_lock)
    changed_sample = {**sample_audit, "sample_seed": 43}
    with pytest.raises(ValueError, match="selection changed"):
        seven_day.verify_audit_lineage(source_audit, changed_sample, evaluation_lock)
    changed_source = {**source_audit, "source_gzip_sha256": "0" * 64}
    with pytest.raises(ValueError, match="source hash"):
        seven_day.verify_audit_lineage(changed_source, sample_audit, evaluation_lock)


def test_scale_train_reservoir_nests_original_first_week_rows() -> None:
    source = [
        impression(-1),
        impression(0, conversion_timestamp=604_800),
        impression(0),
        impression(604_799, conversion_timestamp=604_800),
        impression(604_799),
        impression(604_800),
        impression(100, conversion_timestamp=100),
        impression(100),
        impression(100),
        impression(100),
        impression(100),
        impression(2_671_200),
    ]
    original_ordinals = {2, 4, 7}
    selection = HoldoutSelection(0, 5, scale.TRAIN_SEED, len(source))
    selected, eligible = scale.select_nested_train_rows(
        iter([HEADER, *source]), expected_header=HEADER,
        original_ordinals=original_ordinals, original_train_count=3,
        selection=selection,
    )
    repeated, repeated_eligible = scale.select_nested_train_rows(
        iter([HEADER, *source]), expected_header=HEADER,
        original_ordinals=original_ordinals, original_train_count=3,
        selection=selection,
    )

    assert selected == repeated
    assert eligible == repeated_eligible == 6
    assert len(selected) == 5
    assert original_ordinals.issubset({ordinal for ordinal, _ in selected})
    assert len({ordinal for ordinal, _ in selected}) == 5
    assert [ordinal for ordinal, _ in selected] == sorted(
        (ordinal for ordinal, _ in selected),
        key=lambda ordinal: (int(source[ordinal - 1][POSITIONS["timestamp"]]), ordinal),
    )
    assert scale.summarize_selected_rows(
        [(ordinal, row) for ordinal, row in selected if ordinal in original_ordinals], HEADER,
    ) == {"rows": 3, "click_positive_rows": 3, "joint7_positive_rows": 3}
    assert scale.summarize_selected_rows([], HEADER) == {
        "rows": 0, "click_positive_rows": 0, "joint7_positive_rows": 0,
    }


def test_scale_train_rejects_missing_original_or_short_pool() -> None:
    source = [impression(0) for _ in range(4)]
    with pytest.raises(ValueError, match="Original first-week rows"):
        scale.select_nested_train_rows(
            iter([HEADER, *source]), expected_header=HEADER,
            original_ordinals={1, 2}, original_train_count=3,
            selection=HoldoutSelection(0, 4, scale.TRAIN_SEED, 4),
        )
    with pytest.raises(ValueError, match="additional first-week rows"):
        scale.select_nested_train_rows(
            iter([HEADER, *source]), expected_header=HEADER,
            original_ordinals={1, 2}, original_train_count=2,
            selection=HoldoutSelection(0, 5, scale.TRAIN_SEED, 4),
        )
    with pytest.raises(ValueError, match="Source row count"):
        scale.select_nested_train_rows(
            iter([HEADER, *source]), expected_header=HEADER,
            original_ordinals={1, 2}, original_train_count=2,
            selection=HoldoutSelection(0, 3, scale.TRAIN_SEED, 5),
        )


def test_scale_test_seed_and_prior_exclusions_are_fixed() -> None:
    source = [impression(2_246_400, uid="same") for _ in range(10)]
    excluded = {1, 3, 5, 7}
    selection = HoldoutSelection(seven_day.TEST_WINDOW[0], 3, scale.TEST_SEED, 10)
    selected, eligible = seven_day.select_fresh_test_rows(
        iter([HEADER, *source]), HEADER, excluded, selection,
    )
    repeated, _ = seven_day.select_fresh_test_rows(
        iter([HEADER, *source]), HEADER, excluded, selection,
    )
    assert scale.TEST_SEED == 2027
    assert selected == repeated
    assert eligible == 6
    assert {ordinal for ordinal, _ in selected}.isdisjoint(excluded)


def test_previous_test_replay_rejects_changed_rows_or_ordinals(tmp_path: Path) -> None:
    selected = [(2, impression(2_246_400)), (4, impression(2_246_401))]
    saved_path = tmp_path / "previous.tsv.gz"
    seven_day.holdout.write_holdout([HEADER, *(row for _, row in selected)], saved_path)
    manifest = {
        "test_selection": {
            "seed": seven_day.TEST_SEED,
            "requested_rows": 2,
            "rows": 2,
            "eligible_rows_after_excluding_original_sample_and_old_holdout": 4,
            "volume_path": str(saved_path),
            "schema": HEADER,
            "ordered_source_ordinals_sha256": seven_day.holdout.ordinal_sha256([2, 4]),
            "gzip_sha256": seven_day.holdout.sha256_file(saved_path),
        },
    }
    selection = HoldoutSelection(seven_day.TEST_WINDOW[0], 2, seven_day.TEST_SEED, 5)
    scale.verify_previous_test(
        selected, header=HEADER, previous_manifest=manifest,
        previous_test_path=saved_path,
        expected_selection=selection,
    )
    changed_hash = {**manifest, "test_selection": {
        **manifest["test_selection"], "gzip_sha256": "0" * 64,
    }}
    with pytest.raises(ValueError, match="Saved seven-day test gzip hash"):
        scale.verify_previous_test(
            selected, header=HEADER, previous_manifest=changed_hash,
            previous_test_path=saved_path,
            expected_selection=selection,
        )
    changed_ordinals = {**manifest, "test_selection": {
        **manifest["test_selection"], "ordered_source_ordinals_sha256": "0" * 64,
    }}
    with pytest.raises(ValueError, match="Replayed seven-day test ordinals"):
        scale.verify_previous_test(
            selected, header=HEADER, previous_manifest=changed_ordinals,
            previous_test_path=saved_path,
            expected_selection=selection,
        )
