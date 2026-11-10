"""Check source-ordinal holdout selection and replay validation."""

import csv
import gzip
from pathlib import Path
from types import SimpleNamespace

import pytest

import holdout
from holdout import (
    HoldoutSelection,
    ordinal_sha256,
    replay_sample_ordinals,
    select_unused_late_rows,
    verify_replayed_sample,
)
from pilot import REQUIRED_FIELDS, select_sample


HEADER = list(REQUIRED_FIELDS)


def impression(timestamp: int, user: str) -> list[str]:
    fields = dict.fromkeys(HEADER, "category")
    fields.update({
        "timestamp": str(timestamp),
        "uid": user,
        "conversion_timestamp": "-1",
        "conversion_id": "-1",
        "click": "0",
        "conversion": "0",
        "attribution": "0",
    })
    return [fields[field] for field in HEADER]


def saved_sample(path: Path, source: list[list[str]], sample_size: int) -> None:
    sampled, _ = select_sample(iter([HEADER, *source]), sample_size, 42)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as destination:
        csv.writer(destination, delimiter="\t", lineterminator="\n").writerows(sampled)


def test_holdout_excludes_source_ordinals_even_when_rows_repeat(tmp_path: Path) -> None:
    source = [impression(index, "repeated") for index in range(8)]
    source.extend([impression(8, "duplicate") for _ in range(12)])
    sample_path = tmp_path / "original.tsv.gz"
    saved_sample(sample_path, source, 4)
    slots = replay_sample_ordinals(len(source), 4, 42)

    header, original_hash = verify_replayed_sample(
        iter([HEADER, *source]), slots, sample_path, len(source)
    )
    selected, eligible_count = select_unused_late_rows(
        iter([HEADER, *source]), header, set(slots),
        HoldoutSelection(8, 6, 1729, len(source)),
    )
    repeated, repeated_count = select_unused_late_rows(
        iter([HEADER, *source]), header, set(slots),
        HoldoutSelection(8, 6, 1729, len(source)),
    )

    assert original_hash == ordinal_sha256(
        sorted(slots, key=lambda ordinal: int(source[ordinal - 1][0]))
    )
    assert eligible_count == repeated_count
    assert selected == repeated
    assert len(selected) == 6
    assert {ordinal for ordinal, _ in selected}.isdisjoint(slots)
    assert len({tuple(row) for _, row in selected}) == 1


def test_replay_rejects_reordered_original_sample(tmp_path: Path) -> None:
    source = [impression(index, str(index)) for index in range(20)]
    sample_path = tmp_path / "original.tsv.gz"
    saved_sample(sample_path, source, 4)
    with gzip.open(sample_path, "rt", encoding="utf-8", newline="") as source_file:
        sample = list(csv.reader(source_file, delimiter="\t"))
    sample[1], sample[2] = sample[2], sample[1]
    with gzip.open(sample_path, "wt", encoding="utf-8", newline="") as destination:
        csv.writer(destination, delimiter="\t", lineterminator="\n").writerows(sample)

    with pytest.raises(ValueError, match="differs from replay"):
        verify_replayed_sample(
            iter([HEADER, *source]), replay_sample_ordinals(len(source), 4, 42),
            sample_path, len(source),
        )


def test_holdout_requires_fixed_row_count() -> None:
    source = [impression(index, str(index)) for index in range(7)]

    with pytest.raises(ValueError, match="Only 2 unused late rows"):
        select_unused_late_rows(
            iter([HEADER, *source]), HEADER, {1, 2},
            HoldoutSelection(5, 3, 1729, len(source)),
        )


def test_launcher_accepts_saved_audit_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[dict[str, object], dict[str, object]]] = []

    def fake_remote(
        source_audit: dict[str, object], sample_audit: dict[str, object]
    ) -> dict[str, str]:
        calls.append((source_audit, sample_audit))
        return {"status": "ready"}

    monkeypatch.setattr(holdout, "build_holdout", SimpleNamespace(remote=fake_remote))

    holdout.main()

    assert len(calls) == 1
    assert calls[0][0]["source_url"] == calls[0][1]["source_url"]
