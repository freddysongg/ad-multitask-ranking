"""Check the fixed larger seven-day recipe and sealed archive protocol."""

import json
from pathlib import Path

import pytest

import seven_day_scale_train as scale
import spike


def test_scale_manifest_locks_nested_train_validation_and_new_test() -> None:
    manifest = json.loads(scale.DATA_MANIFEST_PATH.read_text(encoding="utf-8"))
    previous_text = scale.PREVIOUS_MANIFEST_PATH.read_text(encoding="utf-8")
    scale.validate_manifest(manifest, previous_text)

    altered = json.loads(json.dumps(manifest))
    altered["train_selection"]["rows"] -= 1
    with pytest.raises(ValueError, match="training selection"):
        scale.validate_manifest(altered, previous_text)

    altered = json.loads(json.dumps(manifest))
    altered["test_selection"]["seed"] += 1
    with pytest.raises(ValueError, match="test selection"):
        scale.validate_manifest(altered, previous_text)

    altered = json.loads(json.dumps(manifest))
    altered["original_sample_window_counts"]["validation"]["rows"] += 1
    with pytest.raises(ValueError, match="validation selection"):
        scale.validate_manifest(altered, previous_text)

    with pytest.raises(ValueError, match="manifest lineage"):
        scale.validate_manifest(manifest, previous_text + " ")

    altered = json.loads(json.dumps(manifest))
    altered["source_gzip_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Pinned source"):
        scale.validate_manifest(altered, previous_text)


def test_training_loader_reads_only_new_train_and_original_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = json.loads(scale.DATA_MANIFEST_PATH.read_text(encoding="utf-8"))
    calls: list[tuple[Path, tuple[str, ...]]] = []
    verified: list[str] = []

    def read_rows(path: Path, _digest: str, _total: int, _schema: list[str] | None,
                  windows: tuple[str, ...]) -> dict[str, list[object]]:
        calls.append((path, windows))
        return {windows[0]: [object()]}

    def verify_rows(_rows: list[object], _expected: dict[str, int], name: str) -> None:
        verified.append(name)

    monkeypatch.setattr(scale, "read_window_rows", read_rows)
    monkeypatch.setattr(scale, "verify_window_counts", verify_rows)
    splits = scale.load_training_splits(manifest)
    assert list(splits) == ["train", "validation"]
    assert calls == [
        (scale.TRAIN_PATH, ("train",)),
        (scale.LARGE_SAMPLE_PATH, ("validation",)),
    ]
    assert verified == ["train", "validation"]


def test_timeout_budget_and_public_status_seal() -> None:
    assert len(scale.RUN_ORDER) == 12
    assert scale.projected_requested_resource_usd() == pytest.approx(1.899072)
    assert scale.projected_requested_resource_usd() < scale.MAX_ESTIMATED_USD
    status = {"status": "in_progress", "completed_count": 1}
    published = scale.public_status(status)
    assert status == {"status": "in_progress", "completed_count": 1}
    assert published["estimated_timeout_usd_all_twelve"] == pytest.approx(1.899072)
    assert "invocation_utc" in published
    with pytest.raises(ValueError, match="sealed protocol"):
        scale.public_status({**status, "test_joint": {"average_precision": 0.5}})


@pytest.mark.parametrize("index_status", ["complete", "in_progress"])
def test_finalizer_recovers_summary_without_mutating_index(
    tmp_path: Path, index_status: str,
) -> None:
    completed = {}
    for arm, seed in scale.RUN_ORDER:
        key = f"{arm}_seed_{seed}"
        filename = f"{key}.json"
        digest = spike.atomic_write_json(tmp_path / filename, {
            "arm": arm, "seed": seed, "config_sha256": "scale-fixed",
            "test_joint": {"average_precision": 0.2, "log_loss": 0.1},
        })
        completed[key] = {"metrics": {"path": filename, "sha256": digest}}
    initial = {"config_sha256": "scale-fixed", "status": index_status,
               "completed": completed}
    spike.atomic_write_json(tmp_path / "index.json", initial)
    index = spike.load_spike_index(tmp_path, "scale-fixed")
    finalized = scale.finalize_archive(tmp_path, index, "scale-fixed")
    assert index == initial
    assert finalized is not index
    assert finalized["status"] == "complete"
    assert json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))[
        "scope"
    ].startswith("one-million-row")
    spike.verify_artifact(tmp_path / "summary.json", finalized["summary"]["sha256"])
    spike.atomic_write_json(tmp_path / "summary.json", {"scope": "tampered"})
    with pytest.raises(ValueError, match="summary hash"):
        scale.finalize_archive(tmp_path, finalized, "scale-fixed")
