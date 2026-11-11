"""Boundary checks for fixed, feature-only shadow replay."""

from __future__ import annotations

import csv
import gzip
import json
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import pytest

import shadow_scoring as shadow
import spike
from train import FEATURE_FIELDS, Vocabulary


RAW_FIELDS = (
    "timestamp", "uid", "campaign", "conversion", "click", *FEATURE_FIELDS[1:],
)


def write_table(path: Path, fields: tuple[str, ...], rows: list[tuple]) -> str:
    return spike.atomic_write_tsv_gzip(path, fields, rows)


def raw_row(click: int, conversion: int, category: str = "cat") -> tuple:
    return (2_246_400, "private-user", "campaign", conversion, click, *([category] * 9))


def test_projection_is_feature_only_and_label_independent(tmp_path: Path) -> None:
    first = tmp_path / "first.tsv.gz"
    changed_labels = tmp_path / "changed_labels.tsv.gz"
    first_hash = write_table(first, RAW_FIELDS, [raw_row(0, 0), raw_row(1, 1)])
    changed_hash = write_table(
        changed_labels, RAW_FIELDS, [raw_row(1, 1), raw_row(0, 0)]
    )
    first_snapshot = tmp_path / "first_features.tsv.gz"
    changed_snapshot = tmp_path / "changed_features.tsv.gz"
    first_result = shadow.project_feature_snapshot(
        first, first_hash, list(RAW_FIELDS), first_snapshot, 2
    )
    changed_result = shadow.project_feature_snapshot(
        changed_labels, changed_hash, list(RAW_FIELDS), changed_snapshot, 2
    )
    assert first_result["sha256"] == changed_result["sha256"]
    with gzip.open(first_snapshot, "rt", encoding="utf-8") as source:
        reader = csv.DictReader(source, delimiter="\t")
        assert reader.fieldnames == list(shadow.FEATURE_ONLY_FIELDS)
        assert len(list(reader)) == 2
    rows = list(shadow.read_feature_snapshot(first_snapshot, str(first_result["sha256"]), 2))
    assert [row.row_index for row in rows] == [0, 1]
    assert rows[0].categories == ("campaign", *(["cat"] * 9))


def test_projection_rejects_changed_raw_hash_schema_and_missing_field(
    tmp_path: Path,
) -> None:
    source = tmp_path / "raw.tsv.gz"
    source_hash = write_table(source, RAW_FIELDS, [raw_row(1, 0)])
    output = tmp_path / "features.tsv.gz"
    with pytest.raises(ValueError):
        shadow.project_feature_snapshot(source, "0" * 64, list(RAW_FIELDS), output, 1)
    with pytest.raises(ValueError, match="schema"):
        shadow.project_feature_snapshot(
            source, source_hash, list(reversed(RAW_FIELDS)), output, 1
        )
    short_fields = RAW_FIELDS[:-1]
    short_source = tmp_path / "missing.tsv.gz"
    short_hash = write_table(short_source, short_fields, [raw_row(1, 0)[:-1]])
    with pytest.raises(ValueError, match="schema"):
        shadow.project_feature_snapshot(
            short_source, short_hash, list(RAW_FIELDS), output, 1
        )


def test_scorer_restores_fixed_arms_from_feature_snapshot_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeTensor:
        def __init__(self, probabilities: list[float]) -> None:
            self.probabilities = probabilities

        def __mul__(self, other: "FakeTensor") -> "FakeTensor":
            return FakeTensor([
                left * right
                for left, right in zip(self.probabilities, other.probabilities)
            ])

        def tolist(self) -> list[float]:
            return self.probabilities

    class FakeModel:
        def __init__(self, arm: str) -> None:
            self.arm = arm

        def __call__(self, encoded: list[list[int]]) -> FakeTensor | tuple[FakeTensor, FakeTensor]:
            if self.arm == shadow.MODEL_ARMS[0]:
                return FakeTensor([0.2] * len(encoded))
            return FakeTensor([0.5] * len(encoded)), FakeTensor([0.6] * len(encoded))

    fake_torch = types.SimpleNamespace(
        long="long", set_num_threads=lambda _: None,
        tensor=lambda encoded, dtype: encoded, inference_mode=nullcontext,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(shadow, "BATCH_SIZE", 1)
    restored: list[tuple[str, str, int]] = []
    vocabulary = Vocabulary(
        ({"campaign": 1}, *({"cat": 1} for _ in range(9))),
        (0,) * 10, 2,
    )

    def restore(_path: Path, _hash: str, config_hash: str,
                arm: str, seed: int) -> tuple[FakeModel, Vocabulary]:
        restored.append((config_hash, arm, seed))
        return FakeModel(arm), vocabulary

    monkeypatch.setattr(shadow.horizon_study, "_restore_checkpoint", restore)
    source = tmp_path / "raw.tsv.gz"
    source_hash = write_table(source, RAW_FIELDS, [raw_row(0, 0), raw_row(1, 1)])
    snapshot = shadow.project_feature_snapshot(
        source, source_hash, list(RAW_FIELDS), tmp_path / "features.tsv.gz", 2
    )
    result = shadow.score_feature_snapshot(
        snapshot, tmp_path / "scores.tsv.gz",
        {arm: (tmp_path / f"{arm}.pt", "hash") for arm in shadow.MODEL_ARMS},
        "fixed-config",
    )
    assert restored == [("fixed-config", arm, 42) for arm in shadow.MODEL_ARMS]
    assert result["rows"] == 2
    assert result["batch_latency"][shadow.MODEL_ARMS[0]]["batch_count"] == 2
    assert result["batch_latency"][shadow.MODEL_ARMS[0]]["batch_size"] == shadow.BATCH_SIZE
    timing_artifact = result["batch_timings"]
    timing_path = tmp_path / timing_artifact["path"]
    spike.verify_artifact(timing_path, timing_artifact["sha256"])
    timing_samples = json.loads(timing_path.read_text(encoding="utf-8"))
    assert timing_samples["unit"] == "seconds"
    assert timing_samples["rows"] == 2
    assert shadow.summarize_batch_timings(timing_samples["samples_by_arm"]) == (
        result["batch_latency"]
    )
    with gzip.open(tmp_path / "scores.tsv.gz", "rt", encoding="utf-8") as source_file:
        scored = list(csv.DictReader(source_file, delimiter="\t"))
    assert [float(row["direct_joint_probability"]) for row in scored] == [0.2, 0.2]
    assert [float(row["mmoe_joint_probability"]) for row in scored] == [0.3, 0.3]
    assert "click" not in scored[0]


@pytest.mark.parametrize("mutation", ["extra_label", "duplicate_index", "missing_feature"])
def test_scorer_accepts_only_ordered_complete_feature_snapshot(
    tmp_path: Path, mutation: str,
) -> None:
    fields = shadow.FEATURE_ONLY_FIELDS
    rows = [(0, 2_246_400, "campaign", *(["cat"] * 9)),
            (1, 2_246_401, "campaign", *(["cat"] * 9))]
    if mutation == "extra_label":
        fields = (*fields, "click")
        rows = [(*row, 1) for row in rows]
    elif mutation == "duplicate_index":
        rows[1] = (0, *rows[1][1:])
    else:
        fields = fields[:-1]
        rows = [row[:-1] for row in rows]
    path = tmp_path / "features.tsv.gz"
    digest = write_table(path, fields, rows)
    with pytest.raises(ValueError):
        list(shadow.read_feature_snapshot(path, digest, 2))


def score_fixture(tmp_path: Path, *, score_rows: list[tuple] | None = None,
                  direct_rows: list[tuple] | None = None,
                  mmoe_rows: list[tuple] | None = None) -> tuple[Path, str, dict]:
    score_rows = score_rows if score_rows is not None else [(0, 0.2, 0.3), (1, 0.4, 0.5)]
    direct_rows = direct_rows if direct_rows is not None else [
        (0, 1, 0, "", 0.2), (1, 0, 0, "", 0.4),
    ]
    mmoe_rows = mmoe_rows if mmoe_rows is not None else [
        (0, 1, 0, 0.6, 0.3), (1, 0, 0, 0.7, 0.5),
    ]
    score_path = tmp_path / "scores.tsv.gz"
    direct_path = tmp_path / "direct.tsv.gz"
    mmoe_path = tmp_path / "mmoe.tsv.gz"
    score_hash = write_table(score_path, shadow.SCORE_FIELDS, score_rows)
    direct_hash = write_table(direct_path, shadow.REFERENCE_FIELDS, direct_rows)
    mmoe_hash = write_table(mmoe_path, shadow.REFERENCE_FIELDS, mmoe_rows)
    references = {
        shadow.MODEL_ARMS[0]: (direct_path, direct_hash),
        shadow.MODEL_ARMS[1]: (mmoe_path, mmoe_hash),
    }
    return score_path, score_hash, references


def test_parity_checks_both_arms_and_inclusive_tolerance(tmp_path: Path) -> None:
    path, digest, references = score_fixture(
        tmp_path,
        score_rows=[(0, shadow.PARITY_ABS_TOLERANCE, 0.3), (1, 0.4, 0.5)],
        direct_rows=[(0, 1, 0, "", 0.0), (1, 0, 0, "", 0.4)],
    )
    result = shadow.verify_prediction_parity(path, digest, references, 2)
    assert result["rows"] == 2
    assert result["max_absolute_difference"][shadow.MODEL_ARMS[0]] <= (
        shadow.PARITY_ABS_TOLERANCE
    )
    assert result["max_absolute_difference"][shadow.MODEL_ARMS[1]] == 0


@pytest.mark.parametrize("mutation", ["duplicate", "missing", "beyond_tolerance", "bad_hash"])
def test_parity_rejects_index_count_value_and_hash_errors(
    tmp_path: Path, mutation: str,
) -> None:
    kwargs = {}
    if mutation == "duplicate":
        kwargs["direct_rows"] = [(0, 1, 0, "", 0.2), (0, 0, 0, "", 0.4)]
    elif mutation == "missing":
        kwargs["mmoe_rows"] = [(0, 1, 0, 0.6, 0.3)]
    elif mutation == "beyond_tolerance":
        kwargs["score_rows"] = [(0, 0.2, 0.3), (1, 0.4, 0.5 + 1.1e-6)]
    path, digest, references = score_fixture(tmp_path, **kwargs)
    if mutation == "bad_hash":
        digest = "0" * 64
    with pytest.raises(ValueError):
        shadow.verify_prediction_parity(path, digest, references, 2)


def test_manifest_is_published_last_and_retry_verifies_artifacts(tmp_path: Path) -> None:
    run_directory = tmp_path / "run"
    attempt_directory = run_directory / "attempts" / "first"
    attempt_directory.mkdir(parents=True)
    feature_path = attempt_directory / "features.tsv.gz"
    feature_hash = spike.atomic_write_bytes(feature_path, b"features")
    timing_path = attempt_directory / shadow.BATCH_TIMINGS_NAME
    timings = {
        "unit": "seconds", "batch_size": shadow.BATCH_SIZE, "rows": 2,
        "samples_by_arm": {arm: [0.01] for arm in shadow.MODEL_ARMS},
    }
    timing_hash = spike.atomic_write_json(timing_path, timings)
    assert shadow.complete_manifest(run_directory, "fixed") is None
    manifest = {
        "status": "complete", "config_sha256": "fixed",
        "artifacts": {
            "features": {
                "path": "attempts/first/features.tsv.gz", "sha256": feature_hash,
            },
            "scores": {
                "path": "attempts/first/features.tsv.gz", "sha256": feature_hash,
            },
            "batch_timings": {
                "path": f"attempts/first/{shadow.BATCH_TIMINGS_NAME}",
                "sha256": timing_hash,
            },
        },
        "summary": {"rows": 2, "batch_latency": shadow.summarize_batch_timings(
            timings["samples_by_arm"]
        )},
    }
    spike.atomic_write_json(run_directory / "manifest.json", manifest)
    assert shadow.complete_manifest(run_directory, "fixed") == manifest
    with pytest.raises(ValueError, match="configuration"):
        shadow.complete_manifest(run_directory, "changed")
    spike.atomic_write_bytes(feature_path, b"partial overwrite")
    with pytest.raises(ValueError):
        shadow.complete_manifest(run_directory, "fixed")


def test_complete_manifest_rejects_unreproducible_latency(tmp_path: Path) -> None:
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    artifact = run_directory / shadow.BATCH_TIMINGS_NAME
    timings = {
        "unit": "seconds", "batch_size": shadow.BATCH_SIZE, "rows": 2,
        "samples_by_arm": {arm: [0.01] for arm in shadow.MODEL_ARMS},
    }
    digest = spike.atomic_write_json(artifact, timings)
    manifest = {
        "status": "complete", "config_sha256": "fixed",
        "artifacts": {
            "features": {"path": artifact.name, "sha256": digest},
            "scores": {"path": artifact.name, "sha256": digest},
            "batch_timings": {"path": artifact.name, "sha256": digest},
        },
        "summary": {"rows": 2, "batch_latency": {arm: {"batch_count": 0}
                                                  for arm in shadow.MODEL_ARMS}},
    }
    spike.atomic_write_json(run_directory / "manifest.json", manifest)
    with pytest.raises(ValueError, match="do not reproduce"):
        shadow.complete_manifest(run_directory, "fixed")


def test_batch_percentile_semantics() -> None:
    batch_seconds = [0.01, 0.02, 0.03, 0.04, 0.05,
                     0.06, 0.07, 0.08, 0.09, 0.1]
    assert shadow.percentile_nearest(batch_seconds, 0.5) == 0.05
    assert shadow.percentile_nearest(batch_seconds, 0.95) == 0.1
    with pytest.raises(ValueError):
        shadow.percentile_nearest([], 0.5)
    with pytest.raises(ValueError):
        shadow.percentile_nearest(batch_seconds, 1.1)


def test_pinned_context_rejects_changed_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = {
        "data_manifest_text": shadow.DATA_MANIFEST_PATH.read_text(encoding="utf-8"),
        "comparison_text": shadow.COMPARISON_PATH.read_text(encoding="utf-8"),
        "code_sha256": {
            name: shadow.sha256_file(shadow.ROOT / name)
            for name in shadow.CODE_FILES
        },
    }
    manifest, comparison, run_directory, config_hash = shadow._verified_context(context)
    assert manifest["test_selection"]["rows"] == shadow.ROWS
    assert comparison["provenance"]["expanded_config_sha256"] == shadow.ARCHIVE_CONFIG_SHA256
    assert len(config_hash) == 64
    changed_context = {**context, "data_manifest_text": json.dumps(manifest)}
    with pytest.raises(ValueError, match="Pinned input"):
        shadow._verified_context(changed_context)
    original_hash = shadow.sha256_file
    changed_code_hash = "1" * 64
    changed_code = {**context["code_sha256"], "shadow_scoring.py": changed_code_hash}
    monkeypatch.setattr(
        shadow, "sha256_file",
        lambda path: changed_code_hash if path.name == "shadow_scoring.py"
        else original_hash(path),
    )
    _, _, changed_directory, changed_config_hash = shadow._verified_context({
        **context, "code_sha256": changed_code,
    })
    assert changed_config_hash != config_hash
    assert changed_directory != run_directory
