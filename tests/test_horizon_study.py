"""Fixed protocol and synthetic boundary checks for the horizon study."""

import csv
import io
import json

import numpy as np
import pytest

import holdout
import horizon_study as study
import seven_day_data
from train import FEATURE_FIELDS, Impression


def impression(delay: int, *, click: int = 1, conversion: int = 1) -> Impression:
    return Impression(
        timestamp=100, categories=("campaign", *["cat"] * 9), click=click,
        conversion=conversion, conversion_id="synthetic", uid="synthetic",
        conversion_timestamp=100 + delay,
    )


def test_joint_labels_are_nested_and_include_exact_boundaries() -> None:
    assert study.joint_label(impression(604_800), 604_800) == 1
    assert study.joint_label(impression(604_801), 604_800) == 0
    assert study.joint_label(impression(604_801), 2_592_000) == 1
    assert study.joint_label(impression(2_592_000), 2_592_000) == 1
    assert study.joint_label(impression(2_592_001), 2_592_000) == 0
    assert study.joint_label(impression(-1), 2_592_000) == 0
    assert study.joint_label(impression(100, click=0), 2_592_000) == 0
    assert study.joint_label(impression(100, conversion=0), 2_592_000) == 0
    with pytest.raises(ValueError, match="Horizon differs"):
        study.joint_label(impression(100), 86_400)


def test_protocol_pins_recipe_features_selection_and_decision() -> None:
    protocol_text = study.PROTOCOL_PATH.read_text(encoding="utf-8")
    protocol = study.validate_protocol(protocol_text)
    assert protocol["feature_fields"] == list(FEATURE_FIELDS)
    assert "uid" not in protocol["feature_fields"]
    assert "conversion_timestamp" not in protocol["feature_fields"]
    assert protocol["model"]["training"]["click_loss_weight"] == 1
    assert protocol["test_selection"]["seed"] == 2029
    assert protocol["decision"]["support_if"].startswith("both paired")
    altered = json.dumps({**protocol, "version": 2})
    with pytest.raises(ValueError, match="Protocol bytes differ"):
        study.validate_protocol(altered)


def test_source_lineage_accepts_pinned_manifest_shapes() -> None:
    protocol = study.validate_protocol(study.PROTOCOL_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(study.scale_data.RESULT_PATH.read_text(encoding="utf-8"))
    source_audit = json.loads(
        study.previous_data.SOURCE_AUDIT_PATH.read_text(encoding="utf-8")
    )
    sample_audit = json.loads(
        study.previous_data.SAMPLE_AUDIT_PATH.read_text(encoding="utf-8")
    )
    study.validate_source_lineage(protocol, manifest, source_audit, sample_audit)
    with pytest.raises(ValueError, match="lineage differs"):
        study.validate_source_lineage(
            protocol, manifest, source_audit, {**sample_audit, "sample_seed": 2029}
        )


def test_new_test_reservoir_is_deterministic_and_disjoint(monkeypatch) -> None:
    monkeypatch.setattr(study, "TEST_ROWS", 3)
    header = ["timestamp", "click"]
    raw = "timestamp\tclick\n" + "".join(
        f"{2_246_400 + index}\t0\n" for index in range(10)
    )
    excluded = {2, 4, 8}
    selection = holdout.HoldoutSelection(2_246_400, 3, 2029, 10)

    def select() -> tuple[list[tuple[int, list[str]]], int]:
        reader = csv.reader(io.StringIO(raw), delimiter="\t")
        return seven_day_data.select_fresh_test_rows(
            reader, header, excluded, selection
        )

    first, eligible = select()
    second, _ = select()
    assert first == second
    assert eligible == 7
    study.validate_selected_test(first, excluded, eligible, 7)
    with pytest.raises(ValueError, match="overlaps"):
        study.validate_selected_test(first, excluded | {first[0][0]}, eligible, 7)
    with pytest.raises(ValueError, match="changed size"):
        study.validate_selected_test(first, excluded, eligible, 8)


def test_test_selection_requires_all_validation_checkpoints() -> None:
    completed = {key: {} for key in study.RUN_KEYS}
    study.require_training_complete({"completed": completed, "status": "training_complete"})
    with pytest.raises(ValueError, match="precede test selection"):
        study.require_training_complete({"completed": {}, "status": "in_progress"})
    with pytest.raises(ValueError, match="precede test selection"):
        study.require_training_complete({"completed": completed, "status": "in_progress"})


def test_paired_bootstrap_uses_same_uid_draws_with_ties(monkeypatch) -> None:
    labels = {
        604_800: [1, 0, 0, 0, 0, 1],
        2_592_000: [1, 1, 0, 0, 1, 1],
    }
    scores = {}
    for horizon in study.HORIZONS:
        for arm in study.ARMS:
            for seed in study.LARGE_SEEDS:
                key = f"h{horizon // 86400}_{arm}_seed_{seed}"
                scores[key] = (
                    [0.9, 0.8, 0.1, 0.9, 0.8, 0.1]
                    if arm == "mmoe_3_experts" else [0.5] * 6
                )

    draws = iter((np.array([0, 0]), np.array([1, 1])))

    class FixedRng:
        def integers(self, high: int, *, size: int) -> np.ndarray:
            assert (high, size) == (2, 2)
            return next(draws)

    monkeypatch.setattr(np.random, "default_rng", lambda _seed: FixedRng())
    result = study.paired_horizon_bootstrap(
        labels, ["a", "a", "a", "b", "b", "b"], scores,
        replicates=2, seed=2029,
    )
    assert result["distinct_uids"] == 2
    assert result["seven_day_ap_gap_95_percentile_interval"] == pytest.approx(
        [1 / 60, 13 / 20]
    )
    assert result["thirty_day_ap_gap_95_percentile_interval"] == pytest.approx(
        [-7 / 96, 31 / 96]
    )
    assert result["interaction_ap_gap_95_percentile_interval"] == pytest.approx(
        [-157 / 480, -43 / 480]
    )
