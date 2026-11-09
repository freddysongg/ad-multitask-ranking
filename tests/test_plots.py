"""Validation-only input checks for the ranking figures."""

import copy
import json
from pathlib import Path

import pytest

from plot_results import extract_plot_payload


RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.fixture(name="source_results")
def source_results_fixture() -> tuple[dict, dict]:
    """Load the saved experiments used to render the figures."""
    curve = json.loads((RESULTS / "pilot_1m_learning_curve.json").read_text())
    control = json.loads((RESULTS / "pilot_1m_single_task_control.json").read_text())
    return curve, control


def test_payload_contains_only_validation_metrics(source_results: tuple[dict, dict]) -> None:
    curve, control = source_results
    payload = extract_plot_payload(curve, control)

    assert len(payload["curve"]) == 12
    assert len(payload["control"]) == 5
    assert "test_joint" not in repr(payload)
    assert "train_joint" not in repr(payload)
    assert set(payload["curve"][0]["metrics"]) == {"average_precision", "log_loss"}

    changed_curve = copy.deepcopy(curve)
    changed_control = copy.deepcopy(control)
    changed_curve["points"]["70000"]["models"]["linear_two_head"]["runs"]["42"][
        "test_joint"
    ]["average_precision"] = 0.999
    changed_control["models"]["direct_joint_mlp"]["aggregate"]["test_joint"][
        "log_loss"
    ]["mean"] = 0.001
    assert extract_plot_payload(changed_curve, changed_control) == payload


def test_rejects_mismatched_sample(source_results: tuple[dict, dict]) -> None:
    curve, control = source_results
    control["sample_sha256"] = "different"
    with pytest.raises(ValueError, match="different sampled impressions"):
        extract_plot_payload(curve, control)


def test_rejects_mismatched_full_train_split(source_results: tuple[dict, dict]) -> None:
    curve, control = source_results
    control["splits"]["train"]["rows"] -= 1
    with pytest.raises(ValueError, match="training splits differ"):
        extract_plot_payload(curve, control)


def test_rejects_incorrect_validation_summary(source_results: tuple[dict, dict]) -> None:
    curve, control = source_results
    control["models"]["mmoe_3_experts"]["aggregate"]["validation_joint"][
        "average_precision"
    ]["sample_sd"] = 0.0
    with pytest.raises(ValueError, match="mean differs|SD differs"):
        extract_plot_payload(curve, control)


def test_rejects_selection_rule_drift(source_results: tuple[dict, dict]) -> None:
    curve, control = source_results
    curve["points"]["350000"]["hyperparameters"]["selection"] = (
        "minimum validation joint BCE (LogLoss)"
    )
    with pytest.raises(ValueError, match="historical checkpoint rule"):
        extract_plot_payload(curve, control)
