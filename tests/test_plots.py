"""Validation-only input checks for the ranking figures."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from plot_results import (
    CONTROL_MODELS, SEEDS, extract_diagnostic_plot_payload,
    extract_plot_payload, extract_scale_plot_payload,
)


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


@pytest.fixture(name="scale_records")
def scale_records_fixture(source_results: tuple[dict, dict]) -> tuple[dict, dict, dict]:
    _, control = source_results
    sampling = json.loads((RESULTS / "train_3m_sampling.json").read_text())
    configuration = {
        "original_evaluation_rows_sha256": sampling["original_evaluation_rows_sha256"],
        "original_sample_gzip_sha256": control["sample_sha256"],
        "source_revision": control["source_revision"],
        "source_gzip_sha256": sampling["source_gzip_sha256"],
        "split_boundaries_seconds": control["split_boundaries_seconds"],
        "checkpoint_selection": control["hyperparameters"]["selection"],
        "seeds": control["seeds"],
        "features": control["features"],
        "model_recipes": {
            name: model["training_loss"] for name, model in control["models"].items()
        },
        "hyperparameters": {
            name: setting for name, setting in control["hyperparameters"].items()
            if name != "selection"
        },
        "splits": {
            "train": {"rows": sampling["expanded_train_rows"]},
            "validation": control["splits"]["validation"],
            "test": control["splits"]["test"],
        },
    }
    configuration_sha256 = hashlib.sha256(
        json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = {"config_sha256": configuration_sha256, "config": configuration}
    summary = {
        "models": copy.deepcopy(control["models"]),
        "primary_comparison": "validation joint average_precision",
    }
    status = {
        "status": "complete",
        "config_sha256": configuration_sha256,
        "summary_sha256": "synthetic-summary-hash",
        "completed_runs": [
            f"{model_name}_seed_{seed}"
            for model_name in CONTROL_MODELS for seed in SEEDS
        ],
    }
    return control, sampling, {"status": status, "manifest": manifest, "summary": summary}


def test_scale_payload_uses_only_fixed_validation_scores(
    scale_records: tuple[dict, dict, dict],
) -> None:
    control, sampling, spike_record = scale_records
    payload = extract_scale_plot_payload(
        control, sampling, spike_record, "synthetic-summary-hash"
    )
    assert len(payload) == 10
    assert {row["train_rows"] for row in payload} == {699999, 3000000}
    assert "test_joint" not in repr(payload)
    assert all(set(row["metrics"]) == {"average_precision", "log_loss"} for row in payload)

    changed_record = copy.deepcopy(spike_record)
    changed_record["summary"]["models"]["mmoe_3_experts"]["runs"]["42"]["test_joint"] = {
        "average_precision": 0.99
    }
    assert extract_scale_plot_payload(
        control, sampling, changed_record, "synthetic-summary-hash"
    ) == payload


def test_scale_payload_rejects_incomplete_and_mismatched_records(
    scale_records: tuple[dict, dict, dict],
) -> None:
    control, sampling, spike_record = scale_records
    incomplete = copy.deepcopy(spike_record)
    incomplete["status"]["status"] = "in_progress"
    with pytest.raises(ValueError, match="incomplete"):
        extract_scale_plot_payload(
            control, sampling, incomplete, "synthetic-summary-hash"
        )

    changed_sampling = copy.deepcopy(sampling)
    changed_sampling["original_evaluation_rows_sha256"] = "different"
    with pytest.raises(ValueError, match="evaluation fingerprint"):
        extract_scale_plot_payload(
            control, changed_sampling, spike_record, "synthetic-summary-hash"
        )

    changed_record = copy.deepcopy(spike_record)
    changed_record["manifest"]["config"]["checkpoint_selection"] = "minimum click plus joint BCE"
    changed_sha256 = hashlib.sha256(
        json.dumps(changed_record["manifest"]["config"], sort_keys=True, separators=(",", ":"))
        .encode("utf-8")
    ).hexdigest()
    changed_record["manifest"]["config_sha256"] = changed_sha256
    changed_record["status"]["config_sha256"] = changed_sha256
    with pytest.raises(ValueError, match="checkpoint rule"):
        extract_scale_plot_payload(
            control, sampling, changed_record, "synthetic-summary-hash",
        )

    changed_record = copy.deepcopy(spike_record)
    changed_record["summary"]["models"]["mmoe_3_experts"]["aggregate"]["validation_joint"][
        "average_precision"
    ]["mean"] += 0.01
    with pytest.raises(ValueError, match="mean differs"):
        extract_scale_plot_payload(
            control, sampling, changed_record, "synthetic-summary-hash"
        )


@pytest.fixture(name="diagnostic_records")
def diagnostic_records_fixture() -> tuple[dict, dict, dict, dict, dict[str, str]]:
    diagnosis = json.loads((RESULTS / "spike_3m_diagnostics.json").read_text())
    status = json.loads((RESULTS / "spike_3m_status.json").read_text())
    run_directory = RESULTS / "spike_3m" / status["config_sha256"][:16]
    manifest_path = run_directory / "manifest.json"
    summary_path = run_directory / "summary.json"
    index_path = run_directory / "index.json"
    evaluation_path = run_directory / "evaluation_rows.tsv.gz"
    hashes = {
        "analysis_code": hashlib.sha256(
            (RESULTS.parent / "diagnose_spike.py").read_bytes()
        ).hexdigest(),
        "manifest": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "summary": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        "index": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        "evaluation_context": hashlib.sha256(evaluation_path.read_bytes()).hexdigest(),
    }
    return (
        diagnosis, status, json.loads(manifest_path.read_text()),
        json.loads(index_path.read_text()), hashes,
    )


def test_diagnostic_payload_uses_saved_validation_only(
    diagnostic_records: tuple[dict, dict, dict, dict, dict[str, str]],
) -> None:
    diagnosis, status, manifest, index, hashes = diagnostic_records
    payload = extract_diagnostic_plot_payload(diagnosis, status, manifest, index, hashes)

    assert payload["rows"] == 150001
    assert payload["positives"] == 7217
    assert len(payload["models"]) == 5
    assert len(payload["curves"]) == 6
    assert payload["pair_differences"] == {
        "1_percent": [5, 17, -31], "5_percent": [2, 11, -8],
    }
    assert "test_joint" not in repr(payload)
    assert "test_scope" not in repr(payload)


def test_diagnostic_payload_rejects_incomplete_or_altered_inputs(
    diagnostic_records: tuple[dict, dict, dict, dict, dict[str, str]],
) -> None:
    diagnosis, status, manifest, index, hashes = diagnostic_records
    incomplete_status = copy.deepcopy(status)
    incomplete_status["status"] = "in_progress"
    with pytest.raises(ValueError, match="incomplete"):
        extract_diagnostic_plot_payload(
            diagnosis, incomplete_status, manifest, index, hashes,
        )

    changed_hashes = dict(hashes)
    changed_hashes["summary"] = "changed"
    with pytest.raises(ValueError, match="summary_sha256"):
        extract_diagnostic_plot_payload(
            diagnosis, status, manifest, index, changed_hashes,
        )

    changed_diagnosis = copy.deepcopy(diagnosis)
    changed_diagnosis["validation"]["models"]["mmoe_3_experts"]["runs"]["42"][
        "top_k"
    ]["1_percent"]["positives_captured"] += 1
    with pytest.raises(ValueError, match="capture differs from counts"):
        extract_diagnostic_plot_payload(
            changed_diagnosis, status, manifest, index, hashes,
        )

    missing_curves = copy.deepcopy(diagnosis)
    missing_curves["validation"]["display_curves"].pop("direct_joint_mlp_seed_44")
    with pytest.raises(ValueError, match="display curves differ"):
        extract_diagnostic_plot_payload(
            missing_curves, status, manifest, index, hashes,
        )

    changed_ap = copy.deepcopy(diagnosis)
    changed_ap["validation"]["models"]["mmoe_3_experts"]["aggregate"][
        "average_precision"
    ]["mean"] += 0.01
    with pytest.raises(ValueError, match="AP summary differs"):
        extract_diagnostic_plot_payload(
            changed_ap, status, manifest, index, hashes,
        )
