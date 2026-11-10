"""Checks for the archived, standalone results explorer."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

import build_case_study


def embedded_snapshot(html: str) -> dict:
    match = re.search(r'<script id="case-data" type="application/json">(.*?)</script>', html)
    assert match is not None
    return json.loads(match.group(1))


def test_generated_case_study_is_deterministic_and_standalone() -> None:
    html = build_case_study.render()
    assert html == (build_case_study.ROOT / "case_study.html").read_text(encoding="utf-8")
    assert html == build_case_study.render()
    assert html.count("data:image/png;base64,") == len(build_case_study.FIGURES)
    assert "<script src=" not in html
    assert "fetch(" not in html
    assert "@import" not in html
    assert "url(http" not in html
    assert "src=\"http" not in html
    assert "What is configured / tuned here?" in html
    assert "They do not retrain, change weights" in html
    assert "not a new score" in html
    assert "not a fresh final holdout" in html


def test_embedded_values_are_archived_and_aggregate_only() -> None:
    payload = embedded_snapshot(build_case_study.render())
    sources = build_case_study.load_sources()
    config = sources["manifest"]["config"]
    validation = sources["diagnostics"]["validation"]
    assert payload["source"]["rows"] == 16_468_027
    assert payload["sample"] == {
        "train_earlier": 699_999,
        "train_later": 3_000_000,
        "validation": 150_001,
        "test": 150_000,
        "positives": 7_217,
        "prevalence": validation["prevalence"],
    }
    assert payload["features"] == config["features"]
    assert payload["label"] == config["label_definition"]
    assert payload["hyperparameters"] == config["hyperparameters"]
    assert set(payload["models"]) == set(config["model_recipes"])
    for model_key, model in payload["models"].items():
        pilot = sources["pilot"]["models"][model_key]["aggregate"]["validation_joint"]
        spike = sources["summary"]["models"][model_key]["aggregate"]["validation_joint"]
        assert model["pilot"]["average_precision"] == pilot["average_precision"]["mean"]
        assert model["pilot"]["log_loss"] == pilot["log_loss"]["mean"]
        assert model["spike"]["average_precision"] == spike["average_precision"]["mean"]
        assert model["spike"]["log_loss"] == spike["log_loss"]["mean"]
        for seed, run in model["runs"].items():
            for budget in ("1_percent", "5_percent"):
                assert run["top_k"][budget]["k"] == (1501 if budget == "1_percent" else 7501)
                archived_run = validation["models"][model_key]["runs"][seed]
                assert run["top_k"][budget]["positives_captured"] == archived_run[
                    "top_k"][budget]["positives_captured"]
    mmoe_ap = payload["models"]["mmoe_3_experts"]["spike"]["average_precision"]
    direct_ap = payload["models"]["direct_joint_mlp"]["spike"]["average_precision"]
    assert mmoe_ap > direct_ap
    for budget, expected in (("1_percent", [5, 17, -31]),
                             ("5_percent", [2, 11, -8])):
        actual = [
            payload["models"]["mmoe_3_experts"]["runs"][str(seed)]["top_k"][budget]
            ["positives_captured"]
            - payload["models"]["direct_joint_mlp"]["runs"][str(seed)]
            ["top_k"][budget]["positives_captured"]
            for seed in payload["seeds"]
        ]
        assert actual == expected
    assert payload["cohorts"]["seen_user_in_3m_train"]["rows"] == 60_050
    assert payload["cohorts"]["unseen_user_in_3m_train"]["rows"] == 89_951
    assert "uid" not in json.dumps(payload["models"])
    assert "conversion_id" not in json.dumps(payload["models"])
    assert "predictions" not in json.dumps(payload)
    assert all("campaigns" not in model for model in payload["models"].values())
    assert all("user" not in key for key in payload["models"])


def test_builder_rejects_source_and_hash_mismatches() -> None:
    sources = build_case_study.load_sources()
    changed_source = copy.deepcopy(sources)
    changed_source["sampling"]["source_gzip_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Archive identity mismatch"):
        build_case_study.assemble_payload(changed_source)

    changed_index = copy.deepcopy(sources)
    run_name = next(iter(changed_index["index"]["completed"]))
    changed_index["index"]["completed"][run_name]["metrics"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Archive identity mismatch"):
        build_case_study.assemble_payload(changed_index)


def test_builder_rejects_changed_metric_bytes(tmp_path: Path) -> None:
    sources = build_case_study.load_sources()
    for archive in sources["index"]["completed"].values():
        relative = build_case_study.RUN / archive["metrics"]["path"]
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((build_case_study.ROOT / relative).read_bytes())
    first_metrics = next(iter(sources["index"]["completed"].values()))["metrics"]["path"]
    (tmp_path / build_case_study.RUN / first_metrics).write_text("changed", encoding="utf-8")
    for name in ("manifest", "summary", "index"):
        relative = build_case_study.INPUTS[name]
        (tmp_path / relative).write_bytes((build_case_study.ROOT / relative).read_bytes())
    with pytest.raises(ValueError, match="Run metrics hash mismatch"):
        build_case_study.assemble_payload(sources, tmp_path)
