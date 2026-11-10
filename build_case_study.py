"""Build the standalone case study from archived experiment artifacts."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUN = Path("results/spike_3m/16367838e41322d7")
INPUTS = {
    "audit": Path("results/source_validity_audit.json"),
    "sampling": Path("results/train_3m_sampling.json"),
    "pilot": Path("results/pilot_1m_single_task_control.json"),
    "manifest": RUN / "manifest.json",
    "summary": RUN / "summary.json",
    "index": RUN / "index.json",
    "interpretation": RUN / "interpretation.json",
    "diagnostics": Path("results/spike_3m_diagnostics.json"),
}
FIGURES = {
    "scale": Path("results/validation_scale_spike.png"),
    "topk": Path("results/validation_topk_capture.png"),
    "calibration": Path("results/validation_pr_calibration.png"),
    "control": Path("results/validation_single_task_control.png"),
}
MODEL_NAMES = {
    "linear_two_head": "Linear · two heads",
    "shared_bottom": "Shared bottom",
    "mmoe_3_experts": "MMoE · three experts",
    "shared_bottom_joint_only": "Shared bottom · joint only",
    "direct_joint_mlp": "Direct joint MLP",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_sources(root: Path = ROOT) -> dict:
    return {name: json.loads((root / path).read_text(encoding="utf-8"))
            for name, path in INPUTS.items()}


def require_match(*values: object) -> None:
    if any(value != values[0] for value in values[1:]):
        raise ValueError(f"Archive identity mismatch: {values!r}")


def assemble_payload(sources: dict, root: Path = ROOT) -> dict:
    audit = sources["audit"]
    sampling = sources["sampling"]
    pilot = sources["pilot"]
    manifest = sources["manifest"]
    summary = sources["summary"]
    index = sources["index"]
    interpretation = sources["interpretation"]
    diagnostics = sources["diagnostics"]
    config = manifest["config"]
    provenance = diagnostics["provenance"]
    validation = diagnostics["validation"]

    require_match(audit["source_gzip_sha256"], sampling["source_gzip_sha256"],
                  config["source_gzip_sha256"])
    require_match(audit["source_revision"], sampling["source_revision"],
                  pilot["source_revision"], config["source_revision"],
                  provenance["source_revision"])
    require_match(audit["source_url"], sampling["source_url"])
    require_match(audit["feature_inputs"], sampling["feature_inputs"],
                  pilot["features"], config["features"], provenance["features"])
    require_match(sampling["original_sample_gzip_sha256"], pilot["sample_sha256"],
                  config["original_sample_gzip_sha256"])
    require_match(sampling["additional_train_gzip_sha256"],
                  config["additional_train_gzip_sha256"])
    require_match(sampling["original_evaluation_rows_sha256"],
                  config["original_evaluation_rows_sha256"])
    require_match(sampling["sampling_code_sha256"], config["sampling_code_sha256"])
    require_match(audit["audit_code_sha256"], config["source_audit_code_sha256"])
    require_match(manifest["config_sha256"], index["config_sha256"],
                  interpretation["config_sha256"], provenance["run_config_sha256"])
    require_match(manifest["evaluation_rows_tsv_gzip_sha256"],
                  provenance["evaluation_context_sha256"])
    require_match(sha256(root / INPUTS["manifest"]), provenance["manifest_sha256"],
                  interpretation["target_manifest_sha256"])
    require_match(sha256(root / INPUTS["summary"]), provenance["summary_sha256"])
    require_match(sha256(root / INPUTS["index"]), provenance["index_sha256"])
    require_match(provenance["input_artifact_hashes"], index["completed"])
    require_match(sampling["expanded_train_rows"], config["splits"]["train"]["rows"])
    require_match(sampling["original_evaluation_rows"],
                  config["splits"]["validation"]["rows"]
                  + config["splits"]["test"]["rows"])
    require_match(validation["rows"], config["splits"]["validation"]["rows"])
    require_match(validation["positives"],
                  config["splits"]["validation"]["joint_positive"])
    require_match(set(MODEL_NAMES), set(pilot["models"]), set(summary["models"]),
                  set(validation["models"]), set(config["model_recipes"]))
    require_match(sorted(config["seeds"]), [42, 43, 44])
    require_match(provenance["fractions"], [0.01, 0.05])
    if audit["source_rows"] != sampling["source_rows_scanned"]:
        raise ValueError("Source row count mismatch")
    for run_name, archive in index["completed"].items():
        metrics = archive["metrics"]
        metrics_path = root / RUN / metrics["path"]
        if metrics_path.parent != root / RUN or sha256(metrics_path) != metrics["sha256"]:
            raise ValueError(f"Run metrics hash mismatch: {run_name}")

    models = {}
    for model_key, name in MODEL_NAMES.items():
        earlier = pilot["models"][model_key]["aggregate"]["validation_joint"]
        later = summary["models"][model_key]["aggregate"]["validation_joint"]
        measured = validation["models"][model_key]
        for metric in ("average_precision", "log_loss"):
            if abs(later[metric]["mean"] - measured["aggregate"][metric]["mean"]) > 1e-12:
                raise ValueError(f"Summary and diagnostics differ: {model_key} {metric}")
        models[model_key] = {
            "name": name,
            "recipe": config["model_recipes"][model_key],
            "pilot": {metric: earlier[metric]["mean"]
                      for metric in ("average_precision", "log_loss")},
            "spike": {metric: later[metric]["mean"] for metric in (
                "average_precision", "log_loss", "brier_score", "ece_10_bins")},
            "mean": {budget: {
                metric: measured["aggregate"][budget][metric]["mean"]
                for metric in ("recall", "precision", "lift_vs_prevalence")}
                     for budget in ("1_percent", "5_percent")},
            "runs": {seed: {
                "ap": run["average_precision"],
                "log_loss": run["log_loss"],
                "top_k": {budget: run["top_k"][budget]
                          for budget in ("1_percent", "5_percent")},
            } for seed, run in measured["runs"].items()},
        }

    cohorts = {}
    for cohort_key, support in validation["cohort_support"].items():
        cohorts[cohort_key] = {
            "rows": support["rows"],
            "positives": support["positives"],
            "models": {model_key: {
                seed: validation["models"][model_key]["runs"][seed]
                ["cohorts"][cohort_key]["top_5_percent"]
                for seed in ("42", "43", "44")
            } for model_key in ("mmoe_3_experts", "direct_joint_mlp")},
        }

    return {
        "source": {"rows": audit["source_rows"], "revision": audit["source_revision"],
                   "url": audit["source_url"], "sha256": audit["source_gzip_sha256"]},
        "sample": {"train_earlier": sampling["original_train_rows"],
                   "train_later": sampling["expanded_train_rows"],
                   "validation": validation["rows"], "test": config["splits"]["test"]["rows"],
                   "positives": validation["positives"], "prevalence": validation["prevalence"]},
        "features": config["features"],
        "excluded": audit["excluded_source_fields"],
        "label": config["label_definition"],
        "hyperparameters": config["hyperparameters"],
        "selection_rule": interpretation["checkpoint_selection_clarification"]["effective_rule"],
        "seeds": config["seeds"],
        "models": models,
        "cohorts": cohorts,
        "campaign_support": provenance["campaign_eligibility"],
        "provenance": {
            "config_sha256": manifest["config_sha256"],
            "manifest_sha256": provenance["manifest_sha256"],
            "summary_sha256": provenance["summary_sha256"],
            "diagnostics_sha256": sha256(root / INPUTS["diagnostics"]),
            "evaluation_sha256": provenance["evaluation_context_sha256"],
            "original_sample_sha256": sampling["original_sample_gzip_sha256"],
            "additional_train_sha256": sampling["additional_train_gzip_sha256"],
            "top_k_rule": provenance["top_k_rule"],
        },
    }


def render(root: Path = ROOT) -> str:
    payload = assemble_payload(load_sources(root), root)
    template = (root / "case_study_template.html").read_text(encoding="utf-8")
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e")
    replacements = {"__CASE_DATA__": encoded}
    replacements.update({f"__FIGURE_{name.upper()}__":
                         base64.b64encode((root / path).read_bytes()).decode("ascii")
                         for name, path in FIGURES.items()})
    for marker, content in replacements.items():
        if template.count(marker) != 1:
            raise ValueError(f"Template marker missing or repeated: {marker}")
        template = template.replace(marker, content)
    return template


def main() -> None:
    (ROOT / "case_study.html").write_text(render(), encoding="utf-8")


if __name__ == "__main__":
    main()
