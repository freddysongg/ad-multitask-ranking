"""Replay synthetic conversion-report delivery against saved shadow scores."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import modal

import feedback_replay as prior
import shadow_scoring as shadow
import spike
from seven_day_train import HORIZON_SECONDS, sha256_file

ROOT = Path(__file__).resolve().parent
RESULT_PATH = ROOT / "results" / "feedback_delivery_replay.json"
PLOT_PATH = ROOT / "results" / "feedback_delivery_replay.png"
PRIOR_RESULT_SHA256 = "9b14a19eaf64fe73b89c699732a94e85368e50530d559697f15df7f6a37afe3f"
DELIVERY_DELAY_SECONDS = 86_400
CUTOFFS = (3_023_999, 3_196_799, 3_362_399)
PENDING = 0
POSITIVE = 1
NEGATIVE = 2
CPU_CORES = 2.0
MEMORY_MIB = 8192
TIMEOUT_SECONDS = 900

app = modal.App("ad-multitask-ranking-feedback-delivery-replay")
volume = modal.Volume.from_name("ad-multitask-ranking-data")
image = prior.image.add_local_python_source("feedback_replay")


@dataclass(frozen=True)
class ConversionReport:
    report_id: int
    conversion_timestamp: int
    arrival_timestamp: int
    linked_impression_indices: tuple[int, ...]


def project_conversion_reports(
    source_path: Path, expected_hash: str, expected_schema: list[str],
    impression_timestamps: list[int],
) -> tuple[list[ConversionReport], dict[str, int]]:
    """Reconstruct one report per observed conversion identity in frozen rows."""
    spike.verify_artifact(source_path, expected_hash)
    linked_indices: dict[tuple[str, str, int], list[int]] = defaultdict(list)
    row_count = 0
    positive_rows = 0
    with gzip.open(source_path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if reader.fieldnames != expected_schema:
            raise ValueError("Feedback source schema changed")
        for row_count, record in enumerate(reader, start=1):
            if (None in record or any(field is None for field in record.values())
                    or row_count > len(impression_timestamps)
                    or int(record["timestamp"]) != impression_timestamps[row_count - 1]):
                raise ValueError("Feedback row order or width changed")
            if record["conversion"] != "1":
                continue
            conversion_timestamp = int(record["conversion_timestamp"])
            if (record["click"] != "1" or not record["uid"]
                    or record["conversion_id"] == "-1"
                    or conversion_timestamp < impression_timestamps[row_count - 1]):
                raise ValueError("Positive conversion cannot form a feedback report")
            identity = (record["uid"], record["conversion_id"],
                        conversion_timestamp)
            linked_indices[identity].append(row_count - 1)
            positive_rows += 1
    if row_count != len(impression_timestamps) or not linked_indices:
        raise ValueError("Feedback source row count or conversion events changed")
    reports = [
        ConversionReport(report_id, identity[2], identity[2] + DELIVERY_DELAY_SECONDS,
                         tuple(indices))
        for report_id, (identity, indices) in enumerate(linked_indices.items())
    ]
    reports.sort(key=lambda report: (report.arrival_timestamp, report.report_id))
    fanout_sizes = [len(report.linked_impression_indices) for report in reports]
    return reports, {
        "positive_conversion_rows": positive_rows,
        "unique_conversion_reports": len(reports),
        "reports_linked_to_multiple_impressions": sum(size > 1 for size in fanout_sizes),
        "max_impressions_per_report": max(fanout_sizes),
    }


def apply_report(
    report: ConversionReport, impression_timestamps: list[int], states: bytearray,
) -> tuple[int, int, int]:
    newly_positive = eligible_links = ineligible_links = 0
    for index in report.linked_impression_indices:
        if not 0 <= index < len(states):
            raise ValueError("Feedback report references an unknown impression")
        delay = report.conversion_timestamp - impression_timestamps[index]
        if not 0 <= delay <= HORIZON_SECONDS:
            ineligible_links += 1
            continue
        eligible_links += 1
        if states[index] == NEGATIVE:
            raise ValueError("Eligible feedback arrived after label closure")
        if states[index] == PENDING:
            states[index] = POSITIVE
            newly_positive += 1
    return newly_positive, eligible_links, ineligible_links


def replay_delivery(
    impression_timestamps: list[int], reports: list[ConversionReport],
    cutoffs: tuple[int, ...],
) -> tuple[list[dict[str, int]], list[bytes]]:
    """Apply reports before equal-time closure, preserving pending state."""
    if (not impression_timestamps or not cutoffs
            or tuple(sorted(set(cutoffs))) != cutoffs
            or any(timestamp < 0 for timestamp in impression_timestamps)):
        raise ValueError("Feedback replay timestamps or cutoffs are invalid")
    ordered_reports = sorted(reports, key=lambda report: (
        report.arrival_timestamp, report.report_id
    ))
    total_unique_reports = len({report.report_id for report in ordered_reports})
    closures = sorted((timestamp + HORIZON_SECONDS + DELIVERY_DELAY_SECONDS,
                       index) for index, timestamp in enumerate(impression_timestamps))
    states = bytearray(len(impression_timestamps))
    seen_reports: dict[int, ConversionReport] = {}
    report_cursor = closure_cursor = known_positive = closed_negative = 0
    duplicate_deliveries = ineligible_links = eligible_links = 0
    snapshots: list[dict[str, int]] = []
    state_snapshots: list[bytes] = []
    for cutoff in cutoffs:
        while True:
            report_time = (ordered_reports[report_cursor].arrival_timestamp
                           if report_cursor < len(ordered_reports) else float("inf"))
            closure_time = (closures[closure_cursor][0]
                            if closure_cursor < len(closures) else float("inf"))
            if min(report_time, closure_time) > cutoff:
                break
            if report_time <= closure_time:
                report = ordered_reports[report_cursor]
                report_cursor += 1
                prior_report = seen_reports.get(report.report_id)
                if prior_report is not None:
                    if prior_report != report:
                        raise ValueError("Conflicting duplicate feedback report")
                    duplicate_deliveries += 1
                    continue
                seen_reports[report.report_id] = report
                new_positives, new_eligible, new_ineligible = apply_report(
                    report, impression_timestamps, states
                )
                known_positive += new_positives
                eligible_links += new_eligible
                ineligible_links += new_ineligible
            else:
                _, index = closures[closure_cursor]
                closure_cursor += 1
                if states[index] == PENDING:
                    states[index] = NEGATIVE
                    closed_negative += 1
        mature_positive = closure_cursor - closed_negative
        snapshots.append({
            "cutoff_seconds_inclusive": cutoff,
            "pending_rows": len(states) - known_positive - closed_negative,
            "known_positive_rows": known_positive,
            "closed_negative_rows": closed_negative,
            "mature_rows": closure_cursor,
            "mature_positive_rows": mature_positive,
            "known_positive_before_maturity_rows": known_positive - mature_positive,
            "unique_reports_delivered": len(seen_reports),
            "reports_not_yet_delivered": total_unique_reports - len(seen_reports),
            "duplicate_deliveries_ignored": duplicate_deliveries,
            "eligible_links_delivered": eligible_links,
            "out_of_window_links_ignored": ineligible_links,
        })
        state_snapshots.append(bytes(states))
    return snapshots, state_snapshots


def verify_reference_parity(
    impression_timestamps: list[int], true_labels: list[int],
    scores: dict[str, list[float]],
    replay: tuple[list[dict[str, int]], list[bytes]], reference: dict,
) -> None:
    snapshots, state_snapshots = replay
    if (reference["full_maturity_archive_parity"] != "passed"
            or len(snapshots) != len(state_snapshots)
            or len(snapshots) != len(reference["cutoffs"])):
        raise ValueError("Saved feedback comparison is incomplete")
    for snapshot, states, expected in zip(
        snapshots, state_snapshots, reference["cutoffs"]
    ):
        derived_labels = [int(state == POSITIVE) for state in states]
        mature = prior.summarize_cutoffs(
            impression_timestamps, derived_labels, scores,
            (snapshot["cutoff_seconds_inclusive"] - DELIVERY_DELAY_SECONDS,),
        )[0]
        if (snapshot["mature_rows"] != expected["mature_rows"]
                or snapshot["mature_positive_rows"] != expected["joint7_positive_rows"]
                or mature["mature_rows"] != expected["mature_rows"]
                or mature["joint7_positive_rows"] != expected["joint7_positive_rows"]
                or mature["quality_on_mature_rows"] != expected["quality_on_mature_rows"]):
            raise ValueError("Delivered labels differ from frozen mature-cohort metrics")
    if snapshots[-1]["pending_rows"] != 0 or [int(state == POSITIVE)
                                              for state in state_snapshots[-1]] != true_labels:
        raise ValueError("Final delivered labels differ from frozen joint7 labels")


def plot_states(snapshots: list[dict[str, int]]) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 4.5))
    positions = list(range(len(snapshots)))
    pending = [point["pending_rows"] for point in snapshots]
    positive = [point["known_positive_rows"] for point in snapshots]
    negative = [point["closed_negative_rows"] for point in snapshots]
    axis.bar(positions, pending, label="Pending")
    axis.bar(positions, positive, bottom=pending, label="Positive known")
    axis.bar(positions, negative,
             bottom=[pending[index] + positive[index] for index in positions],
             label="Negative closed")
    axis.set_xticks(positions, [
        f"Day {point['cutoff_seconds_inclusive'] / prior.DAY_SECONDS:.1f}\n"
        f"{point['mature_rows']:,} mature"
        for point in snapshots
    ])
    axis.set_ylabel("Logged impressions")
    axis.set_title("Synthetic one-day report delay; fixed saved predictions")
    axis.set_xlabel(
        "Elapsed days since dataset timestamp 0\n"
        "Not calendar dates or observed reporting latency"
    )
    axis.legend()
    figure.tight_layout()
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=150)
    plt.close(figure)
    return output.getvalue()


def build_result(
    snapshots: list[dict[str, int]], projection: dict[str, int],
    status: dict, code_hashes: dict[str, str],
) -> dict:
    protocol = {
        "target": "joint7",
        "delivery_delay_seconds": DELIVERY_DELAY_SECONDS,
        "maturity_horizon_seconds_inclusive": HORIZON_SECONDS,
        "cutoffs_seconds_inclusive": list(CUTOFFS),
        "same_time_order": "conversion report before unresolved-label closure",
    }
    return {
        "status": "complete",
        "scope": "synthetic conversion-report delivery over frozen logged impressions",
        "rows": status["rows"],
        "protocol": protocol,
        "protocol_sha256": hashlib.sha256(
            json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "conversion_report_projection": projection,
        "cutoffs": snapshots,
        "full_maturity_label_and_metric_parity": "passed",
        "provenance": {
            "source_sha256": status["source_sha256"],
            "shadow_status_sha256": prior.STATUS_SHA256,
            "shadow_manifest_sha256": status["manifest_sha256"],
            "feature_snapshot_sha256": status["feature_snapshot_sha256"],
            "scores_sha256": status["scores_sha256"],
            "previous_feedback_report_sha256": PRIOR_RESULT_SHA256,
            "code_sha256": code_hashes,
        },
        "resource_request": {"cpu_cores": CPU_CORES, "memory_mib": MEMORY_MIB,
                             "timeout_seconds": TIMEOUT_SECONDS},
        "limits": [
            "Reports are reconstructed from finalized Criteo rows, not an independent event log.",
            "One-day arrival delay is synthetic; actual reporting and ingestion "
            "latency are unknown.",
            "Click timestamps are unavailable, so this does not replay CTR feedback.",
            "All joint7 labels can close before later out-of-window conversion "
            "reports arrive.",
            "Saved scores and opened logged impressions do not establish online "
            "or future-period lift.",
            "Publisher-defined negative outcome completeness remains unverified.",
        ],
    }


@app.function(image=image, cpu=CPU_CORES, memory=MEMORY_MIB,
              timeout=TIMEOUT_SECONDS, volumes={"/data": volume})
def run_remote(context: dict[str, object]) -> tuple[dict, bytes]:
    import torch

    torch.set_num_threads(2)
    status, data_manifest, comparison = prior.verified_context(context)
    if sha256_file(ROOT / "feedback_delivery_replay.py") != context["delivery_code_sha256"]:
        raise ValueError("Delivery replay code changed in transit")
    if hashlib.sha256(context["previous_feedback_text"].encode("utf-8")).hexdigest() != (
        PRIOR_RESULT_SHA256
    ):
        raise ValueError("Previous feedback report changed")
    reference = json.loads(context["previous_feedback_text"])
    if (reference["provenance"]["source_sha256"] != status["source_sha256"]
            or reference["provenance"]["scores_sha256"] != status["scores_sha256"]):
        raise ValueError("Previous feedback report uses another shadow sample")

    manifest_path = prior.RUN_DIRECTORY / "manifest.json"
    spike.verify_artifact(manifest_path, status["manifest_sha256"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["status"] != "complete"
            or manifest["config_sha256"] != status["config_sha256"]
            or manifest["summary"] != {key: content for key, content in status.items()
                                       if key != "manifest_sha256"}
            or set(manifest["artifacts"]) != {"features", "scores", "batch_timings"}):
        raise ValueError("Shadow manifest and status differ")
    artifacts = {name: prior.verified_relative_path(prior.RUN_DIRECTORY, artifact)
                 for name, artifact in manifest["artifacts"].items()}
    if (manifest["artifacts"]["features"]["sha256"]
            != status["feature_snapshot_sha256"]
            or manifest["artifacts"]["scores"]["sha256"] != status["scores_sha256"]):
        raise ValueError("Shadow artifact hashes differ")
    archive_index_path = shadow.ARCHIVE_ROOT / "index.json"
    spike.verify_artifact(
        archive_index_path, comparison["provenance"]["expanded_archive_index_sha256"]
    )
    archive_index = json.loads(archive_index_path.read_text(encoding="utf-8"))
    if (archive_index["status"] != "complete"
            or archive_index["config_sha256"] != shadow.ARCHIVE_CONFIG_SHA256):
        raise ValueError("Archived model index changed")
    vocabularies = {}
    for arm in shadow.MODEL_ARMS:
        model_artifacts = archive_index["completed"][f"{arm}_seed_{shadow.SEED}"]
        metrics_path = prior.verified_relative_path(
            shadow.ARCHIVE_ROOT, model_artifacts["metrics"]
        )
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        checkpoint = model_artifacts["checkpoint"]
        if (metrics["arm"] != arm or metrics["seed"] != shadow.SEED
                or metrics["config_sha256"] != shadow.ARCHIVE_CONFIG_SHA256
                or checkpoint["sha256"] != status["checkpoint_sha256"][arm]):
            raise ValueError("Archived model identity changed")
        vocabularies[arm] = prior.read_vocabulary(
            prior.verified_relative_path(shadow.ARCHIVE_ROOT, checkpoint),
            checkpoint["sha256"], arm, metrics["selected_epoch"],
        )
    selection = data_manifest["test_selection"]
    timestamps, true_labels, daily = prior.read_source_and_features(
        (shadow.SOURCE_PATH, selection["gzip_sha256"], selection["schema"]),
        (artifacts["features"], status["feature_snapshot_sha256"]),
        vocabularies, prior.ROWS,
    )
    prior.verify_daily_totals(daily, status)
    scores = prior.read_scores(artifacts["scores"], status["scores_sha256"],
                               prior.ROWS, timestamps, daily)
    reports, projection = project_conversion_reports(
        shadow.SOURCE_PATH, selection["gzip_sha256"], selection["schema"], timestamps
    )
    snapshots, states = replay_delivery(timestamps, reports, CUTOFFS)
    verify_reference_parity(timestamps, true_labels, scores,
                            (snapshots, states), reference)
    code_hashes = dict(context["code_sha256"])
    code_hashes["feedback_delivery_replay.py"] = context["delivery_code_sha256"]
    result = build_result(snapshots, projection, status, code_hashes)
    return result, plot_states(snapshots)


@app.local_entrypoint()
def run() -> None:
    context = {
        "status_text": prior.STATUS_PATH.read_text(encoding="utf-8"),
        "data_manifest_text": prior.DATA_MANIFEST_PATH.read_text(encoding="utf-8"),
        "comparison_text": prior.COMPARISON_PATH.read_text(encoding="utf-8"),
        "previous_feedback_text": prior.RESULT_PATH.read_text(encoding="utf-8"),
        "code_sha256": {name: sha256_file(ROOT / name) for name in prior.CODE_FILES},
        "delivery_code_sha256": sha256_file(ROOT / "feedback_delivery_replay.py"),
    }
    result, plot = run_remote.remote(context)
    spike.atomic_write_json(RESULT_PATH, result)
    PLOT_PATH.write_bytes(plot)
    print(json.dumps({
        "status": result["status"],
        "mature_rows": [point["mature_rows"] for point in result["cutoffs"]],
        "full_maturity_label_and_metric_parity": result[
            "full_maturity_label_and_metric_parity"
        ],
    }, indent=2))
