"""Trace scored logged impressions into synthetic delayed conversion feedback."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

import feedback_delivery_replay as delivery
import rank_candidates as ranking
import shadow_scoring as shadow
import spike
from seven_day_train import HORIZON_SECONDS, joint7_label, sha256_file
from train import FEATURE_FIELDS, parse_impression

ROOT = Path(__file__).resolve().parent
RESULT_PATH = ROOT / "results" / "score_feedback_trace.json"
PLOT_PATH = ROOT / "results" / "score_feedback_trace.png"
DATA_MANIFEST_PATH = ROOT / "results" / "seven_day_scale_data_manifest.json"
FIXTURE_PER_GROUP = 4
GROUPS = ("positive", "clicked_negative", "unclicked_negative")
TRACE_CODE_FILES = ("score_feedback_trace.py", "feedback_delivery_replay.py",
                    "feedback_replay.py")
CPU_CORES = 2.0
MEMORY_MIB = 8192
TIMEOUT_SECONDS = 900

app = ranking.app
image = ranking.image.add_local_python_source(
    "rank_candidates", "feedback_delivery_replay", "feedback_replay"
)


@dataclass(frozen=True)
class TraceRow:
    row_index: int
    impression_seconds: int
    categories: tuple[str, ...]
    click: int
    joint7: int


def read_fixture(source_path: Path, source_hash: str, source_schema: list[str],
                 expected_rows: int, per_group: int) -> tuple[list[int], list[TraceRow]]:
    spike.verify_artifact(source_path, source_hash)
    timestamps: list[int] = []
    selected: dict[str, list[TraceRow]] = {group: [] for group in GROUPS}
    first_day: int | None = None
    with gzip.open(source_path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if reader.fieldnames != source_schema:
            raise ValueError("Pinned source schema changed")
        for row_index, record in enumerate(reader):
            if None in record or any(field is None for field in record.values()):
                raise ValueError("Pinned source row width changed")
            impression = parse_impression(record)
            if timestamps and impression.timestamp < timestamps[-1]:
                raise ValueError("Pinned source time order changed")
            timestamps.append(impression.timestamp)
            if first_day is None:
                first_day = impression.timestamp // 86_400
            if impression.timestamp // 86_400 != first_day or not all(impression.categories):
                continue
            joint7 = joint7_label(impression)
            group = ("positive" if joint7 else "clicked_negative" if impression.click
                     else "unclicked_negative")
            if len(selected[group]) < per_group:
                selected[group].append(TraceRow(
                    row_index, impression.timestamp, impression.categories,
                    impression.click, joint7,
                ))
    if len(timestamps) != expected_rows or any(len(rows) != per_group
                                               for rows in selected.values()):
        raise ValueError("Pinned source cannot supply the bounded trace fixture")
    return timestamps, sorted((row for rows in selected.values() for row in rows),
                              key=lambda row: row.row_index)


def verify_feature_rows(feature_path: Path, feature_hash: str, expected_rows: int,
                        fixture: list[TraceRow]) -> None:
    selected = {row.row_index: row for row in fixture}
    found = 0
    for feature in shadow.read_feature_snapshot(feature_path, feature_hash, expected_rows):
        if feature.row_index in selected:
            source = selected[feature.row_index]
            if (feature.timestamp != source.impression_seconds
                    or feature.categories != source.categories):
                raise ValueError("Displayed source and request features differ")
            found += 1
    if found != len(fixture):
        raise ValueError("Displayed request features are incomplete")


def verify_rank_response(response: dict, expected_candidate_id: str) -> dict:
    ranked = response.get("ranked_candidates")
    if (response.get("conversion_horizon") !=
            "seven days after impression; click time is unavailable"
            or not isinstance(ranked, list) or len(ranked) != 1
            or ranked[0].get("candidate_id") != expected_candidate_id):
        raise ValueError("Ranked response is not linked to the displayed candidate")
    score = ranked[0]
    click = score["p_click"]
    conditional = score["p_conversion_given_click_7d_after_impression"]
    joint = score["p_joint"]
    if (not all(isinstance(probability, (int, float)) and
                math.isfinite(probability) and 0 <= probability <= 1
                for probability in (click, conditional, joint))
            or abs(joint - click * conditional) > shadow.PARITY_ABS_TOLERANCE):
        raise ValueError("Ranked response probabilities are invalid")
    return score


def request_links(fixture: list[TraceRow]) -> list[tuple[str, str, TraceRow]]:
    if len({row.row_index for row in fixture}) != len(fixture):
        raise ValueError("Displayed source rows are not unique")
    links = [(f"request_{position:03d}", f"candidate_{position:03d}", row)
             for position, row in enumerate(fixture)]
    if (len({request_id for request_id, _, _ in links}) != len(links)
            or len({candidate_id for _, candidate_id, _ in links}) != len(links)):
        raise ValueError("Displayed request identity changed")
    return links


def trace_cutoffs(timestamps: list[int], fixture: list[TraceRow],
                  reports: list[delivery.ConversionReport]) -> tuple[int, ...]:
    if not fixture:
        raise ValueError("Trace fixture is empty")
    selected = {row.row_index: row for row in fixture}
    arrival_by_index: dict[int, int] = {}
    for report in reports:
        for row_index in report.linked_impression_indices:
            if row_index in selected and 0 <= (
                report.conversion_timestamp - timestamps[row_index]
            ) <= HORIZON_SECONDS:
                if row_index in arrival_by_index:
                    raise ValueError("Displayed impression has multiple eligible reports")
                arrival_by_index[row_index] = report.arrival_timestamp
    if set(arrival_by_index) != {row.row_index for row in fixture if row.joint7}:
        raise ValueError("Displayed positive reports differ from source labels")
    baseline = max(row.impression_seconds for row in fixture)
    event_times = [arrival_by_index[row.row_index] if row.joint7 else
                   row.impression_seconds + HORIZON_SECONDS + delivery.DELIVERY_DELAY_SECONDS
                   for row in fixture]
    if baseline >= min(event_times):
        raise ValueError("Fixture impressions overlap their feedback delivery")
    return tuple(sorted({baseline, *(event - 1 for event in event_times), *event_times}))


def selected_timeline(fixture: list[TraceRow], cutoffs: tuple[int, ...],
                      states: list[bytes]) -> list[dict[str, int]]:
    if len(cutoffs) != len(states) or not fixture:
        raise ValueError("Trace cutoffs and replay states differ")
    timeline = []
    for cutoff, snapshot in zip(cutoffs, states):
        counts = {
            "pending_rows": sum(snapshot[row.row_index] == delivery.PENDING for row in fixture),
            "known_positive_rows": sum(snapshot[row.row_index] == delivery.POSITIVE
                                       for row in fixture),
            "closed_negative_rows": sum(snapshot[row.row_index] == delivery.NEGATIVE
                                        for row in fixture),
        }
        if sum(counts.values()) != len(fixture):
            raise ValueError("Trace state count changed")
        timeline.append({"cutoff_seconds_inclusive": cutoff, **counts})
    if (timeline[0]["pending_rows"] != len(fixture)
            or timeline[-1]["known_positive_rows"] != sum(row.joint7 for row in fixture)
            or timeline[-1]["closed_negative_rows"] != sum(not row.joint7 for row in fixture)):
        raise ValueError("Trace does not show both feedback transitions")
    for row in fixture:
        expected_state = delivery.POSITIVE if row.joint7 else delivery.NEGATIVE
        row_states = [snapshot[row.row_index] for snapshot in states]
        if (row_states[0] != delivery.PENDING or row_states[-1] != expected_state
                or any(before not in (delivery.PENDING, after)
                       for before, after in zip(row_states, row_states[1:]))):
            raise ValueError("Displayed feedback diverges from its source label")
    return timeline


def plot_timeline(timeline: list[dict[str, int]]) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    days = [point["cutoff_seconds_inclusive"] / 86_400 for point in timeline]
    figure, axis = plt.subplots(figsize=(9, 4.5))
    for field, label in (("pending_rows", "Pending"),
                         ("known_positive_rows", "Positive known"),
                         ("closed_negative_rows", "Negative closed")):
        axis.step(days, [point[field] for point in timeline], where="post", label=label)
    tick_indices = sorted({0, len(days) - 1, *(range(0, len(days), max(1, len(days) // 6)))})
    axis.set_xticks([days[index] for index in tick_indices], [
        f"Day {point['cutoff_seconds_inclusive'] // 86_400}\n"
        f"{point['cutoff_seconds_inclusive'] % 86_400 // 3_600:02d}:"
        f"{point['cutoff_seconds_inclusive'] % 3_600 // 60:02d}"
        for index in tick_indices for point in (timeline[index],)
    ])
    axis.set_xlabel("Source-relative event time; UTC calendar origin unavailable")
    axis.set_ylabel("Displayed impressions in fixture")
    axis.set_title("MMoE scoring to delayed conversion feedback")
    axis.legend()
    figure.tight_layout()
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=150)
    plt.close(figure)
    return output.getvalue()


@app.function(image=image, cpu=CPU_CORES, memory=MEMORY_MIB,
              timeout=TIMEOUT_SECONDS, volumes={"/data": ranking.volume})
def run_remote(context: dict[str, object]) -> tuple[dict, bytes]:
    for filename, expected_hash in context["trace_code_sha256"].items():
        if filename not in TRACE_CODE_FILES or sha256_file(ROOT / filename) != expected_hash:
            raise ValueError("Trace code changed in transit")
    if set(context["trace_code_sha256"]) != set(TRACE_CODE_FILES):
        raise ValueError("Trace code identity is incomplete")
    status, _ = ranking.verified_demo_context({
        **context, "code_sha256": context["rank_code_sha256"],
    })
    if hashlib.sha256(context["data_manifest_text"].encode()).hexdigest() != (
        shadow.DATA_MANIFEST_SHA256
    ):
        raise ValueError("Pinned source manifest changed")
    source = json.loads(context["data_manifest_text"])["test_selection"]
    if (source["volume_path"] != str(shadow.SOURCE_PATH)
            or source["gzip_sha256"] != status["source_sha256"]):
        raise ValueError("Trace source differs from shadow scoring")
    manifest_path = ranking.RUN_DIRECTORY / "manifest.json"
    spike.verify_artifact(manifest_path, status["manifest_sha256"])
    manifest = shadow.complete_manifest(ranking.RUN_DIRECTORY, status["config_sha256"])
    feature = manifest["artifacts"]["features"]
    scores = manifest["artifacts"]["scores"]
    if (feature["sha256"] != status["feature_snapshot_sha256"]
            or scores["sha256"] != status["scores_sha256"]):
        raise ValueError("Trace artifacts differ from shadow scoring")

    timestamps, fixture = read_fixture(
        shadow.SOURCE_PATH, source["gzip_sha256"], source["schema"],
        shadow.ROWS, FIXTURE_PER_GROUP,
    )
    verify_feature_rows(ranking.RUN_DIRECTORY / feature["path"],
                        feature["sha256"], shadow.ROWS, fixture)
    reports, projection = delivery.project_conversion_reports(
        shadow.SOURCE_PATH, source["gzip_sha256"], source["schema"], timestamps,
    )
    cutoffs = trace_cutoffs(timestamps, fixture, reports)

    reference = ranking.selected_reference_rows(
        ranking.RUN_DIRECTORY / scores["path"], scores["sha256"],
        shadow.SCORE_FIELDS, "mmoe_joint_probability",
        {row.row_index for row in fixture},
    )
    ranker = ranking.CandidateRanker()
    max_joint_difference = 0.0
    click_sum = joint_sum = 0.0
    scored_requests: dict[str, TraceRow] = {}
    for request_id, candidate_id, row in request_links(fixture):
        if row.row_index not in reference:
            raise ValueError("Displayed request lost its source mapping")
        candidate = {"candidate_id": candidate_id,
                     **dict(zip(FEATURE_FIELDS, row.categories))}
        response = ranker.rank_candidates.remote([candidate], 1)
        score = verify_rank_response(response, candidate_id)
        difference = abs(score["p_joint"] - reference[row.row_index][
            "mmoe_joint_probability"])
        max_joint_difference = max(max_joint_difference, difference)
        click_sum += score["p_click"]
        joint_sum += score["p_joint"]
        scored_requests[request_id] = row
    if max_joint_difference > shadow.PARITY_ABS_TOLERANCE:
        raise ValueError("Request scores differ from pinned shadow scores")
    _, states = delivery.replay_delivery(timestamps, reports, cutoffs)
    timeline = selected_timeline(list(scored_requests.values()), cutoffs, states)

    count = len(fixture)
    summary = {
        "status": "complete",
        "scope": "outcome-selected mechanics fixture of separate displayed impressions",
        "request_count": count,
        "candidates_per_request": 1,
        "selection": {"groups": list(GROUPS), "first_rows_per_group": FIXTURE_PER_GROUP,
                      "source_day": timestamps[0] // 86_400},
        "event_time": "dataset-relative seconds; UTC calendar origin unavailable",
        "click_outcome": {"clicked_rows": sum(row.click for row in fixture),
                          "arrival_time_available": False},
        "conversion_feedback": {
            "delivery_delay_seconds": delivery.DELIVERY_DELAY_SECONDS,
            "negative_closure_seconds_after_impression": (
                HORIZON_SECONDS + delivery.DELIVERY_DELAY_SECONDS
            ),
            "positive_rows": sum(row.joint7 for row in fixture),
            "negative_rows": sum(not row.joint7 for row in fixture),
            "timeline": timeline,
        },
        "score_sanity": {
            "mean_p_click": click_sum / count,
            "mean_p_joint": joint_sum / count,
            "max_joint_shadow_absolute_difference": max_joint_difference,
            "absolute_tolerance": shadow.PARITY_ABS_TOLERANCE,
        },
        "source_report_projection": projection,
        "provenance": {
            "source_sha256": status["source_sha256"],
            "shadow_status_sha256": ranking.STATUS_SHA256,
            "shadow_manifest_sha256": status["manifest_sha256"],
            "feature_snapshot_sha256": feature["sha256"],
            "shadow_scores_sha256": scores["sha256"],
            "checkpoint_sha256": ranking.CHECKPOINT_SHA256,
            "code_sha256": {**context["rank_code_sha256"],
                            **context["trace_code_sha256"]},
        },
        "resource_request": {"cpu_cores": CPU_CORES, "memory_mib": MEMORY_MIB,
                             "timeout_seconds": TIMEOUT_SECONDS},
        "actual_billing_verified": False,
        "limits": [
            "One candidate per request exercises scoring and feedback linkage, not ranking order.",
            "Rows were selected using finalized outcomes; this is not an evaluation cohort.",
            "Conversion reports and their one-day arrival lag are reconstructed and synthetic.",
            "Click arrival times and outcomes for unshown candidates are unavailable.",
        ],
    }
    ranking.validate_aggregate_report(summary)
    return summary, plot_timeline(timeline)


@app.local_entrypoint()
def run_trace() -> None:
    context = {
        "status_text": ranking.STATUS_PATH.read_text(encoding="utf-8"),
        "comparison_text": ranking.COMPARISON_PATH.read_text(encoding="utf-8"),
        "data_manifest_text": DATA_MANIFEST_PATH.read_text(encoding="utf-8"),
        "rank_code_sha256": {name: sha256_file(ROOT / name) for name in ranking.CODE_FILES},
        "trace_code_sha256": {name: sha256_file(ROOT / name) for name in TRACE_CODE_FILES},
    }
    summary, plot = run_remote.remote(context)
    spike.atomic_write_json(RESULT_PATH, summary)
    PLOT_PATH.write_bytes(plot)
    print(json.dumps({
        "status": summary["status"],
        "request_count": summary["request_count"],
        "final_states": summary["conversion_feedback"]["timeline"][-1],
        "score_sanity": summary["score_sanity"],
    }, indent=2, sort_keys=True))
