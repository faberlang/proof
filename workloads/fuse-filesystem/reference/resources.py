"""Pure evaluator for supplied fuse-resource-v1 samples; never mounts or samples.

A pass is a statement about supplied records, not their authenticity or the
candidate's full filesystem acceptance. See ../RESOURCES.md for the wire schema.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from typing import Any


CONTRACT_PATH = Path(__file__).resolve().parents[1] / "resource-contract.json"


def load_contract() -> dict[str, Any]:
    with CONTRACT_PATH.open(encoding="utf-8") as source:
        return json.load(source)


def _count(value: Any) -> bool:
    return type(value) is int and value >= 0


def evaluate_resources(receipt: Any) -> dict[str, Any]:
    """Check the shipped bounds only; callers cannot supply candidate-tuned limits."""
    contract = load_contract()
    schedule = contract["schedule"]
    memory = contract["memory"]
    counters = contract["counters"]
    fields = (contract["memory_sample_fields"] + contract["cumulative_sample_fields"]
              + list(counters) + contract["diagnostic_sample_fields"])
    incomplete: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    samples: list[tuple[str, dict[str, int]]] = []
    baseline: dict[str, int] = {}
    idle_memory: list[int] = []
    plateau = None

    def gap(code: str, where: str, **details: Any) -> None:
        incomplete.append({"code": code, "where": where, **details})

    def bound(code: str, where: str, actual: int, maximum: int) -> None:
        violations.append({"code": code, "where": where,
                           "actual": actual, "maximum": maximum})

    def sample(raw: Any, where: str) -> dict[str, int]:
        if not isinstance(raw, dict):
            gap("invalid_sample", where)
            return {}
        result = {}
        for field in ["t_ms", *fields]:
            if field not in raw:
                gap("missing_counter" if field != "t_ms" else "missing_timestamp",
                    f"{where}.{field}")
            elif not _count(raw[field]):
                gap("invalid_value", f"{where}.{field}")
            else:
                result[field] = raw[field]
        if set(raw) - {"t_ms", *fields}:
            gap("unexpected_sample_fields", where)
        samples.append((where, result))
        return result

    def sequence(raw: Any, where: str) -> list[dict[str, int]]:
        if not isinstance(raw, list):
            gap("missing_or_invalid_samples", where)
            return []
        return [sample(item, f"{where}[{i}]") for i, item in enumerate(raw)]

    if not isinstance(receipt, dict):
        gap("invalid_receipt", "receipt")
        receipt = {}
    for field, expected in {
        "schema_version": contract["schema_version"],
        "contract_id": contract["contract_id"],
        "fixture_id": contract["fixture"]["id"],
        "profile_id": contract["profile"]["id"],
    }.items():
        if type(receipt.get(field)) is not type(expected) or receipt.get(field) != expected:
            gap("contract_mismatch", field)
    if receipt.get("evidence_kind") not in ("synthetic", "candidate"):
        gap("invalid_evidence_kind", "evidence_kind")
    for field in ("source_identity", "build_identity", "host_identity"):
        value = receipt.get(field)
        if not isinstance(value, str) or not value.strip():
            gap("missing_identity", field)
    if receipt.get("correctness_pass") is not True:
        gap("correctness_not_established", "correctness_pass")
    sources = receipt.get("counter_sources")
    for field in fields:
        source = sources.get(field) if isinstance(sources, dict) else None
        if (not isinstance(source, dict) or source.get("available") is not True
                or not isinstance(source.get("source"), str) or not source["source"].strip()):
            gap("missing_instrumentation", f"counter_sources.{field}")

    initial = sequence(receipt.get("baseline"), "baseline")
    if len(initial) != schedule["baseline_samples"]:
        gap("insufficient_or_extra_baseline_samples", "baseline")
    for i, point in enumerate(initial):
        time = point.get("t_ms")
        target = i * schedule["baseline_interval_ms"]
        tolerance = schedule["sample_jitter_ms"] if i else 0
        if time is None or abs(time - target) > tolerance:
            gap("invalid_baseline_timing", f"baseline[{i}]")
        rss = point.get("daemon_rss_bytes")
        if rss is not None and rss > memory["baseline_max_bytes"]:
            bound("baseline_memory", f"baseline[{i}]", rss, memory["baseline_max_bytes"])
    if initial:
        for field, policy in counters.items():
            values = [point.get(field) for point in initial]
            if any(value is None for value in values):
                continue
            baseline[field] = values[0]
            if len(set(values)) != 1:
                gap("unstable_baseline", field)
            if "baseline" in policy:
                for i, value in enumerate(values):
                    if value != policy["baseline"]:
                        bound("baseline_resource", f"baseline[{i}].{field}", value,
                              policy["baseline"])
            else:
                for i, value in enumerate(values):
                    if not policy["baseline_min"] <= value <= policy["baseline_max"]:
                        violations.append({"code": "baseline_resource", "where": f"baseline[{i}].{field}",
                                           "actual": value, "minimum": policy["baseline_min"],
                                           "maximum": policy["baseline_max"]})
    baseline_rss = [point["daemon_rss_bytes"] for point in initial if "daemon_rss_bytes" in point]
    baseline_memory = max(baseline_rss) if baseline_rss else None
    cycles = receipt.get("cycles")
    if not isinstance(cycles, list):
        gap("invalid_cycles", "cycles")
        cycles = []
    total = schedule["warmup_cycles"] + schedule["measured_cycles"]
    if len(cycles) != total:
        gap("insufficient_or_extra_cycles", "cycles", actual=len(cycles), required=total)
    previous_end = initial[-1].get("t_ms") if initial else None
    interval = schedule["sample_interval_ms"]
    jitter = schedule["sample_jitter_ms"]
    drain_count = schedule["drain_deadline_ms"] // interval + 1

    def drain_on_schedule(point: dict[str, int], end: int | None, index: int) -> bool:
        if end is None or "t_ms" not in point or index >= drain_count:
            return False
        offset = point["t_ms"] - end
        if index == 0:
            return offset == 0
        target = index * interval if index < drain_count - 1 else schedule["drain_deadline_ms"] - jitter
        return 0 <= offset <= schedule["drain_deadline_ms"] and abs(offset - target) <= jitter

    for i, cycle in enumerate(cycles):
        where = f"cycles[{i}]"
        if not isinstance(cycle, dict):
            gap("invalid_cycle", where)
            continue
        expected_kind = "warmup" if i < schedule["warmup_cycles"] else "measured"
        if type(cycle.get("index")) is not int or cycle["index"] != i + 1 or cycle.get("kind") != expected_kind:
            gap("invalid_cycle_identity", where)
        completed = cycle.get("work_completed")
        if (not isinstance(completed, dict) or set(completed) != set(contract["work_per_cycle"])
                or any(type(completed[key]) is not int or completed[key] != value
                       for key, value in contract["work_per_cycle"].items())):
            gap("incomplete_work", where)
        work = sequence(cycle.get("work"), f"{where}.work")
        drain = sequence(cycle.get("drain"), f"{where}.drain")
        end = cycle.get("work_end_ms")
        if not _count(end):
            gap("invalid_work_end", where)
            end = None
        times = [point.get("t_ms") for point in work]
        if len(times) < 2 or any(t is None for t in times):
            gap("insufficient_work_samples", where)
        else:
            if (previous_end is None or times[0] <= previous_end or times[-1] != end
                    or not 0 < times[-1] - times[0] <= schedule["work_deadline_ms"]
                    or any(not 0 < b - a <= interval + jitter for a, b in zip(times, times[1:]))):
                gap("invalid_work_timing", where)
        if work and "daemon_requests" in work[0] and "daemon_requests" in work[-1]:
            if work[-1]["daemon_requests"] - work[0]["daemon_requests"] < contract["minimum_daemon_requests_per_cycle"]:
                gap("insufficient_daemon_work", where)
        if len(drain) != drain_count:
            gap("insufficient_or_extra_drain_samples", where)
        for j, point in enumerate(drain):
            if not drain_on_schedule(point, end, j):
                gap("invalid_drain_timing", f"{where}.drain[{j}]")
        if (len(drain) == drain_count and all("t_ms" in point for point in drain)
                and drain[-1]["t_ms"] - drain[-schedule["idle_confirmation_samples"]]["t_ms"]
                < schedule["idle_confirmation_min_span_ms"]):
            gap("insufficient_idle_confirmation_span", where)
        previous_end = end + schedule["drain_deadline_ms"] if end is not None else None
        # Start and final three drain snapshots must be idle. Caches are exempt
        # from equality, not from their independent numeric caps below.
        confirmation_start = drain_count - schedule["idle_confirmation_samples"]
        settled = drain[confirmation_start:drain_count]
        valid_settled = [
            point for j, point in enumerate(settled)
            if drain_on_schedule(point, end, confirmation_start + j)
        ]
        settled_timing_valid = len(valid_settled) == schedule["idle_confirmation_samples"]
        idle_points = work[:1] + valid_settled
        for point in idle_points:
            for field, policy in counters.items():
                if policy["drain"] == "baseline" and field in point and field in baseline:
                    if point[field] != baseline[field]:
                        violations.append({"code": "resource_not_drained", "where": where,
                                           "field": field, "actual": point[field], "expected": baseline[field]})
            rss = point.get("daemon_rss_bytes")
            if rss is not None:
                if rss > memory["idle_max_bytes"]:
                    bound("idle_memory", where, rss, memory["idle_max_bytes"])
                if baseline_memory is not None and rss > baseline_memory + memory["idle_above_baseline_max_bytes"]:
                    bound("retained_memory", where, rss - baseline_memory,
                          memory["idle_above_baseline_max_bytes"])
        if (i >= schedule["warmup_cycles"] and len(drain) == drain_count and settled_timing_valid
                and all("daemon_rss_bytes" in point for point in settled)):
            idle_memory.append(median([point["daemon_rss_bytes"] for point in settled]))

    previous_peak = 0
    previous_requests = 0
    for where, point in samples:
        requests = point.get("daemon_requests")
        if requests is not None:
            if requests < previous_requests:
                gap("invalid_request_counter", where)
            previous_requests = max(previous_requests, requests)
        rss, peak = point.get("daemon_rss_bytes"), point.get("daemon_peak_rss_bytes")
        if peak is not None:
            if peak < previous_peak or (rss is not None and peak < rss):
                gap("invalid_peak_watermark", where)
            previous_peak = max(previous_peak, peak)
        for field in contract["memory_sample_fields"]:
            if field in point and point[field] > memory["peak_max_bytes"]:
                bound("peak_memory", f"{where}.{field}", point[field], memory["peak_max_bytes"])
        if "workers" in point and "threads" in point and point["workers"] >= point["threads"]:
            gap("inconsistent_worker_threads", where)
        for field, policy in counters.items():
            maximum = policy.get("peak_max")
            if maximum is None and field in baseline:
                maximum = baseline[field] + policy["peak_additional"]
            if field in point and maximum is not None and point[field] > maximum:
                bound("resource_peak", f"{where}.{field}", point[field], maximum)

    if len(idle_memory) == schedule["measured_cycles"] and len(cycles) == total:
        n = len(idle_memory)
        # Exact integer OLS comparison; no rounding can turn a breach into pass.
        numerator = n * sum(x * y for x, y in enumerate(idle_memory)) - sum(range(n)) * sum(idle_memory)
        denominator = n * sum(x * x for x in range(n)) - sum(range(n)) ** 2
        spread = max(idle_memory) - min(idle_memory)
        window = memory["plateau_end_window_cycles"]
        increase = median(idle_memory[-window:]) - median(idle_memory[:window])
        plateau = {"idle_bytes": idle_memory, "range_bytes": spread,
                   "slope_numerator": numerator, "slope_denominator": denominator,
                   "end_increase_bytes": increase}
        if spread > memory["plateau_range_max_bytes"]:
            bound("plateau_range", "measured_cycles", spread, memory["plateau_range_max_bytes"])
        if numerator > memory["plateau_positive_slope_max_bytes_per_cycle"] * denominator:
            violations.append({"code": "plateau_slope", "where": "measured_cycles",
                               "numerator": numerator, "denominator": denominator,
                               "maximum_bytes_per_cycle": memory["plateau_positive_slope_max_bytes_per_cycle"]})
        if increase > memory["plateau_end_increase_max_bytes"]:
            bound("plateau_end_increase", "measured_cycles", increase, memory["plateau_end_increase_max_bytes"])

    status = "failed_bounds" if violations else "incomplete_evidence" if incomplete else "pass"
    return {"contract_id": contract["contract_id"], "scope": "supplied_samples_only",
            "evidence_kind": receipt.get("evidence_kind") if receipt.get("evidence_kind") in ("synthetic", "candidate") else None,
            "status": status,
            "evidence_complete": not incomplete, "resource_bounds_passed": status == "pass",
            "violations": violations, "incomplete": incomplete, "plateau": plateau}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        with args.receipt.open(encoding="utf-8") as source:
            receipt = json.load(source)
    except (OSError, ValueError):
        report = {"status": "incomplete_evidence", "evidence_complete": False,
                  "resource_bounds_passed": False, "violations": [],
                  "incomplete": [{"code": "unreadable_or_invalid_json", "where": str(args.receipt)}]}
    else:
        report = evaluate_resources(receipt)
    print(json.dumps(report, indent=2, allow_nan=False))
    return {"pass": 0, "failed_bounds": 1, "incomplete_evidence": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
