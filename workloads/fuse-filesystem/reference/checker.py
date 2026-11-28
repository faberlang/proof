"""Check supplied row data against the frozen matrix contract.

This checks records and manifest pins only. It does not establish that a FUSE
mount exercised Faber or that any supplied measurement is an actual receipt.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping


MANIFEST_PATH = Path(__file__).resolve().parents[1] / "benchmark.json"
ROW_FIELDS = ("workload", "clients", "cache_profile")


def load_manifest() -> dict[str, Any]:
    with MANIFEST_PATH.open(encoding="utf-8") as source:
        return json.load(source)


def required_rows(manifest: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return the full workload × client × cache-profile acceptance matrix."""
    manifest = manifest or load_manifest()
    return [
        {"workload": workload["id"], "clients": clients, "cache_profile": profile["id"]}
        for workload in manifest["workloads"]
        for clients in manifest["clients"]
        for profile in manifest["cache_profiles"]
    ]


def evaluate_results(
    results: Iterable[Mapping[str, Any]],
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return row-level ratios and failures; no measurements are run here."""
    manifest = manifest or load_manifest()
    workloads = {workload["id"]: workload for workload in manifest["workloads"]}
    required = {_row_key(row): row for row in required_rows(manifest)}
    failures: list[dict[str, Any]] = []
    unresolved_pins = _unresolved_dependency_pins(manifest)
    environment_failures = [
        {"code": "unresolved_dependency", "field": field}
        for field in unresolved_pins
    ]
    failures.extend(environment_failures)
    supplied: dict[tuple[Any, ...], Mapping[str, Any]] = {}

    for result in results:
        if not isinstance(result, Mapping):
            failures.append({"code": "invalid_row", "value": repr(result)})
            continue
        try:
            key = _row_key(result)
        except (KeyError, TypeError):
            failures.append({"code": "invalid_row_identity"})
            continue
        if key not in required:
            failures.append({"code": "unexpected_row", "row": _key_dict(key)})
        elif key in supplied:
            failures.append({"code": "duplicate_row", "row": _key_dict(key)})
        else:
            supplied[key] = result

    summaries = []
    for key, identity in required.items():
        result = supplied.get(key)
        if result is None:
            failures.append({"code": "missing_row", "row": identity})
            continue

        workload = workloads[identity["workload"]]
        row_failures: list[dict[str, Any]] = []
        if result.get("correctness_pass") is not True:
            row_failures.append({"code": "correctness_failed", "row": identity})

        baseline_rate = _positive_number(result.get("baseline_rate"))
        candidate_rate = _positive_number(result.get("faber_rate"))
        baseline_p99 = _positive_number(result.get("baseline_p99_ms"))
        candidate_p99 = _positive_number(result.get("faber_p99_ms"))
        repetitions = result.get("repetitions")
        minimum_repetitions = manifest["thresholds"]["minimum_repetitions"]
        if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < minimum_repetitions:
            row_failures.append({
                "code": "insufficient_repetitions",
                "row": identity,
                "actual": repetitions,
                "required": minimum_repetitions,
            })
        if baseline_rate is None:
            row_failures.append({"code": "invalid_baseline_rate", "row": identity})
        if candidate_rate is None:
            row_failures.append({"code": "invalid_faber_rate", "row": identity})
        if baseline_p99 is None:
            row_failures.append({"code": "invalid_baseline_p99", "row": identity})
        if candidate_p99 is None:
            row_failures.append({"code": "invalid_faber_p99", "row": identity})

        rate_ratio = None
        p99_ratio = None
        if baseline_rate is not None and candidate_rate is not None:
            minimum_rate_ratio = workload["minimum_rate_ratio"]
            if minimum_rate_ratio is not None:
                rate_ratio = candidate_rate / baseline_rate
                if rate_ratio < minimum_rate_ratio:
                    row_failures.append({
                        "code": "rate_below_target",
                        "row": identity,
                        "actual": rate_ratio,
                        "required": minimum_rate_ratio,
                    })
        if baseline_p99 is not None and candidate_p99 is not None:
            p99_ratio = candidate_p99 / baseline_p99
            maximum = manifest["thresholds"]["p99_max_ratio"]
            if p99_ratio > maximum:
                row_failures.append({
                    "code": "p99_over_target",
                    "row": identity,
                    "actual": p99_ratio,
                    "maximum": maximum,
                })

        failures.extend(row_failures)
        summaries.append({
            "row": identity,
            "rate_ratio": rate_ratio,
            "p99_ratio": p99_ratio,
            "passed": not row_failures,
        })

    row_results_passed = not any(
        failure["code"] != "unresolved_dependency"
        for failure in failures
    )
    environment_pins_resolved = not unresolved_pins
    return {
        "row_results_passed": row_results_passed,
        "environment_pins_resolved": environment_pins_resolved,
        "matrix_contract_passed": row_results_passed and environment_pins_resolved,
        "rows_checked": len(supplied),
        "required_rows": len(required),
        "rows": summaries,
        "failures": failures,
    }


def _row_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    key = tuple(row[field] for field in ROW_FIELDS)
    if not isinstance(key[0], str) or not isinstance(key[2], str):
        raise TypeError("workload and cache profile must be strings")
    if isinstance(key[1], bool) or not isinstance(key[1], int) or key[1] < 1:
        raise TypeError("clients must be a positive integer")
    return key


def _key_dict(key: tuple[Any, ...]) -> dict[str, Any]:
    return dict(zip(ROW_FIELDS, key))


def _positive_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return float(value)


def _unresolved_dependency_pins(manifest: Mapping[str, Any]) -> list[str]:
    dependencies = manifest.get("linux_dependencies")
    if not isinstance(dependencies, Mapping):
        return ["linux_dependencies"]
    unresolved: list[str] = []

    def visit(value: Any, path: str) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                visit(child, f"{path}.{key}")
        elif value is None or (isinstance(value, str) and (not value.strip() or value == "UNRESOLVED")):
            unresolved.append(path)

    visit(dependencies, "linux_dependencies")
    return unresolved
