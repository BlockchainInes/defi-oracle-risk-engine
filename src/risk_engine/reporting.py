import csv
import json
import math
import platform
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from enum import Enum
from importlib.metadata import version
from pathlib import Path

from risk_engine.models import (
    AnalyticalBenchmark,
    ConvergencePoint,
    PairedComparison,
    SensitivityResult,
    SimulationResult,
)

SCHEMA_VERSION = "1.0.0"

type JsonValue = str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None
type JsonObject = dict[str, JsonValue]


def _normalize(value: object) -> JsonValue:
    if isinstance(value, Enum):
        return _normalize(value.value)

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if is_dataclass(value) and not isinstance(value, type):
        return _normalize(asdict(value))

    if isinstance(value, Mapping):
        result: JsonObject = {}

        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("Report object keys must be strings")

            result[key] = _normalize(item)

        return result

    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]

    raise TypeError(f"Unsupported report value: {type(value).__name__}")


def _normalize_object(value: object) -> JsonObject:
    normalized = _normalize(value)

    if not isinstance(normalized, dict):
        raise TypeError("Expected a structured report object")

    return normalized


def _reproducibility_metadata() -> JsonObject:
    return {
        "engine_version": version("defi-oracle-risk-engine"),
        "python_version": platform.python_version(),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "numpy_version": version("numpy"),
        "scipy_version": version("scipy"),
        "pandas_version": version("pandas"),
    }


def _report_envelope(
    report_type: str,
    payload: JsonObject,
) -> JsonObject:
    return {
        "schema_version": SCHEMA_VERSION,
        "report_type": report_type,
        "reproducibility": _reproducibility_metadata(),
        "data": payload,
    }


def build_simulation_report(
    result: SimulationResult,
    *,
    include_paths: bool = False,
    include_observations: bool = False,
) -> JsonObject:
    if include_observations and not include_paths:
        raise ValueError("Observations require individual path results")

    payload: JsonObject = {
        "configuration": _normalize(result.config),
        "risk_summary": _normalize(result.risk_summary),
    }

    if include_paths:
        paths: list[JsonValue] = []

        for path in result.paths:
            row = _normalize_object(path)

            if not include_observations:
                row.pop("observations", None)

            paths.append(row)

        payload["paths"] = paths

    return _report_envelope("simulation", payload)


def build_sensitivity_report(
    results: Sequence[SensitivityResult],
) -> JsonObject:
    return _report_envelope(
        "oracle_sensitivity",
        {
            "policy_count": len(results),
            "policies": _normalize(tuple(results)),
        },
    )


def build_paired_comparison_report(
    result: PairedComparison,
) -> JsonObject:
    return _report_envelope(
        "paired_oracle_comparison",
        {
            "difference_convention": "alternative_minus_baseline",
            "comparison": _normalize(result),
        },
    )


def build_analytical_report(
    result: AnalyticalBenchmark,
) -> JsonObject:
    return _report_envelope(
        "analytical_validation",
        {
            "benchmark": _normalize(result),
        },
    )


def build_convergence_report(
    path_count_results: Sequence[ConvergencePoint],
    time_step_results: Sequence[ConvergencePoint],
) -> JsonObject:
    return _report_envelope(
        "convergence_analysis",
        {
            "path_count_convergence": _normalize(tuple(path_count_results)),
            "time_step_convergence": _normalize(tuple(time_step_results)),
        },
    )


def report_to_json(
    report: JsonObject,
    *,
    indent: int = 2,
) -> str:
    return json.dumps(
        _normalize_object(report),
        indent=indent,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
    )


def write_json_report(
    report: JsonObject,
    destination: str | Path,
) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(report_to_json(report))
        handle.write("\n")

    return path


def _flatten(
    value: JsonObject,
    prefix: str = "",
) -> JsonObject:
    result: JsonObject = {}

    for key, item in value.items():
        field = f"{prefix}.{key}" if prefix else key

        if isinstance(item, dict):
            result.update(_flatten(item, field))
        elif isinstance(item, list):
            result[field] = json.dumps(
                item,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
        else:
            result[field] = item

    return result


def _csv_value(value: JsonValue) -> str | int | float:
    if value is None:
        return ""

    if isinstance(value, bool):
        return "true" if value else "false"

    if isinstance(value, (str, int, float)):
        return value

    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def _write_csv(
    rows: Sequence[JsonObject],
    destination: str | Path,
) -> Path:
    if not rows:
        raise ValueError("CSV export requires at least one record")

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)

    flattened = [_flatten(row) for row in rows]

    fieldnames = list(dict.fromkeys(field for row in flattened for field in row))

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            lineterminator="\n",
        )

        writer.writeheader()

        for row in flattened:
            writer.writerow({key: _csv_value(value) for key, value in row.items()})

    return path


def export_risk_summary_csv(
    result: SimulationResult,
    destination: str | Path,
) -> Path:
    row = _normalize_object(result.risk_summary)

    return _write_csv([row], destination)


def export_tail_risk_csv(
    result: SimulationResult,
    destination: str | Path,
) -> Path:
    rows = [_normalize_object(item) for item in result.risk_summary.tail_risk]

    return _write_csv(rows, destination)


def export_path_results_csv(
    result: SimulationResult,
    destination: str | Path,
) -> Path:
    rows: list[JsonObject] = []

    for path in result.paths:
        row = _normalize_object(path)
        row.pop("observations", None)
        rows.append(row)

    return _write_csv(rows, destination)


def export_path_observations_csv(
    result: SimulationResult,
    destination: str | Path,
) -> Path:
    rows: list[JsonObject] = []

    for path in result.paths:
        for observation in path.observations:
            row: JsonObject = {"path_id": path.path_id}
            row.update(_normalize_object(observation))
            rows.append(row)

    return _write_csv(rows, destination)


def export_sensitivity_csv(
    results: Sequence[SensitivityResult],
    destination: str | Path,
) -> Path:
    rows = [_normalize_object(item) for item in results]

    return _write_csv(rows, destination)


def export_paired_comparison_csv(
    result: PairedComparison,
    destination: str | Path,
) -> Path:
    row = _normalize_object(result)

    return _write_csv([row], destination)


def export_analytical_csv(
    result: AnalyticalBenchmark,
    destination: str | Path,
) -> Path:
    row = _normalize_object(result)

    return _write_csv([row], destination)


def export_convergence_csv(
    results: Sequence[ConvergencePoint],
    destination: str | Path,
) -> Path:
    rows = [_normalize_object(item) for item in results]

    return _write_csv(rows, destination)
