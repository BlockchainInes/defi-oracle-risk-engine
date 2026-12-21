import csv
import json
import math
import platform
from dataclasses import dataclass, replace
from enum import Enum
from importlib.metadata import version

import pytest

from risk_engine.models import (
    AnalyticalBenchmark,
    ConfidenceInterval,
    ConvergencePoint,
    EngineConfig,
    ExecutionConfig,
    MarketConfig,
    MarketModel,
    OracleConfig,
    PairedComparison,
    PositionConfig,
    RiskConfig,
    SensitivityResult,
    SimulationConfig,
)
from risk_engine.reporting import (
    SCHEMA_VERSION,
    _csv_value,
    _flatten,
    _normalize,
    _normalize_object,
    _report_envelope,
    _reproducibility_metadata,
    _write_csv,
    build_analytical_report,
    build_convergence_report,
    build_paired_comparison_report,
    build_sensitivity_report,
    build_simulation_report,
    export_analytical_csv,
    export_convergence_csv,
    export_paired_comparison_csv,
    export_path_observations_csv,
    export_path_results_csv,
    export_risk_summary_csv,
    export_sensitivity_csv,
    export_tail_risk_csv,
    report_to_json,
    write_json_report,
)
from risk_engine.simulation import run_simulation


class SampleEnum(Enum):
    TEXT = "market"
    INTEGER = 7
    FLOAT = 1.25
    BOOLEAN = True
    NULL = None


@dataclass(frozen=True)
class SampleRecord:
    name: str
    value: float
    active: bool


@pytest.fixture
def config():
    return EngineConfig(
        market=MarketConfig(
            model=MarketModel.GBM,
            initial_price=100.0,
            annual_drift=0.0,
            annual_volatility=0.0,
            jump_intensity=0.0,
            jump_mean=0.0,
            jump_volatility=0.0,
        ),
        oracle=OracleConfig(
            heartbeat_seconds=60,
            deviation_threshold=0.01,
            publication_delay_seconds=0,
        ),
        position=PositionConfig(
            collateral_quantity=10.0,
            outstanding_debt=700.0,
            liquidation_threshold=0.8,
            liquidation_bonus=0.05,
            close_factor=0.5,
        ),
        execution=ExecutionConfig(
            execution_discount=0.01,
            execution_cost=1.0,
        ),
        simulation=SimulationConfig(
            horizon_seconds=180,
            time_step_seconds=60,
            path_count=4,
            seed=42,
        ),
        risk=RiskConfig(
            confidence_level=0.95,
            var_levels=(0.95, 0.99),
        ),
    )


@pytest.fixture
def simulation_result(config):
    return run_simulation(
        config,
        observation_path_ids=(0, 2),
    )


@pytest.fixture
def interval():
    return ConfidenceInterval(
        estimate=0.25,
        lower=0.1,
        upper=0.4,
        confidence_level=0.95,
        sample_size=100,
    )


@pytest.fixture
def sensitivity_result(config, simulation_result):
    summary = simulation_result.risk_summary

    return SensitivityResult(
        oracle_config=config.oracle,
        expected_bad_debt=summary.expected_bad_debt.estimate,
        bad_debt_probability=summary.bad_debt_probability.estimate,
        expected_protocol_loss=summary.expected_protocol_loss.estimate,
        liquidation_eligibility_probability=(summary.liquidation_eligibility_probability.estimate),
        executed_liquidation_probability=(summary.executed_liquidation_probability.estimate),
        mean_oracle_publication_count=summary.mean_oracle_publication_count,
        mean_maximum_oracle_staleness_seconds=(summary.mean_maximum_oracle_staleness_seconds),
        tail_risk=summary.tail_risk,
    )


@pytest.fixture
def paired_result(config, interval):
    return PairedComparison(
        baseline=config.oracle,
        alternative=replace(
            config.oracle,
            heartbeat_seconds=120,
        ),
        expected_loss_difference=interval,
        expected_bad_debt_difference=interval,
        liquidation_probability_difference=interval,
    )


@pytest.fixture
def analytical_result(interval):
    return AnalyticalBenchmark(
        initial_price=100.0,
        barrier_price=80.0,
        annual_drift=0.0,
        annual_volatility=0.8,
        horizon_years=0.1,
        analytical_probability=0.3,
        discrete_probability=interval,
        bridge_probability=interval,
        discrete_absolute_error=0.05,
        bridge_absolute_error=0.05,
    )


@pytest.fixture
def convergence_result():
    return ConvergencePoint(
        path_count=1000,
        time_step_seconds=60,
        analytical_probability=0.3,
        discrete_probability=0.28,
        bridge_probability=0.29,
        discrete_absolute_error=0.02,
        bridge_absolute_error=0.01,
        discrete_standard_error=0.014,
        bridge_standard_error=0.014,
    )


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        0,
        1,
        -1,
        10**30,
        "",
        "oracle",
        "évaluation",
        "Risikobericht",
        0.0,
        -0.0,
        1.25,
        -1.25,
        1e-300,
        1e300,
    ],
)
def test_normalize_primitive(value):
    assert _normalize(value) == value


@pytest.mark.parametrize(
    "value",
    [
        math.inf,
        -math.inf,
        math.nan,
    ],
)
def test_normalize_nonfinite_float(value):
    assert _normalize(value) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (SampleEnum.TEXT, "market"),
        (SampleEnum.INTEGER, 7),
        (SampleEnum.FLOAT, 1.25),
        (SampleEnum.BOOLEAN, True),
        (SampleEnum.NULL, None),
        (MarketModel.GBM, "gbm"),
        (MarketModel.JUMP_DIFFUSION, "jump_diffusion"),
    ],
)
def test_normalize_enum(value, expected):
    assert _normalize(value) == expected


def test_normalize_dataclass():
    record = SampleRecord(
        name="oracle",
        value=1.25,
        active=True,
    )

    assert _normalize(record) == {
        "name": "oracle",
        "value": 1.25,
        "active": True,
    }


def test_normalize_dataclass_nonfinite():
    record = SampleRecord(
        name="oracle",
        value=math.inf,
        active=False,
    )

    assert _normalize(record) == {
        "name": "oracle",
        "value": None,
        "active": False,
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([], []),
        ((), []),
        ([1, 2, 3], [1, 2, 3]),
        ((1, 2, 3), [1, 2, 3]),
        ([True, None, math.inf], [True, None, None]),
        ((SampleEnum.TEXT, math.nan), ["market", None]),
        ({}, {}),
        ({"price": 100.0}, {"price": 100.0}),
        ({"value": math.nan}, {"value": None}),
        ({"model": MarketModel.GBM}, {"model": "gbm"}),
        (
            {"nested": {"values": (1, math.inf)}},
            {"nested": {"values": [1, None]}},
        ),
    ],
)
def test_normalize_collection(value, expected):
    assert _normalize(value) == expected


@pytest.mark.parametrize(
    "key",
    [
        1,
        1.5,
        True,
        None,
        ("oracle",),
    ],
)
def test_normalize_invalid_mapping_key(key):
    with pytest.raises(
        TypeError,
        match="Report object keys must be strings",
    ):
        _normalize({key: "value"})


@pytest.mark.parametrize(
    "value",
    [
        object(),
        {1, 2},
        frozenset({1}),
        b"oracle",
        complex(1, 2),
        SampleRecord,
        range(3),
    ],
)
def test_normalize_unsupported_value(value):
    with pytest.raises(
        TypeError,
        match="Unsupported report value",
    ):
        _normalize(value)


def test_normalize_nested_unsupported_value():
    with pytest.raises(
        TypeError,
        match="Unsupported report value",
    ):
        _normalize({"nested": [object()]})


def test_normalize_object_mapping():
    assert _normalize_object(
        {"value": math.inf},
    ) == {"value": None}


def test_normalize_object_dataclass():
    assert _normalize_object(
        SampleRecord("risk", 2.0, True),
    ) == {
        "name": "risk",
        "value": 2.0,
        "active": True,
    }


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        1,
        1.25,
        "oracle",
        [],
        (),
        [1, 2],
        math.inf,
    ],
)
def test_normalize_object_rejects_nonmapping(value):
    with pytest.raises(
        TypeError,
        match="Expected a structured report object",
    ):
        _normalize_object(value)


def test_schema_version():
    assert SCHEMA_VERSION == "1.0.0"


def test_reproducibility_metadata():
    metadata = _reproducibility_metadata()

    assert metadata == {
        "engine_version": version("defi-oracle-risk-engine"),
        "python_version": platform.python_version(),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "numpy_version": version("numpy"),
        "scipy_version": version("scipy"),
        "pandas_version": version("pandas"),
    }


def test_reproducibility_metadata_deterministic():
    assert _reproducibility_metadata() == _reproducibility_metadata()


@pytest.mark.parametrize(
    "report_type",
    [
        "simulation",
        "oracle_sensitivity",
        "paired_oracle_comparison",
        "analytical_validation",
        "convergence_analysis",
    ],
)
def test_report_envelope(report_type):
    payload = {"value": 100.0}

    report = _report_envelope(
        report_type,
        payload,
    )

    assert set(report) == {
        "schema_version",
        "report_type",
        "reproducibility",
        "data",
    }

    assert report["schema_version"] == SCHEMA_VERSION
    assert report["report_type"] == report_type
    assert report["data"] == payload
    assert report["reproducibility"] == _reproducibility_metadata()


def test_simulation_report_default(simulation_result):
    report = build_simulation_report(simulation_result)

    assert report["report_type"] == "simulation"
    assert report["schema_version"] == SCHEMA_VERSION

    payload = report["data"]

    assert set(payload) == {
        "configuration",
        "risk_summary",
    }

    assert payload["configuration"] == _normalize(
        simulation_result.config,
    )

    assert payload["risk_summary"] == _normalize(
        simulation_result.risk_summary,
    )


def test_simulation_report_configuration(simulation_result):
    report = build_simulation_report(simulation_result)

    configuration = report["data"]["configuration"]

    assert configuration["market"]["model"] == "gbm"
    assert configuration["market"]["initial_price"] == 100.0
    assert configuration["simulation"]["seed"] == 42
    assert configuration["simulation"]["path_count"] == 4
    assert configuration["risk"]["var_levels"] == [0.95, 0.99]


def test_simulation_report_risk_summary(simulation_result):
    report = build_simulation_report(simulation_result)

    summary = report["data"]["risk_summary"]

    assert summary["path_count"] == 4
    assert summary["expected_bad_debt"]["estimate"] == 0.0
    assert summary["expected_protocol_loss"]["estimate"] == 0.0
    assert len(summary["tail_risk"]) == 2


def test_simulation_report_with_paths(simulation_result):
    report = build_simulation_report(
        simulation_result,
        include_paths=True,
    )

    paths = report["data"]["paths"]

    assert len(paths) == len(simulation_result.paths)

    assert [path["path_id"] for path in paths] == [0, 1, 2, 3]

    assert all("observations" not in path for path in paths)


def test_simulation_report_with_observations(simulation_result):
    report = build_simulation_report(
        simulation_result,
        include_paths=True,
        include_observations=True,
    )

    paths = report["data"]["paths"]

    assert len(paths[0]["observations"]) == 4
    assert paths[1]["observations"] == []
    assert len(paths[2]["observations"]) == 4
    assert paths[3]["observations"] == []

    assert [item["timestamp"] for item in paths[0]["observations"]] == [0, 60, 120, 180]


def test_simulation_report_observation_fields(simulation_result):
    report = build_simulation_report(
        simulation_result,
        include_paths=True,
        include_observations=True,
    )

    observation = report["data"]["paths"][0]["observations"][0]

    assert observation["timestamp"] == 0
    assert observation["market_price"] == 100.0
    assert observation["oracle_price"] == 100.0
    assert observation["execution_price"] == pytest.approx(99.0)
    assert observation["liquidation_eligible"] is False
    assert observation["liquidation_executed"] is False


def test_simulation_report_observations_require_paths(simulation_result):
    with pytest.raises(
        ValueError,
        match="Observations require individual path results",
    ):
        build_simulation_report(
            simulation_result,
            include_observations=True,
        )


def test_simulation_report_empty_paths(simulation_result):
    result = replace(
        simulation_result,
        paths=(),
    )

    report = build_simulation_report(
        result,
        include_paths=True,
    )

    assert report["data"]["paths"] == []


def test_simulation_report_preserves_source(simulation_result):
    original = simulation_result.paths[0].observations

    build_simulation_report(
        simulation_result,
        include_paths=True,
        include_observations=False,
    )

    assert simulation_result.paths[0].observations == original
    assert len(original) == 4


def test_simulation_report_closed_position(config):
    closed_config = replace(
        config,
        position=replace(
            config.position,
            outstanding_debt=0.0,
        ),
    )

    result = run_simulation(
        closed_config,
        observation_path_ids=(0,),
    )

    report = build_simulation_report(
        result,
        include_paths=True,
        include_observations=True,
    )

    path = report["data"]["paths"][0]

    assert path["minimum_health_factor"] is None
    assert path["observations"][0]["health_factor"] is None


def test_sensitivity_report(sensitivity_result):
    alternative = replace(
        sensitivity_result,
        oracle_config=replace(
            sensitivity_result.oracle_config,
            heartbeat_seconds=120,
        ),
    )

    report = build_sensitivity_report(
        [sensitivity_result, alternative],
    )

    assert report["report_type"] == "oracle_sensitivity"
    assert report["data"]["policy_count"] == 2

    policies = report["data"]["policies"]

    assert policies[0] == _normalize(sensitivity_result)
    assert policies[1] == _normalize(alternative)


def test_sensitivity_report_empty():
    report = build_sensitivity_report(())

    assert report["data"] == {
        "policy_count": 0,
        "policies": [],
    }


def test_paired_comparison_report(paired_result):
    report = build_paired_comparison_report(paired_result)

    assert report["report_type"] == "paired_oracle_comparison"

    assert report["data"]["difference_convention"] == ("alternative_minus_baseline")

    assert report["data"]["comparison"] == _normalize(
        paired_result,
    )


def test_analytical_report(analytical_result):
    report = build_analytical_report(analytical_result)

    assert report["report_type"] == "analytical_validation"

    assert report["data"]["benchmark"] == _normalize(
        analytical_result,
    )


def test_convergence_report(convergence_result):
    alternative = replace(
        convergence_result,
        time_step_seconds=30,
    )

    report = build_convergence_report(
        [convergence_result],
        [alternative],
    )

    assert report["report_type"] == "convergence_analysis"

    assert report["data"]["path_count_convergence"] == [
        _normalize(convergence_result),
    ]

    assert report["data"]["time_step_convergence"] == [
        _normalize(alternative),
    ]


def test_convergence_report_empty():
    report = build_convergence_report((), ())

    assert report["data"] == {
        "path_count_convergence": [],
        "time_step_convergence": [],
    }


@pytest.mark.parametrize(
    "indent",
    [0, 1, 2, 4, 8],
)
def test_report_to_json_indentation(indent):
    report = {
        "value": 100.0,
        "nested": {"active": True},
    }

    encoded = report_to_json(
        report,
        indent=indent,
    )

    assert json.loads(encoded) == report

    assert encoded == json.dumps(
        report,
        indent=indent,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
    )


def test_report_to_json_sorted_keys():
    encoded = report_to_json(
        {"z": 1, "a": 2, "m": 3},
    )

    assert list(json.loads(encoded)) == ["a", "m", "z"]


@pytest.mark.parametrize(
    "value",
    [
        "évaluation",
        "Risikoprüfung",
        "日本語",
        "€",
        "oracle — market",
    ],
)
def test_report_to_json_unicode(value):
    encoded = report_to_json({"value": value})

    assert value in encoded
    assert json.loads(encoded)["value"] == value


@pytest.mark.parametrize(
    "value",
    [
        math.inf,
        -math.inf,
        math.nan,
    ],
)
def test_report_to_json_nonfinite(value):
    encoded = report_to_json({"value": value})

    assert json.loads(encoded) == {"value": None}
    assert "Infinity" not in encoded
    assert "NaN" not in encoded


def test_report_to_json_nested_nonfinite():
    encoded = report_to_json(
        {
            "values": [
                math.inf,
                math.nan,
                -math.inf,
            ],
        },
    )

    assert json.loads(encoded) == {
        "values": [None, None, None],
    }


def test_report_to_json_deterministic(simulation_result):
    report = build_simulation_report(
        simulation_result,
        include_paths=True,
    )

    assert report_to_json(report) == report_to_json(report)


def test_report_to_json_invalid_object():
    with pytest.raises(
        TypeError,
        match="Unsupported report value",
    ):
        report_to_json({"value": object()})


@pytest.mark.parametrize(
    "as_string",
    [True, False],
)
def test_write_json_report(tmp_path, as_string):
    destination = tmp_path / "nested" / "report.json"

    report = {
        "schema_version": SCHEMA_VERSION,
        "value": 100.0,
        "label": "évaluation",
    }

    argument = str(destination) if as_string else destination

    result = write_json_report(
        report,
        argument,
    )

    assert result == destination
    assert destination.is_file()

    content = destination.read_bytes()

    assert content.endswith(b"\n")
    assert b"\r\n" not in content
    assert json.loads(content.decode("utf-8")) == report


def test_write_json_report_overwrite(tmp_path):
    destination = tmp_path / "report.json"

    write_json_report({"value": 1}, destination)
    write_json_report({"value": 2}, destination)

    assert json.loads(
        destination.read_text(encoding="utf-8"),
    ) == {"value": 2}


def test_write_json_report_existing_directory(tmp_path):
    destination = tmp_path / "report.json"

    assert write_json_report({}, destination) == destination

    assert destination.read_text(encoding="utf-8") == "{}\n"


def test_write_json_report_simulation(tmp_path, simulation_result):
    report = build_simulation_report(
        simulation_result,
        include_paths=True,
        include_observations=True,
    )

    destination = write_json_report(
        report,
        tmp_path / "simulation.json",
    )

    assert (
        json.loads(
            destination.read_text(encoding="utf-8"),
        )
        == report
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({}, {}),
        ({"value": 1}, {"value": 1}),
        ({"value": None}, {"value": None}),
        ({"active": True}, {"active": True}),
        (
            {"risk": {"estimate": 0.25}},
            {"risk.estimate": 0.25},
        ),
        (
            {"a": {"b": {"c": 1}}},
            {"a.b.c": 1},
        ),
        (
            {"values": [1, 2, 3]},
            {"values": "[1,2,3]"},
        ),
        (
            {"values": []},
            {"values": "[]"},
        ),
        (
            {"values": [True, None]},
            {"values": "[true,null]"},
        ),
        (
            {"values": [{"a": 1}]},
            {"values": '[{"a":1}]'},
        ),
        (
            {"nested": {"values": [1, 2]}},
            {"nested.values": "[1,2]"},
        ),
        (
            {"empty": {}},
            {},
        ),
        (
            {"values": ["évaluation"]},
            {"values": '["évaluation"]'},
        ),
    ],
)
def test_flatten(value, expected):
    assert _flatten(value) == expected


def test_flatten_explicit_prefix():
    assert _flatten(
        {"estimate": 0.25},
        "risk",
    ) == {"risk.estimate": 0.25}


def test_flatten_multiple_fields():
    value = {
        "path_id": 1,
        "risk": {
            "estimate": 0.25,
            "lower": 0.1,
            "upper": 0.4,
        },
        "active": True,
        "levels": [0.95, 0.99],
    }

    assert _flatten(value) == {
        "path_id": 1,
        "risk.estimate": 0.25,
        "risk.lower": 0.1,
        "risk.upper": 0.4,
        "active": True,
        "levels": "[0.95,0.99]",
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, ""),
        (True, "true"),
        (False, "false"),
        ("oracle", "oracle"),
        ("", ""),
        (0, 0),
        (1, 1),
        (-1, -1),
        (0.0, 0.0),
        (1.25, 1.25),
        (-1.25, -1.25),
        ([], "[]"),
        ([1, 2], "[1,2]"),
        ([True, None], "[true,null]"),
        ({}, "{}"),
        ({"value": 1}, '{"value":1}'),
        ({"value": "€"}, '{"value":"€"}'),
    ],
)
def test_csv_value(value, expected):
    assert _csv_value(value) == expected


def test_write_csv_empty(tmp_path):
    destination = tmp_path / "empty.csv"

    with pytest.raises(
        ValueError,
        match="CSV export requires at least one record",
    ):
        _write_csv([], destination)

    assert not destination.exists()


@pytest.mark.parametrize(
    "as_string",
    [True, False],
)
def test_write_csv_destination(tmp_path, as_string):
    destination = tmp_path / "nested" / "report.csv"

    argument = str(destination) if as_string else destination

    result = _write_csv(
        [{"value": 100}],
        argument,
    )

    assert result == destination
    assert destination.is_file()
    assert read_csv(destination) == [{"value": "100"}]


def test_write_csv_nested_fields(tmp_path):
    destination = _write_csv(
        [
            {
                "path_id": 1,
                "risk": {
                    "estimate": 0.25,
                    "lower": 0.1,
                },
                "active": True,
                "missing": None,
            },
        ],
        tmp_path / "nested.csv",
    )

    assert read_csv(destination) == [
        {
            "path_id": "1",
            "risk.estimate": "0.25",
            "risk.lower": "0.1",
            "active": "true",
            "missing": "",
        },
    ]


def test_write_csv_heterogeneous_rows(tmp_path):
    destination = _write_csv(
        [
            {"a": 1, "b": 2},
            {"a": 3, "c": 4},
        ],
        tmp_path / "heterogeneous.csv",
    )

    rows = read_csv(destination)

    assert list(rows[0]) == ["a", "b", "c"]

    assert rows == [
        {"a": "1", "b": "2", "c": ""},
        {"a": "3", "b": "", "c": "4"},
    ]


@pytest.mark.parametrize(
    "value",
    [
        "évaluation",
        "risk,market",
        'quoted "value"',
        "first\nsecond",
        "€",
    ],
)
def test_write_csv_escaped_values(tmp_path, value):
    destination = _write_csv(
        [{"value": value}],
        tmp_path / "escaped.csv",
    )

    assert read_csv(destination) == [{"value": value}]


def test_write_csv_list_serialization(tmp_path):
    destination = _write_csv(
        [
            {
                "values": [1, True, None],
            },
        ],
        tmp_path / "list.csv",
    )

    rows = read_csv(destination)

    assert json.loads(rows[0]["values"]) == [
        1,
        True,
        None,
    ]


def test_write_csv_line_endings(tmp_path):
    destination = _write_csv(
        [{"value": 1}, {"value": 2}],
        tmp_path / "line_endings.csv",
    )

    content = destination.read_bytes()

    assert content == b"value\n1\n2\n"


def test_write_csv_overwrite(tmp_path):
    destination = tmp_path / "overwrite.csv"

    _write_csv([{"value": 1}], destination)
    _write_csv([{"value": 2}], destination)

    assert read_csv(destination) == [{"value": "2"}]


def test_export_risk_summary_csv(tmp_path, simulation_result):
    destination = export_risk_summary_csv(
        simulation_result,
        tmp_path / "risk_summary.csv",
    )

    rows = read_csv(destination)

    assert len(rows) == 1

    row = rows[0]

    assert row["path_count"] == "4"

    assert (
        float(
            row["expected_bad_debt.estimate"],
        )
        == 0.0
    )

    assert (
        float(
            row["expected_protocol_loss.estimate"],
        )
        == 0.0
    )

    assert (
        float(
            row["bad_debt_probability.confidence_level"],
        )
        == 0.95
    )

    assert json.loads(row["tail_risk"]) == _normalize(
        simulation_result.risk_summary.tail_risk,
    )


def test_export_tail_risk_csv(tmp_path, simulation_result):
    destination = export_tail_risk_csv(
        simulation_result,
        tmp_path / "tail_risk.csv",
    )

    rows = read_csv(destination)

    assert len(rows) == 2

    assert [float(row["confidence_level"]) for row in rows] == [0.95, 0.99]

    for row in rows:
        assert float(row["value_at_risk"]) == 0.0
        assert float(row["expected_shortfall"]) == 0.0


def test_export_tail_risk_csv_empty(tmp_path, simulation_result):
    result = replace(
        simulation_result,
        risk_summary=replace(
            simulation_result.risk_summary,
            tail_risk=(),
        ),
    )

    with pytest.raises(
        ValueError,
        match="CSV export requires at least one record",
    ):
        export_tail_risk_csv(
            result,
            tmp_path / "empty_tail.csv",
        )


def test_export_path_results_csv(tmp_path, simulation_result):
    destination = export_path_results_csv(
        simulation_result,
        tmp_path / "paths.csv",
    )

    rows = read_csv(destination)

    assert len(rows) == 4

    assert [int(row["path_id"]) for row in rows] == [0, 1, 2, 3]

    for row in rows:
        assert "observations" not in row
        assert float(row["terminal_market_price"]) == pytest.approx(100.0)
        assert float(row["terminal_bad_debt"]) == 0.0
        assert row["ever_liquidation_executed"] == "false"


def test_export_path_results_csv_empty(tmp_path, simulation_result):
    result = replace(
        simulation_result,
        paths=(),
    )

    with pytest.raises(
        ValueError,
        match="CSV export requires at least one record",
    ):
        export_path_results_csv(
            result,
            tmp_path / "empty_paths.csv",
        )


def test_export_path_observations_csv(tmp_path, simulation_result):
    destination = export_path_observations_csv(
        simulation_result,
        tmp_path / "observations.csv",
    )

    rows = read_csv(destination)

    assert len(rows) == 8

    assert {int(row["path_id"]) for row in rows} == {0, 2}

    for path_id in (0, 2):
        timestamps = [int(row["timestamp"]) for row in rows if int(row["path_id"]) == path_id]

        assert timestamps == [0, 60, 120, 180]


def test_export_path_observations_csv_fields(
    tmp_path,
    simulation_result,
):
    destination = export_path_observations_csv(
        simulation_result,
        tmp_path / "observation_fields.csv",
    )

    row = read_csv(destination)[0]

    assert row["path_id"] == "0"
    assert row["timestamp"] == "0"
    assert float(row["market_price"]) == 100.0
    assert float(row["oracle_price"]) == 100.0
    assert float(row["execution_price"]) == pytest.approx(99.0)
    assert row["liquidation_eligible"] == "false"
    assert row["liquidation_executed"] == "false"


def test_export_path_observations_csv_empty(tmp_path, config):
    result = run_simulation(config)

    with pytest.raises(
        ValueError,
        match="CSV export requires at least one record",
    ):
        export_path_observations_csv(
            result,
            tmp_path / "empty_observations.csv",
        )


def test_export_closed_position_csv(tmp_path, config):
    closed_config = replace(
        config,
        position=replace(
            config.position,
            outstanding_debt=0.0,
        ),
    )

    result = run_simulation(
        closed_config,
        observation_path_ids=(0,),
    )

    paths = export_path_results_csv(
        result,
        tmp_path / "closed_paths.csv",
    )

    observations = export_path_observations_csv(
        result,
        tmp_path / "closed_observations.csv",
    )

    assert read_csv(paths)[0]["minimum_health_factor"] == ""
    assert read_csv(observations)[0]["health_factor"] == ""


def test_export_sensitivity_csv(tmp_path, sensitivity_result):
    alternative = replace(
        sensitivity_result,
        oracle_config=replace(
            sensitivity_result.oracle_config,
            heartbeat_seconds=120,
        ),
    )

    destination = export_sensitivity_csv(
        [sensitivity_result, alternative],
        tmp_path / "sensitivity.csv",
    )

    rows = read_csv(destination)

    assert len(rows) == 2

    assert [int(row["oracle_config.heartbeat_seconds"]) for row in rows] == [60, 120]

    assert json.loads(rows[0]["tail_risk"]) == _normalize(
        sensitivity_result.tail_risk,
    )


def test_export_sensitivity_csv_empty(tmp_path):
    with pytest.raises(
        ValueError,
        match="CSV export requires at least one record",
    ):
        export_sensitivity_csv(
            (),
            tmp_path / "empty_sensitivity.csv",
        )


def test_export_paired_comparison_csv(tmp_path, paired_result):
    destination = export_paired_comparison_csv(
        paired_result,
        tmp_path / "paired_comparison.csv",
    )

    rows = read_csv(destination)

    assert len(rows) == 1

    row = rows[0]

    assert row["baseline.heartbeat_seconds"] == "60"
    assert row["alternative.heartbeat_seconds"] == "120"

    assert (
        float(
            row["expected_loss_difference.estimate"],
        )
        == 0.25
    )

    assert (
        float(
            row["expected_bad_debt_difference.estimate"],
        )
        == 0.25
    )

    assert (
        float(
            row["liquidation_probability_difference.estimate"],
        )
        == 0.25
    )


def test_export_analytical_csv(tmp_path, analytical_result):
    destination = export_analytical_csv(
        analytical_result,
        tmp_path / "analytical.csv",
    )

    rows = read_csv(destination)

    assert len(rows) == 1

    row = rows[0]

    assert float(row["initial_price"]) == 100.0
    assert float(row["barrier_price"]) == 80.0
    assert float(row["analytical_probability"]) == 0.3
    assert float(row["discrete_probability.estimate"]) == 0.25
    assert float(row["bridge_probability.estimate"]) == 0.25
    assert float(row["bridge_absolute_error"]) == 0.05


def test_export_convergence_csv(tmp_path, convergence_result):
    alternative = replace(
        convergence_result,
        path_count=2000,
        time_step_seconds=30,
    )

    destination = export_convergence_csv(
        [convergence_result, alternative],
        tmp_path / "convergence.csv",
    )

    rows = read_csv(destination)

    assert len(rows) == 2

    assert [int(row["path_count"]) for row in rows] == [1000, 2000]

    assert [int(row["time_step_seconds"]) for row in rows] == [60, 30]


def test_export_convergence_csv_empty(tmp_path):
    with pytest.raises(
        ValueError,
        match="CSV export requires at least one record",
    ):
        export_convergence_csv(
            (),
            tmp_path / "empty_convergence.csv",
        )


@pytest.mark.parametrize(
    "report_type",
    [
        "simulation",
        "sensitivity",
        "paired",
        "analytical",
        "convergence",
    ],
)
def test_report_json_roundtrip(
    report_type,
    simulation_result,
    sensitivity_result,
    paired_result,
    analytical_result,
    convergence_result,
):
    reports = {
        "simulation": build_simulation_report(
            simulation_result,
            include_paths=True,
            include_observations=True,
        ),
        "sensitivity": build_sensitivity_report(
            [sensitivity_result],
        ),
        "paired": build_paired_comparison_report(
            paired_result,
        ),
        "analytical": build_analytical_report(
            analytical_result,
        ),
        "convergence": build_convergence_report(
            [convergence_result],
            [convergence_result],
        ),
    }

    report = reports[report_type]

    assert json.loads(report_to_json(report)) == report


def test_simulation_report_reproducibility(config):
    first = run_simulation(
        config,
        observation_path_ids=(0,),
    )

    second = run_simulation(
        config,
        observation_path_ids=(0,),
    )

    first_report = build_simulation_report(
        first,
        include_paths=True,
        include_observations=True,
    )

    second_report = build_simulation_report(
        second,
        include_paths=True,
        include_observations=True,
    )

    assert report_to_json(first_report) == report_to_json(second_report)
