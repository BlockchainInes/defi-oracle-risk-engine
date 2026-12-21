import argparse
import csv
import json
import runpy
import sys
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from unittest.mock import Mock

import pytest

from risk_engine import cli
from risk_engine.models import (
    EngineConfig,
    ExecutionConfig,
    MarketConfig,
    MarketModel,
    OracleConfig,
    PositionConfig,
    RiskConfig,
    SimulationConfig,
)


@pytest.fixture
def config():
    return EngineConfig(
        market=MarketConfig(
            model=MarketModel.GBM,
            initial_price=100.0,
            annual_drift=0.0,
            annual_volatility=0.2,
            jump_intensity=0.0,
            jump_mean=0.0,
            jump_volatility=0.0,
        ),
        oracle=OracleConfig(
            heartbeat_seconds=120,
            deviation_threshold=0.01,
            publication_delay_seconds=60,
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
            horizon_seconds=360,
            time_step_seconds=60,
            path_count=8,
            seed=42,
        ),
        risk=RiskConfig(
            confidence_level=0.95,
            var_levels=(0.95, 0.99),
        ),
    )


@pytest.fixture
def configured_cli(monkeypatch, config):
    loader = Mock(return_value=config)
    monkeypatch.setattr(cli, "load_config", loader)
    return loader


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1", 1),
        ("10", 10),
        ("1000", 1000),
        ("+5", 5),
        (" 12 ", 12),
    ],
)
def test_positive_int(value, expected):
    assert cli._positive_int(value) == expected


@pytest.mark.parametrize("value", ["0", "-1", "-100"])
def test_positive_int_rejects_nonpositive_values(value):
    with pytest.raises(argparse.ArgumentTypeError, match="positive"):
        cli._positive_int(value)


@pytest.mark.parametrize("value", ["", "abc", "1.5", "nan", "inf"])
def test_positive_int_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        cli._positive_int(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0", 0),
        ("1", 1),
        ("42", 42),
        ("100000", 100000),
        (" 10 ", 10),
    ],
)
def test_nonnegative_int(value, expected):
    assert cli._nonnegative_int(value) == expected


@pytest.mark.parametrize("value", ["-1", "-10", "-1000"])
def test_nonnegative_int_rejects_negative_values(value):
    with pytest.raises(argparse.ArgumentTypeError, match="nonnegative"):
        cli._nonnegative_int(value)


@pytest.mark.parametrize("value", ["", "abc", "1.5", "nan", "inf"])
def test_nonnegative_int_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        cli._nonnegative_int(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1", (1,)),
        ("1,2", (1, 2)),
        ("10,20,30", (10, 20, 30)),
        (" 10, 20, 30 ", (10, 20, 30)),
        ("30,10,20", (30, 10, 20)),
    ],
)
def test_positive_int_sequence(value, expected):
    assert cli._positive_int_sequence(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "abc",
        "1,abc",
        "1,",
        ",1",
        "1,,2",
        "1.5,2",
    ],
)
def test_positive_int_sequence_rejects_invalid_values(value):
    with pytest.raises(
        argparse.ArgumentTypeError,
        match="Expected comma-separated integers",
    ):
        cli._positive_int_sequence(value)


@pytest.mark.parametrize("value", ["0,1", "1,-2", "-1", "0"])
def test_positive_int_sequence_rejects_nonpositive_values(value):
    with pytest.raises(argparse.ArgumentTypeError, match="positive"):
        cli._positive_int_sequence(value)


@pytest.mark.parametrize("value", ["1,1", "1,2,1", "10,10,20"])
def test_positive_int_sequence_rejects_duplicates(value):
    with pytest.raises(argparse.ArgumentTypeError, match="unique"):
        cli._positive_int_sequence(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("60,0.01,0", OracleConfig(60, 0.01, 0)),
        ("3600,0.005,60", OracleConfig(3600, 0.005, 60)),
        ("1,1.0,0", OracleConfig(1, 1.0, 0)),
        ("120,0.1,30", OracleConfig(120, 0.1, 30)),
        ("60,1e-3,10", OracleConfig(60, 0.001, 10)),
    ],
)
def test_oracle_policy(value, expected):
    assert cli._oracle_policy(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "60",
        "60,0.01",
        "60,0.01,0,1",
    ],
)
def test_oracle_policy_rejects_invalid_field_count(value):
    with pytest.raises(argparse.ArgumentTypeError, match="Expected heartbeat"):
        cli._oracle_policy(value)


@pytest.mark.parametrize(
    "value",
    [
        "abc,0.01,0",
        "60,abc,0",
        "60,0.01,abc",
        "1.5,0.01,0",
        "60,0.01,1.5",
    ],
)
def test_oracle_policy_rejects_invalid_field_types(value):
    with pytest.raises(argparse.ArgumentTypeError, match="Invalid oracle policy"):
        cli._oracle_policy(value)


@pytest.mark.parametrize("value", ["0,0.01,0", "-1,0.01,0"])
def test_oracle_policy_rejects_invalid_heartbeat(value):
    with pytest.raises(argparse.ArgumentTypeError, match="Heartbeat"):
        cli._oracle_policy(value)


@pytest.mark.parametrize(
    "value",
    [
        "60,0,0",
        "60,-0.01,0",
        "60,1.01,0",
        "60,nan,0",
        "60,inf,0",
        "60,-inf,0",
    ],
)
def test_oracle_policy_rejects_invalid_deviation(value):
    with pytest.raises(argparse.ArgumentTypeError, match="Deviation threshold"):
        cli._oracle_policy(value)


@pytest.mark.parametrize("value", ["60,0.01,-1", "60,0.01,-100"])
def test_oracle_policy_rejects_negative_delay(value):
    with pytest.raises(argparse.ArgumentTypeError, match="Publication delay"):
        cli._oracle_policy(value)


def test_parser_program_name():
    assert cli._build_parser().prog == cli.PROGRAM_NAME


@pytest.mark.parametrize(
    ("arguments", "command"),
    [
        (["simulate"], "simulate"),
        (["sensitivity", "--policy", "60,0.01,0"], "sensitivity"),
        (["compare", "--alternative", "60,0.01,0"], "compare"),
        (["validate"], "validate"),
        (["convergence"], "convergence"),
    ],
)
def test_parser_commands(arguments, command):
    args = cli._build_parser().parse_args(arguments)

    assert args.command == command
    assert args.config == Path(cli.DEFAULT_CONFIG)
    assert args.paths is None
    assert args.seed is None
    assert args.output is None
    assert args.csv_dir is None


def test_parser_simulation_defaults():
    args = cli._build_parser().parse_args(["simulate"])

    assert args.include_paths is False
    assert args.include_observations is False
    assert args.record_paths == 0


def test_parser_simulation_options():
    args = cli._build_parser().parse_args(
        [
            "simulate",
            "--config",
            "scenario.json",
            "--paths",
            "20",
            "--seed",
            "0",
            "--output",
            "report.json",
            "--csv-dir",
            "exports",
            "--include-paths",
            "--include-observations",
            "--record-paths",
            "2",
        ]
    )

    assert args.config == Path("scenario.json")
    assert args.paths == 20
    assert args.seed == 0
    assert args.output == Path("report.json")
    assert args.csv_dir == Path("exports")
    assert args.include_paths is True
    assert args.include_observations is True
    assert args.record_paths == 2


def test_parser_sensitivity_options():
    args = cli._build_parser().parse_args(
        [
            "sensitivity",
            "--policy",
            "60,0.01,0",
            "--policy",
            "120,0.02,60",
            "--include-baseline",
        ]
    )

    assert args.policy == [
        OracleConfig(60, 0.01, 0),
        OracleConfig(120, 0.02, 60),
    ]
    assert args.include_baseline is True


def test_parser_compare_options():
    args = cli._build_parser().parse_args(["compare", "--alternative", "60,0.01,0"])

    assert args.alternative == OracleConfig(60, 0.01, 0)


def test_parser_validation_options():
    args = cli._build_parser().parse_args(["validate", "--time-step", "120"])

    assert args.time_step == 120


def test_parser_convergence_defaults():
    args = cli._build_parser().parse_args(["convergence"])

    assert args.path_counts == (1000, 5000, 10000, 50000, 100000)
    assert args.time_steps == (21600, 10800, 3600, 1800, 900)
    assert args.reference_time_step == 3600


def test_parser_convergence_options():
    args = cli._build_parser().parse_args(
        [
            "convergence",
            "--path-counts",
            "4,8,16",
            "--time-steps",
            "120,60",
            "--reference-time-step",
            "60",
        ]
    )

    assert args.path_counts == (4, 8, 16)
    assert args.time_steps == (120, 60)
    assert args.reference_time_step == 60


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["unknown"],
        ["simulate", "--paths", "0"],
        ["simulate", "--paths", "-1"],
        ["simulate", "--paths", "abc"],
        ["simulate", "--seed", "-1"],
        ["simulate", "--record-paths", "-1"],
        ["simulate", "--unknown"],
        ["sensitivity"],
        ["sensitivity", "--policy", "invalid"],
        ["compare"],
        ["compare", "--alternative", "0,0.01,0"],
        ["validate", "--time-step", "0"],
        ["convergence", "--path-counts", "4,4"],
        ["convergence", "--time-steps", "0,60"],
        ["convergence", "--reference-time-step", "-1"],
    ],
)
def test_parser_rejects_invalid_arguments(arguments, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(arguments)

    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize(
    "arguments",
    [
        ["--help"],
        ["simulate", "--help"],
        ["sensitivity", "--help"],
        ["compare", "--help"],
        ["validate", "--help"],
        ["convergence", "--help"],
    ],
)
def test_cli_help(arguments, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(arguments)

    assert exc.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])

    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == (f"{cli.PROGRAM_NAME} {version(cli.PACKAGE_NAME)}")


@pytest.mark.parametrize(
    ("paths", "seed"),
    [
        (None, None),
        (16, None),
        (None, 0),
        (16, 123),
    ],
)
def test_load_configuration(
    configured_cli,
    config,
    paths,
    seed,
):
    args = argparse.Namespace(
        config=Path("scenario.json"),
        paths=paths,
        seed=seed,
    )

    result = cli._load_configuration(args)

    configured_cli.assert_called_once_with(Path("scenario.json"))

    assert result.simulation.path_count == (
        config.simulation.path_count if paths is None else paths
    )
    assert result.simulation.seed == (config.simulation.seed if seed is None else seed)
    assert result.market == config.market
    assert result.oracle == config.oracle
    assert result.position == config.position
    assert result.execution == config.execution
    assert result.risk == config.risk
    assert config.simulation.path_count == 8
    assert config.simulation.seed == 42


def test_emit_report_stdout(capsys):
    report = {"schema_version": "1.0.0", "data": {"value": 42}}

    cli._emit_report(report, None)

    assert json.loads(capsys.readouterr().out) == report


def test_emit_report_file(tmp_path, capsys):
    report = {"schema_version": "1.0.0", "data": {"value": 42}}
    destination = tmp_path / "nested" / "report.json"

    cli._emit_report(report, destination)

    assert json.loads(destination.read_text(encoding="utf-8")) == report
    assert f"JSON report: {destination}" in capsys.readouterr().out


def test_barrier_price(config):
    assert cli._barrier_price(config) == pytest.approx(87.5)


@pytest.mark.parametrize("quantity", [0.0, -1.0])
def test_barrier_rejects_nonpositive_collateral(config, quantity):
    scenario = replace(
        config,
        position=replace(
            config.position,
            collateral_quantity=quantity,
        ),
    )

    with pytest.raises(ValueError, match="positive collateral"):
        cli._barrier_price(scenario)


@pytest.mark.parametrize("debt", [0.0, -1.0])
def test_barrier_rejects_nonpositive_debt(config, debt):
    scenario = replace(
        config,
        position=replace(
            config.position,
            outstanding_debt=debt,
        ),
    )

    with pytest.raises(ValueError, match="positive debt"):
        cli._barrier_price(scenario)


def test_simulate_stdout(configured_cli, capsys):
    assert cli.main(["simulate"]) == 0

    report = json.loads(capsys.readouterr().out)

    assert report["report_type"] == "simulation"
    assert report["schema_version"] == "1.0.0"
    assert report["data"]["risk_summary"]["path_count"] == 8
    assert "paths" not in report["data"]


def test_simulate_configuration_overrides(configured_cli, capsys):
    assert (
        cli.main(
            [
                "simulate",
                "--paths",
                "4",
                "--seed",
                "123",
            ]
        )
        == 0
    )

    report = json.loads(capsys.readouterr().out)
    simulation = report["data"]["configuration"]["simulation"]

    assert simulation["path_count"] == 4
    assert simulation["seed"] == 123


def test_simulate_includes_paths(configured_cli, capsys):
    assert cli.main(["simulate", "--include-paths"]) == 0

    report = json.loads(capsys.readouterr().out)
    paths = report["data"]["paths"]

    assert len(paths) == 8
    assert [path["path_id"] for path in paths] == list(range(8))
    assert all("observations" not in path for path in paths)


def test_simulate_includes_observations(configured_cli, capsys):
    assert (
        cli.main(
            [
                "simulate",
                "--include-paths",
                "--include-observations",
                "--record-paths",
                "2",
            ]
        )
        == 0
    )

    report = json.loads(capsys.readouterr().out)
    paths = report["data"]["paths"]

    assert len(paths[0]["observations"]) == 7
    assert len(paths[1]["observations"]) == 7
    assert all(path["observations"] == [] for path in paths[2:])


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (
            ["--record-paths", "9"],
            "Recorded path count exceeds simulation path count",
        ),
        (
            ["--include-observations"],
            "Observations require --include-paths",
        ),
        (
            ["--include-paths", "--include-observations"],
            "Observations require --record-paths",
        ),
    ],
)
def test_simulate_rejects_invalid_observation_options(
    configured_cli,
    capsys,
    arguments,
    message,
):
    assert cli.main(["simulate", *arguments]) == 1

    captured = capsys.readouterr()

    assert message in captured.err
    assert captured.out == ""


@pytest.mark.parametrize("record_paths", [0, 2])
def test_simulate_csv_exports(
    configured_cli,
    tmp_path,
    record_paths,
):
    destination = tmp_path / "report.json"
    csv_dir = tmp_path / "csv"

    assert (
        cli.main(
            [
                "simulate",
                "--output",
                str(destination),
                "--csv-dir",
                str(csv_dir),
                "--record-paths",
                str(record_paths),
            ]
        )
        == 0
    )

    expected_files = {
        "risk_summary.csv",
        "tail_risk.csv",
        "path_results.csv",
    }

    if record_paths:
        expected_files.add("path_observations.csv")

    assert {path.name for path in csv_dir.iterdir()} == expected_files

    report = json.loads(destination.read_text(encoding="utf-8"))

    assert report["report_type"] == "simulation"

    with (csv_dir / "path_results.csv").open(
        encoding="utf-8",
        newline="",
    ) as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 8

    with (csv_dir / "tail_risk.csv").open(
        encoding="utf-8",
        newline="",
    ) as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 2

    if record_paths:
        with (csv_dir / "path_observations.csv").open(
            encoding="utf-8",
            newline="",
        ) as handle:
            rows = list(csv.DictReader(handle))

        assert len(rows) == record_paths * 7
        assert {int(row["path_id"]) for row in rows} == set(range(record_paths))


@pytest.mark.parametrize("include_baseline", [False, True])
def test_sensitivity_stdout(
    configured_cli,
    capsys,
    include_baseline,
):
    arguments = [
        "sensitivity",
        "--policy",
        "60,0.01,0",
        "--policy",
        "180,0.02,60",
    ]

    if include_baseline:
        arguments.append("--include-baseline")

    assert cli.main(arguments) == 0

    report = json.loads(capsys.readouterr().out)

    assert report["report_type"] == "oracle_sensitivity"
    assert report["data"]["policy_count"] == (3 if include_baseline else 2)


def test_sensitivity_csv_export(configured_cli, tmp_path):
    assert (
        cli.main(
            [
                "sensitivity",
                "--policy",
                "60,0.01,0",
                "--include-baseline",
                "--csv-dir",
                str(tmp_path),
            ]
        )
        == 0
    )

    destination = tmp_path / "oracle_sensitivity.csv"

    with destination.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 2


def test_sensitivity_rejects_duplicate_policies(
    configured_cli,
    capsys,
):
    assert (
        cli.main(
            [
                "sensitivity",
                "--policy",
                "60,0.01,0",
                "--policy",
                "60,0.01,0",
            ]
        )
        == 1
    )

    assert "unique" in capsys.readouterr().err


def test_compare_stdout(configured_cli, capsys):
    assert cli.main(["compare", "--alternative", "60,0.01,0"]) == 0

    report = json.loads(capsys.readouterr().out)

    assert report["report_type"] == "paired_oracle_comparison"
    assert report["data"]["difference_convention"] == ("alternative_minus_baseline")

    comparison = report["data"]["comparison"]

    assert comparison["baseline"]["heartbeat_seconds"] == 120
    assert comparison["alternative"]["heartbeat_seconds"] == 60
    assert comparison["expected_loss_difference"]["sample_size"] == 8


def test_compare_csv_export(configured_cli, tmp_path):
    assert (
        cli.main(
            [
                "compare",
                "--alternative",
                "60,0.01,0",
                "--csv-dir",
                str(tmp_path),
            ]
        )
        == 0
    )

    destination = tmp_path / "paired_oracle_comparison.csv"

    with destination.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 1


@pytest.mark.parametrize("time_step", [None, 120])
def test_validate_stdout(
    configured_cli,
    capsys,
    time_step,
):
    arguments = ["validate"]

    if time_step is not None:
        arguments.extend(["--time-step", str(time_step)])

    assert cli.main(arguments) == 0

    report = json.loads(capsys.readouterr().out)
    benchmark = report["data"]["benchmark"]

    assert report["report_type"] == "analytical_validation"
    assert benchmark["initial_price"] == 100.0
    assert benchmark["barrier_price"] == pytest.approx(87.5)
    assert 0.0 <= benchmark["analytical_probability"] <= 1.0
    assert benchmark["discrete_probability"]["sample_size"] == 8
    assert benchmark["bridge_probability"]["sample_size"] == 8


def test_validate_csv_export(configured_cli, tmp_path):
    assert (
        cli.main(
            [
                "validate",
                "--csv-dir",
                str(tmp_path),
            ]
        )
        == 0
    )

    destination = tmp_path / "analytical_validation.csv"

    with destination.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 1


def test_validate_rejects_incompatible_time_step(
    configured_cli,
    capsys,
):
    assert cli.main(["validate", "--time-step", "100"]) == 1

    assert "divisible" in capsys.readouterr().err


def test_convergence_stdout(configured_cli, capsys):
    assert (
        cli.main(
            [
                "convergence",
                "--path-counts",
                "4,8,16",
                "--time-steps",
                "120,60",
                "--reference-time-step",
                "60",
            ]
        )
        == 0
    )

    report = json.loads(capsys.readouterr().out)
    data = report["data"]

    assert report["report_type"] == "convergence_analysis"

    assert [point["path_count"] for point in data["path_count_convergence"]] == [4, 8, 16]

    assert [point["time_step_seconds"] for point in data["time_step_convergence"]] == [120, 60]


def test_convergence_csv_exports(configured_cli, tmp_path):
    assert (
        cli.main(
            [
                "convergence",
                "--path-counts",
                "4,8",
                "--time-steps",
                "120,60",
                "--reference-time-step",
                "60",
                "--csv-dir",
                str(tmp_path),
            ]
        )
        == 0
    )

    assert {path.name for path in tmp_path.iterdir()} == {
        "path_count_convergence.csv",
        "time_step_convergence.csv",
    }

    for destination in tmp_path.iterdir():
        with destination.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        assert len(rows) == 2


def test_convergence_rejects_single_path_count(
    configured_cli,
    capsys,
):
    assert (
        cli.main(
            [
                "convergence",
                "--path-counts",
                "4",
                "--time-steps",
                "120,60",
                "--reference-time-step",
                "60",
            ]
        )
        == 1
    )

    assert "At least two path counts" in capsys.readouterr().err


def test_main_rejects_unsupported_command(
    configured_cli,
    monkeypatch,
    capsys,
):
    parser = Mock()
    parser.parse_args.return_value = argparse.Namespace(
        command="unsupported",
        config=Path("scenario.json"),
        paths=None,
        seed=None,
        output=None,
    )

    monkeypatch.setattr(cli, "_build_parser", lambda: parser)

    assert cli.main([]) == 1

    assert "Unsupported command: unsupported" in capsys.readouterr().err


@pytest.mark.parametrize(
    "exception",
    [
        ValueError("Invalid configuration"),
        TypeError("Invalid configuration type"),
        OSError("Configuration unavailable"),
        FileNotFoundError("Configuration not found"),
        PermissionError("Permission denied"),
        ArithmeticError("Numeric failure"),
        OverflowError("Numeric overflow"),
        ZeroDivisionError("Invalid denominator"),
    ],
)
def test_main_handles_execution_errors(
    configured_cli,
    capsys,
    exception,
):
    configured_cli.side_effect = exception

    assert cli.main(["simulate"]) == 1

    captured = capsys.readouterr()

    assert captured.out == ""
    assert f"Error: {exception}" in captured.err


def test_main_handles_keyboard_interrupt(
    configured_cli,
    capsys,
):
    configured_cli.side_effect = KeyboardInterrupt

    assert cli.main(["simulate"]) == 130

    captured = capsys.readouterr()

    assert captured.out == ""
    assert "Execution interrupted" in captured.err


def test_main_handles_simulation_failure(
    configured_cli,
    monkeypatch,
    capsys,
):
    simulation = Mock(side_effect=ValueError("Simulation failure"))

    monkeypatch.setattr(cli, "run_simulation", simulation)

    assert cli.main(["simulate"]) == 1

    assert "Simulation failure" in capsys.readouterr().err


def test_main_handles_report_write_failure(
    configured_cli,
    monkeypatch,
    tmp_path,
    capsys,
):
    writer = Mock(side_effect=OSError("Report write failure"))

    monkeypatch.setattr(cli, "write_json_report", writer)

    assert (
        cli.main(
            [
                "simulate",
                "--output",
                str(tmp_path / "report.json"),
            ]
        )
        == 1
    )

    assert "Report write failure" in capsys.readouterr().err


def test_main_handles_csv_export_failure(
    configured_cli,
    monkeypatch,
    tmp_path,
    capsys,
):
    exporter = Mock(side_effect=PermissionError("CSV export denied"))

    monkeypatch.setattr(cli, "export_risk_summary_csv", exporter)

    assert (
        cli.main(
            [
                "simulate",
                "--csv-dir",
                str(tmp_path),
            ]
        )
        == 1
    )

    assert "CSV export denied" in capsys.readouterr().err


def test_main_uses_system_arguments(
    configured_cli,
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(
        sys,
        "argv",
        [cli.PROGRAM_NAME, "simulate"],
    )

    assert cli.main() == 0

    assert json.loads(capsys.readouterr().out)["report_type"] == ("simulation")


def test_module_entry_point(
    config,
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(
        "risk_engine.config.load_config",
        Mock(return_value=config),
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [cli.PROGRAM_NAME, "simulate"],
    )

    with pytest.raises(SystemExit) as exc:
        runpy.run_path(
            cli.__file__,
            run_name="__main__",
        )

    assert exc.value.code == 0

    report = json.loads(capsys.readouterr().out)

    assert report["report_type"] == "simulation"
