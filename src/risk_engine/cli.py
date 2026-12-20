import argparse
import sys
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

from risk_engine.analytical import run_analytical_benchmark
from risk_engine.config import load_config
from risk_engine.convergence import (
    run_path_count_convergence,
    run_time_step_convergence,
)
from risk_engine.models import EngineConfig, OracleConfig
from risk_engine.reporting import (
    JsonObject,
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
from risk_engine.sensitivity import (
    compare_oracle_policies,
    run_oracle_sensitivity,
)
from risk_engine.simulation import run_simulation

PROGRAM_NAME = "defi-oracle-risk"
PACKAGE_NAME = "defi-oracle-risk-engine"
DEFAULT_CONFIG = "configs/baseline.json"


def _positive_int(value: str) -> int:
    result = int(value)

    if result <= 0:
        raise argparse.ArgumentTypeError("Value must be positive")

    return result


def _nonnegative_int(value: str) -> int:
    result = int(value)

    if result < 0:
        raise argparse.ArgumentTypeError("Value must be nonnegative")

    return result


def _positive_int_sequence(value: str) -> tuple[int, ...]:
    try:
        values = tuple(_positive_int(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integers") from exc

    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Values must be unique")

    return values


def _oracle_policy(value: str) -> OracleConfig:
    fields = value.split(",")

    if len(fields) != 3:
        raise argparse.ArgumentTypeError(
            "Expected heartbeat_seconds,deviation_threshold,publication_delay_seconds"
        )

    try:
        heartbeat = int(fields[0])
        deviation = float(fields[1])
        delay = int(fields[2])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Invalid oracle policy") from exc

    if heartbeat <= 0:
        raise argparse.ArgumentTypeError("Heartbeat must be positive")

    if not 0.0 < deviation <= 1.0:
        raise argparse.ArgumentTypeError("Deviation threshold must be in (0, 1]")

    if delay < 0:
        raise argparse.ArgumentTypeError("Publication delay must be nonnegative")

    return OracleConfig(
        heartbeat_seconds=heartbeat,
        deviation_threshold=deviation,
        publication_delay_seconds=delay,
    )


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(DEFAULT_CONFIG),
        help="Engine configuration JSON file",
    )
    parser.add_argument(
        "--paths",
        type=_positive_int,
        help="Override the configured Monte Carlo path count",
    )
    parser.add_argument(
        "--seed",
        type=_nonnegative_int,
        help="Override the configured random seed",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination JSON report",
    )
    parser.add_argument(
        "--csv-dir",
        type=Path,
        help="Destination directory for CSV reports",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROGRAM_NAME,
        description=(
            "Quantitative oracle risk, liquidation exposure, "
            "and tail-loss analysis for collateralized DeFi lending."
        ),
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {version(PACKAGE_NAME)}",
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    simulate = commands.add_parser(
        "simulate",
        help="Execute Monte Carlo risk simulation",
    )
    _add_common_arguments(simulate)

    simulate.add_argument(
        "--include-paths",
        action="store_true",
        help="Include individual path results in the JSON report",
    )
    simulate.add_argument(
        "--include-observations",
        action="store_true",
        help="Include recorded path observations in the JSON report",
    )
    simulate.add_argument(
        "--record-paths",
        type=_nonnegative_int,
        default=0,
        help="Number of paths for which observations are retained",
    )

    sensitivity = commands.add_parser(
        "sensitivity",
        help="Evaluate alternative oracle update policies",
    )
    _add_common_arguments(sensitivity)

    sensitivity.add_argument(
        "--policy",
        type=_oracle_policy,
        action="append",
        required=True,
        metavar="HEARTBEAT,DEVIATION,DELAY",
        help="Oracle policy; repeat for multiple scenarios",
    )
    sensitivity.add_argument(
        "--include-baseline",
        action="store_true",
        help="Include the configured baseline oracle policy",
    )

    compare = commands.add_parser(
        "compare",
        help="Execute paired statistical oracle policy comparison",
    )
    _add_common_arguments(compare)

    compare.add_argument(
        "--alternative",
        type=_oracle_policy,
        required=True,
        metavar="HEARTBEAT,DEVIATION,DELAY",
        help="Alternative oracle update policy",
    )

    validate = commands.add_parser(
        "validate",
        help="Execute analytical GBM barrier validation",
    )
    _add_common_arguments(validate)

    validate.add_argument(
        "--time-step",
        type=_positive_int,
        help="Analytical benchmark time step in seconds",
    )

    convergence = commands.add_parser(
        "convergence",
        help="Evaluate Monte Carlo sample size and time discretization convergence",
    )
    _add_common_arguments(convergence)

    convergence.add_argument(
        "--path-counts",
        type=_positive_int_sequence,
        default=(1000, 5000, 10000, 50000, 100000),
        help="Comma-separated Monte Carlo sample sizes",
    )
    convergence.add_argument(
        "--time-steps",
        type=_positive_int_sequence,
        default=(21600, 10800, 3600, 1800, 900),
        help="Comma-separated time steps in seconds",
    )
    convergence.add_argument(
        "--reference-time-step",
        type=_positive_int,
        default=3600,
        help="Fixed time step for sample size convergence",
    )

    return parser


def _load_configuration(args: argparse.Namespace) -> EngineConfig:
    config = load_config(args.config)
    simulation = config.simulation

    if args.paths is not None:
        simulation = replace(
            simulation,
            path_count=args.paths,
        )

    if args.seed is not None:
        simulation = replace(
            simulation,
            seed=args.seed,
        )

    return replace(
        config,
        simulation=simulation,
    )


def _emit_report(
    report: JsonObject,
    destination: Path | None,
) -> None:
    if destination is None:
        print(report_to_json(report))
        return

    path = write_json_report(report, destination)
    print(f"JSON report: {path}")


def _barrier_price(config: EngineConfig) -> float:
    position = config.position

    if position.collateral_quantity <= 0.0:
        raise ValueError("Analytical validation requires positive collateral")

    if position.outstanding_debt <= 0.0:
        raise ValueError("Analytical validation requires positive debt")

    return position.outstanding_debt / (
        position.collateral_quantity * position.liquidation_threshold
    )


def _simulate(
    config: EngineConfig,
    args: argparse.Namespace,
) -> JsonObject:
    if args.record_paths > config.simulation.path_count:
        raise ValueError("Recorded path count exceeds simulation path count")

    if args.include_observations and not args.include_paths:
        raise ValueError("Observations require --include-paths")

    if args.include_observations and args.record_paths == 0:
        raise ValueError("Observations require --record-paths")

    result = run_simulation(
        config,
        observation_path_ids=tuple(range(args.record_paths)),
    )

    if args.csv_dir is not None:
        directory = Path(args.csv_dir)

        export_risk_summary_csv(
            result,
            directory / "risk_summary.csv",
        )
        export_tail_risk_csv(
            result,
            directory / "tail_risk.csv",
        )
        export_path_results_csv(
            result,
            directory / "path_results.csv",
        )

        if args.record_paths > 0:
            export_path_observations_csv(
                result,
                directory / "path_observations.csv",
            )

    return build_simulation_report(
        result,
        include_paths=args.include_paths,
        include_observations=args.include_observations,
    )


def _sensitivity(
    config: EngineConfig,
    args: argparse.Namespace,
) -> JsonObject:
    policies: tuple[OracleConfig, ...] = tuple(args.policy)

    if args.include_baseline:
        policies = (config.oracle, *policies)

    results = run_oracle_sensitivity(
        config,
        policies,
    )

    if args.csv_dir is not None:
        export_sensitivity_csv(
            results,
            Path(args.csv_dir) / "oracle_sensitivity.csv",
        )

    return build_sensitivity_report(results)


def _compare(
    config: EngineConfig,
    args: argparse.Namespace,
) -> JsonObject:
    result = compare_oracle_policies(
        config,
        config.oracle,
        args.alternative,
    )

    if args.csv_dir is not None:
        export_paired_comparison_csv(
            result,
            Path(args.csv_dir) / "paired_oracle_comparison.csv",
        )

    return build_paired_comparison_report(result)


def _validate(
    config: EngineConfig,
    args: argparse.Namespace,
) -> JsonObject:
    simulation = config.simulation
    market = config.market

    time_step = args.time_step if args.time_step is not None else simulation.time_step_seconds

    result = run_analytical_benchmark(
        market.initial_price,
        _barrier_price(config),
        market.annual_drift,
        market.annual_volatility,
        simulation.horizon_seconds,
        time_step,
        simulation.path_count,
        simulation.seed,
    )

    if args.csv_dir is not None:
        export_analytical_csv(
            result,
            Path(args.csv_dir) / "analytical_validation.csv",
        )

    return build_analytical_report(result)


def _convergence(
    config: EngineConfig,
    args: argparse.Namespace,
) -> JsonObject:
    market = config.market
    simulation = config.simulation
    barrier = _barrier_price(config)

    path_count_results = run_path_count_convergence(
        market.initial_price,
        barrier,
        market.annual_drift,
        market.annual_volatility,
        simulation.horizon_seconds,
        args.reference_time_step,
        args.path_counts,
        simulation.seed,
    )

    time_step_results = run_time_step_convergence(
        market.initial_price,
        barrier,
        market.annual_drift,
        market.annual_volatility,
        simulation.horizon_seconds,
        args.time_steps,
        simulation.path_count,
        simulation.seed,
    )

    if args.csv_dir is not None:
        directory = Path(args.csv_dir)

        export_convergence_csv(
            path_count_results,
            directory / "path_count_convergence.csv",
        )
        export_convergence_csv(
            time_step_results,
            directory / "time_step_convergence.csv",
        )

    return build_convergence_report(
        path_count_results,
        time_step_results,
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        config = _load_configuration(args)

        match args.command:
            case "simulate":
                report = _simulate(config, args)
            case "sensitivity":
                report = _sensitivity(config, args)
            case "compare":
                report = _compare(config, args)
            case "validate":
                report = _validate(config, args)
            case "convergence":
                report = _convergence(config, args)
            case _:
                raise ValueError(f"Unsupported command: {args.command}")

        _emit_report(report, args.output)

    except (ValueError, TypeError, OSError, ArithmeticError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Execution interrupted", file=sys.stderr)
        return 130

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
