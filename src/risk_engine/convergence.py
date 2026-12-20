import math
from collections.abc import Sequence

from risk_engine.analytical import run_analytical_benchmark
from risk_engine.models import ConvergencePoint


def _evaluate_convergence_point(
    initial_price: float,
    barrier_price: float,
    annual_drift: float,
    annual_volatility: float,
    horizon_seconds: int,
    time_step_seconds: int,
    path_count: int,
    seed: int,
) -> ConvergencePoint:
    benchmark = run_analytical_benchmark(
        initial_price,
        barrier_price,
        annual_drift,
        annual_volatility,
        horizon_seconds,
        time_step_seconds,
        path_count,
        seed,
    )

    discrete_probability = benchmark.discrete_probability.estimate
    bridge_probability = benchmark.bridge_probability.estimate

    return ConvergencePoint(
        path_count=path_count,
        time_step_seconds=time_step_seconds,
        analytical_probability=benchmark.analytical_probability,
        discrete_probability=discrete_probability,
        bridge_probability=bridge_probability,
        discrete_absolute_error=benchmark.discrete_absolute_error,
        bridge_absolute_error=benchmark.bridge_absolute_error,
        discrete_standard_error=math.sqrt(
            discrete_probability * (1.0 - discrete_probability) / path_count
        ),
        bridge_standard_error=math.sqrt(
            bridge_probability * (1.0 - bridge_probability) / path_count
        ),
    )


def run_path_count_convergence(
    initial_price: float,
    barrier_price: float,
    annual_drift: float,
    annual_volatility: float,
    horizon_seconds: int,
    time_step_seconds: int,
    path_counts: Sequence[int],
    seed: int,
) -> tuple[ConvergencePoint, ...]:
    if len(path_counts) < 2:
        raise ValueError("At least two path counts are required")

    if any(count <= 0 for count in path_counts):
        raise ValueError("Path counts must be positive")

    if len(set(path_counts)) != len(path_counts):
        raise ValueError("Path counts must be unique")

    return tuple(
        _evaluate_convergence_point(
            initial_price,
            barrier_price,
            annual_drift,
            annual_volatility,
            horizon_seconds,
            time_step_seconds,
            path_count,
            seed,
        )
        for path_count in sorted(path_counts)
    )


def run_time_step_convergence(
    initial_price: float,
    barrier_price: float,
    annual_drift: float,
    annual_volatility: float,
    horizon_seconds: int,
    time_steps_seconds: Sequence[int],
    path_count: int,
    seed: int,
) -> tuple[ConvergencePoint, ...]:
    if horizon_seconds <= 0:
        raise ValueError("Horizon must be positive")

    if len(time_steps_seconds) < 2:
        raise ValueError("At least two time steps are required")

    if any(step <= 0 for step in time_steps_seconds):
        raise ValueError("Time steps must be positive")

    if len(set(time_steps_seconds)) != len(time_steps_seconds):
        raise ValueError("Time steps must be unique")

    if any(horizon_seconds % step != 0 for step in time_steps_seconds):
        raise ValueError("Time steps must divide the simulation horizon exactly")

    return tuple(
        _evaluate_convergence_point(
            initial_price,
            barrier_price,
            annual_drift,
            annual_volatility,
            horizon_seconds,
            time_step_seconds,
            path_count,
            seed,
        )
        for time_step_seconds in sorted(time_steps_seconds, reverse=True)
    )
