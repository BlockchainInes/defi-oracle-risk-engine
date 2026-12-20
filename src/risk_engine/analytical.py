import math
from statistics import NormalDist

import numpy as np
from scipy.special import log_ndtr

from risk_engine.models import AnalyticalBenchmark
from risk_engine.risk_metrics import probability_confidence_interval

SECONDS_PER_YEAR = 365 * 24 * 60 * 60


class AnalyticalError(ValueError):
    pass


def _validate_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise AnalyticalError(f"{name} must be finite and strictly positive")


def _validate_nonnegative(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise AnalyticalError(f"{name} must be finite and non-negative")


def _validate_parameters(
    initial_price: float,
    barrier_price: float,
    annual_drift: float,
    annual_volatility: float,
    horizon_years: float,
) -> None:
    _validate_positive(initial_price, "Initial price")
    _validate_positive(barrier_price, "Barrier price")
    _validate_nonnegative(annual_volatility, "Annual volatility")
    _validate_nonnegative(horizon_years, "Horizon")

    if not math.isfinite(annual_drift):
        raise AnalyticalError("Annual drift must be finite")


def barrier_hitting_probability(
    initial_price: float,
    barrier_price: float,
    annual_drift: float,
    annual_volatility: float,
    horizon_years: float,
) -> float:
    _validate_parameters(
        initial_price,
        barrier_price,
        annual_drift,
        annual_volatility,
        horizon_years,
    )

    if initial_price <= barrier_price:
        return 1.0

    if horizon_years == 0.0:
        return 0.0

    distance = math.log(initial_price) - math.log(barrier_price)

    if annual_volatility == 0.0:
        terminal_distance = distance + annual_drift * horizon_years

        return float(terminal_distance <= 0.0)

    variance = annual_volatility**2
    adjusted_drift = annual_drift - variance / 2.0
    scale = annual_volatility * math.sqrt(horizon_years)

    first_argument = (-distance - adjusted_drift * horizon_years) / scale

    second_argument = (-distance + adjusted_drift * horizon_years) / scale

    first_term = NormalDist().cdf(first_argument)

    log_second_term = -2.0 * adjusted_drift * distance / variance + float(log_ndtr(second_argument))

    second_term = math.exp(min(0.0, log_second_term))

    probability = first_term + second_term

    if not math.isfinite(probability):
        raise AnalyticalError("Barrier probability exceeds numeric limits")

    return min(1.0, max(0.0, probability))


def brownian_bridge_crossing_probability(
    start_price: float,
    end_price: float,
    barrier_price: float,
    annual_volatility: float,
    time_step_years: float,
) -> float:
    _validate_positive(start_price, "Start price")
    _validate_positive(end_price, "End price")
    _validate_positive(barrier_price, "Barrier price")
    _validate_nonnegative(annual_volatility, "Annual volatility")
    _validate_positive(time_step_years, "Time step")

    if start_price <= barrier_price or end_price <= barrier_price:
        return 1.0

    if annual_volatility == 0.0:
        return 0.0

    log_barrier = math.log(barrier_price)

    start_distance = math.log(start_price) - log_barrier
    end_distance = math.log(end_price) - log_barrier

    denominator = annual_volatility**2 * time_step_years

    if denominator == 0.0:
        raise AnalyticalError("Brownian bridge variance underflow")

    exponent = -2.0 * start_distance * end_distance / denominator

    probability = math.exp(exponent)

    return min(1.0, max(0.0, probability))


def run_analytical_benchmark(
    initial_price: float,
    barrier_price: float,
    annual_drift: float,
    annual_volatility: float,
    horizon_seconds: int,
    time_step_seconds: int,
    path_count: int,
    seed: int,
    confidence_level: float = 0.95,
) -> AnalyticalBenchmark:
    for value, name in (
        (horizon_seconds, "Horizon"),
        (time_step_seconds, "Time step"),
        (path_count, "Path count"),
        (seed, "Seed"),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise AnalyticalError(f"{name} must be an integer")

    if horizon_seconds <= 0 or time_step_seconds <= 0:
        raise AnalyticalError("Horizon and time step must be positive")

    if horizon_seconds % time_step_seconds != 0:
        raise AnalyticalError("Horizon must be divisible by time step")

    if path_count < 2:
        raise AnalyticalError("Benchmark requires at least two paths")

    if seed < 0:
        raise AnalyticalError("Seed must be non-negative")

    if not math.isfinite(confidence_level) or not 0.0 < confidence_level < 1.0:
        raise AnalyticalError("Confidence level must be within (0, 1)")

    horizon_years = horizon_seconds / SECONDS_PER_YEAR
    time_step_years = time_step_seconds / SECONDS_PER_YEAR

    analytical_probability = barrier_hitting_probability(
        initial_price,
        barrier_price,
        annual_drift,
        annual_volatility,
        horizon_years,
    )

    step_count = horizon_seconds // time_step_seconds

    generator = np.random.Generator(np.random.PCG64(seed))

    initial_log_price = math.log(initial_price)
    log_barrier = math.log(barrier_price)

    current_prices = np.full(
        path_count,
        initial_log_price,
        dtype=np.float64,
    )

    discrete_hits = np.full(
        path_count,
        initial_price <= barrier_price,
        dtype=np.bool_,
    )

    bridge_hits = discrete_hits.copy()

    variance = annual_volatility**2 * time_step_years

    drift_increment = (annual_drift - annual_volatility**2 / 2.0) * time_step_years

    diffusion_scale = annual_volatility * math.sqrt(time_step_years)

    if annual_volatility > 0.0 and variance == 0.0:
        raise AnalyticalError("Benchmark variance underflow")

    for _ in range(step_count):
        next_prices = (
            current_prices
            + drift_increment
            + diffusion_scale * generator.standard_normal(path_count)
        )

        if not np.all(np.isfinite(next_prices)):
            raise AnalyticalError("Benchmark generated non-finite log prices")

        endpoint_hits = next_prices <= log_barrier

        discrete_hits |= endpoint_hits
        bridge_hits |= endpoint_hits

        if annual_volatility > 0.0:
            candidates = ~bridge_hits & (current_prices > log_barrier) & (next_prices > log_barrier)

            crossing_probabilities = np.exp(
                -2.0
                * (current_prices[candidates] - log_barrier)
                * (next_prices[candidates] - log_barrier)
                / variance
            )

            uniforms = generator.random(path_count)

            bridge_hits[candidates] = uniforms[candidates] < crossing_probabilities

        current_prices = next_prices

    discrete_interval = probability_confidence_interval(
        int(np.count_nonzero(discrete_hits)),
        path_count,
        confidence_level,
    )

    bridge_interval = probability_confidence_interval(
        int(np.count_nonzero(bridge_hits)),
        path_count,
        confidence_level,
    )

    return AnalyticalBenchmark(
        initial_price=initial_price,
        barrier_price=barrier_price,
        annual_drift=annual_drift,
        annual_volatility=annual_volatility,
        horizon_years=horizon_years,
        analytical_probability=analytical_probability,
        discrete_probability=discrete_interval,
        bridge_probability=bridge_interval,
        discrete_absolute_error=abs(discrete_interval.estimate - analytical_probability),
        bridge_absolute_error=abs(bridge_interval.estimate - analytical_probability),
    )
