import math
from statistics import NormalDist

import numpy as np
import pytest

from risk_engine import analytical
from risk_engine.analytical import (
    SECONDS_PER_YEAR,
    AnalyticalError,
    barrier_hitting_probability,
    brownian_bridge_crossing_probability,
    run_analytical_benchmark,
)
from risk_engine.models import AnalyticalBenchmark


@pytest.mark.parametrize(
    ("initial_price", "barrier_price"),
    [
        (100.0, 100.0),
        (90.0, 100.0),
        (1.0, 100.0),
    ],
)
def test_initial_barrier_breach(initial_price, barrier_price):
    assert barrier_hitting_probability(initial_price, barrier_price, 0.0, 0.2, 1.0) == 1.0


@pytest.mark.parametrize("volatility", [0.0, 0.2, 0.8, 2.0])
def test_zero_horizon(volatility):
    assert barrier_hitting_probability(100.0, 80.0, 0.0, volatility, 0.0) == 0.0


@pytest.mark.parametrize(
    ("drift", "expected"),
    [
        (-1.0, 1.0),
        (-0.5, 1.0),
        (-0.1, 0.0),
        (0.0, 0.0),
        (0.1, 0.0),
        (1.0, 0.0),
    ],
)
def test_deterministic_barrier_probability(drift, expected):
    assert barrier_hitting_probability(100.0, 80.0, drift, 0.0, 1.0) == expected


@pytest.mark.parametrize("volatility", [0.1, 0.2, 0.5, 1.0])
@pytest.mark.parametrize("horizon", [0.1, 0.5, 1.0, 2.0])
def test_zero_log_drift_reference(volatility, horizon):
    distance = math.log(100.0 / 80.0)
    drift = volatility**2 / 2.0

    expected = 2.0 * NormalDist().cdf(-distance / (volatility * math.sqrt(horizon)))

    actual = barrier_hitting_probability(
        100.0,
        80.0,
        drift,
        volatility,
        horizon,
    )

    assert actual == pytest.approx(
        expected,
        rel=1e-10,
        abs=1e-14,
    )


@pytest.mark.parametrize("drift", [-0.5, -0.1, 0.0, 0.1, 0.5])
@pytest.mark.parametrize("volatility", [0.2, 0.5, 1.0])
def test_closed_form_reference(drift, volatility):
    initial_price = 100.0
    barrier_price = 85.0
    horizon = 0.75

    distance = math.log(initial_price / barrier_price)
    adjusted_drift = drift - volatility**2 / 2.0
    scale = volatility * math.sqrt(horizon)

    distribution = NormalDist()

    expected = distribution.cdf((-distance - adjusted_drift * horizon) / scale) + math.exp(
        -2.0 * adjusted_drift * distance / volatility**2
    ) * distribution.cdf((-distance + adjusted_drift * horizon) / scale)

    actual = barrier_hitting_probability(
        initial_price,
        barrier_price,
        drift,
        volatility,
        horizon,
    )

    assert actual == pytest.approx(
        expected,
        rel=1e-9,
        abs=1e-12,
    )


@pytest.mark.parametrize("drift", [-10.0, -1.0, 0.0, 1.0, 10.0])
@pytest.mark.parametrize("volatility", [0.01, 0.2, 1.0, 3.0])
def test_probability_bounds(drift, volatility):
    probability = barrier_hitting_probability(
        100.0,
        80.0,
        drift,
        volatility,
        1.0,
    )

    assert math.isfinite(probability)
    assert 0.0 <= probability <= 1.0


def test_probability_increases_with_barrier():
    probabilities = [
        barrier_hitting_probability(
            100.0,
            barrier,
            0.0,
            0.3,
            1.0,
        )
        for barrier in (50.0, 60.0, 70.0, 80.0, 90.0)
    ]

    assert probabilities == sorted(probabilities)
    assert len(set(probabilities)) == len(probabilities)


def test_probability_increases_with_horizon():
    probabilities = [
        barrier_hitting_probability(
            100.0,
            80.0,
            0.0,
            0.3,
            horizon,
        )
        for horizon in (0.1, 0.25, 0.5, 1.0, 2.0)
    ]

    assert probabilities == sorted(probabilities)


def test_probability_decreases_with_positive_drift():
    probabilities = [
        barrier_hitting_probability(
            100.0,
            80.0,
            drift,
            0.3,
            1.0,
        )
        for drift in (-0.5, -0.1, 0.0, 0.1, 0.5)
    ]

    assert probabilities == sorted(
        probabilities,
        reverse=True,
    )


@pytest.mark.parametrize("scale", [0.01, 0.1, 10.0, 1000.0])
def test_barrier_probability_scale_invariance(scale):
    reference = barrier_hitting_probability(100.0, 80.0, 0.05, 0.4, 1.0)

    scaled = barrier_hitting_probability(
        100.0 * scale,
        80.0 * scale,
        0.05,
        0.4,
        1.0,
    )

    assert scaled == pytest.approx(reference, rel=1e-12)


@pytest.mark.parametrize(
    "invalid",
    [0.0, -1.0, math.nan, math.inf, -math.inf],
)
@pytest.mark.parametrize("index", [0, 1])
def test_invalid_barrier_prices(index, invalid):
    parameters = [100.0, 80.0, 0.0, 0.2, 1.0]
    parameters[index] = invalid

    with pytest.raises(AnalyticalError):
        barrier_hitting_probability(*parameters)


@pytest.mark.parametrize(
    "invalid",
    [-1.0, math.nan, math.inf, -math.inf],
)
@pytest.mark.parametrize("index", [3, 4])
def test_invalid_nonnegative_parameters(index, invalid):
    parameters = [100.0, 80.0, 0.0, 0.2, 1.0]
    parameters[index] = invalid

    with pytest.raises(AnalyticalError):
        barrier_hitting_probability(*parameters)


@pytest.mark.parametrize(
    "drift",
    [math.nan, math.inf, -math.inf],
)
def test_invalid_annual_drift(drift):
    with pytest.raises(
        AnalyticalError,
        match="Annual drift must be finite",
    ):
        barrier_hitting_probability(100.0, 80.0, drift, 0.2, 1.0)


def test_nonfinite_analytical_probability(monkeypatch):
    class InvalidNormalDistribution:
        def cdf(self, value):
            return math.nan

    monkeypatch.setattr(
        analytical,
        "NormalDist",
        InvalidNormalDistribution,
    )

    with pytest.raises(
        AnalyticalError,
        match="Barrier probability exceeds numeric limits",
    ):
        barrier_hitting_probability(100.0, 80.0, 0.0, 0.2, 1.0)


@pytest.mark.parametrize(
    ("start_price", "end_price"),
    [
        (80.0, 100.0),
        (100.0, 80.0),
        (70.0, 100.0),
        (100.0, 70.0),
        (70.0, 75.0),
        (80.0, 80.0),
    ],
)
def test_bridge_endpoint_breach(start_price, end_price):
    assert (
        brownian_bridge_crossing_probability(
            start_price,
            end_price,
            80.0,
            0.3,
            0.1,
        )
        == 1.0
    )


def test_bridge_zero_volatility():
    assert (
        brownian_bridge_crossing_probability(
            100.0,
            90.0,
            80.0,
            0.0,
            0.1,
        )
        == 0.0
    )


@pytest.mark.parametrize("volatility", [0.1, 0.2, 0.5, 1.0])
@pytest.mark.parametrize("time_step", [0.01, 0.1, 0.5, 1.0])
def test_bridge_closed_form_reference(volatility, time_step):
    start_price = 100.0
    end_price = 95.0
    barrier_price = 80.0

    expected = math.exp(
        -2.0
        * math.log(start_price / barrier_price)
        * math.log(end_price / barrier_price)
        / (volatility**2 * time_step)
    )

    actual = brownian_bridge_crossing_probability(
        start_price,
        end_price,
        barrier_price,
        volatility,
        time_step,
    )

    assert actual == pytest.approx(
        expected,
        rel=1e-10,
        abs=1e-14,
    )


@pytest.mark.parametrize(
    ("start_price", "end_price"),
    [
        (100.0, 90.0),
        (85.0, 120.0),
        (100.0, 100.0),
    ],
)
def test_bridge_endpoint_symmetry(start_price, end_price):
    forward = brownian_bridge_crossing_probability(start_price, end_price, 80.0, 0.4, 0.5)

    reverse = brownian_bridge_crossing_probability(end_price, start_price, 80.0, 0.4, 0.5)

    assert forward == pytest.approx(reverse, rel=1e-12)


def test_bridge_probability_increases_with_volatility():
    probabilities = [
        brownian_bridge_crossing_probability(100.0, 90.0, 80.0, volatility, 0.5)
        for volatility in (0.1, 0.2, 0.4, 0.8)
    ]

    assert probabilities == sorted(probabilities)


def test_bridge_probability_increases_with_time_step():
    probabilities = [
        brownian_bridge_crossing_probability(100.0, 90.0, 80.0, 0.4, time_step)
        for time_step in (0.01, 0.1, 0.5, 1.0)
    ]

    assert probabilities == sorted(probabilities)


@pytest.mark.parametrize("scale", [0.01, 0.1, 10.0, 1000.0])
def test_bridge_scale_invariance(scale):
    reference = brownian_bridge_crossing_probability(100.0, 90.0, 80.0, 0.4, 0.5)

    scaled = brownian_bridge_crossing_probability(
        100.0 * scale,
        90.0 * scale,
        80.0 * scale,
        0.4,
        0.5,
    )

    assert scaled == pytest.approx(reference, rel=1e-12)


@pytest.mark.parametrize(
    "invalid",
    [0.0, -1.0, math.nan, math.inf, -math.inf],
)
@pytest.mark.parametrize("index", [0, 1, 2, 4])
def test_invalid_bridge_positive_parameters(index, invalid):
    parameters = [100.0, 90.0, 80.0, 0.3, 0.1]
    parameters[index] = invalid

    with pytest.raises(AnalyticalError):
        brownian_bridge_crossing_probability(*parameters)


@pytest.mark.parametrize(
    "volatility",
    [-1.0, math.nan, math.inf, -math.inf],
)
def test_invalid_bridge_volatility(volatility):
    with pytest.raises(AnalyticalError):
        brownian_bridge_crossing_probability(
            100.0,
            90.0,
            80.0,
            volatility,
            0.1,
        )


def test_bridge_variance_underflow():
    with pytest.raises(
        AnalyticalError,
        match="Brownian bridge variance underflow",
    ):
        brownian_bridge_crossing_probability(
            100.0,
            90.0,
            80.0,
            1e-200,
            1.0,
        )


def test_bridge_probability_underflow():
    probability = brownian_bridge_crossing_probability(
        100.0,
        90.0,
        80.0,
        0.001,
        0.001,
    )

    assert probability == 0.0


@pytest.fixture
def benchmark_parameters():
    return {
        "initial_price": 100.0,
        "barrier_price": 85.0,
        "annual_drift": 0.02,
        "annual_volatility": 0.4,
        "horizon_seconds": SECONDS_PER_YEAR,
        "time_step_seconds": SECONDS_PER_YEAR // 12,
        "path_count": 20000,
        "seed": 42,
        "confidence_level": 0.95,
    }


@pytest.mark.analytical
def test_benchmark_result_structure(benchmark_parameters):
    result = run_analytical_benchmark(**benchmark_parameters)

    assert isinstance(result, AnalyticalBenchmark)
    assert result.initial_price == 100.0
    assert result.barrier_price == 85.0
    assert result.annual_drift == 0.02
    assert result.annual_volatility == 0.4
    assert result.horizon_years == 1.0

    expected = barrier_hitting_probability(100.0, 85.0, 0.02, 0.4, 1.0)

    assert result.analytical_probability == expected

    assert result.discrete_absolute_error == pytest.approx(
        abs(result.discrete_probability.estimate - expected)
    )

    assert result.bridge_absolute_error == pytest.approx(
        abs(result.bridge_probability.estimate - expected)
    )


@pytest.mark.analytical
def test_benchmark_probability_bounds(benchmark_parameters):
    result = run_analytical_benchmark(**benchmark_parameters)

    for interval in (
        result.discrete_probability,
        result.bridge_probability,
    ):
        assert 0.0 <= interval.lower <= interval.estimate
        assert interval.estimate <= interval.upper <= 1.0
        assert interval.sample_size == 20000
        assert interval.confidence_level == 0.95


@pytest.mark.analytical
def test_bridge_contains_discrete_crossings(benchmark_parameters):
    result = run_analytical_benchmark(**benchmark_parameters)

    assert result.bridge_probability.estimate >= result.discrete_probability.estimate


@pytest.mark.analytical
def test_bridge_reference_accuracy(benchmark_parameters):
    result = run_analytical_benchmark(**benchmark_parameters)

    probability = result.analytical_probability
    sample_size = benchmark_parameters["path_count"]

    standard_error = math.sqrt(probability * (1.0 - probability) / sample_size)

    assert result.bridge_absolute_error <= (5.0 * standard_error + 1.0 / sample_size)


@pytest.mark.analytical
def test_benchmark_seed_reproducibility(benchmark_parameters):
    first = run_analytical_benchmark(**benchmark_parameters)
    second = run_analytical_benchmark(**benchmark_parameters)

    assert first == second


@pytest.mark.analytical
def test_benchmark_alternative_seed(benchmark_parameters):
    first = run_analytical_benchmark(**benchmark_parameters)

    benchmark_parameters["seed"] = 12345

    second = run_analytical_benchmark(**benchmark_parameters)

    assert first.analytical_probability == second.analytical_probability

    assert (
        first.discrete_probability.estimate,
        first.bridge_probability.estimate,
    ) != (
        second.discrete_probability.estimate,
        second.bridge_probability.estimate,
    )


@pytest.mark.parametrize("initial_price", [70.0, 80.0])
def test_benchmark_initial_breach(
    benchmark_parameters,
    initial_price,
):
    benchmark_parameters.update(
        initial_price=initial_price,
        barrier_price=80.0,
        path_count=100,
    )

    result = run_analytical_benchmark(**benchmark_parameters)

    assert result.analytical_probability == 1.0
    assert result.discrete_probability.estimate == 1.0
    assert result.bridge_probability.estimate == 1.0
    assert result.discrete_absolute_error == 0.0
    assert result.bridge_absolute_error == 0.0


@pytest.mark.parametrize(
    ("drift", "expected"),
    [
        (-1.0, 1.0),
        (-0.5, 1.0),
        (0.0, 0.0),
        (0.5, 0.0),
    ],
)
def test_deterministic_benchmark(
    benchmark_parameters,
    drift,
    expected,
):
    benchmark_parameters.update(
        annual_drift=drift,
        annual_volatility=0.0,
        path_count=100,
    )

    result = run_analytical_benchmark(**benchmark_parameters)

    assert result.analytical_probability == expected
    assert result.discrete_probability.estimate == expected
    assert result.bridge_probability.estimate == expected
    assert result.discrete_absolute_error == 0.0
    assert result.bridge_absolute_error == 0.0


@pytest.mark.parametrize("confidence_level", [0.8, 0.9, 0.95, 0.99])
def test_benchmark_confidence_levels(
    benchmark_parameters,
    confidence_level,
):
    benchmark_parameters.update(
        confidence_level=confidence_level,
        path_count=1000,
    )

    result = run_analytical_benchmark(**benchmark_parameters)

    assert result.discrete_probability.confidence_level == confidence_level

    assert result.bridge_probability.confidence_level == confidence_level


@pytest.mark.parametrize(
    "field",
    [
        "horizon_seconds",
        "time_step_seconds",
        "path_count",
        "seed",
    ],
)
@pytest.mark.parametrize("invalid", [True, False, 1.5, "100", None])
def test_benchmark_invalid_integer_parameters(
    benchmark_parameters,
    field,
    invalid,
):
    benchmark_parameters[field] = invalid

    with pytest.raises(
        AnalyticalError,
        match="must be an integer",
    ):
        run_analytical_benchmark(**benchmark_parameters)


@pytest.mark.parametrize(
    ("field", "invalid", "message"),
    [
        (
            "horizon_seconds",
            0,
            "Horizon and time step must be positive",
        ),
        (
            "horizon_seconds",
            -1,
            "Horizon and time step must be positive",
        ),
        (
            "time_step_seconds",
            0,
            "Horizon and time step must be positive",
        ),
        (
            "time_step_seconds",
            -1,
            "Horizon and time step must be positive",
        ),
        (
            "time_step_seconds",
            7,
            "Horizon must be divisible by time step",
        ),
        (
            "path_count",
            0,
            "Benchmark requires at least two paths",
        ),
        (
            "path_count",
            1,
            "Benchmark requires at least two paths",
        ),
        (
            "path_count",
            -1,
            "Benchmark requires at least two paths",
        ),
        (
            "seed",
            -1,
            "Seed must be non-negative",
        ),
    ],
)
def test_benchmark_invalid_simulation_parameters(
    benchmark_parameters,
    field,
    invalid,
    message,
):
    benchmark_parameters[field] = invalid

    with pytest.raises(AnalyticalError, match=message):
        run_analytical_benchmark(**benchmark_parameters)


@pytest.mark.parametrize(
    "confidence_level",
    [0.0, 1.0, -0.1, 1.1, math.nan, math.inf, -math.inf],
)
def test_benchmark_invalid_confidence_level(
    benchmark_parameters,
    confidence_level,
):
    benchmark_parameters["confidence_level"] = confidence_level

    with pytest.raises(
        AnalyticalError,
        match="Confidence level must be within",
    ):
        run_analytical_benchmark(**benchmark_parameters)


def test_benchmark_variance_underflow(benchmark_parameters):
    benchmark_parameters.update(
        initial_price=80.0,
        barrier_price=80.0,
        annual_volatility=1e-200,
        path_count=10,
    )

    with pytest.raises(
        AnalyticalError,
        match="Benchmark variance underflow",
    ):
        run_analytical_benchmark(**benchmark_parameters)


def test_benchmark_nonfinite_log_prices(
    benchmark_parameters,
    monkeypatch,
):
    class InvalidGenerator:
        def __init__(self, bit_generator):
            self.bit_generator = bit_generator

        def standard_normal(self, size):
            return np.full(size, math.inf, dtype=np.float64)

    monkeypatch.setattr(
        analytical.np.random,
        "Generator",
        InvalidGenerator,
    )

    benchmark_parameters["path_count"] = 10

    with pytest.raises(
        AnalyticalError,
        match="Benchmark generated non-finite log prices",
    ):
        run_analytical_benchmark(**benchmark_parameters)
