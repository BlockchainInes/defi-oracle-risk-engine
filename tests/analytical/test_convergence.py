import math

import pytest

from risk_engine.analytical import (
    SECONDS_PER_YEAR,
    AnalyticalError,
    barrier_hitting_probability,
    run_analytical_benchmark,
)
from risk_engine.convergence import (
    run_path_count_convergence,
    run_time_step_convergence,
)
from risk_engine.models import ConvergencePoint


@pytest.fixture
def parameters():
    return {
        "initial_price": 100.0,
        "barrier_price": 85.0,
        "annual_drift": 0.02,
        "annual_volatility": 0.4,
        "horizon_seconds": SECONDS_PER_YEAR,
        "seed": 42,
    }


@pytest.mark.analytical
@pytest.mark.parametrize(
    "path_counts",
    [
        (100, 500),
        (1000, 100, 500),
        (2000, 1000, 500, 100),
        (500, 1000, 2000, 5000),
        [200, 400, 800],
    ],
)
def test_path_count_ordering(parameters, path_counts):
    results = run_path_count_convergence(
        **parameters,
        time_step_seconds=SECONDS_PER_YEAR // 12,
        path_counts=path_counts,
    )

    assert isinstance(results, tuple)
    assert len(results) == len(path_counts)

    assert all(isinstance(point, ConvergencePoint) for point in results)

    assert tuple(point.path_count for point in results) == tuple(sorted(path_counts))


@pytest.mark.analytical
@pytest.mark.parametrize(
    "divisors",
    [
        (1, 2),
        (12, 4, 2),
        (24, 12, 6, 3),
        (2, 4, 8, 16),
        (12, 24, 48, 96),
    ],
)
def test_time_step_ordering(parameters, divisors):
    time_steps = tuple(SECONDS_PER_YEAR // divisor for divisor in divisors)

    results = run_time_step_convergence(
        **parameters,
        time_steps_seconds=time_steps,
        path_count=500,
    )

    assert isinstance(results, tuple)
    assert len(results) == len(time_steps)

    assert all(isinstance(point, ConvergencePoint) for point in results)

    assert tuple(point.time_step_seconds for point in results) == tuple(
        sorted(time_steps, reverse=True)
    )


@pytest.mark.parametrize(
    "path_counts",
    [
        (100, 200),
        (500, 1000),
        (1000, 2000, 5000),
    ],
)
def test_path_count_fixed_time_step(parameters, path_counts):
    time_step = SECONDS_PER_YEAR // 12

    results = run_path_count_convergence(
        **parameters,
        time_step_seconds=time_step,
        path_counts=path_counts,
    )

    assert all(point.time_step_seconds == time_step for point in results)


@pytest.mark.parametrize("path_count", [100, 500, 1000, 2000])
def test_time_step_fixed_path_count(parameters, path_count):
    results = run_time_step_convergence(
        **parameters,
        time_steps_seconds=(
            SECONDS_PER_YEAR // 4,
            SECONDS_PER_YEAR // 12,
            SECONDS_PER_YEAR // 24,
        ),
        path_count=path_count,
    )

    assert all(point.path_count == path_count for point in results)


@pytest.mark.analytical
@pytest.mark.parametrize("mode", ["paths", "time_steps"])
@pytest.mark.parametrize("drift", [-0.2, 0.0, 0.2])
@pytest.mark.parametrize("volatility", [0.2, 0.4, 0.8])
def test_analytical_reference(
    parameters,
    mode,
    drift,
    volatility,
):
    parameters.update(
        annual_drift=drift,
        annual_volatility=volatility,
    )

    expected = barrier_hitting_probability(
        parameters["initial_price"],
        parameters["barrier_price"],
        drift,
        volatility,
        1.0,
    )

    if mode == "paths":
        results = run_path_count_convergence(
            **parameters,
            time_step_seconds=SECONDS_PER_YEAR // 12,
            path_counts=(200, 500, 1000),
        )
    else:
        results = run_time_step_convergence(
            **parameters,
            time_steps_seconds=(
                SECONDS_PER_YEAR // 4,
                SECONDS_PER_YEAR // 12,
                SECONDS_PER_YEAR // 24,
            ),
            path_count=500,
        )

    for point in results:
        assert point.analytical_probability == pytest.approx(
            expected,
            rel=1e-12,
            abs=1e-14,
        )


@pytest.mark.parametrize("mode", ["paths", "time_steps"])
def test_probability_bounds(parameters, mode):
    if mode == "paths":
        results = run_path_count_convergence(
            **parameters,
            time_step_seconds=SECONDS_PER_YEAR // 12,
            path_counts=(100, 500, 1000),
        )
    else:
        results = run_time_step_convergence(
            **parameters,
            time_steps_seconds=(
                SECONDS_PER_YEAR // 4,
                SECONDS_PER_YEAR // 12,
                SECONDS_PER_YEAR // 24,
            ),
            path_count=1000,
        )

    for point in results:
        assert 0.0 <= point.analytical_probability <= 1.0
        assert 0.0 <= point.discrete_probability <= 1.0
        assert 0.0 <= point.bridge_probability <= 1.0

        assert point.bridge_probability >= point.discrete_probability


@pytest.mark.parametrize("mode", ["paths", "time_steps"])
def test_absolute_error_calculation(parameters, mode):
    if mode == "paths":
        results = run_path_count_convergence(
            **parameters,
            time_step_seconds=SECONDS_PER_YEAR // 12,
            path_counts=(100, 500, 1000),
        )
    else:
        results = run_time_step_convergence(
            **parameters,
            time_steps_seconds=(
                SECONDS_PER_YEAR // 4,
                SECONDS_PER_YEAR // 12,
            ),
            path_count=1000,
        )

    for point in results:
        assert point.discrete_absolute_error == pytest.approx(
            abs(point.discrete_probability - point.analytical_probability)
        )

        assert point.bridge_absolute_error == pytest.approx(
            abs(point.bridge_probability - point.analytical_probability)
        )

        assert point.discrete_absolute_error >= 0.0
        assert point.bridge_absolute_error >= 0.0


@pytest.mark.parametrize("mode", ["paths", "time_steps"])
def test_standard_error_calculation(parameters, mode):
    if mode == "paths":
        results = run_path_count_convergence(
            **parameters,
            time_step_seconds=SECONDS_PER_YEAR // 12,
            path_counts=(100, 500, 1000),
        )
    else:
        results = run_time_step_convergence(
            **parameters,
            time_steps_seconds=(
                SECONDS_PER_YEAR // 4,
                SECONDS_PER_YEAR // 12,
            ),
            path_count=1000,
        )

    for point in results:
        discrete = point.discrete_probability
        bridge = point.bridge_probability

        expected_discrete = math.sqrt(discrete * (1.0 - discrete) / point.path_count)

        expected_bridge = math.sqrt(bridge * (1.0 - bridge) / point.path_count)

        assert point.discrete_standard_error == pytest.approx(
            expected_discrete,
            rel=1e-12,
        )

        assert point.bridge_standard_error == pytest.approx(
            expected_bridge,
            rel=1e-12,
        )

        maximum_error = 0.5 / math.sqrt(point.path_count)

        assert 0.0 <= point.discrete_standard_error <= maximum_error + 1e-15

        assert 0.0 <= point.bridge_standard_error <= maximum_error + 1e-15


@pytest.mark.analytical
@pytest.mark.parametrize("mode", ["paths", "time_steps"])
def test_direct_benchmark_consistency(parameters, mode):
    if mode == "paths":
        results = run_path_count_convergence(
            **parameters,
            time_step_seconds=SECONDS_PER_YEAR // 12,
            path_counts=(100, 500, 1000),
        )
    else:
        results = run_time_step_convergence(
            **parameters,
            time_steps_seconds=(
                SECONDS_PER_YEAR // 4,
                SECONDS_PER_YEAR // 12,
            ),
            path_count=1000,
        )

    for point in results:
        benchmark = run_analytical_benchmark(
            **parameters,
            time_step_seconds=point.time_step_seconds,
            path_count=point.path_count,
        )

        assert point.analytical_probability == (benchmark.analytical_probability)

        assert point.discrete_probability == (benchmark.discrete_probability.estimate)

        assert point.bridge_probability == (benchmark.bridge_probability.estimate)

        assert point.discrete_absolute_error == (benchmark.discrete_absolute_error)

        assert point.bridge_absolute_error == (benchmark.bridge_absolute_error)


@pytest.mark.parametrize("seed", [0, 42, 12345])
def test_path_count_seed_reproducibility(parameters, seed):
    parameters["seed"] = seed

    arguments = {
        **parameters,
        "time_step_seconds": SECONDS_PER_YEAR // 12,
        "path_counts": (100, 500, 1000),
    }

    first = run_path_count_convergence(**arguments)
    second = run_path_count_convergence(**arguments)

    assert first == second


@pytest.mark.parametrize("seed", [0, 42, 12345])
def test_time_step_seed_reproducibility(parameters, seed):
    parameters["seed"] = seed

    arguments = {
        **parameters,
        "time_steps_seconds": (
            SECONDS_PER_YEAR // 4,
            SECONDS_PER_YEAR // 12,
            SECONDS_PER_YEAR // 24,
        ),
        "path_count": 1000,
    }

    first = run_time_step_convergence(**arguments)
    second = run_time_step_convergence(**arguments)

    assert first == second


def test_path_count_input_order_invariance(parameters):
    arguments = {
        **parameters,
        "time_step_seconds": SECONDS_PER_YEAR // 12,
    }

    first = run_path_count_convergence(
        **arguments,
        path_counts=(100, 500, 1000),
    )

    second = run_path_count_convergence(
        **arguments,
        path_counts=(1000, 100, 500),
    )

    assert first == second


def test_time_step_input_order_invariance(parameters):
    arguments = {
        **parameters,
        "path_count": 1000,
    }

    first = run_time_step_convergence(
        **arguments,
        time_steps_seconds=(
            SECONDS_PER_YEAR // 4,
            SECONDS_PER_YEAR // 12,
            SECONDS_PER_YEAR // 24,
        ),
    )

    second = run_time_step_convergence(
        **arguments,
        time_steps_seconds=(
            SECONDS_PER_YEAR // 24,
            SECONDS_PER_YEAR // 4,
            SECONDS_PER_YEAR // 12,
        ),
    )

    assert first == second


@pytest.mark.parametrize("mode", ["paths", "time_steps"])
@pytest.mark.parametrize(
    ("drift", "expected"),
    [
        (-1.0, 1.0),
        (-0.5, 1.0),
        (0.0, 0.0),
        (0.5, 0.0),
    ],
)
def test_deterministic_convergence(
    parameters,
    mode,
    drift,
    expected,
):
    parameters.update(
        annual_drift=drift,
        annual_volatility=0.0,
    )

    if mode == "paths":
        results = run_path_count_convergence(
            **parameters,
            time_step_seconds=SECONDS_PER_YEAR // 12,
            path_counts=(100, 500),
        )
    else:
        results = run_time_step_convergence(
            **parameters,
            time_steps_seconds=(
                SECONDS_PER_YEAR // 4,
                SECONDS_PER_YEAR // 12,
            ),
            path_count=100,
        )

    for point in results:
        assert point.analytical_probability == expected
        assert point.discrete_probability == expected
        assert point.bridge_probability == expected

        assert point.discrete_absolute_error == 0.0
        assert point.bridge_absolute_error == 0.0

        assert point.discrete_standard_error == 0.0
        assert point.bridge_standard_error == 0.0


@pytest.mark.parametrize("mode", ["paths", "time_steps"])
@pytest.mark.parametrize("initial_price", [70.0, 85.0])
def test_initial_barrier_breach(
    parameters,
    mode,
    initial_price,
):
    parameters["initial_price"] = initial_price

    if mode == "paths":
        results = run_path_count_convergence(
            **parameters,
            time_step_seconds=SECONDS_PER_YEAR // 12,
            path_counts=(100, 500),
        )
    else:
        results = run_time_step_convergence(
            **parameters,
            time_steps_seconds=(
                SECONDS_PER_YEAR // 4,
                SECONDS_PER_YEAR // 12,
            ),
            path_count=100,
        )

    for point in results:
        assert point.analytical_probability == 1.0
        assert point.discrete_probability == 1.0
        assert point.bridge_probability == 1.0

        assert point.discrete_absolute_error == 0.0
        assert point.bridge_absolute_error == 0.0

        assert point.discrete_standard_error == 0.0
        assert point.bridge_standard_error == 0.0


@pytest.mark.analytical
def test_path_count_statistical_accuracy(parameters):
    results = run_path_count_convergence(
        **parameters,
        time_step_seconds=SECONDS_PER_YEAR // 12,
        path_counts=(2000, 5000, 20000),
    )

    for point in results:
        probability = point.analytical_probability

        reference_error = math.sqrt(probability * (1.0 - probability) / point.path_count)

        assert point.bridge_absolute_error <= (5.0 * reference_error + 1.0 / point.path_count)


@pytest.mark.analytical
def test_time_step_statistical_accuracy(parameters):
    results = run_time_step_convergence(
        **parameters,
        time_steps_seconds=(
            SECONDS_PER_YEAR // 4,
            SECONDS_PER_YEAR // 12,
            SECONDS_PER_YEAR // 48,
        ),
        path_count=20000,
    )

    for point in results:
        probability = point.analytical_probability

        reference_error = math.sqrt(probability * (1.0 - probability) / point.path_count)

        assert point.bridge_absolute_error <= (5.0 * reference_error + 1.0 / point.path_count)


@pytest.mark.parametrize(
    "path_counts",
    [
        (),
        [],
        (100,),
        [500],
    ],
)
def test_insufficient_path_counts(parameters, path_counts):
    with pytest.raises(
        ValueError,
        match="At least two path counts are required",
    ):
        run_path_count_convergence(
            **parameters,
            time_step_seconds=SECONDS_PER_YEAR // 12,
            path_counts=path_counts,
        )


@pytest.mark.parametrize(
    "path_counts",
    [
        (0, 100),
        (-1, 100),
        (100, 0),
        (100, -500),
        (100, 500, -1),
    ],
)
def test_nonpositive_path_counts(parameters, path_counts):
    with pytest.raises(
        ValueError,
        match="Path counts must be positive",
    ):
        run_path_count_convergence(
            **parameters,
            time_step_seconds=SECONDS_PER_YEAR // 12,
            path_counts=path_counts,
        )


@pytest.mark.parametrize(
    "path_counts",
    [
        (100, 100),
        (100, 500, 100),
        (500, 100, 500),
        (1000, 1000, 1000),
    ],
)
def test_duplicate_path_counts(parameters, path_counts):
    with pytest.raises(
        ValueError,
        match="Path counts must be unique",
    ):
        run_path_count_convergence(
            **parameters,
            time_step_seconds=SECONDS_PER_YEAR // 12,
            path_counts=path_counts,
        )


@pytest.mark.parametrize("horizon", [0, -1, -3600])
def test_invalid_convergence_horizon(parameters, horizon):
    parameters["horizon_seconds"] = horizon

    with pytest.raises(
        ValueError,
        match="Horizon must be positive",
    ):
        run_time_step_convergence(
            **parameters,
            time_steps_seconds=(60, 120),
            path_count=100,
        )


@pytest.mark.parametrize(
    "time_steps",
    [
        (),
        [],
        (60,),
        [120],
    ],
)
def test_insufficient_time_steps(parameters, time_steps):
    with pytest.raises(
        ValueError,
        match="At least two time steps are required",
    ):
        run_time_step_convergence(
            **parameters,
            time_steps_seconds=time_steps,
            path_count=100,
        )


@pytest.mark.parametrize(
    "time_steps",
    [
        (0, 60),
        (-1, 60),
        (60, 0),
        (60, -120),
        (60, 120, -1),
    ],
)
def test_nonpositive_time_steps(parameters, time_steps):
    with pytest.raises(
        ValueError,
        match="Time steps must be positive",
    ):
        run_time_step_convergence(
            **parameters,
            time_steps_seconds=time_steps,
            path_count=100,
        )


@pytest.mark.parametrize(
    "time_steps",
    [
        (60, 60),
        (60, 120, 60),
        (120, 60, 120),
        (3600, 3600, 3600),
    ],
)
def test_duplicate_time_steps(parameters, time_steps):
    with pytest.raises(
        ValueError,
        match="Time steps must be unique",
    ):
        run_time_step_convergence(
            **parameters,
            time_steps_seconds=time_steps,
            path_count=100,
        )


@pytest.mark.parametrize(
    "time_steps",
    [
        (7, 60),
        (60, 7),
        (60, 120, 7),
        (60, SECONDS_PER_YEAR + 1),
    ],
)
def test_nondivisible_time_steps(parameters, time_steps):
    with pytest.raises(
        ValueError,
        match="Time steps must divide the simulation horizon exactly",
    ):
        run_time_step_convergence(
            **parameters,
            time_steps_seconds=time_steps,
            path_count=100,
        )


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("initial_price", 0.0),
        ("initial_price", -1.0),
        ("initial_price", math.nan),
        ("barrier_price", 0.0),
        ("barrier_price", math.inf),
        ("annual_drift", math.nan),
        ("annual_drift", math.inf),
        ("annual_volatility", -0.1),
        ("annual_volatility", math.inf),
        ("seed", -1),
        ("seed", True),
    ],
)
@pytest.mark.parametrize("mode", ["paths", "time_steps"])
def test_invalid_benchmark_parameters(
    parameters,
    field,
    invalid,
    mode,
):
    parameters[field] = invalid

    with pytest.raises(AnalyticalError):
        if mode == "paths":
            run_path_count_convergence(
                **parameters,
                time_step_seconds=SECONDS_PER_YEAR // 12,
                path_counts=(100, 500),
            )
        else:
            run_time_step_convergence(
                **parameters,
                time_steps_seconds=(
                    SECONDS_PER_YEAR // 4,
                    SECONDS_PER_YEAR // 12,
                ),
                path_count=100,
            )


@pytest.mark.parametrize("path_counts", [(1, 100), (100, 1)])
def test_path_count_benchmark_minimum(
    parameters,
    path_counts,
):
    with pytest.raises(
        AnalyticalError,
        match="Benchmark requires at least two paths",
    ):
        run_path_count_convergence(
            **parameters,
            time_step_seconds=SECONDS_PER_YEAR // 12,
            path_counts=path_counts,
        )


@pytest.mark.parametrize("path_count", [0, 1, -1])
def test_time_step_benchmark_minimum(
    parameters,
    path_count,
):
    with pytest.raises(
        AnalyticalError,
        match="Benchmark requires at least two paths",
    ):
        run_time_step_convergence(
            **parameters,
            time_steps_seconds=(
                SECONDS_PER_YEAR // 4,
                SECONDS_PER_YEAR // 12,
            ),
            path_count=path_count,
        )


@pytest.mark.parametrize("time_step", [0, -1, 7])
def test_invalid_fixed_time_step(parameters, time_step):
    with pytest.raises(AnalyticalError):
        run_path_count_convergence(
            **parameters,
            time_step_seconds=time_step,
            path_counts=(100, 500),
        )


@pytest.mark.parametrize("horizon", [0, -1])
def test_invalid_path_count_horizon(parameters, horizon):
    parameters["horizon_seconds"] = horizon

    with pytest.raises(AnalyticalError):
        run_path_count_convergence(
            **parameters,
            time_step_seconds=60,
            path_counts=(100, 500),
        )


@pytest.mark.parametrize("mode", ["paths", "time_steps"])
def test_finite_convergence_metrics(parameters, mode):
    if mode == "paths":
        results = run_path_count_convergence(
            **parameters,
            time_step_seconds=SECONDS_PER_YEAR // 12,
            path_counts=(100, 500, 1000),
        )
    else:
        results = run_time_step_convergence(
            **parameters,
            time_steps_seconds=(
                SECONDS_PER_YEAR // 4,
                SECONDS_PER_YEAR // 12,
            ),
            path_count=1000,
        )

    for point in results:
        values = (
            point.analytical_probability,
            point.discrete_probability,
            point.bridge_probability,
            point.discrete_absolute_error,
            point.bridge_absolute_error,
            point.discrete_standard_error,
            point.bridge_standard_error,
        )

        assert all(math.isfinite(value) for value in values)
        assert all(value >= 0.0 for value in values)
