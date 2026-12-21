import math
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from risk_engine.market import (
    SECONDS_PER_YEAR,
    MarketSimulationError,
    jump_compensator,
    path_generator,
    simulate_market_paths,
    simulate_price_path,
    time_grid,
)
from risk_engine.models import MarketConfig, MarketModel, SimulationConfig


@pytest.fixture
def market():
    return MarketConfig(
        model=MarketModel.GBM,
        initial_price=3000.0,
        annual_drift=0.05,
        annual_volatility=0.8,
        jump_intensity=12.0,
        jump_mean=-0.1,
        jump_volatility=0.15,
    )


@pytest.fixture
def simulation():
    return SimulationConfig(
        horizon_seconds=86400,
        time_step_seconds=3600,
        path_count=16,
        seed=42,
    )


def test_seconds_per_year():
    assert SECONDS_PER_YEAR == 31536000


def test_time_grid(simulation):
    timestamps = time_grid(simulation)

    assert timestamps.dtype == np.int64
    assert timestamps.shape == (25,)
    assert timestamps[0] == 0
    assert timestamps[-1] == simulation.horizon_seconds

    np.testing.assert_array_equal(
        np.diff(timestamps),
        np.full(24, simulation.time_step_seconds),
    )


def test_single_step_time_grid(simulation):
    config = replace(
        simulation,
        horizon_seconds=60,
        time_step_seconds=60,
    )

    np.testing.assert_array_equal(
        time_grid(config),
        np.array([0, 60], dtype=np.int64),
    )


@pytest.mark.parametrize(
    "field",
    [
        "initial_price",
        "annual_drift",
        "annual_volatility",
        "jump_intensity",
        "jump_mean",
        "jump_volatility",
    ],
)
@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_reject_non_finite_market_parameters(market, field, value):
    config = replace(market, **{field: value})

    with pytest.raises(
        MarketSimulationError,
        match="Market parameters must be finite",
    ):
        jump_compensator(config)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("initial_price", 0.0, "Initial price must be positive"),
        ("initial_price", -1.0, "Initial price must be positive"),
        ("annual_volatility", -0.1, "Annual volatility must be non-negative"),
        ("jump_intensity", -1.0, "Jump intensity must be non-negative"),
        ("jump_volatility", -0.1, "Jump volatility must be non-negative"),
        ("model", "unsupported", "Unsupported market model"),
    ],
)
def test_reject_invalid_market_parameters(market, field, value, message):
    config = replace(market, **{field: value})

    with pytest.raises(MarketSimulationError, match=message):
        jump_compensator(config)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("horizon_seconds", 0, "Simulation horizon must be positive"),
        ("horizon_seconds", -1, "Simulation horizon must be positive"),
        ("time_step_seconds", 0, "Time step must be positive"),
        ("time_step_seconds", -1, "Time step must be positive"),
        ("time_step_seconds", 7000, "Simulation horizon must be divisible"),
        ("path_count", 0, "Path count must be positive"),
        ("path_count", -1, "Path count must be positive"),
        ("seed", -1, "Random seed must be non-negative"),
    ],
)
def test_reject_invalid_simulation_parameters(
    simulation,
    field,
    value,
    message,
):
    config = replace(simulation, **{field: value})

    with pytest.raises(MarketSimulationError, match=message):
        time_grid(config)


def test_gbm_jump_compensator_is_zero(market):
    assert jump_compensator(market) == 0.0


def test_zero_intensity_jump_compensator(market):
    config = replace(
        market,
        model=MarketModel.JUMP_DIFFUSION,
        jump_intensity=0.0,
    )

    assert jump_compensator(config) == 0.0


def test_merton_jump_compensator(market):
    config = replace(
        market,
        model=MarketModel.JUMP_DIFFUSION,
    )

    expected = math.expm1(config.jump_mean + 0.5 * config.jump_volatility**2)

    assert jump_compensator(config) == pytest.approx(expected)


def test_deterministic_jump_compensator(market):
    config = replace(
        market,
        model=MarketModel.JUMP_DIFFUSION,
        jump_mean=-0.2,
        jump_volatility=0.0,
    )

    assert jump_compensator(config) == pytest.approx(math.expm1(-0.2))


def test_zero_jump_size_compensator(market):
    config = replace(
        market,
        model=MarketModel.JUMP_DIFFUSION,
        jump_mean=0.0,
        jump_volatility=0.0,
    )

    assert jump_compensator(config) == 0.0


def test_jump_compensator_overflow(market):
    config = replace(
        market,
        model=MarketModel.JUMP_DIFFUSION,
        jump_mean=1000.0,
    )

    with pytest.raises(
        MarketSimulationError,
        match="Jump compensator exceeds numeric limits",
    ):
        jump_compensator(config)


def test_jump_volatility_overflow(market):
    config = replace(
        market,
        model=MarketModel.JUMP_DIFFUSION,
        jump_volatility=1e200,
    )

    with pytest.raises(
        MarketSimulationError,
        match="Jump compensator exceeds numeric limits",
    ):
        jump_compensator(config)


def test_non_finite_jump_compensator(market):
    config = replace(
        market,
        model=MarketModel.JUMP_DIFFUSION,
    )

    with (
        patch("risk_engine.market.math.expm1", return_value=float("inf")),
        pytest.raises(
            MarketSimulationError,
            match="Jump compensator must be finite",
        ),
    ):
        jump_compensator(config)


def test_path_generator_reproducibility():
    first = path_generator(42, 0).standard_normal(128)
    second = path_generator(42, 0).standard_normal(128)

    np.testing.assert_array_equal(first, second)


def test_path_generator_seed_isolation():
    first = path_generator(42, 0).standard_normal(128)
    second = path_generator(43, 0).standard_normal(128)

    assert not np.array_equal(first, second)


def test_path_generator_path_isolation():
    first = path_generator(42, 0).standard_normal(128)
    second = path_generator(42, 1).standard_normal(128)

    assert not np.array_equal(first, second)


def test_path_generator_uses_pcg64():
    generator = path_generator(42, 0)

    assert isinstance(generator, np.random.Generator)
    assert isinstance(generator.bit_generator, np.random.PCG64)


def test_zero_seed_and_path_identifier():
    generator = path_generator(0, 0)

    assert np.all(np.isfinite(generator.standard_normal(32)))


def test_reject_negative_generator_seed():
    with pytest.raises(
        MarketSimulationError,
        match="Random seed must be non-negative",
    ):
        path_generator(-1, 0)


def test_reject_negative_generator_path_identifier():
    with pytest.raises(
        MarketSimulationError,
        match="Path identifier must be non-negative",
    ):
        path_generator(42, -1)


@pytest.mark.parametrize("path_id", [-1, 16, 17])
def test_reject_path_identifier_outside_scope(
    market,
    simulation,
    path_id,
):
    with pytest.raises(
        MarketSimulationError,
        match="Path identifier outside simulation scope",
    ):
        simulate_price_path(market, simulation, path_id)


@pytest.mark.parametrize(
    "model",
    [MarketModel.GBM, MarketModel.JUMP_DIFFUSION],
)
def test_price_path_shape_and_domain(market, simulation, model):
    config = replace(market, model=model)

    prices = simulate_price_path(config, simulation, 0)

    assert prices.shape == (25,)
    assert prices.dtype == np.float64
    assert prices[0] == config.initial_price
    assert np.all(np.isfinite(prices))
    assert np.all(prices > 0.0)


@pytest.mark.parametrize(
    "model",
    [MarketModel.GBM, MarketModel.JUMP_DIFFUSION],
)
def test_price_path_reproducibility(market, simulation, model):
    config = replace(market, model=model)

    first = simulate_price_path(config, simulation, 0)
    second = simulate_price_path(config, simulation, 0)

    np.testing.assert_array_equal(first, second)


def test_price_path_seed_isolation(market, simulation):
    first = simulate_price_path(market, simulation, 0)

    second = simulate_price_path(
        market,
        replace(simulation, seed=43),
        0,
    )

    assert not np.array_equal(first, second)


def test_price_path_identifier_isolation(market, simulation):
    first = simulate_price_path(market, simulation, 0)
    second = simulate_price_path(market, simulation, 1)

    assert not np.array_equal(first, second)


def test_path_count_does_not_change_existing_paths(market, simulation):
    first = simulate_price_path(market, simulation, 0)

    second = simulate_price_path(
        market,
        replace(simulation, path_count=32),
        0,
    )

    np.testing.assert_array_equal(first, second)


def test_last_valid_path_identifier(market, simulation):
    prices = simulate_price_path(
        market,
        simulation,
        simulation.path_count - 1,
    )

    assert prices.shape == (25,)
    assert np.all(prices > 0.0)


@pytest.mark.parametrize("drift", [-0.2, 0.0, 0.2])
def test_deterministic_gbm_solution(market, simulation, drift):
    config = replace(
        market,
        annual_drift=drift,
        annual_volatility=0.0,
    )

    timestamps = time_grid(simulation)

    expected = config.initial_price * np.exp(drift * timestamps / SECONDS_PER_YEAR)

    actual = simulate_price_path(config, simulation, 0)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-12,
        atol=1e-10,
    )


def test_gbm_exact_discrete_transition(market, simulation):
    step_count = simulation.horizon_seconds // simulation.time_step_seconds

    dt = simulation.time_step_seconds / SECONDS_PER_YEAR

    generator = path_generator(simulation.seed, 0)

    normals = generator.standard_normal(step_count)

    increments = (
        market.annual_drift - 0.5 * market.annual_volatility**2
    ) * dt + market.annual_volatility * math.sqrt(dt) * normals

    expected = np.concatenate(
        (
            np.array([market.initial_price]),
            market.initial_price * np.exp(np.cumsum(increments)),
        )
    )

    actual = simulate_price_path(market, simulation, 0)

    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_gbm_ignores_jump_parameters(market, simulation):
    alternative = replace(
        market,
        jump_intensity=100.0,
        jump_mean=-0.9,
        jump_volatility=2.0,
    )

    np.testing.assert_array_equal(
        simulate_price_path(market, simulation, 0),
        simulate_price_path(alternative, simulation, 0),
    )


def test_zero_intensity_merton_matches_gbm(market, simulation):
    alternative = replace(
        market,
        model=MarketModel.JUMP_DIFFUSION,
        jump_intensity=0.0,
    )

    np.testing.assert_array_equal(
        simulate_price_path(market, simulation, 0),
        simulate_price_path(alternative, simulation, 0),
    )


def test_merton_exact_discrete_transition(market, simulation):
    config = replace(
        market,
        model=MarketModel.JUMP_DIFFUSION,
        jump_intensity=5000.0,
    )

    step_count = simulation.horizon_seconds // simulation.time_step_seconds

    dt = simulation.time_step_seconds / SECONDS_PER_YEAR

    generator = path_generator(simulation.seed, 0)

    diffusion_normals = generator.standard_normal(step_count)

    jump_counts = generator.poisson(
        config.jump_intensity * dt,
        size=step_count,
    )

    jump_normals = generator.standard_normal(step_count)

    compensator = math.expm1(config.jump_mean + 0.5 * config.jump_volatility**2)

    drift = (
        config.annual_drift
        - config.jump_intensity * compensator
        - 0.5 * config.annual_volatility**2
    ) * dt

    increments = (
        drift
        + config.annual_volatility * math.sqrt(dt) * diffusion_normals
        + jump_counts * config.jump_mean
        + np.sqrt(jump_counts) * config.jump_volatility * jump_normals
    )

    expected = np.concatenate(
        (
            np.array([config.initial_price]),
            config.initial_price * np.exp(np.cumsum(increments)),
        )
    )

    actual = simulate_price_path(config, simulation, 0)

    assert np.any(jump_counts > 0)

    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_zero_jump_sizes_match_gbm(market, simulation):
    alternative = replace(
        market,
        model=MarketModel.JUMP_DIFFUSION,
        jump_mean=0.0,
        jump_volatility=0.0,
    )

    np.testing.assert_array_equal(
        simulate_price_path(market, simulation, 0),
        simulate_price_path(alternative, simulation, 0),
    )


@pytest.mark.parametrize(
    "model",
    [MarketModel.GBM, MarketModel.JUMP_DIFFUSION],
)
def test_market_paths_shape_and_domain(market, simulation, model):
    config = replace(market, model=model)

    paths = simulate_market_paths(config, simulation)

    assert paths.shape == (16, 25)
    assert paths.dtype == np.float64
    assert np.all(np.isfinite(paths))
    assert np.all(paths > 0.0)
    assert np.all(paths[:, 0] == config.initial_price)


def test_market_paths_match_individual_paths(market, simulation):
    paths = simulate_market_paths(market, simulation)

    for path_id in range(simulation.path_count):
        expected = simulate_price_path(
            market,
            simulation,
            path_id,
        )

        np.testing.assert_array_equal(paths[path_id], expected)


def test_market_paths_reproducibility(market, simulation):
    first = simulate_market_paths(market, simulation)
    second = simulate_market_paths(market, simulation)

    np.testing.assert_array_equal(first, second)


def test_single_path_simulation(market, simulation):
    config = replace(simulation, path_count=1)

    paths = simulate_market_paths(market, config)

    assert paths.shape == (1, 25)

    np.testing.assert_array_equal(
        paths[0],
        simulate_price_path(market, config, 0),
    )


def test_gbm_terminal_log_return_moments(market, simulation):
    config = replace(
        simulation,
        horizon_seconds=SECONDS_PER_YEAR,
        time_step_seconds=SECONDS_PER_YEAR,
        path_count=4096,
    )

    paths = simulate_market_paths(market, config)

    log_returns = np.log(paths[:, -1] / market.initial_price)

    expected_mean = market.annual_drift - 0.5 * market.annual_volatility**2

    expected_variance = market.annual_volatility**2

    mean_standard_error = market.annual_volatility / math.sqrt(config.path_count)

    variance_standard_error = expected_variance * math.sqrt(2.0 / (config.path_count - 1))

    assert abs(float(np.mean(log_returns)) - expected_mean) < (6.0 * mean_standard_error)

    assert (
        abs(float(np.var(log_returns, ddof=1)) - expected_variance) < 6.0 * variance_standard_error
    )


def test_merton_terminal_log_return_moments(market, simulation):
    market_config = replace(
        market,
        model=MarketModel.JUMP_DIFFUSION,
    )

    simulation_config = replace(
        simulation,
        horizon_seconds=SECONDS_PER_YEAR,
        time_step_seconds=SECONDS_PER_YEAR,
        path_count=4096,
    )

    paths = simulate_market_paths(
        market_config,
        simulation_config,
    )

    log_returns = np.log(paths[:, -1] / market_config.initial_price)

    intensity = market_config.jump_intensity
    jump_mean = market_config.jump_mean
    jump_variance = market_config.jump_volatility**2
    diffusion_variance = market_config.annual_volatility**2

    expected_mean = (
        market_config.annual_drift
        - intensity * jump_compensator(market_config)
        - 0.5 * diffusion_variance
        + intensity * jump_mean
    )

    expected_variance = diffusion_variance + intensity * (jump_variance + jump_mean**2)

    fourth_cumulant = intensity * (
        jump_mean**4 + 6.0 * jump_mean**2 * jump_variance + 3.0 * jump_variance**2
    )

    mean_standard_error = math.sqrt(expected_variance / simulation_config.path_count)

    variance_standard_error = math.sqrt(
        fourth_cumulant / simulation_config.path_count
        + 2.0 * expected_variance**2 / (simulation_config.path_count - 1)
    )

    assert abs(float(np.mean(log_returns)) - expected_mean) < (6.0 * mean_standard_error)

    assert (
        abs(float(np.var(log_returns, ddof=1)) - expected_variance) < 6.0 * variance_standard_error
    )


def test_market_simulation_price_overflow(market, simulation):
    config = replace(
        market,
        annual_drift=1e9,
        annual_volatility=0.0,
    )

    with pytest.raises(
        MarketSimulationError,
        match="Numerical failure during market simulation",
    ):
        simulate_price_path(config, simulation, 0)


def test_market_simulation_price_underflow(market, simulation):
    config = replace(
        market,
        annual_drift=-1e9,
        annual_volatility=0.0,
    )

    with pytest.raises(
        MarketSimulationError,
        match="Non-positive market prices generated",
    ):
        simulate_price_path(config, simulation, 0)


def test_market_simulation_volatility_overflow(market, simulation):
    config = replace(
        market,
        annual_volatility=1e200,
    )

    with pytest.raises(
        MarketSimulationError,
        match="Numerical failure during market simulation",
    ):
        simulate_price_path(config, simulation, 0)


def test_market_simulation_preserves_domain_error(market, simulation):
    config = replace(
        market,
        model=MarketModel.JUMP_DIFFUSION,
        jump_mean=1000.0,
    )

    with pytest.raises(
        MarketSimulationError,
        match="Jump compensator exceeds numeric limits",
    ):
        simulate_price_path(config, simulation, 0)


def test_non_finite_log_returns(market, simulation):
    generator = path_generator(simulation.seed, 0)

    with (
        patch(
            "risk_engine.market.path_generator",
        ) as generator_factory,
        pytest.raises(
            MarketSimulationError,
            match="Non-finite log returns generated",
        ),
    ):
        generator_factory.return_value.standard_normal.return_value = np.full(24, np.inf)
        generator_factory.return_value.poisson.side_effect = generator.poisson

        simulate_price_path(market, simulation, 0)


def test_non_finite_market_prices(market, simulation):
    with (
        patch(
            "risk_engine.market.np.exp",
            return_value=np.full(25, np.inf),
        ),
        pytest.raises(
            MarketSimulationError,
            match="Non-finite market prices generated",
        ),
    ):
        simulate_price_path(market, simulation, 0)


def test_market_simulation_wraps_value_error(market, simulation):
    with (
        patch(
            "risk_engine.market._log_returns",
            side_effect=ValueError("Invalid numerical input"),
        ),
        pytest.raises(
            MarketSimulationError,
            match="Numerical failure during market simulation",
        ),
    ):
        simulate_price_path(market, simulation, 0)
