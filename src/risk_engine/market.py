import math

import numpy as np
from numpy.typing import NDArray

from risk_engine.models import MarketConfig, MarketModel, SimulationConfig

SECONDS_PER_YEAR = 365 * 24 * 60 * 60

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


class MarketSimulationError(ValueError):
    pass


def _validate_market(config: MarketConfig) -> None:
    values = (
        config.initial_price,
        config.annual_drift,
        config.annual_volatility,
        config.jump_intensity,
        config.jump_mean,
        config.jump_volatility,
    )

    if not all(math.isfinite(value) for value in values):
        raise MarketSimulationError("Market parameters must be finite")

    if config.initial_price <= 0.0:
        raise MarketSimulationError("Initial price must be positive")

    if config.annual_volatility < 0.0:
        raise MarketSimulationError("Annual volatility must be non-negative")

    if config.jump_intensity < 0.0:
        raise MarketSimulationError("Jump intensity must be non-negative")

    if config.jump_volatility < 0.0:
        raise MarketSimulationError("Jump volatility must be non-negative")

    if config.model not in (
        MarketModel.GBM,
        MarketModel.JUMP_DIFFUSION,
    ):
        raise MarketSimulationError("Unsupported market model")


def _validate_simulation(config: SimulationConfig) -> None:
    if config.horizon_seconds <= 0:
        raise MarketSimulationError("Simulation horizon must be positive")

    if config.time_step_seconds <= 0:
        raise MarketSimulationError("Time step must be positive")

    if config.horizon_seconds % config.time_step_seconds != 0:
        raise MarketSimulationError("Simulation horizon must be divisible by the time step")

    if config.path_count <= 0:
        raise MarketSimulationError("Path count must be positive")

    if config.seed < 0:
        raise MarketSimulationError("Random seed must be non-negative")


def time_grid(config: SimulationConfig) -> IntArray:
    _validate_simulation(config)

    step_count = config.horizon_seconds // config.time_step_seconds

    timestamps: IntArray = np.arange(step_count + 1, dtype=np.int64) * config.time_step_seconds

    return timestamps


def jump_compensator(config: MarketConfig) -> float:
    _validate_market(config)

    if config.model is MarketModel.GBM or config.jump_intensity == 0.0:
        return 0.0

    try:
        exponent = config.jump_mean + 0.5 * config.jump_volatility**2

        compensator = math.expm1(exponent)

    except OverflowError as exc:
        raise MarketSimulationError("Jump compensator exceeds numeric limits") from exc

    if not math.isfinite(compensator):
        raise MarketSimulationError("Jump compensator must be finite")

    return compensator


def path_generator(seed: int, path_id: int) -> np.random.Generator:
    if seed < 0:
        raise MarketSimulationError("Random seed must be non-negative")

    if path_id < 0:
        raise MarketSimulationError("Path identifier must be non-negative")

    sequence = np.random.SeedSequence([seed, path_id])

    return np.random.Generator(np.random.PCG64(sequence))


def _log_returns(
    config: MarketConfig,
    step_count: int,
    dt: float,
    generator: np.random.Generator,
) -> FloatArray:
    volatility = config.annual_volatility

    intensity = config.jump_intensity if config.model is MarketModel.JUMP_DIFFUSION else 0.0

    compensator = jump_compensator(config)

    drift = (config.annual_drift - intensity * compensator - 0.5 * volatility**2) * dt

    diffusion: FloatArray = volatility * math.sqrt(dt) * generator.standard_normal(step_count)

    increments: FloatArray = drift + diffusion

    if intensity > 0.0:
        jump_counts = generator.poisson(
            intensity * dt,
            size=step_count,
        )

        jump_normals = generator.standard_normal(step_count)

        jump_returns: FloatArray = (
            jump_counts * config.jump_mean
            + np.sqrt(jump_counts) * config.jump_volatility * jump_normals
        )

        increments = increments + jump_returns

    if not np.all(np.isfinite(increments)):
        raise MarketSimulationError("Non-finite log returns generated")

    return increments


def simulate_price_path(
    market: MarketConfig,
    simulation: SimulationConfig,
    path_id: int,
) -> FloatArray:
    _validate_market(market)
    _validate_simulation(simulation)

    if not 0 <= path_id < simulation.path_count:
        raise MarketSimulationError("Path identifier outside simulation scope")

    step_count = simulation.horizon_seconds // simulation.time_step_seconds

    dt = simulation.time_step_seconds / SECONDS_PER_YEAR

    generator = path_generator(simulation.seed, path_id)

    try:
        with np.errstate(
            over="raise",
            invalid="raise",
            divide="raise",
            under="ignore",
        ):
            increments = _log_returns(
                market,
                step_count,
                dt,
                generator,
            )

            log_prices: FloatArray = np.empty(
                step_count + 1,
                dtype=np.float64,
            )

            initial_log_price = math.log(market.initial_price)

            log_prices[0] = initial_log_price

            log_prices[1:] = initial_log_price + np.cumsum(increments, dtype=np.float64)

            prices: FloatArray = np.exp(log_prices)

    except (FloatingPointError, OverflowError, ValueError) as exc:
        if isinstance(exc, MarketSimulationError):
            raise

        raise MarketSimulationError("Numerical failure during market simulation") from exc

    prices[0] = market.initial_price

    if not np.all(np.isfinite(prices)):
        raise MarketSimulationError("Non-finite market prices generated")

    if np.any(prices <= 0.0):
        raise MarketSimulationError("Non-positive market prices generated")

    return prices


def simulate_market_paths(
    market: MarketConfig,
    simulation: SimulationConfig,
) -> FloatArray:
    _validate_market(market)
    _validate_simulation(simulation)

    step_count = simulation.horizon_seconds // simulation.time_step_seconds

    paths: FloatArray = np.empty(
        (simulation.path_count, step_count + 1),
        dtype=np.float64,
    )

    for path_id in range(simulation.path_count):
        paths[path_id] = simulate_price_path(
            market,
            simulation,
            path_id,
        )

    return paths
