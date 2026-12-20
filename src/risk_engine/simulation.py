import math
from collections.abc import Collection

import numpy as np

from risk_engine.liquidation import evaluate_liquidation
from risk_engine.market import (
    FloatArray,
    simulate_price_path,
    time_grid,
)
from risk_engine.models import (
    EngineConfig,
    PathObservation,
    PathResult,
    SimulationResult,
)
from risk_engine.oracle import (
    advance_oracle,
    initialize_oracle,
    oracle_staleness,
)
from risk_engine.portfolio import (
    build_price_state,
    economic_bad_debt,
    health_factor,
    initialize_position,
    realized_unrecoverable_debt,
)
from risk_engine.risk_metrics import summarize_risk


class SimulationError(ValueError):
    pass


def _validate_market_path(
    config: EngineConfig,
    prices: FloatArray,
) -> None:
    expected_length = config.simulation.horizon_seconds // config.simulation.time_step_seconds + 1

    if prices.ndim != 1:
        raise SimulationError("Market path must be one-dimensional")

    if len(prices) != expected_length:
        raise SimulationError("Market path length does not match simulation grid")

    if not np.all(np.isfinite(prices)):
        raise SimulationError("Market path contains non-finite prices")

    if np.any(prices <= 0.0):
        raise SimulationError("Market path contains non-positive prices")

    if float(prices[0]) != config.market.initial_price:
        raise SimulationError("Market path initial price does not match configuration")


def simulate_path(
    config: EngineConfig,
    path_id: int,
    *,
    market_prices: FloatArray | None = None,
    record_observations: bool = False,
) -> PathResult:
    if (
        isinstance(path_id, bool)
        or not isinstance(path_id, int)
        or not 0 <= path_id < config.simulation.path_count
    ):
        raise SimulationError("Path identifier outside simulation scope")

    timestamps = time_grid(config.simulation)

    prices = (
        simulate_price_path(
            config.market,
            config.simulation,
            path_id,
        )
        if market_prices is None
        else market_prices
    )

    _validate_market_path(config, prices)

    oracle = initialize_oracle(config.market.initial_price)

    position = initialize_position(config.position)

    observations: list[PathObservation] = []

    publication_count = 0
    maximum_staleness = 0
    minimum_health_factor = math.inf

    ever_eligible = False
    ever_executed = False

    terminal_prices = build_price_state(
        0,
        config.market.initial_price,
        oracle.published_price,
        config.execution,
    )

    for raw_timestamp, raw_price in zip(
        timestamps,
        prices,
        strict=True,
    ):
        timestamp = int(raw_timestamp)
        market_price = float(raw_price)

        if timestamp > 0:
            oracle, publications = advance_oracle(
                config.oracle,
                oracle,
                market_price,
                timestamp,
            )

            publication_count += len(publications)

        staleness = oracle_staleness(
            oracle,
            timestamp,
        )

        maximum_staleness = max(
            maximum_staleness,
            staleness,
        )

        current_prices = build_price_state(
            timestamp,
            market_price,
            oracle.published_price,
            config.execution,
        )

        liquidation = evaluate_liquidation(
            position,
            current_prices,
            config.position,
            config.execution,
        )

        eligible = not position.is_closed and liquidation.health_factor < 1.0

        minimum_health_factor = min(
            minimum_health_factor,
            liquidation.health_factor,
        )

        ever_eligible = ever_eligible or eligible
        ever_executed = ever_executed or liquidation.executed

        position = liquidation.position_after

        post_liquidation_factor = health_factor(
            position,
            current_prices.oracle_price,
            config.position.liquidation_threshold,
        )

        minimum_health_factor = min(
            minimum_health_factor,
            post_liquidation_factor,
        )

        if record_observations:
            observations.append(
                PathObservation(
                    timestamp=timestamp,
                    market_price=current_prices.market_price,
                    oracle_price=current_prices.oracle_price,
                    execution_price=current_prices.execution_price,
                    oracle_staleness_seconds=staleness,
                    collateral_quantity=position.collateral_quantity,
                    outstanding_debt=position.outstanding_debt,
                    health_factor=post_liquidation_factor,
                    liquidation_eligible=eligible,
                    liquidation_executed=liquidation.executed,
                    economic_bad_debt=economic_bad_debt(
                        position,
                        current_prices.execution_price,
                    ),
                )
            )

        terminal_prices = current_prices

    terminal_bad_debt = economic_bad_debt(
        position,
        terminal_prices.execution_price,
    )

    unrecoverable_debt = realized_unrecoverable_debt(position)

    return PathResult(
        path_id=path_id,
        terminal_market_price=terminal_prices.market_price,
        terminal_oracle_price=terminal_prices.oracle_price,
        terminal_execution_price=terminal_prices.execution_price,
        terminal_collateral=position.collateral_quantity,
        terminal_debt=position.outstanding_debt,
        terminal_bad_debt=terminal_bad_debt,
        realized_unrecoverable_debt=unrecoverable_debt,
        protocol_loss=terminal_bad_debt,
        cumulative_repayment=position.cumulative_repayment,
        cumulative_collateral_seized=position.cumulative_collateral_seized,
        cumulative_liquidator_profit=position.cumulative_liquidator_profit,
        liquidation_count=position.liquidation_count,
        oracle_publication_count=publication_count,
        maximum_oracle_staleness_seconds=maximum_staleness,
        minimum_health_factor=minimum_health_factor,
        ever_liquidation_eligible=ever_eligible,
        ever_liquidation_executed=ever_executed,
        observations=tuple(observations),
    )


def simulate_paths(
    config: EngineConfig,
    *,
    observation_path_ids: Collection[int] = (),
) -> tuple[PathResult, ...]:
    if config.simulation.path_count <= 0:
        raise SimulationError("Path count must be positive")

    selected_paths = frozenset(observation_path_ids)

    if any(
        isinstance(path_id, bool)
        or not isinstance(path_id, int)
        or not 0 <= path_id < config.simulation.path_count
        for path_id in selected_paths
    ):
        raise SimulationError("Observation path identifier outside simulation scope")

    return tuple(
        simulate_path(
            config,
            path_id,
            record_observations=path_id in selected_paths,
        )
        for path_id in range(config.simulation.path_count)
    )


def run_simulation(
    config: EngineConfig,
    *,
    observation_path_ids: Collection[int] = (),
) -> SimulationResult:
    if config.simulation.path_count < 2:
        raise SimulationError("Risk aggregation requires at least two paths")

    paths = simulate_paths(
        config,
        observation_path_ids=observation_path_ids,
    )

    risk_summary = summarize_risk(
        paths,
        config.risk,
    )

    return SimulationResult(
        config=config,
        paths=paths,
        risk_summary=risk_summary,
    )
