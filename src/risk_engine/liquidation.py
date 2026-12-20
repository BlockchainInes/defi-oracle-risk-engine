import math

from risk_engine.models import (
    ExecutionConfig,
    LiquidationResult,
    LiquidationStatus,
    PositionConfig,
    PositionState,
    PriceState,
)
from risk_engine.portfolio import (
    build_price_state,
    health_factor,
    validate_position,
)


class LiquidationError(ValueError):
    pass


def _validate_config(config: PositionConfig) -> None:
    if (
        not math.isfinite(config.liquidation_threshold)
        or not 0.0 < config.liquidation_threshold <= 1.0
    ):
        raise LiquidationError("Liquidation threshold must be within (0, 1]")

    if not math.isfinite(config.liquidation_bonus) or config.liquidation_bonus < 0.0:
        raise LiquidationError("Liquidation bonus must be finite and non-negative")

    if not math.isfinite(config.close_factor) or not 0.0 < config.close_factor <= 1.0:
        raise LiquidationError("Close factor must be within (0, 1]")


def _validate_prices(
    prices: PriceState,
    config: ExecutionConfig,
) -> None:
    expected = build_price_state(
        prices.timestamp,
        prices.market_price,
        prices.oracle_price,
        config,
    )

    if not math.isfinite(prices.execution_price) or prices.execution_price <= 0.0:
        raise LiquidationError("Execution price must be finite and positive")

    if prices.execution_price != expected.execution_price:
        raise LiquidationError("Execution price is inconsistent with execution configuration")


def _inactive_result(
    status: LiquidationStatus,
    state: PositionState,
    timestamp: int,
    factor: float,
) -> LiquidationResult:
    return LiquidationResult(
        status=status,
        timestamp=timestamp,
        health_factor=factor,
        repayment=0.0,
        collateral_seized=0.0,
        gross_profit=0.0,
        net_profit=0.0,
        execution_cost=0.0,
        position_before=state,
        position_after=state,
    )


def repayment_capacity(
    state: PositionState,
    oracle_price: float,
    config: PositionConfig,
) -> float:
    validate_position(state)
    _validate_config(config)

    if not math.isfinite(oracle_price) or oracle_price <= 0.0:
        raise LiquidationError("Oracle price must be finite and positive")

    collateral_value = state.collateral_quantity * oracle_price

    if not math.isfinite(collateral_value):
        raise LiquidationError("Collateral valuation exceeds numeric limits")

    collateral_capacity = collateral_value / (1.0 + config.liquidation_bonus)

    close_factor_capacity = state.outstanding_debt * config.close_factor

    return min(
        state.outstanding_debt,
        close_factor_capacity,
        collateral_capacity,
    )


def evaluate_liquidation(
    state: PositionState,
    prices: PriceState,
    position_config: PositionConfig,
    execution_config: ExecutionConfig,
) -> LiquidationResult:
    validate_position(state)
    _validate_config(position_config)
    _validate_prices(prices, execution_config)

    factor = health_factor(
        state,
        prices.oracle_price,
        position_config.liquidation_threshold,
    )

    if state.is_closed:
        return _inactive_result(
            LiquidationStatus.CLOSED,
            state,
            prices.timestamp,
            factor,
        )

    if factor >= 1.0:
        return _inactive_result(
            LiquidationStatus.NOT_ELIGIBLE,
            state,
            prices.timestamp,
            factor,
        )

    repayment = repayment_capacity(
        state,
        prices.oracle_price,
        position_config,
    )

    if repayment <= 0.0:
        return _inactive_result(
            LiquidationStatus.NO_REPAYMENT_CAPACITY,
            state,
            prices.timestamp,
            factor,
        )

    collateral_capacity = (
        state.collateral_quantity * prices.oracle_price / (1.0 + position_config.liquidation_bonus)
    )

    if repayment == collateral_capacity:
        collateral_seized = state.collateral_quantity
    else:
        collateral_seized = min(
            repayment * (1.0 + position_config.liquidation_bonus) / prices.oracle_price,
            state.collateral_quantity,
        )

    gross_profit = collateral_seized * prices.execution_price - repayment

    net_profit = gross_profit - execution_config.execution_cost

    values = (
        repayment,
        collateral_seized,
        gross_profit,
        net_profit,
    )

    if not all(math.isfinite(value) for value in values):
        raise LiquidationError("Liquidation calculation exceeds numeric limits")

    if collateral_seized <= 0.0:
        return _inactive_result(
            LiquidationStatus.NO_REPAYMENT_CAPACITY,
            state,
            prices.timestamp,
            factor,
        )

    if net_profit <= 0.0:
        return _inactive_result(
            LiquidationStatus.UNPROFITABLE,
            state,
            prices.timestamp,
            factor,
        )

    remaining_debt = state.outstanding_debt - repayment

    remaining_collateral = state.collateral_quantity - collateral_seized

    if (
        remaining_debt >= state.outstanding_debt
        or remaining_collateral >= state.collateral_quantity
    ):
        raise LiquidationError("Liquidation state transition below numeric resolution")

    updated_state = PositionState(
        collateral_quantity=remaining_collateral,
        outstanding_debt=remaining_debt,
        cumulative_repayment=(state.cumulative_repayment + repayment),
        cumulative_collateral_seized=(state.cumulative_collateral_seized + collateral_seized),
        cumulative_liquidator_profit=(state.cumulative_liquidator_profit + net_profit),
        liquidation_count=state.liquidation_count + 1,
    )

    validate_position(updated_state)

    return LiquidationResult(
        status=LiquidationStatus.EXECUTED,
        timestamp=prices.timestamp,
        health_factor=factor,
        repayment=repayment,
        collateral_seized=collateral_seized,
        gross_profit=gross_profit,
        net_profit=net_profit,
        execution_cost=execution_config.execution_cost,
        position_before=state,
        position_after=updated_state,
    )
