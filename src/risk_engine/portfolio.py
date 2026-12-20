import math

from risk_engine.models import (
    ExecutionConfig,
    PositionConfig,
    PositionState,
    PriceState,
)


class PortfolioError(ValueError):
    pass


def _validate_nonnegative(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise PortfolioError(f"{name} must be finite and non-negative")


def _validate_price(price: float) -> None:
    if not math.isfinite(price) or price <= 0.0:
        raise PortfolioError("Price must be finite and strictly positive")


def _validate_threshold(threshold: float) -> None:
    if not math.isfinite(threshold) or not 0.0 < threshold <= 1.0:
        raise PortfolioError("Liquidation threshold must be within (0, 1]")


def _validate_result(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise PortfolioError(f"{name} exceeds numeric limits")

    return value


def validate_position(state: PositionState) -> None:
    _validate_nonnegative(
        state.collateral_quantity,
        "Collateral quantity",
    )

    _validate_nonnegative(
        state.outstanding_debt,
        "Outstanding debt",
    )

    _validate_nonnegative(
        state.cumulative_repayment,
        "Cumulative repayment",
    )

    _validate_nonnegative(
        state.cumulative_collateral_seized,
        "Cumulative collateral seized",
    )

    _validate_nonnegative(
        state.cumulative_liquidator_profit,
        "Cumulative liquidator profit",
    )

    if (
        isinstance(state.liquidation_count, bool)
        or not isinstance(state.liquidation_count, int)
        or state.liquidation_count < 0
    ):
        raise PortfolioError("Liquidation count must be a non-negative integer")


def initialize_position(
    config: PositionConfig,
) -> PositionState:
    _validate_threshold(config.liquidation_threshold)

    _validate_nonnegative(
        config.liquidation_bonus,
        "Liquidation bonus",
    )

    if not math.isfinite(config.close_factor) or not 0.0 < config.close_factor <= 1.0:
        raise PortfolioError("Close factor must be within (0, 1]")

    state = PositionState(
        collateral_quantity=config.collateral_quantity,
        outstanding_debt=config.outstanding_debt,
    )

    validate_position(state)

    return state


def execution_price(
    market_price: float,
    config: ExecutionConfig,
) -> float:
    _validate_price(market_price)

    if not math.isfinite(config.execution_discount) or not 0.0 <= config.execution_discount < 1.0:
        raise PortfolioError("Execution discount must be within [0, 1)")

    _validate_nonnegative(
        config.execution_cost,
        "Execution cost",
    )

    price = market_price * (1.0 - config.execution_discount)

    _validate_price(price)

    return price


def build_price_state(
    timestamp: int,
    market_price: float,
    oracle_price: float,
    config: ExecutionConfig,
) -> PriceState:
    if isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp < 0:
        raise PortfolioError("Timestamp must be a non-negative integer")

    _validate_price(market_price)
    _validate_price(oracle_price)

    return PriceState(
        timestamp=timestamp,
        market_price=market_price,
        oracle_price=oracle_price,
        execution_price=execution_price(
            market_price,
            config,
        ),
    )


def collateral_value(
    state: PositionState,
    price: float,
) -> float:
    validate_position(state)
    _validate_price(price)

    value = state.collateral_quantity * price

    return _validate_result(
        value,
        "Collateral value",
    )


def health_factor(
    state: PositionState,
    oracle_price: float,
    liquidation_threshold: float,
) -> float:
    validate_position(state)
    _validate_price(oracle_price)
    _validate_threshold(liquidation_threshold)

    if state.is_closed:
        return math.inf

    value = collateral_value(
        state,
        oracle_price,
    )

    factor = value * liquidation_threshold / state.outstanding_debt

    return _validate_result(
        factor,
        "Health factor",
    )


def loan_to_value(
    state: PositionState,
    oracle_price: float,
) -> float:
    validate_position(state)
    _validate_price(oracle_price)

    if state.is_closed:
        return 0.0

    if state.is_collateral_exhausted:
        return math.inf

    value = collateral_value(
        state,
        oracle_price,
    )

    if value == 0.0:
        raise PortfolioError("Collateral valuation underflow")

    ratio = state.outstanding_debt / value

    return _validate_result(
        ratio,
        "Loan-to-value ratio",
    )


def liquidation_barrier(
    state: PositionState,
    liquidation_threshold: float,
) -> float:
    validate_position(state)
    _validate_threshold(liquidation_threshold)

    if state.is_closed:
        return 0.0

    if state.is_collateral_exhausted:
        return math.inf

    denominator = state.collateral_quantity * liquidation_threshold

    if denominator == 0.0:
        raise PortfolioError("Liquidation barrier denominator underflow")

    barrier = state.outstanding_debt / denominator

    return _validate_result(
        barrier,
        "Liquidation barrier",
    )


def is_liquidation_eligible(
    state: PositionState,
    oracle_price: float,
    liquidation_threshold: float,
) -> bool:
    factor = health_factor(
        state,
        oracle_price,
        liquidation_threshold,
    )

    return not state.is_closed and factor < 1.0


def economic_bad_debt(
    state: PositionState,
    execution_price: float,
) -> float:
    value = collateral_value(
        state,
        execution_price,
    )

    return max(
        state.outstanding_debt - value,
        0.0,
    )


def realized_unrecoverable_debt(
    state: PositionState,
) -> float:
    validate_position(state)

    if state.is_collateral_exhausted:
        return state.outstanding_debt

    return 0.0
