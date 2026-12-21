import math
from dataclasses import replace

import pytest

from risk_engine.liquidation import (
    LiquidationError,
    evaluate_liquidation,
    repayment_capacity,
)
from risk_engine.models import (
    ExecutionConfig,
    LiquidationStatus,
    PositionConfig,
    PositionState,
    PriceState,
)
from risk_engine.portfolio import (
    PortfolioError,
    build_price_state,
)


@pytest.fixture
def position_config() -> PositionConfig:
    return PositionConfig(
        collateral_quantity=10.0,
        outstanding_debt=21000.0,
        liquidation_threshold=0.8,
        liquidation_bonus=0.05,
        close_factor=0.5,
    )


@pytest.fixture
def execution_config() -> ExecutionConfig:
    return ExecutionConfig(
        execution_discount=0.01,
        execution_cost=15.0,
    )


@pytest.fixture
def position() -> PositionState:
    return PositionState(
        collateral_quantity=10.0,
        outstanding_debt=21000.0,
    )


@pytest.mark.parametrize(
    "threshold",
    [
        -math.inf,
        -1.0,
        -0.01,
        0.0,
        1.0001,
        2.0,
        math.inf,
        math.nan,
    ],
)
def test_invalid_liquidation_threshold(
    position,
    position_config,
    threshold,
):
    config = replace(
        position_config,
        liquidation_threshold=threshold,
    )

    with pytest.raises(
        LiquidationError,
        match="Liquidation threshold",
    ):
        repayment_capacity(position, 2500.0, config)


@pytest.mark.parametrize(
    "bonus",
    [-math.inf, -1.0, -0.01, math.inf, math.nan],
)
def test_invalid_liquidation_bonus(
    position,
    position_config,
    bonus,
):
    config = replace(
        position_config,
        liquidation_bonus=bonus,
    )

    with pytest.raises(
        LiquidationError,
        match="Liquidation bonus",
    ):
        repayment_capacity(position, 2500.0, config)


@pytest.mark.parametrize(
    "close_factor",
    [
        -math.inf,
        -1.0,
        0.0,
        1.0001,
        2.0,
        math.inf,
        math.nan,
    ],
)
def test_invalid_close_factor(
    position,
    position_config,
    close_factor,
):
    config = replace(
        position_config,
        close_factor=close_factor,
    )

    with pytest.raises(
        LiquidationError,
        match="Close factor",
    ):
        repayment_capacity(position, 2500.0, config)


@pytest.mark.parametrize(
    "price",
    [-math.inf, -100.0, -1.0, 0.0, math.inf, math.nan],
)
def test_invalid_oracle_price(
    position,
    position_config,
    price,
):
    with pytest.raises(
        LiquidationError,
        match="Oracle price",
    ):
        repayment_capacity(
            position,
            price,
            position_config,
        )


@pytest.mark.parametrize(
    "price",
    [-math.inf, -1.0, 0.0, math.inf, math.nan],
)
def test_invalid_execution_price(
    position,
    position_config,
    execution_config,
    price,
):
    prices = PriceState(
        timestamp=60,
        market_price=2500.0,
        oracle_price=2500.0,
        execution_price=price,
    )

    with pytest.raises(
        LiquidationError,
        match="Execution price must be finite and positive",
    ):
        evaluate_liquidation(
            position,
            prices,
            position_config,
            execution_config,
        )


@pytest.mark.parametrize(
    "price",
    [1.0, 2400.0, 2474.0, 2476.0, 2500.0, 3000.0],
)
def test_inconsistent_execution_price(
    position,
    position_config,
    execution_config,
    price,
):
    prices = PriceState(
        timestamp=60,
        market_price=2500.0,
        oracle_price=2500.0,
        execution_price=price,
    )

    with pytest.raises(
        LiquidationError,
        match="Execution price is inconsistent",
    ):
        evaluate_liquidation(
            position,
            prices,
            position_config,
            execution_config,
        )


@pytest.mark.parametrize(
    "field",
    [
        "collateral_quantity",
        "outstanding_debt",
        "cumulative_repayment",
        "cumulative_collateral_seized",
        "cumulative_liquidator_profit",
    ],
)
@pytest.mark.parametrize(
    "value",
    [-1.0, math.inf, math.nan],
)
def test_invalid_position_state(
    position,
    position_config,
    execution_config,
    field,
    value,
):
    state = replace(position, **{field: value})

    prices = build_price_state(
        60,
        2500.0,
        2500.0,
        execution_config,
    )

    with pytest.raises(PortfolioError):
        repayment_capacity(
            state,
            2500.0,
            position_config,
        )

    with pytest.raises(PortfolioError):
        evaluate_liquidation(
            state,
            prices,
            position_config,
            execution_config,
        )


@pytest.mark.parametrize(
    "close_factor",
    [0.01, 0.1, 0.25, 0.5, 0.75, 1.0],
)
def test_close_factor_repayment_capacity(
    position,
    position_config,
    close_factor,
):
    config = replace(
        position_config,
        close_factor=close_factor,
    )

    capacity = repayment_capacity(
        position,
        3000.0,
        config,
    )

    assert capacity == pytest.approx(
        position.outstanding_debt * close_factor,
    )


@pytest.mark.parametrize(
    "bonus",
    [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
)
def test_collateral_limited_repayment_capacity(
    position_config,
    bonus,
):
    state = PositionState(
        collateral_quantity=1.0,
        outstanding_debt=10000.0,
    )

    config = replace(
        position_config,
        liquidation_bonus=bonus,
    )

    capacity = repayment_capacity(
        state,
        1000.0,
        config,
    )

    assert capacity == pytest.approx(
        1000.0 / (1.0 + bonus),
    )


@pytest.mark.parametrize(
    ("collateral", "debt", "expected"),
    [
        (0.0, 1000.0, 0.0),
        (10.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (10.0, 1000.0, 500.0),
    ],
)
def test_repayment_capacity_boundaries(
    position_config,
    collateral,
    debt,
    expected,
):
    state = PositionState(
        collateral_quantity=collateral,
        outstanding_debt=debt,
    )

    assert repayment_capacity(
        state,
        2500.0,
        position_config,
    ) == pytest.approx(expected)


def test_collateral_valuation_overflow(
    position_config,
):
    state = PositionState(
        collateral_quantity=1e308,
        outstanding_debt=1000.0,
    )

    with pytest.raises(
        LiquidationError,
        match="Collateral valuation exceeds numeric limits",
    ):
        repayment_capacity(
            state,
            2.0,
            position_config,
        )


def assert_inactive_result(
    result,
    state,
    expected_status,
):
    assert result.status is expected_status
    assert not result.executed
    assert result.repayment == 0.0
    assert result.collateral_seized == 0.0
    assert result.gross_profit == 0.0
    assert result.net_profit == 0.0
    assert result.execution_cost == 0.0
    assert result.position_before == state
    assert result.position_after == state


@pytest.mark.parametrize(
    "collateral",
    [0.0, 1.0, 10.0, 100.0],
)
def test_closed_position(
    position_config,
    execution_config,
    collateral,
):
    state = PositionState(
        collateral_quantity=collateral,
        outstanding_debt=0.0,
    )

    prices = build_price_state(
        60,
        2500.0,
        2500.0,
        execution_config,
    )

    result = evaluate_liquidation(
        state,
        prices,
        position_config,
        execution_config,
    )

    assert_inactive_result(
        result,
        state,
        LiquidationStatus.CLOSED,
    )

    assert math.isinf(result.health_factor)
    assert result.timestamp == 60


@pytest.mark.parametrize(
    "oracle_price",
    [2625.0, 2625.01, 2700.0, 3000.0, 5000.0],
)
def test_noneligible_position(
    position,
    position_config,
    execution_config,
    oracle_price,
):
    prices = build_price_state(
        120,
        oracle_price,
        oracle_price,
        execution_config,
    )

    result = evaluate_liquidation(
        position,
        prices,
        position_config,
        execution_config,
    )

    assert_inactive_result(
        result,
        position,
        LiquidationStatus.NOT_ELIGIBLE,
    )

    assert result.health_factor >= 1.0
    assert result.timestamp == 120


def test_exact_liquidation_boundary(
    position,
    position_config,
    execution_config,
):
    prices = build_price_state(
        60,
        2625.0,
        2625.0,
        execution_config,
    )

    result = evaluate_liquidation(
        position,
        prices,
        position_config,
        execution_config,
    )

    assert result.health_factor == 1.0

    assert_inactive_result(
        result,
        position,
        LiquidationStatus.NOT_ELIGIBLE,
    )


def test_exhausted_collateral(
    position_config,
    execution_config,
):
    state = PositionState(
        collateral_quantity=0.0,
        outstanding_debt=1000.0,
    )

    prices = build_price_state(
        60,
        2500.0,
        2500.0,
        execution_config,
    )

    result = evaluate_liquidation(
        state,
        prices,
        position_config,
        execution_config,
    )

    assert_inactive_result(
        result,
        state,
        LiquidationStatus.NO_REPAYMENT_CAPACITY,
    )

    assert result.health_factor == 0.0


def test_repayment_underflow(
    position_config,
):
    state = PositionState(
        collateral_quantity=1.0,
        outstanding_debt=math.ulp(0.0),
    )

    config = replace(
        position_config,
        liquidation_threshold=0.5,
        close_factor=0.5,
    )

    execution = ExecutionConfig(
        execution_discount=0.0,
        execution_cost=0.0,
    )

    prices = build_price_state(
        60,
        math.ulp(0.0),
        math.ulp(0.0),
        execution,
    )

    result = evaluate_liquidation(
        state,
        prices,
        config,
        execution,
    )

    assert_inactive_result(
        result,
        state,
        LiquidationStatus.NO_REPAYMENT_CAPACITY,
    )


@pytest.mark.parametrize(
    "market_price",
    [1000.0, 1500.0, 2000.0, 2300.0],
)
def test_unprofitable_liquidation(
    position,
    position_config,
    execution_config,
    market_price,
):
    prices = build_price_state(
        60,
        market_price,
        2500.0,
        execution_config,
    )

    result = evaluate_liquidation(
        position,
        prices,
        position_config,
        execution_config,
    )

    assert_inactive_result(
        result,
        position,
        LiquidationStatus.UNPROFITABLE,
    )

    assert result.health_factor < 1.0


@pytest.mark.parametrize(
    "execution_cost",
    [500.0, 1000.0, 10000.0],
)
def test_execution_cost_prevents_liquidation(
    position,
    position_config,
    execution_config,
    execution_cost,
):
    execution = replace(
        execution_config,
        execution_cost=execution_cost,
    )

    prices = build_price_state(
        60,
        2500.0,
        2500.0,
        execution,
    )

    result = evaluate_liquidation(
        position,
        prices,
        position_config,
        execution,
    )

    assert_inactive_result(
        result,
        position,
        LiquidationStatus.UNPROFITABLE,
    )


def test_zero_net_profit_rejected(
    position_config,
):
    state = PositionState(
        collateral_quantity=1.0,
        outstanding_debt=100.0,
    )

    config = replace(
        position_config,
        liquidation_threshold=0.5,
        liquidation_bonus=0.25,
        close_factor=0.5,
    )

    execution = ExecutionConfig(
        execution_discount=0.0,
        execution_cost=12.5,
    )

    prices = build_price_state(
        60,
        100.0,
        100.0,
        execution,
    )

    result = evaluate_liquidation(
        state,
        prices,
        config,
        execution,
    )

    assert_inactive_result(
        result,
        state,
        LiquidationStatus.UNPROFITABLE,
    )


def test_profitable_partial_liquidation(
    position,
    position_config,
    execution_config,
):
    prices = build_price_state(
        60,
        2500.0,
        2500.0,
        execution_config,
    )

    result = evaluate_liquidation(
        position,
        prices,
        position_config,
        execution_config,
    )

    assert result.status is LiquidationStatus.EXECUTED
    assert result.executed
    assert result.timestamp == 60
    assert result.health_factor == pytest.approx(20000.0 / 21000.0)
    assert result.repayment == pytest.approx(10500.0)
    assert result.collateral_seized == pytest.approx(4.41)
    assert result.gross_profit == pytest.approx(414.75)
    assert result.net_profit == pytest.approx(399.75)
    assert result.execution_cost == 15.0
    assert result.position_before == position

    updated = result.position_after

    assert updated.outstanding_debt == pytest.approx(10500.0)
    assert updated.collateral_quantity == pytest.approx(5.59)
    assert updated.cumulative_repayment == pytest.approx(10500.0)
    assert updated.cumulative_collateral_seized == pytest.approx(4.41)
    assert updated.cumulative_liquidator_profit == pytest.approx(399.75)
    assert updated.liquidation_count == 1


@pytest.mark.parametrize(
    "close_factor",
    [0.1, 0.25, 0.5, 0.75, 1.0],
)
def test_successful_liquidation_accounting(
    position,
    position_config,
    execution_config,
    close_factor,
):
    config = replace(
        position_config,
        close_factor=close_factor,
    )

    prices = build_price_state(
        60,
        2500.0,
        2500.0,
        execution_config,
    )

    result = evaluate_liquidation(
        position,
        prices,
        config,
        execution_config,
    )

    assert result.executed

    updated = result.position_after

    assert result.repayment == pytest.approx(
        position.outstanding_debt * close_factor,
    )

    assert updated.outstanding_debt + result.repayment == pytest.approx(
        position.outstanding_debt,
    )

    assert updated.collateral_quantity + result.collateral_seized == pytest.approx(
        position.collateral_quantity,
    )

    assert result.net_profit == pytest.approx(
        result.collateral_seized * prices.execution_price
        - result.repayment
        - execution_config.execution_cost,
    )

    assert result.net_profit > 0.0
    assert updated.outstanding_debt >= 0.0
    assert updated.collateral_quantity >= 0.0


def test_full_debt_repayment(
    position,
    position_config,
    execution_config,
):
    config = replace(
        position_config,
        close_factor=1.0,
    )

    prices = build_price_state(
        60,
        2500.0,
        2500.0,
        execution_config,
    )

    result = evaluate_liquidation(
        position,
        prices,
        config,
        execution_config,
    )

    assert result.executed
    assert result.repayment == 21000.0
    assert result.position_after.outstanding_debt == 0.0
    assert result.position_after.is_closed
    assert result.position_after.collateral_quantity == pytest.approx(1.18)


def test_collateral_exhausting_liquidation(
    position_config,
    execution_config,
):
    state = PositionState(
        collateral_quantity=1.0,
        outstanding_debt=10000.0,
    )

    prices = build_price_state(
        60,
        2500.0,
        2500.0,
        execution_config,
    )

    result = evaluate_liquidation(
        state,
        prices,
        position_config,
        execution_config,
    )

    expected_repayment = 2500.0 / 1.05

    assert result.executed
    assert result.repayment == pytest.approx(expected_repayment)
    assert result.collateral_seized == 1.0
    assert result.position_after.collateral_quantity == 0.0
    assert result.position_after.is_collateral_exhausted
    assert result.position_after.outstanding_debt == pytest.approx(
        10000.0 - expected_repayment,
    )


def test_cumulative_liquidation_accounting(
    position_config,
    execution_config,
):
    state = PositionState(
        collateral_quantity=10.0,
        outstanding_debt=21000.0,
        cumulative_repayment=1000.0,
        cumulative_collateral_seized=0.5,
        cumulative_liquidator_profit=100.0,
        liquidation_count=3,
    )

    prices = build_price_state(
        60,
        2500.0,
        2500.0,
        execution_config,
    )

    result = evaluate_liquidation(
        state,
        prices,
        position_config,
        execution_config,
    )

    assert result.executed

    updated = result.position_after

    assert updated.cumulative_repayment == pytest.approx(
        state.cumulative_repayment + result.repayment,
    )

    assert updated.cumulative_collateral_seized == pytest.approx(
        state.cumulative_collateral_seized + result.collateral_seized,
    )

    assert updated.cumulative_liquidator_profit == pytest.approx(
        state.cumulative_liquidator_profit + result.net_profit,
    )

    assert updated.liquidation_count == 4


def test_repeated_liquidations_preserve_accounting(
    position,
    position_config,
    execution_config,
):
    state = position

    total_repayment = 0.0
    total_seized = 0.0
    total_profit = 0.0
    execution_count = 0

    for timestamp, price in enumerate(
        [2500.0, 2300.0, 2100.0, 1900.0, 1700.0],
        start=1,
    ):
        prices = build_price_state(
            timestamp * 60,
            price,
            price,
            execution_config,
        )

        result = evaluate_liquidation(
            state,
            prices,
            position_config,
            execution_config,
        )

        if result.executed:
            total_repayment += result.repayment
            total_seized += result.collateral_seized
            total_profit += result.net_profit
            execution_count += 1

        state = result.position_after

        assert state.outstanding_debt >= 0.0
        assert state.collateral_quantity >= 0.0

    assert execution_count > 0
    assert state.liquidation_count == execution_count

    assert state.outstanding_debt + total_repayment == pytest.approx(
        position.outstanding_debt,
    )

    assert state.collateral_quantity + total_seized == pytest.approx(
        position.collateral_quantity,
    )

    assert state.cumulative_repayment == pytest.approx(total_repayment)
    assert state.cumulative_collateral_seized == pytest.approx(total_seized)
    assert state.cumulative_liquidator_profit == pytest.approx(total_profit)


def test_oracle_price_controls_eligibility(
    position,
    position_config,
    execution_config,
):
    prices = build_price_state(
        60,
        1000.0,
        3000.0,
        execution_config,
    )

    result = evaluate_liquidation(
        position,
        prices,
        position_config,
        execution_config,
    )

    assert_inactive_result(
        result,
        position,
        LiquidationStatus.NOT_ELIGIBLE,
    )


def test_execution_price_controls_profitability(
    position,
    position_config,
    execution_config,
):
    profitable_prices = build_price_state(
        60,
        2500.0,
        2500.0,
        execution_config,
    )

    unprofitable_prices = build_price_state(
        60,
        2000.0,
        2500.0,
        execution_config,
    )

    profitable = evaluate_liquidation(
        position,
        profitable_prices,
        position_config,
        execution_config,
    )

    unprofitable = evaluate_liquidation(
        position,
        unprofitable_prices,
        position_config,
        execution_config,
    )

    assert profitable.health_factor == unprofitable.health_factor
    assert profitable.executed
    assert not unprofitable.executed
    assert unprofitable.status is LiquidationStatus.UNPROFITABLE


def test_liquidation_calculation_overflow(
    position_config,
):
    state = PositionState(
        collateral_quantity=10.0,
        outstanding_debt=100.0,
    )

    execution = ExecutionConfig(
        execution_discount=0.0,
        execution_cost=0.0,
    )

    prices = build_price_state(
        60,
        1e308,
        1.0,
        execution,
    )

    with pytest.raises(
        LiquidationError,
        match="Liquidation calculation exceeds numeric limits",
    ):
        evaluate_liquidation(
            state,
            prices,
            position_config,
            execution,
        )


def test_collateral_seizure_underflow(
    position_config,
):
    state = PositionState(
        collateral_quantity=1e-310,
        outstanding_debt=1e-8,
    )

    config = replace(
        position_config,
        liquidation_threshold=0.1,
        liquidation_bonus=0.0,
        close_factor=1e-308,
    )

    execution = ExecutionConfig(
        execution_discount=0.0,
        execution_cost=0.0,
    )

    prices = build_price_state(
        60,
        1e300,
        1e300,
        execution,
    )

    result = evaluate_liquidation(
        state,
        prices,
        config,
        execution,
    )

    assert_inactive_result(
        result,
        state,
        LiquidationStatus.NO_REPAYMENT_CAPACITY,
    )


def test_debt_transition_below_numeric_resolution(
    position_config,
):
    state = PositionState(
        collateral_quantity=1.0,
        outstanding_debt=1e20,
    )

    execution = ExecutionConfig(
        execution_discount=0.0,
        execution_cost=0.0,
    )

    prices = build_price_state(
        60,
        100.0,
        100.0,
        execution,
    )

    with pytest.raises(
        LiquidationError,
        match="Liquidation state transition below numeric resolution",
    ):
        evaluate_liquidation(
            state,
            prices,
            position_config,
            execution,
        )


def test_collateral_transition_below_numeric_resolution(
    position_config,
):
    state = PositionState(
        collateral_quantity=1e20,
        outstanding_debt=1e20,
    )

    config = replace(
        position_config,
        liquidation_threshold=0.4,
        liquidation_bonus=0.0,
        close_factor=1e-16,
    )

    execution = ExecutionConfig(
        execution_discount=0.0,
        execution_cost=0.0,
    )

    prices = build_price_state(
        60,
        4.0,
        2.0,
        execution,
    )

    with pytest.raises(
        LiquidationError,
        match="Liquidation state transition below numeric resolution",
    ):
        evaluate_liquidation(
            state,
            prices,
            config,
            execution,
        )


def test_cumulative_profit_overflow(
    position_config,
):
    state = PositionState(
        collateral_quantity=1.0,
        outstanding_debt=100.0,
        cumulative_liquidator_profit=1.7e308,
    )

    config = replace(
        position_config,
        close_factor=1.0,
    )

    execution = ExecutionConfig(
        execution_discount=0.0,
        execution_cost=0.0,
    )

    prices = build_price_state(
        60,
        1e308,
        100.0,
        execution,
    )

    with pytest.raises(
        PortfolioError,
        match="Cumulative liquidator profit",
    ):
        evaluate_liquidation(
            state,
            prices,
            config,
            execution,
        )
