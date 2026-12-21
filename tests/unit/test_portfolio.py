import itertools
import math
from dataclasses import replace

import pytest

from risk_engine.models import (
    ExecutionConfig,
    PositionConfig,
    PositionState,
    PriceState,
)
from risk_engine.portfolio import (
    PortfolioError,
    build_price_state,
    collateral_value,
    economic_bad_debt,
    execution_price,
    health_factor,
    initialize_position,
    is_liquidation_eligible,
    liquidation_barrier,
    loan_to_value,
    realized_unrecoverable_debt,
    validate_position,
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
def state() -> PositionState:
    return PositionState(
        collateral_quantity=10.0,
        outstanding_debt=21000.0,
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
    [-1.0, math.nan, math.inf, -math.inf],
)
def test_validate_position_rejects_invalid_values(state, field, value):
    invalid = replace(state, **{field: value})

    with pytest.raises(PortfolioError, match="must be finite and non-negative"):
        validate_position(invalid)


@pytest.mark.parametrize(
    "count",
    [-1, -100, True, False, 1.5, "1", None],
)
def test_validate_position_rejects_invalid_liquidation_count(state, count):
    invalid = replace(state, liquidation_count=count)

    with pytest.raises(
        PortfolioError,
        match="Liquidation count must be a non-negative integer",
    ):
        validate_position(invalid)


@pytest.mark.parametrize(
    "state",
    [
        PositionState(10.0, 21000.0),
        PositionState(0.0, 0.0),
        PositionState(0.0, 1000.0),
        PositionState(10.0, 0.0),
        PositionState(
            collateral_quantity=5.0,
            outstanding_debt=10000.0,
            cumulative_repayment=11000.0,
            cumulative_collateral_seized=5.0,
            cumulative_liquidator_profit=100.0,
            liquidation_count=2,
        ),
    ],
)
def test_validate_position_accepts_valid_states(state):
    assert validate_position(state) is None


def test_initialize_position(position_config):
    result = initialize_position(position_config)

    assert result == PositionState(10.0, 21000.0)
    assert result.cumulative_repayment == 0.0
    assert result.cumulative_collateral_seized == 0.0
    assert result.cumulative_liquidator_profit == 0.0
    assert result.liquidation_count == 0
    assert not result.is_closed
    assert not result.is_collateral_exhausted


@pytest.mark.parametrize(
    ("collateral", "debt"),
    [
        (0.0, 0.0),
        (0.0, 1000.0),
        (10.0, 0.0),
        (1.0, 100.0),
    ],
)
def test_initialize_position_boundary_states(position_config, collateral, debt):
    config = replace(
        position_config,
        collateral_quantity=collateral,
        outstanding_debt=debt,
    )

    result = initialize_position(config)

    assert result.collateral_quantity == collateral
    assert result.outstanding_debt == debt
    assert result.is_closed is (debt == 0.0)
    assert result.is_collateral_exhausted is (collateral == 0.0)


@pytest.mark.parametrize(
    "threshold",
    [0.0, -0.1, 1.01, math.nan, math.inf, -math.inf],
)
def test_initialize_rejects_invalid_threshold(position_config, threshold):
    config = replace(position_config, liquidation_threshold=threshold)

    with pytest.raises(
        PortfolioError,
        match="Liquidation threshold must be within",
    ):
        initialize_position(config)


@pytest.mark.parametrize("threshold", [0.01, 0.5, 0.8, 1.0])
def test_initialize_accepts_valid_threshold(position_config, threshold):
    config = replace(position_config, liquidation_threshold=threshold)

    assert initialize_position(config) == PositionState(10.0, 21000.0)


@pytest.mark.parametrize(
    "bonus",
    [-0.01, math.nan, math.inf, -math.inf],
)
def test_initialize_rejects_invalid_bonus(position_config, bonus):
    config = replace(position_config, liquidation_bonus=bonus)

    with pytest.raises(
        PortfolioError,
        match="Liquidation bonus must be finite and non-negative",
    ):
        initialize_position(config)


@pytest.mark.parametrize("bonus", [0.0, 0.05, 0.1])
def test_initialize_accepts_valid_bonus(position_config, bonus):
    config = replace(position_config, liquidation_bonus=bonus)

    assert initialize_position(config) == PositionState(10.0, 21000.0)


@pytest.mark.parametrize(
    "close_factor",
    [0.0, -0.1, 1.01, math.nan, math.inf, -math.inf],
)
def test_initialize_rejects_invalid_close_factor(position_config, close_factor):
    config = replace(position_config, close_factor=close_factor)

    with pytest.raises(PortfolioError, match="Close factor must be within"):
        initialize_position(config)


@pytest.mark.parametrize("close_factor", [0.01, 0.5, 1.0])
def test_initialize_accepts_valid_close_factor(position_config, close_factor):
    config = replace(position_config, close_factor=close_factor)

    assert initialize_position(config) == PositionState(10.0, 21000.0)


@pytest.mark.parametrize(
    "field",
    ["collateral_quantity", "outstanding_debt"],
)
@pytest.mark.parametrize(
    "value",
    [-1.0, math.nan, math.inf, -math.inf],
)
def test_initialize_rejects_invalid_position_values(position_config, field, value):
    config = replace(position_config, **{field: value})

    with pytest.raises(PortfolioError, match="must be finite and non-negative"):
        initialize_position(config)


@pytest.mark.parametrize(
    ("market_price", "discount", "expected"),
    [
        (3000.0, 0.0, 3000.0),
        (3000.0, 0.01, 2970.0),
        (3000.0, 0.05, 2850.0),
        (100.0, 0.5, 50.0),
        (100.0, 0.99, 1.0),
        (0.001, 0.1, 0.0009),
    ],
)
def test_execution_price(execution_config, market_price, discount, expected):
    config = replace(execution_config, execution_discount=discount)

    assert execution_price(market_price, config) == pytest.approx(expected)


@pytest.mark.parametrize(
    "price",
    [0.0, -1.0, math.nan, math.inf, -math.inf],
)
def test_execution_price_rejects_invalid_market_price(execution_config, price):
    with pytest.raises(PortfolioError, match="Price must be finite"):
        execution_price(price, execution_config)


@pytest.mark.parametrize(
    "discount",
    [-0.01, 1.0, 1.01, math.nan, math.inf, -math.inf],
)
def test_execution_price_rejects_invalid_discount(execution_config, discount):
    config = replace(execution_config, execution_discount=discount)

    with pytest.raises(PortfolioError, match="Execution discount must be within"):
        execution_price(3000.0, config)


@pytest.mark.parametrize(
    "cost",
    [-1.0, math.nan, math.inf, -math.inf],
)
def test_execution_price_rejects_invalid_cost(execution_config, cost):
    config = replace(execution_config, execution_cost=cost)

    with pytest.raises(
        PortfolioError,
        match="Execution cost must be finite and non-negative",
    ):
        execution_price(3000.0, config)


@pytest.mark.parametrize("cost", [0.0, 15.0, 100.0])
def test_execution_cost_does_not_change_execution_price(execution_config, cost):
    config = replace(execution_config, execution_cost=cost)

    assert execution_price(3000.0, config) == pytest.approx(2970.0)


def test_execution_price_rejects_numeric_underflow():
    config = ExecutionConfig(
        execution_discount=0.9,
        execution_cost=0.0,
    )

    with pytest.raises(PortfolioError, match="Price must be finite"):
        execution_price(math.ulp(0.0), config)


@pytest.mark.parametrize("timestamp", [0, 60, 3600, 604800])
def test_build_price_state(execution_config, timestamp):
    result = build_price_state(
        timestamp,
        3000.0,
        2950.0,
        execution_config,
    )

    assert result == PriceState(
        timestamp=timestamp,
        market_price=3000.0,
        oracle_price=2950.0,
        execution_price=2970.0,
    )


@pytest.mark.parametrize(
    "timestamp",
    [-1, True, False, 1.5, "60", None],
)
def test_build_price_state_rejects_invalid_timestamp(execution_config, timestamp):
    with pytest.raises(
        PortfolioError,
        match="Timestamp must be a non-negative integer",
    ):
        build_price_state(timestamp, 3000.0, 2950.0, execution_config)


@pytest.mark.parametrize(
    "price",
    [0.0, -1.0, math.nan, math.inf, -math.inf],
)
def test_build_price_state_rejects_invalid_market_price(execution_config, price):
    with pytest.raises(PortfolioError, match="Price must be finite"):
        build_price_state(60, price, 2950.0, execution_config)


@pytest.mark.parametrize(
    "price",
    [0.0, -1.0, math.nan, math.inf, -math.inf],
)
def test_build_price_state_rejects_invalid_oracle_price(execution_config, price):
    with pytest.raises(PortfolioError, match="Price must be finite"):
        build_price_state(60, 3000.0, price, execution_config)


def test_build_price_state_rejects_invalid_execution_config(execution_config):
    config = replace(execution_config, execution_discount=1.0)

    with pytest.raises(PortfolioError, match="Execution discount must be within"):
        build_price_state(60, 3000.0, 2950.0, config)


@pytest.mark.parametrize(
    ("quantity", "price", "expected"),
    [
        (10.0, 3000.0, 30000.0),
        (5.0, 2000.0, 10000.0),
        (0.0, 3000.0, 0.0),
        (0.5, 3000.0, 1500.0),
        (1.0, 0.001, 0.001),
    ],
)
def test_collateral_value(quantity, price, expected):
    state = PositionState(quantity, 1000.0)

    assert collateral_value(state, price) == pytest.approx(expected)


@pytest.mark.parametrize(
    "price",
    [0.0, -1.0, math.nan, math.inf, -math.inf],
)
def test_collateral_value_rejects_invalid_price(state, price):
    with pytest.raises(PortfolioError, match="Price must be finite"):
        collateral_value(state, price)


def test_collateral_value_rejects_invalid_position():
    state = PositionState(-1.0, 1000.0)

    with pytest.raises(PortfolioError, match="Collateral quantity must be finite"):
        collateral_value(state, 3000.0)


def test_collateral_value_rejects_numeric_overflow():
    state = PositionState(1e308, 1000.0)

    with pytest.raises(PortfolioError, match="Collateral value exceeds numeric limits"):
        collateral_value(state, 1e308)


@pytest.mark.parametrize(
    ("price", "threshold", "expected"),
    [
        (3000.0, 0.8, 24000.0 / 21000.0),
        (2625.0, 0.8, 1.0),
        (2000.0, 0.8, 16000.0 / 21000.0),
        (3000.0, 1.0, 30000.0 / 21000.0),
        (3000.0, 0.5, 15000.0 / 21000.0),
    ],
)
def test_health_factor(state, price, threshold, expected):
    assert health_factor(state, price, threshold) == pytest.approx(expected)


@pytest.mark.parametrize("quantity", [0.0, 10.0])
def test_health_factor_closed_position(quantity):
    state = PositionState(quantity, 0.0)

    assert health_factor(state, 3000.0, 0.8) == math.inf


def test_health_factor_exhausted_collateral():
    state = PositionState(0.0, 1000.0)

    assert health_factor(state, 3000.0, 0.8) == 0.0


@pytest.mark.parametrize(
    "price",
    [0.0, -1.0, math.nan, math.inf, -math.inf],
)
def test_health_factor_rejects_invalid_price(state, price):
    with pytest.raises(PortfolioError, match="Price must be finite"):
        health_factor(state, price, 0.8)


@pytest.mark.parametrize(
    "threshold",
    [0.0, -0.1, 1.01, math.nan, math.inf, -math.inf],
)
def test_health_factor_rejects_invalid_threshold(state, threshold):
    with pytest.raises(PortfolioError, match="Liquidation threshold must be within"):
        health_factor(state, 3000.0, threshold)


def test_health_factor_rejects_invalid_position():
    state = PositionState(10.0, -1.0)

    with pytest.raises(PortfolioError, match="Outstanding debt must be finite"):
        health_factor(state, 3000.0, 0.8)


def test_health_factor_rejects_numeric_overflow():
    state = PositionState(1e308, 1e-308)

    with pytest.raises(PortfolioError, match="Health factor exceeds numeric limits"):
        health_factor(state, 1.0, 1.0)


@pytest.mark.parametrize(
    ("price", "expected"),
    [
        (3000.0, 0.7),
        (2100.0, 1.0),
        (2000.0, 1.05),
        (4200.0, 0.5),
    ],
)
def test_loan_to_value(state, price, expected):
    assert loan_to_value(state, price) == pytest.approx(expected)


@pytest.mark.parametrize("quantity", [0.0, 10.0])
def test_loan_to_value_closed_position(quantity):
    state = PositionState(quantity, 0.0)

    assert loan_to_value(state, 3000.0) == 0.0


def test_loan_to_value_exhausted_collateral():
    state = PositionState(0.0, 1000.0)

    assert loan_to_value(state, 3000.0) == math.inf


def test_loan_to_value_rejects_collateral_underflow():
    state = PositionState(math.ulp(0.0), 1.0)

    with pytest.raises(PortfolioError, match="Collateral valuation underflow"):
        loan_to_value(state, 0.1)


def test_loan_to_value_rejects_numeric_overflow():
    state = PositionState(1e-308, 1e308)

    with pytest.raises(PortfolioError, match="Loan-to-value ratio exceeds numeric limits"):
        loan_to_value(state, 1.0)


@pytest.mark.parametrize(
    "price",
    [0.0, -1.0, math.nan, math.inf, -math.inf],
)
def test_loan_to_value_rejects_invalid_price(state, price):
    with pytest.raises(PortfolioError, match="Price must be finite"):
        loan_to_value(state, price)


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [
        (0.8, 2625.0),
        (1.0, 2100.0),
        (0.5, 4200.0),
        (0.1, 21000.0),
    ],
)
def test_liquidation_barrier(state, threshold, expected):
    assert liquidation_barrier(state, threshold) == pytest.approx(expected)


@pytest.mark.parametrize("quantity", [0.0, 10.0])
def test_liquidation_barrier_closed_position(quantity):
    state = PositionState(quantity, 0.0)

    assert liquidation_barrier(state, 0.8) == 0.0


def test_liquidation_barrier_exhausted_collateral():
    state = PositionState(0.0, 1000.0)

    assert liquidation_barrier(state, 0.8) == math.inf


def test_liquidation_barrier_rejects_denominator_underflow():
    state = PositionState(math.ulp(0.0), 1.0)

    with pytest.raises(
        PortfolioError,
        match="Liquidation barrier denominator underflow",
    ):
        liquidation_barrier(state, 0.1)


def test_liquidation_barrier_rejects_numeric_overflow():
    state = PositionState(1e-308, 1e308)

    with pytest.raises(PortfolioError, match="Liquidation barrier exceeds numeric limits"):
        liquidation_barrier(state, 1.0)


@pytest.mark.parametrize(
    "threshold",
    [0.0, -0.1, 1.01, math.nan, math.inf, -math.inf],
)
def test_liquidation_barrier_rejects_invalid_threshold(state, threshold):
    with pytest.raises(PortfolioError, match="Liquidation threshold must be within"):
        liquidation_barrier(state, threshold)


@pytest.mark.parametrize(
    ("price", "expected"),
    [
        (3000.0, False),
        (2626.0, False),
        (2625.0, False),
        (2624.0, True),
        (2000.0, True),
        (1000.0, True),
    ],
)
def test_liquidation_eligibility(state, price, expected):
    assert is_liquidation_eligible(state, price, 0.8) is expected


@pytest.mark.parametrize("quantity", [0.0, 10.0])
def test_closed_position_is_not_liquidation_eligible(quantity):
    state = PositionState(quantity, 0.0)

    assert not is_liquidation_eligible(state, 3000.0, 0.8)


def test_exhausted_collateral_is_liquidation_eligible():
    state = PositionState(0.0, 1000.0)

    assert is_liquidation_eligible(state, 3000.0, 0.8)


@pytest.mark.parametrize(
    ("price", "expected"),
    [
        (3000.0, 0.0),
        (2100.0, 0.0),
        (2000.0, 1000.0),
        (1500.0, 6000.0),
        (1000.0, 11000.0),
        (100.0, 20000.0),
    ],
)
def test_economic_bad_debt(state, price, expected):
    assert economic_bad_debt(state, price) == pytest.approx(expected)


@pytest.mark.parametrize("quantity", [0.0, 10.0])
def test_economic_bad_debt_closed_position(quantity):
    state = PositionState(quantity, 0.0)

    assert economic_bad_debt(state, 3000.0) == 0.0


def test_economic_bad_debt_exhausted_collateral():
    state = PositionState(0.0, 21000.0)

    assert economic_bad_debt(state, 3000.0) == 21000.0


@pytest.mark.parametrize(
    "price",
    [0.0, -1.0, math.nan, math.inf, -math.inf],
)
def test_economic_bad_debt_rejects_invalid_price(state, price):
    with pytest.raises(PortfolioError, match="Price must be finite"):
        economic_bad_debt(state, price)


@pytest.mark.parametrize(
    ("quantity", "debt", "expected"),
    [
        (10.0, 21000.0, 0.0),
        (1.0, 10000.0, 0.0),
        (0.0, 21000.0, 21000.0),
        (0.0, 1000.0, 1000.0),
        (0.0, 0.0, 0.0),
        (10.0, 0.0, 0.0),
    ],
)
def test_realized_unrecoverable_debt(quantity, debt, expected):
    state = PositionState(quantity, debt)

    assert realized_unrecoverable_debt(state) == expected


def test_realized_unrecoverable_debt_rejects_invalid_position():
    state = PositionState(0.0, -1.0)

    with pytest.raises(PortfolioError, match="Outstanding debt must be finite"):
        realized_unrecoverable_debt(state)


@pytest.mark.parametrize("price", [1000.0, 2000.0, 2625.0, 3000.0, 5000.0])
@pytest.mark.parametrize("threshold", [0.5, 0.8, 1.0])
def test_health_factor_loan_to_value_consistency(state, price, threshold):
    factor = health_factor(state, price, threshold)
    ratio = loan_to_value(state, price)

    assert factor * ratio == pytest.approx(threshold)


@pytest.mark.parametrize("threshold", [0.5, 0.8, 1.0])
def test_liquidation_barrier_health_factor_consistency(state, threshold):
    barrier = liquidation_barrier(state, threshold)

    assert health_factor(state, barrier, threshold) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "price",
    [1000.0, 2000.0, 2625.0, 3000.0, 5000.0],
)
def test_health_factor_barrier_consistency(state, price):
    barrier = liquidation_barrier(state, 0.8)

    assert health_factor(state, price, 0.8) == pytest.approx(price / barrier)


def test_health_factor_increases_with_oracle_price(state):
    prices = (1000.0, 2000.0, 3000.0, 4000.0)
    factors = [health_factor(state, price, 0.8) for price in prices]

    assert all(left < right for left, right in itertools.pairwise(factors))


def test_loan_to_value_decreases_with_oracle_price(state):
    prices = (1000.0, 2000.0, 3000.0, 4000.0)
    ratios = [loan_to_value(state, price) for price in prices]

    assert all(left > right for left, right in itertools.pairwise(ratios))


def test_economic_bad_debt_decreases_with_execution_price(state):
    prices = (1000.0, 1500.0, 2000.0, 3000.0)
    debts = [economic_bad_debt(state, price) for price in prices]

    assert all(left >= right for left, right in itertools.pairwise(debts))


@pytest.mark.parametrize(
    "price",
    [0.001, 100.0, 1000.0, 2000.0, 3000.0, 10000.0],
)
def test_economic_bad_debt_is_bounded_by_outstanding_debt(state, price):
    bad_debt = economic_bad_debt(state, price)

    assert 0.0 <= bad_debt <= state.outstanding_debt


def test_execution_discount_increases_economic_bad_debt(state):
    market_price = 2100.0

    undiscounted = execution_price(
        market_price,
        ExecutionConfig(0.0, 0.0),
    )

    discounted = execution_price(
        market_price,
        ExecutionConfig(0.05, 0.0),
    )

    assert economic_bad_debt(state, undiscounted) == 0.0
    assert economic_bad_debt(state, discounted) == pytest.approx(1050.0)


def test_oracle_and_execution_price_are_independent(state, execution_config):
    prices = build_price_state(
        60,
        2000.0,
        3000.0,
        execution_config,
    )

    assert not is_liquidation_eligible(state, prices.oracle_price, 0.8)
    assert economic_bad_debt(state, prices.execution_price) == pytest.approx(1200.0)


def test_portfolio_calculations_do_not_mutate_position(state):
    original = replace(state)

    validate_position(state)
    collateral_value(state, 3000.0)
    health_factor(state, 3000.0, 0.8)
    loan_to_value(state, 3000.0)
    liquidation_barrier(state, 0.8)
    is_liquidation_eligible(state, 3000.0, 0.8)
    economic_bad_debt(state, 2000.0)
    realized_unrecoverable_debt(state)

    assert state == original
