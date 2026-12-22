import math
from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from risk_engine.analytical import (
    barrier_hitting_probability,
    brownian_bridge_crossing_probability,
)
from risk_engine.liquidation import (
    evaluate_liquidation,
    repayment_capacity,
)
from risk_engine.models import (
    ExecutionConfig,
    PositionConfig,
    PositionState,
    PriceState,
)
from risk_engine.risk_metrics import (
    expected_shortfall,
    mean_confidence_interval,
    paired_mean_confidence_interval,
    probability_confidence_interval,
    value_at_risk,
)

pytestmark = pytest.mark.property

positive_values = st.floats(
    min_value=1.0,
    max_value=1_000_000.0,
    allow_nan=False,
    allow_infinity=False,
)

loss_values = st.floats(
    min_value=0.0,
    max_value=1_000_000.0,
    allow_nan=False,
    allow_infinity=False,
)

loss_samples = st.lists(
    loss_values,
    min_size=2,
    max_size=100,
)

confidence_levels = st.sampled_from([0.5, 0.75, 0.9, 0.95, 0.975, 0.99, 0.999])


@st.composite
def liquidation_scenarios(draw):
    collateral = draw(st.floats(min_value=0.1, max_value=1000.0))
    debt = draw(positive_values)
    oracle_price = draw(st.floats(min_value=10.0, max_value=100_000.0))
    market_price = draw(st.floats(min_value=10.0, max_value=100_000.0))
    threshold = draw(st.floats(min_value=0.1, max_value=1.0))
    bonus = draw(st.floats(min_value=0.0, max_value=0.2))
    close_factor = draw(st.floats(min_value=0.1, max_value=1.0))
    discount = draw(st.floats(min_value=0.0, max_value=0.2))
    cost = draw(st.floats(min_value=0.0, max_value=100.0))

    state = PositionState(
        collateral_quantity=collateral,
        outstanding_debt=debt,
    )

    position_config = PositionConfig(
        collateral_quantity=collateral,
        outstanding_debt=debt,
        liquidation_threshold=threshold,
        liquidation_bonus=bonus,
        close_factor=close_factor,
    )

    execution_config = ExecutionConfig(
        execution_discount=discount,
        execution_cost=cost,
    )

    prices = PriceState(
        timestamp=60,
        market_price=market_price,
        oracle_price=oracle_price,
        execution_price=market_price * (1.0 - discount),
    )

    return state, prices, position_config, execution_config


@settings(max_examples=300, deadline=None)
@given(liquidation_scenarios())
def test_repayment_capacity_is_bounded(scenario):
    state, prices, position_config, _ = scenario

    repayment = repayment_capacity(
        state,
        prices.oracle_price,
        position_config,
    )

    assert repayment >= 0.0
    assert repayment <= state.outstanding_debt
    assert repayment <= (state.outstanding_debt * position_config.close_factor)
    assert repayment <= (
        state.collateral_quantity * prices.oracle_price / (1.0 + position_config.liquidation_bonus)
    )


@settings(max_examples=300, deadline=None)
@given(liquidation_scenarios())
def test_liquidation_preserves_debt_conservation(scenario):
    state, prices, position_config, execution_config = scenario

    result = evaluate_liquidation(
        state,
        prices,
        position_config,
        execution_config,
    )

    assert result.position_after.outstanding_debt >= 0.0

    assert (result.position_after.outstanding_debt + result.repayment) == pytest.approx(
        state.outstanding_debt
    )


@settings(max_examples=300, deadline=None)
@given(liquidation_scenarios())
def test_liquidation_preserves_collateral_conservation(scenario):
    state, prices, position_config, execution_config = scenario

    result = evaluate_liquidation(
        state,
        prices,
        position_config,
        execution_config,
    )

    assert result.position_after.collateral_quantity >= 0.0

    assert (result.position_after.collateral_quantity + result.collateral_seized) == pytest.approx(
        state.collateral_quantity
    )


@settings(max_examples=300, deadline=None)
@given(liquidation_scenarios())
def test_executed_liquidations_are_profitable(scenario):
    state, prices, position_config, execution_config = scenario

    result = evaluate_liquidation(
        state,
        prices,
        position_config,
        execution_config,
    )

    if result.executed:
        assert result.net_profit > 0.0
        assert result.repayment > 0.0
        assert result.collateral_seized > 0.0
        assert result.health_factor < 1.0

        assert result.net_profit == pytest.approx(
            result.collateral_seized * prices.execution_price
            - result.repayment
            - execution_config.execution_cost
        )

        assert result.position_after.liquidation_count == (state.liquidation_count + 1)


@settings(max_examples=300, deadline=None)
@given(liquidation_scenarios())
def test_inactive_liquidations_preserve_state(scenario):
    state, prices, position_config, execution_config = scenario

    result = evaluate_liquidation(
        state,
        prices,
        position_config,
        execution_config,
    )

    if not result.executed:
        assert result.position_after == state
        assert result.repayment == 0.0
        assert result.collateral_seized == 0.0
        assert result.net_profit == 0.0


@settings(max_examples=300, deadline=None)
@given(liquidation_scenarios())
def test_closed_positions_cannot_be_liquidated(scenario):
    state, prices, position_config, execution_config = scenario

    closed_state = replace(
        state,
        outstanding_debt=0.0,
    )

    result = evaluate_liquidation(
        closed_state,
        prices,
        position_config,
        execution_config,
    )

    assert not result.executed
    assert result.position_after == closed_state


@settings(max_examples=300, deadline=None)
@given(loss_samples, confidence_levels)
def test_tail_risk_is_bounded(losses, confidence):
    var = value_at_risk(losses, confidence)
    es = expected_shortfall(losses, confidence)

    assert min(losses) <= var <= max(losses)
    assert es >= var - 1e-8
    assert es <= max(losses) + 1e-8


@settings(max_examples=300, deadline=None)
@given(loss_samples)
def test_tail_risk_is_monotonic_in_confidence(losses):
    lower_var = value_at_risk(losses, 0.95)
    upper_var = value_at_risk(losses, 0.99)

    lower_es = expected_shortfall(losses, 0.95)
    upper_es = expected_shortfall(losses, 0.99)

    assert upper_var >= lower_var
    assert upper_es >= lower_es - 1e-8


@settings(max_examples=300, deadline=None)
@given(loss_samples, confidence_levels, positive_values)
def test_tail_risk_positive_homogeneity(
    losses,
    confidence,
    scale,
):
    scaled = [loss * scale for loss in losses]

    assert value_at_risk(
        scaled,
        confidence,
    ) == pytest.approx(value_at_risk(losses, confidence) * scale)

    assert expected_shortfall(
        scaled,
        confidence,
    ) == pytest.approx(expected_shortfall(losses, confidence) * scale)


@settings(max_examples=300, deadline=None)
@given(loss_samples, confidence_levels)
def test_tail_risk_is_permutation_invariant(losses, confidence):
    reversed_losses = list(reversed(losses))

    assert value_at_risk(
        losses,
        confidence,
    ) == value_at_risk(
        reversed_losses,
        confidence,
    )

    assert expected_shortfall(
        losses,
        confidence,
    ) == pytest.approx(expected_shortfall(reversed_losses, confidence))


@settings(max_examples=300, deadline=None)
@given(loss_samples, confidence_levels)
def test_nonnegative_mean_confidence_interval(losses, confidence):
    interval = mean_confidence_interval(
        losses,
        confidence,
        nonnegative=True,
    )

    assert interval.lower >= 0.0
    assert interval.lower <= interval.estimate
    assert interval.estimate <= interval.upper
    assert interval.sample_size == len(losses)


@settings(max_examples=300, deadline=None)
@given(loss_samples, confidence_levels)
def test_identical_paired_samples_have_zero_difference(
    losses,
    confidence,
):
    interval = paired_mean_confidence_interval(
        losses,
        losses,
        confidence,
    )

    assert interval.estimate == 0.0
    assert interval.lower == 0.0
    assert interval.upper == 0.0


@settings(max_examples=300, deadline=None)
@given(
    st.integers(min_value=1, max_value=100_000),
    st.data(),
    confidence_levels,
)
def test_probability_confidence_interval_is_bounded(
    sample_size,
    data,
    confidence,
):
    successes = data.draw(st.integers(min_value=0, max_value=sample_size))

    interval = probability_confidence_interval(
        successes,
        sample_size,
        confidence,
    )

    assert interval.lower >= 0.0
    assert interval.lower <= interval.estimate
    assert interval.estimate <= interval.upper
    assert interval.upper <= 1.0

    assert interval.estimate == successes / sample_size


@settings(max_examples=300, deadline=None)
@given(
    positive_values,
    positive_values,
    st.floats(min_value=-0.5, max_value=0.5),
    st.floats(min_value=0.05, max_value=2.0),
    st.floats(min_value=0.001, max_value=5.0),
)
def test_analytical_probability_is_bounded(
    initial,
    barrier,
    drift,
    volatility,
    horizon,
):
    probability = barrier_hitting_probability(
        initial,
        barrier,
        drift,
        volatility,
        horizon,
    )

    assert math.isfinite(probability)
    assert 0.0 <= probability <= 1.0


@settings(max_examples=300, deadline=None)
@given(
    positive_values,
    positive_values,
    st.floats(min_value=-0.5, max_value=0.5),
    st.floats(min_value=0.05, max_value=2.0),
    st.floats(min_value=0.001, max_value=2.0),
)
def test_barrier_probability_is_monotonic_in_horizon(
    initial,
    barrier,
    drift,
    volatility,
    horizon,
):
    shorter = barrier_hitting_probability(
        initial,
        barrier,
        drift,
        volatility,
        horizon,
    )

    longer = barrier_hitting_probability(
        initial,
        barrier,
        drift,
        volatility,
        horizon * 2.0,
    )

    assert longer >= shorter - 1e-12


@settings(max_examples=300, deadline=None)
@given(
    positive_values,
    positive_values,
    positive_values,
    st.floats(min_value=0.05, max_value=2.0),
    st.floats(min_value=0.001, max_value=1.0),
)
def test_brownian_bridge_probability_is_bounded(
    start,
    end,
    barrier,
    volatility,
    time_step,
):
    probability = brownian_bridge_crossing_probability(
        start,
        end,
        barrier,
        volatility,
        time_step,
    )

    assert math.isfinite(probability)
    assert 0.0 <= probability <= 1.0

    if start <= barrier or end <= barrier:
        assert probability == 1.0


@settings(max_examples=300, deadline=None)
@given(
    positive_values,
    positive_values,
    positive_values,
    st.floats(min_value=0.05, max_value=2.0),
    st.floats(min_value=0.001, max_value=1.0),
)
def test_brownian_bridge_is_endpoint_symmetric(
    start,
    end,
    barrier,
    volatility,
    time_step,
):
    forward = brownian_bridge_crossing_probability(
        start,
        end,
        barrier,
        volatility,
        time_step,
    )

    backward = brownian_bridge_crossing_probability(
        end,
        start,
        barrier,
        volatility,
        time_step,
    )

    assert forward == pytest.approx(backward, abs=1e-12)
