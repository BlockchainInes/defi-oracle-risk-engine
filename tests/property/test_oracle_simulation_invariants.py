from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from risk_engine.market import (
    simulate_market_paths,
    simulate_price_path,
    time_grid,
)
from risk_engine.models import (
    MarketConfig,
    MarketModel,
    OracleConfig,
    OracleTrigger,
    SimulationConfig,
)
from risk_engine.oracle import (
    advance_oracle,
    initialize_oracle,
    oracle_staleness,
    relative_deviation,
)

pytestmark = pytest.mark.property

PRICES = st.floats(
    min_value=1.0,
    max_value=1_000_000.0,
    allow_nan=False,
    allow_infinity=False,
)

SEEDS = st.integers(min_value=0, max_value=2**32 - 1)

VOLATILITIES = st.floats(
    min_value=0.0,
    max_value=2.0,
    allow_nan=False,
    allow_infinity=False,
)

DRIFTS = st.floats(
    min_value=-1.0,
    max_value=1.0,
    allow_nan=False,
    allow_infinity=False,
)


@st.composite
def market_configs(draw):
    return MarketConfig(
        model=draw(st.sampled_from(tuple(MarketModel))),
        initial_price=draw(PRICES),
        annual_drift=draw(DRIFTS),
        annual_volatility=draw(VOLATILITIES),
        jump_intensity=draw(
            st.floats(
                min_value=0.0,
                max_value=50.0,
                allow_nan=False,
                allow_infinity=False,
            )
        ),
        jump_mean=draw(
            st.floats(
                min_value=-0.5,
                max_value=0.5,
                allow_nan=False,
                allow_infinity=False,
            )
        ),
        jump_volatility=draw(VOLATILITIES),
    )


@st.composite
def simulation_configs(draw):
    time_step = draw(st.sampled_from([60, 300, 900, 1800, 3600]))
    step_count = draw(st.integers(min_value=1, max_value=48))

    return SimulationConfig(
        horizon_seconds=time_step * step_count,
        time_step_seconds=time_step,
        path_count=draw(st.integers(min_value=2, max_value=8)),
        seed=draw(SEEDS),
    )


@settings(max_examples=150, deadline=None)
@given(
    price=PRICES,
    timestamp=st.integers(min_value=0, max_value=100_000),
    elapsed=st.integers(min_value=0, max_value=100_000),
)
def test_oracle_staleness_matches_elapsed_time(
    price,
    timestamp,
    elapsed,
):
    state = initialize_oracle(price, timestamp)

    assert oracle_staleness(state, timestamp + elapsed) == elapsed


@settings(max_examples=150, deadline=None)
@given(price=PRICES)
def test_initial_oracle_state_preserves_price(price):
    state = initialize_oracle(price)

    assert state.published_price == price
    assert state.publication_timestamp == 0
    assert state.pending_publication is None


@settings(max_examples=150, deadline=None)
@given(
    price=PRICES,
    delay=st.integers(min_value=1, max_value=3600),
)
def test_oracle_publication_cannot_precede_scheduled_time(
    price,
    delay,
):
    config = OracleConfig(
        heartbeat_seconds=60,
        deviation_threshold=0.1,
        publication_delay_seconds=delay,
    )

    state = initialize_oracle(price)

    state, publications = advance_oracle(
        config,
        state,
        price * 2.0,
        1,
    )

    assert not publications
    assert state.pending_publication is not None

    scheduled = state.pending_publication.publication_timestamp

    state, publications = advance_oracle(
        config,
        state,
        price * 3.0,
        scheduled - 1,
    )

    assert not publications
    assert state.published_price == price
    assert state.publication_timestamp == 0


@settings(max_examples=150, deadline=None)
@given(
    price=PRICES,
    delay=st.integers(min_value=1, max_value=3600),
    overshoot=st.integers(min_value=0, max_value=3600),
)
def test_delayed_publication_preserves_trigger_snapshot(
    price,
    delay,
    overshoot,
):
    config = OracleConfig(
        heartbeat_seconds=10_000,
        deviation_threshold=0.1,
        publication_delay_seconds=delay,
    )

    trigger_price = price * 2.0
    state = initialize_oracle(price)

    state, publications = advance_oracle(
        config,
        state,
        trigger_price,
        1,
    )

    assert not publications

    publication_time = 1 + delay + overshoot

    state, publications = advance_oracle(
        config,
        state,
        price * 3.0,
        publication_time,
    )

    assert len(publications) == 1

    publication = publications[0]

    assert publication.price == trigger_price
    assert publication.trigger_timestamp == 1
    assert publication.timestamp == publication_time
    assert publication.trigger is OracleTrigger.DEVIATION
    assert state.published_price == trigger_price
    assert state.publication_timestamp == publication_time
    assert oracle_staleness(state, publication_time) == 0


@settings(max_examples=150, deadline=None)
@given(
    price=PRICES,
    delay=st.integers(min_value=2, max_value=3600),
)
def test_pending_publication_cannot_be_replaced(
    price,
    delay,
):
    config = OracleConfig(
        heartbeat_seconds=1,
        deviation_threshold=0.1,
        publication_delay_seconds=delay,
    )

    state = initialize_oracle(price)

    state, publications = advance_oracle(
        config,
        state,
        price * 2.0,
        1,
    )

    assert not publications

    pending = state.pending_publication

    assert pending is not None

    updated_state, publications = advance_oracle(
        config,
        state,
        price * 4.0,
        2,
    )

    assert not publications
    assert updated_state.pending_publication == pending
    assert updated_state.published_price == price


@settings(max_examples=150, deadline=None)
@given(
    price=PRICES,
    timestamp=st.integers(min_value=1, max_value=3600),
)
def test_zero_delay_publication_is_immediate(
    price,
    timestamp,
):
    config = OracleConfig(
        heartbeat_seconds=10_000,
        deviation_threshold=0.1,
        publication_delay_seconds=0,
    )

    state = initialize_oracle(price)
    market_price = price * 2.0

    state, publications = advance_oracle(
        config,
        state,
        market_price,
        timestamp,
    )

    assert len(publications) == 1
    assert publications[0].timestamp == timestamp
    assert publications[0].trigger_timestamp == timestamp
    assert publications[0].price == market_price
    assert state.published_price == market_price
    assert state.pending_publication is None
    assert oracle_staleness(state, timestamp) == 0


@settings(max_examples=150, deadline=None)
@given(
    price=PRICES,
    heartbeat=st.integers(min_value=1, max_value=3600),
)
def test_heartbeat_publication_respects_threshold(
    price,
    heartbeat,
):
    config = OracleConfig(
        heartbeat_seconds=heartbeat,
        deviation_threshold=0.1,
        publication_delay_seconds=0,
    )

    state = initialize_oracle(price)

    state, publications = advance_oracle(
        config,
        state,
        price,
        heartbeat - 1,
    )

    assert not publications

    state, publications = advance_oracle(
        config,
        state,
        price,
        heartbeat,
    )

    assert len(publications) == 1
    assert publications[0].trigger is OracleTrigger.HEARTBEAT
    assert state.publication_timestamp == heartbeat


@settings(max_examples=150, deadline=None)
@given(
    market_price=PRICES,
    oracle_price=PRICES,
    scale=st.floats(
        min_value=0.1,
        max_value=100.0,
        allow_nan=False,
        allow_infinity=False,
    ),
)
def test_relative_deviation_is_scale_invariant(
    market_price,
    oracle_price,
    scale,
):
    original = relative_deviation(
        market_price,
        oracle_price,
    )

    scaled = relative_deviation(
        market_price * scale,
        oracle_price * scale,
    )

    assert original >= 0.0
    assert scaled == pytest.approx(
        original,
        rel=1e-10,
        abs=1e-12,
    )


@settings(max_examples=150, deadline=None)
@given(
    initial_price=PRICES,
    heartbeat=st.integers(min_value=1, max_value=300),
    delay=st.integers(min_value=0, max_value=300),
    market_prices=st.lists(
        PRICES,
        min_size=2,
        max_size=30,
    ),
)
def test_oracle_state_preserves_temporal_consistency(
    initial_price,
    heartbeat,
    delay,
    market_prices,
):
    config = OracleConfig(
        heartbeat_seconds=heartbeat,
        deviation_threshold=0.05,
        publication_delay_seconds=delay,
    )

    state = initialize_oracle(initial_price)

    for index, market_price in enumerate(
        market_prices,
        start=1,
    ):
        timestamp = index * 60
        previous_timestamp = state.publication_timestamp

        state, publications = advance_oracle(
            config,
            state,
            market_price,
            timestamp,
        )

        assert previous_timestamp <= state.publication_timestamp
        assert state.publication_timestamp <= timestamp
        assert state.published_price > 0.0
        assert np.isfinite(state.published_price)

        assert (
            oracle_staleness(
                state,
                timestamp,
            )
            == timestamp - state.publication_timestamp
        )

        for publication in publications:
            assert publication.timestamp == timestamp
            assert publication.timestamp >= publication.trigger_timestamp
            assert publication.timestamp - publication.trigger_timestamp >= delay
            assert publication.price > 0.0

        pending = state.pending_publication

        if pending is not None:
            assert pending.trigger_timestamp <= timestamp
            assert pending.publication_timestamp > timestamp
            assert pending.publication_timestamp == pending.trigger_timestamp + delay


@settings(max_examples=150, deadline=None)
@given(
    market=market_configs(),
    simulation=simulation_configs(),
)
def test_market_prices_are_finite_and_positive(
    market,
    simulation,
):
    prices = simulate_price_path(
        market,
        simulation,
        0,
    )

    expected_length = simulation.horizon_seconds // simulation.time_step_seconds + 1

    assert prices.shape == (expected_length,)
    assert prices[0] == market.initial_price
    assert np.all(np.isfinite(prices))
    assert np.all(prices > 0.0)


@settings(max_examples=150, deadline=None)
@given(
    market=market_configs(),
    simulation=simulation_configs(),
)
def test_market_path_reproducibility(
    market,
    simulation,
):
    first = simulate_price_path(
        market,
        simulation,
        0,
    )

    second = simulate_price_path(
        market,
        simulation,
        0,
    )

    np.testing.assert_array_equal(first, second)


@settings(max_examples=150, deadline=None)
@given(
    market=market_configs(),
    simulation=simulation_configs(),
)
def test_batch_simulation_matches_individual_paths(
    market,
    simulation,
):
    batch = simulate_market_paths(
        market,
        simulation,
    )

    expected_steps = simulation.horizon_seconds // simulation.time_step_seconds + 1

    assert batch.shape == (
        simulation.path_count,
        expected_steps,
    )

    for path_id in range(simulation.path_count):
        individual = simulate_price_path(
            market,
            simulation,
            path_id,
        )

        np.testing.assert_array_equal(
            batch[path_id],
            individual,
        )


@settings(max_examples=150, deadline=None)
@given(simulation=simulation_configs())
def test_time_grid_preserves_boundaries_and_intervals(
    simulation,
):
    timestamps = time_grid(simulation)

    assert timestamps[0] == 0
    assert timestamps[-1] == simulation.horizon_seconds

    assert len(timestamps) == (simulation.horizon_seconds // simulation.time_step_seconds + 1)

    assert np.all(np.diff(timestamps) == simulation.time_step_seconds)


@settings(max_examples=150, deadline=None)
@given(
    market=market_configs(),
    simulation=simulation_configs(),
)
def test_zero_intensity_jump_diffusion_matches_gbm(
    market,
    simulation,
):
    gbm = replace(
        market,
        model=MarketModel.GBM,
    )

    jump_diffusion = replace(
        market,
        model=MarketModel.JUMP_DIFFUSION,
        jump_intensity=0.0,
    )

    gbm_prices = simulate_price_path(
        gbm,
        simulation,
        0,
    )

    jump_prices = simulate_price_path(
        jump_diffusion,
        simulation,
        0,
    )

    np.testing.assert_array_equal(
        gbm_prices,
        jump_prices,
    )


@settings(max_examples=150, deadline=None)
@given(
    market=market_configs(),
    simulation=simulation_configs(),
)
def test_zero_drift_zero_volatility_preserves_market_price(
    market,
    simulation,
):
    deterministic_market = replace(
        market,
        annual_drift=0.0,
        annual_volatility=0.0,
        jump_intensity=0.0,
    )

    prices = simulate_price_path(
        deterministic_market,
        simulation,
        0,
    )

    np.testing.assert_allclose(
        prices,
        deterministic_market.initial_price,
        rtol=1e-12,
        atol=0.0,
    )


@settings(max_examples=150, deadline=None)
@given(
    market=market_configs(),
    simulation=simulation_configs(),
)
def test_market_path_is_independent_of_total_path_count(
    market,
    simulation,
):
    expanded_simulation = replace(
        simulation,
        path_count=simulation.path_count + 5,
    )

    original = simulate_price_path(
        market,
        simulation,
        1,
    )

    expanded = simulate_price_path(
        market,
        expanded_simulation,
        1,
    )

    np.testing.assert_array_equal(
        original,
        expanded,
    )
