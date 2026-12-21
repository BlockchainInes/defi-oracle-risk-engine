import math
from dataclasses import replace

import numpy as np
import pytest

from risk_engine.models import (
    EngineConfig,
    ExecutionConfig,
    MarketConfig,
    MarketModel,
    OracleConfig,
    PositionConfig,
    RiskConfig,
    SimulationConfig,
)
from risk_engine.simulation import (
    SimulationError,
    run_simulation,
    simulate_path,
    simulate_paths,
)


@pytest.fixture
def config() -> EngineConfig:
    return EngineConfig(
        market=MarketConfig(
            model=MarketModel.GBM,
            initial_price=100.0,
            annual_drift=0.0,
            annual_volatility=0.0,
            jump_intensity=0.0,
            jump_mean=0.0,
            jump_volatility=0.0,
        ),
        oracle=OracleConfig(
            heartbeat_seconds=120,
            deviation_threshold=0.05,
            publication_delay_seconds=0,
        ),
        position=PositionConfig(
            collateral_quantity=10.0,
            outstanding_debt=700.0,
            liquidation_threshold=0.8,
            liquidation_bonus=0.05,
            close_factor=0.5,
        ),
        execution=ExecutionConfig(
            execution_discount=0.0,
            execution_cost=0.0,
        ),
        simulation=SimulationConfig(
            horizon_seconds=180,
            time_step_seconds=60,
            path_count=4,
            seed=42,
        ),
        risk=RiskConfig(
            confidence_level=0.95,
            var_levels=(0.95, 0.99),
        ),
    )


@pytest.mark.parametrize(
    "path_id",
    [-100, -1, 4, 5, 100, True, False, 1.5, "1", None],
)
def test_invalid_path_identifier(config, path_id):
    with pytest.raises(
        SimulationError,
        match="Path identifier outside simulation scope",
    ):
        simulate_path(config, path_id)


@pytest.mark.parametrize("path_id", [0, 1, 2, 3])
def test_valid_path_identifier(config, path_id):
    result = simulate_path(config, path_id)
    assert result.path_id == path_id


@pytest.mark.parametrize(
    "prices",
    [
        np.array(100.0),
        np.array([[100.0, 100.0], [100.0, 100.0]]),
        np.ones((1, 1, 4)),
    ],
)
def test_market_path_dimension(config, prices):
    with pytest.raises(
        SimulationError,
        match="Market path must be one-dimensional",
    ):
        simulate_path(config, 0, market_prices=prices)


@pytest.mark.parametrize("length", [0, 1, 2, 3, 5, 10])
def test_market_path_length(config, length):
    prices = np.full(length, 100.0)

    with pytest.raises(
        SimulationError,
        match="Market path length does not match simulation grid",
    ):
        simulate_path(config, 0, market_prices=prices)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_nonfinite_market_prices(config, value, index):
    prices = np.full(4, 100.0)
    prices[index] = value

    with pytest.raises(
        SimulationError,
        match="Market path contains non-finite prices",
    ):
        simulate_path(config, 0, market_prices=prices)


@pytest.mark.parametrize("value", [0.0, -0.0, -1.0, -100.0])
@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_nonpositive_market_prices(config, value, index):
    prices = np.full(4, 100.0)
    prices[index] = value

    with pytest.raises(
        SimulationError,
        match="Market path contains non-positive prices",
    ):
        simulate_path(config, 0, market_prices=prices)


@pytest.mark.parametrize("initial_price", [1.0, 99.0, 101.0, 200.0])
def test_initial_price_mismatch(config, initial_price):
    prices = np.array([initial_price, 100.0, 100.0, 100.0])

    with pytest.raises(
        SimulationError,
        match="Market path initial price does not match configuration",
    ):
        simulate_path(config, 0, market_prices=prices)


def test_constant_market_path(config):
    result = simulate_path(
        config,
        0,
        market_prices=np.full(4, 100.0),
        record_observations=True,
    )

    assert result.terminal_market_price == pytest.approx(100.0)
    assert result.terminal_oracle_price == pytest.approx(100.0)
    assert result.terminal_execution_price == 100.0
    assert result.terminal_collateral == 10.0
    assert result.terminal_debt == 700.0
    assert result.terminal_bad_debt == 0.0
    assert result.realized_unrecoverable_debt == 0.0
    assert result.protocol_loss == 0.0
    assert result.cumulative_repayment == 0.0
    assert result.cumulative_collateral_seized == 0.0
    assert result.cumulative_liquidator_profit == 0.0
    assert result.liquidation_count == 0
    assert result.oracle_publication_count == 1
    assert result.maximum_oracle_staleness_seconds == 60
    assert result.minimum_health_factor == pytest.approx(800.0 / 700.0)
    assert not result.ever_liquidation_eligible
    assert not result.ever_liquidation_executed
    assert len(result.observations) == 4


def test_observation_timestamps(config):
    result = simulate_path(
        config,
        0,
        record_observations=True,
    )

    assert tuple(observation.timestamp for observation in result.observations) == (0, 60, 120, 180)


def test_initial_observation(config):
    result = simulate_path(
        config,
        0,
        record_observations=True,
    )

    observation = result.observations[0]

    assert observation.timestamp == 0
    assert observation.market_price == 100.0
    assert observation.oracle_price == 100.0
    assert observation.execution_price == 100.0
    assert observation.oracle_staleness_seconds == 0
    assert observation.collateral_quantity == 10.0
    assert observation.outstanding_debt == 700.0
    assert observation.health_factor == pytest.approx(800.0 / 700.0)
    assert not observation.liquidation_eligible
    assert not observation.liquidation_executed
    assert observation.economic_bad_debt == 0.0


def test_observation_recording_disabled(config):
    result = simulate_path(config, 0)

    assert result.observations == ()


def test_observation_recording_preserves_results(config):
    recorded = simulate_path(
        config,
        0,
        record_observations=True,
    )

    unrecorded = simulate_path(config, 0)

    assert replace(recorded, observations=()) == unrecorded


def test_heartbeat_publication_sequence(config):
    result = simulate_path(
        config,
        0,
        record_observations=True,
    )

    assert result.oracle_publication_count == 1

    assert tuple(observation.oracle_staleness_seconds for observation in result.observations) == (
        0,
        60,
        0,
        60,
    )


def test_deviation_publication(config):
    result = simulate_path(
        config,
        0,
        market_prices=np.array([100.0, 110.0, 110.0, 110.0]),
        record_observations=True,
    )

    assert result.oracle_publication_count == 2

    assert tuple(observation.oracle_price for observation in result.observations) == (
        100.0,
        110.0,
        110.0,
        110.0,
    )


def test_subthreshold_deviation(config):
    result = simulate_path(
        config,
        0,
        market_prices=np.array([100.0, 101.0, 102.0, 103.0]),
        record_observations=True,
    )

    assert tuple(observation.oracle_price for observation in result.observations) == (
        100.0,
        100.0,
        102.0,
        102.0,
    )

    assert result.oracle_publication_count == 1


def test_delayed_oracle_publication(config):
    config = replace(
        config,
        oracle=replace(
            config.oracle,
            heartbeat_seconds=3600,
            publication_delay_seconds=60,
        ),
    )

    result = simulate_path(
        config,
        0,
        market_prices=np.array([100.0, 110.0, 120.0, 130.0]),
        record_observations=True,
    )

    assert tuple(observation.oracle_price for observation in result.observations) == (
        100.0,
        100.0,
        110.0,
        120.0,
    )

    assert result.oracle_publication_count == 2
    assert result.maximum_oracle_staleness_seconds == 60


def test_publication_delay_beyond_horizon(config):
    config = replace(
        config,
        oracle=replace(
            config.oracle,
            heartbeat_seconds=3600,
            publication_delay_seconds=600,
        ),
    )

    result = simulate_path(
        config,
        0,
        market_prices=np.array([100.0, 90.0, 80.0, 60.0]),
        record_observations=True,
    )

    assert result.terminal_oracle_price == pytest.approx(100.0)
    assert result.terminal_market_price == 60.0
    assert result.oracle_publication_count == 0
    assert result.maximum_oracle_staleness_seconds == 180
    assert result.terminal_bad_debt == 100.0
    assert result.protocol_loss == 100.0
    assert result.realized_unrecoverable_debt == 0.0
    assert not result.ever_liquidation_eligible
    assert not result.ever_liquidation_executed


def test_execution_price_discount(config):
    config = replace(
        config,
        execution=replace(
            config.execution,
            execution_discount=0.1,
        ),
    )

    result = simulate_path(
        config,
        0,
        record_observations=True,
    )

    assert result.terminal_market_price == pytest.approx(100.0)
    assert result.terminal_oracle_price == pytest.approx(100.0)
    assert result.terminal_execution_price == pytest.approx(90.0)

    for observation in result.observations:
        assert observation.execution_price == pytest.approx(observation.market_price * 0.9)


def test_liquidation_at_initial_timestamp(config):
    config = replace(
        config,
        position=replace(
            config.position,
            outstanding_debt=900.0,
        ),
    )

    result = simulate_path(
        config,
        0,
        record_observations=True,
    )

    initial = result.observations[0]

    assert initial.liquidation_eligible
    assert initial.liquidation_executed
    assert initial.outstanding_debt == pytest.approx(450.0)
    assert initial.collateral_quantity == pytest.approx(5.275)
    assert result.ever_liquidation_eligible
    assert result.ever_liquidation_executed


def test_profitable_liquidation(config):
    result = simulate_path(
        config,
        0,
        market_prices=np.array([100.0, 80.0, 100.0, 100.0]),
        record_observations=True,
    )

    liquidation = result.observations[1]

    assert liquidation.liquidation_eligible
    assert liquidation.liquidation_executed
    assert liquidation.outstanding_debt == pytest.approx(350.0)
    assert liquidation.collateral_quantity == pytest.approx(5.40625)
    assert result.liquidation_count == 1
    assert result.cumulative_repayment == pytest.approx(350.0)
    assert result.cumulative_collateral_seized == pytest.approx(4.59375)
    assert result.cumulative_liquidator_profit == pytest.approx(17.5)
    assert result.terminal_bad_debt == 0.0


def test_unprofitable_liquidation(config):
    config = replace(
        config,
        execution=replace(
            config.execution,
            execution_cost=1000.0,
        ),
    )

    result = simulate_path(
        config,
        0,
        market_prices=np.array([100.0, 80.0, 70.0, 60.0]),
        record_observations=True,
    )

    assert result.ever_liquidation_eligible
    assert not result.ever_liquidation_executed
    assert result.liquidation_count == 0
    assert result.terminal_collateral == 10.0
    assert result.terminal_debt == 700.0
    assert result.terminal_bad_debt == 100.0
    assert result.cumulative_liquidator_profit == 0.0


def test_stale_oracle_blocks_liquidation(config):
    config = replace(
        config,
        oracle=replace(
            config.oracle,
            heartbeat_seconds=3600,
            publication_delay_seconds=600,
        ),
    )

    result = simulate_path(
        config,
        0,
        market_prices=np.array([100.0, 80.0, 60.0, 40.0]),
        record_observations=True,
    )

    assert not result.ever_liquidation_eligible
    assert not result.ever_liquidation_executed
    assert result.terminal_bad_debt == 300.0
    assert result.protocol_loss == 300.0


def test_collateral_exhaustion(config):
    config = replace(
        config,
        position=replace(
            config.position,
            close_factor=1.0,
        ),
    )

    result = simulate_path(
        config,
        0,
        market_prices=np.array([100.0, 40.0, 40.0, 40.0]),
        record_observations=True,
    )

    expected_repayment = 400.0 / 1.05
    expected_debt = 700.0 - expected_repayment

    assert result.terminal_collateral == 0.0
    assert result.terminal_debt == pytest.approx(expected_debt)
    assert result.terminal_bad_debt == pytest.approx(expected_debt)
    assert result.realized_unrecoverable_debt == pytest.approx(expected_debt)
    assert result.protocol_loss == pytest.approx(expected_debt)
    assert result.cumulative_repayment == pytest.approx(expected_repayment)
    assert result.cumulative_collateral_seized == 10.0
    assert result.minimum_health_factor == 0.0
    assert result.liquidation_count == 1


def test_initially_closed_position(config):
    config = replace(
        config,
        position=replace(
            config.position,
            outstanding_debt=0.0,
        ),
    )

    result = simulate_path(
        config,
        0,
        record_observations=True,
    )

    assert result.terminal_debt == 0.0
    assert result.terminal_collateral == 10.0
    assert result.terminal_bad_debt == 0.0
    assert result.protocol_loss == 0.0
    assert math.isinf(result.minimum_health_factor)
    assert not result.ever_liquidation_eligible
    assert not result.ever_liquidation_executed

    for observation in result.observations:
        assert math.isinf(observation.health_factor)


def test_initially_exhausted_collateral(config):
    config = replace(
        config,
        position=replace(
            config.position,
            collateral_quantity=0.0,
        ),
    )

    result = simulate_path(config, 0)

    assert result.terminal_collateral == 0.0
    assert result.terminal_debt == 700.0
    assert result.terminal_bad_debt == 700.0
    assert result.realized_unrecoverable_debt == 700.0
    assert result.protocol_loss == 700.0
    assert result.minimum_health_factor == 0.0
    assert result.ever_liquidation_eligible
    assert not result.ever_liquidation_executed


def test_full_debt_repayment(config):
    config = replace(
        config,
        position=replace(
            config.position,
            close_factor=1.0,
        ),
    )

    result = simulate_path(
        config,
        0,
        market_prices=np.array([100.0, 80.0, 80.0, 80.0]),
        record_observations=True,
    )

    assert result.terminal_debt == 0.0
    assert result.terminal_collateral == pytest.approx(0.8125)
    assert result.cumulative_repayment == pytest.approx(700.0)
    assert result.cumulative_collateral_seized == pytest.approx(9.1875)
    assert result.terminal_bad_debt == 0.0
    assert result.liquidation_count == 1
    assert math.isinf(result.observations[-1].health_factor)


@pytest.mark.parametrize(
    "prices",
    [
        [100.0, 100.0, 100.0, 100.0],
        [100.0, 80.0, 70.0, 60.0],
        [100.0, 40.0, 30.0, 20.0],
        [100.0, 120.0, 80.0, 110.0],
        [100.0, 150.0, 200.0, 250.0],
        [100.0, 90.0, 80.0, 100.0],
    ],
)
@pytest.mark.parametrize("close_factor", [0.25, 0.5, 1.0])
def test_accounting_conservation(config, prices, close_factor):
    config = replace(
        config,
        position=replace(
            config.position,
            close_factor=close_factor,
        ),
    )

    result = simulate_path(
        config,
        0,
        market_prices=np.array(prices),
        record_observations=True,
    )

    assert (result.terminal_debt + result.cumulative_repayment) == pytest.approx(
        config.position.outstanding_debt
    )

    assert (result.terminal_collateral + result.cumulative_collateral_seized) == pytest.approx(
        config.position.collateral_quantity
    )

    assert result.terminal_debt >= 0.0
    assert result.terminal_collateral >= 0.0
    assert result.terminal_bad_debt >= 0.0
    assert result.protocol_loss == result.terminal_bad_debt
    assert result.cumulative_liquidator_profit >= 0.0

    assert result.liquidation_count == sum(
        observation.liquidation_executed for observation in result.observations
    )

    assert result.ever_liquidation_eligible == any(
        observation.liquidation_eligible for observation in result.observations
    )

    assert result.ever_liquidation_executed == any(
        observation.liquidation_executed for observation in result.observations
    )


def test_terminal_observation_consistency(config):
    result = simulate_path(
        config,
        0,
        market_prices=np.array([100.0, 80.0, 70.0, 60.0]),
        record_observations=True,
    )

    terminal = result.observations[-1]

    assert terminal.market_price == result.terminal_market_price
    assert terminal.oracle_price == result.terminal_oracle_price
    assert terminal.execution_price == result.terminal_execution_price
    assert terminal.collateral_quantity == result.terminal_collateral
    assert terminal.outstanding_debt == result.terminal_debt
    assert terminal.economic_bad_debt == result.terminal_bad_debt


def test_observation_staleness_consistency(config):
    result = simulate_path(
        config,
        0,
        record_observations=True,
    )

    assert result.maximum_oracle_staleness_seconds == max(
        observation.oracle_staleness_seconds for observation in result.observations
    )


def test_minimum_health_factor_consistency(config):
    result = simulate_path(
        config,
        0,
        market_prices=np.array([100.0, 80.0, 100.0, 100.0]),
        record_observations=True,
    )

    assert result.minimum_health_factor <= min(
        observation.health_factor for observation in result.observations
    )


@pytest.mark.parametrize(
    "model",
    [MarketModel.GBM, MarketModel.JUMP_DIFFUSION],
)
def test_stochastic_reproducibility(config, model):
    config = replace(
        config,
        market=replace(
            config.market,
            model=model,
            annual_volatility=0.8,
            jump_intensity=12.0,
            jump_mean=-0.1,
            jump_volatility=0.15,
        ),
    )

    first = simulate_path(config, 0, record_observations=True)
    second = simulate_path(config, 0, record_observations=True)

    assert first == second


def test_independent_path_identifiers(config):
    config = replace(
        config,
        market=replace(
            config.market,
            annual_volatility=0.8,
        ),
    )

    first = simulate_path(config, 0, record_observations=True)
    second = simulate_path(config, 1, record_observations=True)

    assert first.path_id != second.path_id

    assert tuple(observation.market_price for observation in first.observations) != tuple(
        observation.market_price for observation in second.observations
    )


def test_seed_changes_stochastic_path(config):
    config = replace(
        config,
        market=replace(
            config.market,
            annual_volatility=0.8,
        ),
    )

    alternative = replace(
        config,
        simulation=replace(
            config.simulation,
            seed=43,
        ),
    )

    first = simulate_path(config, 0, record_observations=True)
    second = simulate_path(alternative, 0, record_observations=True)

    assert first.observations != second.observations


@pytest.mark.parametrize("path_count", [0, -1, -100])
def test_invalid_simulation_path_count(config, path_count):
    config = replace(
        config,
        simulation=replace(
            config.simulation,
            path_count=path_count,
        ),
    )

    with pytest.raises(
        SimulationError,
        match="Path count must be positive",
    ):
        simulate_paths(config)


@pytest.mark.parametrize(
    "path_ids",
    [
        (-1,),
        (4,),
        (100,),
        (True,),
        (False,),
        (1.5,),
        ("1",),
        (None,),
        (0, 4),
    ],
)
def test_invalid_observation_path_identifiers(config, path_ids):
    with pytest.raises(
        SimulationError,
        match="Observation path identifier outside simulation scope",
    ):
        simulate_paths(
            config,
            observation_path_ids=path_ids,
        )


def test_simulate_paths_order(config):
    results = simulate_paths(config)

    assert isinstance(results, tuple)
    assert len(results) == 4
    assert tuple(result.path_id for result in results) == (0, 1, 2, 3)


@pytest.mark.parametrize(
    "selected",
    [
        (),
        (0,),
        (1,),
        (3,),
        (0, 2),
        (1, 3),
        (0, 1, 2, 3),
        (0, 0, 2, 2),
    ],
)
def test_selective_observation_recording(config, selected):
    results = simulate_paths(
        config,
        observation_path_ids=selected,
    )

    for result in results:
        if result.path_id in selected:
            assert len(result.observations) == 4
        else:
            assert result.observations == ()


def test_simulate_paths_matches_individual_execution(config):
    results = simulate_paths(
        config,
        observation_path_ids=(0, 2),
    )

    for result in results:
        expected = simulate_path(
            config,
            result.path_id,
            record_observations=result.path_id in (0, 2),
        )

        assert result == expected


def test_single_path_execution(config):
    config = replace(
        config,
        simulation=replace(
            config.simulation,
            path_count=1,
        ),
    )

    results = simulate_paths(config)

    assert len(results) == 1
    assert results[0].path_id == 0


@pytest.mark.parametrize("path_count", [-100, -1, 0, 1])
def test_insufficient_risk_aggregation_paths(config, path_count):
    config = replace(
        config,
        simulation=replace(
            config.simulation,
            path_count=path_count,
        ),
    )

    with pytest.raises(
        SimulationError,
        match="Risk aggregation requires at least two paths",
    ):
        run_simulation(config)


@pytest.mark.parametrize("path_count", [2, 3, 4, 8])
def test_risk_aggregation_path_count(config, path_count):
    config = replace(
        config,
        simulation=replace(
            config.simulation,
            path_count=path_count,
        ),
    )

    result = run_simulation(config)

    assert result.config == config
    assert len(result.paths) == path_count
    assert result.risk_summary.path_count == path_count
    assert result.risk_summary.expected_bad_debt.sample_size == path_count
    assert result.risk_summary.bad_debt_probability.sample_size == path_count


def test_zero_loss_risk_aggregation(config):
    result = run_simulation(config)
    summary = result.risk_summary

    assert summary.expected_bad_debt.estimate == 0.0
    assert summary.expected_bad_debt.lower == 0.0
    assert summary.expected_bad_debt.upper == 0.0
    assert summary.bad_debt_probability.estimate == 0.0
    assert summary.expected_protocol_loss.estimate == 0.0
    assert summary.liquidation_eligibility_probability.estimate == 0.0
    assert summary.executed_liquidation_probability.estimate == 0.0
    assert summary.maximum_protocol_loss == 0.0
    assert summary.mean_oracle_publication_count == 1.0
    assert summary.mean_maximum_oracle_staleness_seconds == 60.0

    assert tuple(risk.confidence_level for risk in summary.tail_risk) == config.risk.var_levels

    for risk in summary.tail_risk:
        assert risk.value_at_risk == 0.0
        assert risk.expected_shortfall == 0.0


def test_positive_loss_risk_aggregation(config):
    config = replace(
        config,
        position=replace(
            config.position,
            collateral_quantity=0.0,
        ),
    )

    result = run_simulation(config)
    summary = result.risk_summary

    assert summary.expected_bad_debt.estimate == 700.0
    assert summary.expected_protocol_loss.estimate == 700.0
    assert summary.expected_realized_unrecoverable_debt == 700.0
    assert summary.bad_debt_probability.estimate == 1.0
    assert summary.liquidation_eligibility_probability.estimate == 1.0
    assert summary.executed_liquidation_probability.estimate == 0.0
    assert summary.maximum_protocol_loss == 700.0

    for risk in summary.tail_risk:
        assert risk.value_at_risk == pytest.approx(700.0)
        assert risk.expected_shortfall == pytest.approx(700.0)


def test_risk_aggregation_observation_selection(config):
    result = run_simulation(
        config,
        observation_path_ids=(1, 3),
    )

    assert result.paths[0].observations == ()
    assert len(result.paths[1].observations) == 4
    assert result.paths[2].observations == ()
    assert len(result.paths[3].observations) == 4


def test_observations_do_not_change_risk_summary(config):
    first = run_simulation(config)

    second = run_simulation(
        config,
        observation_path_ids=(0, 1, 2, 3),
    )

    assert first.risk_summary == second.risk_summary


def test_complete_simulation_reproducibility(config):
    config = replace(
        config,
        market=replace(
            config.market,
            annual_volatility=0.8,
        ),
    )

    first = run_simulation(
        config,
        observation_path_ids=(0, 2),
    )

    second = run_simulation(
        config,
        observation_path_ids=(0, 2),
    )

    assert first == second
