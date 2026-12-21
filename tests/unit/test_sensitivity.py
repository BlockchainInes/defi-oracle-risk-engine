from dataclasses import replace
from unittest.mock import patch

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
from risk_engine.sensitivity import (
    compare_oracle_policies,
    run_oracle_sensitivity,
)
from risk_engine.simulation import run_simulation


@pytest.fixture
def config():
    return EngineConfig(
        market=MarketConfig(
            model=MarketModel.GBM,
            initial_price=100.0,
            annual_drift=0.0,
            annual_volatility=0.8,
            jump_intensity=0.0,
            jump_mean=0.0,
            jump_volatility=0.0,
        ),
        oracle=OracleConfig(
            heartbeat_seconds=60,
            deviation_threshold=0.005,
            publication_delay_seconds=0,
        ),
        position=PositionConfig(
            collateral_quantity=10.0,
            outstanding_debt=750.0,
            liquidation_threshold=0.8,
            liquidation_bonus=0.05,
            close_factor=0.5,
        ),
        execution=ExecutionConfig(
            execution_discount=0.01,
            execution_cost=1.0,
        ),
        simulation=SimulationConfig(
            horizon_seconds=360,
            time_step_seconds=60,
            path_count=8,
            seed=42,
        ),
        risk=RiskConfig(
            confidence_level=0.95,
            var_levels=(0.95, 0.99),
        ),
    )


@pytest.mark.parametrize(
    "heartbeat",
    [-100, -60, -1, 0],
)
def test_invalid_heartbeat(config, heartbeat):
    policy = replace(
        config.oracle,
        heartbeat_seconds=heartbeat,
    )

    with pytest.raises(ValueError, match="heartbeat"):
        run_oracle_sensitivity(config, [policy])


@pytest.mark.parametrize(
    "threshold",
    [
        -1.0,
        -0.01,
        0.0,
        1.00001,
        2.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_deviation_threshold(config, threshold):
    policy = replace(
        config.oracle,
        deviation_threshold=threshold,
    )

    with pytest.raises(ValueError, match="deviation"):
        run_oracle_sensitivity(config, [policy])


@pytest.mark.parametrize(
    "delay",
    [-3600, -60, -1],
)
def test_invalid_publication_delay(config, delay):
    policy = replace(
        config.oracle,
        publication_delay_seconds=delay,
    )

    with pytest.raises(ValueError, match="delay"):
        run_oracle_sensitivity(config, [policy])


def test_empty_policy_collection(config):
    with pytest.raises(ValueError, match="At least one"):
        run_oracle_sensitivity(config, [])


def test_duplicate_policies(config):
    with pytest.raises(ValueError, match="unique"):
        run_oracle_sensitivity(
            config,
            [config.oracle, config.oracle],
        )


def test_nonadjacent_duplicate_policies(config):
    alternative = replace(
        config.oracle,
        heartbeat_seconds=120,
    )

    with pytest.raises(ValueError, match="unique"):
        run_oracle_sensitivity(
            config,
            [config.oracle, alternative, config.oracle],
        )


@pytest.mark.parametrize(
    "heartbeat",
    [1, 30, 60, 120, 360, 3600],
)
@pytest.mark.parametrize(
    "threshold",
    [0.0001, 0.005, 0.05, 1.0],
)
def test_valid_oracle_policy_boundaries(
    config,
    heartbeat,
    threshold,
):
    policy = replace(
        config.oracle,
        heartbeat_seconds=heartbeat,
        deviation_threshold=threshold,
    )

    results = run_oracle_sensitivity(config, [policy])

    assert len(results) == 1
    assert results[0].oracle_config == policy


@pytest.mark.parametrize(
    "delay",
    [0, 1, 30, 60, 120, 360, 720],
)
def test_valid_publication_delays(config, delay):
    policy = replace(
        config.oracle,
        publication_delay_seconds=delay,
    )

    results = run_oracle_sensitivity(config, [policy])

    assert len(results) == 1
    assert results[0].oracle_config == policy


def test_single_policy_returns_tuple(config):
    results = run_oracle_sensitivity(
        config,
        [config.oracle],
    )

    assert isinstance(results, tuple)
    assert len(results) == 1


def test_multiple_policy_order_preserved(config):
    policies = (
        replace(config.oracle, heartbeat_seconds=360),
        replace(config.oracle, heartbeat_seconds=60),
        replace(config.oracle, heartbeat_seconds=120),
    )

    results = run_oracle_sensitivity(config, policies)

    assert tuple(result.oracle_config for result in results) == policies


def test_invalid_policy_prevents_simulation(config):
    invalid = replace(
        config.oracle,
        heartbeat_seconds=0,
    )

    with (
        patch("risk_engine.sensitivity.run_simulation") as runner,
        pytest.raises(ValueError, match="heartbeat"),
    ):
        run_oracle_sensitivity(
            config,
            [config.oracle, invalid],
        )

    runner.assert_not_called()


def test_original_configuration_unchanged(config):
    original = config.oracle

    alternative = replace(
        original,
        heartbeat_seconds=120,
        publication_delay_seconds=60,
    )

    run_oracle_sensitivity(config, [alternative])

    assert config.oracle == original
    assert config.oracle != alternative


def test_sensitivity_matches_direct_simulation(config):
    policy = replace(
        config.oracle,
        heartbeat_seconds=120,
        publication_delay_seconds=60,
    )

    direct = run_simulation(
        replace(config, oracle=policy),
    )

    summary = direct.risk_summary

    result = run_oracle_sensitivity(
        config,
        [policy],
    )[0]

    assert result.oracle_config == policy
    assert result.expected_bad_debt == (summary.expected_bad_debt.estimate)
    assert result.bad_debt_probability == (summary.bad_debt_probability.estimate)
    assert result.expected_protocol_loss == (summary.expected_protocol_loss.estimate)
    assert result.liquidation_eligibility_probability == (
        summary.liquidation_eligibility_probability.estimate
    )
    assert result.executed_liquidation_probability == (
        summary.executed_liquidation_probability.estimate
    )
    assert result.mean_oracle_publication_count == (summary.mean_oracle_publication_count)
    assert result.mean_maximum_oracle_staleness_seconds == (
        summary.mean_maximum_oracle_staleness_seconds
    )
    assert result.tail_risk == summary.tail_risk


@pytest.mark.parametrize(
    "heartbeat",
    [60, 120, 360],
)
@pytest.mark.parametrize(
    "delay",
    [0, 60, 120],
)
def test_sensitivity_probability_bounds(
    config,
    heartbeat,
    delay,
):
    policy = replace(
        config.oracle,
        heartbeat_seconds=heartbeat,
        publication_delay_seconds=delay,
    )

    result = run_oracle_sensitivity(
        config,
        [policy],
    )[0]

    assert 0.0 <= result.bad_debt_probability <= 1.0
    assert 0.0 <= result.liquidation_eligibility_probability <= 1.0
    assert 0.0 <= result.executed_liquidation_probability <= 1.0

    assert result.executed_liquidation_probability <= result.liquidation_eligibility_probability

    assert result.expected_bad_debt >= 0.0
    assert result.expected_protocol_loss >= 0.0
    assert result.mean_oracle_publication_count >= 0.0
    assert result.mean_maximum_oracle_staleness_seconds >= 0.0


def test_tail_risk_consistency(config):
    result = run_oracle_sensitivity(
        config,
        [config.oracle],
    )[0]

    assert tuple(item.confidence_level for item in result.tail_risk) == config.risk.var_levels

    for item in result.tail_risk:
        assert item.value_at_risk >= 0.0
        assert item.expected_shortfall >= 0.0
        assert (
            item.expected_shortfall >= pytest.approx(item.value_at_risk)
            if False
            else (item.expected_shortfall + 1e-12 >= item.value_at_risk)
        )


def test_sensitivity_reproducibility(config):
    policies = (
        config.oracle,
        replace(
            config.oracle,
            heartbeat_seconds=120,
        ),
    )

    first = run_oracle_sensitivity(config, policies)
    second = run_oracle_sensitivity(config, policies)

    assert first == second


def test_policy_order_does_not_change_results(config):
    first_policy = config.oracle

    second_policy = replace(
        config.oracle,
        heartbeat_seconds=120,
        publication_delay_seconds=60,
    )

    forward = run_oracle_sensitivity(
        config,
        [first_policy, second_policy],
    )

    reverse = run_oracle_sensitivity(
        config,
        [second_policy, first_policy],
    )

    assert forward == tuple(reversed(reverse))


def test_common_random_numbers_preserve_market_paths(config):
    alternative = replace(
        config.oracle,
        heartbeat_seconds=120,
        publication_delay_seconds=60,
    )

    baseline_result = run_simulation(config)

    alternative_result = run_simulation(
        replace(config, oracle=alternative),
    )

    for baseline_path, alternative_path in zip(
        baseline_result.paths,
        alternative_result.paths,
        strict=True,
    ):
        assert baseline_path.path_id == alternative_path.path_id

        assert baseline_path.terminal_market_price == alternative_path.terminal_market_price


@pytest.mark.parametrize(
    "model",
    [MarketModel.GBM, MarketModel.JUMP_DIFFUSION],
)
def test_common_random_numbers_across_market_models(config, model):
    config = replace(
        config,
        market=replace(
            config.market,
            model=model,
            jump_intensity=12.0,
            jump_mean=-0.1,
            jump_volatility=0.15,
        ),
    )

    alternative = replace(
        config.oracle,
        publication_delay_seconds=120,
    )

    first = run_simulation(config)

    second = run_simulation(
        replace(config, oracle=alternative),
    )

    assert tuple(path.terminal_market_price for path in first.paths) == tuple(
        path.terminal_market_price for path in second.paths
    )


@pytest.mark.parametrize(
    "confidence",
    [0.8, 0.9, 0.95, 0.99],
)
def test_identical_policy_zero_differences(config, confidence):
    config = replace(
        config,
        risk=replace(
            config.risk,
            confidence_level=confidence,
        ),
    )

    comparison = compare_oracle_policies(
        config,
        config.oracle,
        config.oracle,
    )

    assert comparison.baseline == config.oracle
    assert comparison.alternative == config.oracle

    for interval in (
        comparison.expected_loss_difference,
        comparison.expected_bad_debt_difference,
        comparison.liquidation_probability_difference,
    ):
        assert interval.estimate == 0.0
        assert interval.lower == 0.0
        assert interval.upper == 0.0
        assert interval.confidence_level == confidence
        assert interval.sample_size == config.simulation.path_count


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("heartbeat_seconds", 0, "heartbeat"),
        ("heartbeat_seconds", -1, "heartbeat"),
        ("deviation_threshold", 0.0, "deviation"),
        ("deviation_threshold", 2.0, "deviation"),
        ("deviation_threshold", float("nan"), "deviation"),
        ("publication_delay_seconds", -1, "delay"),
    ],
)
@pytest.mark.parametrize(
    "invalid_baseline",
    [True, False],
)
def test_invalid_comparison_policy(
    config,
    field,
    value,
    message,
    invalid_baseline,
):
    invalid = replace(
        config.oracle,
        **{field: value},
    )

    baseline = invalid if invalid_baseline else config.oracle

    alternative = config.oracle if invalid_baseline else invalid

    with pytest.raises(ValueError, match=message):
        compare_oracle_policies(
            config,
            baseline,
            alternative,
        )


def test_comparison_reproducibility(config):
    alternative = replace(
        config.oracle,
        heartbeat_seconds=120,
        publication_delay_seconds=60,
    )

    first = compare_oracle_policies(
        config,
        config.oracle,
        alternative,
    )

    second = compare_oracle_policies(
        config,
        config.oracle,
        alternative,
    )

    assert first == second


def test_comparison_policy_identity(config):
    alternative = replace(
        config.oracle,
        heartbeat_seconds=360,
    )

    comparison = compare_oracle_policies(
        config,
        config.oracle,
        alternative,
    )

    assert comparison.baseline == config.oracle
    assert comparison.alternative == alternative


def test_comparison_preserves_configuration(config):
    original = config.oracle

    alternative = replace(
        original,
        publication_delay_seconds=120,
    )

    compare_oracle_policies(
        config,
        original,
        alternative,
    )

    assert config.oracle == original


def test_comparison_confidence_interval_bounds(config):
    alternative = replace(
        config.oracle,
        heartbeat_seconds=360,
        publication_delay_seconds=120,
    )

    comparison = compare_oracle_policies(
        config,
        config.oracle,
        alternative,
    )

    for interval in (
        comparison.expected_loss_difference,
        comparison.expected_bad_debt_difference,
        comparison.liquidation_probability_difference,
    ):
        assert interval.lower <= interval.estimate <= interval.upper

        assert interval.confidence_level == config.risk.confidence_level

        assert interval.sample_size == config.simulation.path_count


def test_comparison_reverse_symmetry(config):
    alternative = replace(
        config.oracle,
        heartbeat_seconds=360,
        publication_delay_seconds=120,
    )

    forward = compare_oracle_policies(
        config,
        config.oracle,
        alternative,
    )

    reverse = compare_oracle_policies(
        config,
        alternative,
        config.oracle,
    )

    for forward_interval, reverse_interval in (
        (
            forward.expected_loss_difference,
            reverse.expected_loss_difference,
        ),
        (
            forward.expected_bad_debt_difference,
            reverse.expected_bad_debt_difference,
        ),
        (
            forward.liquidation_probability_difference,
            reverse.liquidation_probability_difference,
        ),
    ):
        assert forward_interval.estimate == pytest.approx(-reverse_interval.estimate)

        assert forward_interval.lower == pytest.approx(-reverse_interval.upper)

        assert forward_interval.upper == pytest.approx(-reverse_interval.lower)


def test_unequal_paired_path_counts(config):
    baseline = run_simulation(config)

    alternative = replace(
        baseline,
        paths=baseline.paths[:-1],
    )

    with (
        patch(
            "risk_engine.sensitivity.run_simulation",
            side_effect=[baseline, alternative],
        ),
        pytest.raises(RuntimeError, match="unequal path counts"),
    ):
        compare_oracle_policies(
            config,
            config.oracle,
            config.oracle,
        )


def test_empty_paired_simulations(config):
    result = run_simulation(config)

    empty = replace(
        result,
        paths=(),
    )

    with (
        patch(
            "risk_engine.sensitivity.run_simulation",
            side_effect=[empty, empty],
        ),
        pytest.raises(RuntimeError, match="no paths"),
    ):
        compare_oracle_policies(
            config,
            config.oracle,
            config.oracle,
        )


def test_mismatched_path_identifiers(config):
    baseline = run_simulation(config)

    modified_path = replace(
        baseline.paths[0],
        path_id=999,
    )

    alternative = replace(
        baseline,
        paths=(modified_path, *baseline.paths[1:]),
    )

    with (
        patch(
            "risk_engine.sensitivity.run_simulation",
            side_effect=[baseline, alternative],
        ),
        pytest.raises(RuntimeError, match="identifiers differ"),
    ):
        compare_oracle_policies(
            config,
            config.oracle,
            config.oracle,
        )


def test_mismatched_market_prices(config):
    baseline = run_simulation(config)

    modified_path = replace(
        baseline.paths[0],
        terminal_market_price=(baseline.paths[0].terminal_market_price + 1.0),
    )

    alternative = replace(
        baseline,
        paths=(modified_path, *baseline.paths[1:]),
    )

    with (
        patch(
            "risk_engine.sensitivity.run_simulation",
            side_effect=[baseline, alternative],
        ),
        pytest.raises(RuntimeError, match="market prices differ"),
    ):
        compare_oracle_policies(
            config,
            config.oracle,
            config.oracle,
        )


@pytest.mark.parametrize(
    "baseline_loss,alternative_loss",
    [
        (0.0, 0.0),
        (0.0, 100.0),
        (100.0, 0.0),
        (50.0, 100.0),
        (100.0, 50.0),
        (100.0, 100.0),
    ],
)
def test_paired_loss_difference_direction(
    config,
    baseline_loss,
    alternative_loss,
):
    result = run_simulation(config)

    baseline = replace(
        result,
        paths=tuple(
            replace(
                path,
                protocol_loss=baseline_loss,
                terminal_bad_debt=baseline_loss,
            )
            for path in result.paths
        ),
    )

    alternative = replace(
        result,
        paths=tuple(
            replace(
                path,
                protocol_loss=alternative_loss,
                terminal_bad_debt=alternative_loss,
            )
            for path in result.paths
        ),
    )

    with patch(
        "risk_engine.sensitivity.run_simulation",
        side_effect=[baseline, alternative],
    ):
        comparison = compare_oracle_policies(
            config,
            config.oracle,
            config.oracle,
        )

    expected = alternative_loss - baseline_loss

    assert comparison.expected_loss_difference.estimate == expected
    assert comparison.expected_loss_difference.lower == expected
    assert comparison.expected_loss_difference.upper == expected

    assert comparison.expected_bad_debt_difference.estimate == expected


@pytest.mark.parametrize(
    "baseline_executed,alternative_executed,expected",
    [
        (False, False, 0.0),
        (False, True, 1.0),
        (True, False, -1.0),
        (True, True, 0.0),
    ],
)
def test_paired_liquidation_probability_difference(
    config,
    baseline_executed,
    alternative_executed,
    expected,
):
    result = run_simulation(config)

    baseline = replace(
        result,
        paths=tuple(
            replace(
                path,
                ever_liquidation_executed=baseline_executed,
            )
            for path in result.paths
        ),
    )

    alternative = replace(
        result,
        paths=tuple(
            replace(
                path,
                ever_liquidation_executed=alternative_executed,
            )
            for path in result.paths
        ),
    )

    with patch(
        "risk_engine.sensitivity.run_simulation",
        side_effect=[baseline, alternative],
    ):
        comparison = compare_oracle_policies(
            config,
            config.oracle,
            config.oracle,
        )

    interval = comparison.liquidation_probability_difference

    assert interval.estimate == expected
    assert interval.lower == expected
    assert interval.upper == expected


def test_paired_nonconstant_loss_differences(config):
    result = run_simulation(config)

    baseline = replace(
        result,
        paths=tuple(
            replace(
                path,
                protocol_loss=100.0,
                terminal_bad_debt=100.0,
            )
            for path in result.paths
        ),
    )

    alternative = replace(
        result,
        paths=tuple(
            replace(
                path,
                protocol_loss=100.0 + path.path_id * 10.0,
                terminal_bad_debt=100.0 + path.path_id * 5.0,
            )
            for path in result.paths
        ),
    )

    with patch(
        "risk_engine.sensitivity.run_simulation",
        side_effect=[baseline, alternative],
    ):
        comparison = compare_oracle_policies(
            config,
            config.oracle,
            config.oracle,
        )

    loss = comparison.expected_loss_difference
    bad_debt = comparison.expected_bad_debt_difference

    assert loss.estimate == pytest.approx(35.0)
    assert bad_debt.estimate == pytest.approx(17.5)

    assert loss.lower < loss.estimate < loss.upper
    assert bad_debt.lower < bad_debt.estimate < bad_debt.upper


def test_mixed_liquidation_outcomes(config):
    result = run_simulation(config)

    baseline = replace(
        result,
        paths=tuple(
            replace(
                path,
                ever_liquidation_executed=False,
            )
            for path in result.paths
        ),
    )

    alternative = replace(
        result,
        paths=tuple(
            replace(
                path,
                ever_liquidation_executed=path.path_id % 2 == 0,
            )
            for path in result.paths
        ),
    )

    with patch(
        "risk_engine.sensitivity.run_simulation",
        side_effect=[baseline, alternative],
    ):
        comparison = compare_oracle_policies(
            config,
            config.oracle,
            config.oracle,
        )

    interval = comparison.liquidation_probability_difference

    assert interval.estimate == pytest.approx(0.5)
    assert interval.lower < interval.estimate < interval.upper


def test_sensitivity_propagates_simulation_failure(config):
    with (
        patch(
            "risk_engine.sensitivity.run_simulation",
            side_effect=RuntimeError("Simulation failure"),
        ),
        pytest.raises(RuntimeError, match="Simulation failure"),
    ):
        run_oracle_sensitivity(
            config,
            [config.oracle],
        )


def test_comparison_propagates_baseline_failure(config):
    with (
        patch(
            "risk_engine.sensitivity.run_simulation",
            side_effect=RuntimeError("Baseline failure"),
        ),
        pytest.raises(RuntimeError, match="Baseline failure"),
    ):
        compare_oracle_policies(
            config,
            config.oracle,
            config.oracle,
        )


def test_comparison_propagates_alternative_failure(config):
    baseline = run_simulation(config)

    with (
        patch(
            "risk_engine.sensitivity.run_simulation",
            side_effect=[
                baseline,
                RuntimeError("Alternative failure"),
            ],
        ),
        pytest.raises(RuntimeError, match="Alternative failure"),
    ):
        compare_oracle_policies(
            config,
            config.oracle,
            config.oracle,
        )
