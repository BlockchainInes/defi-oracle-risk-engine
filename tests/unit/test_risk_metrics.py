import math
from dataclasses import replace
from statistics import NormalDist

import pytest

from risk_engine.models import PathResult, RiskConfig
from risk_engine.risk_metrics import (
    RiskMetricsError,
    calculate_tail_risk,
    expected_shortfall,
    mean_confidence_interval,
    paired_mean_confidence_interval,
    probability_confidence_interval,
    summarize_risk,
    value_at_risk,
)


@pytest.fixture
def risk_config():
    return RiskConfig(
        confidence_level=0.95,
        var_levels=(0.95, 0.99),
    )


@pytest.fixture
def sample_path():
    return PathResult(
        path_id=0,
        terminal_market_price=2500.0,
        terminal_oracle_price=2510.0,
        terminal_execution_price=2475.0,
        terminal_collateral=5.0,
        terminal_debt=13000.0,
        terminal_bad_debt=625.0,
        realized_unrecoverable_debt=0.0,
        protocol_loss=625.0,
        cumulative_repayment=8000.0,
        cumulative_collateral_seized=5.0,
        cumulative_liquidator_profit=250.0,
        liquidation_count=2,
        oracle_publication_count=10,
        maximum_oracle_staleness_seconds=3600,
        minimum_health_factor=0.85,
        ever_liquidation_eligible=True,
        ever_liquidation_executed=True,
    )


@pytest.mark.parametrize(
    "level",
    [
        -1.0,
        0.0,
        1.0,
        1.5,
        math.nan,
        math.inf,
        -math.inf,
    ],
)
def test_invalid_confidence_levels(level):
    with pytest.raises(RiskMetricsError):
        mean_confidence_interval([1.0, 2.0], level)

    with pytest.raises(RiskMetricsError):
        probability_confidence_interval(1, 2, level)

    with pytest.raises(RiskMetricsError):
        value_at_risk([1.0, 2.0], level)

    with pytest.raises(RiskMetricsError):
        expected_shortfall([1.0, 2.0], level)


@pytest.mark.parametrize(
    "values",
    [
        [],
        [1.0],
        [math.nan, 1.0],
        [math.inf, 1.0],
        [-math.inf, 1.0],
    ],
)
def test_invalid_mean_samples(values):
    with pytest.raises(RiskMetricsError):
        mean_confidence_interval(values, 0.95)


@pytest.mark.parametrize("level", [0.80, 0.90, 0.95, 0.99])
def test_mean_confidence_interval_reference(level):
    result = mean_confidence_interval(
        [1.0, 2.0, 3.0, 4.0, 5.0],
        level,
    )

    critical = NormalDist().inv_cdf((1.0 + level) / 2.0)
    margin = critical * math.sqrt(2.5 / 5.0)

    assert result.estimate == pytest.approx(3.0)
    assert result.lower == pytest.approx(3.0 - margin)
    assert result.upper == pytest.approx(3.0 + margin)
    assert result.confidence_level == level
    assert result.sample_size == 5


@pytest.mark.parametrize("value", [0.0, 1.0, 100.0, -50.0])
def test_constant_sample_confidence_interval(value):
    result = mean_confidence_interval([value] * 10, 0.95)

    assert result.estimate == value
    assert result.lower == value
    assert result.upper == value


def test_nonnegative_confidence_interval():
    result = mean_confidence_interval(
        [0.0, 100.0],
        0.95,
        nonnegative=True,
    )

    assert result.estimate == 50.0
    assert result.lower == 0.0
    assert result.upper > result.estimate


def test_negative_nonnegative_sample():
    with pytest.raises(RiskMetricsError):
        mean_confidence_interval(
            [-1.0, 2.0],
            0.95,
            nonnegative=True,
        )


@pytest.mark.parametrize(
    "sample_size",
    [0, -1, True, False, 2.5, "10"],
)
def test_invalid_probability_sample_size(sample_size):
    with pytest.raises(RiskMetricsError):
        probability_confidence_interval(0, sample_size, 0.95)


@pytest.mark.parametrize(
    "successes",
    [-1, 11, True, False, 1.5, "5"],
)
def test_invalid_probability_success_count(successes):
    with pytest.raises(RiskMetricsError):
        probability_confidence_interval(successes, 10, 0.95)


@pytest.mark.parametrize(
    ("successes", "sample_size"),
    [
        (0, 1),
        (1, 1),
        (0, 100),
        (1, 100),
        (25, 100),
        (50, 100),
        (75, 100),
        (99, 100),
        (100, 100),
        (500, 1000),
    ],
)
def test_wilson_interval_bounds(successes, sample_size):
    result = probability_confidence_interval(
        successes,
        sample_size,
        0.95,
    )

    assert result.estimate == pytest.approx(successes / sample_size)
    assert 0.0 <= result.lower <= result.estimate
    assert result.estimate <= result.upper <= 1.0
    assert result.sample_size == sample_size
    assert result.confidence_level == 0.95


def test_wilson_reference():
    result = probability_confidence_interval(50, 100, 0.95)

    assert result.estimate == 0.5
    assert result.lower == pytest.approx(0.40383153)
    assert result.upper == pytest.approx(0.59616847)


def test_wilson_zero_successes():
    result = probability_confidence_interval(0, 100, 0.95)

    assert result.estimate == 0.0
    assert result.lower == 0.0
    assert result.upper > 0.0


def test_wilson_all_successes():
    result = probability_confidence_interval(100, 100, 0.95)

    assert result.estimate == 1.0
    assert result.lower < 1.0
    assert result.upper == 1.0


def test_wilson_confidence_level_monotonicity():
    narrow = probability_confidence_interval(50, 100, 0.90)
    wide = probability_confidence_interval(50, 100, 0.99)

    assert wide.lower < narrow.lower
    assert wide.upper > narrow.upper


@pytest.mark.parametrize(
    "losses",
    [
        [],
        [-1.0],
        [0.0, -1.0],
        [math.nan],
        [math.inf],
        [-math.inf],
    ],
)
def test_invalid_loss_samples(losses):
    with pytest.raises(RiskMetricsError):
        value_at_risk(losses, 0.95)

    with pytest.raises(RiskMetricsError):
        expected_shortfall(losses, 0.95)


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        (0.01, 10.0),
        (0.20, 10.0),
        (0.40, 20.0),
        (0.50, 30.0),
        (0.60, 30.0),
        (0.80, 40.0),
        (0.95, 50.0),
        (0.99, 50.0),
    ],
)
def test_empirical_value_at_risk(level, expected):
    losses = [50.0, 10.0, 40.0, 20.0, 30.0]

    assert value_at_risk(losses, level) == expected


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        (0.20, 35.0),
        (0.40, 40.0),
        (0.50, 42.0),
        (0.60, 45.0),
        (0.80, 50.0),
        (0.95, 50.0),
        (0.99, 50.0),
    ],
)
def test_expected_shortfall_reference(level, expected):
    losses = [10.0, 20.0, 30.0, 40.0, 50.0]

    assert expected_shortfall(losses, level) == pytest.approx(expected)


def test_expected_shortfall_fractional_tail():
    losses = [0.0, 10.0, 20.0, 100.0]

    assert expected_shortfall(losses, 0.625) == pytest.approx((100.0 + 0.5 * 20.0) / 1.5)


@pytest.mark.parametrize("level", [0.50, 0.90, 0.95, 0.99])
def test_zero_loss_distribution(level):
    losses = [0.0] * 100

    assert value_at_risk(losses, level) == 0.0
    assert expected_shortfall(losses, level) == 0.0


@pytest.mark.parametrize("level", [0.50, 0.90, 0.95, 0.99])
def test_single_loss_observation(level):
    assert value_at_risk([125.0], level) == 125.0
    assert expected_shortfall([125.0], level) == pytest.approx(125.0)


@pytest.mark.parametrize("level", [0.50, 0.90, 0.95, 0.99])
def test_constant_loss_distribution(level):
    losses = [500.0] * 100

    assert value_at_risk(losses, level) == 500.0
    assert expected_shortfall(losses, level) == pytest.approx(500.0)


@pytest.mark.parametrize("level", [0.50, 0.75, 0.90, 0.95, 0.99])
def test_expected_shortfall_dominates_var(level):
    losses = [0.0, 10.0, 50.0, 100.0, 500.0, 1000.0]

    assert expected_shortfall(losses, level) >= value_at_risk(
        losses,
        level,
    )


def test_tail_risk_structure():
    result = calculate_tail_risk(
        [0.0, 10.0, 20.0, 100.0],
        0.75,
    )

    assert result.confidence_level == 0.75
    assert result.value_at_risk == 20.0
    assert result.expected_shortfall == pytest.approx(100.0)


def test_tail_risk_order_independence():
    losses = [0.0, 100.0, 50.0, 200.0, 10.0]

    assert calculate_tail_risk(
        losses,
        0.90,
    ) == calculate_tail_risk(
        list(reversed(losses)),
        0.90,
    )


def test_tail_risk_positive_scaling():
    losses = [0.0, 10.0, 20.0, 100.0]
    scaled = [value * 10.0 for value in losses]

    original = calculate_tail_risk(losses, 0.75)
    result = calculate_tail_risk(scaled, 0.75)

    assert result.value_at_risk == pytest.approx(original.value_at_risk * 10.0)
    assert result.expected_shortfall == pytest.approx(original.expected_shortfall * 10.0)


@pytest.mark.parametrize("difference", [-10.0, 0.0, 10.0])
def test_paired_constant_difference(difference):
    baseline = [100.0, 200.0, 300.0, 400.0]
    alternative = [value + difference for value in baseline]

    result = paired_mean_confidence_interval(
        baseline,
        alternative,
        0.95,
    )

    assert result.estimate == difference
    assert result.lower == difference
    assert result.upper == difference
    assert result.sample_size == 4


def test_paired_difference_reference():
    baseline = [100.0, 200.0, 300.0]
    alternative = [90.0, 220.0, 330.0]

    result = paired_mean_confidence_interval(
        baseline,
        alternative,
        0.95,
    )

    reference = mean_confidence_interval(
        [-10.0, 20.0, 30.0],
        0.95,
    )

    assert result == reference


def test_paired_difference_antisymmetry():
    baseline = [100.0, 200.0, 300.0]
    alternative = [90.0, 220.0, 330.0]

    forward = paired_mean_confidence_interval(
        baseline,
        alternative,
        0.95,
    )

    reverse = paired_mean_confidence_interval(
        alternative,
        baseline,
        0.95,
    )

    assert forward.estimate == pytest.approx(-reverse.estimate)
    assert forward.lower == pytest.approx(-reverse.upper)
    assert forward.upper == pytest.approx(-reverse.lower)


@pytest.mark.parametrize(
    ("baseline", "alternative"),
    [
        ([], []),
        ([1.0], [1.0]),
        ([1.0, 2.0], [1.0, 2.0, 3.0]),
        ([math.nan, 2.0], [1.0, 2.0]),
        ([1.0, 2.0], [math.inf, 2.0]),
    ],
)
def test_invalid_paired_samples(baseline, alternative):
    with pytest.raises(RiskMetricsError):
        paired_mean_confidence_interval(
            baseline,
            alternative,
            0.95,
        )


def test_risk_summary_reference(sample_path, risk_config):
    second = replace(
        sample_path,
        path_id=1,
        terminal_bad_debt=0.0,
        protocol_loss=0.0,
        cumulative_liquidator_profit=150.0,
        cumulative_repayment=4000.0,
        cumulative_collateral_seized=2.0,
        liquidation_count=1,
        oracle_publication_count=20,
        maximum_oracle_staleness_seconds=1800,
        ever_liquidation_eligible=False,
        ever_liquidation_executed=False,
    )

    result = summarize_risk(
        [sample_path, second],
        risk_config,
    )

    assert result.path_count == 2
    assert result.expected_bad_debt.estimate == 312.5
    assert result.expected_protocol_loss.estimate == 312.5
    assert result.bad_debt_probability.estimate == 0.5
    assert result.liquidation_eligibility_probability.estimate == 0.5
    assert result.executed_liquidation_probability.estimate == 0.5
    assert result.expected_realized_unrecoverable_debt == 0.0
    assert result.expected_liquidator_profit == 200.0
    assert result.expected_repayment == 6000.0
    assert result.expected_collateral_seized == 3.5
    assert result.mean_liquidation_count == 1.5
    assert result.mean_oracle_publication_count == 15.0
    assert result.mean_maximum_oracle_staleness_seconds == 2700.0
    assert result.maximum_protocol_loss == 625.0
    assert len(result.tail_risk) == 2

    for tail in result.tail_risk:
        assert tail.value_at_risk == 625.0
        assert tail.expected_shortfall == pytest.approx(625.0)


def test_risk_summary_realized_debt(sample_path, risk_config):
    first = replace(
        sample_path,
        realized_unrecoverable_debt=100.0,
    )

    second = replace(
        sample_path,
        path_id=1,
        realized_unrecoverable_debt=300.0,
    )

    result = summarize_risk([first, second], risk_config)

    assert result.expected_realized_unrecoverable_debt == 200.0


def test_risk_summary_duplicate_paths(sample_path, risk_config):
    with pytest.raises(RiskMetricsError, match="Duplicate"):
        summarize_risk(
            [sample_path, sample_path],
            risk_config,
        )


def test_risk_summary_empty_paths(risk_config):
    with pytest.raises(RiskMetricsError):
        summarize_risk([], risk_config)


def test_risk_summary_single_path(sample_path, risk_config):
    with pytest.raises(RiskMetricsError):
        summarize_risk([sample_path], risk_config)


def test_risk_summary_invalid_confidence(sample_path, risk_config):
    config = replace(risk_config, confidence_level=1.0)
    second = replace(sample_path, path_id=1)

    with pytest.raises(RiskMetricsError):
        summarize_risk([sample_path, second], config)


def test_risk_summary_empty_tail_levels(sample_path, risk_config):
    config = replace(risk_config, var_levels=())
    second = replace(sample_path, path_id=1)

    with pytest.raises(RiskMetricsError):
        summarize_risk([sample_path, second], config)


def test_risk_summary_invalid_tail_level(sample_path, risk_config):
    config = replace(risk_config, var_levels=(0.95, 1.0))
    second = replace(sample_path, path_id=1)

    with pytest.raises(RiskMetricsError):
        summarize_risk([sample_path, second], config)


@pytest.mark.parametrize(
    "field",
    [
        "terminal_bad_debt",
        "protocol_loss",
        "realized_unrecoverable_debt",
        "cumulative_liquidator_profit",
        "cumulative_repayment",
        "cumulative_collateral_seized",
        "liquidation_count",
        "oracle_publication_count",
        "maximum_oracle_staleness_seconds",
    ],
)
def test_risk_summary_negative_metrics(
    sample_path,
    risk_config,
    field,
):
    invalid = replace(sample_path, **{field: -1})
    second = replace(sample_path, path_id=1)

    with pytest.raises(RiskMetricsError):
        summarize_risk([invalid, second], risk_config)


@pytest.mark.parametrize(
    "field",
    [
        "terminal_bad_debt",
        "protocol_loss",
        "realized_unrecoverable_debt",
        "cumulative_liquidator_profit",
        "cumulative_repayment",
        "cumulative_collateral_seized",
    ],
)
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_risk_summary_nonfinite_metrics(
    sample_path,
    risk_config,
    field,
    value,
):
    invalid = replace(sample_path, **{field: value})
    second = replace(sample_path, path_id=1)

    with pytest.raises(RiskMetricsError):
        summarize_risk([invalid, second], risk_config)


def test_risk_summary_order_independence(sample_path, risk_config):
    second = replace(
        sample_path,
        path_id=1,
        terminal_bad_debt=100.0,
        protocol_loss=100.0,
    )

    assert summarize_risk(
        [sample_path, second],
        risk_config,
    ) == summarize_risk(
        [second, sample_path],
        risk_config,
    )
