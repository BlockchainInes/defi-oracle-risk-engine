import math
from collections.abc import Sequence
from statistics import NormalDist, mean, stdev

from risk_engine.models import (
    ConfidenceInterval,
    PathResult,
    RiskConfig,
    RiskSummary,
    TailRisk,
)


class RiskMetricsError(ValueError):
    pass


def _validate_confidence_level(level: float) -> None:
    if not math.isfinite(level) or not 0.0 < level < 1.0:
        raise RiskMetricsError("Confidence level must be within (0, 1)")


def _validate_sample(
    values: Sequence[float],
    *,
    nonnegative: bool = False,
    minimum_size: int = 1,
) -> None:
    if len(values) < minimum_size:
        raise RiskMetricsError(f"Sample must contain at least {minimum_size} observations")

    if not all(math.isfinite(value) for value in values):
        raise RiskMetricsError("Sample contains non-finite observations")

    if nonnegative and any(value < 0.0 for value in values):
        raise RiskMetricsError("Loss observations must be non-negative")


def _critical_value(confidence_level: float) -> float:
    _validate_confidence_level(confidence_level)

    return -NormalDist().inv_cdf((1.0 - confidence_level) / 2.0)


def mean_confidence_interval(
    values: Sequence[float],
    confidence_level: float,
    *,
    nonnegative: bool = False,
) -> ConfidenceInterval:
    _validate_sample(
        values,
        nonnegative=nonnegative,
        minimum_size=2,
    )

    critical_value = _critical_value(confidence_level)
    sample_size = len(values)
    estimate = mean(values)

    standard_error = stdev(values) / math.sqrt(sample_size)
    margin = critical_value * standard_error

    lower = estimate - margin
    upper = estimate + margin

    if nonnegative:
        lower = max(0.0, lower)

    return ConfidenceInterval(
        estimate=estimate,
        lower=lower,
        upper=upper,
        confidence_level=confidence_level,
        sample_size=sample_size,
    )


def probability_confidence_interval(
    successes: int,
    sample_size: int,
    confidence_level: float,
) -> ConfidenceInterval:
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size <= 0:
        raise RiskMetricsError("Sample size must be a positive integer")

    if (
        isinstance(successes, bool)
        or not isinstance(successes, int)
        or not 0 <= successes <= sample_size
    ):
        raise RiskMetricsError("Success count must be within sample bounds")

    z = _critical_value(confidence_level)
    z_squared = z * z

    estimate = successes / sample_size

    denominator = 1.0 + z_squared / sample_size

    center = (estimate + z_squared / (2.0 * sample_size)) / denominator

    margin = (
        z
        * math.sqrt(estimate * (1.0 - estimate) / sample_size + z_squared / (4.0 * sample_size**2))
        / denominator
    )

    lower = 0.0 if successes == 0 else max(0.0, center - margin)

    upper = 1.0 if successes == sample_size else min(1.0, center + margin)

    return ConfidenceInterval(
        estimate=estimate,
        lower=lower,
        upper=upper,
        confidence_level=confidence_level,
        sample_size=sample_size,
    )


def value_at_risk(
    losses: Sequence[float],
    confidence_level: float,
) -> float:
    _validate_sample(losses, nonnegative=True)
    _validate_confidence_level(confidence_level)

    ordered = sorted(losses)

    index = math.ceil(confidence_level * len(ordered)) - 1

    index = max(0, min(index, len(ordered) - 1))

    return ordered[index]


def expected_shortfall(
    losses: Sequence[float],
    confidence_level: float,
) -> float:
    _validate_sample(losses, nonnegative=True)
    _validate_confidence_level(confidence_level)

    ordered = sorted(losses, reverse=True)

    tail_mass = (1.0 - confidence_level) * len(ordered)

    full_count = math.floor(tail_mass)
    fractional_weight = tail_mass - full_count

    weighted_losses = ordered[:full_count]

    if fractional_weight > 0.0 and full_count < len(ordered):
        weighted_losses.append(fractional_weight * ordered[full_count])

    return math.fsum(weighted_losses) / tail_mass


def calculate_tail_risk(
    losses: Sequence[float],
    confidence_level: float,
) -> TailRisk:
    return TailRisk(
        confidence_level=confidence_level,
        value_at_risk=value_at_risk(
            losses,
            confidence_level,
        ),
        expected_shortfall=expected_shortfall(
            losses,
            confidence_level,
        ),
    )


def paired_mean_confidence_interval(
    baseline: Sequence[float],
    alternative: Sequence[float],
    confidence_level: float,
) -> ConfidenceInterval:
    _validate_sample(baseline, minimum_size=2)
    _validate_sample(alternative, minimum_size=2)

    if len(baseline) != len(alternative):
        raise RiskMetricsError("Paired samples must have equal lengths")

    differences = [
        alternative_value - baseline_value
        for baseline_value, alternative_value in zip(
            baseline,
            alternative,
            strict=True,
        )
    ]

    return mean_confidence_interval(
        differences,
        confidence_level,
    )


def summarize_risk(
    paths: Sequence[PathResult],
    config: RiskConfig,
) -> RiskSummary:
    if len(paths) < 2:
        raise RiskMetricsError("Risk aggregation requires at least two paths")

    _validate_confidence_level(config.confidence_level)

    if not config.var_levels:
        raise RiskMetricsError("At least one tail risk level is required")

    for level in config.var_levels:
        _validate_confidence_level(level)

    path_ids = {path.path_id for path in paths}

    if len(path_ids) != len(paths):
        raise RiskMetricsError("Duplicate path identifiers")

    path_count = len(paths)

    bad_debts = [path.terminal_bad_debt for path in paths]

    protocol_losses = [path.protocol_loss for path in paths]

    realized_debts = [path.realized_unrecoverable_debt for path in paths]

    liquidator_profits = [path.cumulative_liquidator_profit for path in paths]

    repayments = [path.cumulative_repayment for path in paths]

    collateral_seized = [path.cumulative_collateral_seized for path in paths]

    liquidation_counts = [float(path.liquidation_count) for path in paths]

    publication_counts = [float(path.oracle_publication_count) for path in paths]

    maximum_staleness = [float(path.maximum_oracle_staleness_seconds) for path in paths]

    for values in (
        bad_debts,
        protocol_losses,
        realized_debts,
        liquidator_profits,
        repayments,
        collateral_seized,
        liquidation_counts,
        publication_counts,
        maximum_staleness,
    ):
        _validate_sample(values, nonnegative=True)

    bad_debt_events = sum(value > 0.0 for value in bad_debts)

    eligible_events = sum(path.ever_liquidation_eligible for path in paths)

    executed_events = sum(path.ever_liquidation_executed for path in paths)

    return RiskSummary(
        path_count=path_count,
        expected_bad_debt=mean_confidence_interval(
            bad_debts,
            config.confidence_level,
            nonnegative=True,
        ),
        bad_debt_probability=probability_confidence_interval(
            bad_debt_events,
            path_count,
            config.confidence_level,
        ),
        liquidation_eligibility_probability=probability_confidence_interval(
            eligible_events,
            path_count,
            config.confidence_level,
        ),
        executed_liquidation_probability=probability_confidence_interval(
            executed_events,
            path_count,
            config.confidence_level,
        ),
        expected_protocol_loss=mean_confidence_interval(
            protocol_losses,
            config.confidence_level,
            nonnegative=True,
        ),
        expected_realized_unrecoverable_debt=mean(realized_debts),
        expected_liquidator_profit=mean(liquidator_profits),
        expected_repayment=mean(repayments),
        expected_collateral_seized=mean(collateral_seized),
        mean_liquidation_count=mean(liquidation_counts),
        mean_oracle_publication_count=mean(publication_counts),
        mean_maximum_oracle_staleness_seconds=mean(maximum_staleness),
        maximum_protocol_loss=max(protocol_losses),
        tail_risk=tuple(
            calculate_tail_risk(
                protocol_losses,
                level,
            )
            for level in config.var_levels
        ),
    )
