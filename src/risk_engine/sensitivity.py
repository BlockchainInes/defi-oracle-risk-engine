from collections.abc import Sequence
from dataclasses import replace

from risk_engine.models import (
    EngineConfig,
    OracleConfig,
    PairedComparison,
    SensitivityResult,
    SimulationResult,
)
from risk_engine.risk_metrics import mean_confidence_interval
from risk_engine.simulation import run_simulation


def _validate_oracle_policy(policy: OracleConfig) -> None:
    if policy.heartbeat_seconds <= 0:
        raise ValueError("Oracle heartbeat must be positive")

    if not 0.0 < policy.deviation_threshold <= 1.0:
        raise ValueError("Oracle deviation threshold must be in (0, 1]")

    if policy.publication_delay_seconds < 0:
        raise ValueError("Oracle publication delay must be nonnegative")


def _run_policy(
    config: EngineConfig,
    policy: OracleConfig,
) -> SimulationResult:
    _validate_oracle_policy(policy)

    scenario = replace(config, oracle=policy)

    return run_simulation(scenario)


def _summarize_policy(
    result: SimulationResult,
) -> SensitivityResult:
    summary = result.risk_summary

    return SensitivityResult(
        oracle_config=result.config.oracle,
        expected_bad_debt=summary.expected_bad_debt.estimate,
        bad_debt_probability=summary.bad_debt_probability.estimate,
        expected_protocol_loss=summary.expected_protocol_loss.estimate,
        liquidation_eligibility_probability=(summary.liquidation_eligibility_probability.estimate),
        executed_liquidation_probability=(summary.executed_liquidation_probability.estimate),
        mean_oracle_publication_count=summary.mean_oracle_publication_count,
        mean_maximum_oracle_staleness_seconds=(summary.mean_maximum_oracle_staleness_seconds),
        tail_risk=summary.tail_risk,
    )


def run_oracle_sensitivity(
    config: EngineConfig,
    policies: Sequence[OracleConfig],
) -> tuple[SensitivityResult, ...]:
    if not policies:
        raise ValueError("At least one oracle policy is required")

    if len(set(policies)) != len(policies):
        raise ValueError("Oracle policies must be unique")

    for policy in policies:
        _validate_oracle_policy(policy)

    return tuple(_summarize_policy(_run_policy(config, policy)) for policy in policies)


def compare_oracle_policies(
    config: EngineConfig,
    baseline: OracleConfig,
    alternative: OracleConfig,
) -> PairedComparison:
    _validate_oracle_policy(baseline)
    _validate_oracle_policy(alternative)

    baseline_result = _run_policy(config, baseline)
    alternative_result = _run_policy(config, alternative)

    baseline_paths = baseline_result.paths
    alternative_paths = alternative_result.paths

    if len(baseline_paths) != len(alternative_paths):
        raise RuntimeError("Paired simulations have unequal path counts")

    if not baseline_paths:
        raise RuntimeError("Paired simulations contain no paths")

    loss_differences: list[float] = []
    bad_debt_differences: list[float] = []
    liquidation_differences: list[float] = []

    for base_path, alt_path in zip(
        baseline_paths,
        alternative_paths,
        strict=True,
    ):
        if base_path.path_id != alt_path.path_id:
            raise RuntimeError("Paired simulation path identifiers differ")

        if base_path.terminal_market_price != alt_path.terminal_market_price:
            raise RuntimeError("Paired simulation market prices differ")

        loss_differences.append(alt_path.protocol_loss - base_path.protocol_loss)

        bad_debt_differences.append(alt_path.terminal_bad_debt - base_path.terminal_bad_debt)

        liquidation_differences.append(
            float(alt_path.ever_liquidation_executed) - float(base_path.ever_liquidation_executed)
        )

    confidence_level = config.risk.confidence_level

    return PairedComparison(
        baseline=baseline,
        alternative=alternative,
        expected_loss_difference=mean_confidence_interval(
            loss_differences,
            confidence_level,
            nonnegative=False,
        ),
        expected_bad_debt_difference=mean_confidence_interval(
            bad_debt_differences,
            confidence_level,
            nonnegative=False,
        ),
        liquidation_probability_difference=mean_confidence_interval(
            liquidation_differences,
            confidence_level,
            nonnegative=False,
        ),
    )
