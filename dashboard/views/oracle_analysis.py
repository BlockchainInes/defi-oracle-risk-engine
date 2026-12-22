from dataclasses import replace
from itertools import product

import pandas as pd
import streamlit as st
from dashboard.charts import oracle_sensitivity_heatmap
from dashboard.components import (
    MetricSpec,
    format_confidence_interval,
    format_currency,
    format_integer,
    format_number,
    format_percentage,
    format_percentage_points,
    format_signed_currency,
    render_header,
    render_metrics,
    render_section,
)

from risk_engine.models import (
    EngineConfig,
    OracleConfig,
    PairedComparison,
    SensitivityResult,
)
from risk_engine.sensitivity import (
    compare_oracle_policies,
    run_oracle_sensitivity,
)

METRIC_LABELS = {
    "expected_protocol_loss": "Expected Protocol Loss",
    "expected_bad_debt": "Expected Bad Debt",
    "bad_debt_probability": "Bad Debt Probability",
    "liquidation_eligibility_probability": "Liquidation Eligibility Probability",
    "executed_liquidation_probability": "Executed Liquidation Probability",
    "mean_oracle_publication_count": "Mean Oracle Publications",
    "mean_maximum_oracle_staleness_seconds": "Mean Maximum Oracle Staleness",
}


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_sensitivity(
    config: EngineConfig,
    policies: tuple[OracleConfig, ...],
) -> tuple[SensitivityResult, ...]:
    return run_oracle_sensitivity(config, policies)


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_comparison(
    config: EngineConfig,
    baseline: OracleConfig,
    alternative: OracleConfig,
) -> PairedComparison:
    return compare_oracle_policies(config, baseline, alternative)


def _policy_label(policy: OracleConfig) -> str:
    return (
        f"Heartbeat {policy.heartbeat_seconds:,} s | "
        f"Deviation {policy.deviation_threshold:.4%} | "
        f"Delay {policy.publication_delay_seconds:,} s"
    )


def _build_policies(
    heartbeats: list[int],
    deviations: list[float],
    delays: list[int],
) -> tuple[OracleConfig, ...]:
    return tuple(
        OracleConfig(
            heartbeat_seconds=heartbeat,
            deviation_threshold=deviation,
            publication_delay_seconds=delay,
        )
        for heartbeat, deviation, delay in product(
            sorted(set(heartbeats)),
            sorted(set(deviations)),
            sorted(set(delays)),
        )
    )


def _sensitivity_dataframe(
    results: tuple[SensitivityResult, ...],
) -> pd.DataFrame:
    rows = []

    for result in results:
        policy = result.oracle_config

        rows.append(
            {
                "Heartbeat (s)": policy.heartbeat_seconds,
                "Deviation (%)": policy.deviation_threshold * 100.0,
                "Publication Delay (s)": policy.publication_delay_seconds,
                "Expected Protocol Loss (USD)": result.expected_protocol_loss,
                "Expected Bad Debt (USD)": result.expected_bad_debt,
                "Bad Debt Probability (%)": result.bad_debt_probability * 100.0,
                "Liquidation Eligibility (%)": (result.liquidation_eligibility_probability * 100.0),
                "Executed Liquidation (%)": (result.executed_liquidation_probability * 100.0),
                "Mean Publications": result.mean_oracle_publication_count,
                "Mean Maximum Staleness (s)": (result.mean_maximum_oracle_staleness_seconds),
            }
        )

    return pd.DataFrame(rows)


def _render_baseline(config: EngineConfig) -> None:
    render_section("Baseline Oracle Policy")

    render_metrics(
        (
            MetricSpec(
                "Heartbeat",
                f"{config.oracle.heartbeat_seconds:,} s",
            ),
            MetricSpec(
                "Deviation Threshold",
                format_percentage(
                    config.oracle.deviation_threshold,
                    decimals=4,
                ),
            ),
            MetricSpec(
                "Publication Delay",
                f"{config.oracle.publication_delay_seconds:,} s",
            ),
            MetricSpec(
                "Baseline Simulation Paths",
                format_integer(config.simulation.path_count),
            ),
        )
    )


def _render_policy_controls(
    config: EngineConfig,
) -> tuple[tuple[OracleConfig, ...], int, bool]:
    render_section(
        "Oracle Policy Scenario Grid",
        "Controlled variation of oracle update parameters under common market assumptions.",
    )

    heartbeat_options = sorted(
        {
            60,
            300,
            900,
            1800,
            3600,
            7200,
            14400,
            config.oracle.heartbeat_seconds,
        }
    )

    deviation_options = sorted(
        {
            0.001,
            0.0025,
            0.005,
            0.01,
            0.02,
            0.05,
            config.oracle.deviation_threshold,
        }
    )

    delay_options = sorted(
        {
            0,
            30,
            60,
            120,
            300,
            600,
            config.oracle.publication_delay_seconds,
        }
    )

    default_heartbeat = 900 if config.oracle.heartbeat_seconds != 900 else 3600

    default_deviation = 0.01 if config.oracle.deviation_threshold != 0.01 else 0.005

    with st.form("oracle_sensitivity_configuration"):
        left, middle, right = st.columns(3)

        with left:
            heartbeats = st.multiselect(
                "Heartbeat (seconds)",
                options=heartbeat_options,
                default=sorted(
                    {
                        default_heartbeat,
                        config.oracle.heartbeat_seconds,
                    }
                ),
                format_func=lambda value: f"{value:,} s",
            )

        with middle:
            deviations = st.multiselect(
                "Deviation Threshold",
                options=deviation_options,
                default=sorted(
                    {
                        default_deviation,
                        config.oracle.deviation_threshold,
                    }
                ),
                format_func=lambda value: f"{value:.4%}",
            )

        with right:
            delays = st.multiselect(
                "Publication Delay",
                options=delay_options,
                default=[config.oracle.publication_delay_seconds],
                format_func=lambda value: f"{value:,} s",
            )

        path_count = int(
            st.number_input(
                "Simulation Paths per Policy",
                min_value=1,
                max_value=max(10000, config.simulation.path_count),
                value=min(100, config.simulation.path_count),
                step=50,
            )
        )

        submitted = st.form_submit_button(
            "Run Oracle Sensitivity Analysis",
            type="primary",
        )

    policies = _build_policies(
        heartbeats,
        deviations,
        delays,
    )

    return policies, path_count, submitted


def _render_sensitivity_metrics(
    results: tuple[SensitivityResult, ...],
    path_count: int,
) -> None:
    minimum_loss = min(result.expected_protocol_loss for result in results)

    maximum_loss = max(result.expected_protocol_loss for result in results)

    maximum_bad_debt_probability = max(result.bad_debt_probability for result in results)

    render_metrics(
        (
            MetricSpec(
                "Evaluated Policies",
                format_integer(len(results)),
            ),
            MetricSpec(
                "Paths per Policy",
                format_integer(path_count),
            ),
            MetricSpec(
                "Minimum Expected Loss",
                format_currency(minimum_loss),
            ),
            MetricSpec(
                "Maximum Expected Loss",
                format_currency(maximum_loss),
            ),
            MetricSpec(
                "Expected Loss Range",
                format_currency(maximum_loss - minimum_loss),
            ),
            MetricSpec(
                "Maximum Bad Debt Probability",
                format_percentage(maximum_bad_debt_probability),
            ),
        ),
        columns=3,
    )


def _render_heatmap(
    results: tuple[SensitivityResult, ...],
) -> None:
    render_section(
        "Oracle Sensitivity Heatmap",
        "Risk exposure across heartbeat and deviation configurations.",
    )

    delays = sorted({result.oracle_config.publication_delay_seconds for result in results})

    left, right = st.columns(2)

    with left:
        metric = st.selectbox(
            "Risk Metric",
            options=list(METRIC_LABELS),
            format_func=lambda value: METRIC_LABELS[value],
            key="oracle_heatmap_metric",
        )

    with right:
        delay = st.selectbox(
            "Publication Delay Slice",
            options=delays,
            format_func=lambda value: f"{value:,} s",
            key="oracle_heatmap_delay",
        )

    figure = oracle_sensitivity_heatmap(
        results,
        metric=metric,
        publication_delay_seconds=delay,
    )

    st.plotly_chart(
        figure,
        width="stretch",
        key="oracle_sensitivity_heatmap",
    )


def _render_sensitivity_table(
    results: tuple[SensitivityResult, ...],
) -> None:
    render_section("Quantitative Policy Results")

    dataframe = _sensitivity_dataframe(results)

    st.dataframe(
        dataframe,
        hide_index=True,
        width="stretch",
        column_config={
            "Heartbeat (s)": st.column_config.NumberColumn(
                format="%d",
            ),
            "Deviation (%)": st.column_config.NumberColumn(
                format="%.4f%%",
            ),
            "Publication Delay (s)": st.column_config.NumberColumn(
                format="%d",
            ),
            "Expected Protocol Loss (USD)": (
                st.column_config.NumberColumn(
                    format="$%.2f",
                )
            ),
            "Expected Bad Debt (USD)": st.column_config.NumberColumn(
                format="$%.2f",
            ),
            "Bad Debt Probability (%)": st.column_config.NumberColumn(
                format="%.2f%%",
            ),
            "Liquidation Eligibility (%)": (
                st.column_config.NumberColumn(
                    format="%.2f%%",
                )
            ),
            "Executed Liquidation (%)": (
                st.column_config.NumberColumn(
                    format="%.2f%%",
                )
            ),
            "Mean Publications": st.column_config.NumberColumn(
                format="%.2f",
            ),
            "Mean Maximum Staleness (s)": (
                st.column_config.NumberColumn(
                    format="%.2f",
                )
            ),
        },
    )

    st.download_button(
        "Export Oracle Sensitivity CSV",
        data=dataframe.to_csv(index=False).encode("utf-8"),
        file_name="oracle_sensitivity.csv",
        mime="text/csv",
        key="oracle_sensitivity_download",
    )


def _render_policy_tail_risk(
    results: tuple[SensitivityResult, ...],
) -> None:
    render_section("Policy-Level Tail Risk")

    policies = {_policy_label(result.oracle_config): result for result in results}

    selected = st.selectbox(
        "Oracle Policy",
        options=list(policies),
        key="oracle_tail_risk_policy",
    )

    result = policies[selected]

    rows = [
        {
            "Confidence Level": format_percentage(
                item.confidence_level,
            ),
            "Value at Risk (USD)": item.value_at_risk,
            "Expected Shortfall (USD)": item.expected_shortfall,
        }
        for item in result.tail_risk
    ]

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "Value at Risk (USD)": st.column_config.NumberColumn(
                format="$%.2f",
            ),
            "Expected Shortfall (USD)": st.column_config.NumberColumn(
                format="$%.2f",
            ),
        },
    )


def _render_comparison_result(
    comparison: PairedComparison,
) -> None:
    loss = comparison.expected_loss_difference
    bad_debt = comparison.expected_bad_debt_difference
    liquidation = comparison.liquidation_probability_difference

    render_metrics(
        (
            MetricSpec(
                "Expected Protocol Loss Difference",
                format_signed_currency(loss.estimate),
                help_text=format_confidence_interval(
                    loss,
                    currency=True,
                ),
            ),
            MetricSpec(
                "Expected Bad Debt Difference",
                format_signed_currency(bad_debt.estimate),
                help_text=format_confidence_interval(
                    bad_debt,
                    currency=True,
                ),
            ),
            MetricSpec(
                "Executed Liquidation Difference",
                format_percentage_points(liquidation.estimate),
                help_text=(
                    f"{liquidation.confidence_level:.0%} CI "
                    f"[{format_percentage_points(liquidation.lower)}, "
                    f"{format_percentage_points(liquidation.upper)}]"
                ),
            ),
        ),
        columns=3,
    )

    dataframe = pd.DataFrame(
        [
            {
                "Metric": "Expected Protocol Loss (USD)",
                "Estimate": format_signed_currency(loss.estimate),
                "Lower Bound": format_signed_currency(loss.lower),
                "Upper Bound": format_signed_currency(loss.upper),
                "Confidence Level": format_percentage(
                    loss.confidence_level,
                ),
                "Paired Samples": loss.sample_size,
            },
            {
                "Metric": "Expected Bad Debt (USD)",
                "Estimate": format_signed_currency(bad_debt.estimate),
                "Lower Bound": format_signed_currency(bad_debt.lower),
                "Upper Bound": format_signed_currency(bad_debt.upper),
                "Confidence Level": format_percentage(
                    bad_debt.confidence_level,
                ),
                "Paired Samples": bad_debt.sample_size,
            },
            {
                "Metric": "Executed Liquidation Probability (pp)",
                "Estimate": format_percentage_points(
                    liquidation.estimate,
                ),
                "Lower Bound": format_percentage_points(
                    liquidation.lower,
                ),
                "Upper Bound": format_percentage_points(
                    liquidation.upper,
                ),
                "Confidence Level": format_percentage(
                    liquidation.confidence_level,
                ),
                "Paired Samples": liquidation.sample_size,
            },
        ]
    )

    st.dataframe(
        dataframe,
        hide_index=True,
        width="stretch",
    )

    if loss.upper < 0.0:
        st.success(
            "The estimated expected protocol loss is lower under the "
            "alternative policy, with the paired confidence interval "
            "entirely below zero."
        )
    elif loss.lower > 0.0:
        st.warning(
            "The estimated expected protocol loss is higher under the "
            "alternative policy, with the paired confidence interval "
            "entirely above zero."
        )
    else:
        st.info(
            "The paired confidence interval includes zero. "
            "The estimated loss difference is not statistically "
            "distinguishable from zero at the selected confidence level."
        )


def _render_paired_comparison(
    config: EngineConfig,
    results: tuple[SensitivityResult, ...],
) -> None:
    render_section(
        "Paired Oracle Policy Comparison",
        "Alternative minus baseline under common random numbers.",
    )

    policies = tuple(
        dict.fromkeys(
            (
                config.oracle,
                *(result.oracle_config for result in results),
            )
        )
    )

    if len(policies) < 2:
        st.info("At least two distinct oracle policies are required.")
        return

    with st.form("oracle_paired_comparison"):
        left, right = st.columns(2)

        with left:
            baseline = st.selectbox(
                "Baseline Policy",
                options=policies,
                index=0,
                format_func=_policy_label,
            )

        with right:
            alternative = st.selectbox(
                "Alternative Policy",
                options=policies,
                index=1,
                format_func=_policy_label,
            )

        submitted = st.form_submit_button(
            "Run Paired Policy Comparison",
            type="primary",
        )

    if submitted:
        if baseline == alternative:
            st.warning("Select two distinct oracle policies.")
        else:
            with st.spinner("Evaluating paired oracle policies..."):
                comparison = _cached_comparison(
                    config,
                    baseline,
                    alternative,
                )

            st.session_state["oracle_comparison_result"] = comparison
            st.session_state["oracle_comparison_config"] = config

    comparison = st.session_state.get("oracle_comparison_result")
    comparison_config = st.session_state.get("oracle_comparison_config")

    if isinstance(comparison, PairedComparison) and comparison_config == config:
        st.caption(f"Baseline: {_policy_label(comparison.baseline)}")

        st.caption(f"Alternative: {_policy_label(comparison.alternative)}")

        _render_comparison_result(comparison)


def render_oracle_analysis(config: EngineConfig) -> None:
    render_header(
        "Oracle Risk Analysis",
        (
            "Quantitative assessment of oracle update policies, "
            "publication latency, liquidation exposure and protocol losses."
        ),
    )

    _render_baseline(config)

    policies, path_count, submitted = _render_policy_controls(config)

    if submitted:
        if not policies:
            st.warning("Select at least one value for each oracle policy parameter.")
        elif len(policies) > 48:
            st.warning("The scenario grid exceeds the limit of 48 oracle policies.")
        else:
            scenario_config = replace(
                config,
                simulation=replace(
                    config.simulation,
                    path_count=path_count,
                ),
            )

            with st.spinner(f"Evaluating {len(policies)} oracle policy scenarios..."):
                results = _cached_sensitivity(
                    scenario_config,
                    policies,
                )

            st.session_state["oracle_sensitivity_results"] = results
            st.session_state["oracle_sensitivity_config"] = scenario_config
            st.session_state["oracle_sensitivity_source"] = config
            st.session_state.pop("oracle_comparison_result", None)
            st.session_state.pop("oracle_comparison_config", None)

    results = st.session_state.get("oracle_sensitivity_results")
    scenario_config = st.session_state.get("oracle_sensitivity_config")
    source_config = st.session_state.get("oracle_sensitivity_source")

    if (
        not isinstance(results, tuple)
        or not results
        or not isinstance(scenario_config, EngineConfig)
        or source_config != config
    ):
        st.info("Configure the oracle policy grid and execute the sensitivity analysis.")
        return

    render_section("Scenario Risk Summary")

    st.caption(
        f"Market model: {scenario_config.market.model.value} | "
        f"Annual volatility: "
        f"{format_percentage(scenario_config.market.annual_volatility)} | "
        f"Seed: {scenario_config.simulation.seed} | "
        f"Total simulated paths: "
        f"{format_integer(len(results) * scenario_config.simulation.path_count)}"
    )

    _render_sensitivity_metrics(
        results,
        scenario_config.simulation.path_count,
    )

    _render_heatmap(results)
    _render_sensitivity_table(results)
    _render_policy_tail_risk(results)
    _render_paired_comparison(scenario_config, results)

    render_section("Model Scope")

    st.caption(
        "Synthetic market scenarios with fixed position and execution "
        "assumptions. Oracle publication parameters are scenario inputs, "
        "not verified live feed configurations."
    )

    st.caption(
        "Expected loss estimates remain conditional on the selected "
        "market model, simulation horizon and sample size. "
        f"Confidence level: "
        f"{format_number(scenario_config.risk.confidence_level * 100.0, 0)}%."
    )
