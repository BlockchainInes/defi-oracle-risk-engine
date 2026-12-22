import pandas as pd
import streamlit as st
from dashboard.charts import (
    loss_distribution_chart,
    tail_risk_chart,
)
from dashboard.components import (
    MetricSpec,
    RiskStatus,
    format_confidence_interval,
    format_currency,
    format_duration,
    format_health_factor,
    format_integer,
    format_number,
    format_percentage,
    render_header,
    render_metrics,
    render_section,
    render_status,
)

from risk_engine.models import SimulationResult


def render_overview(result: SimulationResult) -> None:
    config = result.config
    summary = result.risk_summary

    render_header(
        "Risk Overview",
        (
            "Quantitative assessment of oracle-dependent liquidation exposure, "
            "credit risk and protocol tail losses."
        ),
    )

    render_status(
        "SIMULATED SCENARIO",
        RiskStatus.NEUTRAL,
    )

    render_section(
        "Executive Risk Summary",
        (
            f"{format_integer(summary.path_count)} simulated paths | "
            f"{format_duration(config.simulation.horizon_seconds)} risk horizon | "
            f"{format_percentage(config.risk.confidence_level, 0)} confidence level"
        ),
    )

    render_metrics(
        (
            MetricSpec(
                label="Expected Protocol Loss",
                value=format_currency(summary.expected_protocol_loss.estimate),
                delta=format_confidence_interval(
                    summary.expected_protocol_loss,
                    currency=True,
                ),
                help_text="Mean terminal protocol loss across simulated paths.",
            ),
            MetricSpec(
                label="Expected Bad Debt",
                value=format_currency(summary.expected_bad_debt.estimate),
                delta=format_confidence_interval(
                    summary.expected_bad_debt,
                    currency=True,
                ),
                help_text="Mean terminal debt not covered by executable collateral.",
            ),
            MetricSpec(
                label="Bad Debt Probability",
                value=format_percentage(summary.bad_debt_probability.estimate),
                delta=format_confidence_interval(
                    summary.bad_debt_probability,
                    percentage=True,
                ),
                help_text="Probability of strictly positive terminal bad debt.",
            ),
            MetricSpec(
                label="Maximum Protocol Loss",
                value=format_currency(summary.maximum_protocol_loss),
                help_text="Largest observed protocol loss across simulated paths.",
            ),
        ),
        columns=4,
    )

    render_section("Liquidation and Credit Risk")

    render_metrics(
        (
            MetricSpec(
                label="Liquidation Eligibility",
                value=format_percentage(summary.liquidation_eligibility_probability.estimate),
                delta=format_confidence_interval(
                    summary.liquidation_eligibility_probability,
                    percentage=True,
                ),
            ),
            MetricSpec(
                label="Executed Liquidation",
                value=format_percentage(summary.executed_liquidation_probability.estimate),
                delta=format_confidence_interval(
                    summary.executed_liquidation_probability,
                    percentage=True,
                ),
            ),
            MetricSpec(
                label="Expected Debt Repayment",
                value=format_currency(summary.expected_repayment),
            ),
            MetricSpec(
                label="Realized Unrecoverable Debt",
                value=format_currency(summary.expected_realized_unrecoverable_debt),
                help_text="Mean outstanding debt after collateral exhaustion.",
            ),
            MetricSpec(
                label="Expected Liquidator Profit",
                value=format_currency(summary.expected_liquidator_profit),
            ),
            MetricSpec(
                label="Expected Collateral Seized",
                value=format_number(summary.expected_collateral_seized, 4),
            ),
            MetricSpec(
                label="Mean Liquidation Count",
                value=format_number(summary.mean_liquidation_count),
            ),
        ),
        columns=4,
    )

    render_section(
        "Tail Risk Exposure",
        "Empirical protocol loss quantiles and expected tail losses.",
    )

    tail_metrics: list[MetricSpec] = []

    for item in sorted(
        summary.tail_risk,
        key=lambda item: item.confidence_level,
    ):
        confidence = format_percentage(item.confidence_level, 0)

        tail_metrics.extend(
            (
                MetricSpec(
                    label=f"VaR {confidence}",
                    value=format_currency(item.value_at_risk),
                    help_text="Empirical protocol loss quantile.",
                ),
                MetricSpec(
                    label=f"ES {confidence}",
                    value=format_currency(item.expected_shortfall),
                    help_text="Mean loss in the corresponding upper tail.",
                ),
            )
        )

    render_metrics(tail_metrics, columns=4)

    left, right = st.columns(2)

    with left:
        st.plotly_chart(
            loss_distribution_chart(result.paths),
            width="stretch",
            key="overview_loss_distribution",
        )

    with right:
        st.plotly_chart(
            tail_risk_chart(summary.tail_risk),
            width="stretch",
            key="overview_tail_risk",
        )

    render_section("Oracle Operational Metrics")

    render_metrics(
        (
            MetricSpec(
                label="Mean Oracle Publications",
                value=format_number(summary.mean_oracle_publication_count),
            ),
            MetricSpec(
                label="Mean Maximum Staleness",
                value=format_duration(summary.mean_maximum_oracle_staleness_seconds),
            ),
            MetricSpec(
                label="Oracle Heartbeat",
                value=format_duration(config.oracle.heartbeat_seconds),
            ),
            MetricSpec(
                label="Publication Delay",
                value=format_duration(config.oracle.publication_delay_seconds),
            ),
        ),
        columns=4,
    )

    render_section("Scenario Configuration")

    collateral_value = config.position.collateral_quantity * config.market.initial_price

    initial_health_factor = (
        collateral_value * config.position.liquidation_threshold / config.position.outstanding_debt
        if config.position.outstanding_debt > 0.0
        else float("inf")
    )

    render_metrics(
        (
            MetricSpec(
                label="Initial Collateral Value",
                value=format_currency(collateral_value),
            ),
            MetricSpec(
                label="Initial Outstanding Debt",
                value=format_currency(config.position.outstanding_debt),
            ),
            MetricSpec(
                label="Initial Health Factor",
                value=format_health_factor(initial_health_factor),
            ),
            MetricSpec(
                label="Annual Market Volatility",
                value=format_percentage(config.market.annual_volatility),
            ),
        ),
        columns=4,
    )

    configuration = pd.DataFrame(
        [
            ("Market Model", config.market.model.value),
            ("Initial Market Price", format_currency(config.market.initial_price)),
            ("Annual Drift", format_percentage(config.market.annual_drift)),
            (
                "Annual Volatility",
                format_percentage(config.market.annual_volatility),
            ),
            ("Jump Intensity", format_number(config.market.jump_intensity)),
            ("Jump Mean", format_percentage(config.market.jump_mean)),
            ("Jump Volatility", format_percentage(config.market.jump_volatility)),
            ("Oracle Heartbeat", format_duration(config.oracle.heartbeat_seconds)),
            (
                "Deviation Threshold",
                format_percentage(config.oracle.deviation_threshold),
            ),
            (
                "Publication Delay",
                format_duration(config.oracle.publication_delay_seconds),
            ),
            (
                "Collateral Quantity",
                format_number(config.position.collateral_quantity, 4),
            ),
            (
                "Liquidation Threshold",
                format_percentage(config.position.liquidation_threshold),
            ),
            (
                "Liquidation Bonus",
                format_percentage(config.position.liquidation_bonus),
            ),
            ("Close Factor", format_percentage(config.position.close_factor)),
            (
                "Execution Discount",
                format_percentage(config.execution.execution_discount),
            ),
            ("Execution Cost", format_currency(config.execution.execution_cost)),
            (
                "Simulation Horizon",
                format_duration(config.simulation.horizon_seconds),
            ),
            (
                "Simulation Time Step",
                format_duration(config.simulation.time_step_seconds),
            ),
            ("Simulation Paths", format_integer(config.simulation.path_count)),
            ("Random Seed", str(config.simulation.seed)),
            (
                "Confidence Level",
                format_percentage(config.risk.confidence_level),
            ),
        ],
        columns=["Parameter", "Value"],
    )

    with st.expander("Full Scenario Parameters", expanded=False):
        st.dataframe(
            configuration,
            hide_index=True,
            width="stretch",
        )

    st.caption(
        "Model-based estimates under synthetic market assumptions. "
        "Results are conditional on the specified scenario and do not "
        "represent live protocol exposure or empirically calibrated forecasts."
    )
