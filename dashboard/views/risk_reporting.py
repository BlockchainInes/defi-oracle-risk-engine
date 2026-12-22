from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import streamlit as st
from dashboard.charts import tail_risk_chart
from dashboard.components import (
    format_currency,
    format_duration,
    format_integer,
    format_number,
    format_percentage,
    render_header,
    render_section,
)

from risk_engine.models import ConfidenceInterval, SimulationResult
from risk_engine.reporting import (
    JsonObject,
    build_simulation_report,
    export_path_observations_csv,
    export_path_results_csv,
    export_risk_summary_csv,
    export_tail_risk_csv,
    report_to_json,
)


def _interval_row(
    label: str,
    interval: ConfidenceInterval,
    *,
    percentage: bool = False,
) -> dict[str, str | int]:
    formatter = format_percentage if percentage else format_currency

    return {
        "Risk Metric": label,
        "Estimate": formatter(interval.estimate),
        "Lower Bound": formatter(interval.lower),
        "Upper Bound": formatter(interval.upper),
        "Confidence Level": format_percentage(interval.confidence_level),
        "Sample Size": interval.sample_size,
    }


def _risk_estimates_table(
    result: SimulationResult,
) -> pd.DataFrame:
    summary = result.risk_summary

    return pd.DataFrame(
        [
            _interval_row(
                "Expected Protocol Loss",
                summary.expected_protocol_loss,
            ),
            _interval_row(
                "Expected Bad Debt",
                summary.expected_bad_debt,
            ),
            _interval_row(
                "Bad Debt Probability",
                summary.bad_debt_probability,
                percentage=True,
            ),
            _interval_row(
                "Liquidation Eligibility Probability",
                summary.liquidation_eligibility_probability,
                percentage=True,
            ),
            _interval_row(
                "Executed Liquidation Probability",
                summary.executed_liquidation_probability,
                percentage=True,
            ),
        ]
    )


def _operational_metrics_table(
    result: SimulationResult,
) -> pd.DataFrame:
    summary = result.risk_summary

    rows = [
        (
            "Maximum Protocol Loss",
            format_currency(summary.maximum_protocol_loss),
        ),
        (
            "Expected Realized Unrecoverable Debt",
            format_currency(summary.expected_realized_unrecoverable_debt),
        ),
        (
            "Expected Liquidator Profit",
            format_currency(summary.expected_liquidator_profit),
        ),
        (
            "Expected Debt Repayment",
            format_currency(summary.expected_repayment),
        ),
        (
            "Expected Collateral Seized",
            format_number(summary.expected_collateral_seized, 6),
        ),
        (
            "Mean Liquidation Count",
            format_number(summary.mean_liquidation_count, 4),
        ),
        (
            "Mean Oracle Publication Count",
            format_number(summary.mean_oracle_publication_count, 2),
        ),
        (
            "Mean Maximum Oracle Staleness",
            format_duration(summary.mean_maximum_oracle_staleness_seconds),
        ),
    ]

    return pd.DataFrame(
        rows,
        columns=["Risk Metric", "Value"],
    )


def _tail_risk_table(
    result: SimulationResult,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Confidence Level": format_percentage(item.confidence_level),
                "Value at Risk (USD)": item.value_at_risk,
                "Expected Shortfall (USD)": item.expected_shortfall,
            }
            for item in result.risk_summary.tail_risk
        ]
    )


def _configuration_table(
    result: SimulationResult,
) -> pd.DataFrame:
    config = result.config

    rows = [
        ("Market", "Model", config.market.model.value),
        (
            "Market",
            "Initial Price",
            format_currency(config.market.initial_price),
        ),
        (
            "Market",
            "Annual Drift",
            format_percentage(config.market.annual_drift),
        ),
        (
            "Market",
            "Annual Volatility",
            format_percentage(config.market.annual_volatility),
        ),
        (
            "Market",
            "Jump Intensity",
            format_number(config.market.jump_intensity, 4),
        ),
        (
            "Market",
            "Jump Mean",
            format_number(config.market.jump_mean, 4),
        ),
        (
            "Market",
            "Jump Volatility",
            format_number(config.market.jump_volatility, 4),
        ),
        (
            "Oracle",
            "Heartbeat",
            format_duration(config.oracle.heartbeat_seconds),
        ),
        (
            "Oracle",
            "Deviation Threshold",
            format_percentage(config.oracle.deviation_threshold),
        ),
        (
            "Oracle",
            "Publication Delay",
            format_duration(config.oracle.publication_delay_seconds),
        ),
        (
            "Position",
            "Collateral Quantity",
            format_number(config.position.collateral_quantity, 6),
        ),
        (
            "Position",
            "Outstanding Debt",
            format_currency(config.position.outstanding_debt),
        ),
        (
            "Position",
            "Liquidation Threshold",
            format_percentage(config.position.liquidation_threshold),
        ),
        (
            "Position",
            "Liquidation Bonus",
            format_percentage(config.position.liquidation_bonus),
        ),
        (
            "Position",
            "Close Factor",
            format_percentage(config.position.close_factor),
        ),
        (
            "Execution",
            "Execution Discount",
            format_percentage(config.execution.execution_discount),
        ),
        (
            "Execution",
            "Execution Cost",
            format_currency(config.execution.execution_cost),
        ),
        (
            "Simulation",
            "Horizon",
            format_duration(config.simulation.horizon_seconds),
        ),
        (
            "Simulation",
            "Time Step",
            format_duration(config.simulation.time_step_seconds),
        ),
        (
            "Simulation",
            "Path Count",
            format_integer(config.simulation.path_count),
        ),
        (
            "Simulation",
            "Random Seed",
            format_integer(config.simulation.seed),
        ),
        (
            "Risk",
            "Confidence Level",
            format_percentage(config.risk.confidence_level),
        ),
        (
            "Risk",
            "VaR Confidence Levels",
            ", ".join(format_percentage(level) for level in config.risk.var_levels),
        ),
    ]

    return pd.DataFrame(
        rows,
        columns=["Category", "Parameter", "Value"],
    )


def _metadata_table(
    report: JsonObject,
) -> pd.DataFrame:
    rows = [
        {
            "Parameter": "Report Schema Version",
            "Value": str(report["schema_version"]),
        },
        {
            "Parameter": "Report Type",
            "Value": str(report["report_type"]),
        },
    ]

    metadata = report["reproducibility"]

    if isinstance(metadata, dict):
        rows.extend(
            {
                "Parameter": key.replace("_", " ").title(),
                "Value": str(value),
            }
            for key, value in metadata.items()
        )

    return pd.DataFrame(rows)


def _csv_payload(
    result: SimulationResult,
    exporter: Callable[[SimulationResult, str | Path], Path],
    filename: str,
) -> bytes:
    with TemporaryDirectory(prefix="defi-oracle-risk-") as directory:
        destination = Path(directory) / filename
        exported_file = exporter(result, destination)
        return exported_file.read_bytes()


def _render_csv_download(
    result: SimulationResult,
    exporter: Callable[[SimulationResult, str | Path], Path],
    *,
    label: str,
    filename: str,
    key: str,
) -> None:
    st.download_button(
        label=label,
        data=_csv_payload(result, exporter, filename),
        file_name=filename,
        mime="text/csv",
        key=key,
        width="stretch",
        on_click="ignore",
    )


def _render_risk_summary(
    result: SimulationResult,
) -> None:
    summary = result.risk_summary

    render_section(
        "Executive Risk Summary",
        "Aggregate exposure and protocol loss estimates.",
    )

    columns = st.columns(4)

    columns[0].metric(
        "Expected Protocol Loss",
        format_currency(summary.expected_protocol_loss.estimate),
    )

    columns[1].metric(
        "Expected Bad Debt",
        format_currency(summary.expected_bad_debt.estimate),
    )

    columns[2].metric(
        "Bad Debt Probability",
        format_percentage(summary.bad_debt_probability.estimate),
    )

    columns[3].metric(
        "Executed Liquidation Probability",
        format_percentage(summary.executed_liquidation_probability.estimate),
    )

    st.caption(
        f"Simulation paths: {summary.path_count:,} | "
        f"Confidence level: {result.config.risk.confidence_level:.1%} | "
        "Reporting currency: USD"
    )

    render_section("Statistical Risk Estimates")

    st.dataframe(
        _risk_estimates_table(result),
        hide_index=True,
        width="stretch",
    )

    render_section("Operational Risk Metrics")

    st.dataframe(
        _operational_metrics_table(result),
        hide_index=True,
        width="stretch",
    )


def _render_tail_risk(
    result: SimulationResult,
) -> None:
    render_section(
        "Tail Risk Analysis",
        "Empirical protocol loss quantiles and expected tail losses.",
    )

    st.plotly_chart(
        tail_risk_chart(result.risk_summary.tail_risk),
        width="stretch",
        key="reporting_tail_risk_chart",
    )

    st.dataframe(
        _tail_risk_table(result),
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


def _render_report_exports(
    result: SimulationResult,
    summary_report: JsonObject,
) -> None:
    render_section(
        "Report Export",
        "Structured JSON reports and machine-readable CSV datasets.",
    )

    observation_count = sum(len(path.observations) for path in result.paths)

    has_observations = observation_count > 0

    st.caption(
        f"Available path records: {len(result.paths):,} | "
        f"Recorded observations: {observation_count:,}"
    )

    include_paths = st.checkbox(
        "Include Individual Path Results in JSON",
        value=False,
        key="reporting_include_paths",
    )

    include_observations = st.checkbox(
        "Include Path Observations in JSON",
        value=False,
        disabled=not include_paths or not has_observations,
        key="reporting_include_observations",
    )

    effective_observations = include_paths and has_observations and include_observations

    if include_paths:
        report = build_simulation_report(
            result,
            include_paths=True,
            include_observations=effective_observations,
        )
    else:
        report = summary_report

    json_payload = report_to_json(report).encode("utf-8")

    st.download_button(
        label="Download JSON Risk Report",
        data=json_payload,
        file_name="defi-oracle-risk-report.json",
        mime="application/json",
        key="reporting_json_download",
        width="stretch",
        on_click="ignore",
    )

    st.caption(f"JSON report size: {len(json_payload) / 1024:,.2f} KiB")

    left, right = st.columns(2)

    with left:
        _render_csv_download(
            result,
            export_risk_summary_csv,
            label="Download Risk Summary CSV",
            filename="risk-summary.csv",
            key="reporting_risk_summary_csv",
        )

    with right:
        _render_csv_download(
            result,
            export_tail_risk_csv,
            label="Download Tail Risk CSV",
            filename="tail-risk.csv",
            key="reporting_tail_risk_csv",
        )

    if result.paths:
        _render_csv_download(
            result,
            export_path_results_csv,
            label="Download Path Results CSV",
            filename="path-results.csv",
            key="reporting_path_results_csv",
        )

    if has_observations:
        if st.checkbox(
            "Prepare Path Observations CSV",
            value=False,
            key="reporting_prepare_observations",
        ):
            with st.spinner("Preparing observation dataset..."):
                _render_csv_download(
                    result,
                    export_path_observations_csv,
                    label="Download Path Observations CSV",
                    filename="path-observations.csv",
                    key="reporting_path_observations_csv",
                )
    else:
        st.caption(
            "Path observation export is unavailable for simulations without recorded observations."
        )

    with st.expander("JSON Summary Preview", expanded=False):
        st.code(
            report_to_json(summary_report),
            language="json",
        )


def render_risk_reporting(
    result: SimulationResult,
) -> None:
    render_header(
        "Risk Reporting",
        (
            "Quantitative risk disclosure, statistical estimates, "
            "structured exports and reproducibility metadata."
        ),
        eyebrow="RISK INTELLIGENCE AND REPORTING",
    )

    st.caption(
        "Simulation-based risk estimates | Synthetic market scenarios | "
        "Reproducible reporting framework"
    )

    summary_report = build_simulation_report(result)

    _render_risk_summary(result)
    _render_tail_risk(result)

    render_section("Simulation Configuration")

    with st.expander(
        "Market, Oracle, Position and Execution Parameters",
        expanded=False,
    ):
        st.dataframe(
            _configuration_table(result),
            hide_index=True,
            width="stretch",
        )

    render_section("Reproducibility Metadata")

    st.dataframe(
        _metadata_table(summary_report),
        hide_index=True,
        width="stretch",
    )

    _render_report_exports(result, summary_report)

    st.caption(
        "Reports reflect the active simulation configuration. "
        "Risk estimates are conditional on model assumptions and "
        "do not represent empirically calibrated loss forecasts."
    )
