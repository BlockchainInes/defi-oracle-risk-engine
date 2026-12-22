import pandas as pd
import streamlit as st
from dashboard.charts import (
    health_factor_chart,
    liquidation_exposure_chart,
    loss_distribution_chart,
    market_oracle_chart,
    monte_carlo_paths_chart,
    oracle_staleness_chart,
    tail_risk_chart,
)

from risk_engine.models import EngineConfig, PathResult, SimulationResult
from risk_engine.simulation import simulate_path


@st.cache_data(show_spinner=False, max_entries=32)
def _load_observed_path(
    config: EngineConfig,
    path_id: int,
) -> PathResult:
    return simulate_path(
        config,
        path_id,
        record_observations=True,
    )


def _resolve_path(
    config: EngineConfig,
    path: PathResult,
) -> PathResult:
    if path.observations:
        return path

    return _load_observed_path(config, path.path_id)


def _confidence_table(
    result: SimulationResult,
) -> pd.DataFrame:
    summary = result.risk_summary

    rows = []

    for label, interval, probability in (
        (
            "Expected Protocol Loss",
            summary.expected_protocol_loss,
            False,
        ),
        (
            "Expected Bad Debt",
            summary.expected_bad_debt,
            False,
        ),
        (
            "Bad Debt Probability",
            summary.bad_debt_probability,
            True,
        ),
        (
            "Liquidation Eligibility Probability",
            summary.liquidation_eligibility_probability,
            True,
        ),
        (
            "Executed Liquidation Probability",
            summary.executed_liquidation_probability,
            True,
        ),
    ):
        value_format = ".2%" if probability else ",.2f"
        prefix = "" if probability else "$"

        rows.append(
            {
                "Risk Metric": label,
                "Estimate": f"{prefix}{interval.estimate:{value_format}}",
                "Lower Bound": f"{prefix}{interval.lower:{value_format}}",
                "Upper Bound": f"{prefix}{interval.upper:{value_format}}",
                "Confidence Level": f"{interval.confidence_level:.1%}",
                "Sample Size": interval.sample_size,
            }
        )

    return pd.DataFrame(rows)


def _path_table(
    paths: tuple[PathResult, ...],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Path ID": path.path_id,
                "Terminal Market Price": path.terminal_market_price,
                "Terminal Oracle Price": path.terminal_oracle_price,
                "Terminal Debt": path.terminal_debt,
                "Protocol Loss": path.protocol_loss,
                "Liquidations": path.liquidation_count,
                "Oracle Publications": path.oracle_publication_count,
                "Maximum Staleness (s)": path.maximum_oracle_staleness_seconds,
            }
            for path in paths
        ]
    )


def render_monte_carlo(
    result: SimulationResult,
) -> None:
    st.markdown(
        """
        <div class="risk-header">
            <div class="risk-eyebrow">Stochastic Risk Analytics</div>
            <div class="risk-title">Monte Carlo Simulation</div>
            <div class="risk-subtitle">
                Market dynamics, liquidation trajectories,
                protocol loss distributions and statistical uncertainty.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not result.paths:
        st.info("No simulation paths available.")
        return

    config = result.config
    summary = result.risk_summary

    columns = st.columns(4)

    columns[0].metric(
        "Simulated Paths",
        f"{summary.path_count:,}",
    )

    columns[1].metric(
        "Expected Protocol Loss",
        f"${summary.expected_protocol_loss.estimate:,.2f}",
    )

    columns[2].metric(
        "Maximum Protocol Loss",
        f"${summary.maximum_protocol_loss:,.2f}",
    )

    columns[3].metric(
        "Executed Liquidation Probability",
        f"{summary.executed_liquidation_probability.estimate:.2%}",
    )

    st.subheader("Simulation Parameters")

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Market Model": config.market.model.value,
                    "Initial Price (USD)": config.market.initial_price,
                    "Annual Volatility": f"{config.market.annual_volatility:.2%}",
                    "Horizon (hours)": config.simulation.horizon_seconds / 3600,
                    "Time Step (seconds)": config.simulation.time_step_seconds,
                    "Random Seed": config.simulation.seed,
                }
            ]
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Market Price Trajectories")

    maximum_paths = min(20, len(result.paths))

    displayed_paths = st.selectbox(
        "Displayed Market Paths",
        options=list(range(1, maximum_paths + 1)),
        index=min(7, maximum_paths - 1),
        key="mc_displayed_paths",
    )

    with st.spinner("Resolving market trajectories..."):
        observed_paths = tuple(
            _resolve_path(config, path) for path in result.paths[:displayed_paths]
        )

    st.plotly_chart(
        monte_carlo_paths_chart(
            observed_paths,
            max_paths=displayed_paths,
        ),
        width="stretch",
        key="mc_market_trajectories",
    )

    st.caption(
        "Displayed trajectories represent a deterministic subset of the simulation population."
    )

    st.subheader("Protocol Loss and Tail Risk")

    left, right = st.columns(2)

    with left:
        st.plotly_chart(
            loss_distribution_chart(result.paths),
            width="stretch",
            key="mc_loss_distribution",
        )

    with right:
        st.plotly_chart(
            tail_risk_chart(summary.tail_risk),
            width="stretch",
            key="mc_tail_risk",
        )

    st.subheader("Statistical Confidence Intervals")

    st.dataframe(
        _confidence_table(result),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Individual Path Analysis")

    paths_by_id = {path.path_id: path for path in result.paths}

    selection_mode = st.radio(
        "Path Selection",
        options=(
            "Path Identifier",
            "Maximum Protocol Loss",
            "Maximum Oracle Staleness",
            "Maximum Liquidation Count",
        ),
        horizontal=True,
        key="mc_selection_mode",
    )

    match selection_mode:
        case "Maximum Protocol Loss":
            selected = max(
                result.paths,
                key=lambda path: path.protocol_loss,
            )
        case "Maximum Oracle Staleness":
            selected = max(
                result.paths,
                key=lambda path: path.maximum_oracle_staleness_seconds,
            )
        case "Maximum Liquidation Count":
            selected = max(
                result.paths,
                key=lambda path: path.liquidation_count,
            )
        case _:
            selected_id = st.selectbox(
                "Path Identifier",
                options=sorted(paths_by_id),
                key="mc_selected_path",
            )

            selected = paths_by_id[selected_id]

    with st.spinner("Resolving selected path..."):
        path = _resolve_path(config, selected)

    st.caption(f"Selected Path: {path.path_id}")

    path_metrics = st.columns(4)

    path_metrics[0].metric(
        "Terminal Market Price",
        f"${path.terminal_market_price:,.2f}",
    )

    path_metrics[1].metric(
        "Terminal Protocol Loss",
        f"${path.protocol_loss:,.2f}",
    )

    path_metrics[2].metric(
        "Executed Liquidations",
        f"{path.liquidation_count:,}",
    )

    path_metrics[3].metric(
        "Maximum Oracle Staleness",
        f"{path.maximum_oracle_staleness_seconds:,} s",
    )

    st.plotly_chart(
        market_oracle_chart(path),
        width="stretch",
        key="mc_market_oracle",
    )

    left, right = st.columns(2)

    with left:
        st.plotly_chart(
            health_factor_chart(path),
            width="stretch",
            key="mc_health_factor",
        )

    with right:
        st.plotly_chart(
            oracle_staleness_chart(path),
            width="stretch",
            key="mc_oracle_staleness",
        )

    st.plotly_chart(
        liquidation_exposure_chart(path),
        width="stretch",
        key="mc_liquidation_exposure",
    )

    st.subheader("Simulation Path Results")

    st.dataframe(
        _path_table(result.paths),
        hide_index=True,
        width="stretch",
        height=420,
        column_config={
            "Terminal Market Price": st.column_config.NumberColumn(
                format="dollar",
            ),
            "Terminal Oracle Price": st.column_config.NumberColumn(
                format="dollar",
            ),
            "Terminal Debt": st.column_config.NumberColumn(
                format="dollar",
            ),
            "Protocol Loss": st.column_config.NumberColumn(
                format="dollar",
            ),
        },
    )
