import json
from dataclasses import asdict
from pathlib import Path

import streamlit as st
from dashboard.components import (
    format_currency,
    format_duration,
    format_integer,
    load_styles,
    render_footer,
)
from dashboard.views.monte_carlo import render_monte_carlo
from dashboard.views.oracle_analysis import render_oracle_analysis
from dashboard.views.overview import render_overview
from dashboard.views.risk_reporting import render_risk_reporting
from dashboard.views.validation import render_validation

from risk_engine.config import ConfigurationError, load_config, parse_config
from risk_engine.models import EngineConfig, MarketModel, SimulationResult
from risk_engine.simulation import run_simulation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = PROJECT_ROOT / "configs" / "baseline.json"

NAVIGATION = (
    "Risk Overview",
    "Oracle Risk Analysis",
    "Monte Carlo Simulation",
    "Model Validation",
    "Risk Reporting",
)

MARKET_LABELS = {
    MarketModel.GBM.value: "Geometric Brownian Motion",
    MarketModel.JUMP_DIFFUSION.value: "Merton Jump Diffusion",
}

MAX_SIMULATION_PATH_STEPS = 25_000_000
MAX_RECORDED_PATHS = 20
MAX_RECORDED_OBSERVATIONS = 200_000


@st.cache_data(show_spinner=False, max_entries=4)
def _load_baseline() -> EngineConfig:
    return load_config(BASELINE_PATH)


@st.cache_data(show_spinner=False, max_entries=4)
def _execute_simulation(
    config: EngineConfig,
    observation_path_ids: tuple[int, ...],
) -> SimulationResult:
    return run_simulation(
        config,
        observation_path_ids=observation_path_ids,
    )


def _configuration_payload(
    config: EngineConfig,
) -> dict:
    return json.loads(json.dumps(asdict(config)))


def _initialize_session(
    baseline: EngineConfig,
) -> None:
    if "active_config" not in st.session_state:
        st.session_state["active_config"] = baseline

    if "simulation_result" not in st.session_state:
        st.session_state["simulation_result"] = None

    if "configuration_revision" not in st.session_state:
        st.session_state["configuration_revision"] = 0


def _reset_configuration(
    baseline: EngineConfig,
) -> None:
    st.session_state["active_config"] = baseline
    st.session_state["simulation_result"] = None
    st.session_state["configuration_revision"] += 1


def _widget_key(name: str) -> str:
    revision = st.session_state["configuration_revision"]
    return f"configuration_{revision}_{name}"


def _render_market_configuration(
    config: EngineConfig,
) -> dict:
    market = config.market

    with st.expander("Market Model", expanded=False):
        models = tuple(MARKET_LABELS)

        model = st.selectbox(
            "Stochastic Market Model",
            options=models,
            index=models.index(market.model.value),
            format_func=lambda value: MARKET_LABELS[value],
            key=_widget_key("market_model"),
        )

        initial_price = st.number_input(
            "Initial Market Price (USD)",
            min_value=0.01,
            value=float(market.initial_price),
            step=100.0,
            format="%.2f",
            key=_widget_key("initial_price"),
        )

        annual_drift = st.number_input(
            "Annual Drift (%)",
            value=float(market.annual_drift * 100.0),
            step=1.0,
            format="%.2f",
            key=_widget_key("annual_drift"),
        )

        annual_volatility = st.number_input(
            "Annual Volatility (%)",
            min_value=0.0,
            value=float(market.annual_volatility * 100.0),
            step=5.0,
            format="%.2f",
            key=_widget_key("annual_volatility"),
        )

        jump_intensity = st.number_input(
            "Annual Jump Intensity",
            min_value=0.0,
            value=float(market.jump_intensity),
            step=1.0,
            format="%.2f",
            key=_widget_key("jump_intensity"),
        )

        jump_mean = st.number_input(
            "Mean Log Jump Size",
            value=float(market.jump_mean),
            step=0.01,
            format="%.4f",
            key=_widget_key("jump_mean"),
        )

        jump_volatility = st.number_input(
            "Log Jump Volatility",
            min_value=0.0,
            value=float(market.jump_volatility),
            step=0.01,
            format="%.4f",
            key=_widget_key("jump_volatility"),
        )

        st.caption("Jump parameters apply exclusively to the jump-diffusion model.")

    return {
        "model": model,
        "initial_price": initial_price,
        "annual_drift": annual_drift / 100.0,
        "annual_volatility": annual_volatility / 100.0,
        "jump_intensity": jump_intensity,
        "jump_mean": jump_mean,
        "jump_volatility": jump_volatility,
    }


def _render_oracle_configuration(
    config: EngineConfig,
) -> dict:
    oracle = config.oracle

    with st.expander("Oracle Policy", expanded=False):
        heartbeat = st.number_input(
            "Heartbeat (seconds)",
            min_value=1,
            value=oracle.heartbeat_seconds,
            step=60,
            key=_widget_key("heartbeat"),
        )

        deviation = st.number_input(
            "Deviation Threshold (%)",
            min_value=0.0001,
            max_value=100.0,
            value=float(oracle.deviation_threshold * 100.0),
            step=0.1,
            format="%.4f",
            key=_widget_key("deviation"),
        )

        delay = st.number_input(
            "Publication Delay (seconds)",
            min_value=0,
            value=oracle.publication_delay_seconds,
            step=10,
            key=_widget_key("publication_delay"),
        )

    return {
        "heartbeat_seconds": int(heartbeat),
        "deviation_threshold": deviation / 100.0,
        "publication_delay_seconds": int(delay),
    }


def _render_position_configuration(
    config: EngineConfig,
) -> dict:
    position = config.position

    with st.expander("Collateralized Position", expanded=False):
        collateral = st.number_input(
            "Collateral Quantity",
            min_value=0.0,
            value=float(position.collateral_quantity),
            step=1.0,
            format="%.6f",
            key=_widget_key("collateral"),
        )

        debt = st.number_input(
            "Outstanding Debt (USD)",
            min_value=0.0,
            value=float(position.outstanding_debt),
            step=1000.0,
            format="%.2f",
            key=_widget_key("debt"),
        )

        threshold = st.number_input(
            "Liquidation Threshold (%)",
            min_value=0.01,
            max_value=100.0,
            value=float(position.liquidation_threshold * 100.0),
            step=1.0,
            format="%.2f",
            key=_widget_key("liquidation_threshold"),
        )

        bonus = st.number_input(
            "Liquidation Bonus (%)",
            min_value=0.0,
            value=float(position.liquidation_bonus * 100.0),
            step=0.5,
            format="%.2f",
            key=_widget_key("liquidation_bonus"),
        )

        close_factor = st.number_input(
            "Close Factor (%)",
            min_value=0.01,
            max_value=100.0,
            value=float(position.close_factor * 100.0),
            step=5.0,
            format="%.2f",
            key=_widget_key("close_factor"),
        )

    return {
        "collateral_quantity": collateral,
        "outstanding_debt": debt,
        "liquidation_threshold": threshold / 100.0,
        "liquidation_bonus": bonus / 100.0,
        "close_factor": close_factor / 100.0,
    }


def _render_execution_configuration(
    config: EngineConfig,
) -> dict:
    execution = config.execution

    with st.expander("Liquidation Execution", expanded=False):
        discount = st.number_input(
            "Execution Discount (%)",
            min_value=0.0,
            max_value=99.99,
            value=float(execution.execution_discount * 100.0),
            step=0.1,
            format="%.2f",
            key=_widget_key("execution_discount"),
        )

        cost = st.number_input(
            "Execution Cost (USD)",
            min_value=0.0,
            value=float(execution.execution_cost),
            step=5.0,
            format="%.2f",
            key=_widget_key("execution_cost"),
        )

    return {
        "execution_discount": discount / 100.0,
        "execution_cost": cost,
    }


def _render_simulation_configuration(
    config: EngineConfig,
) -> dict:
    simulation = config.simulation

    with st.expander("Simulation Parameters", expanded=True):
        horizon = st.number_input(
            "Simulation Horizon (seconds)",
            min_value=1,
            value=simulation.horizon_seconds,
            step=3600,
            key=_widget_key("horizon"),
        )

        time_step = st.number_input(
            "Time Step (seconds)",
            min_value=1,
            value=simulation.time_step_seconds,
            step=60,
            key=_widget_key("time_step"),
        )

        path_count = st.number_input(
            "Monte Carlo Paths",
            min_value=2,
            max_value=100000,
            value=simulation.path_count,
            step=500,
            key=_widget_key("path_count"),
        )

        seed = st.number_input(
            "Random Seed",
            min_value=0,
            value=simulation.seed,
            step=1,
            key=_widget_key("seed"),
        )

        if horizon % time_step == 0:
            intervals = horizon // time_step

            st.caption(
                f"Time intervals: {intervals:,} | Path steps: {intervals * path_count:,}"
            )
        else:
            st.warning("The horizon must be divisible by the time step.")

    return {
        "horizon_seconds": int(horizon),
        "time_step_seconds": int(time_step),
        "path_count": int(path_count),
        "seed": int(seed),
    }


def _render_risk_configuration(
    config: EngineConfig,
) -> dict:
    risk = config.risk

    with st.expander("Statistical Risk Parameters", expanded=False):
        confidence = st.number_input(
            "Confidence Level (%)",
            min_value=0.01,
            max_value=99.99,
            value=float(risk.confidence_level * 100.0),
            step=0.5,
            format="%.2f",
            key=_widget_key("confidence_level"),
        )

        default_levels = [level * 100.0 for level in risk.var_levels]

        available_levels = sorted(
            {
                90.0,
                95.0,
                97.5,
                99.0,
                99.5,
                99.9,
                *default_levels,
            }
        )

        var_levels = st.multiselect(
            "VaR and Expected Shortfall Levels (%)",
            options=available_levels,
            default=default_levels,
            key=_widget_key("var_levels"),
        )

    return {
        "confidence_level": confidence / 100.0,
        "var_levels": sorted(level / 100.0 for level in var_levels),
    }


def _validate_workload(
    config: EngineConfig,
) -> None:
    simulation = config.simulation

    if simulation.path_count < 2:
        raise ConfigurationError("Risk aggregation requires at least two simulation paths.")

    intervals = simulation.horizon_seconds // simulation.time_step_seconds

    workload = intervals * simulation.path_count

    if workload > MAX_SIMULATION_PATH_STEPS:
        raise ConfigurationError(
            f"Requested workload: {workload:,} path steps. "
            f"Dashboard limit: {MAX_SIMULATION_PATH_STEPS:,}. "
            "Reduce the path count or increase the time step."
        )


def _observation_path_ids(
    config: EngineConfig,
) -> tuple[int, ...]:
    simulation = config.simulation

    observations_per_path = simulation.horizon_seconds // simulation.time_step_seconds + 1

    observation_capacity = MAX_RECORDED_OBSERVATIONS // observations_per_path

    recorded_paths = min(
        simulation.path_count,
        MAX_RECORDED_PATHS,
        observation_capacity,
    )

    return tuple(range(recorded_paths))


def _render_sidebar(
    baseline: EngineConfig,
) -> str:
    with st.sidebar:
        st.title("DeFi Oracle Risk Engine")

        st.caption("Quantitative Risk Analytics | Version 1.0.0")

        st.divider()

        selected_view = st.radio(
            "Analytics Workspace",
            options=NAVIGATION,
            key="active_view",
        )

        st.divider()

        st.subheader("Scenario Configuration")

        active_config = st.session_state["active_config"]

        with st.form("scenario_configuration"):
            payload = {
                "market": _render_market_configuration(active_config),
                "oracle": _render_oracle_configuration(active_config),
                "position": _render_position_configuration(active_config),
                "execution": _render_execution_configuration(active_config),
                "simulation": _render_simulation_configuration(active_config),
                "risk": _render_risk_configuration(active_config),
            }

            submitted = st.form_submit_button(
                "Apply Scenario Configuration",
                type="primary",
                width="stretch",
            )

        if submitted:
            try:
                candidate = parse_config(payload)
                _validate_workload(candidate)
            except ConfigurationError as exc:
                st.error(str(exc))
            else:
                if candidate != active_config:
                    st.session_state["active_config"] = candidate
                    st.session_state["simulation_result"] = None

                st.success("Scenario configuration applied.")

        st.button(
            "Restore Baseline Configuration",
            key="reset_baseline",
            on_click=_reset_configuration,
            args=(baseline,),
            width="stretch",
        )

        active_config = st.session_state["active_config"]

        st.download_button(
            "Download Active Configuration",
            data=json.dumps(
                _configuration_payload(active_config),
                indent=2,
                sort_keys=True,
            ),
            file_name="scenario-configuration.json",
            mime="application/json",
            key="download_configuration",
            width="stretch",
            on_click="ignore",
        )

        st.divider()

        st.caption(
            "Offline simulation environment. No external market data or blockchain connectivity."
        )

    return selected_view


def _render_active_scenario(
    config: EngineConfig,
) -> None:
    st.caption("ACTIVE SCENARIO")

    columns = st.columns(4)

    columns[0].metric(
        "Market Model",
        MARKET_LABELS[config.market.model.value],
    )

    columns[1].metric(
        "Initial Market Price",
        format_currency(config.market.initial_price),
    )

    columns[2].metric(
        "Simulation Horizon",
        format_duration(config.simulation.horizon_seconds),
    )

    columns[3].metric(
        "Monte Carlo Paths",
        format_integer(config.simulation.path_count),
    )

    st.divider()


def _get_simulation_result(
    config: EngineConfig,
) -> SimulationResult | None:
    existing_result = st.session_state["simulation_result"]

    if existing_result is not None and existing_result.config == config:
        return existing_result

    observation_ids = _observation_path_ids(config)

    st.info(
        "Execute the active scenario to generate quantitative "
        "risk estimates and simulation trajectories."
    )

    st.caption(
        f"Recorded trajectory paths: {len(observation_ids):,} | "
        f"Random seed: {config.simulation.seed:,}"
    )

    if not st.button(
        "Execute Risk Simulation",
        type="primary",
        key="execute_simulation",
    ):
        return None

    try:
        _validate_workload(config)

        with st.spinner("Computing stochastic market scenarios and liquidation exposure..."):
            result = _execute_simulation(
                config,
                observation_ids,
            )

    except (ValueError, ArithmeticError) as exc:
        st.error(f"Simulation execution failed: {exc}")
        return None

    st.session_state["simulation_result"] = result

    return result


def _render_workspace(
    selected_view: str,
    config: EngineConfig,
) -> None:
    if selected_view == "Oracle Risk Analysis":
        render_oracle_analysis(config)
        return

    if selected_view == "Model Validation":
        render_validation(config)
        return

    result = _get_simulation_result(config)

    if result is None:
        return

    left, right = st.columns([3, 1])

    with left:
        st.caption(
            f"Simulation completed | "
            f"{result.risk_summary.path_count:,} paths | "
            f"Seed: {config.simulation.seed:,}"
        )

    with right:
        if st.button(
            "Recompute Scenario",
            key="recompute_scenario",
            width="stretch",
        ):
            _execute_simulation.clear()
            st.session_state["simulation_result"] = None
            st.rerun()

    match selected_view:
        case "Risk Overview":
            render_overview(result)

        case "Monte Carlo Simulation":
            render_monte_carlo(result)

        case "Risk Reporting":
            render_risk_reporting(result)

        case _:
            st.error("Unsupported analytics workspace.")


def main() -> None:
    st.set_page_config(
        page_title="DeFi Oracle Risk Engine",
        page_icon="\U0001F4CA",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    load_styles()

    try:
        baseline = _load_baseline()
    except ConfigurationError as exc:
        st.error(f"Baseline configuration unavailable: {exc}")
        st.stop()
        return

    _initialize_session(baseline)

    selected_view = _render_sidebar(baseline)

    active_config = st.session_state["active_config"]

    _render_active_scenario(active_config)

    _render_workspace(
        selected_view,
        active_config,
    )

    render_footer()


if __name__ == "__main__":
    main()