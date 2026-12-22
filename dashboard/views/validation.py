from math import isqrt

import pandas as pd
import streamlit as st
from dashboard.charts import (
    analytical_validation_chart,
    convergence_chart,
)

from risk_engine.analytical import run_analytical_benchmark
from risk_engine.convergence import (
    run_path_count_convergence,
    run_time_step_convergence,
)
from risk_engine.models import (
    AnalyticalBenchmark,
    ConvergencePoint,
    EngineConfig,
)


@st.cache_data(show_spinner=False, max_entries=16)
def _run_validation(
    initial_price: float,
    barrier_price: float,
    annual_drift: float,
    annual_volatility: float,
    horizon_seconds: int,
    time_step_seconds: int,
    path_count: int,
    seed: int,
    confidence_level: float,
) -> AnalyticalBenchmark:
    return run_analytical_benchmark(
        initial_price=initial_price,
        barrier_price=barrier_price,
        annual_drift=annual_drift,
        annual_volatility=annual_volatility,
        horizon_seconds=horizon_seconds,
        time_step_seconds=time_step_seconds,
        path_count=path_count,
        seed=seed,
        confidence_level=confidence_level,
    )


@st.cache_data(show_spinner=False, max_entries=16)
def _run_convergence(
    initial_price: float,
    barrier_price: float,
    annual_drift: float,
    annual_volatility: float,
    horizon_seconds: int,
    time_step_seconds: int,
    path_counts: tuple[int, ...],
    time_steps: tuple[int, ...],
    path_count: int,
    seed: int,
) -> tuple[tuple[ConvergencePoint, ...], tuple[ConvergencePoint, ...]]:
    path_results = run_path_count_convergence(
        initial_price=initial_price,
        barrier_price=barrier_price,
        annual_drift=annual_drift,
        annual_volatility=annual_volatility,
        horizon_seconds=horizon_seconds,
        time_step_seconds=time_step_seconds,
        path_counts=path_counts,
        seed=seed,
    )

    time_results = run_time_step_convergence(
        initial_price=initial_price,
        barrier_price=barrier_price,
        annual_drift=annual_drift,
        annual_volatility=annual_volatility,
        horizon_seconds=horizon_seconds,
        time_steps_seconds=time_steps,
        path_count=path_count,
        seed=seed,
    )

    return path_results, time_results


def _valid_time_steps(
    horizon_seconds: int,
) -> tuple[int, ...]:
    divisors: set[int] = set()

    for candidate in range(1, isqrt(horizon_seconds) + 1):
        if horizon_seconds % candidate == 0:
            divisors.add(candidate)
            divisors.add(horizon_seconds // candidate)

    return tuple(sorted(divisors))


def _benchmark_table(
    benchmark: AnalyticalBenchmark,
) -> pd.DataFrame:
    rows = []

    for label, interval, error in (
        (
            "Discrete Monte Carlo",
            benchmark.discrete_probability,
            benchmark.discrete_absolute_error,
        ),
        (
            "Brownian Bridge",
            benchmark.bridge_probability,
            benchmark.bridge_absolute_error,
        ),
    ):
        rows.append(
            {
                "Estimator": label,
                "Probability": f"{interval.estimate:.4%}",
                "Lower Bound": f"{interval.lower:.4%}",
                "Upper Bound": f"{interval.upper:.4%}",
                "Confidence Level": f"{interval.confidence_level:.1%}",
                "Absolute Error (pp)": error * 100.0,
                "Reference Within CI": (
                    interval.lower <= benchmark.analytical_probability <= interval.upper
                ),
                "Sample Size": interval.sample_size,
            }
        )

    return pd.DataFrame(rows)


def _convergence_table(
    results: tuple[ConvergencePoint, ...],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Paths": point.path_count,
                "Time Step (s)": point.time_step_seconds,
                "Analytical Probability (%)": point.analytical_probability * 100.0,
                "Discrete Probability (%)": point.discrete_probability * 100.0,
                "Bridge Probability (%)": point.bridge_probability * 100.0,
                "Discrete Error (pp)": point.discrete_absolute_error * 100.0,
                "Bridge Error (pp)": point.bridge_absolute_error * 100.0,
                "Discrete Standard Error (pp)": point.discrete_standard_error * 100.0,
                "Bridge Standard Error (pp)": point.bridge_standard_error * 100.0,
            }
            for point in results
        ]
    )


def render_validation(
    config: EngineConfig,
) -> None:
    st.markdown(
        """
        <div class="risk-header">
            <div class="risk-eyebrow">Quantitative Model Assurance</div>
            <div class="risk-title">Model Validation</div>
            <div class="risk-subtitle">
                Analytical reference verification, stochastic estimation
                accuracy and numerical convergence diagnostics.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Continuous-time GBM reference | Fixed liquidation barrier | "
        "Independent of oracle publication and liquidation execution"
    )

    if config.position.collateral_quantity <= 0.0:
        st.warning("Validation requires positive collateral exposure.")
        return

    if config.position.outstanding_debt <= 0.0:
        st.warning("Validation requires positive outstanding debt.")
        return

    initial_price = config.market.initial_price
    annual_drift = config.market.annual_drift
    annual_volatility = config.market.annual_volatility
    horizon_seconds = config.simulation.horizon_seconds
    seed = config.simulation.seed
    confidence_level = config.risk.confidence_level

    barrier_price = config.position.outstanding_debt / (
        config.position.collateral_quantity * config.position.liquidation_threshold
    )

    columns = st.columns(4)

    columns[0].metric(
        "Initial Market Price",
        f"${initial_price:,.2f}",
    )

    columns[1].metric(
        "Liquidation Barrier",
        f"${barrier_price:,.2f}",
    )

    columns[2].metric(
        "Annual Volatility",
        f"{annual_volatility:.2%}",
    )

    columns[3].metric(
        "Validation Horizon",
        f"{horizon_seconds / 86400:.2f} d",
    )

    st.subheader("Analytical Benchmark Configuration")

    valid_steps = _valid_time_steps(horizon_seconds)

    available_steps = tuple(step for step in valid_steps if horizon_seconds // step <= 2000)

    default_step = min(
        available_steps,
        key=lambda step: abs(step - config.simulation.time_step_seconds),
    )

    left, right = st.columns(2)

    with left:
        path_count = int(
            st.selectbox(
                "Benchmark Path Count",
                options=(1000, 5000, 10000, 25000, 50000, 100000),
                index=2,
                key="validation_path_count",
            )
        )

    with right:
        time_step_seconds = int(
            st.selectbox(
                "Benchmark Time Step (seconds)",
                options=available_steps,
                index=available_steps.index(default_step),
                key="validation_time_step",
            )
        )

    st.caption(
        f"Random seed: {seed:,} | "
        f"Confidence level: {confidence_level:.1%} | "
        f"Annual drift: {annual_drift:.2%} | "
        f"Time intervals: {horizon_seconds // time_step_seconds:,}"
    )

    with st.spinner("Computing analytical validation benchmark..."):
        benchmark = _run_validation(
            initial_price,
            barrier_price,
            annual_drift,
            annual_volatility,
            horizon_seconds,
            time_step_seconds,
            path_count,
            seed,
            confidence_level,
        )

    discrete_delta_pp = 100.0 * (
        benchmark.discrete_probability.estimate - benchmark.analytical_probability
    )

    bridge_delta_pp = 100.0 * (
        benchmark.bridge_probability.estimate - benchmark.analytical_probability
    )

    st.subheader("Analytical Reference and Simulation Estimates")

    columns = st.columns(3)

    columns[0].metric(
        "Analytical Probability",
        f"{benchmark.analytical_probability:.4%}",
    )

    columns[1].metric(
        "Discrete Monte Carlo",
        f"{benchmark.discrete_probability.estimate:.4%}",
        delta=f"{discrete_delta_pp:+.4f} pp",
        delta_color="off",
    )

    columns[2].metric(
        "Brownian Bridge",
        f"{benchmark.bridge_probability.estimate:.4%}",
        delta=f"{bridge_delta_pp:+.4f} pp",
        delta_color="off",
    )

    st.plotly_chart(
        analytical_validation_chart(benchmark),
        width="stretch",
        key="validation_analytical_chart",
    )

    st.subheader("Statistical Estimation Diagnostics")

    st.dataframe(
        _benchmark_table(benchmark),
        hide_index=True,
        width="stretch",
        column_config={
            "Absolute Error (pp)": st.column_config.NumberColumn(
                format="%.6f",
            ),
        },
    )

    left, right = st.columns(2)

    left.metric(
        "Discrete Absolute Error",
        f"{benchmark.discrete_absolute_error * 100:.6f} pp",
    )

    right.metric(
        "Bridge Absolute Error",
        f"{benchmark.bridge_absolute_error * 100:.6f} pp",
    )

    st.caption(
        "Confidence interval inclusion is a statistical diagnostic, "
        "not a deterministic model acceptance criterion."
    )

    st.subheader("Numerical Convergence Analysis")

    convergence_path_counts = st.multiselect(
        "Path Count Grid",
        options=(1000, 5000, 10000, 25000, 50000, 100000),
        default=(1000, 5000, 10000, 25000),
        key="validation_convergence_path_counts",
    )

    preferred_steps = (
        60,
        300,
        600,
        900,
        1800,
        3600,
        7200,
        14400,
    )

    default_steps = [step for step in preferred_steps if step in available_steps]

    if len(default_steps) < 2:
        default_steps = list(available_steps[:4])

    convergence_time_steps = st.multiselect(
        "Time Step Grid (seconds)",
        options=available_steps,
        default=default_steps[:4],
        key="validation_convergence_time_steps",
    )

    convergence_sample_size = int(
        st.selectbox(
            "Time Step Convergence Path Count",
            options=(1000, 5000, 10000, 25000, 50000),
            index=2,
            key="validation_convergence_sample_size",
        )
    )

    if len(convergence_path_counts) < 2:
        st.info("Select at least two distinct path counts.")
        return

    if len(convergence_time_steps) < 2:
        st.info("Select at least two distinct time steps.")
        return

    if not st.checkbox(
        "Execute Convergence Analysis",
        value=False,
        key="validation_execute_convergence",
    ):
        st.caption("Convergence execution is awaiting authorization.")
        return

    with st.spinner("Computing numerical convergence diagnostics..."):
        path_results, time_results = _run_convergence(
            initial_price,
            barrier_price,
            annual_drift,
            annual_volatility,
            horizon_seconds,
            time_step_seconds,
            tuple(sorted(convergence_path_counts)),
            tuple(sorted(convergence_time_steps, reverse=True)),
            convergence_sample_size,
            seed,
        )

    st.subheader("Path Count Convergence")

    st.caption(f"Fixed time step: {time_step_seconds:,} seconds")

    st.plotly_chart(
        convergence_chart(
            path_results,
            dimension="path_count",
        ),
        width="stretch",
        key="validation_path_convergence_chart",
    )

    st.dataframe(
        _convergence_table(path_results),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Time Step Convergence")

    st.caption(f"Fixed sample size: {convergence_sample_size:,} paths")

    st.plotly_chart(
        convergence_chart(
            time_results,
            dimension="time_step_seconds",
        ),
        width="stretch",
        key="validation_time_convergence_chart",
    )

    st.dataframe(
        _convergence_table(time_results),
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "Finite-sample estimation errors need not decrease monotonically. "
        "Brownian bridge correction addresses continuous barrier monitoring "
        "under GBM assumptions."
    )
