import math
from collections.abc import Sequence

import plotly.graph_objects as go

from risk_engine.models import (
    AnalyticalBenchmark,
    ConvergencePoint,
    PathResult,
    SensitivityResult,
    TailRisk,
)

BACKGROUND = "#0B1120"
SURFACE = "#151F32"
BORDER = "#293950"
TEXT = "#E2E8F0"
MUTED = "#94A3B8"
PRIMARY = "#2DD4BF"
SECONDARY = "#7DD3FC"
WARNING = "#FBBF24"
DANGER = "#F87171"
SUCCESS = "#34D399"

PATH_COLORS = (
    "#2DD4BF",
    "#7DD3FC",
    "#818CF8",
    "#C084FC",
    "#FBBF24",
    "#FB923C",
    "#34D399",
    "#F472B6",
)

RISK_COLORSCALE = [
    [0.0, "#134E4A"],
    [0.25, "#0D9488"],
    [0.5, "#FBBF24"],
    [0.75, "#F97316"],
    [1.0, "#DC2626"],
]


def apply_chart_theme(
    figure: go.Figure,
    *,
    title: str,
    x_title: str = "",
    y_title: str = "",
    height: int = 420,
) -> go.Figure:
    figure.update_layout(
        template="plotly_dark",
        title={
            "text": title,
            "x": 0.02,
            "xanchor": "left",
            "font": {
                "size": 17,
                "color": TEXT,
            },
        },
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={
            "family": "Arial, sans-serif",
            "size": 12,
            "color": TEXT,
        },
        height=height,
        margin={
            "l": 70,
            "r": 30,
            "t": 65,
            "b": 65,
        },
        hoverlabel={
            "bgcolor": BACKGROUND,
            "bordercolor": BORDER,
            "font_color": TEXT,
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "font": {
                "size": 11,
                "color": MUTED,
            },
        },
        hovermode="closest",
    )

    figure.update_xaxes(
        title_text=x_title,
        gridcolor=BORDER,
        linecolor=BORDER,
        zerolinecolor=BORDER,
        tickfont={"color": MUTED},
        title_font={"color": MUTED},
        automargin=True,
    )

    figure.update_yaxes(
        title_text=y_title,
        gridcolor=BORDER,
        linecolor=BORDER,
        zerolinecolor=BORDER,
        tickfont={"color": MUTED},
        title_font={"color": MUTED},
        automargin=True,
    )

    return figure


def empty_chart(
    title: str,
    message: str = "No data available",
) -> go.Figure:
    figure = go.Figure()

    figure.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={
            "size": 14,
            "color": MUTED,
        },
    )

    apply_chart_theme(figure, title=title)

    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)

    return figure


def market_oracle_chart(
    path: PathResult,
) -> go.Figure:
    title = "Market, Oracle and Execution Prices"

    if not path.observations:
        return empty_chart(title)

    timestamps = [observation.timestamp / 3600.0 for observation in path.observations]

    figure = go.Figure()

    for name, values, color, dash, shape in (
        (
            "Market Price",
            [observation.market_price for observation in path.observations],
            SECONDARY,
            "solid",
            "linear",
        ),
        (
            "Oracle Price",
            [observation.oracle_price for observation in path.observations],
            PRIMARY,
            "solid",
            "hv",
        ),
        (
            "Execution Price",
            [observation.execution_price for observation in path.observations],
            WARNING,
            "dash",
            "linear",
        ),
    ):
        figure.add_trace(
            go.Scatter(
                x=timestamps,
                y=values,
                name=name,
                mode="lines",
                line={
                    "color": color,
                    "width": 2,
                    "dash": dash,
                    "shape": shape,
                },
                hovertemplate=("%{x:.2f} h<br>$%{y:,.2f}<extra>%{fullData.name}</extra>"),
            )
        )

    figure.update_yaxes(tickprefix="$")

    return apply_chart_theme(
        figure,
        title=title,
        x_title="Elapsed Time (hours)",
        y_title="Price (USD)",
        height=460,
    )


def health_factor_chart(
    path: PathResult,
) -> go.Figure:
    title = "Position Health Factor"

    if not path.observations:
        return empty_chart(title)

    timestamps = [observation.timestamp / 3600.0 for observation in path.observations]

    values = [
        observation.health_factor if math.isfinite(observation.health_factor) else None
        for observation in path.observations
    ]

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=timestamps,
            y=values,
            name="Health Factor",
            mode="lines",
            connectgaps=False,
            line={
                "color": PRIMARY,
                "width": 2,
            },
        )
    )

    liquidations = [
        observation
        for observation in path.observations
        if observation.liquidation_executed and math.isfinite(observation.health_factor)
    ]

    if liquidations:
        figure.add_trace(
            go.Scatter(
                x=[observation.timestamp / 3600.0 for observation in liquidations],
                y=[observation.health_factor for observation in liquidations],
                name="Executed Liquidation",
                mode="markers",
                marker={
                    "color": DANGER,
                    "size": 8,
                    "symbol": "diamond",
                },
            )
        )

    figure.add_hline(
        y=1.0,
        line_color=DANGER,
        line_dash="dash",
        annotation_text="Liquidation Threshold",
        annotation_position="top left",
        annotation_font_color=DANGER,
    )

    return apply_chart_theme(
        figure,
        title=title,
        x_title="Elapsed Time (hours)",
        y_title="Health Factor",
    )


def monte_carlo_paths_chart(
    paths: Sequence[PathResult],
    *,
    max_paths: int = 20,
) -> go.Figure:
    title = "Monte Carlo Market Price Paths"

    if max_paths <= 0:
        raise ValueError("Maximum path count must be positive")

    selected = [path for path in paths if path.observations][:max_paths]

    if not selected:
        return empty_chart(title)

    figure = go.Figure()

    for index, path in enumerate(selected):
        figure.add_trace(
            go.Scatter(
                x=[observation.timestamp / 3600.0 for observation in path.observations],
                y=[observation.market_price for observation in path.observations],
                name=f"Path {path.path_id}",
                mode="lines",
                opacity=0.75,
                line={
                    "color": PATH_COLORS[index % len(PATH_COLORS)],
                    "width": 1.3,
                },
                showlegend=False,
                hovertemplate=("%{x:.2f} h<br>$%{y:,.2f}<extra>%{fullData.name}</extra>"),
            )
        )

    figure.update_yaxes(tickprefix="$")

    return apply_chart_theme(
        figure,
        title=title,
        x_title="Elapsed Time (hours)",
        y_title="Market Price (USD)",
        height=480,
    )


def loss_distribution_chart(
    paths: Sequence[PathResult],
    *,
    bins: int = 50,
) -> go.Figure:
    title = "Protocol Loss Distribution"

    if bins <= 0:
        raise ValueError("Histogram bin count must be positive")

    if not paths:
        return empty_chart(title)

    figure = go.Figure(
        go.Histogram(
            x=[path.protocol_loss for path in paths],
            nbinsx=bins,
            name="Protocol Loss",
            marker={
                "color": PRIMARY,
                "line": {
                    "color": SURFACE,
                    "width": 0.5,
                },
            },
            opacity=0.9,
            hovertemplate=("Loss: $%{x:,.2f}<br>Frequency: %{y}<extra></extra>"),
        )
    )

    figure.update_layout(bargap=0.05)
    figure.update_xaxes(tickprefix="$")

    return apply_chart_theme(
        figure,
        title=title,
        x_title="Protocol Loss (USD)",
        y_title="Path Frequency",
    )


def tail_risk_chart(
    tail_risk: Sequence[TailRisk],
) -> go.Figure:
    title = "Value at Risk and Expected Shortfall"

    if not tail_risk:
        return empty_chart(title)

    ordered = sorted(
        tail_risk,
        key=lambda item: item.confidence_level,
    )

    levels = [f"{item.confidence_level:.2%}" for item in ordered]

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            x=levels,
            y=[item.value_at_risk for item in ordered],
            name="Value at Risk",
            marker_color=SECONDARY,
        )
    )

    figure.add_trace(
        go.Bar(
            x=levels,
            y=[item.expected_shortfall for item in ordered],
            name="Expected Shortfall",
            marker_color=DANGER,
        )
    )

    figure.update_layout(barmode="group")
    figure.update_yaxes(tickprefix="$")

    return apply_chart_theme(
        figure,
        title=title,
        x_title="Confidence Level",
        y_title="Loss (USD)",
    )


def oracle_sensitivity_heatmap(
    results: Sequence[SensitivityResult],
    *,
    metric: str = "expected_protocol_loss",
    publication_delay_seconds: int | None = None,
) -> go.Figure:
    metric_labels = {
        "expected_protocol_loss": "Expected Protocol Loss (USD)",
        "expected_bad_debt": "Expected Bad Debt (USD)",
        "bad_debt_probability": "Bad Debt Probability",
        "liquidation_eligibility_probability": ("Liquidation Eligibility Probability"),
        "executed_liquidation_probability": ("Executed Liquidation Probability"),
        "mean_oracle_publication_count": "Mean Oracle Publications",
        "mean_maximum_oracle_staleness_seconds": ("Mean Maximum Oracle Staleness (seconds)"),
    }

    if metric not in metric_labels:
        raise ValueError(f"Unsupported sensitivity metric: {metric}")

    title = metric_labels[metric]

    if not results:
        return empty_chart(title)

    delays = {result.oracle_config.publication_delay_seconds for result in results}

    if publication_delay_seconds is None:
        if len(delays) != 1:
            raise ValueError("Publication delay must be specified for mixed policies")

        publication_delay_seconds = next(iter(delays))

    selected = [
        result
        for result in results
        if result.oracle_config.publication_delay_seconds == publication_delay_seconds
    ]

    if not selected:
        return empty_chart(title)

    heartbeats = sorted({result.oracle_config.heartbeat_seconds for result in selected})

    deviations = sorted({result.oracle_config.deviation_threshold for result in selected})

    values: dict[tuple[int, float], float] = {}

    for result in selected:
        key = (
            result.oracle_config.heartbeat_seconds,
            result.oracle_config.deviation_threshold,
        )

        if key in values:
            raise ValueError("Duplicate oracle sensitivity policy")

        values[key] = float(getattr(result, metric))

    matrix = [
        [values.get((heartbeat, deviation)) for deviation in deviations] for heartbeat in heartbeats
    ]

    probability_metric = metric.endswith("_probability")

    figure = go.Figure(
        go.Heatmap(
            x=[f"{value:.4%}" for value in deviations],
            y=[f"{value:,}" for value in heartbeats],
            z=matrix,
            colorscale=RISK_COLORSCALE,
            texttemplate=("%{z:.2%}" if probability_metric else "%{z:,.2f}"),
            colorbar={
                "title": {"text": title},
                "tickformat": (".1%" if probability_metric else ",.2f"),
            },
            hoverongaps=False,
            xgap=2,
            ygap=2,
            hovertemplate=(
                "Deviation: %{x}"
                "<br>Heartbeat: %{y} s"
                "<br>Value: "
                + ("%{z:.2%}" if probability_metric else "%{z:,.2f}")
                + "<extra></extra>"
            ),
        )
    )

    return apply_chart_theme(
        figure,
        title=f"{title} | Delay: {publication_delay_seconds} s",
        x_title="Deviation Threshold",
        y_title="Heartbeat (seconds)",
        height=460,
    )


def analytical_validation_chart(
    benchmark: AnalyticalBenchmark,
) -> go.Figure:
    title = "Analytical Barrier Probability Validation"

    intervals = (
        benchmark.discrete_probability,
        benchmark.bridge_probability,
    )

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            x=["Analytical Reference"],
            y=[benchmark.analytical_probability],
            name="Analytical Reference",
            marker_color=SECONDARY,
        )
    )

    figure.add_trace(
        go.Bar(
            x=["Discrete Monitoring", "Brownian Bridge"],
            y=[interval.estimate for interval in intervals],
            name="Monte Carlo Estimate",
            marker_color=[WARNING, PRIMARY],
            error_y={
                "type": "data",
                "symmetric": False,
                "array": [max(0.0, interval.upper - interval.estimate) for interval in intervals],
                "arrayminus": [
                    max(0.0, interval.estimate - interval.lower) for interval in intervals
                ],
                "color": TEXT,
                "thickness": 1.5,
            },
        )
    )

    figure.update_yaxes(
        tickformat=".1%",
        range=[0.0, 1.05],
    )

    return apply_chart_theme(
        figure,
        title=title,
        y_title="Barrier-Hitting Probability",
    )


def convergence_chart(
    results: Sequence[ConvergencePoint],
    *,
    dimension: str = "path_count",
) -> go.Figure:
    if dimension not in {"path_count", "time_step_seconds"}:
        raise ValueError(f"Unsupported convergence dimension: {dimension}")

    path_dimension = dimension == "path_count"

    title = "Path Count Convergence" if path_dimension else "Time Step Convergence"

    if not results:
        return empty_chart(title)

    ordered = sorted(
        results,
        key=lambda item: getattr(item, dimension),
        reverse=not path_dimension,
    )

    x_values = [getattr(item, dimension) for item in ordered]

    figure = go.Figure()

    for name, field, color in (
        (
            "Discrete Absolute Error",
            "discrete_absolute_error",
            WARNING,
        ),
        (
            "Brownian Bridge Absolute Error",
            "bridge_absolute_error",
            PRIMARY,
        ),
        (
            "Discrete Standard Error",
            "discrete_standard_error",
            SECONDARY,
        ),
        (
            "Brownian Bridge Standard Error",
            "bridge_standard_error",
            SUCCESS,
        ),
    ):
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=[getattr(item, field) for item in ordered],
                name=name,
                mode="lines+markers",
                line={
                    "color": color,
                    "width": 2,
                    "dash": ("dash" if field.endswith("standard_error") else "solid"),
                },
                marker={"size": 7},
            )
        )

    figure.update_xaxes(
        type="log",
        autorange=True if path_dimension else "reversed",
    )

    figure.update_yaxes(tickformat=".2%")

    return apply_chart_theme(
        figure,
        title=title,
        x_title=("Number of Paths" if path_dimension else "Time Step (seconds)"),
        y_title="Probability Error",
        height=460,
    )


def oracle_staleness_chart(
    path: PathResult,
) -> go.Figure:
    title = "Oracle Price Staleness"

    if not path.observations:
        return empty_chart(title)

    figure = go.Figure(
        go.Scatter(
            x=[observation.timestamp / 3600.0 for observation in path.observations],
            y=[observation.oracle_staleness_seconds for observation in path.observations],
            name="Oracle Staleness",
            mode="lines",
            line={
                "color": WARNING,
                "width": 2,
            },
            fill="tozeroy",
            fillcolor="rgba(251, 191, 36, 0.10)",
        )
    )

    return apply_chart_theme(
        figure,
        title=title,
        x_title="Elapsed Time (hours)",
        y_title="Staleness (seconds)",
    )


def liquidation_exposure_chart(
    path: PathResult,
) -> go.Figure:
    title = "Collateral and Debt Exposure"

    if not path.observations:
        return empty_chart(title)

    timestamps = [observation.timestamp / 3600.0 for observation in path.observations]

    figure = go.Figure()

    for name, values, color in (
        (
            "Outstanding Debt",
            [observation.outstanding_debt for observation in path.observations],
            SECONDARY,
        ),
        (
            "Executable Collateral Value",
            [
                observation.collateral_quantity * observation.execution_price
                for observation in path.observations
            ],
            PRIMARY,
        ),
        (
            "Economic Bad Debt",
            [observation.economic_bad_debt for observation in path.observations],
            DANGER,
        ),
    ):
        figure.add_trace(
            go.Scatter(
                x=timestamps,
                y=values,
                name=name,
                mode="lines",
                line={
                    "color": color,
                    "width": 2,
                },
                hovertemplate=("%{x:.2f} h<br>$%{y:,.2f}<extra>%{fullData.name}</extra>"),
            )
        )

    figure.update_yaxes(tickprefix="$")

    return apply_chart_theme(
        figure,
        title=title,
        x_title="Elapsed Time (hours)",
        y_title="Exposure (USD)",
        height=460,
    )
