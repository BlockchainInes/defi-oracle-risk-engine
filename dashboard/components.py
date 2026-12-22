import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from html import escape
from pathlib import Path

import streamlit as st

from risk_engine.models import ConfidenceInterval


class RiskStatus(StrEnum):
    NEUTRAL = "neutral"
    SUCCESS = "success"
    WARNING = "warning"
    DANGER = "danger"


@dataclass(frozen=True, slots=True)
class MetricSpec:
    label: str
    value: str
    delta: str | None = None
    help_text: str | None = None


def load_styles() -> None:
    stylesheet = Path(__file__).resolve().with_name("styles.css")
    st.markdown(
        f"<style>{stylesheet.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )


def format_currency(
    value: float,
    decimals: int = 2,
) -> str:
    if not math.isfinite(value):
        return "N/A"

    sign = "-" if value < 0.0 else ""

    return f"{sign}${abs(value):,.{decimals}f}"


def format_percentage(
    value: float,
    decimals: int = 2,
) -> str:
    if not math.isfinite(value):
        return "N/A"

    return f"{value:.{decimals}%}"


def format_number(
    value: float,
    decimals: int = 2,
) -> str:
    if not math.isfinite(value):
        return "N/A"

    return f"{value:,.{decimals}f}"


def format_integer(value: int) -> str:
    return f"{value:,}"


def format_duration(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0.0:
        return "N/A"

    if seconds < 60.0:
        return f"{seconds:,.1f} s"

    if seconds < 3600.0:
        return f"{seconds / 60.0:,.1f} min"

    if seconds < 86400.0:
        return f"{seconds / 3600.0:,.1f} h"

    return f"{seconds / 86400.0:,.1f} d"


def format_health_factor(value: float) -> str:
    if value == math.inf:
        return "∞"

    if not math.isfinite(value):
        return "N/A"

    return f"{value:,.4f}"


def format_signed_currency(
    value: float,
    decimals: int = 2,
) -> str:
    if not math.isfinite(value):
        return "N/A"

    if value == 0.0:
        return format_currency(0.0, decimals)

    sign = "+" if value > 0.0 else "-"

    return f"{sign}${abs(value):,.{decimals}f}"


def format_percentage_points(
    value: float,
    decimals: int = 2,
) -> str:
    if not math.isfinite(value):
        return "N/A"

    return f"{value * 100.0:+.{decimals}f} pp"


def format_confidence_interval(
    interval: ConfidenceInterval,
    *,
    percentage: bool = False,
    currency: bool = False,
    decimals: int = 2,
) -> str:
    if percentage and currency:
        raise ValueError("Confidence interval format must be unambiguous")

    if percentage:
        lower = format_percentage(interval.lower, decimals)
        upper = format_percentage(interval.upper, decimals)
    elif currency:
        lower = format_currency(interval.lower, decimals)
        upper = format_currency(interval.upper, decimals)
    else:
        lower = format_number(interval.lower, decimals)
        upper = format_number(interval.upper, decimals)

    confidence = format_percentage(
        interval.confidence_level,
        decimals=0,
    )

    return f"{confidence} CI [{lower}, {upper}]"


def render_header(
    title: str,
    subtitle: str,
    *,
    eyebrow: str = "DEFI ORACLE RISK ENGINE",
) -> None:
    st.markdown(
        (
            '<div class="risk-header">'
            f'<div class="risk-eyebrow">{escape(eyebrow)}</div>'
            f'<h1 class="risk-title">{escape(title)}</h1>'
            f'<div class="risk-subtitle">{escape(subtitle)}</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def render_section(
    title: str,
    description: str | None = None,
) -> None:
    st.markdown(
        f'<h2 class="risk-section-title">{escape(title)}</h2>',
        unsafe_allow_html=True,
    )

    if description:
        st.caption(description)


def render_status(
    label: str,
    status: RiskStatus = RiskStatus.NEUTRAL,
) -> None:
    st.markdown(
        (f'<span class="risk-status risk-status-{status.value}">{escape(label)}</span>'),
        unsafe_allow_html=True,
    )


def render_metrics(
    metrics: Sequence[MetricSpec],
    *,
    columns: int = 4,
) -> None:
    if columns <= 0:
        raise ValueError("Metric column count must be positive")

    if not metrics:
        return

    for offset in range(0, len(metrics), columns):
        batch = metrics[offset : offset + columns]
        layout = st.columns(columns)

        for column, metric in zip(
            layout[: len(batch)],
            batch,
            strict=True,
        ):
            with column:
                st.metric(
                    label=metric.label,
                    value=metric.value,
                    delta=metric.delta,
                    delta_color="off",
                    help=metric.help_text,
                )


def render_notice(
    message: str,
    status: RiskStatus = RiskStatus.NEUTRAL,
) -> None:
    match status:
        case RiskStatus.SUCCESS:
            st.success(message)
        case RiskStatus.WARNING:
            st.warning(message)
        case RiskStatus.DANGER:
            st.error(message)
        case RiskStatus.NEUTRAL:
            st.info(message)


def render_footer(
    text: str = ("DeFi Oracle Risk Engine | Quantitative Risk Analytics | Version 1.0.0"),
) -> None:
    st.markdown(
        f'<div class="risk-footer">{escape(text)}</div>',
        unsafe_allow_html=True,
    )
