import math
from dataclasses import replace

from risk_engine.models import (
    OracleConfig,
    OraclePublication,
    OracleState,
    OracleTrigger,
    PendingPublication,
)


class OracleError(ValueError):
    pass


def _validate_price(price: float) -> None:
    if not math.isfinite(price) or price <= 0.0:
        raise OracleError("Price must be finite and strictly positive")


def _validate_timestamp(timestamp: int) -> None:
    if isinstance(timestamp, bool) or not isinstance(timestamp, int):
        raise OracleError("Timestamp must be an integer")

    if timestamp < 0:
        raise OracleError("Timestamp must be non-negative")


def _validate_config(config: OracleConfig) -> None:
    _validate_timestamp(config.heartbeat_seconds)
    _validate_timestamp(config.publication_delay_seconds)

    if config.heartbeat_seconds <= 0:
        raise OracleError("Heartbeat must be strictly positive")

    if not math.isfinite(config.deviation_threshold) or config.deviation_threshold <= 0.0:
        raise OracleError("Deviation threshold must be finite and strictly positive")


def _validate_state(state: OracleState) -> None:
    _validate_price(state.published_price)
    _validate_timestamp(state.publication_timestamp)

    pending = state.pending_publication

    if pending is None:
        return

    _validate_price(pending.observed_price)
    _validate_timestamp(pending.trigger_timestamp)
    _validate_timestamp(pending.publication_timestamp)

    if pending.trigger_timestamp < state.publication_timestamp:
        raise OracleError("Pending trigger precedes the last publication")

    if pending.publication_timestamp < pending.trigger_timestamp:
        raise OracleError("Pending publication precedes its trigger")


def initialize_oracle(
    initial_price: float,
    timestamp: int = 0,
) -> OracleState:
    _validate_price(initial_price)
    _validate_timestamp(timestamp)

    return OracleState(
        published_price=initial_price,
        publication_timestamp=timestamp,
        pending_publication=None,
    )


def oracle_staleness(
    state: OracleState,
    timestamp: int,
) -> int:
    _validate_timestamp(timestamp)
    _validate_timestamp(state.publication_timestamp)

    if timestamp < state.publication_timestamp:
        raise OracleError("Timestamp precedes the last publication")

    return timestamp - state.publication_timestamp


def relative_deviation(
    market_price: float,
    oracle_price: float,
) -> float:
    _validate_price(market_price)
    _validate_price(oracle_price)

    deviation = abs(market_price - oracle_price) / oracle_price

    if not math.isfinite(deviation):
        raise OracleError("Relative deviation exceeds numeric limits")

    return deviation


def evaluate_trigger(
    config: OracleConfig,
    state: OracleState,
    market_price: float,
    timestamp: int,
) -> OracleTrigger | None:
    _validate_config(config)
    _validate_state(state)
    _validate_price(market_price)

    staleness = oracle_staleness(state, timestamp)

    if state.pending_publication is not None:
        if timestamp < state.pending_publication.trigger_timestamp:
            raise OracleError("Timestamp precedes the pending trigger")

        return None

    heartbeat_triggered = staleness >= config.heartbeat_seconds

    deviation_triggered = (
        relative_deviation(
            market_price,
            state.published_price,
        )
        >= config.deviation_threshold
    )

    if heartbeat_triggered and deviation_triggered:
        return OracleTrigger.COMBINED

    if heartbeat_triggered:
        return OracleTrigger.HEARTBEAT

    if deviation_triggered:
        return OracleTrigger.DEVIATION

    return None


def _publish_pending(
    state: OracleState,
    timestamp: int,
) -> tuple[OracleState, OraclePublication | None]:
    pending = state.pending_publication

    if pending is None:
        return state, None

    if timestamp < pending.publication_timestamp:
        return state, None

    publication = OraclePublication(
        timestamp=timestamp,
        trigger_timestamp=pending.trigger_timestamp,
        price=pending.observed_price,
        trigger=pending.trigger,
    )

    updated_state = OracleState(
        published_price=pending.observed_price,
        publication_timestamp=timestamp,
        pending_publication=None,
    )

    return updated_state, publication


def advance_oracle(
    config: OracleConfig,
    state: OracleState,
    market_price: float,
    timestamp: int,
) -> tuple[OracleState, tuple[OraclePublication, ...]]:
    _validate_config(config)
    _validate_state(state)
    _validate_price(market_price)
    _validate_timestamp(timestamp)

    if timestamp < state.publication_timestamp:
        raise OracleError("Timestamp precedes the last publication")

    pending = state.pending_publication

    if pending is not None and timestamp < pending.trigger_timestamp:
        raise OracleError("Timestamp precedes the pending trigger")

    publications: list[OraclePublication] = []

    state, publication = _publish_pending(
        state,
        timestamp,
    )

    if publication is not None:
        publications.append(publication)

    trigger = evaluate_trigger(
        config,
        state,
        market_price,
        timestamp,
    )

    if trigger is None:
        return state, tuple(publications)

    pending = PendingPublication(
        trigger_timestamp=timestamp,
        publication_timestamp=(timestamp + config.publication_delay_seconds),
        observed_price=market_price,
        trigger=trigger,
    )

    state = replace(
        state,
        pending_publication=pending,
    )

    state, publication = _publish_pending(
        state,
        timestamp,
    )

    if publication is not None:
        publications.append(publication)

    return state, tuple(publications)
