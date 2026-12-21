import math
from dataclasses import replace

import pytest

from risk_engine.models import (
    OracleConfig,
    OraclePublication,
    OracleState,
    OracleTrigger,
    PendingPublication,
)
from risk_engine.oracle import (
    OracleError,
    advance_oracle,
    evaluate_trigger,
    initialize_oracle,
    oracle_staleness,
    relative_deviation,
)


@pytest.fixture
def config() -> OracleConfig:
    return OracleConfig(
        heartbeat_seconds=3600,
        deviation_threshold=0.01,
        publication_delay_seconds=60,
    )


@pytest.fixture
def state() -> OracleState:
    return initialize_oracle(100.0)


@pytest.mark.parametrize(
    "price",
    [0.0, -1.0, -100.0, math.nan, math.inf, -math.inf],
)
def test_initialize_rejects_invalid_price(price):
    with pytest.raises(OracleError, match="Price must be finite"):
        initialize_oracle(price)


@pytest.mark.parametrize(
    "timestamp",
    [True, False, 1.5, "60", None],
)
def test_initialize_rejects_non_integer_timestamp(timestamp):
    with pytest.raises(OracleError, match="Timestamp must be an integer"):
        initialize_oracle(100.0, timestamp)


@pytest.mark.parametrize("timestamp", [-1, -60, -3600])
def test_initialize_rejects_negative_timestamp(timestamp):
    with pytest.raises(OracleError, match="Timestamp must be non-negative"):
        initialize_oracle(100.0, timestamp)


@pytest.mark.parametrize(
    ("price", "timestamp"),
    [(100.0, 0), (3000.0, 60), (0.001, 3600)],
)
def test_initialize_oracle(price, timestamp):
    result = initialize_oracle(price, timestamp)

    assert result.published_price == price
    assert result.publication_timestamp == timestamp
    assert result.pending_publication is None


@pytest.mark.parametrize(
    ("publication_timestamp", "timestamp", "expected"),
    [(0, 0, 0), (0, 60, 60), (60, 3600, 3540), (3600, 3600, 0)],
)
def test_oracle_staleness(publication_timestamp, timestamp, expected):
    state = initialize_oracle(100.0, publication_timestamp)

    assert oracle_staleness(state, timestamp) == expected


def test_staleness_rejects_timestamp_before_publication():
    state = initialize_oracle(100.0, 60)

    with pytest.raises(OracleError, match="Timestamp precedes the last publication"):
        oracle_staleness(state, 59)


@pytest.mark.parametrize("timestamp", [True, 1.5, -1])
def test_staleness_rejects_invalid_timestamp(state, timestamp):
    with pytest.raises(OracleError):
        oracle_staleness(state, timestamp)


def test_staleness_rejects_invalid_publication_timestamp():
    state = OracleState(100.0, -1)

    with pytest.raises(OracleError, match="Timestamp must be non-negative"):
        oracle_staleness(state, 60)


@pytest.mark.parametrize(
    ("market_price", "oracle_price", "expected"),
    [
        (100.0, 100.0, 0.0),
        (101.0, 100.0, 0.01),
        (99.0, 100.0, 0.01),
        (110.0, 100.0, 0.10),
        (90.0, 100.0, 0.10),
        (200.0, 100.0, 1.0),
        (50.0, 100.0, 0.50),
        (3000.0, 2500.0, 0.20),
    ],
)
def test_relative_deviation(market_price, oracle_price, expected):
    assert relative_deviation(market_price, oracle_price) == pytest.approx(expected)


@pytest.mark.parametrize(
    "price",
    [0.0, -1.0, math.nan, math.inf, -math.inf],
)
def test_relative_deviation_rejects_invalid_market_price(price):
    with pytest.raises(OracleError, match="Price must be finite"):
        relative_deviation(price, 100.0)


@pytest.mark.parametrize(
    "price",
    [0.0, -1.0, math.nan, math.inf, -math.inf],
)
def test_relative_deviation_rejects_invalid_oracle_price(price):
    with pytest.raises(OracleError, match="Price must be finite"):
        relative_deviation(100.0, price)


def test_relative_deviation_rejects_numeric_overflow():
    with pytest.raises(OracleError, match="Relative deviation exceeds numeric limits"):
        relative_deviation(1e308, 1e-308)


@pytest.mark.parametrize(
    ("market_price", "timestamp", "expected"),
    [
        (100.0, 0, None),
        (100.0, 3599, None),
        (100.5, 3599, None),
        (99.5, 3599, None),
        (100.0, 3600, OracleTrigger.HEARTBEAT),
        (100.0, 7200, OracleTrigger.HEARTBEAT),
        (101.0, 60, OracleTrigger.DEVIATION),
        (99.0, 60, OracleTrigger.DEVIATION),
        (110.0, 60, OracleTrigger.DEVIATION),
        (90.0, 60, OracleTrigger.DEVIATION),
        (101.0, 3600, OracleTrigger.COMBINED),
        (99.0, 3600, OracleTrigger.COMBINED),
        (110.0, 7200, OracleTrigger.COMBINED),
    ],
)
def test_evaluate_trigger(config, state, market_price, timestamp, expected):
    assert evaluate_trigger(config, state, market_price, timestamp) is expected


@pytest.mark.parametrize(
    "heartbeat",
    [0, -1, True, 1.5],
)
def test_rejects_invalid_heartbeat(config, state, heartbeat):
    invalid = replace(config, heartbeat_seconds=heartbeat)

    with pytest.raises(OracleError):
        evaluate_trigger(invalid, state, 100.0, 60)


@pytest.mark.parametrize(
    "threshold",
    [0.0, -0.01, math.nan, math.inf, -math.inf],
)
def test_rejects_invalid_deviation_threshold(config, state, threshold):
    invalid = replace(config, deviation_threshold=threshold)

    with pytest.raises(OracleError, match="Deviation threshold must be finite"):
        evaluate_trigger(invalid, state, 100.0, 60)


@pytest.mark.parametrize("delay", [-1, True, 1.5])
def test_rejects_invalid_publication_delay(config, state, delay):
    invalid = replace(config, publication_delay_seconds=delay)

    with pytest.raises(OracleError):
        evaluate_trigger(invalid, state, 100.0, 60)


def test_rejects_invalid_published_price(config):
    state = OracleState(0.0, 0)

    with pytest.raises(OracleError, match="Price must be finite"):
        evaluate_trigger(config, state, 100.0, 60)


def test_rejects_invalid_state_timestamp(config):
    state = OracleState(100.0, -1)

    with pytest.raises(OracleError, match="Timestamp must be non-negative"):
        evaluate_trigger(config, state, 100.0, 60)


@pytest.mark.parametrize(
    "price",
    [0.0, -1.0, math.nan, math.inf, -math.inf],
)
def test_evaluate_trigger_rejects_invalid_market_price(config, state, price):
    with pytest.raises(OracleError, match="Price must be finite"):
        evaluate_trigger(config, state, price, 60)


def test_evaluate_trigger_rejects_past_timestamp(config):
    state = initialize_oracle(100.0, 120)

    with pytest.raises(OracleError, match="Timestamp precedes the last publication"):
        evaluate_trigger(config, state, 100.0, 60)


def test_pending_publication_suppresses_additional_triggers(config, state):
    pending = PendingPublication(
        trigger_timestamp=60,
        publication_timestamp=120,
        observed_price=110.0,
        trigger=OracleTrigger.DEVIATION,
    )

    state = replace(state, pending_publication=pending)

    assert evaluate_trigger(config, state, 150.0, 90) is None


def test_pending_publication_rejects_past_timestamp(config, state):
    pending = PendingPublication(
        trigger_timestamp=60,
        publication_timestamp=120,
        observed_price=110.0,
        trigger=OracleTrigger.DEVIATION,
    )

    state = replace(state, pending_publication=pending)

    with pytest.raises(OracleError, match="Timestamp precedes the pending trigger"):
        evaluate_trigger(config, state, 110.0, 59)


def test_rejects_pending_trigger_before_last_publication(config):
    pending = PendingPublication(
        trigger_timestamp=30,
        publication_timestamp=120,
        observed_price=110.0,
        trigger=OracleTrigger.DEVIATION,
    )

    state = OracleState(100.0, 60, pending)

    with pytest.raises(OracleError, match="Pending trigger precedes the last publication"):
        evaluate_trigger(config, state, 110.0, 90)


def test_rejects_pending_publication_before_trigger(config, state):
    pending = PendingPublication(
        trigger_timestamp=120,
        publication_timestamp=60,
        observed_price=110.0,
        trigger=OracleTrigger.DEVIATION,
    )

    state = replace(state, pending_publication=pending)

    with pytest.raises(OracleError, match="Pending publication precedes its trigger"):
        evaluate_trigger(config, state, 110.0, 120)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("observed_price", 0.0),
        ("observed_price", math.nan),
        ("observed_price", math.inf),
        ("trigger_timestamp", -1),
        ("trigger_timestamp", True),
        ("publication_timestamp", -1),
        ("publication_timestamp", 1.5),
    ],
)
def test_rejects_invalid_pending_publication(config, state, field, value):
    pending = PendingPublication(
        trigger_timestamp=60,
        publication_timestamp=120,
        observed_price=110.0,
        trigger=OracleTrigger.DEVIATION,
    )

    pending = replace(pending, **{field: value})
    state = replace(state, pending_publication=pending)

    with pytest.raises(OracleError):
        evaluate_trigger(config, state, 110.0, 90)


def test_advance_without_trigger(config, state):
    updated, publications = advance_oracle(config, state, 100.0, 60)

    assert updated == state
    assert publications == ()


@pytest.mark.parametrize(
    ("market_price", "timestamp", "trigger"),
    [
        (100.0, 3600, OracleTrigger.HEARTBEAT),
        (110.0, 60, OracleTrigger.DEVIATION),
        (110.0, 3600, OracleTrigger.COMBINED),
    ],
)
def test_immediate_publication(config, state, market_price, timestamp, trigger):
    config = replace(config, publication_delay_seconds=0)

    updated, publications = advance_oracle(
        config,
        state,
        market_price,
        timestamp,
    )

    assert updated == OracleState(market_price, timestamp)

    assert publications == (
        OraclePublication(
            timestamp=timestamp,
            trigger_timestamp=timestamp,
            price=market_price,
            trigger=trigger,
        ),
    )


@pytest.mark.parametrize(
    ("market_price", "timestamp", "trigger"),
    [
        (100.0, 3600, OracleTrigger.HEARTBEAT),
        (110.0, 60, OracleTrigger.DEVIATION),
        (110.0, 3600, OracleTrigger.COMBINED),
    ],
)
def test_delayed_publication_scheduling(config, state, market_price, timestamp, trigger):
    updated, publications = advance_oracle(
        config,
        state,
        market_price,
        timestamp,
    )

    assert updated.published_price == state.published_price
    assert updated.publication_timestamp == state.publication_timestamp

    assert updated.pending_publication == PendingPublication(
        trigger_timestamp=timestamp,
        publication_timestamp=timestamp + 60,
        observed_price=market_price,
        trigger=trigger,
    )

    assert publications == ()


def test_pending_publication_remains_unchanged_before_deadline(config, state):
    scheduled, _ = advance_oracle(config, state, 110.0, 60)

    updated, publications = advance_oracle(config, scheduled, 150.0, 119)

    assert updated == scheduled
    assert publications == ()


def test_publication_at_exact_deadline(config, state):
    scheduled, _ = advance_oracle(config, state, 110.0, 60)

    updated, publications = advance_oracle(config, scheduled, 110.0, 120)

    assert updated == OracleState(110.0, 120)

    assert publications == (OraclePublication(120, 60, 110.0, OracleTrigger.DEVIATION),)


def test_publication_after_deadline(config, state):
    scheduled, _ = advance_oracle(config, state, 110.0, 60)

    updated, publications = advance_oracle(config, scheduled, 110.0, 180)

    assert updated == OracleState(110.0, 180)

    assert publications == (OraclePublication(180, 60, 110.0, OracleTrigger.DEVIATION),)


def test_publication_uses_trigger_time_price_snapshot(config, state):
    scheduled, _ = advance_oracle(config, state, 110.0, 60)

    updated, publications = advance_oracle(config, scheduled, 130.0, 120)

    assert updated.published_price == 110.0
    assert updated.publication_timestamp == 120
    assert publications[0].price == 110.0
    assert publications[0].trigger_timestamp == 60

    assert updated.pending_publication == PendingPublication(
        trigger_timestamp=120,
        publication_timestamp=180,
        observed_price=130.0,
        trigger=OracleTrigger.DEVIATION,
    )


def test_pending_publication_followed_by_immediate_publication(config, state):
    scheduled, _ = advance_oracle(config, state, 110.0, 60)

    immediate = replace(config, publication_delay_seconds=0)

    updated, publications = advance_oracle(
        immediate,
        scheduled,
        130.0,
        120,
    )

    assert updated == OracleState(130.0, 120)

    assert publications == (
        OraclePublication(120, 60, 110.0, OracleTrigger.DEVIATION),
        OraclePublication(120, 120, 130.0, OracleTrigger.DEVIATION),
    )


def test_publication_resets_staleness(config, state):
    scheduled, _ = advance_oracle(config, state, 110.0, 60)

    assert oracle_staleness(scheduled, 119) == 119

    updated, _ = advance_oracle(config, scheduled, 110.0, 120)

    assert oracle_staleness(updated, 120) == 0
    assert oracle_staleness(updated, 180) == 60


def test_heartbeat_measured_from_last_publication(config, state):
    config = replace(config, publication_delay_seconds=0)

    updated, _ = advance_oracle(config, state, 110.0, 60)

    assert evaluate_trigger(config, updated, 110.0, 3659) is None

    assert evaluate_trigger(config, updated, 110.0, 3660) is OracleTrigger.HEARTBEAT


def test_advance_rejects_timestamp_before_publication(config):
    state = initialize_oracle(100.0, 120)

    with pytest.raises(OracleError, match="Timestamp precedes the last publication"):
        advance_oracle(config, state, 100.0, 60)


def test_advance_rejects_timestamp_before_pending_trigger(config, state):
    scheduled, _ = advance_oracle(config, state, 110.0, 60)

    with pytest.raises(OracleError, match="Timestamp precedes the pending trigger"):
        advance_oracle(config, scheduled, 110.0, 59)


@pytest.mark.parametrize("timestamp", [-1, True, 1.5])
def test_advance_rejects_invalid_timestamp(config, state, timestamp):
    with pytest.raises(OracleError):
        advance_oracle(config, state, 100.0, timestamp)


@pytest.mark.parametrize(
    "price",
    [0.0, -1.0, math.nan, math.inf, -math.inf],
)
def test_advance_rejects_invalid_market_price(config, state, price):
    with pytest.raises(OracleError, match="Price must be finite"):
        advance_oracle(config, state, price, 60)


def test_advance_rejects_invalid_config(config, state):
    invalid = replace(config, heartbeat_seconds=0)

    with pytest.raises(OracleError, match="Heartbeat must be strictly positive"):
        advance_oracle(invalid, state, 100.0, 60)


def test_advance_rejects_invalid_state(config):
    state = OracleState(0.0, 0)

    with pytest.raises(OracleError, match="Price must be finite"):
        advance_oracle(config, state, 100.0, 60)


def test_oracle_state_is_not_mutated(config, state):
    original = state

    updated, _ = advance_oracle(config, state, 110.0, 60)

    assert state == original
    assert state.pending_publication is None
    assert updated.pending_publication is not None
    assert updated is not state


def test_deterministic_oracle_event_sequence(config):
    observations = (
        (60, 110.0),
        (90, 120.0),
        (120, 130.0),
        (180, 130.0),
        (3780, 130.0),
        (3840, 130.0),
    )

    def execute():
        state = initialize_oracle(100.0)
        events = []

        for timestamp, price in observations:
            state, publications = advance_oracle(
                config,
                state,
                price,
                timestamp,
            )

            events.extend(publications)

        return state, tuple(events)

    first = execute()
    second = execute()

    assert first == second

    final_state, publications = first

    assert final_state == OracleState(130.0, 3840)

    assert publications == (
        OraclePublication(120, 60, 110.0, OracleTrigger.DEVIATION),
        OraclePublication(180, 120, 130.0, OracleTrigger.DEVIATION),
        OraclePublication(3840, 3780, 130.0, OracleTrigger.HEARTBEAT),
    )
