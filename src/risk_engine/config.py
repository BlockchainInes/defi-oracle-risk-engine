import json
import math
from pathlib import Path
from typing import NoReturn

from risk_engine.models import (
    EngineConfig,
    ExecutionConfig,
    MarketConfig,
    MarketModel,
    OracleConfig,
    PositionConfig,
    RiskConfig,
    SimulationConfig,
)


class ConfigurationError(ValueError):
    pass


def _reject_constant(value: str) -> NoReturn:
    raise ConfigurationError(f"Non-finite JSON constant: {value}")


def _unique_object(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}

    for key, value in pairs:
        if key in result:
            raise ConfigurationError(f"Duplicate configuration key: {key}")
        result[key] = value

    return result


def _object(
    value: object,
    name: str,
    expected_keys: set[str],
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ConfigurationError(f"{name} must be an object")

    result: dict[str, object] = {}

    for key, item in value.items():
        if not isinstance(key, str):
            raise ConfigurationError(f"{name} contains a non-string key")
        result[key] = item

    missing = expected_keys - result.keys()
    unknown = result.keys() - expected_keys

    if missing:
        raise ConfigurationError(f"{name} contains missing fields: {', '.join(sorted(missing))}")

    if unknown:
        raise ConfigurationError(f"{name} contains unknown fields: {', '.join(sorted(unknown))}")

    return result


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be numeric")

    try:
        result = float(value)
    except OverflowError as exc:
        raise ConfigurationError(f"{name} exceeds numeric limits") from exc

    if not math.isfinite(result):
        raise ConfigurationError(f"{name} must be finite")

    return result


def _positive(value: object, name: str) -> float:
    result = _number(value, name)

    if result <= 0.0:
        raise ConfigurationError(f"{name} must be greater than zero")

    return result


def _nonnegative(value: object, name: str) -> float:
    result = _number(value, name)

    if result < 0.0:
        raise ConfigurationError(f"{name} must be non-negative")

    return result


def _integer(
    value: object,
    name: str,
    minimum: int = 0,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{name} must be an integer")

    if value < minimum:
        raise ConfigurationError(f"{name} must be at least {minimum}")

    return value


def _unit_interval(
    value: object,
    name: str,
    *,
    include_zero: bool,
    include_one: bool,
) -> float:
    result = _number(value, name)

    lower_valid = result >= 0.0 if include_zero else result > 0.0
    upper_valid = result <= 1.0 if include_one else result < 1.0

    if not lower_valid or not upper_valid:
        lower = "[" if include_zero else "("
        upper = "]" if include_one else ")"
        raise ConfigurationError(f"{name} must be within {lower}0, 1{upper}")

    return result


def _market(value: object) -> MarketConfig:
    data = _object(
        value,
        "market",
        {
            "model",
            "initial_price",
            "annual_drift",
            "annual_volatility",
            "jump_intensity",
            "jump_mean",
            "jump_volatility",
        },
    )

    raw_model = data["model"]

    if not isinstance(raw_model, str):
        raise ConfigurationError("market.model must be a string")

    try:
        model = MarketModel(raw_model)
    except ValueError as exc:
        raise ConfigurationError(f"Unsupported market model: {raw_model}") from exc

    return MarketConfig(
        model=model,
        initial_price=_positive(
            data["initial_price"],
            "market.initial_price",
        ),
        annual_drift=_number(
            data["annual_drift"],
            "market.annual_drift",
        ),
        annual_volatility=_nonnegative(
            data["annual_volatility"],
            "market.annual_volatility",
        ),
        jump_intensity=_nonnegative(
            data["jump_intensity"],
            "market.jump_intensity",
        ),
        jump_mean=_number(
            data["jump_mean"],
            "market.jump_mean",
        ),
        jump_volatility=_nonnegative(
            data["jump_volatility"],
            "market.jump_volatility",
        ),
    )


def _oracle(value: object) -> OracleConfig:
    data = _object(
        value,
        "oracle",
        {
            "heartbeat_seconds",
            "deviation_threshold",
            "publication_delay_seconds",
        },
    )

    return OracleConfig(
        heartbeat_seconds=_integer(
            data["heartbeat_seconds"],
            "oracle.heartbeat_seconds",
            minimum=1,
        ),
        deviation_threshold=_positive(
            data["deviation_threshold"],
            "oracle.deviation_threshold",
        ),
        publication_delay_seconds=_integer(
            data["publication_delay_seconds"],
            "oracle.publication_delay_seconds",
        ),
    )


def _position(value: object) -> PositionConfig:
    data = _object(
        value,
        "position",
        {
            "collateral_quantity",
            "outstanding_debt",
            "liquidation_threshold",
            "liquidation_bonus",
            "close_factor",
        },
    )

    return PositionConfig(
        collateral_quantity=_nonnegative(
            data["collateral_quantity"],
            "position.collateral_quantity",
        ),
        outstanding_debt=_nonnegative(
            data["outstanding_debt"],
            "position.outstanding_debt",
        ),
        liquidation_threshold=_unit_interval(
            data["liquidation_threshold"],
            "position.liquidation_threshold",
            include_zero=False,
            include_one=True,
        ),
        liquidation_bonus=_nonnegative(
            data["liquidation_bonus"],
            "position.liquidation_bonus",
        ),
        close_factor=_unit_interval(
            data["close_factor"],
            "position.close_factor",
            include_zero=False,
            include_one=True,
        ),
    )


def _execution(value: object) -> ExecutionConfig:
    data = _object(
        value,
        "execution",
        {
            "execution_discount",
            "execution_cost",
        },
    )

    return ExecutionConfig(
        execution_discount=_unit_interval(
            data["execution_discount"],
            "execution.execution_discount",
            include_zero=True,
            include_one=False,
        ),
        execution_cost=_nonnegative(
            data["execution_cost"],
            "execution.execution_cost",
        ),
    )


def _simulation(value: object) -> SimulationConfig:
    data = _object(
        value,
        "simulation",
        {
            "horizon_seconds",
            "time_step_seconds",
            "path_count",
            "seed",
        },
    )

    horizon = _integer(
        data["horizon_seconds"],
        "simulation.horizon_seconds",
        minimum=1,
    )

    time_step = _integer(
        data["time_step_seconds"],
        "simulation.time_step_seconds",
        minimum=1,
    )

    if time_step > horizon:
        raise ConfigurationError("simulation.time_step_seconds exceeds the simulation horizon")

    if horizon % time_step != 0:
        raise ConfigurationError(
            "simulation.horizon_seconds must be divisible by time_step_seconds"
        )

    return SimulationConfig(
        horizon_seconds=horizon,
        time_step_seconds=time_step,
        path_count=_integer(
            data["path_count"],
            "simulation.path_count",
            minimum=1,
        ),
        seed=_integer(
            data["seed"],
            "simulation.seed",
        ),
    )


def _risk(value: object) -> RiskConfig:
    data = _object(
        value,
        "risk",
        {
            "confidence_level",
            "var_levels",
        },
    )

    raw_levels = data["var_levels"]

    if not isinstance(raw_levels, list) or not raw_levels:
        raise ConfigurationError("risk.var_levels must be a non-empty array")

    levels = tuple(
        _unit_interval(
            level,
            f"risk.var_levels[{index}]",
            include_zero=False,
            include_one=False,
        )
        for index, level in enumerate(raw_levels)
    )

    if len(set(levels)) != len(levels):
        raise ConfigurationError("risk.var_levels must not contain duplicate values")

    if levels != tuple(sorted(levels)):
        raise ConfigurationError("risk.var_levels must be strictly increasing")

    return RiskConfig(
        confidence_level=_unit_interval(
            data["confidence_level"],
            "risk.confidence_level",
            include_zero=False,
            include_one=False,
        ),
        var_levels=levels,
    )


def parse_config(value: object) -> EngineConfig:
    data = _object(
        value,
        "configuration",
        {
            "market",
            "oracle",
            "position",
            "execution",
            "simulation",
            "risk",
        },
    )

    return EngineConfig(
        market=_market(data["market"]),
        oracle=_oracle(data["oracle"]),
        position=_position(data["position"]),
        execution=_execution(data["execution"]),
        simulation=_simulation(data["simulation"]),
        risk=_risk(data["risk"]),
    )


def load_config(path: str | Path) -> EngineConfig:
    config_path = Path(path)

    try:
        content = config_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ConfigurationError(f"Unable to read configuration: {config_path}") from exc

    try:
        data: object = json.loads(
            content,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except json.JSONDecodeError as exc:
        raise ConfigurationError(
            f"Invalid JSON in {config_path}: line {exc.lineno}, column {exc.colno}"
        ) from exc

    return parse_config(data)
