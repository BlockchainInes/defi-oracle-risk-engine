import json
from pathlib import Path

import pytest

from risk_engine.config import ConfigurationError, load_config, parse_config
from risk_engine.models import EngineConfig, MarketModel

BASELINE_PATH = Path(__file__).resolve().parents[2] / "configs" / "baseline.json"


@pytest.fixture
def baseline_data():
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


def test_load_baseline_configuration():
    config = load_config(BASELINE_PATH)

    assert isinstance(config, EngineConfig)
    assert config.market.model is MarketModel.JUMP_DIFFUSION
    assert config.market.initial_price == 3000.0
    assert config.oracle.heartbeat_seconds == 3600
    assert config.oracle.deviation_threshold == 0.005
    assert config.oracle.publication_delay_seconds == 60
    assert config.position.collateral_quantity == 10.0
    assert config.position.outstanding_debt == 21000.0
    assert config.position.liquidation_threshold == 0.8
    assert config.position.liquidation_bonus == 0.05
    assert config.position.close_factor == 0.5
    assert config.execution.execution_discount == 0.01
    assert config.execution.execution_cost == 15.0
    assert config.simulation.horizon_seconds == 604800
    assert config.simulation.time_step_seconds == 60
    assert config.simulation.path_count == 2000
    assert config.simulation.seed == 42
    assert config.risk.confidence_level == 0.95
    assert config.risk.var_levels == (0.95, 0.99)


def test_load_configuration_from_string_path():
    assert load_config(str(BASELINE_PATH)) == load_config(BASELINE_PATH)


def test_parse_configuration_matches_file(baseline_data):
    assert parse_config(baseline_data) == load_config(BASELINE_PATH)


@pytest.mark.parametrize("value", [None, [], 42, "configuration", True])
def test_reject_invalid_root_object(value):
    with pytest.raises(ConfigurationError, match="configuration must be an object"):
        parse_config(value)


def test_reject_non_string_key(baseline_data):
    baseline_data[1] = "invalid"

    with pytest.raises(ConfigurationError, match="non-string key"):
        parse_config(baseline_data)


@pytest.mark.parametrize(
    "section",
    ["market", "oracle", "position", "execution", "simulation", "risk"],
)
def test_reject_missing_section(baseline_data, section):
    del baseline_data[section]

    with pytest.raises(ConfigurationError, match="missing fields"):
        parse_config(baseline_data)


@pytest.mark.parametrize(
    "section",
    ["market", "oracle", "position", "execution", "simulation", "risk"],
)
def test_reject_invalid_section_object(baseline_data, section):
    baseline_data[section] = []

    with pytest.raises(ConfigurationError, match="must be an object"):
        parse_config(baseline_data)


@pytest.mark.parametrize(
    "section",
    ["market", "oracle", "position", "execution", "simulation", "risk"],
)
def test_reject_unknown_section_field(baseline_data, section):
    baseline_data[section]["unexpected_field"] = 1

    with pytest.raises(ConfigurationError, match="unknown fields"):
        parse_config(baseline_data)


def test_reject_unknown_root_field(baseline_data):
    baseline_data["unexpected_section"] = {}

    with pytest.raises(ConfigurationError, match="unknown fields"):
        parse_config(baseline_data)


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ("market", "initial_price"),
        ("oracle", "heartbeat_seconds"),
        ("position", "outstanding_debt"),
        ("execution", "execution_cost"),
        ("simulation", "seed"),
        ("risk", "confidence_level"),
    ],
)
def test_reject_missing_section_field(baseline_data, section, field):
    del baseline_data[section][field]

    with pytest.raises(ConfigurationError, match="missing fields"):
        parse_config(baseline_data)


@pytest.mark.parametrize("model", ["gbm", "jump_diffusion"])
def test_accept_supported_market_models(baseline_data, model):
    baseline_data["market"]["model"] = model

    assert parse_config(baseline_data).market.model is MarketModel(model)


@pytest.mark.parametrize("model", [None, 1, True, [], {}])
def test_reject_non_string_market_model(baseline_data, model):
    baseline_data["market"]["model"] = model

    with pytest.raises(ConfigurationError, match=r"market\.model must be a string"):
        parse_config(baseline_data)


def test_reject_unsupported_market_model(baseline_data):
    baseline_data["market"]["model"] = "unsupported"

    with pytest.raises(ConfigurationError, match="Unsupported market model"):
        parse_config(baseline_data)


@pytest.mark.parametrize(
    "value",
    [True, False, None, "3000", [], {}],
)
def test_reject_non_numeric_price(baseline_data, value):
    baseline_data["market"]["initial_price"] = value

    with pytest.raises(ConfigurationError, match="must be numeric"):
        parse_config(baseline_data)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_reject_non_finite_numeric_value(baseline_data, value):
    baseline_data["market"]["annual_drift"] = value

    with pytest.raises(ConfigurationError, match="must be finite"):
        parse_config(baseline_data)


def test_reject_numeric_overflow(baseline_data):
    baseline_data["market"]["initial_price"] = 10**400

    with pytest.raises(ConfigurationError, match="exceeds numeric limits"):
        parse_config(baseline_data)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("market", "initial_price", 0),
        ("market", "initial_price", -1),
        ("market", "annual_volatility", -0.1),
        ("market", "jump_intensity", -1),
        ("market", "jump_volatility", -0.1),
        ("oracle", "heartbeat_seconds", 0),
        ("oracle", "deviation_threshold", 0),
        ("oracle", "deviation_threshold", -0.01),
        ("oracle", "publication_delay_seconds", -1),
        ("position", "collateral_quantity", -1),
        ("position", "outstanding_debt", -1),
        ("position", "liquidation_threshold", 0),
        ("position", "liquidation_threshold", 1.01),
        ("position", "liquidation_bonus", -0.01),
        ("position", "close_factor", 0),
        ("position", "close_factor", 1.01),
        ("execution", "execution_discount", -0.01),
        ("execution", "execution_discount", 1),
        ("execution", "execution_cost", -1),
        ("simulation", "horizon_seconds", 0),
        ("simulation", "time_step_seconds", 0),
        ("simulation", "path_count", 0),
        ("simulation", "seed", -1),
        ("risk", "confidence_level", 0),
        ("risk", "confidence_level", 1),
    ],
)
def test_reject_invalid_parameter_bounds(baseline_data, section, field, value):
    baseline_data[section][field] = value

    with pytest.raises(ConfigurationError, match=rf"{section}\.{field}"):
        parse_config(baseline_data)


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ("oracle", "heartbeat_seconds"),
        ("oracle", "publication_delay_seconds"),
        ("simulation", "horizon_seconds"),
        ("simulation", "time_step_seconds"),
        ("simulation", "path_count"),
        ("simulation", "seed"),
    ],
)
@pytest.mark.parametrize("value", [True, False, 1.5, "60", None])
def test_reject_non_integer_parameters(baseline_data, section, field, value):
    baseline_data[section][field] = value

    with pytest.raises(ConfigurationError, match="must be an integer"):
        parse_config(baseline_data)


def test_reject_time_step_exceeding_horizon(baseline_data):
    baseline_data["simulation"]["horizon_seconds"] = 60
    baseline_data["simulation"]["time_step_seconds"] = 120

    with pytest.raises(ConfigurationError, match="exceeds the simulation horizon"):
        parse_config(baseline_data)


def test_reject_non_divisible_simulation_horizon(baseline_data):
    baseline_data["simulation"]["horizon_seconds"] = 100
    baseline_data["simulation"]["time_step_seconds"] = 60

    with pytest.raises(ConfigurationError, match="must be divisible"):
        parse_config(baseline_data)


@pytest.mark.parametrize("value", [None, [], {}, "0.95", 0.95])
def test_reject_invalid_var_levels_container(baseline_data, value):
    baseline_data["risk"]["var_levels"] = value

    with pytest.raises(ConfigurationError, match="must be a non-empty array"):
        parse_config(baseline_data)


@pytest.mark.parametrize(
    "levels",
    [[0.0], [1.0], [-0.1], [1.1], [True], ["0.95"]],
)
def test_reject_invalid_var_level(baseline_data, levels):
    baseline_data["risk"]["var_levels"] = levels

    with pytest.raises(ConfigurationError, match=r"risk\.var_levels"):
        parse_config(baseline_data)


def test_reject_duplicate_var_levels(baseline_data):
    baseline_data["risk"]["var_levels"] = [0.95, 0.95]

    with pytest.raises(ConfigurationError, match="duplicate values"):
        parse_config(baseline_data)


def test_reject_unsorted_var_levels(baseline_data):
    baseline_data["risk"]["var_levels"] = [0.99, 0.95]

    with pytest.raises(ConfigurationError, match="strictly increasing"):
        parse_config(baseline_data)


def test_accept_valid_boundary_configuration(baseline_data):
    baseline_data["market"].update(
        {
            "annual_drift": -0.1,
            "annual_volatility": 0.0,
            "jump_intensity": 0.0,
            "jump_volatility": 0.0,
        }
    )
    baseline_data["oracle"].update(
        {
            "heartbeat_seconds": 1,
            "deviation_threshold": 1.0,
            "publication_delay_seconds": 0,
        }
    )
    baseline_data["position"].update(
        {
            "collateral_quantity": 0.0,
            "outstanding_debt": 0.0,
            "liquidation_threshold": 1.0,
            "liquidation_bonus": 0.0,
            "close_factor": 1.0,
        }
    )
    baseline_data["execution"].update(
        {
            "execution_discount": 0.0,
            "execution_cost": 0.0,
        }
    )
    baseline_data["simulation"].update(
        {
            "horizon_seconds": 1,
            "time_step_seconds": 1,
            "path_count": 1,
            "seed": 0,
        }
    )
    baseline_data["risk"]["var_levels"] = [0.5]

    config = parse_config(baseline_data)

    assert config.market.annual_volatility == 0.0
    assert config.oracle.publication_delay_seconds == 0
    assert config.position.collateral_quantity == 0.0
    assert config.position.outstanding_debt == 0.0
    assert config.position.liquidation_threshold == 1.0
    assert config.position.close_factor == 1.0
    assert config.execution.execution_discount == 0.0
    assert config.simulation.path_count == 1
    assert config.simulation.seed == 0
    assert config.risk.var_levels == (0.5,)


def test_load_configuration_round_trip(tmp_path, baseline_data):
    path = tmp_path / "configuration.json"
    path.write_text(json.dumps(baseline_data), encoding="utf-8")

    assert load_config(path) == parse_config(baseline_data)


def test_reject_missing_configuration_file(tmp_path):
    path = tmp_path / "missing.json"

    with pytest.raises(ConfigurationError, match="Unable to read configuration"):
        load_config(path)


def test_reject_invalid_utf8_configuration(tmp_path):
    path = tmp_path / "invalid_encoding.json"
    path.write_bytes(b"\xff\xfe\xff")

    with pytest.raises(ConfigurationError, match="Unable to read configuration"):
        load_config(path)


@pytest.mark.parametrize("content", ["", "{", '{"market": }', '{"market": {},}'])
def test_reject_malformed_json(tmp_path, content):
    path = tmp_path / "malformed.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ConfigurationError, match="Invalid JSON"):
        load_config(path)


@pytest.mark.parametrize(
    "content",
    [
        '{"market": {}, "market": {}}',
        '{"market": {"model": "gbm", "model": "jump_diffusion"}}',
    ],
)
def test_reject_duplicate_json_keys(tmp_path, content):
    path = tmp_path / "duplicate.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ConfigurationError, match="Duplicate configuration key"):
        load_config(path)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_reject_non_finite_json_constants(tmp_path, constant):
    path = tmp_path / "non_finite.json"
    path.write_text(f'{{"value": {constant}}}', encoding="utf-8")

    with pytest.raises(ConfigurationError, match="Non-finite JSON constant"):
        load_config(path)
