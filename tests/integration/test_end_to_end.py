import csv
import json
from dataclasses import replace

import numpy as np
import pytest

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
from risk_engine.reporting import (
    build_simulation_report,
    export_path_observations_csv,
    export_path_results_csv,
    export_risk_summary_csv,
    export_tail_risk_csv,
    write_json_report,
)
from risk_engine.simulation import run_simulation, simulate_path

pytestmark = pytest.mark.integration


@pytest.fixture
def config():
    return EngineConfig(
        market=MarketConfig(
            model=MarketModel.GBM,
            initial_price=100.0,
            annual_drift=0.0,
            annual_volatility=0.8,
            jump_intensity=12.0,
            jump_mean=-0.1,
            jump_volatility=0.15,
        ),
        oracle=OracleConfig(
            heartbeat_seconds=120,
            deviation_threshold=0.005,
            publication_delay_seconds=60,
        ),
        position=PositionConfig(
            collateral_quantity=10.0,
            outstanding_debt=700.0,
            liquidation_threshold=0.8,
            liquidation_bonus=0.05,
            close_factor=0.5,
        ),
        execution=ExecutionConfig(
            execution_discount=0.01,
            execution_cost=0.1,
        ),
        simulation=SimulationConfig(
            horizon_seconds=3600,
            time_step_seconds=60,
            path_count=32,
            seed=42,
        ),
        risk=RiskConfig(
            confidence_level=0.95,
            var_levels=(0.95, 0.99),
        ),
    )


@pytest.mark.parametrize(
    "model",
    [MarketModel.GBM, MarketModel.JUMP_DIFFUSION],
)
def test_complete_simulation_pipeline(config, model):
    scenario = replace(
        config,
        market=replace(config.market, model=model),
    )

    result = run_simulation(
        scenario,
        observation_path_ids=(0, 1),
    )

    assert result.config == scenario
    assert len(result.paths) == scenario.simulation.path_count
    assert result.risk_summary.path_count == len(result.paths)

    assert tuple(path.path_id for path in result.paths) == tuple(
        range(scenario.simulation.path_count)
    )

    for path in result.paths:
        assert path.terminal_market_price > 0.0
        assert path.terminal_oracle_price > 0.0
        assert path.terminal_execution_price > 0.0
        assert path.terminal_debt >= 0.0
        assert path.terminal_collateral >= 0.0
        assert path.protocol_loss >= 0.0
        assert path.protocol_loss == path.terminal_bad_debt

        assert path.terminal_debt + path.cumulative_repayment == pytest.approx(
            scenario.position.outstanding_debt
        )

        assert path.terminal_collateral + path.cumulative_collateral_seized == pytest.approx(
            scenario.position.collateral_quantity
        )

        assert path.terminal_execution_price == pytest.approx(
            path.terminal_market_price * (1.0 - scenario.execution.execution_discount)
        )

        if path.path_id in (0, 1):
            assert len(path.observations) == 61
        else:
            assert not path.observations


@pytest.mark.parametrize(
    "model",
    [MarketModel.GBM, MarketModel.JUMP_DIFFUSION],
)
def test_deterministic_reproducibility(config, model):
    scenario = replace(
        config,
        market=replace(config.market, model=model),
    )

    first = run_simulation(
        scenario,
        observation_path_ids=(0,),
    )

    second = run_simulation(
        scenario,
        observation_path_ids=(0,),
    )

    assert first == second


def test_seed_changes_market_realizations(config):
    alternative = replace(
        config,
        simulation=replace(
            config.simulation,
            seed=config.simulation.seed + 1,
        ),
    )

    baseline = run_simulation(config)
    modified = run_simulation(alternative)

    baseline_prices = tuple(path.terminal_market_price for path in baseline.paths)

    modified_prices = tuple(path.terminal_market_price for path in modified.paths)

    assert baseline_prices != modified_prices


def test_observation_recording_preserves_results(config):
    baseline = run_simulation(config)

    recorded = run_simulation(
        config,
        observation_path_ids=(0, 1, 2),
    )

    assert baseline.risk_summary == recorded.risk_summary

    for original, observed in zip(
        baseline.paths,
        recorded.paths,
        strict=True,
    ):
        assert original == replace(observed, observations=())


def test_oracle_policy_preserves_market_realizations(config):
    alternative = replace(
        config,
        oracle=replace(
            config.oracle,
            heartbeat_seconds=300,
            deviation_threshold=0.02,
            publication_delay_seconds=120,
        ),
    )

    baseline = run_simulation(
        config,
        observation_path_ids=(0,),
    )

    modified = run_simulation(
        alternative,
        observation_path_ids=(0,),
    )

    for original, changed in zip(
        baseline.paths,
        modified.paths,
        strict=True,
    ):
        assert original.path_id == changed.path_id
        assert original.terminal_market_price == changed.terminal_market_price

    assert tuple(item.market_price for item in baseline.paths[0].observations) == tuple(
        item.market_price for item in modified.paths[0].observations
    )


def test_delayed_oracle_liquidation_pipeline(config):
    scenario = replace(
        config,
        simulation=replace(
            config.simulation,
            horizon_seconds=180,
        ),
    )

    prices = np.array(
        [100.0, 80.0, 80.0, 80.0],
        dtype=np.float64,
    )

    result = simulate_path(
        scenario,
        0,
        market_prices=prices,
        record_observations=True,
    )

    initial, delayed, published, terminal = result.observations

    assert initial.oracle_price == pytest.approx(100.0)
    assert not initial.liquidation_eligible

    assert delayed.market_price == pytest.approx(80.0)
    assert delayed.oracle_price == pytest.approx(100.0)
    assert not delayed.liquidation_executed

    assert published.oracle_price == pytest.approx(80.0)
    assert published.liquidation_eligible
    assert published.liquidation_executed

    assert published.outstanding_debt == pytest.approx(350.0)
    assert published.collateral_quantity == pytest.approx(5.40625)

    assert result.liquidation_count >= 1
    assert result.ever_liquidation_eligible
    assert result.ever_liquidation_executed

    assert terminal.outstanding_debt <= published.outstanding_debt
    assert terminal.collateral_quantity <= published.collateral_quantity


def test_terminal_bad_debt_without_oracle_publication(config):
    scenario = replace(
        config,
        oracle=OracleConfig(
            heartbeat_seconds=3600,
            deviation_threshold=1.0,
            publication_delay_seconds=0,
        ),
        simulation=replace(
            config.simulation,
            horizon_seconds=180,
        ),
    )

    prices = np.array(
        [100.0, 80.0, 60.0, 50.0],
        dtype=np.float64,
    )

    result = simulate_path(
        scenario,
        0,
        market_prices=prices,
        record_observations=True,
    )

    assert result.oracle_publication_count == 0
    assert result.liquidation_count == 0
    assert result.terminal_oracle_price == pytest.approx(100.0)
    assert result.terminal_execution_price == pytest.approx(49.5)
    assert result.terminal_bad_debt == pytest.approx(205.0)
    assert result.protocol_loss == pytest.approx(205.0)
    assert result.realized_unrecoverable_debt == 0.0


def test_risk_aggregation_matches_individual_paths(config):
    result = run_simulation(config)
    summary = result.risk_summary
    paths = result.paths

    expected_bad_debt = sum(path.terminal_bad_debt for path in paths) / len(paths)

    expected_loss = sum(path.protocol_loss for path in paths) / len(paths)

    bad_debt_probability = sum(path.terminal_bad_debt > 0.0 for path in paths) / len(paths)

    liquidation_probability = sum(path.ever_liquidation_executed for path in paths) / len(paths)

    assert summary.expected_bad_debt.estimate == pytest.approx(expected_bad_debt)

    assert summary.expected_protocol_loss.estimate == pytest.approx(expected_loss)

    assert summary.bad_debt_probability.estimate == pytest.approx(bad_debt_probability)

    assert summary.executed_liquidation_probability.estimate == pytest.approx(
        liquidation_probability
    )

    assert summary.maximum_protocol_loss == max(path.protocol_loss for path in paths)

    for tail in summary.tail_risk:
        assert tail.expected_shortfall >= tail.value_at_risk - 1e-12


def test_complete_reporting_pipeline(config, tmp_path):
    result = run_simulation(
        config,
        observation_path_ids=(0, 1),
    )

    report = build_simulation_report(
        result,
        include_paths=True,
        include_observations=True,
    )

    destination = tmp_path / "integration"

    json_path = write_json_report(
        report,
        destination / "simulation.json",
    )

    summary_path = export_risk_summary_csv(
        result,
        destination / "risk_summary.csv",
    )

    tail_path = export_tail_risk_csv(
        result,
        destination / "tail_risk.csv",
    )

    paths_path = export_path_results_csv(
        result,
        destination / "path_results.csv",
    )

    observations_path = export_path_observations_csv(
        result,
        destination / "path_observations.csv",
    )

    payload = json.loads(json_path.read_text(encoding="utf-8"))

    assert payload["schema_version"] == "1.0.0"
    assert payload["report_type"] == "simulation"
    assert payload["data"]["risk_summary"]["path_count"] == 32
    assert len(payload["data"]["paths"]) == 32
    assert len(payload["data"]["paths"][0]["observations"]) == 61

    for path, expected_rows in (
        (summary_path, 1),
        (tail_path, 2),
        (paths_path, 32),
        (observations_path, 122),
    ):
        assert path.is_file()

        with path.open(
            encoding="utf-8",
            newline="",
        ) as handle:
            rows = list(csv.DictReader(handle))

        assert len(rows) == expected_rows

    with summary_path.open(
        encoding="utf-8",
        newline="",
    ) as handle:
        summary_row = next(csv.DictReader(handle))

    assert int(summary_row["path_count"]) == 32

    assert float(summary_row["expected_protocol_loss.estimate"]) == pytest.approx(
        result.risk_summary.expected_protocol_loss.estimate
    )


def test_reporting_without_path_details(config):
    result = run_simulation(config)

    report = build_simulation_report(result)

    assert report["report_type"] == "simulation"
    assert "paths" not in report["data"]
    assert "risk_summary" in report["data"]
    assert "configuration" in report["data"]
