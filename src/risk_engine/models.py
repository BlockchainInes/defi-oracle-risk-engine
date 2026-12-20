from dataclasses import dataclass
from enum import StrEnum


class MarketModel(StrEnum):
    GBM = "gbm"
    JUMP_DIFFUSION = "jump_diffusion"


class OracleTrigger(StrEnum):
    HEARTBEAT = "heartbeat"
    DEVIATION = "deviation"
    COMBINED = "combined"


class LiquidationStatus(StrEnum):
    CLOSED = "closed"
    NOT_ELIGIBLE = "not_eligible"
    NO_REPAYMENT_CAPACITY = "no_repayment_capacity"
    UNPROFITABLE = "unprofitable"
    EXECUTED = "executed"


@dataclass(frozen=True, slots=True)
class MarketConfig:
    model: MarketModel
    initial_price: float
    annual_drift: float
    annual_volatility: float
    jump_intensity: float
    jump_mean: float
    jump_volatility: float


@dataclass(frozen=True, slots=True)
class OracleConfig:
    heartbeat_seconds: int
    deviation_threshold: float
    publication_delay_seconds: int


@dataclass(frozen=True, slots=True)
class PositionConfig:
    collateral_quantity: float
    outstanding_debt: float
    liquidation_threshold: float
    liquidation_bonus: float
    close_factor: float


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    execution_discount: float
    execution_cost: float


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    horizon_seconds: int
    time_step_seconds: int
    path_count: int
    seed: int


@dataclass(frozen=True, slots=True)
class RiskConfig:
    confidence_level: float
    var_levels: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class EngineConfig:
    market: MarketConfig
    oracle: OracleConfig
    position: PositionConfig
    execution: ExecutionConfig
    simulation: SimulationConfig
    risk: RiskConfig


@dataclass(frozen=True, slots=True)
class PriceState:
    timestamp: int
    market_price: float
    oracle_price: float
    execution_price: float


@dataclass(frozen=True, slots=True)
class PendingPublication:
    trigger_timestamp: int
    publication_timestamp: int
    observed_price: float
    trigger: OracleTrigger


@dataclass(frozen=True, slots=True)
class OraclePublication:
    timestamp: int
    trigger_timestamp: int
    price: float
    trigger: OracleTrigger


@dataclass(frozen=True, slots=True)
class OracleState:
    published_price: float
    publication_timestamp: int
    pending_publication: PendingPublication | None = None


@dataclass(frozen=True, slots=True)
class PositionState:
    collateral_quantity: float
    outstanding_debt: float
    cumulative_repayment: float = 0.0
    cumulative_collateral_seized: float = 0.0
    cumulative_liquidator_profit: float = 0.0
    liquidation_count: int = 0

    @property
    def is_closed(self) -> bool:
        return self.outstanding_debt == 0.0

    @property
    def is_collateral_exhausted(self) -> bool:
        return self.collateral_quantity == 0.0


@dataclass(frozen=True, slots=True)
class LiquidationResult:
    status: LiquidationStatus
    timestamp: int
    health_factor: float
    repayment: float
    collateral_seized: float
    gross_profit: float
    net_profit: float
    execution_cost: float
    position_before: PositionState
    position_after: PositionState

    @property
    def executed(self) -> bool:
        return self.status is LiquidationStatus.EXECUTED


@dataclass(frozen=True, slots=True)
class PathObservation:
    timestamp: int
    market_price: float
    oracle_price: float
    execution_price: float
    oracle_staleness_seconds: int
    collateral_quantity: float
    outstanding_debt: float
    health_factor: float
    liquidation_eligible: bool
    liquidation_executed: bool
    economic_bad_debt: float


@dataclass(frozen=True, slots=True)
class PathResult:
    path_id: int
    terminal_market_price: float
    terminal_oracle_price: float
    terminal_execution_price: float
    terminal_collateral: float
    terminal_debt: float
    terminal_bad_debt: float
    realized_unrecoverable_debt: float
    protocol_loss: float
    cumulative_repayment: float
    cumulative_collateral_seized: float
    cumulative_liquidator_profit: float
    liquidation_count: int
    oracle_publication_count: int
    maximum_oracle_staleness_seconds: int
    minimum_health_factor: float
    ever_liquidation_eligible: bool
    ever_liquidation_executed: bool
    observations: tuple[PathObservation, ...] = ()


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    estimate: float
    lower: float
    upper: float
    confidence_level: float
    sample_size: int


@dataclass(frozen=True, slots=True)
class TailRisk:
    confidence_level: float
    value_at_risk: float
    expected_shortfall: float


@dataclass(frozen=True, slots=True)
class RiskSummary:
    path_count: int
    expected_bad_debt: ConfidenceInterval
    bad_debt_probability: ConfidenceInterval
    liquidation_eligibility_probability: ConfidenceInterval
    executed_liquidation_probability: ConfidenceInterval
    expected_protocol_loss: ConfidenceInterval
    expected_realized_unrecoverable_debt: float
    expected_liquidator_profit: float
    expected_repayment: float
    expected_collateral_seized: float
    mean_liquidation_count: float
    mean_oracle_publication_count: float
    mean_maximum_oracle_staleness_seconds: float
    maximum_protocol_loss: float
    tail_risk: tuple[TailRisk, ...]


@dataclass(frozen=True, slots=True)
class SimulationResult:
    config: EngineConfig
    paths: tuple[PathResult, ...]
    risk_summary: RiskSummary


@dataclass(frozen=True, slots=True)
class AnalyticalBenchmark:
    initial_price: float
    barrier_price: float
    annual_drift: float
    annual_volatility: float
    horizon_years: float
    analytical_probability: float
    discrete_probability: ConfidenceInterval
    bridge_probability: ConfidenceInterval
    discrete_absolute_error: float
    bridge_absolute_error: float


@dataclass(frozen=True, slots=True)
class ConvergencePoint:
    path_count: int
    time_step_seconds: int
    analytical_probability: float
    discrete_probability: float
    bridge_probability: float
    discrete_absolute_error: float
    bridge_absolute_error: float
    discrete_standard_error: float
    bridge_standard_error: float


@dataclass(frozen=True, slots=True)
class SensitivityResult:
    oracle_config: OracleConfig
    expected_bad_debt: float
    bad_debt_probability: float
    expected_protocol_loss: float
    liquidation_eligibility_probability: float
    executed_liquidation_probability: float
    mean_oracle_publication_count: float
    mean_maximum_oracle_staleness_seconds: float
    tail_risk: tuple[TailRisk, ...]


@dataclass(frozen=True, slots=True)
class PairedComparison:
    baseline: OracleConfig
    alternative: OracleConfig
    expected_loss_difference: ConfidenceInterval
    expected_bad_debt_difference: ConfidenceInterval
    liquidation_probability_difference: ConfidenceInterval
