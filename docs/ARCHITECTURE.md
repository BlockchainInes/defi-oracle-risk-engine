# Architecture

## 1. System Architecture

| Layer | Responsibility |
|---|---|
| Computational Engine | Stochastic market dynamics, oracle publication, liquidation execution |
| Quantitative Risk | Loss distributions, exposure metrics, tail-risk estimation |
| Analytical Validation | Barrier probabilities, numerical convergence, statistical verification |
| Sensitivity Analysis | Oracle policy evaluation, paired scenario comparisons |
| Reporting | Structured risk outputs, analytical figures, execution metadata |
| Presentation | Interactive dashboard, command-line interface |

## 2. Architectural Constraints

- Computational and presentation layer isolation.
- Deterministic execution under fixed random seeds.
- Strict configuration and input validation.
- Explicit financial and statistical model assumptions.
- Financial accounting invariants.
- Analytical reference benchmarks.
- Reproducible simulation configurations.
- Offline execution.
- Cross-platform compatibility.

## 3. Computational Modules

| Module | Responsibility |
|---|---|
| `models.py` | Typed domain models and financial data structures |
| `config.py` | Configuration loading and validation |
| `market.py` | Geometric Brownian motion and Merton jump-diffusion |
| `oracle.py` | Heartbeat, deviation threshold, publication delay, staleness |
| `portfolio.py` | Collateral valuation, debt exposure, health factor |
| `liquidation.py` | Eligibility, repayment, collateral seizure, profitability, bad debt |
| `simulation.py` | Stochastic path generation and event orchestration |
| `analytical.py` | Closed-form barrier probabilities and Brownian bridge correction |
| `convergence.py` | Statistical convergence and discretization sensitivity |
| `risk_metrics.py` | Loss distributions, VaR, Expected Shortfall, confidence intervals |
| `sensitivity.py` | Oracle policy sensitivity and paired scenario evaluation |
| `reporting.py` | Structured risk reports and execution metadata |
| `cli.py` | Command-line execution interface |

## 4. Price Architecture

| Price Domain | Specification |
|---|---|
| Market | Stochastic collateral valuation |
| Oracle | Latest published reference price |
| Execution | Realizable collateral valuation |

| Component | Constraint |
|---|---|
| Market dynamics | Independent of oracle publication policy |
| Oracle state | Heartbeat, deviation, publication delay |
| Execution price | Exogenous proportional discount |
| Scenario comparison | Common random numbers |
| Price validation | Finite and strictly positive values |

## 5. Simulation Pipeline

| Stage | Operation |
|---:|---|
| 1 | Configuration validation |
| 2 | Position and market initialization |
| 3 | Stochastic path generation |
| 4 | Market state transition |
| 5 | Pending oracle publication |
| 6 | Oracle trigger evaluation and publication scheduling |
| 7 | Immediate publication processing |
| 8 | Health factor and liquidation eligibility |
| 9 | Repayment and collateral seizure calculation |
| 10 | Liquidator profitability evaluation |
| 11 | Liquidation execution |
| 12 | Position accounting |
| 13 | State and risk observation |
| 14 | Terminal exposure calculation |
| 15 | Statistical aggregation |
| 16 | Structured reporting |

Execution policy: deterministic event ordering.

## 6. Analytical Validation

| Component | Validation Method |
|---|---|
| GBM | Closed-form barrier-hitting probability |
| Barrier detection | Brownian bridge correction |
| Monte Carlo | Statistical convergence |
| Probability estimation | Wilson confidence intervals |
| Expected loss | Asymptotic confidence intervals |
| Time discretization | Step-size sensitivity |
| Jump-diffusion | Distributional and limiting-case tests |
| Oracle publication | Deterministic reference scenarios |
| Liquidation | Financial and accounting invariants |
| Policy comparison | Paired statistical estimators |

Analytical benchmark domain: continuous GBM reference model.

## 7. Presentation Architecture

### 7.1 Dashboard

| Component | Technology |
|---|---|
| Application framework | Streamlit |
| Interactive visualization | Plotly |
| Static analytical figures | Matplotlib |
| Presentation styling | CSS |
| Computational interface | Risk Engine |

### 7.2 Functional Views

| View | Responsibility |
|---|---|
| Risk Overview | Exposure indicators, expected bad debt, liquidation probability, tail risk |
| Oracle Risk Analysis | Parameter sensitivity, heatmaps, comparative risk metrics |
| Monte Carlo Simulation | Stochastic paths, loss distributions, confidence intervals |
| Model Validation | Analytical benchmarks, convergence, discretization sensitivity |
| Risk Reporting | Scenario comparison, structured report export |

### 7.3 Presentation Modules

| Module | Responsibility |
|---|---|
| `dashboard/app.py` | Application entry point and navigation |
| `dashboard/charts.py` | Analytical visualization |
| `dashboard/components.py` | Reusable interface components |
| `dashboard/styles.css` | Visual styling |
| `dashboard/views/overview.py` | Risk Overview |
| `dashboard/views/oracle_analysis.py` | Oracle Risk Analysis |
| `dashboard/views/monte_carlo.py` | Monte Carlo Simulation |
| `dashboard/views/validation.py` | Model Validation |
| `dashboard/views/risk_reporting.py` | Risk Reporting |

Financial and statistical computation: computational engine only.

## 8. Configuration and Data

| Domain | Parameters |
|---|---|
| Market | Initial price, drift, volatility, jump intensity, jump distribution |
| Collateral | Asset quantity, initial debt |
| Liquidation | Threshold, bonus, close factor |
| Oracle | Heartbeat, deviation threshold, publication delay |
| Execution | Price discount, execution cost |
| Simulation | Horizon, time increment, path count |
| Reproducibility | Random seed, generator configuration |
| Statistics | Confidence levels, tail-risk quantiles |

| Resource | Responsibility |
|---|---|
| `configs/baseline.json` | Baseline simulation configuration |
| `data/fixtures/` | Deterministic reference data |
| `reports/` | Generated analytical outputs |
| `pyproject.toml` | Package and tooling configuration |
| `requirements.lock` | Dependency version locking |

Parameter provenance: synthetic assumptions and independently verified external references.

## 9. Reporting

| Output | Format |
|---|---|
| Simulation configuration | JSON |
| Risk metrics | JSON, CSV |
| Scenario comparisons | JSON, CSV |
| Sensitivity matrices | CSV |
| Analytical benchmarks | JSON, CSV |
| Convergence results | JSON, CSV |
| Analytical figures | Static visualization |
| Execution metadata | JSON |

Report metadata:

- Model configuration.
- Oracle policy parameters.
- Initial lending exposure.
- Execution assumptions.
- Random seed.
- Simulation horizon.
- Time increment.
- Path count.
- Confidence levels.
- Dependency versions.

## 10. Verification Architecture

| Domain | Framework |
|---|---|
| Unit testing | pytest |
| Integration testing | pytest |
| Analytical validation | pytest, SciPy |
| Property-based testing | Hypothesis |
| Dashboard testing | Streamlit AppTest |
| Static type checking | mypy |
| Code quality | Ruff |
| Coverage measurement | pytest-cov |
| Continuous integration | GitHub Actions |

| Test Directory | Verification Scope |
|---|---|
| `tests/unit/` | Component behavior |
| `tests/integration/` | End-to-end simulation and reporting |
| `tests/analytical/` | Mathematical reference benchmarks |
| `tests/property/` | Financial and numerical invariants |
| `tests/ui/` | Dashboard behavior |

## 11. Execution Environment

| Component | Specification |
|---|---|
| Runtime | Python 3.12 |
| Numerical computation | NumPy |
| Statistical computation | SciPy |
| Data processing | pandas |
| Interactive dashboard | Streamlit |
| Interactive visualization | Plotly |
| Static visualization | Matplotlib |
| Local execution | Windows, PowerShell |
| CI platforms | Windows, Ubuntu |
| Dependency management | Python virtual environment, lockfile |
| External services | None required |
| Blockchain RPC | Not required |
| Wallet integration | Not required |
| Containerization | Not required |

## 12. Scope Boundaries

| Domain | Specification |
|---|---|
| Collateral exposure | Single asset, ETH/USD |
| Debt denomination | Constant reference currency value |
| Market dynamics | GBM and Merton jump-diffusion |
| Oracle policy | Heartbeat, deviation, publication delay |
| Oracle staleness | Diagnostic measurement |
| Liquidation | Discrete event execution |
| Execution discount | Exogenous |
| Execution costs | Fixed |
| Interest accrual | Excluded |
| Multi-asset correlation | Excluded |
| Endogenous market impact | Excluded |
| Liquidation cascades | Excluded |
| Tokenized real-world assets | Excluded |
| Live protocol integration | Excluded |
| Empirical market calibration | Not established |
| Operational scope | Offline quantitative risk analysis |
