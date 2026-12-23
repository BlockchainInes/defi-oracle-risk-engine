# DeFi Oracle Risk Engine

[![Continuous Integration](https://github.com/BlockchainInes/defi-oracle-risk-engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BlockchainInes/defi-oracle-risk-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![Core Coverage](https://img.shields.io/badge/Core%20Coverage-100%25-brightgreen)
![Tests](https://img.shields.io/badge/Tests-1778%20Passed-brightgreen)
![Platforms](https://img.shields.io/badge/Platforms-Windows%20%7C%20Linux-0078D4)
![Version](https://img.shields.io/badge/Version-1.0.0-0D9488)

**Quantitative Risk Analytics · Oracle Infrastructure · DeFi Lending · Stochastic Financial Modelling**

## Executive Overview

DeFi Oracle Risk Engine is a quantitative risk analytics framework for evaluating oracle-induced liquidation exposure, collateral deterioration, bad debt formation and tail-loss distributions in collateralized decentralized lending protocols.

The engine integrates stochastic market dynamics, configurable oracle publication policies, liquidation execution mechanics and statistical risk estimation within a reproducible computational architecture.

Its analytical framework combines geometric Brownian motion, Merton jump-diffusion, Monte Carlo simulation, common random numbers, continuous GBM barrier estimation, Brownian bridge correction and numerical convergence analysis.

An interactive analytics dashboard provides multidimensional oracle sensitivity analysis, market trajectory inspection, liquidation diagnostics, analytical model validation and structured financial risk reporting.

![Active Scenario Risk Overview](docs/screenshots/dashboard-active-scenario-risk-overview.png)

## Key Quantitative Findings

### Financial Risk Exposure

The reference risk assessment comprises 2,000 Monte Carlo paths under a seven-day simulation horizon with a 90-second oracle publication delay.

| Risk Indicator | Simulation Result |
|---|---:|
| Expected protocol loss | $21.60 |
| Expected bad debt | $21.60 |
| Bad debt probability | 2.00% |
| Executed liquidation probability | 27.90% |
| Expected loss — 95% confidence interval | $12.97–$30.22 |
| Value at Risk — 95% | $0.00 |
| Expected Shortfall — 95% | $431.92 |
| Value at Risk — 99% | $853.75 |
| Expected Shortfall — 99% | $1,758.71 |

### Tail-Risk Concentration

The simulated protocol loss distribution exhibits substantial tail-risk concentration.

- A 95% Value at Risk of zero coexists with a 95% Expected Shortfall of $431.92.
- At the 99% confidence level, Expected Shortfall reaches $1,758.71, exceeding the corresponding Value at Risk of $853.75.
- Executed liquidations occur in 27.90% of simulated paths, while terminal bad debt occurs in 2.00%.

These results demonstrate the importance of complementary tail-risk measures and the distinction between liquidation activity and terminal credit losses.

### Analytical Benchmark Performance

The continuous GBM barrier-hitting probability provides an analytical reference for evaluating Monte Carlo estimation accuracy.

| Validation Indicator | Result |
|---|---:|
| Monte Carlo paths | 10,000 |
| Analytical barrier probability | 24.3621% |
| Discrete Monte Carlo estimate | 23.64% |
| Brownian bridge estimate | 24.14% |
| Discrete absolute estimation error | 0.7221 pp |
| Bridge-corrected absolute estimation error | 0.2221 pp |
| Relative reduction in absolute estimation error | 69.24% |

Brownian bridge correction reduces the observed absolute estimation error by approximately 69.24% relative to discrete barrier detection in the documented benchmark.

This improvement is specific to the evaluated GBM configuration and does not imply equivalent accuracy gains across all stochastic market models.

### Oracle Infrastructure Risk

The multidimensional sensitivity framework evaluates three complementary dimensions of oracle policy performance:

| Risk Dimension | Assessment Metric |
|---|---|
| Financial exposure | Expected terminal protocol loss |
| Information freshness | Mean maximum oracle staleness |
| Operational intensity | Mean oracle publication count |

Common random numbers enable controlled comparisons across alternative heartbeat intervals, deviation thresholds and publication delays.

Oracle publication activity, information freshness and financial exposure constitute distinct assessment dimensions. Policy effectiveness must therefore be evaluated jointly rather than through publication frequency or staleness alone.

### Risk Management Implications

- Value at Risk alone may underrepresent exposure to low-probability, high-severity credit losses.
- Expected Shortfall provides complementary insight into the magnitude of extreme loss outcomes.
- Liquidation frequency is not equivalent to terminal protocol loss probability.
- Oracle policy assessment requires joint consideration of financial and operational risk indicators.
- Analytical benchmarking provides an independent reference for numerical estimation accuracy.
- Reproducible scenario configurations and paired policy comparisons support controlled quantitative risk assessment.

All reported findings are conditional on the specified synthetic market dynamics, oracle publication policies, position parameters and execution assumptions. They do not constitute empirical estimates of a live lending protocol's financial exposure.

## Core Capabilities

| Domain | Capabilities |
|---|---|
| Stochastic Market Modelling | Geometric Brownian motion, Merton jump-diffusion, configurable volatility and jump parameters |
| Oracle Infrastructure | Heartbeat, deviation thresholds, publication latency, pending publications and price staleness |
| Liquidation Mechanics | Health factor monitoring, close factors, collateral seizure, liquidation incentives and execution profitability |
| Credit Risk | Terminal bad debt, unrecoverable debt and protocol loss estimation |
| Tail Risk | Empirical Value at Risk and Expected Shortfall |
| Statistical Estimation | Confidence intervals, probability estimation and sampling diagnostics |
| Oracle Policy Analysis | Multidimensional sensitivity grids and paired policy comparisons |
| Variance Reduction | Common random numbers for comparative oracle policy analysis |
| Analytical Validation | Closed-form GBM barrier probabilities and Brownian bridge correction |
| Numerical Validation | Path-count convergence and time-discretization analysis |
| Risk Reporting | Structured JSON and CSV exports with reproducibility metadata |
| Quality Assurance | Automated tests, property-based verification, branch coverage and cross-platform CI |

## Interactive Risk Analytics

The dashboard integrates five analytical domains within a unified risk assessment environment.

### 01 — Risk Overview

Consolidated assessment of liquidation exposure, expected bad debt, protocol losses, tail-risk measures and oracle operational characteristics.

Key indicators include:

- Expected protocol loss
- Bad debt probability
- Liquidation eligibility probability
- Executed liquidation probability
- Expected Shortfall
- Maximum protocol loss
- Oracle publication frequency
- Maximum oracle staleness

### 02 — Oracle Risk Analysis

Multidimensional evaluation of oracle publication policies across configurable heartbeat intervals, deviation thresholds and publication delays.

Comparative analysis incorporates common random numbers to isolate policy-dependent effects from differences in underlying market realizations.

The analytical framework evaluates three complementary dimensions of oracle infrastructure risk:

| Analytical Dimension | Risk Indicator |
|---|---|
| Financial Exposure | Expected protocol loss |
| Operational Intensity | Mean oracle publication count |
| Information Freshness | Mean maximum oracle staleness |

#### Oracle Policy Scenario Grid

Configurable combinations of heartbeat intervals and relative deviation thresholds are evaluated under a specified publication delay and Monte Carlo sample size.

![Oracle Policy Scenario Grid](docs/screenshots/dashboard-oracle-policy-scenario-grid.png)

#### Oracle Staleness Sensitivity

Quantification of maximum published-price age across alternative oracle configurations.

The sensitivity surface represents the mean of pathwise maximum staleness observations, exposing the interaction between heartbeat constraints, deviation-triggered updates and publication latency.

![Oracle Staleness Sensitivity Heatmap](docs/screenshots/dashboard-oracle-staleness-heatmap.png)

#### Protocol Loss Sensitivity

Evaluation of expected terminal protocol losses across alternative oracle publication policies.

The financial risk surface captures policy-dependent differences in liquidation execution, residual collateral exposure and terminal bad debt under controlled stochastic market realizations.

![Oracle Protocol Loss Sensitivity Heatmap](docs/screenshots/dashboard-oracle-protocol-loss-heatmap.png)

#### Oracle Publication Frequency

Assessment of publication activity across alternative heartbeat and deviation configurations.

Publication counts provide an operational activity indicator for comparative policy analysis. They do not constitute a direct estimate of transaction fees or infrastructure expenditure.

![Oracle Publication Frequency Heatmap](docs/screenshots/dashboard-oracle-publication-frequency-heatmap.png)

#### Comparative Policy Assessment

| Dimension | Evaluation |
|---|---|
| Financial Risk | Expected protocol loss and bad debt probability |
| Liquidation Exposure | Eligibility and executed liquidation probabilities |
| Oracle Freshness | Mean maximum oracle staleness |
| Operational Activity | Mean publication count |
| Tail Exposure | Value at Risk and Expected Shortfall |
| Statistical Comparison | Paired differences and confidence intervals |

The sensitivity framework supports joint evaluation of financial exposure, information freshness and oracle publication activity.

Policy-dependent effects remain conditional on the specified market dynamics, execution assumptions and simulation horizon.

### 03 — Monte Carlo Simulation

Pathwise simulation of stochastic market dynamics, oracle publications, execution prices, collateral balances and liquidation events.

The simulation architecture supports both aggregate statistical risk estimation and granular inspection of individual market realizations.

#### Stochastic Market Price Trajectories

Simulated price trajectories capture continuous diffusion, volatility-driven fluctuations and discontinuous market movements under the configured stochastic process.

![Monte Carlo Market Price Trajectories](docs/screenshots/dashboard-monte-carlo-market-price-trajectories.png)

#### Individual Path Analysis

Path-level diagnostics provide visibility into the temporal divergence between market prices, published oracle prices and executable collateral valuations.

The analytical environment supports inspection of oracle publication delays, market dislocations and the evolution of individual collateralized positions.

![Monte Carlo Individual Path Analysis](docs/screenshots/dashboard-monte-carlo-individual-path-analysis.png)

#### Health Factor and Oracle Staleness

Combined path diagnostics expose the interaction between collateral price deterioration, oracle information freshness and liquidation eligibility.

The separation of market, oracle and execution prices supports analysis of valuation discrepancies and their implications for liquidation execution.

![Health Factor and Oracle Staleness](docs/screenshots/dashboard-monte-carlo-health-factor-oracle-staleness.png)

#### Liquidation Dynamics

Event-level visualization captures the interaction between adverse market movements, health factor deterioration and executed liquidation events.

Liquidation execution remains conditional on repayment capacity, collateral availability and positive net liquidator profitability.

![Liquidation Dynamics](docs/screenshots/dashboard-monte-carlo-liquidation-dynamics.png)

#### Liquidation and Position Recovery

Post-liquidation position diagnostics track changes in outstanding debt, remaining collateral and health factor following executed liquidation events.

The analysis distinguishes liquidation eligibility from actual execution and supports assessment of residual collateral exposure and position recovery under the specified execution assumptions.

![Liquidation and Position Recovery](docs/screenshots/dashboard-monte-carlo-liquidation-and-position-recovery.png)

#### Pathwise Risk Diagnostics

| Analytical Dimension | Observed State |
|---|---|
| Market Dynamics | Simulated market price |
| Oracle Valuation | Published oracle price |
| Execution Valuation | Discount-adjusted executable price |
| Information Freshness | Oracle staleness |
| Position Solvency | Health factor |
| Collateral Exposure | Outstanding collateral quantity |
| Credit Exposure | Outstanding debt |
| Liquidation Eligibility | Threshold breach |
| Liquidation Execution | Executed liquidation events |
| Economic Loss | Residual bad debt |

### 04 — Model Validation

Analytical and numerical verification against continuous GBM barrier-hitting probabilities.

Validation incorporates:

- Closed-form analytical reference probabilities
- Discrete barrier detection
- Brownian bridge correction
- Absolute estimation errors
- Statistical confidence intervals
- Path-count convergence
- Time-step convergence

![Analytical Benchmark Validation](docs/screenshots/dashboard-analytical-benchmark-validation.png)

![Statistical Estimation Diagnostics](docs/screenshots/dashboard-model-validation-statistical-diagnostics.png)

### 05 — Risk Reporting

Structured aggregation of financial risk indicators, statistical estimates, tail-loss distributions and computational reproducibility metadata.

![Executive Risk Summary](docs/screenshots/dashboard-executive-risk-summary.png)

![Tail Risk Analysis](docs/screenshots/dashboard-risk-reporting-tail-risk-analysis.png)

![Reproducibility and Report Export](docs/screenshots/dashboard-risk-reporting-reproducibility-and-export.png)

## Quantitative Risk Framework

### Geometric Brownian Motion

The market price process is defined by:

```math
dS_t = \mu S_t\,dt + \sigma S_t\,dW_t
```

The exact discrete transition is:

```math
S_{t+\Delta t} = S_t \exp\left[\left(\mu-\frac{\sigma^2}{2}\right)\Delta t+\sigma\sqrt{\Delta t}\,Z\right]
```

| Parameter | Definition |
|---|---|
| $S_t$ | Market price |
| $\mu$ | Annualized drift |
| $\sigma$ | Annualized volatility |
| $\Delta t$ | Time increment in years |
| $Z$ | Standard normal random variable |

### Merton Jump-Diffusion

Discontinuous market movements are represented through a compensated jump-diffusion process:

```math
S_{t+\Delta t} = S_t \exp\left[\left(\mu-\lambda\kappa-\frac{\sigma^2}{2}\right)\Delta t+\sigma\sqrt{\Delta t}\,Z+\sum_{j=1}^{N_{\Delta t}}Y_j\right]
```

```math
N_{\Delta t}\sim\mathrm{Poisson}(\lambda\Delta t)
```

```math
Y_j\sim\mathcal{N}(\mu_J,\sigma_J^2)
```

```math
\kappa=\exp\left(\mu_J+\frac{\sigma_J^2}{2}\right)-1
```

| Parameter | Definition |
|---|---|
| $\lambda$ | Annualized jump intensity |
| $\mu_J$ | Mean logarithmic jump size |
| $\sigma_J$ | Jump-size volatility |
| $\kappa$ | Expected proportional jump adjustment |

The compensated drift preserves the specified expected market return under the model assumptions.

## Oracle Publication Model

The oracle subsystem maintains distinct market, published oracle and executable price states.

An oracle update is triggered by heartbeat expiration or relative price deviation:

```math
t-t_p\geq H
```

or

```math
\frac{|S_t-P_t^{oracle}|}{P_t^{oracle}}\geq\varepsilon
```

| Parameter | Definition |
|---|---|
| $H$ | Heartbeat interval |
| $\varepsilon$ | Relative deviation threshold |
| $t_p$ | Last publication timestamp |
| $\tau$ | Configured publication delay |

The publication schedule is defined by:

```math
t_{scheduled}=t_{trigger}+\tau
```

Publication occurs at the first eligible simulation timestamp.

The pending publication retains the market price observed at trigger time.

Oracle staleness is measured as:

```math
A_t=t-t_p
```

The model supports heartbeat-driven, deviation-driven and combined update triggers, including immediate and delayed publication.

### Oracle Operational Metrics

For path $i$, the maximum oracle staleness is defined as:

```math
A_i^{max}=\max_{t\in\mathcal{T}}A_{i,t}
```

The corresponding Monte Carlo estimator is:

```math
\widehat{\mathbb{E}}[A^{max}]=\frac{1}{N}\sum_{i=1}^{N}A_i^{max}
```

Mean publication activity is defined as:

```math
\widehat{\mathbb{E}}[U]=\frac{1}{N}\sum_{i=1}^{N}U_i
```

where $U_i$ denotes the recorded oracle publication count for path $i$.

These operational metrics complement the financial loss estimators within the oracle sensitivity framework.

## Liquidation and Credit Risk

### Health Factor

For positive outstanding debt:

```math
HF_t=\frac{q_tP_t^{oracle}\theta}{D_t}
```

Liquidation eligibility is defined by:

```math
HF_t<1
```

| Parameter | Definition |
|---|---|
| $q_t$ | Outstanding collateral quantity |
| $D_t$ | Outstanding debt |
| $\theta$ | Liquidation threshold |
| $P_t^{oracle}$ | Published oracle price |

### Liquidation Barrier

For a fixed positive collateral quantity and outstanding debt:

```math
B=\frac{D}{q\theta}
```

### Execution Price

```math
P_t^{exec}=S_t(1-s)
```

where $s$ represents the configured execution discount.

### Liquidation Repayment

```math
R_t=\min\left(D_t,cD_t,\frac{q_tP_t^{oracle}}{1+b}\right)
```

### Collateral Seizure

```math
Q_t=\frac{R_t(1+b)}{P_t^{oracle}}
```

### Liquidator Profitability

```math
\Pi_t=Q_tP_t^{exec}-R_t-C
```

Execution requires liquidation eligibility, positive repayment capacity and positive net liquidator profit.

| Parameter | Definition |
|---|---|
| $c$ | Close factor |
| $b$ | Liquidation bonus |
| $C$ | Fixed execution cost |

### Position Transition

Following an executed liquidation:

```math
D_{t+1}=D_t-R_t
```

```math
q_{t+1}=q_t-Q_t
```

### Terminal Bad Debt

```math
L_T=\max\left(D_T-q_TP_T^{exec},0\right)
```

Terminal protocol loss is defined as terminal economic bad debt under the implemented accounting convention.

Realized unrecoverable debt, liquidation repayments, collateral seizure and liquidator profits are reported separately.

## Statistical Risk Measures

### Expected Protocol Loss

```math
\widehat{\mathbb{E}}[L]=\frac{1}{N}\sum_{i=1}^{N}L_i
```

### Bad Debt Probability

```math
\widehat{p}_{BD}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}_{\{L_i>0\}}
```

### Value at Risk

```math
\mathrm{VaR}_{\alpha}(L)=\inf\left\{x:F_L(x)\geq\alpha\right\}
```

### Expected Shortfall

```math
\mathrm{ES}_{\alpha}(L)=\frac{1}{1-\alpha}\int_{\alpha}^{1}\mathrm{VaR}_u(L)\,du
```

Expected Shortfall is evaluated using empirical quantile integration with fractional tail weighting.

### Statistical Confidence Intervals

| Estimator | Method |
|---|---|
| Event probability | Wilson score interval |
| Expected loss | Asymptotic normal confidence interval |
| Expected bad debt | Asymptotic normal confidence interval |
| Paired policy difference | Confidence interval of paired observations |

### Common Random Numbers

Oracle policy comparisons preserve the underlying market realizations across alternative publication configurations.

For baseline policy $A$ and alternative policy $B$:

```math
\Delta L_i=L_i^{(B)}-L_i^{(A)}
```

```math
\widehat{\Delta L}=\frac{1}{N}\sum_{i=1}^{N}\Delta L_i
```

The paired estimator quantifies policy-dependent differences in expected losses, bad debt and executed liquidation probabilities.

## Analytical and Numerical Validation

### Continuous GBM Barrier Probability

For an initial price above a fixed lower barrier, positive volatility and a positive observation horizon:

```math
x=\ln\left(\frac{S_0}{B}\right)
```

```math
m=\mu-\frac{\sigma^2}{2}
```

```math
\begin{aligned}
p_B(T)={}&\Phi\left(\frac{-x-mT}{\sigma\sqrt{T}}\right)\\
&+\exp\left(-\frac{2mx}{\sigma^2}\right)\Phi\left(\frac{-x+mT}{\sigma\sqrt{T}}\right)
\end{aligned}
```

The analytical implementation includes boundary handling for initial barrier breaches, deterministic trajectories and zero-duration horizons.

### Brownian Bridge Correction

For adjacent logarithmic market observations above the logarithmic barrier:

```math
p_i=\exp\left[-\frac{2(X_i-a)(X_{i+1}-a)}{\sigma^2\Delta t}\right]
```

where:

```math
X_i=\ln(S_i),\qquad a=\ln(B)
```

Brownian bridge correction addresses unobserved barrier crossings between discrete GBM observations.

The correction is restricted to the continuous GBM validation framework and is not applied as an analytical approximation to the full jump-diffusion liquidation process.

### Convergence Analysis

| Dimension | Evaluation |
|---|---|
| Path count | Sampling error under fixed time discretization |
| Time step | Discretization error under fixed path count |
| Discrete estimator | Absolute deviation from analytical probability |
| Bridge estimator | Absolute deviation from analytical probability |
| Statistical precision | Estimated standard error |

## Baseline Risk Scenario

The reference configuration defines a synthetic ETH/USD collateralized lending position.

| Market Parameter | Baseline |
|---|---:|
| Market model | Merton jump-diffusion |
| Initial market price | $3,000 |
| Annualized drift | 0% |
| Annualized volatility | 80% |
| Annualized jump intensity | 12 |
| Mean logarithmic jump size | -0.10 |
| Jump-size volatility | 0.15 |

| Oracle Parameter | Baseline |
|---|---:|
| Heartbeat | 3,600 seconds |
| Deviation threshold | 0.50% |
| Publication delay | 60 seconds |

| Position Parameter | Baseline |
|---|---:|
| Collateral quantity | 10 ETH |
| Outstanding debt | $21,000 |
| Liquidation threshold | 80% |
| Liquidation bonus | 5% |
| Close factor | 50% |
| Execution discount | 1% |
| Execution cost | $15 |

| Simulation Parameter | Baseline |
|---|---:|
| Horizon | 7 days |
| Time step | 60 seconds |
| Monte Carlo paths | 2,000 |
| Random seed | 42 |
| Confidence level | 95% |
| Tail-risk confidence levels | 95%, 99% |

Configuration: [`configs/baseline.json`](configs/baseline.json)

Dashboard screenshots may represent alternative scenario configurations.

## System Architecture

```mermaid
flowchart TD
    A[Scenario Configuration] --> B[Stochastic Market Engine]
    A --> C[Oracle Publication Engine]
    A --> D[Position and Execution Parameters]

    B --> E[Pathwise Simulation]
    C --> E
    D --> E

    E --> F[Portfolio State]
    F --> G[Liquidation Engine]
    G --> F
    E --> H[Path Results]
    G --> H

    H --> I[Statistical Risk Engine]
    H --> J[Oracle Policy Sensitivity]
    A --> K[Analytical Validation]
    K --> L[Convergence Analysis]

    I --> M[Structured Reporting]
    J --> M
    L --> M

    M --> N[JSON and CSV Exports]

    I --> O[Interactive Dashboard]
    J --> O
    H --> O
    L --> O
    M --> O
```

### Engine Components

| Module | Responsibility |
|---|---|
| `models.py` | Immutable domain models and typed result structures |
| `config.py` | Configuration loading and parameter validation |
| `market.py` | Stochastic market process generation |
| `oracle.py` | Oracle triggers, pending publications and staleness |
| `portfolio.py` | Position accounting and collateral risk |
| `liquidation.py` | Repayment capacity, seizure and execution profitability |
| `simulation.py` | Pathwise event orchestration |
| `analytical.py` | Closed-form GBM validation and bridge estimation |
| `convergence.py` | Numerical convergence analysis |
| `risk_metrics.py` | Statistical estimators and tail-risk measures |
| `sensitivity.py` | Oracle policy analysis and paired comparisons |
| `reporting.py` | Structured reporting and reproducibility metadata |
| `cli.py` | Command-line execution interface |

### Repository Structure

```text
defi-oracle-risk-engine/
├── .github/
│   └── workflows/
│       └── ci.yml
├── .streamlit/
│   └── config.toml
├── configs/
│   └── baseline.json
├── dashboard/
│   ├── app.py
│   ├── charts.py
│   ├── components.py
│   ├── styles.css
│   └── views/
│       ├── overview.py
│       ├── oracle_analysis.py
│       ├── monte_carlo.py
│       ├── validation.py
│       └── risk_reporting.py
├── docs/
│   ├── ARCHITECTURE.md
│   ├── METHODOLOGY.md
│   ├── MODEL_LIMITATIONS.md
│   ├── SOURCES.md
│   └── screenshots/
├── reports/
├── src/
│   └── risk_engine/
│       ├── __init__.py
│       ├── analytical.py
│       ├── cli.py
│       ├── config.py
│       ├── convergence.py
│       ├── liquidation.py
│       ├── market.py
│       ├── models.py
│       ├── oracle.py
│       ├── portfolio.py
│       ├── reporting.py
│       ├── risk_metrics.py
│       ├── sensitivity.py
│       └── simulation.py
├── tests/
│   ├── analytical/
│   ├── integration/
│   ├── property/
│   └── unit/
├── LICENSE
├── pyproject.toml
├── requirements.lock
└── README.md
```

## Verification and Quality Assurance

The verification framework covers configuration validation, stochastic market generation, oracle state transitions, liquidation accounting, statistical estimators, analytical benchmarks, numerical convergence, report serialization and command-line execution.

### Verified Test Results

| Metric | Result |
|---|---:|
| Automated tests passed | 1,778 |
| Failed tests | 0 |
| Executable statements | 1,378 |
| Uncovered statements | 0 |
| Branches | 426 |
| Partial branches | 0 |
| Core engine coverage | 100.00% |
| Enforced coverage threshold | 95.00% |

Reference verification environment: Windows, Python 3.12.7.

Coverage includes the complete `risk_engine` package and CLI. Dashboard source code is outside the measured coverage scope.

### Module Coverage

| Module | Statements | Branches | Coverage |
|---|---:|---:|---:|
| Analytical | 108 | 42 | 100% |
| CLI | 178 | 56 | 100% |
| Configuration | 119 | 40 | 100% |
| Convergence | 29 | 16 | 100% |
| Liquidation | 63 | 30 | 100% |
| Market | 107 | 44 | 100% |
| Domain Models | 219 | 0 | 100% |
| Oracle | 100 | 44 | 100% |
| Portfolio | 96 | 32 | 100% |
| Reporting | 135 | 48 | 100% |
| Risk Metrics | 99 | 28 | 100% |
| Sensitivity | 51 | 22 | 100% |
| Simulation | 74 | 24 | 100% |
| **Total** | **1,378** | **426** | **100%** |

### Verification Domains

- Unit verification
- End-to-end integration verification
- Analytical reference verification
- Property-based invariant verification
- Deterministic reproducibility
- Debt and collateral conservation
- Oracle publication consistency
- Liquidation profitability constraints
- Tail-risk estimator properties
- Report serialization and export integrity
- CLI execution and error handling

### Continuous Integration

GitHub Actions executes the verification pipeline across Windows and Ubuntu 24.04 using Python 3.12.

| Quality Gate | Tool |
|---|---|
| Dependency consistency | pip |
| Numerical runtime verification | Python |
| Domain model verification | Python |
| Static linting | Ruff |
| Formatting verification | Ruff |
| Strict static type verification | mypy |
| Automated testing | pytest |
| Property-based verification | Hypothesis |
| Statement and branch coverage | pytest-cov |

Workflow: [Continuous Integration](.github/workflows/ci.yml)

Execution history: [GitHub Actions](https://github.com/BlockchainInes/defi-oracle-risk-engine/actions)

The coverage and test-count badges represent the verified reference test run. The continuous integration badge reflects the current workflow status.

## Installation and Execution

### Runtime Requirements

- Python 3.12
- Git
- Windows or Linux

No blockchain RPC endpoint, API credentials, wallet, Docker environment or external market data service is required for scenario execution.

### Windows — PowerShell

```powershell
git clone https://github.com/BlockchainInes/defi-oracle-risk-engine.git
cd defi-oracle-risk-engine

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.lock
python -m pip install --no-deps --no-build-isolation -e .
```

### Linux

```bash
git clone https://github.com/BlockchainInes/defi-oracle-risk-engine.git
cd defi-oracle-risk-engine

python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.lock
python -m pip install --no-deps --no-build-isolation -e .
```

### Dashboard Execution

```bash
python -m streamlit run dashboard/app.py
```

Local dashboard endpoint:

```text
http://127.0.0.1:8501
```

### Command-Line Interface

```bash
defi-oracle-risk --help
```

### Verification

```bash
python -m ruff check .
python -m ruff format --check .
python -m mypy src/risk_engine
python -m pytest --cov=risk_engine --cov-branch --cov-report=term-missing --cov-fail-under=95
```

## Structured Risk Reporting

The reporting subsystem provides machine-readable analytical outputs with versioned schemas and computational reproducibility metadata.

| Report | Format |
|---|---|
| Simulation results | JSON |
| Statistical risk summary | CSV |
| Path-level results | CSV |
| Path observations | CSV |
| Tail-risk measures | CSV |
| Oracle sensitivity analysis | JSON / CSV |
| Paired oracle policy comparison | JSON / CSV |
| Analytical validation | JSON / CSV |
| Path-count convergence | CSV |
| Time-step convergence | CSV |

### Reference Reports

- [Simulation Report](reports/cli_simulation.json)
- [Statistical Risk Summary](reports/cli_simulation/risk_summary.csv)
- [Tail-Risk Estimates](reports/cli_simulation/tail_risk.csv)
- [Oracle Sensitivity Analysis](reports/cli_sensitivity.json)
- [Paired Oracle Policy Comparison](reports/cli_comparison.json)
- [Analytical Validation](reports/cli_validation.json)
- [Numerical Convergence](reports/cli_convergence.json)

### Reproducibility Metadata

| Attribute | Scope |
|---|---|
| Schema version | Report structure |
| Engine version | Implementation identification |
| Python version | Runtime identification |
| Operating system | Execution environment |
| System architecture | Platform identification |
| NumPy version | Numerical computation |
| SciPy version | Statistical computation |
| pandas version | Data processing |
| Scenario configuration | Model parameterization |
| Random seed | Stochastic reproducibility |

Deterministic random seeds and pinned dependencies support repeatable numerical experiments within a controlled execution environment.

Bitwise equivalence across different platforms and numerical library implementations is not assumed.

## Model Scope and Limitations

The engine implements a single-collateral quantitative risk framework under explicitly defined market, oracle and execution assumptions.

| Domain | Model Boundary |
|---|---|
| Market dynamics | Parametric stochastic processes |
| Market calibration | Synthetic scenario parameters |
| Collateral | Single-asset exposure |
| Debt | Fixed denomination without interest accrual |
| Oracle infrastructure | Configurable publication policy abstraction |
| Oracle staleness | Diagnostic metric without automatic stale-price rejection |
| Publication activity | Publication counts without transaction fee modelling |
| Execution | Exogenous discount and fixed execution cost |
| Liquidity | No endogenous market depth model |
| Protocol interaction | No liquidation cascades or cross-protocol contagion |
| Analytical validation | Continuous GBM barrier framework |
| Data infrastructure | Offline scenario execution |

The framework does not represent a calibrated live lending protocol, a production liquidation service or a protocol-specific solvency certification.

Full model assumptions and methodological boundaries are documented in [Model Limitations](docs/MODEL_LIMITATIONS.md).

## Technical Documentation

| Document | Scope |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Component boundaries, system structure and execution architecture |
| [Methodology](docs/METHODOLOGY.md) | Mathematical definitions, event ordering and statistical estimators |
| [Model Limitations](docs/MODEL_LIMITATIONS.md) | Assumptions, exclusions and analytical boundaries |
| [Sources](docs/SOURCES.md) | Financial mathematics, statistical methods and technical references |
| [Verification Evidence](docs/screenshots/) | Dashboard outputs and verification records |

## Technology Stack

| Layer | Technologies |
|---|---|
| Core Engine | Python 3.12 |
| Numerical Computing | NumPy |
| Statistical Computing | SciPy |
| Data Processing | pandas |
| Interactive Analytics | Streamlit, Plotly |
| Scientific Visualization | Matplotlib |
| Automated Verification | pytest, Hypothesis |
| Coverage Analysis | pytest-cov |
| Static Analysis | Ruff, mypy |
| Continuous Integration | GitHub Actions |
| Dependency Management | pip, pinned dependency lockfile |
| Reporting | JSON, CSV |

## Application Domains

- Quantitative DeFi risk assessment
- Oracle infrastructure risk analysis
- Collateralized lending risk modelling
- Liquidation mechanism evaluation
- Digital asset credit risk
- Tail-loss estimation
- Comparative oracle policy analysis
- Blockchain financial infrastructure research
- Numerical risk model validation

## Author

**Ines Krueger**

Blockchain Architecture · Digital Asset Infrastructure · Smart Contract Security · Quantitative DeFi Risk Engineering

[GitHub — BlockchainInes](https://github.com/BlockchainInes)

## License

See [LICENSE](LICENSE).
