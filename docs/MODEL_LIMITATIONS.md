# Model Limitations

## 1. Market Dynamics

| Dimension | Limitation |
|---|---|
| Asset universe | Single collateral asset |
| Price dynamics | GBM and Merton jump-diffusion |
| Volatility | Constant within each scenario |
| Drift | Constant within each scenario |
| Jump intensity | Constant Poisson intensity |
| Jump distribution | Independent log-normal jump factors |
| Market regimes | No regime-switching dynamics |
| Asset correlation | Not modeled |
| Volatility clustering | Not modeled |
| Market calibration | Synthetic parameterization |

## 2. Oracle Model

| Dimension | Limitation |
|---|---|
| Publication mechanism | Heartbeat and deviation triggers |
| Publication delay | Fixed scenario parameter |
| Pending publications | Single pending update |
| Price observation | Trigger-time market price snapshot |
| Event timing | Discrete simulation grid |
| Staleness | Diagnostic measurement |
| Stale-price rejection | Not modeled |
| Oracle consensus | Not modeled |
| Network congestion | Not modeled |
| Oracle manipulation | Not modeled |
| Feed aggregation | Not modeled |
| External reference parameters | Subject to independent verification |

## 3. Lending Exposure

| Dimension | Limitation |
|---|---|
| Collateral composition | Single asset |
| Debt denomination | Constant reference currency value |
| Interest accrual | Excluded |
| Additional borrowing | Excluded |
| Collateral deposits | Excluded |
| Voluntary repayments | Excluded |
| Liquidation threshold | Fixed |
| Liquidation bonus | Fixed |
| Close factor | Fixed |
| Protocol-specific mechanics | Abstracted |

## 4. Liquidation Execution

| Dimension | Limitation |
|---|---|
| Execution frequency | Maximum one liquidation per position per time step |
| Liquidator participation | Deterministic profitability condition |
| Execution costs | Fixed and exogenous |
| Execution discount | Fixed and exogenous |
| Market liquidity | Exogenous execution assumptions |
| Order book dynamics | Not modeled |
| Endogenous price impact | Not modeled |
| Liquidator competition | Not modeled |
| Transaction ordering | Deterministic simulation ordering |
| MEV | Not modeled |
| Liquidation cascades | Not modeled |

## 5. Statistical Estimation

| Dimension | Limitation |
|---|---|
| Monte Carlo estimation | Finite-sample uncertainty |
| Rare-event estimation | Limited tail-event observations |
| Expected loss intervals | Asymptotic normal approximation |
| Probability intervals | Wilson score approximation |
| Value at Risk | Empirical quantile resolution |
| Expected Shortfall | Finite upper-tail sample |
| Sensitivity analysis | Configured parameter domain |
| Scenario comparison | Model-dependent paired estimates |
| Predictive accuracy | Not empirically established |

## 6. Numerical Validation

| Dimension | Limitation |
|---|---|
| Analytical benchmark | Continuous GBM barrier-hitting probability |
| Brownian bridge | Continuous GBM reference paths |
| Jump discontinuities | No continuous crossing correction |
| Oracle event timing | Time-grid approximation |
| Liquidation timing | Time-grid approximation |
| Barrier detection | Discretization sensitivity |
| Floating-point arithmetic | Finite numerical precision |
| Cross-platform execution | Bitwise equivalence not guaranteed |

## 7. Risk Interpretation

| Metric | Interpretation Boundary |
|---|---|
| Liquidation eligibility | Oracle-based threshold breach |
| Executed liquidation | Modeled profitable liquidation |
| Expected bad debt | Scenario-dependent terminal economic shortfall |
| Realized unrecoverable debt | Outstanding debt after collateral exhaustion |
| Protocol loss | Modeled residual economic exposure |
| Value at Risk | Conditional loss quantile |
| Expected Shortfall | Conditional upper-tail loss expectation |
| Confidence interval | Sampling uncertainty under specified assumptions |

Risk estimates exclude model misspecification uncertainty and unmodeled external dependencies.

## 8. Operational Boundaries

- Offline scenario execution.
- No live blockchain state integration.
- No real-time oracle monitoring.
- No automated liquidation execution.
- No transaction submission.
- No wallet integration.
- No protocol-specific deployment.
- No empirical predictive calibration.
- No production risk-control certification.

## 9. Excluded Extensions

- Correlated multi-asset portfolios.
- Endogenous liquidity and market impact.
- Systemic liquidation cascades.
- Dynamic collateral composition.
- Tokenized real-world asset scenarios.
- Live on-chain data integration.
