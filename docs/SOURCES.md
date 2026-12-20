# Technical References

## 1. Stochastic Market Dynamics

### Geometric Brownian Motion

- Black, F., Scholes, M. (1973). The Pricing of Options and Corporate Liabilities. Journal of Political Economy, 81(3), 637–654.
- https://doi.org/10.1086/260062

### Jump-Diffusion

- Merton, R. C. (1976). Option Pricing When Underlying Stock Returns Are Discontinuous. Journal of Financial Economics, 3(1–2), 125–144.
- https://doi.org/10.1016/0304-405X(76)90022-2

## 2. Monte Carlo and Numerical Methods

### Monte Carlo Simulation

- Glasserman, P. (2004). Monte Carlo Methods in Financial Engineering. Springer.
- https://doi.org/10.1007/978-0-387-21617-1

### Barrier Detection and Discretization

- Broadie, M., Glasserman, P., Kou, S. (1997). A Continuity Correction for Discrete Barrier Options. Mathematical Finance, 7(4), 325–349.
- https://doi.org/10.1111/1467-9965.00035

## 3. Statistical Risk Estimation

### Confidence Intervals

- Wilson, E. B. (1927). Probable Inference, the Law of Succession, and Statistical Inference. Journal of the American Statistical Association, 22(158), 209–212.
- https://doi.org/10.1080/01621459.1927.10502953

### Coherent Risk Measures

- Artzner, P., Delbaen, F., Eber, J. M., Heath, D. (1999). Coherent Measures of Risk. Mathematical Finance, 9(3), 203–228.
- https://doi.org/10.1111/1467-9965.00068

### Expected Shortfall

- Acerbi, C., Tasche, D. (2002). On the Coherence of Expected Shortfall. Journal of Banking & Finance, 26(7), 1487–1503.
- https://doi.org/10.1016/S0378-4266(02)00283-2

### Conditional Value at Risk

- Rockafellar, R. T., Uryasev, S. (2000). Optimization of Conditional Value-at-Risk. Journal of Risk, 2(3), 21–41.
- https://doi.org/10.21314/JOR.2000.038

## 4. Oracle Infrastructure

| Reference | URL |
|---|---|
| Chainlink Data Feeds | https://docs.chain.link/data-feeds |
| Data Feed Architecture | https://docs.chain.link/data-feeds/overview |
| Ethereum Mainnet ETH/USD Feed | https://data.chain.link/feeds/ethereum/mainnet/eth-usd |

## 5. Lending Protocol Mechanics

| Reference | URL |
|---|---|
| Aave Protocol Documentation | https://aave.com/docs |
| Aave V3 Core | https://github.com/aave/aave-v3-core |
| Aave V3 Origin | https://github.com/aave-dao/aave-v3-origin |

## 6. Numerical Infrastructure

| Dependency | Documentation |
|---|---|
| Python | https://docs.python.org/3.12/ |
| NumPy | https://numpy.org/doc/stable/ |
| SciPy | https://docs.scipy.org/doc/scipy/ |
| pandas | https://pandas.pydata.org/docs/ |

## 7. Presentation Infrastructure

| Dependency | Documentation |
|---|---|
| Streamlit | https://docs.streamlit.io/ |
| Plotly | https://plotly.com/python/ |
| Matplotlib | https://matplotlib.org/stable/ |

## 8. Verification Infrastructure

| Dependency | Documentation |
|---|---|
| pytest | https://docs.pytest.org/ |
| Hypothesis | https://hypothesis.readthedocs.io/ |
| Ruff | https://docs.astral.sh/ruff/ |
| mypy | https://mypy.readthedocs.io/ |
| pytest-cov | https://pytest-cov.readthedocs.io/ |
| Streamlit AppTest | https://docs.streamlit.io/develop/api-reference/app-testing |
| GitHub Actions | https://docs.github.com/en/actions |

## 9. Parameter Provenance

| Parameter Domain | Classification |
|---|---|
| Initial collateral price | Synthetic scenario input |
| Market drift | Synthetic |
| Market volatility | Synthetic |
| Jump intensity | Synthetic |
| Jump distribution | Synthetic |
| Collateral quantity | Synthetic |
| Outstanding debt | Synthetic |
| Liquidation threshold | Configurable model parameter |
| Liquidation bonus | Configurable model parameter |
| Close factor | Configurable model parameter |
| Oracle heartbeat | Configurable model parameter |
| Oracle deviation threshold | Configurable model parameter |
| Oracle publication delay | Synthetic |
| Execution discount | Synthetic |
| Execution cost | Synthetic |
| Simulation horizon | Configurable |
| Confidence levels | Configurable |

External feed configuration values require independent verification before classification as documented reference parameters.
