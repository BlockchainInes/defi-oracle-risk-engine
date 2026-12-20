# Quantitative Methodology

## 1. Model Specification

| Component | Specification |
|---|---|
| Market dynamics | Geometric Brownian motion, Merton jump-diffusion |
| Collateral | Single-asset ETH/USD exposure |
| Debt | Fixed reference currency denomination |
| Oracle | Heartbeat, deviation threshold, publication delay |
| Liquidation | Collateral-constrained repayment, close factor, profitability |
| Risk metrics | Expected bad debt, liquidation probability, VaR, Expected Shortfall |
| Statistical estimation | Monte Carlo, Wilson intervals, asymptotic confidence intervals |
| Sensitivity analysis | Common random numbers, paired estimators |
| Numerical validation | Analytical barrier probabilities, Brownian bridge, convergence |

## 2. Market Dynamics

### 2.1 Geometric Brownian Motion

$$
dS_t=\mu S_t\,dt+\sigma S_t\,dW_t
$$

$$
S_{t+\Delta t}
=
S_t\exp
\left[
\left(\mu-\frac{\sigma^2}{2}\right)\Delta t
+
\sigma\sqrt{\Delta t}Z
\right]
$$

$$
Z\sim\mathcal{N}(0,1)
$$

| Parameter | Definition |
|---|---|
| $S_t$ | Market price |
| $\mu$ | Annualized drift |
| $\sigma$ | Annualized volatility |
| $W_t$ | Wiener process |
| $\Delta t$ | Time increment in years |

Time convention: ACT/365 fixed.

### 2.2 Merton Jump-Diffusion

$$
\frac{dS_t}{S_{t^-}}
=
(\mu-\lambda\kappa)\,dt
+
\sigma\,dW_t
+
(J-1)\,dN_t
$$

$$
\ln J\sim\mathcal{N}(\mu_J,\sigma_J^2)
$$

$$
\kappa
=
\exp\left(\mu_J+\frac{\sigma_J^2}{2}\right)-1
$$

$$
K\sim\operatorname{Poisson}(\lambda\Delta t)
$$

$$
Y_j\sim\mathcal{N}(\mu_J,\sigma_J^2)
$$

$$
S_{t+\Delta t}
=
S_t\exp
\left[
\left(
\mu-\lambda\kappa-\frac{\sigma^2}{2}
\right)\Delta t
+
\sigma\sqrt{\Delta t}Z
+
\sum_{j=1}^{K}Y_j
\right]
$$

| Parameter | Definition |
|---|---|
| $\lambda$ | Annualized jump intensity |
| $N_t$ | Poisson counting process |
| $J$ | Multiplicative jump factor |
| $\mu_J$ | Mean logarithmic jump size |
| $\sigma_J$ | Logarithmic jump volatility |
| $\kappa$ | Expected relative jump size |

Constraints:

- Independent diffusion and jump processes.
- Independent jump sizes.
- Finite model parameters.
- $S_0>0$
- $\sigma\geq0$
- $\sigma_J\geq0$
- $\lambda\geq0$
- GBM reduction at $\lambda=0$.

## 3. Price Representation

| Variable | Definition |
|---|---|
| $P_{\mathrm{market},t}$ | Market price |
| $P_{\mathrm{oracle},t}$ | Published oracle price |
| $P_{\mathrm{exec},t}$ | Execution price |
| $s$ | Exogenous execution discount |

$$
P_{\mathrm{exec},t}
=
P_{\mathrm{market},t}(1-s)
$$

$$
0\leq s<1
$$

## 4. Lending Exposure

| Parameter | Definition | Domain |
|---|---|---|
| $q$ | Collateral quantity | $q\geq0$ |
| $D$ | Outstanding debt | $D\geq0$ |
| $\theta$ | Liquidation threshold | $0<\theta\leq1$ |
| $b$ | Liquidation bonus | $b\geq0$ |
| $c$ | Close factor | $0<c\leq1$ |

### 4.1 Collateral Valuation

$$
V_{\mathrm{oracle},t}
=
q_tP_{\mathrm{oracle},t}
$$

$$
V_{\mathrm{market},t}
=
q_tP_{\mathrm{market},t}
$$

### 4.2 Health Factor

$$
HF_t
=
\frac{q_tP_{\mathrm{oracle},t}\theta}{D_t},
\qquad D_t>0
$$

$$
\mathrm{Eligible}_t
=
\mathbf{1}_{\{D_t>0,\ HF_t<1\}}
$$

$$
\mathrm{Closed}_t
=
\mathbf{1}_{\{D_t=0\}}
$$

### 4.3 Liquidation Barrier

$$
B=\frac{D}{q\theta},
\qquad q>0,\ D>0
$$

Analytical domain: constant collateral quantity and outstanding debt.

## 5. Oracle Publication

### 5.1 Heartbeat

$$
t-t_p\geq H
$$

### 5.2 Deviation

$$
\delta_t
=
\frac{
|P_{\mathrm{market},t}-P_{\mathrm{oracle},t}|
}{
P_{\mathrm{oracle},t}
}
$$

$$
\delta_t\geq\varepsilon
$$

### 5.3 Publication Delay

$$
t_{\mathrm{publish}}
=
t_{\mathrm{trigger}}+\tau
$$

| Parameter | Definition |
|---|---|
| $t_p$ | Latest publication timestamp |
| $H$ | Heartbeat interval |
| $\varepsilon$ | Deviation threshold |
| $\tau$ | Publication delay |

Publication constraints:

- Heartbeat or deviation trigger.
- Single pending publication.
- Trigger-time price snapshot.
- First eligible simulation step.
- Immediate publication at $\tau=0$.

### 5.4 Staleness

$$
A_t=t-t_p
$$

Staleness policy: diagnostic only.

## 6. Liquidation Execution

### 6.1 Repayment

$$
R_{\max}=cD
$$

$$
R_{\mathrm{collateral}}
=
\frac{qP_{\mathrm{oracle}}}{1+b}
$$

$$
R
=
\min(D,R_{\max},R_{\mathrm{collateral}})
$$

### 6.2 Collateral Seizure

$$
Q_{\mathrm{seized}}
=
\frac{R(1+b)}{P_{\mathrm{oracle}}}
$$

### 6.3 Profitability

$$
\Pi_{\mathrm{gross}}
=
Q_{\mathrm{seized}}P_{\mathrm{exec}}-R
$$

$$
\Pi_{\mathrm{net}}
=
Q_{\mathrm{seized}}P_{\mathrm{exec}}-R-C
$$

$$
C\geq0
$$

Execution condition:

$$
\mathrm{Eligible}_t=1
\quad\land\quad
R>0
\quad\land\quad
\Pi_{\mathrm{net}}>0
$$

### 6.4 Position Accounting

$$
D_{\mathrm{new}}=D-R
$$

$$
q_{\mathrm{new}}=q-Q_{\mathrm{seized}}
$$

$$
D_{\mathrm{new}}\geq0
$$

$$
q_{\mathrm{new}}\geq0
$$

$$
\sum_iR_i\leq D_0
$$

$$
\sum_iQ_{\mathrm{seized},i}\leq q_0
$$

### 6.5 Residual Bad Debt

$$
BD_T
=
\max(D_T-q_TP_{\mathrm{exec},T},0)
$$

$$
BD_{\mathrm{realized},t}
=
D_t\mathbf{1}_{\{q_t=0\}}
$$

## 7. Event Ordering

| Sequence | Event |
|---:|---|
| 1 | Market price transition |
| 2 | Pending oracle publication |
| 3 | Oracle trigger evaluation |
| 4 | Publication scheduling |
| 5 | Immediate publication processing |
| 6 | Health factor calculation |
| 7 | Liquidation eligibility |
| 8 | Repayment and seizure calculation |
| 9 | Profitability evaluation |
| 10 | Liquidation execution |
| 11 | Position accounting |
| 12 | State observation |

Initial state evaluation: $t=0$.

Execution limit: one liquidation per position per simulation step.

## 8. Analytical Validation

### 8.1 Continuous Barrier-Hitting Probability

$$
S_0>B>0,
\qquad
\sigma>0,
\qquad
T>0
$$

$$
x=\ln\left(\frac{S_0}{B}\right)
$$

$$
m=\mu-\frac{\sigma^2}{2}
$$

$$
\Pr(\tau_B\leq T)
=
\Phi
\left(
\frac{-x-mT}{\sigma\sqrt{T}}
\right)
+
\exp
\left(
-\frac{2mx}{\sigma^2}
\right)
\Phi
\left(
\frac{-x+mT}{\sigma\sqrt{T}}
\right)
$$

$$
\Phi(z)
=
\frac{1}{\sqrt{2\pi}}
\int_{-\infty}^{z}
e^{-u^2/2}\,du
$$

Boundary cases:

- Initial barrier breach.
- Zero volatility.
- Zero horizon.
- Deterministic barrier crossing.

### 8.2 Brownian Bridge

$$
a=\ln B
$$

$$
X_i=\ln S_i
$$

$$
p_{\mathrm{cross}}
=
\begin{cases}
1,
&
\min(X_i,X_{i+1})\leq a
\\
\exp
\left[
-\frac{
2(X_i-a)(X_{i+1}-a)
}{
\sigma^2\Delta t
}
\right],
&
\min(X_i,X_{i+1})>a
\end{cases}
$$

Validation domain: continuous GBM reference paths.

### 8.3 Validation Matrix

| Component | Method |
|---|---|
| GBM | Analytical barrier probability |
| Brownian bridge | Continuous barrier benchmark |
| Jump-diffusion | Distributional and limiting-case tests |
| Oracle | Deterministic event scenarios |
| Liquidation | Accounting and profitability invariants |
| Simulation | Integration and statistical tests |

## 9. Statistical Estimation

### 9.1 Event Probability

$$
\hat{p}
=
\frac{1}{N}\sum_{i=1}^{N}I_i
$$

### 9.2 Wilson Confidence Interval

$$
z=\Phi^{-1}(1-\gamma/2)
$$

$$
CI_{1-\gamma}
=
\frac{
\hat{p}+\frac{z^2}{2N}
\pm
z\sqrt{
\frac{\hat{p}(1-\hat{p})}{N}
+
\frac{z^2}{4N^2}
}
}{
1+\frac{z^2}{N}
}
$$

### 9.3 Expected Loss

$$
\hat{\mu}_L
=
\frac{1}{N}\sum_{i=1}^{N}L_i
$$

$$
s_L^2
=
\frac{1}{N-1}
\sum_{i=1}^{N}(L_i-\hat{\mu}_L)^2
$$

$$
SE(\hat{\mu}_L)
=
\frac{s_L}{\sqrt{N}}
$$

$$
CI_{1-\gamma}
=
\hat{\mu}_L
\pm
z_{1-\gamma/2}
\frac{s_L}{\sqrt{N}}
$$

Interval specification: asymptotic normal approximation.

## 10. Risk Metrics

### 10.1 Expected Bad Debt

$$
\widehat{E[BD]}
=
\frac{1}{N}\sum_{i=1}^{N}BD_i
$$

### 10.2 Bad Debt Probability

$$
\widehat{P(BD>0)}
=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbf{1}_{\{BD_i>0\}}
$$

### 10.3 Liquidation Probability

$$
\hat{P}_{\mathrm{eligible}}
=
\frac{1}{N}
\sum_{i=1}^{N}I_{\mathrm{eligible},i}
$$

$$
\hat{P}_{\mathrm{executed}}
=
\frac{1}{N}
\sum_{i=1}^{N}I_{\mathrm{executed},i}
$$

### 10.4 Value at Risk

$$
VaR_{\alpha}(L)
=
\inf\{l:F_L(l)\geq\alpha\}
$$

Estimator: inverse empirical cumulative distribution function.

### 10.5 Expected Shortfall

$$
ES_{\alpha}(L)
=
\frac{1}{1-\alpha}
\int_{\alpha}^{1}VaR_u(L)\,du
$$

Estimator: empirical upper-tail integration with fractional boundary weighting.

### 10.6 Protocol Loss

$$
L_T
=
\max(D_T-q_TP_{\mathrm{exec},T},0)
$$

| Metric | Classification |
|---|---|
| Terminal economic bad debt | Modeled protocol loss |
| Realized unrecoverable debt | Collateral-exhaustion exposure |
| Liquidation bonus | Collateral transfer |
| Liquidator profit | Execution outcome |

## 11. Oracle Sensitivity

$$
\Omega
=
\mathcal{H}
\times
\mathcal{E}
\times
\mathcal{T}
$$

| Dimension | Parameter |
|---|---|
| $\mathcal{H}$ | Heartbeat intervals |
| $\mathcal{E}$ | Deviation thresholds |
| $\mathcal{T}$ | Publication delays |

Sampling specification: common random numbers and identical initial positions.

$$
\Delta L_i
=
L_i^{(A)}-L_i^{(B)}
$$

$$
\overline{\Delta L}
=
\frac{1}{N}\sum_{i=1}^{N}\Delta L_i
$$

$$
SE(\overline{\Delta L})
=
\frac{s_{\Delta L}}{\sqrt{N}}
$$

$$
CI_{1-\gamma}
=
\overline{\Delta L}
\pm
z_{1-\gamma/2}
\frac{s_{\Delta L}}{\sqrt{N}}
$$

Outputs:

- Sensitivity matrices.
- Expected loss surfaces.
- Paired loss differences.
- Confidence intervals.
- Comparative risk tables.

## 12. Numerical Convergence

$$
e_N
=
|\hat{p}_N-p_{\mathrm{analytical}}|
$$

$$
SE(\hat{p}_N)
=
\sqrt{
\frac{\hat{p}_N(1-\hat{p}_N)}{N}
}
$$

| Dimension | Metric |
|---|---|
| Path count | Sampling error |
| Time increment | Discretization sensitivity |
| Barrier detection | Analytical benchmark error |
| Oracle publication | Event timing approximation |

## 13. Reproducibility

- Random seed.
- Random number generator configuration.
- Market model parameters.
- Oracle configuration.
- Initial position parameters.
- Liquidation configuration.
- Execution assumptions.
- Simulation horizon.
- Time increment.
- Path count.
- Confidence levels.
- Dependency versions.

Random state: explicit generator instances.

Reproducibility domain: fixed software environment.

## 14. Financial and Numerical Invariants

| Domain | Constraint |
|---|---|
| Market price | Finite and strictly positive |
| Oracle price | Finite and strictly positive |
| Execution price | Finite and strictly positive |
| Outstanding debt | Non-negative |
| Collateral balance | Non-negative |
| Repayment | Bounded by outstanding debt |
| Collateral seizure | Bounded by available collateral |
| Closed position | Liquidation prohibited |
| Unprofitable liquidation | No position mutation |
| Oracle timestamps | Non-decreasing |
| Publication timing | Not earlier than scheduled |
| Pending publications | Maximum one |
| Bad debt | Non-negative |
| Protocol loss | Non-negative |
| Event probability | Unit interval |
| Expected Shortfall | Greater than or equal to VaR |
| Determinism | Fixed configuration and random seed |

## 15. Model Boundaries

| Dimension | Boundary |
|---|---|
| Collateral | Single asset |
| Debt denomination | Constant reference currency value |
| Interest accrual | Excluded |
| Execution discount | Exogenous |
| Execution costs | Fixed |
| Market impact | Excluded |
| Liquidation cascades | Excluded |
| Oracle processing | Discrete event approximation |
| Oracle consensus | Excluded |
| Protocol integration | Offline |
| Market calibration | Synthetic parameters |
| External oracle parameters | Verified references only |
| Predictive calibration | Not established |
| Confidence intervals | Finite-sample and rare-event limitations |
| Cross-platform reproducibility | No bitwise equivalence guarantee |
