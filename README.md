# market-risk-engine

**Portfolio Market Risk System** — VaR, Expected Shortfall, Backtesting, and Stress Testing.

Implements the core metrics used in risk management desks and regulatory frameworks (Basel III/IV).

---

## Features

| Module | Content |
|--------|---------|
| `var_engine.py` | Historical, Parametric (Var-Cov), Monte Carlo VaR + ES |
| `backtesting.py` | Kupiec POF test, Christoffersen Independence test |
| `stress_testing.py` | Historical scenarios (Lehman, COVID…), marginal VaR, sensitivity analysis |

---

## Quickstart

```bash
git clone https://github.com/oussema-khechim/market-risk-engine
cd market-risk-engine
pip install -r requirements.txt
```

```python
import pandas as pd
import numpy as np
from src.var_engine import compute_returns, historical_var, parametric_var, monte_carlo_var
from src.backtesting import kupiec_test, backtest_summary
from src.stress_testing import run_historical_stress, sensitivity_analysis

# Load prices and compute returns
prices = pd.read_csv("data/portfolio_prices.csv", index_col=0, parse_dates=True)
returns = compute_returns(prices)

# Portfolio weights
weights = np.array([0.4, 0.3, 0.2, 0.1])

# VaR comparison — three methods
hist = historical_var(returns, weights, confidence=0.99, horizon=1)
para = parametric_var(returns, weights, confidence=0.99, horizon=1)
mc   = monte_carlo_var(returns, weights, confidence=0.99, horizon=1)

print(f"Historical VaR (99%): {hist['VaR']:.4f} | ES: {hist['ES']:.4f}")
print(f"Parametric VaR (99%): {para['VaR']:.4f} | ES: {para['ES']:.4f}")
print(f"Monte Carlo VaR (99%): {mc['VaR']:.4f}  | ES: {mc['ES']:.4f}")

# Backtesting
var_series = np.full(len(returns), hist["VaR"])
report = backtest_summary(hist["portfolio_returns"], var_series)
print(report)

# Stress testing
stress = run_historical_stress(weights)
print(stress)

# Sensitivity — marginal VaR per asset
sensitivity = sensitivity_analysis(returns, weights, asset_names=prices.columns.tolist())
print(sensitivity)
```

---

## Project Structure

```
market-risk-engine/
├── src/
│   ├── var_engine.py       # Historical, Parametric, Monte Carlo VaR + ES
│   ├── backtesting.py      # Kupiec POF + Christoffersen Independence test
│   └── stress_testing.py   # Scenario analysis + marginal VaR
├── notebooks/
│   └── demo.ipynb          # Full walkthrough with charts
├── tests/
│   └── test_var.py         # Unit tests
├── data/
│   └── README.md           # Data format documentation
├── requirements.txt
└── README.md
```

---

## Regulatory Context

This engine implements concepts central to **Basel III/IV** risk frameworks:

- **VaR (99%, 10-day)** — Standard regulatory metric (Internal Models Approach)
- **Expected Shortfall** — Replaces VaR under **FRTB** (Fundamental Review of the Trading Book)
- **Backtesting** — Mandatory under Basel: ≤ 4 exceptions/year at 99% = Green zone
- **Stress Testing** — Required under ICAAP and supervisory stress exercises

---

## Tests

```bash
pytest tests/ -v
```

---

## Roadmap

- [ ] EWMA / GARCH volatility for dynamic VaR
- [ ] Component VaR and diversification analysis
- [ ] FRTB Sensitivities-Based Method (SBM) calculator
- [ ] Interactive Streamlit dashboard

---

## Requirements

```
numpy
pandas
scipy
matplotlib
pytest
```

---

*Author: Oussema Khechim — Master 2 Finance Quantitative, Polytech Nice Sophia*
