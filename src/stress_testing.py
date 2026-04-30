"""
Stress Testing
===============
Historical scenario analysis and parametric stress tests.

Author: Oussema Khechim
"""

import numpy as np
import pandas as pd


HISTORICAL_SCENARIOS = {
    "Black Monday 1987":       {"equity": -0.20, "rates": +0.01, "vol": +0.30},
    "LTCM Crisis 1998":        {"equity": -0.15, "rates": -0.02, "vol": +0.25},
    "Dot-com Crash 2000-2002": {"equity": -0.40, "rates": -0.03, "vol": +0.20},
    "Lehman Crisis 2008":      {"equity": -0.35, "rates": -0.04, "vol": +0.60},
    "COVID Crash 2020":        {"equity": -0.30, "rates": -0.01, "vol": +0.50},
    "Rate Shock 2022":         {"equity": -0.20, "rates": +0.04, "vol": +0.15},
}


def apply_scenario(weights: np.ndarray, asset_shocks: np.ndarray,
                   scenario_name: str = "Custom") -> dict:
    """
    Apply a vector of asset shocks to a portfolio.

    Parameters
    ----------
    weights : np.ndarray — Portfolio weights
    asset_shocks : np.ndarray — Return shock per asset (e.g. [-0.10, -0.05, ...])

    Returns
    -------
    dict with scenario name and P&L impact
    """
    pnl = float(weights @ asset_shocks)
    return {
        "scenario": scenario_name,
        "pnl_impact": pnl,
        "pnl_pct": f"{pnl:.2%}",
        "severity": "SEVERE" if pnl < -0.10 else ("MODERATE" if pnl < -0.05 else "MILD"),
    }


def sensitivity_analysis(returns: pd.DataFrame, weights: np.ndarray,
                         asset_names: list = None) -> pd.DataFrame:
    """
    Compute per-asset contribution to portfolio VaR (marginal VaR).

    Returns
    -------
    pd.DataFrame with columns: asset, weight, marginal_var, var_contribution
    """
    weights = np.array(weights)
    cov = returns.cov().values
    port_std = np.sqrt(weights @ cov @ weights)

    marginal_var = (cov @ weights) / port_std
    var_contribution = weights * marginal_var
    pct_contribution = var_contribution / var_contribution.sum()

    names = asset_names or returns.columns.tolist()
    return pd.DataFrame({
        "asset": names,
        "weight": weights,
        "marginal_var": np.round(marginal_var, 6),
        "var_contribution": np.round(var_contribution, 6),
        "pct_contribution": np.round(pct_contribution * 100, 2),
    }).sort_values("var_contribution", ascending=False)


def run_historical_stress(weights: np.ndarray, equity_weight: float = 1.0,
                          asset_names: list = None) -> pd.DataFrame:
    """
    Run all historical scenarios against a portfolio.
    Simplified: assumes portfolio is equity-like, applies equity shock uniformly.

    Returns
    -------
    pd.DataFrame sorted by P&L impact
    """
    results = []
    for name, shocks in HISTORICAL_SCENARIOS.items():
        shock = np.full(len(weights), shocks["equity"] * equity_weight)
        r = apply_scenario(weights, shock, scenario_name=name)
        r["vol_shock"] = f"+{shocks['vol']:.0%}"
        results.append(r)

    df = pd.DataFrame(results).sort_values("pnl_impact")
    return df[["scenario", "pnl_pct", "severity", "vol_shock"]]
