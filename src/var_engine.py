"""
Value at Risk (VaR) Engine
===========================
Historical, Parametric, and Monte Carlo VaR + Expected Shortfall.

Author: Oussema Khechim
"""

import numpy as np
import pandas as pd
from scipy.stats import norm


def compute_returns(prices: pd.DataFrame, method: str = "log") -> pd.DataFrame:
    """
    Compute returns from price series.

    Parameters
    ----------
    prices : pd.DataFrame — Asset prices (columns = assets)
    method : str — 'log' or 'simple'
    """
    if method == "log":
        return np.log(prices / prices.shift(1)).dropna()
    elif method == "simple":
        return prices.pct_change().dropna()
    else:
        raise ValueError("method must be 'log' or 'simple'")


def historical_var(returns: pd.DataFrame, weights: np.ndarray,
                   confidence: float = 0.99, horizon: int = 1) -> dict:
    """
    Historical Simulation VaR and Expected Shortfall.

    Parameters
    ----------
    returns : pd.DataFrame — Daily asset returns
    weights : np.ndarray — Portfolio weights (must sum to 1)
    confidence : float — Confidence level (e.g. 0.99 for 99%)
    horizon : int — Holding period in days (scaling via sqrt-of-time)

    Returns
    -------
    dict with keys: VaR, ES, portfolio_returns
    """
    weights = np.array(weights)
    portfolio_returns = returns.values @ weights
    scaled = portfolio_returns * np.sqrt(horizon)

    alpha = 1 - confidence
    var = -np.percentile(scaled, alpha * 100)
    es  = -scaled[scaled <= -var].mean()

    return {
        "VaR": var,
        "ES": es,
        "confidence": confidence,
        "horizon": horizon,
        "method": "historical",
        "portfolio_returns": portfolio_returns,
    }


def parametric_var(returns: pd.DataFrame, weights: np.ndarray,
                   confidence: float = 0.99, horizon: int = 1) -> dict:
    """
    Parametric (Variance-Covariance) VaR and Expected Shortfall.
    Assumes normally distributed returns.
    """
    weights = np.array(weights)
    cov_matrix = returns.cov().values
    port_std = np.sqrt(weights @ cov_matrix @ weights) * np.sqrt(horizon)
    port_mean = (returns.mean().values @ weights) * horizon

    z = norm.ppf(confidence)
    var = -(port_mean - z * port_std)
    es  = -(port_mean - port_std * norm.pdf(z) / (1 - confidence))

    return {
        "VaR": var,
        "ES": es,
        "confidence": confidence,
        "horizon": horizon,
        "method": "parametric",
        "port_std": port_std,
    }


def monte_carlo_var(returns: pd.DataFrame, weights: np.ndarray,
                    confidence: float = 0.99, horizon: int = 1,
                    n_simulations: int = 100_000, seed: int = 42) -> dict:
    """
    Monte Carlo VaR using multivariate normal simulation (Cholesky decomposition).
    """
    np.random.seed(seed)
    weights = np.array(weights)
    n_assets = len(weights)

    mean_returns = returns.mean().values * horizon
    cov_matrix   = returns.cov().values * horizon

    # Cholesky decomposition for correlated simulation
    L = np.linalg.cholesky(cov_matrix)
    Z = np.random.standard_normal((n_simulations, n_assets))
    simulated_returns = Z @ L.T + mean_returns

    portfolio_sim = simulated_returns @ weights
    alpha = 1 - confidence
    var = -np.percentile(portfolio_sim, alpha * 100)
    es  = -portfolio_sim[portfolio_sim <= -var].mean()

    return {
        "VaR": var,
        "ES": es,
        "confidence": confidence,
        "horizon": horizon,
        "method": "monte_carlo",
        "n_simulations": n_simulations,
    }
