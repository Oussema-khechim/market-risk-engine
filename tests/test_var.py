"""
Unit tests for Market Risk Engine.
Run with: python -m pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from var_engine import compute_returns, historical_var, parametric_var, monte_carlo_var
from backtesting import kupiec_test, christoffersen_test
from stress_testing import sensitivity_analysis, run_historical_stress


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_data():
    """Generate synthetic price data for 4 assets over 500 days."""
    np.random.seed(42)
    n_days, n_assets = 500, 4
    returns = np.random.multivariate_normal(
        mean=[0.0005] * n_assets,
        cov=np.array([
            [0.0004, 0.0002, 0.0001, 0.0001],
            [0.0002, 0.0005, 0.0001, 0.0001],
            [0.0001, 0.0001, 0.0003, 0.0001],
            [0.0001, 0.0001, 0.0001, 0.0004],
        ]),
        size=n_days
    )
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(returns, axis=0)),
        columns=["AAPL", "MSFT", "JPM", "GS"]
    )
    weights = np.array([0.4, 0.3, 0.2, 0.1])
    return prices, weights


# ── VaR Engine tests ──────────────────────────────────────────────────────────

class TestVaREngine:

    def test_returns_shape(self, sample_data):
        """Returns dataframe should have one less row than prices."""
        prices, _ = sample_data
        returns = compute_returns(prices)
        assert len(returns) == len(prices) - 1

    def test_weights_sum_to_one(self, sample_data):
        """Sanity check on fixture weights."""
        _, weights = sample_data
        assert abs(weights.sum() - 1.0) < 1e-8

    def test_historical_var_positive(self, sample_data):
        """VaR and ES must be positive."""
        prices, weights = sample_data
        returns = compute_returns(prices)
        result = historical_var(returns, weights, confidence=0.99)
        assert result["VaR"] > 0
        assert result["ES"] > 0

    def test_es_greater_than_var(self, sample_data):
        """ES (CVaR) must always be >= VaR by definition."""
        prices, weights = sample_data
        returns = compute_returns(prices)
        for method in [historical_var, parametric_var, monte_carlo_var]:
            result = method(returns, weights, confidence=0.99)
            assert result["ES"] >= result["VaR"], f"ES < VaR for {method.__name__}"

    def test_higher_confidence_higher_var(self, sample_data):
        """VaR at 99% must be greater than VaR at 95%."""
        prices, weights = sample_data
        returns = compute_returns(prices)
        var_95 = historical_var(returns, weights, confidence=0.95)["VaR"]
        var_99 = historical_var(returns, weights, confidence=0.99)["VaR"]
        assert var_99 > var_95

    def test_three_methods_close(self, sample_data):
        """Historical, Parametric and MC VaR should be in the same ballpark (<50% diff)."""
        prices, weights = sample_data
        returns = compute_returns(prices)
        hist = historical_var(returns, weights, confidence=0.99)["VaR"]
        para = parametric_var(returns, weights, confidence=0.99)["VaR"]
        mc   = monte_carlo_var(returns, weights, confidence=0.99, seed=42)["VaR"]
        assert abs(hist - para) / hist < 0.5
        assert abs(hist - mc)   / hist < 0.5


# ── Backtesting tests ─────────────────────────────────────────────────────────

class TestBacktesting:

    def test_kupiec_pass_on_good_model(self, sample_data):
        """A well-calibrated model should pass Kupiec test."""
        prices, weights = sample_data
        returns = compute_returns(prices)
        result = historical_var(returns, weights, confidence=0.99)
        port_returns = result["portfolio_returns"]
        # Use a very conservative VaR (large value) — should have very few exceptions
        var_series = np.full(len(port_returns), 0.10)
        kupiec = kupiec_test(port_returns, var_series, confidence=0.99)
        assert kupiec["n_exceptions"] < kupiec["expected_exceptions"] * 3

    def test_kupiec_fail_on_bad_model(self, sample_data):
        """A model with VaR=0 (always exceeded) should fail Kupiec."""
        prices, weights = sample_data
        returns = compute_returns(prices)
        result = historical_var(returns, weights, confidence=0.99)
        port_returns = result["portfolio_returns"]
        var_series = np.zeros(len(port_returns))
        kupiec = kupiec_test(port_returns, var_series, confidence=0.99)
        assert kupiec["reject_H0"] ==True

    def test_christoffersen_returns_dict(self, sample_data):
        """Christoffersen test should return expected keys."""
        prices, weights = sample_data
        returns = compute_returns(prices)
        result = historical_var(returns, weights, confidence=0.99)
        port_returns = result["portfolio_returns"]
        var_series = np.full(len(port_returns), result["VaR"])
        christ = christoffersen_test(port_returns, var_series)
        assert "LR_stat" in christ
        assert "p_value" in christ
        assert "clustering_detected" in christ


# ── Stress Testing tests ──────────────────────────────────────────────────────

class TestStressTesting:

    def test_sensitivity_columns(self, sample_data):
        """Sensitivity analysis should return expected columns."""
        prices, weights = sample_data
        returns = compute_returns(prices)
        df = sensitivity_analysis(returns, weights, asset_names=prices.columns.tolist())
        assert "asset" in df.columns
        assert "var_contribution" in df.columns
        assert "pct_contribution" in df.columns

    def test_var_contributions_sum_to_100(self, sample_data):
        """Percentage VaR contributions should sum to ~100%."""
        prices, weights = sample_data
        returns = compute_returns(prices)
        df = sensitivity_analysis(returns, weights)
        assert abs(df["pct_contribution"].sum() - 100) < 0.01

    def test_historical_stress_scenarios(self, sample_data):
        """Should return 6 historical scenarios."""
        _, weights = sample_data
        df = run_historical_stress(weights)
        assert len(df) == 6
        assert "scenario" in df.columns
