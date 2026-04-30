"""
VaR Backtesting
================
Kupiec POF test and Christoffersen Independence test.

Author: Oussema Khechim
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2


def exceptions(portfolio_returns: np.ndarray, var_series: np.ndarray) -> np.ndarray:
    """
    Identify VaR exceptions (days where loss exceeded VaR).

    Returns
    -------
    np.ndarray of booleans — True where exception occurred
    """
    return portfolio_returns < -var_series


def kupiec_test(portfolio_returns: np.ndarray, var_series: np.ndarray,
                confidence: float = 0.99) -> dict:
    """
    Kupiec Proportion of Failures (POF) test.

    Tests whether the observed exception rate matches the theoretical rate.
    H0: observed failure rate = expected failure rate (1 - confidence)

    Returns
    -------
    dict with: n_exceptions, expected_exceptions, LR_stat, p_value, reject_H0
    """
    exc = exceptions(portfolio_returns, var_series)
    T = len(exc)
    n = exc.sum()
    p = 1 - confidence
    p_hat = n / T

    # Likelihood ratio statistic
    if p_hat == 0 or p_hat == 1:
        lr_stat = np.inf
    else:
        lr_stat = -2 * (
            n * np.log(p / p_hat) + (T - n) * np.log((1 - p) / (1 - p_hat))
        )

    p_value = 1 - chi2.cdf(lr_stat, df=1)

    return {
        "n_observations": T,
        "n_exceptions": int(n),
        "expected_exceptions": round(T * p, 1),
        "exception_rate": round(p_hat, 4),
        "LR_stat": round(lr_stat, 4),
        "p_value": round(p_value, 4),
        "reject_H0": p_value < 0.05,
        "verdict": "FAIL — Model underestimates risk" if p_hat > p * 1.5
                   else ("WARN — Model may be too conservative" if p_hat < p * 0.5
                   else "PASS"),
    }


def christoffersen_test(portfolio_returns: np.ndarray, var_series: np.ndarray,
                        confidence: float = 0.99) -> dict:
    """
    Christoffersen Independence test.

    Tests whether VaR exceptions are independently distributed (not clustered).
    Clustering indicates the model fails to capture volatility regimes.

    Returns
    -------
    dict with: LR_stat, p_value, reject_H0
    """
    exc = (portfolio_returns < -var_series).astype(int)
    T = len(exc)

    # Transition matrix
    n00 = n01 = n10 = n11 = 0
    for t in range(1, T):
        prev, curr = exc[t - 1], exc[t]
        if prev == 0 and curr == 0: n00 += 1
        elif prev == 0 and curr == 1: n01 += 1
        elif prev == 1 and curr == 0: n10 += 1
        else: n11 += 1

    p01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0
    p11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0
    p_uncon = (n01 + n11) / T

    def safe_log(x): return np.log(x) if x > 0 else 0

    L_uncon = (n00 + n10) * safe_log(1 - p_uncon) + (n01 + n11) * safe_log(p_uncon)
    L_con   = (n00 * safe_log(1 - p01) + n01 * safe_log(p01) +
               n10 * safe_log(1 - p11) + n11 * safe_log(p11))

    lr_stat = -2 * (L_uncon - L_con)
    p_value = 1 - chi2.cdf(lr_stat, df=1)

    return {
        "LR_stat": round(lr_stat, 4),
        "p_value": round(p_value, 4),
        "reject_H0": p_value < 0.05,
        "clustering_detected": p_value < 0.05,
        "p01": round(p01, 4),
        "p11": round(p11, 4),
    }


def backtest_summary(portfolio_returns: np.ndarray, var_series: np.ndarray,
                     confidence: float = 0.99) -> pd.DataFrame:
    """
    Full backtesting report combining Kupiec and Christoffersen tests.
    """
    kupiec = kupiec_test(portfolio_returns, var_series, confidence)
    christ = christoffersen_test(portfolio_returns, var_series, confidence)

    rows = [
        ["Test", "Statistic", "p-value", "Result"],
        ["Kupiec POF", f"{kupiec['LR_stat']:.4f}", f"{kupiec['p_value']:.4f}",
         "✓ PASS" if not kupiec["reject_H0"] else "✗ FAIL"],
        ["Christoffersen", f"{christ['LR_stat']:.4f}", f"{christ['p_value']:.4f}",
         "✓ No clustering" if not christ["clustering_detected"] else "✗ Clustering detected"],
    ]
    return pd.DataFrame(rows[1:], columns=rows[0])
