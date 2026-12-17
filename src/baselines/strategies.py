"""Classical allocation baselines. All use data of days < d only and the same backtester as the agent.

Lookbacks are textbook values fixed in advance; the only fitted number is the volatility target of
the volatility-managed portfolio, which is taken from the training period.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from src.config import TRADING_DAYS
from src.data.market import Market
from src.eval.backtest import WeightFn

REFIT_DAYS = 20  # optimisation-based baselines re-estimate about once a month


def _with_cash(w_risky: np.ndarray, cash: float = 0.0) -> np.ndarray:
    return np.append(w_risky * (1.0 - cash), cash)


def _shrunk_cov(x: np.ndarray, delta: float = 0.3) -> np.ndarray:
    """Sample covariance shrunk towards its diagonal (annualised)."""
    s = np.cov(x, rowvar=False) * TRADING_DAYS
    return (1 - delta) * s + delta * np.diag(np.diag(s))


def _cached(fn):
    """Recompute fn(d) only every REFIT_DAYS trading days; rebalance to the cached target in between."""
    state = {"d": None, "w": None}

    def wrapped(d: int, w_cur: np.ndarray) -> np.ndarray:
        if state["d"] is None or d - state["d"] >= REFIT_DAYS or d < state["d"]:
            state["d"], state["w"] = d, fn(d)
        return state["w"]
    return wrapped


def equal_weight(m: Market) -> WeightFn:
    w = _with_cash(np.full(m.N, 1.0 / m.N))
    return lambda d, w_cur: w


def buy_and_hold(m: Market) -> WeightFn:
    """Buy the equal-weight portfolio once and never trade again."""
    w = _with_cash(np.full(m.N, 1.0 / m.N))
    return lambda d, w_cur: w if w_cur[-1] > 0.999 else w_cur


def inverse_vol(m: Market, lookback: int = 63) -> WeightFn:
    def fn(d, w_cur):
        iv = 1.0 / (m.R[d - lookback:d].std(0) + 1e-8)
        return _with_cash(iv / iv.sum())
    return fn


def momentum(m: Market, lookback: int = 252, skip: int = 21, top: float = 1 / 3) -> WeightFn:
    """Equal weight in the top third of assets by 12-1 month return."""
    k = max(1, int(round(m.N * top)))

    def fn(d):
        score = np.log1p(m.R[d - lookback:d - skip]).sum(0)
        w = np.zeros(m.N)
        w[np.argsort(score)[-k:]] = 1.0 / k
        return _with_cash(w)
    return _cached(fn)


def min_variance(m: Market, lookback: int = 252) -> WeightFn:
    """Long-only minimum-variance portfolio with a shrunk covariance matrix."""
    x0 = np.full(m.N, 1.0 / m.N)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]

    def fn(d):
        cov = _shrunk_cov(m.R[d - lookback:d])
        res = minimize(lambda w: w @ cov @ w, x0, jac=lambda w: 2 * cov @ w, bounds=[(0, 1)] * m.N,
                       constraints=cons, method="SLSQP", options={"maxiter": 200, "ftol": 1e-10})
        w = np.clip(res.x, 0, None)
        return _with_cash(w / w.sum())
    return _cached(fn)


def mean_variance(m: Market, lookback: int = 252, risk_aversion: float = 5.0) -> WeightFn:
    """Markowitz with sample means: maximise mu'w - lambda/2 w'Cov w, long-only, remainder in cash.

    This optimises the same utility the agents are trained on, with plug-in estimates.
    """
    x0 = np.full(m.N, 0.5 / m.N)
    cons = [{"type": "ineq", "fun": lambda w: 1.0 - w.sum()}]

    def fn(d):
        x = m.R[d - lookback:d]
        mu = (x - m.rf[d - lookback:d, None]).mean(0) * TRADING_DAYS
        cov = _shrunk_cov(x)
        res = minimize(lambda w: -(mu @ w) + 0.5 * risk_aversion * w @ cov @ w, x0,
                       jac=lambda w: -mu + risk_aversion * cov @ w, bounds=[(0, 1)] * m.N,
                       constraints=cons, method="SLSQP", options={"maxiter": 200, "ftol": 1e-10})
        w = np.clip(res.x, 0, None)
        w = w / max(w.sum(), 1.0)
        return np.append(w, 1.0 - w.sum())
    return _cached(fn)


def vol_managed(m: Market, target_vol: float, lookback: int = 21) -> WeightFn:
    """Equal-weight portfolio scaled by target / realised volatility (capped at 1), rest in cash."""
    def fn(d, w_cur):
        vol = m.R[d - lookback:d].mean(1).std(ddof=1) * np.sqrt(TRADING_DAYS)
        expo = min(1.0, target_vol / (vol + 1e-8))
        return _with_cash(np.full(m.N, 1.0 / m.N), cash=1.0 - expo)
    return fn


def train_vol_target(m: Market) -> float:
    """Median 21-day realised volatility of the equal-weight portfolio over the training split."""
    lo, hi = m.bounds("train")
    ew = m.R[lo:hi].mean(1)
    vols = [ew[i:i + 21].std(ddof=1) for i in range(0, len(ew) - 21, 21)]
    return float(np.median(vols) * np.sqrt(TRADING_DAYS))


def make_baselines(m: Market, fit_market: Market | None = None) -> dict[str, WeightFn]:
    """fit_market: market whose training split fixes the volatility target (defaults to m)."""
    target = train_vol_target(fit_market or m)
    return {
        "Equal weight (1/N)": equal_weight(m),
        "Buy and hold": buy_and_hold(m),
        "Inverse volatility": inverse_vol(m),
        "Momentum 12-1": momentum(m),
        "Minimum variance": min_variance(m),
        "Mean-variance": mean_variance(m),
        "Vol-managed 1/N": vol_managed(m, target),
    }
