"""Daily backtester and performance metrics. One simulator for baselines and agents alike."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.config import TRADING_DAYS
from src.data.market import Market

WeightFn = Callable[[int, np.ndarray], np.ndarray]  # (decision index d, current weights) -> target weights (N+1,)


@dataclass
class BacktestResult:
    dates: np.ndarray     # (D,)
    ret: np.ndarray       # (D,) daily portfolio simple returns, net of costs
    rf: np.ndarray        # (D,)
    weights: np.ndarray   # (n_rebalances, N+1) target weights, cash last
    turnover: np.ndarray  # (n_rebalances,) sum of |traded weight| over risky assets
    cost_bps: float


def run_backtest(market: Market, lo: int, hi: int, weight_fn: WeightFn, step_days: int = 5,
                 cost_bps: float = 10.0) -> BacktestResult:
    """Start in cash at day lo, rebalance every `step_days` days, let weights drift in between.

    weight_fn(d, w) sees only the data of days < d. The cost of a rebalance is charged on that day.
    """
    R, rf, n, c = market.R, market.rf, market.N, cost_bps / 1e4
    w = np.zeros(n + 1)
    w[n] = 1.0
    ret, weights, turnover = np.zeros(hi - lo), [], []
    for d in range(lo, hi):
        cost = 0.0
        if (d - lo) % step_days == 0:
            target = np.asarray(weight_fn(d, w), dtype=np.float64)
            target = np.clip(target, 0.0, None)
            target = target / target.sum()
            turn = np.abs(target[:n] - w[:n]).sum()
            cost, w = c * turn, target
            weights.append(target)
            turnover.append(turn)
        grown = np.append(w[:n] * (1.0 + R[d]), w[n] * (1.0 + rf[d]))
        gross = grown.sum()
        ret[d - lo] = (1.0 - cost) * gross - 1.0
        w = grown / gross
    return BacktestResult(market.dates[lo:hi], ret, rf[lo:hi].copy(), np.array(weights), np.array(turnover), cost_bps)


def sharpe(excess: np.ndarray) -> float:
    return float(excess.mean() / (excess.std(ddof=1) + 1e-12) * np.sqrt(TRADING_DAYS))


def max_drawdown(ret: np.ndarray) -> float:
    wealth = np.cumprod(1.0 + ret)
    return float((wealth / np.maximum.accumulate(wealth) - 1.0).min())


def return_metrics(ret: np.ndarray, rf: np.ndarray) -> dict[str, float]:
    ex = ret - rf
    ann_ret = float(np.exp(np.log1p(ret).mean() * TRADING_DAYS) - 1.0)
    downside = np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2)) * np.sqrt(TRADING_DAYS)
    mdd = max_drawdown(ret)
    tail = np.sort(ret)[: max(1, int(0.05 * len(ret)))]
    return {
        "ann_return": ann_ret,
        "ann_vol": float(ret.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "sharpe": sharpe(ex),
        "sortino": float(ex.mean() * TRADING_DAYS / (downside + 1e-12)),
        "max_drawdown": mdd,
        "calmar": float(ann_ret / (abs(mdd) + 1e-12)),
        "cvar5_daily": float(tail.mean()),
        "final_wealth": float(np.prod(1.0 + ret)),
    }


def compute_metrics(res: BacktestResult) -> dict[str, float]:
    m = return_metrics(res.ret, res.rf)
    years = len(res.ret) / TRADING_DAYS
    # The first rebalance buys the portfolio from cash; exclude it from the turnover statistic.
    turn = float(res.turnover[1:].sum() / years) if len(res.turnover) > 1 else 0.0
    m.update(turnover_annual=turn, cost_drag_annual=turn * res.cost_bps / 1e4,
             avg_cash=float(res.weights[:, -1].mean()),
             avg_max_weight=float(res.weights[:, :-1].max(1).mean()))
    return m


def _block_idx(n: int, block: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Circular block bootstrap index matrix (n_boot, n)."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]


def _sharpe_rows(x: np.ndarray) -> np.ndarray:
    return x.mean(1) / (x.std(1, ddof=1) + 1e-12) * np.sqrt(TRADING_DAYS)


def bootstrap_sharpe(excess: np.ndarray, reference: np.ndarray | None = None, block: int = 21,
                     n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """95% CI of the Sharpe ratio; with `reference`, also of the paired Sharpe difference.

    p_diff is the bootstrap share of resamples in which the strategy does NOT beat the reference.
    """
    idx = _block_idx(len(excess), block, n_boot, np.random.default_rng(seed))
    s = _sharpe_rows(excess[idx])
    out = {"sharpe_lo": float(np.percentile(s, 2.5)), "sharpe_hi": float(np.percentile(s, 97.5))}
    if reference is not None:
        diff = s - _sharpe_rows(reference[idx])
        out.update(diff=sharpe(excess) - sharpe(reference), diff_lo=float(np.percentile(diff, 2.5)),
                   diff_hi=float(np.percentile(diff, 97.5)), p_diff=float((diff <= 0).mean()))
    return out
