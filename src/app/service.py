"""Product logic of SectorPilot, independent of the web layer (so it is unit-testable)."""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.baselines.strategies import make_baselines
from src.config import CKPT, ROOT, SPLITS, WARMUP
from src.data.market import Market
from src.env.portfolio_env import MarketTensors
from src.eval.backtest import compute_metrics, run_backtest
from src.eval.runner import policy_weight_fn
from src.models.policy import load_policy

AGENT = "SectorPilot agent"
DISCLAIMER = "Research prototype trained on historical data. Not investment advice."


class Advisor:
    def __init__(self, config: str | Path | None = None):
        path = Path(config or os.environ.get("APP_CONFIG") or ROOT / "configs" / "app.yaml")
        self.cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.market = Market.load(self.cfg["universe"])
        paths = sorted(CKPT.glob(f"{self.cfg['group']}_s*/best.pt"))
        self.policies = [load_policy(p, "cpu")[0] for p in paths]
        self.runs = [p.parent.name for p in paths]
        self.lookback = self.policies[0].lookback if self.policies else 60
        self.mt = MarketTensors(self.market, self.lookback)
        self.strategies = dict(make_baselines(self.market))
        if self.policies:
            self.strategies = {AGENT: policy_weight_fn(self.policies, self.mt), **self.strategies}

    # ------------------------------------------------------------------------------------------
    def health(self) -> dict:
        m = self.market
        return {"status": "ok", "model_loaded": bool(self.policies), "ensemble": self.runs, "universe": self.cfg["universe"],
                "assets": m.assets, "data_first": str(m.dates[0]), "data_last": str(m.dates[-1]),
                "splits": SPLITS, "disclaimer": DISCLAIMER}

    def split_of(self, date: str) -> str:
        d = np.datetime64(date)
        for part, (a, b) in SPLITS.items():
            if np.datetime64(a) <= d <= np.datetime64(b):
                return part
        return "after the data" if d > self.market.dates[-1] else "before the data"

    def _weights_now(self, market: Market, strategies: dict, t: int, holdings: dict | None, cost_bps: float) -> dict:
        names = market.assets + ["CASH"]
        w_cur = np.zeros(market.N + 1)
        if holdings:
            unknown = set(holdings) - set(names)
            if unknown:
                raise ValueError(f"unknown assets in holdings: {sorted(unknown)}")
            for k, v in holdings.items():
                w_cur[names.index(k)] = float(v)
            if (w_cur < 0).any() or w_cur.sum() > 1 + 1e-6:
                raise ValueError("holdings must be non-negative weights that sum to at most 1")
        w_cur[-1] += 1.0 - w_cur.sum()  # whatever is not listed is cash
        name = AGENT if AGENT in strategies else "Vol-managed 1/N"
        w = np.asarray(strategies[name](t, w_cur), dtype=np.float64)
        w = w / w.sum()
        turnover = float(np.abs(w[:-1] - w_cur[:-1]).sum())
        lr = np.log1p(market.R)
        signals = {a: {"return_12m_pct": round(100 * float(np.expm1(lr[t - 252:t, i].sum())), 1),
                       "vol_3m_pct": round(100 * float(market.R[t - 63:t, i].std() * np.sqrt(252)), 1)}
                   for i, a in enumerate(market.assets)}
        return {"strategy": name, "as_of": str(market.dates[t - 1]), "weights": dict(zip(names, np.round(w, 4).tolist())),
                "current": dict(zip(names, np.round(w_cur, 4).tolist())),
                "trades": dict(zip(names, np.round(w - w_cur, 4).tolist())),
                "turnover": round(turnover, 4), "cost_pct_of_portfolio": round(turnover * cost_bps / 100, 4),
                "signals": signals, "disclaimer": DISCLAIMER}

    def recommend(self, date: str | None = None, holdings: dict | None = None) -> dict:
        """Target portfolio decided after the close of `date` (default: the last day in the data)."""
        m = self.market
        t = m.T if date is None else m.index_of(date, "right")
        if t <= WARMUP:
            raise ValueError(f"need {WARMUP} trading days of history before the date; earliest is {m.dates[WARMUP]}")
        out = self._weights_now(m, self.strategies, t, holdings, self.cfg["cost_bps"])
        out["data_split"] = self.split_of(out["as_of"])
        return out

    def recommend_csv(self, csv_text: str, holdings: dict | None = None) -> dict:
        """New input: a CSV with a date column and one column of daily simple returns per asset.

        The network shares its weights across assets, so it accepts any universe without retraining.
        """
        df = pd.read_csv(io.StringIO(csv_text), index_col=0, parse_dates=True).dropna()
        if len(df) < WARMUP + 1 or df.shape[1] < 2:
            raise ValueError(f"need at least {WARMUP + 1} rows of daily returns and 2 asset columns")
        if df.drop(columns=[c for c in ("RF", "MKT") if c in df]).abs().max().max() > 1.0:
            raise ValueError("returns must be decimals (0.01 = 1%), not percent or prices")
        market = Market.from_frame(df)
        strategies = dict(make_baselines(market, fit_market=self.market))
        if self.policies:
            strategies[AGENT] = policy_weight_fn(self.policies, MarketTensors(market, self.lookback))
        out = self._weights_now(market, strategies, market.T, holdings, self.cfg["cost_bps"])
        out["data_split"] = "user data (zero-shot)"
        return out

    def backtest(self, start: str, end: str, strategies: list[str] | None = None, cost_bps: float | None = None) -> dict:
        m = self.market
        lo, hi = max(m.index_of(start), WARMUP), m.index_of(end, "right")
        if hi - lo < 60:
            raise ValueError("choose a period of at least 60 trading days")
        cost = self.cfg["cost_bps"] if cost_bps is None else float(cost_bps)
        chosen = strategies or [s for s in (AGENT, "Equal weight (1/N)", "Vol-managed 1/N", "Momentum 12-1") if s in self.strategies]
        out = {"start": str(m.dates[lo]), "end": str(m.dates[hi - 1]), "cost_bps": cost, "strategies": {},
               "in_sample_warning": bool(m.dates[lo] <= np.datetime64(SPLITS["val"][1]) and self.policies),
               "dates": m.dates[lo:hi].astype(str).tolist(), "disclaimer": DISCLAIMER}
        for name in chosen:
            res = run_backtest(m, lo, hi, self.strategies[name], self.cfg["step_days"], cost)
            out["strategies"][name] = {"metrics": compute_metrics(res), "wealth": np.cumprod(1 + res.ret).round(5).tolist()}
        return out
