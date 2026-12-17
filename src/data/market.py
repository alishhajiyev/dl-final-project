"""Market container and causal feature construction.

Index convention used everywhere: R[d] is the return earned on trading day d. A *decision index* t
means "decide after the close of day t-1, before day t". Every feature at decision index t uses
days <= t-1 only; the reward of that decision uses days t .. t+k-1. t may equal T (the day after
the last observation), which is what the live recommendation uses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import DATA_PROC, SPLITS, TRADING_DAYS, WARMUP

F_SEQ, F_STATIC, F_GLOB = 3, 6, 7


@dataclass
class Market:
    dates: np.ndarray      # (T,) datetime64[D]
    assets: list[str]
    R: np.ndarray          # (T, N) daily simple returns of the risky assets
    rf: np.ndarray         # (T,) daily risk-free return (cash)
    mkt: np.ndarray        # (T,) value-weighted market return (reference only)

    @classmethod
    def load(cls, universe: str) -> "Market":
        path = DATA_PROC / f"{universe}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run: python -m src.data.prepare")
        return cls.from_frame(pd.read_parquet(path))

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "Market":
        """df: date index, one column of daily simple returns per asset; optional RF and MKT columns."""
        df = df.sort_index()
        assets = [c for c in df.columns if c not in ("RF", "MKT")]
        R = df[assets].to_numpy(np.float64)
        rf = df["RF"].to_numpy(np.float64) if "RF" in df else np.zeros(len(df))
        mkt = df["MKT"].to_numpy(np.float64) if "MKT" in df else R.mean(1)
        return cls(df.index.to_numpy().astype("datetime64[D]"), assets, R, rf, mkt)

    @property
    def T(self) -> int:
        return self.R.shape[0]

    @property
    def N(self) -> int:
        return self.R.shape[1]

    def index_of(self, date: str, side: str = "left") -> int:
        return int(np.searchsorted(self.dates, np.datetime64(date), side=side))

    def bounds(self, part: str | tuple) -> tuple[int, int]:
        """Decision-index range [lo, hi) of a split (or of an explicit (start, end) date pair)."""
        a, b = SPLITS[part] if isinstance(part, str) else part
        lo = max(self.index_of(a), WARMUP)
        hi = self.index_of(b, "right") if b else self.T
        return lo, hi


def _roll_sum(x: np.ndarray, h: int) -> np.ndarray:
    """out[t] = sum of x[t-h:t] for t >= h (0 before). Output has one more row than x."""
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, 0)])
    out = np.zeros_like(c)
    out[h:] = c[h:] - c[:-h]
    return out


def _roll_vol(x: np.ndarray, h: int) -> np.ndarray:
    """Annualised rolling standard deviation over x[t-h:t]."""
    m1, m2 = _roll_sum(x, h) / h, _roll_sum(x * x, h) / h
    return np.sqrt(np.maximum(m2 - m1 * m1, 1e-12) * h / (h - 1) * TRADING_DAYS)


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)


def build_features(R: np.ndarray, rf: np.ndarray) -> dict[str, np.ndarray]:
    """Causal features.

    seq    (T, N, 3)    per *day* d: asset return, return relative to the cross-section, market return (in %)
    static (T+1, N, 6)  per *decision index* t: 4 cross-sectional momentum z-scores, 2 relative log vols
    glob   (T+1, 7)     per decision index t: market vol (2), market momentum (3), dispersion, risk-free level
    """
    T, N = R.shape
    ew = R.mean(1)
    seq = np.stack([R, R - ew[:, None], np.broadcast_to(ew[:, None], (T, N))], -1) * 100.0
    seq = np.clip(seq, -10.0, 10.0)

    lr = np.log1p(R)
    m21, m63, m252 = _roll_sum(lr, 21), _roll_sum(lr, 63), _roll_sum(lr, 252)
    v21, v63 = _roll_vol(R, 21), _roll_vol(R, 63)
    static = np.stack([
        _zscore(m21), _zscore(m63), _zscore(m252), _zscore(m252 - m21),   # last one: 12-1 momentum
        np.log(v21 / v21.mean(1, keepdims=True)), np.log(v63 / v63.mean(1, keepdims=True)),
    ], -1)

    lew = np.log1p(ew)
    ref = 0.15  # typical annual equity volatility, used only as a fixed scale
    disp = _roll_sum(R.std(1), 21) / 21
    rf_prev = np.concatenate([[rf[0]], rf])  # rf_prev[t] = rf[t-1]
    glob = np.stack([
        np.log(_roll_vol(ew, 21) / ref), np.log(_roll_vol(ew, 63) / ref),
        _roll_sum(lew, 21) / (ref * np.sqrt(21 / 252)), _roll_sum(lew, 63) / (ref * np.sqrt(63 / 252)),
        _roll_sum(lew, 252) / ref,
        np.log(np.maximum(disp, 1e-6) / 0.01),
        rf_prev * TRADING_DAYS * 10.0,
    ], -1)
    static[:WARMUP] = 0.0
    glob[:WARMUP] = 0.0
    return {"seq": seq.astype(np.float32), "static": static.astype(np.float32), "glob": glob.astype(np.float32)}
