"""Glue between trained policies and the backtester."""
from __future__ import annotations

import numpy as np
import torch

from src.env.portfolio_env import MarketTensors
from src.eval.backtest import WeightFn
from src.models.policy import PortfolioPolicy


def policy_weight_fn(policies: PortfolioPolicy | list[PortfolioPolicy], mt: MarketTensors) -> WeightFn:
    """Deterministic target weights of one policy, or the average over an ensemble of seeds."""
    plist = policies if isinstance(policies, (list, tuple)) else [policies]

    def fn(d: int, w_cur: np.ndarray) -> np.ndarray:
        t = torch.tensor([d], device=mt.device)
        wp = torch.as_tensor(w_cur, dtype=torch.float32, device=mt.device)[None]
        obs = mt.obs(t, wp)
        w = torch.stack([p.act(obs)[0] for p in plist]).mean(0)
        return w.double().cpu().numpy()
    return fn
