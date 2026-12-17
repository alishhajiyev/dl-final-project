"""Vectorised, differentiable portfolio-allocation environment written in PyTorch.

State   : 60-day window of per-asset returns, momentum/volatility features, market features and the
          current (drifted) portfolio weights.
Action  : target weights on the simplex over N risky assets + cash (long-only, no leverage).
Dynamics: the portfolio is rebalanced to the target, pays a proportional cost on traded weight,
          then drifts for `step_days` trading days. Prices are exogenous (the agent is a price taker).
Reward  : scale * (x - lambda/2 * x^2), x = log return in excess of cash over the step, net of costs.

All B environments are simulated in one batch on the GPU; the step is differentiable in the action,
which the direct-policy-gradient trainer uses and PPO ignores.
"""
from __future__ import annotations

import numpy as np
import torch

from src.data.market import Market, build_features


class MarketTensors:
    """Feature and return tensors of one market on one device."""

    def __init__(self, market: Market, lookback: int = 60, device: str | torch.device = "cpu"):
        f = build_features(market.R, market.rf)
        self.T, self.N, self.lookback, self.device = market.T, market.N, lookback, torch.device(device)
        self.seq = torch.as_tensor(f["seq"], device=device)        # (T, N, 3)
        self.static = torch.as_tensor(f["static"], device=device)  # (T+1, N, 6)
        self.glob = torch.as_tensor(f["glob"], device=device)      # (T+1, 7)
        cum = np.concatenate([np.zeros((1, market.N)), np.cumsum(np.log1p(market.R), 0)])
        cumrf = np.concatenate([[0.0], np.cumsum(np.log1p(market.rf))])
        self.cum = torch.as_tensor(cum, dtype=torch.float64, device=device)      # (T+1, N)
        self.cumrf = torch.as_tensor(cumrf, dtype=torch.float64, device=device)  # (T+1,)
        self._off = torch.arange(-lookback, 0, device=device)

    def obs(self, t: torch.Tensor, w_prev: torch.Tensor) -> dict[str, torch.Tensor]:
        """Observation at decision indices t (B,), given current weights w_prev (B, N+1)."""
        seq = self.seq[t[:, None] + self._off]  # (B, L, N, 3): days t-L .. t-1
        return {"seq": seq.permute(0, 2, 1, 3), "static": self.static[t], "glob": self.glob[t], "w_prev": w_prev}

    def growth(self, t: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Gross growth of each asset (B, N) and of cash (B,) over days t .. t+k-1."""
        g = torch.exp(self.cum[t + k] - self.cum[t]).float()
        gc = torch.exp(self.cumrf[t + k] - self.cumrf[t]).float()
        return g, gc


def transition(mt: MarketTensors, t, w_prev, w, k: int, cost: float, lam: float, scale: float):
    """One rebalance + k days of drift. Returns (reward, new drifted weights, info)."""
    n = mt.N
    g, gc = mt.growth(t, k)
    turnover = (w[:, :n] - w_prev[:, :n]).abs().sum(1)          # trading cash itself is free
    gross = (w[:, :n] * g).sum(1) + w[:, n] * gc
    net = (1.0 - cost * turnover) * gross
    x = torch.log(net) - torch.log(gc)                           # excess log return, net of costs
    reward = scale * (x - 0.5 * lam * x * x)
    w_new = torch.cat([w[:, :n] * g, (w[:, n] * gc)[:, None]], 1) / gross[:, None]
    # Reward of the cost-free equal-weight portfolio over the same days. It does not depend on the action,
    # so PPO may subtract it as a control variate (removes the common market move from the advantage).
    xb = torch.log(g.mean(1)) - torch.log(gc)
    info = {"turnover": turnover, "logret": torch.log(net), "excess": x, "baseline": scale * (xb - 0.5 * lam * xb * xb)}
    return reward, w_new, info


class VecPortfolioEnv:
    def __init__(self, mt: MarketTensors, lo: int, hi: int, n_envs: int, horizon: int, step_days: int = 5,
                 cost_bps: float = 10.0, risk_lambda: float = 5.0, reward_scale: float = 100.0, seed: int = 0):
        assert lo >= mt.lookback and hi - lo >= horizon * step_days, "split too short for one episode"
        self.mt, self.lo, self.hi, self.B, self.horizon, self.k = mt, lo, hi, n_envs, horizon, step_days
        self.cost, self.lam, self.scale = cost_bps / 1e4, risk_lambda, reward_scale
        self.gen = torch.Generator(device=mt.device).manual_seed(seed)
        self.t = self.w_prev = None
        self.n = 0

    def reset(self) -> dict[str, torch.Tensor]:
        """Random start day anywhere in the split; random initial portfolio (flat Dirichlet)."""
        dev = self.mt.device
        last = self.hi - self.horizon * self.k
        self.t = torch.randint(self.lo, last + 1, (self.B,), generator=self.gen, device=dev)
        e = -torch.log(torch.rand(self.B, self.mt.N + 1, generator=self.gen, device=dev).clamp_min(1e-9))
        self.w_prev = e / e.sum(1, keepdim=True)
        self.n = 0
        return self.mt.obs(self.t, self.w_prev)

    def step(self, w: torch.Tensor):
        reward, self.w_prev, info = transition(self.mt, self.t, self.w_prev, w, self.k, self.cost, self.lam, self.scale)
        self.t = self.t + self.k
        self.n += 1
        return self.mt.obs(self.t, self.w_prev), reward, self.n >= self.horizon, info
