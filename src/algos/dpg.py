"""Direct policy gradient ("differentiable backtest").

Prices do not react to the agent, so the whole episode return is a differentiable function of the
policy parameters: we unroll the deterministic policy through the environment and ascend the mean
reward by back-propagation through time (Moody & Saffell 2001; Jiang et al. 2017). Same network,
same environment and same reward as PPO; only the gradient estimator differs.
"""
from __future__ import annotations

import torch

from src.env.portfolio_env import VecPortfolioEnv
from src.models.policy import PortfolioPolicy


def dpg_iteration(policy: PortfolioPolicy, opt: torch.optim.Optimizer, env: VecPortfolioEnv, cfg: dict) -> dict:
    policy.train()
    obs = env.reset()
    total = turn = cash = 0.0
    for _ in range(env.horizon):
        w = torch.softmax(policy(obs)[0], -1)
        obs, reward, _, info = env.step(w)  # differentiable in w; next state carries the gradient
        total = total + reward.mean()
        turn += info["turnover"].mean().item() / env.horizon
        cash += w[:, -1].mean().item() / env.horizon
    loss = -total / env.horizon
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["dpg"]["max_grad_norm"])
    opt.step()
    return {"train_reward": -loss.item(), "train_turnover": turn, "train_cash": cash, "updates": 1}
