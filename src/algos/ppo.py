"""Proximal Policy Optimisation (clipped surrogate, GAE) for the vectorised portfolio environment.

The stochastic policy is a diagonal Gaussian over the N+1 scores; the portfolio is softmax(scores).
Log-probabilities are taken in score space, so no Jacobian correction is needed.
"""
from __future__ import annotations

import math

import torch

from src.env.portfolio_env import VecPortfolioEnv
from src.models.policy import PortfolioPolicy


def _logp(z, mu, log_std):
    return (-0.5 * ((z - mu) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


def ppo_iteration(policy: PortfolioPolicy, opt: torch.optim.Optimizer, env: VecPortfolioEnv, cfg: dict) -> dict:
    p, mt, T, B = cfg["ppo"], env.mt, env.horizon, env.B
    dev = mt.device
    ts = torch.zeros(T, B, dtype=torch.long, device=dev)
    wp = torch.zeros(T, B, mt.N + 1, device=dev)
    zs = torch.zeros_like(wp)
    logps, vals, rews, base = (torch.zeros(T, B, device=dev) for _ in range(4))
    turn = cash = 0.0

    # ---- rollout: B parallel one-year episodes -------------------------------------------------
    policy.eval()
    obs = env.reset()
    with torch.no_grad():
        for s in range(T):
            mu, v = policy(obs)
            z = mu + policy.log_std.exp() * torch.randn_like(mu)
            ts[s], wp[s], zs[s], vals[s], logps[s] = env.t, env.w_prev, z, v, _logp(z, mu, policy.log_std)
            w = torch.softmax(z, -1)
            obs, rews[s], _, info = env.step(w)
            base[s] = info["baseline"]
            turn += info["turnover"].mean().item() / T
            cash += w[:, -1].mean().item() / T
        last_v = policy(obs)[1]  # episodes are truncated, not terminated: bootstrap from the value

        # ---- generalised advantage estimation ------------------------------------------------
        # Market control variate: the equal-weight reward is the same for every action, so subtracting
        # it leaves the policy gradient unbiased and removes most of the reward variance.
        learn = rews - base if p["market_baseline"] else rews
        adv = torch.zeros_like(rews)
        gae = torch.zeros(B, device=dev)
        for s in reversed(range(T)):
            nxt = last_v if s == T - 1 else vals[s + 1]
            delta = learn[s] + p["gamma"] * nxt - vals[s]
            gae = delta + p["gamma"] * p["gae_lambda"] * gae
            adv[s] = gae
        ret = adv + vals

    flat = lambda x: x.reshape(T * B, *x.shape[2:])  # noqa: E731
    ts, wp, zs, logps, adv, ret = map(flat, (ts, wp, zs, logps, adv, ret))

    # ---- clipped policy/value update -----------------------------------------------------------
    policy.train()
    stats = {"pi_loss": 0.0, "v_loss": 0.0, "kl": 0.0}
    n_upd, stop = 0, False
    for _ in range(p["epochs"]):
        for idx in torch.randperm(T * B, device=dev).split(p["minibatch"]):
            mu, v = policy(mt.obs(ts[idx], wp[idx]))  # observations are rebuilt from (t, weights)
            new_logp = _logp(zs[idx], mu, policy.log_std)
            ratio = (new_logp - logps[idx]).exp()
            a = adv[idx]
            a = (a - a.mean()) / (a.std() + 1e-8)
            pi_loss = -torch.min(ratio * a, ratio.clamp(1 - p["clip"], 1 + p["clip"]) * a).mean()
            v_loss = 0.5 * (v - ret[idx]).pow(2).mean()
            entropy = policy.log_std * (mt.N + 1)  # Gaussian entropy up to a constant
            loss = pi_loss + p["vf_coef"] * v_loss - p["ent_coef"] * entropy
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), p["max_grad_norm"])
            opt.step()
            with torch.no_grad():
                policy.log_std.clamp_(-3.0, 0.5)
                kl = (logps[idx] - new_logp).mean().item()
            stats["pi_loss"] += pi_loss.item()
            stats["v_loss"] += v_loss.item()
            stats["kl"] += kl
            n_upd += 1
            if p["target_kl"] and kl > 1.5 * p["target_kl"]:
                stop = True
                break
        if stop:
            break
    out = {k: v / max(n_upd, 1) for k, v in stats.items()}
    out.update(train_reward=rews.mean().item(), train_turnover=turn, train_cash=cash,
               log_std=policy.log_std.item(), updates=n_upd)
    return out
