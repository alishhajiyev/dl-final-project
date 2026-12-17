"""Train one agent.

    python -m src.train --config configs/ppo_tf.yaml --seed 0 [--resume] [--set env.cost_bps=0 --name ppo_tf_nocost]

Writes runs/<name>_s<seed>/{config.yaml, metrics.jsonl, final_metrics.json, env.txt} (tracked in git)
and checkpoints/<name>_s<seed>/{best.pt, last.pt}. The model is selected on the validation Sharpe
ratio (net of costs); the test split is never read here.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import time

import numpy as np
import torch
import yaml

from src.algos.dpg import dpg_iteration
from src.algos.ppo import ppo_iteration
from src.config import CKPT, RUNS, load_config
from src.data.market import Market
from src.env.portfolio_env import MarketTensors, VecPortfolioEnv
from src.eval.backtest import compute_metrics, run_backtest
from src.eval.runner import policy_weight_fn
from src.models.policy import build_policy


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def validate(policy, market: Market, mt: MarketTensors, cfg: dict, part="val") -> dict:
    policy.eval()
    lo, hi = market.bounds(part)
    res = run_backtest(market, lo, hi, policy_weight_fn(policy, mt), cfg["env"]["step_days"], cfg["env"]["eval_cost_bps"])
    return compute_metrics(res)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="overrides such as env.cost_bps=0")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.name:
        cfg["name"] = args.name
    run = f"{cfg['name']}_s{cfg['seed']}"
    run_dir, ck_dir = RUNS / run, CKPT / run
    run_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(cfg["seed"])

    market = Market.load(cfg["universe"])
    mt = MarketTensors(market, cfg["model"]["lookback"], device)
    lo, hi = market.bounds(tuple(cfg["train"]["window"]) if cfg["train"]["window"] else "train")
    algo = cfg["algo"]
    env = VecPortfolioEnv(mt, lo, hi, cfg[algo]["n_envs"], cfg["env"]["horizon"], cfg["env"]["step_days"],
                          cfg["env"]["cost_bps"], cfg["env"]["risk_lambda"], cfg["env"]["reward_scale"], cfg["seed"])
    policy = build_policy(cfg).to(device)
    n_params = sum(p.numel() for p in policy.parameters())
    if algo == "ppo":
        opt = torch.optim.Adam(policy.parameters(), lr=cfg["ppo"]["lr"], eps=1e-5)
        step_fn = ppo_iteration
    elif algo == "dpg":
        opt = torch.optim.AdamW(policy.parameters(), lr=cfg["dpg"]["lr"], weight_decay=cfg["dpg"]["weight_decay"])
        step_fn = dpg_iteration
    else:
        raise ValueError(algo)

    state = {"iter": 0, "best": -1e9, "best_iter": 0, "bad": 0, "seconds": 0.0}
    last = ck_dir / "last.pt"
    if args.resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        policy.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        env.gen.set_state(ck["env_gen"].cpu())
        torch.set_rng_state(ck["torch_rng"].cpu())
        state = ck["state"]
        print(f"resumed {run} at iteration {state['iter']}")
    else:
        (run_dir / "metrics.jsonl").write_text("")
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        (run_dir / "env.txt").write_text(f"python {platform.python_version()}\ntorch {torch.__version__}\n"
                                         f"numpy {np.__version__}\ndevice {gpu}\ngit {_git_hash()}\n")
    print(f"{run}: algo={algo} encoder={cfg['model']['encoder']} params={n_params:,} device={device} "
          f"train days [{lo},{hi}) N={market.N}")

    def save(path):
        torch.save({"model": policy.state_dict(), "opt": opt.state_dict(), "cfg": cfg, "state": state,
                    "env_gen": env.gen.get_state(), "torch_rng": torch.get_rng_state(), "assets": market.assets}, path)

    tr = cfg["train"]
    acc: dict[str, float] = {}
    while state["iter"] < tr["iters"] and state["bad"] < tr["patience"]:
        t0 = time.time()
        out = step_fn(policy, opt, env, cfg)
        state["iter"] += 1
        state["seconds"] += time.time() - t0
        for k, v in out.items():
            acc[k] = acc.get(k, 0.0) + v / tr["eval_every"]
        if state["iter"] % tr["eval_every"] == 0 or state["iter"] == tr["iters"]:
            val = validate(policy, market, mt, cfg)
            improved = val["sharpe"] > state["best"]
            if improved:
                state.update(best=val["sharpe"], best_iter=state["iter"], bad=0)
            else:
                state["bad"] += 1
            row = {"iter": state["iter"], "seconds": round(state["seconds"], 1), **{k: round(v, 5) for k, v in acc.items()},
                   **{f"val_{k}": round(val[k], 5) for k in ("sharpe", "ann_return", "ann_vol", "max_drawdown", "turnover_annual", "avg_cash")}}
            if device.type == "cuda":
                row["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            with open(run_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), "*" if improved else "", flush=True)
            acc = {}
            if improved:
                save(ck_dir / "best.pt")
            save(last)  # a killed or timed-out job continues from here with --resume

    best = torch.load(ck_dir / "best.pt", map_location=device, weights_only=False)
    policy.load_state_dict(best["model"])
    final = {"run": run, "algo": algo, "encoder": cfg["model"]["encoder"], "params": n_params,
             "iters": state["iter"], "best_iter": state["best_iter"], "train_seconds": round(state["seconds"], 1),
             "device": str(device), "val": validate(policy, market, mt, cfg)}
    if device.type == "cuda":
        final["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (run_dir / "final_metrics.json").write_text(json.dumps(final, indent=2))
    print("best val:", json.dumps(final["val"]))


if __name__ == "__main__":
    main()
