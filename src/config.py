"""Project-wide constants: paths, the fixed chronological split, and config loading."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RUNS = ROOT / "runs"
CKPT = ROOT / "checkpoints"

TRADING_DAYS = 252
WARMUP = 252  # days of history every decision needs (longest feature lookback)

# Kenneth R. French Data Library, daily value-weighted industry portfolios.
FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"
UNIVERSES = {
    "ind10": "10_Industry_Portfolios_daily",
    "ind30": "30_Industry_Portfolios_daily",
    "ind49": "49_Industry_Portfolios_daily",
}
FACTORS = "F-F_Research_Data_Factors_daily"

DATA_START = "1963-07-01"  # CRSP daily coverage of all three exchanges groups starts here
DATA_END = "2026-09-30"    # fixed vintage end so that the test period does not move with new downloads

# The split was fixed before any training. All tuning uses the validation split; the test split is
# read once, by src.eval.reproduce.
SPLITS = {
    "train": ("1963-07-01", "1999-12-31"),
    "val": ("2000-01-01", "2009-12-31"),
    "test": ("2010-01-01", DATA_END),
}

DEFAULTS = {
    "name": "run",
    "universe": "ind30",
    "algo": "ppo",  # ppo | dpg
    "seed": 0,
    "model": {
        "encoder": "transformer",  # mlp | gru | transformer
        "d_model": 64,
        "n_layers": 2,
        "n_heads": 4,
        "dropout": 0.0,
        "cross_asset": True,
        "lookback": 60,
        "patch": 5,
    },
    "env": {
        "step_days": 5,       # rebalance every 5 trading days
        "horizon": 52,        # decisions per training episode (about one year)
        "cost_bps": 10.0,     # proportional cost per unit of traded weight (training)
        "eval_cost_bps": 10.0,  # cost used for model selection on validation; never ablated
        "risk_lambda": 5.0,   # reward = excess log return - lambda/2 * (excess log return)^2
        "reward_scale": 100.0,
    },
    "ppo": {
        "n_envs": 256,
        "epochs": 4,
        "minibatch": 2048,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip": 0.2,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "lr": 3.0e-4,
        "max_grad_norm": 0.5,
        "target_kl": 0.03,
        "init_log_std": -2.0,     # std of the exploration noise on the scores = exp(-2) = 0.135
        "market_baseline": True,  # subtract the equal-weight reward as a control variate
    },
    "dpg": {
        "n_envs": 128,
        "lr": 1.0e-3,
        "weight_decay": 1.0e-4,
        "max_grad_norm": 1.0,
    },
    "train": {
        "iters": 300,
        "eval_every": 10,
        "patience": 15,       # evaluations without a better val Sharpe before stopping
        "window": None,       # optional [start, end] dates overriding the train split (smoke tests only)
    },
}


def _merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    """DEFAULTS <- yaml file <- `a.b=value` overrides."""
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, encoding="utf-8") as f:
            _merge(cfg, yaml.safe_load(f) or {})
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg
