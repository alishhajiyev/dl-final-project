"""Deployment note numbers on CPU: latency, model size, memory.

    python -m src.app.bench            # writes runs/deploy_note.json
"""
from __future__ import annotations

import json
import os
import platform
import time

import numpy as np
import torch

from src.app.service import Advisor
from src.config import CKPT, RUNS


def _rss_mb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return float("nan")


def main() -> None:
    t0 = time.perf_counter()
    adv = Advisor()
    load_s = time.perf_counter() - t0
    m = adv.market
    rng = np.random.default_rng(0)
    days = rng.integers(m.T - 6000, m.T - 4300, 200)  # dates inside the validation decade
    lat = []
    for d in days:
        t = time.perf_counter()
        adv.recommend(str(m.dates[d]))
        lat.append(1000 * (time.perf_counter() - t))
    lat = np.array(lat[5:])
    t = time.perf_counter()
    adv.backtest("2000-01-01", "2009-12-31", [next(iter(adv.strategies))])  # validation decade
    bt_s = time.perf_counter() - t
    files = [CKPT / r / "best.pt" for r in adv.runs]
    note = {
        "model_loaded": bool(adv.policies), "ensemble_size": len(adv.policies),
        "parameters_per_model": sum(p.numel() for p in adv.policies[0].parameters()) if adv.policies else 0,
        "checkpoint_mb_total": round(sum(os.path.getsize(f) for f in files) / 2**20, 2),
        "startup_seconds": round(load_s, 2),
        "recommend_latency_ms": {"p50": round(float(np.percentile(lat, 50)), 1), "p95": round(float(np.percentile(lat, 95)), 1),
                                 "mean": round(float(lat.mean()), 1)},
        "backtest_10y_seconds": round(bt_s, 1),
        "process_rss_mb": round(_rss_mb(), 0),
        "cpu": platform.processor() or platform.machine(), "threads": torch.get_num_threads(), "torch": torch.__version__,
    }
    RUNS.mkdir(exist_ok=True)
    (RUNS / "deploy_note.json").write_text(json.dumps(note, indent=2))
    print(json.dumps(note, indent=2))


if __name__ == "__main__":
    main()
