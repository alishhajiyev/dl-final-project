"""Compact view of a training log or metrics.jsonl:  python scripts/showlog.py runs/<run>/metrics.jsonl"""
import json
import sys

for line in open(sys.argv[1], encoding="utf-8") if len(sys.argv) > 1 else sys.stdin:
    if line.startswith("{"):
        d = json.loads(line.rstrip(" *\n"))
        print(f"it {d['iter']:4d} {d['seconds']:7.0f}s | train rew {d['train_reward']:+.3f} turn {d['train_turnover']:.3f} "
              f"cash {d['train_cash']:.2f} | val Sharpe {d['val_sharpe']:.3f} vol {d['val_ann_vol']:.3f} "
              f"mdd {d['val_max_drawdown']:.2f} turn/yr {d['val_turnover_annual']:.1f} cash {d['val_avg_cash']:.2f}", flush=True)
