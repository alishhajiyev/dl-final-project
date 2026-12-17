"""One command that reproduces the headline numbers from a clean checkout:

    python -m src.eval.reproduce

It downloads the public data if needed, loads the released checkpoints listed in configs/final.yaml,
runs every baseline and agent through the shared backtester on the held-out TEST split and rebuilds
runs/final/ (tables, figures, daily returns). No training and no GPU are needed (about 5 minutes on CPU).

The test split is evaluated once, after every choice has been made on validation. `--part val`
re-creates the validation tables with the same code path.
"""
from __future__ import annotations

import argparse
import json

import yaml

from src.config import DATA_PROC, DATA_RAW, ROOT, RUNS
from src.eval.evaluate import evaluate, find_groups, training_curves


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test", choices=["test", "val"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "final.yaml"))
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        final = yaml.safe_load(f)

    universes = [final["universe"]] + list(final.get("transfer_universes", []))
    if not all((DATA_PROC / f"{u}.parquet").exists() for u in universes):
        import sys

        from src.data import prepare
        sys.argv = ["prepare"]
        prepare.main()
    recorded = final.get("data_sha256") or {}
    manifest = json.loads((DATA_RAW / "MANIFEST.json").read_text()) if (DATA_RAW / "MANIFEST.json").exists() else {}
    for name, sha in recorded.items():
        if name in manifest and manifest[name]["sha256"] != sha:
            print(f"WARNING: {name} differs from the vintage used in the paper (the data library is revised "
                  f"monthly); numbers can deviate slightly.")

    groups = find_groups(final["universe"], final["groups"])
    missing = [g for g in final["groups"] if g not in groups]
    if missing:
        print(f"WARNING: no checkpoints for {missing}; train them first (see slurm/README.md).")
    out = RUNS / ("final" if args.part == "test" else "final_val")
    res = evaluate(args.part, final["universe"], groups, out)
    if groups:
        training_curves(groups, out / "figures" / "training_curves.png")
    for u in final.get("transfer_universes", []):  # zero-shot transfer of the same weights to another universe
        evaluate(args.part, u, groups, out / f"transfer_{u}")
    head = f"{final['headline']} (ensemble)"
    row = next((r for r in res["rows"] if r["name"] == head), None)
    if row:
        print(f"\nHEADLINE [{args.part}] {head}: Sharpe {row['sharpe']:.2f} "
              f"(95% CI {row['sharpe_lo']:.2f}..{row['sharpe_hi']:.2f}), "
              f"difference to 1/N {row['diff']:+.2f} ({row['diff_lo']:+.2f}..{row['diff_hi']:+.2f}), "
              f"max drawdown {100 * row['max_drawdown']:.1f}%")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
