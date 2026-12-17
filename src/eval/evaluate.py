"""Compare baselines and trained agents on one split with the shared backtester.

    python -m src.eval.evaluate --part val                      # every agent in checkpoints/ for ind30
    python -m src.eval.evaluate --part val --groups ppo_tf dpg_tf --universe ind49 --out runs/transfer_ind49_val

A *group* is a run name without its seed suffix: checkpoints/<group>_s<seed>/best.pt. For each group
the table reports mean +- std over seeds and the seed ensemble (average of the seeds' weights).
Development uses --part val; the test split is evaluated by src.eval.reproduce only.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.baselines.strategies import make_baselines  # noqa: E402
from src.config import CKPT, RUNS  # noqa: E402
from src.data.market import Market  # noqa: E402
from src.env.portfolio_env import MarketTensors  # noqa: E402
from src.eval.backtest import BacktestResult, bootstrap_sharpe, compute_metrics, return_metrics, run_backtest  # noqa: E402
from src.eval.runner import policy_weight_fn  # noqa: E402
from src.models.policy import load_policy  # noqa: E402

REFERENCE = "Equal weight (1/N)"
COSTS = [0.0, 5.0, 10.0, 25.0, 50.0]
PERIODS = {
    "val": [("2000-2002 dot-com bust", "2000-01-01", "2002-12-31"), ("2003-2006 expansion", "2003-01-01", "2006-12-31"),
            ("2007-2009 financial crisis", "2007-01-01", "2009-12-31")],
    "test": [("2010-2019 expansion", "2010-01-01", "2019-12-31"), ("2020 pandemic", "2020-01-01", "2020-12-31"),
             ("2021 recovery", "2021-01-01", "2021-12-31"), ("2022 bear market", "2022-01-01", "2022-12-31"),
             ("2023-2026", "2023-01-01", "2026-12-31")],
}
COLS = ["ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar", "turnover_annual", "avg_cash"]


def find_groups(universe: str, names: list[str] | None) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for path in sorted(CKPT.glob("*_s*/best.pt")):
        m = re.fullmatch(r"(.+)_s(\d+)", path.parent.name)
        if not m or m.group(1).startswith("smoke"):
            continue
        if names is None:
            if torch.load(path, map_location="cpu", weights_only=False)["cfg"]["universe"] != universe:
                continue
        elif m.group(1) not in names:
            continue
        groups.setdefault(m.group(1), []).append(path)
    return groups


def _md(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return chr(10).join(lines)


def _fmt(row: dict) -> dict:
    pct = lambda v: f"{100 * v:.1f}"  # noqa: E731
    out = {"Strategy": row["name"], "Seeds": row.get("n_seeds", ""),
           "Return %": pct(row["ann_return"]), "Vol %": pct(row["ann_vol"]),
           "Sharpe": f"{row['sharpe']:.2f}" + (f" ± {row['sharpe_std']:.2f}" if "sharpe_std" in row else ""),
           "Sharpe 95% CI": f"[{row['sharpe_lo']:.2f}, {row['sharpe_hi']:.2f}]" if "sharpe_lo" in row else "",
           "ΔSharpe vs 1/N": (f"{row['diff']:+.2f} [{row['diff_lo']:+.2f}, {row['diff_hi']:+.2f}]" if "diff" in row else ""),
           "Sortino": f"{row['sortino']:.2f}", "Max DD %": pct(row["max_drawdown"]), "Calmar": f"{row['calmar']:.2f}",
           "Turnover/yr": f"{row['turnover_annual']:.1f}", "Cash %": pct(row["avg_cash"])}
    return out


def evaluate(part: str, universe: str, groups: dict[str, list[Path]], out: Path, step_days: int = 5,
             cost_bps: float = 10.0, n_boot: int = 2000, device: str = "cpu") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    market = Market.load(universe)
    lo, hi = market.bounds(part)
    results: dict[str, BacktestResult] = {}
    rows: list[dict] = []
    fns: dict[str, object] = {}  # weight functions reused for the cost sweep

    for name, fn in make_baselines(market).items():
        results[name] = run_backtest(market, lo, hi, fn, step_days, cost_bps)
        rows.append({"name": name, "kind": "baseline", **compute_metrics(results[name])})
        fns[name] = fn
    ref_ex = results[REFERENCE].ret - results[REFERENCE].rf

    seed_rows = []
    for g, paths in groups.items():
        loaded = [load_policy(p, device) for p in paths]
        policies = [p for p, _ in loaded]
        mt = MarketTensors(market, policies[0].lookback, device)
        per_seed = []
        for path, pol in zip(paths, policies):
            m = compute_metrics(run_backtest(market, lo, hi, policy_weight_fn(pol, mt), step_days, cost_bps))
            per_seed.append(m)
            seed_rows.append({"group": g, "run": path.parent.name, **m})
        mean = {k: float(np.mean([m[k] for m in per_seed])) for k in per_seed[0]}
        rows.append({"name": f"{g} (mean of seeds)", "kind": "agent", "n_seeds": len(paths), **mean,
                     "sharpe_std": float(np.std([m["sharpe"] for m in per_seed]))})
        ens = f"{g} (ensemble)"
        fns[ens] = policy_weight_fn(policies, mt)
        results[ens] = run_backtest(market, lo, hi, fns[ens], step_days, cost_bps)
        rows.append({"name": ens, "kind": "agent", "n_seeds": len(paths), **compute_metrics(results[ens])})

    for row in rows:  # block-bootstrap confidence intervals for every row that is one return series
        res = results.get(row["name"])
        if res is not None:
            row.update(bootstrap_sharpe(res.ret - res.rf, None if row["name"] == REFERENCE else ref_ex, n_boot=n_boot))

    # ---- sub-period (regime) breakdown and cost sensitivity ---------------------------------
    periods = []
    for label, a, b in PERIODS.get(part, []):
        for name, res in results.items():
            mask = (res.dates >= np.datetime64(a)) & (res.dates <= np.datetime64(b))
            if mask.sum() > 60:
                m = return_metrics(res.ret[mask], res.rf[mask])
                periods.append({"period": label, "name": name, "sharpe": m["sharpe"], "ann_return": m["ann_return"],
                                "max_drawdown": m["max_drawdown"]})
    sweep_names = [n for n in fns if n in (REFERENCE, "Vol-managed 1/N", "Momentum 12-1", "Minimum variance") or n.endswith("(ensemble)")]
    sweep = {n: [compute_metrics(run_backtest(market, lo, hi, fns[n], step_days, c))["sharpe"] for c in COSTS] for n in sweep_names}

    # ---- files ------------------------------------------------------------------------------
    table = pd.DataFrame([_fmt(r) for r in rows])
    header = (f"Split: **{part}** ({market.dates[lo]} to {market.dates[hi - 1]}, {hi - lo} trading days), universe {universe} "
              f"(N={market.N}), rebalance every {step_days} days, cost {cost_bps:g} bps per unit of traded weight. "
              f"CI: circular block bootstrap, 21-day blocks, {n_boot} resamples.\n\n")
    (out / f"results_{part}.md").write_text(header + _md(table) + "\n", encoding="utf-8")
    table.to_csv(out / f"results_{part}.csv", index=False)
    if periods:
        pt = pd.DataFrame(periods).pivot(index="name", columns="period", values="sharpe")
        pt = pt[[p[0] for p in PERIODS[part] if p[0] in pt.columns]].loc[list(results)]
        (out / f"periods_{part}.md").write_text("Sharpe ratio by sub-period.\n\n" + _md(pt.round(2).reset_index()) + "\n", encoding="utf-8")
    sw = pd.DataFrame(sweep, index=[f"{c:g} bps" for c in COSTS]).T
    (out / f"cost_sweep_{part}.md").write_text("Sharpe ratio at different trading costs (agents are NOT retrained).\n\n"
                                               + _md(sw.round(2).rename_axis('name').reset_index()) + "\n", encoding="utf-8")
    payload = {"part": part, "universe": universe, "first": str(market.dates[lo]), "last": str(market.dates[hi - 1]),
               "days": hi - lo, "cost_bps": cost_bps, "step_days": step_days, "rows": rows, "seeds": seed_rows,
               "periods": periods, "cost_sweep": {"costs": COSTS, "sharpe": sweep}}
    (out / f"results_{part}.json").write_text(json.dumps(payload, indent=2))
    np.savez_compressed(out / f"daily_{part}.npz", dates=results[REFERENCE].dates.astype(str),
                        rf=results[REFERENCE].rf, **{re.sub(r"\W+", "_", n): r.ret for n, r in results.items()})
    _figures(results, rows, sweep, market, part, out / "figures")
    print(header + _md(table))
    return payload


def _figures(results, rows, sweep, market, part, fig_dir: Path) -> None:
    agents = [n for n in results if n.endswith("(ensemble)")]
    shown = agents + [REFERENCE, "Vol-managed 1/N", "Momentum 12-1", "Minimum variance"]
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for i, n in enumerate(shown):
        r = results[n]
        wealth = np.cumprod(1 + r.ret)
        kw = {"lw": 2.0 if n in agents else 1.1, "color": colors[i % 10], "ls": "-" if n in agents else "--"}
        a1.plot(r.dates, wealth, label=n, **kw)
        a2.plot(r.dates, 100 * (wealth / np.maximum.accumulate(wealth) - 1), **kw)
    a1.set_yscale("log")
    a1.set_ylabel("Wealth (start = 1, log scale)")
    a1.set_title(f"Net-of-cost wealth and drawdown, {part} split")
    a1.legend(fontsize=8, ncol=2)
    a1.grid(alpha=0.3)
    a2.set_ylabel("Drawdown %")
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / f"equity_{part}.png", dpi=160)
    plt.close(fig)

    one = [r for r in rows if "sharpe_lo" in r]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(one) + 1.4))
    y = np.arange(len(one))[::-1]
    s = np.array([r["sharpe"] for r in one])
    err = np.array([[r["sharpe"] - r["sharpe_lo"], r["sharpe_hi"] - r["sharpe"]] for r in one]).T
    ax.barh(y, s, xerr=err, color=["#2b6cb0" if r["kind"] == "agent" else "#a0aec0" for r in one], capsize=3)
    ax.set_yticks(y, [r["name"] for r in one], fontsize=8)
    ax.set_xlabel("Sharpe ratio, net of costs (bars: 95% block-bootstrap CI)")
    ax.set_title(f"Risk-adjusted performance, {part} split")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / f"sharpe_{part}.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (n, vals) in enumerate(sweep.items()):
        ax.plot(COSTS, vals, marker="o", label=n, lw=2.0 if n in agents else 1.1, ls="-" if n in agents else "--")
    ax.set_xlabel("Trading cost, bps per unit of traded weight")
    ax.set_ylabel("Sharpe ratio")
    ax.set_title(f"Sensitivity to trading costs, {part} split")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / f"cost_sweep_{part}.png", dpi=160)
    plt.close(fig)

    for n in agents:  # what the agent actually holds
        r = results[n]
        idx = np.arange(len(r.weights)) * max(1, round(len(r.dates) / len(r.weights)))
        dates = r.dates[np.minimum(idx, len(r.dates) - 1)]
        order = np.argsort(-r.weights[:, :-1].mean(0))[:9]
        rest = 1 - r.weights[:, order].sum(1) - r.weights[:, -1]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.stackplot(dates, *(r.weights[:, j] for j in order), rest, r.weights[:, -1],
                     labels=[market.assets[j] for j in order] + ["other", "CASH"],
                     colors=list(plt.cm.tab20(np.linspace(0, 1, 20))[:10]) + ["#111111"])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Portfolio weight")
        ax.set_title(f"Allocation over time: {n}, {part} split")
        ax.legend(fontsize=7, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.1))
        fig.tight_layout()
        fig.savefig(fig_dir / f"weights_{re.sub(r'[^a-z0-9]+', '_', n.lower()).strip('_')}_{part}.png", dpi=160)
        plt.close(fig)


def training_curves(groups: dict[str, list[Path]], fig_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (g, paths) in enumerate(groups.items()):
        for j, p in enumerate(paths):
            f = RUNS / p.parent.name / "metrics.jsonl"
            if f.exists() and f.stat().st_size:
                df = pd.read_json(f, lines=True)
                ax.plot(df["iter"], df["val_sharpe"], color=plt.cm.tab10(i % 10), alpha=0.7, label=g if j == 0 else None)
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Validation Sharpe (net)")
    ax.set_title("Validation Sharpe during training (one line per seed)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="val", choices=["val", "test", "train"])
    ap.add_argument("--universe", default="ind30")
    ap.add_argument("--groups", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cost-bps", type=float, default=10.0)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    if args.part == "test":
        raise SystemExit("The test split is evaluated once, by: python -m src.eval.reproduce")
    groups = find_groups(args.universe, args.groups)
    out = Path(args.out) if args.out else RUNS / f"compare_{args.part}"
    evaluate(args.part, args.universe, groups, out, cost_bps=args.cost_bps, n_boot=args.n_boot)
    if groups:
        training_curves(groups, out / "figures" / "training_curves.png")


if __name__ == "__main__":
    main()
