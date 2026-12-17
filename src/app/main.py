"""SectorPilot demo: FastAPI JSON API + Gradio UI on one port.

    uvicorn src.app.main:app --port 8000        # API docs: /docs, UI: /ui

Endpoints: GET /health, POST /recommend, POST /recommend_csv, POST /backtest.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import gradio as gr  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from src.app.service import DISCLAIMER, Advisor  # noqa: E402

advisor = Advisor()
api = FastAPI(title="SectorPilot", description="Deep-RL sector allocation co-pilot. " + DISCLAIMER, version="1.0")


class RecommendIn(BaseModel):
    date: str | None = None               # decide after the close of this day; default = last day in the data
    holdings: dict[str, float] | None = None  # current weights by asset name; the remainder is cash


class CsvIn(BaseModel):
    csv: str                              # date column + one column of daily decimal returns per asset
    holdings: dict[str, float] | None = None


class BacktestIn(BaseModel):
    start: str = "2010-01-01"
    end: str = "2026-09-30"
    strategies: list[str] | None = None
    cost_bps: float | None = None


def _guard(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@api.get("/health")
def health():
    return advisor.health()


@api.post("/recommend")
def recommend(body: RecommendIn):
    return _guard(advisor.recommend, body.date, body.holdings)


@api.post("/recommend_csv")
def recommend_csv(body: CsvIn):
    return _guard(advisor.recommend_csv, body.csv, body.holdings)


@api.post("/backtest")
def backtest(body: BacktestIn):
    return _guard(advisor.backtest, body.start, body.end, body.strategies, body.cost_bps)


# ---------------------------------------------------------------------------------------------- UI
def _weights_figure(rec: dict):
    names = [k for k, v in rec["weights"].items() if v > 0.002 or abs(rec["trades"][k]) > 0.002]
    names.sort(key=lambda k: -rec["weights"][k])
    fig, ax = plt.subplots(figsize=(8, max(3.0, 0.28 * len(names) + 1)))
    y = np.arange(len(names))[::-1]
    ax.barh(y + 0.2, [100 * rec["weights"][k] for k in names], height=0.4, color="#2b6cb0", label="recommended")
    ax.barh(y - 0.2, [100 * rec["current"][k] for k in names], height=0.4, color="#cbd5e0", label="current")
    ax.set_yticks(y, names)
    ax.set_xlabel("Portfolio weight, %")
    ax.set_title(f"{rec['strategy']}: allocation after the close of {rec['as_of']}")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def _rec_outputs(rec: dict):
    table = pd.DataFrame([{"Asset": k, "Current %": round(100 * rec["current"][k], 1), "Target %": round(100 * w, 1),
                           "Trade %": round(100 * rec["trades"][k], 1),
                           "12m return %": rec["signals"].get(k, {}).get("return_12m_pct", ""),
                           "3m vol %": rec["signals"].get(k, {}).get("vol_3m_pct", "")}
                          for k, w in rec["weights"].items()]).sort_values("Target %", ascending=False)
    note = (f"**{rec['strategy']}** · decision after the close of **{rec['as_of']}** (data split: {rec['data_split']}) · "
            f"traded weight {100 * rec['turnover']:.1f}% · estimated cost {rec['cost_pct_of_portfolio']:.3f}% of the portfolio."
            f"\n\n_{DISCLAIMER}_")
    return note, _weights_figure(rec), table


def ui_recommend(date: str, start_from: str):
    try:
        date = date.strip() or None
        holdings = None
        if start_from == "Equal weight" and advisor.market.N:
            holdings = {a: 1.0 / advisor.market.N for a in advisor.market.assets}
        elif start_from == "Last week's recommendation":
            m = advisor.market
            t = (m.T if date is None else m.index_of(date, "right")) - advisor.cfg["step_days"]
            prev = advisor.recommend(str(m.dates[t - 1]))["weights"]
            g = np.append(np.prod(1 + m.R[t:t + advisor.cfg["step_days"]], 0), np.prod(1 + m.rf[t:t + advisor.cfg["step_days"]]))
            w = np.array(list(prev.values())) * g  # let last week's portfolio drift to today
            holdings = dict(zip(prev, (w / w.sum() * 0.999999).tolist()))
            holdings.pop("CASH")
        return _rec_outputs(advisor.recommend(date, holdings))
    except Exception as e:  # shown to the user instead of a stack trace
        raise gr.Error(str(e)) from e


def ui_csv(file):
    try:
        with open(file, encoding="utf-8") as f:
            return _rec_outputs(advisor.recommend_csv(f.read()))
    except Exception as e:
        raise gr.Error(str(e)) from e


def ui_backtest(start: str, end: str, cost: float, names: list[str]):
    try:
        bt = advisor.backtest(start.strip(), end.strip(), names or None, cost)
    except Exception as e:
        raise gr.Error(str(e)) from e
    dates = np.array(bt["dates"], dtype="datetime64[D]")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for name, s in bt["strategies"].items():
        wealth = np.array(s["wealth"])
        kw = {"lw": 2.2} if name.startswith("SectorPilot") else {"lw": 1.2, "ls": "--"}
        a1.plot(dates, wealth, label=name, **kw)
        a2.plot(dates, 100 * (wealth / np.maximum.accumulate(wealth) - 1), **kw)
    a1.set_ylabel("Wealth (start = 1)")
    a1.set_yscale("log")
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3)
    a2.set_ylabel("Drawdown %")
    a2.grid(alpha=0.3)
    fig.tight_layout()
    table = pd.DataFrame([{"Strategy": n, "Return %/yr": round(100 * s["metrics"]["ann_return"], 1),
                           "Vol %": round(100 * s["metrics"]["ann_vol"], 1), "Sharpe": round(s["metrics"]["sharpe"], 2),
                           "Max drawdown %": round(100 * s["metrics"]["max_drawdown"], 1),
                           "Turnover/yr": round(s["metrics"]["turnover_annual"], 1),
                           "Avg cash %": round(100 * s["metrics"]["avg_cash"], 1)} for n, s in bt["strategies"].items()])
    note = f"{bt['start']} to {bt['end']}, cost {bt['cost_bps']:g} bps per unit of traded weight, weekly rebalancing."
    if bt["in_sample_warning"]:
        note += (" **Warning: this period overlaps data the agent was trained or selected on "
                 "(before 2010); only 2010 onwards is out of sample.**")
    return note + f"\n\n_{DISCLAIMER}_", fig, table


HOW_TO_READ_ALLOCATION = """
**How to read this**
- **Blue bars** = the weight the agent recommends for each sector; **grey bars** = what you hold now.
- **Cash** is part of the decision: a high cash weight means the agent sees more risk than opportunity.
- The **trade list** shows what to buy (+) and sell (-) to move from the current to the recommended portfolio.
- The decision uses only data up to the chosen date's close (no look-ahead).
"""

HOW_TO_READ_BACKTEST = """
**How to read the results**
- **Wealth chart:** every strategy starts at 1; a line at 1.5 means +50%. The vertical axis is logarithmic.
- **Drawdown:** how far a strategy fell below its previous peak; closer to 0 is safer.
- **Sharpe ratio:** extra return per unit of risk; higher is better (stock markets are typically 0.2-0.7).
- **Turnover/yr:** how much of the portfolio is traded per year; more trading means higher costs.
- Only **2010 onwards** is out of sample; earlier years were used for training (1963-1999) or model selection (2000-2009).
"""

ABOUT = """
### What is SectorPilot?
A deep reinforcement learning agent that decides, every week, how to split a portfolio across
30 US industry sectors and cash, after trading costs. It never sells short and never borrows.

### How was it built?
- **Data:** daily returns of US industry portfolios, 1963-2026, from the Kenneth R. French Data Library.
- **Training:** 1963-1999. **Model selection:** 2000-2009. **Final test:** 2010-2026, evaluated once.
- **Model:** a Transformer policy trained with a direct policy gradient; the app averages 5 independently trained seeds.

### Honest result
On the 2010-2026 test, the agent did **not** beat the simple equal-weight (1/N) portfolio
(Sharpe 0.40 vs 0.65; the 95% confidence interval of the difference includes zero).
It tends to hold a lot of cash and to make concentrated sector bets, which helped in 2000-2009 and in 2020,
but cost return in the long bull market after 2010.

### Limitations
Industry portfolios are not directly tradable, the cost model is simple (10 bps per unit traded),
and past performance does not guarantee future results.
"""

PERIODS = {
    "Test 2010-2026": ("2010-01-01", None),
    "Validation 2000-2009": ("2000-01-01", "2009-12-31"),
    "COVID crash 2020": ("2020-01-01", "2020-12-31"),
    "Bear market 2022": ("2022-01-01", "2022-12-31"),
}


def build_ui() -> gr.Blocks:
    h = advisor.health()
    model = (f"ensemble of {len(h['ensemble'])} agents" if h["model_loaded"]
             else "NOT LOADED (baseline fallback)")
    theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate",
                           font=["ui-sans-serif", "system-ui", "sans-serif"],
                           font_mono=["ui-monospace", "monospace"])  # no web fonts: works offline
    css = ".sp-small {font-size: 0.85em; opacity: 0.75}"
    with gr.Blocks(title="SectorPilot", theme=theme, css=css) as ui:
        gr.Markdown("# 📈 SectorPilot\n"
                    "**Your weekly sector-allocation co-pilot**, trained with deep reinforcement learning.")
        gr.Markdown(f"**Universe:** {len(h['assets'])} US industry sectors + cash &nbsp;·&nbsp; "
                    f"**Data:** {h['data_first']} to {h['data_last']} &nbsp;·&nbsp; **Model:** {model}")

        with gr.Tab("1 · This week's allocation"):
            gr.Markdown("Get the agent's recommended portfolio for one week, and the trades needed to reach it.")
            with gr.Row():
                date = gr.Textbox(label="Decision date", value="", placeholder="YYYY-MM-DD, e.g. 2020-03-20",
                                  info="Leave empty for the latest week in the data.")
                start_from = gr.Radio(["Last week's recommendation", "All cash", "Equal weight"],
                                      value="Last week's recommendation", label="What do you hold now?",
                                      info="Used to compute the list of trades.")
            btn = gr.Button("Get recommendation", variant="primary", size="lg")
            note, plot, table = gr.Markdown(), gr.Plot(label="Recommended vs current weights"), gr.Dataframe(label="Trades")
            with gr.Accordion("How to read this", open=False):
                gr.Markdown(HOW_TO_READ_ALLOCATION)
            btn.click(ui_recommend, [date, start_from], [note, plot, table])

        with gr.Tab("2 · Backtest"):
            gr.Markdown("See how strategies would have performed in the past, after trading costs.")
            bt0, bt1 = advisor.cfg.get("backtest_default") or ["2010-01-01", h["data_last"]]
            with gr.Row():
                start = gr.Textbox(label="Start", value=str(bt0), placeholder="YYYY-MM-DD")
                end = gr.Textbox(label="End", value=str(bt1), placeholder="YYYY-MM-DD")
                cost = gr.Slider(0, 50, value=advisor.cfg["cost_bps"], step=1, label="Trading cost (bps)",
                                 info="1 bps = 0.01% per unit traded. Default 10 bps.")
            with gr.Row():
                for label, (p0, p1) in PERIODS.items():
                    gr.Button(label, size="sm").click(lambda a=p0, b=p1: (a, b or str(h["data_last"])), None, [start, end])
            names = gr.CheckboxGroup(list(advisor.strategies), label="Strategies to compare",
                                     value=list(advisor.strategies)[:1] + ["Equal weight (1/N)", "Vol-managed 1/N"])
            btn2 = gr.Button("Run backtest", variant="primary", size="lg")
            note2, plot2, table2 = gr.Markdown(), gr.Plot(label="Wealth and drawdown"), gr.Dataframe(label="Results")
            with gr.Accordion("How to read the results", open=False):
                gr.Markdown(HOW_TO_READ_BACKTEST)
            btn2.click(ui_backtest, [start, end, cost, names], [note2, plot2, table2])

        with gr.Tab("3 · Your own assets (CSV)"):
            gr.Markdown("Apply the same agent, **without retraining**, to any set of assets you upload.")
            with gr.Accordion("CSV format", open=False):
                gr.Markdown("- First column: **date** (YYYY-MM-DD)\n"
                            "- Then **one column per asset** with daily returns as decimals (0.01 = 1%)\n"
                            "- At least **253 rows** (one year of trading days)\n"
                            "- Optional column **`RF`** = daily cash return")
            file = gr.File(label="Upload CSV file", type="filepath", file_types=[".csv"])
            example = Path(__file__).resolve().parents[2] / "docs" / "demo_returns.csv"
            if example.exists():
                gr.Examples(examples=[[str(example)]], inputs=[file], label="Or try the example (6 synthetic assets)")
            btn3 = gr.Button("Get recommendation", variant="primary", size="lg")
            note3, plot3, table3 = gr.Markdown(), gr.Plot(label="Recommended weights"), gr.Dataframe(label="Trades")
            btn3.click(ui_csv, [file], [note3, plot3, table3])

        with gr.Tab("About"):
            gr.Markdown(ABOUT)

        gr.Markdown(f"⚠️ {DISCLAIMER}", elem_classes="sp-small")
    return ui


app = gr.mount_gradio_app(api, build_ui(), path="/ui")
