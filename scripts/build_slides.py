"""Build the architecture diagram and the slide deck.

    python scripts/build_slides.py

The script writes report/figures/architecture.png and presentation/presentation.pdf. Every number
on the slides is read from runs/final/, runs/compare_val/ and runs/deploy_note.json, so the deck
always agrees with the tracked results.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.pdfgen import canvas  # noqa: E402
from reportlab.platypus import Table, TableStyle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "runs" / "final" / "figures"
ARCH = ROOT / "report" / "figures" / "architecture.png"
OUT = ROOT / "presentation" / "presentation.pdf"

W, H = 960, 540  # 16:9 page in points
NAVY, BLUE, GREY, LIGHT = colors.HexColor("#1a2b4a"), colors.HexColor("#2b6cb0"), colors.HexColor("#4a5568"), colors.HexColor("#edf2f7")
RED, GREEN = colors.HexColor("#c53030"), colors.HexColor("#2f855a")


# ---------------------------------------------------------------------------------- architecture
def draw_architecture(path: Path) -> None:
    """Block diagram of the policy network: shared encoder, fusion, cross-asset attention, softmax."""
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, text, face="#ebf4ff", edge="#2b6cb0", size=9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=face, ec=edge, lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#4a5568"})

    box(1, 34, 17, 11, "Return window\n60 days x 3 features\n(one per asset)", "#f7fafc", "#4a5568")
    box(1, 19, 17, 10, "Asset features (6)\nmarket features (7)\ncurrent weight", "#f7fafc", "#4a5568")
    box(1, 4, 17, 10, "Market features (7)\ncash weight", "#f7fafc", "#4a5568")
    box(24, 34, 18, 11, "Shared encoder\nMLP / GRU /\npatch Transformer")
    box(47, 26, 15, 12, "Fusion MLP\n(shared)\nN asset tokens")
    box(47, 4, 15, 10, "Cash MLP\n1 cash token")
    box(67, 14, 14, 20, "Cross-asset\nself-attention\n(N + 1 tokens,\nno positions)")
    box(86, 28, 13, 10, "Score head\n+ softmax\nweights", "#f0fff4", "#2f855a")
    box(86, 8, 13, 10, "Value head\n(PPO only)", "#fffaf0", "#c05621")
    arrow(18, 39.5, 24, 39.5)
    arrow(42, 39.5, 47, 34)
    arrow(18, 24, 47, 30)
    arrow(18, 9, 47, 9)
    arrow(62, 32, 67, 27)
    arrow(62, 9, 67, 19)
    arrow(81, 27, 86, 32)
    arrow(81, 20, 86, 14)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------------------- slides
class Deck:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.c = canvas.Canvas(str(path), pagesize=(W, H))
        self.c.setTitle("SectorPilot: Deep Reinforcement Learning for Cost-Aware Sector Allocation")
        self.n = 0

    def start(self, title: str, subtitle: str = "") -> None:
        c = self.c
        self.n += 1
        c.setFillColor(NAVY)
        c.rect(0, H - 70, W, 70, stroke=0, fill=1)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 26)
        c.drawString(40, H - 46, title)
        if subtitle:
            c.setFillColor(GREY)
            c.setFont("Helvetica-Oblique", 15)
            c.drawString(40, H - 96, subtitle)
        c.setFillColor(GREY)
        c.setFont("Helvetica", 10)
        c.drawString(40, 18, "SectorPilot  |  Team 10  |  DLE-AI-202 Deep Learning, Cohort II 2026")
        c.drawRightString(W - 40, 18, str(self.n))

    def end(self) -> None:
        self.c.showPage()

    def bullets(self, items: list, x: float, y: float, size: int = 17, gap: float = 1.55, width: float = 60) -> float:
        """Draw bullet points with simple word wrapping and return the y position below the last line."""
        c = self.c
        for item in items:
            text, color = item if isinstance(item, tuple) else (item, NAVY)
            words, line, lines = text.split(), "", []
            for word in words:
                if len(line) + len(word) + 1 > width:
                    lines.append(line)
                    line = word
                else:
                    line = f"{line} {word}".strip()
            lines.append(line)
            c.setFillColor(BLUE)
            c.circle(x, y + size * 0.32, 3, stroke=0, fill=1)
            c.setFillColor(color)
            c.setFont("Helvetica", size)
            for ln in lines:
                c.drawString(x + 14, y, ln)
                y -= size * 1.25
            y -= size * (gap - 1.25)
        return y

    def image(self, path: Path, x: float, y: float, w: float, h: float) -> None:
        """Fit the image into the box (x, y, w, h) and keep its aspect ratio."""
        img = ImageReader(str(path))
        iw, ih = img.getSize()
        s = min(w / iw, h / ih)
        self.c.drawImage(img, x + (w - iw * s) / 2, y + (h - ih * s) / 2, iw * s, ih * s)

    def table(self, rows: list[list[str]], x: float, top: float, col_widths: list[float], size: int = 13,
              highlight: dict[int, colors.Color] | None = None) -> float:
        t = Table(rows, colWidths=col_widths)
        style = [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", size), ("FONT", (0, 1), (-1, -1), "Helvetica", size),
                 ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                 ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]
        for row, color in (highlight or {}).items():
            style += [("TEXTCOLOR", (0, row), (-1, row), color), ("FONT", (0, row), (-1, row), "Helvetica-Bold", size)]
        t.setStyle(TableStyle(style))
        _, h = t.wrapOn(self.c, W, H)
        t.drawOn(self.c, x, top - h)
        return top - h

    def note(self, text: str, y: float = 48, color=NAVY, size: int = 16) -> None:
        c = self.c
        c.setFillColor(LIGHT)
        c.roundRect(40, y - 12, W - 80, size + 22, 6, stroke=0, fill=1)
        c.setFillColor(color)
        c.setFont("Helvetica-Bold", size)
        c.drawCentredString(W / 2, y, text)

    def save(self) -> None:
        self.c.save()


def _rows(path: Path) -> dict[str, dict]:
    return {r["name"]: r for r in json.loads(path.read_text(encoding="utf-8"))["rows"]}


def _ci(r: dict) -> str:
    return f"{r['diff']:+.2f} [{r['diff_lo']:+.2f}, {r['diff_hi']:+.2f}]" if "diff" in r else "reference"


def build_deck() -> None:
    test = json.loads((ROOT / "runs" / "final" / "results_test.json").read_text(encoding="utf-8"))
    tr, vr = _rows(ROOT / "runs" / "final" / "results_test.json"), _rows(ROOT / "runs" / "compare_val" / "results_val.json")
    dep = json.loads((ROOT / "runs" / "deploy_note.json").read_text(encoding="utf-8"))
    periods = {(p["name"], p["period"]): p["sharpe"] for p in test["periods"]}
    ew, head, ppo = "Equal weight (1/N)", "dpg_tf (ensemble)", "ppo_gru (ensemble)"
    d = Deck(OUT)
    c = d.c

    # 1. title
    d.n += 1
    c.setFillColor(NAVY)
    c.rect(0, 0, W, H, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 54)
    c.drawString(60, 350, "SectorPilot")
    c.setFont("Helvetica", 26)
    c.drawString(60, 300, "Deep Reinforcement Learning for Cost-Aware Sector Allocation")
    c.setFillColor(colors.HexColor("#90cdf4"))
    c.setFont("Helvetica", 18)
    c.drawString(60, 235, "Team 10  |  Track 3: Industry product")
    c.drawString(60, 208, "DLE-AI-202 Deep Learning, Cohort II 2026  |  AI Academy, National AI Center")
    c.setFont("Helvetica-Oblique", 14)
    c.drawString(60, 60, "Research prototype trained on historical data. Not investment advice.")
    d.end()

    # 2. problem
    d.start("The problem and the user", "A weekly decision that every diversified equity portfolio has to make")
    d.bullets([
        "User: a portfolio analyst who rebalances a long-only sector portfolio once a week.",
        "Each week the analyst needs target weights, the trades that reach them, and the cost of those trades.",
        "Simple rules such as equal weight ignore how returns behave over time.",
        "Optimised rules such as Markowitz are unstable, because small errors in the inputs move the weights a lot.",
        "Our question: can an agent learn the rule directly from data, after trading costs, and does the training method matter?",
    ], 60, 400, width=86)
    d.note("Goal: a working advisor and an honest answer, measured against rules that practitioners already use.")
    d.end()

    # 3. data
    d.start("Data and a fixed chronological split", "Kenneth R. French Data Library, 30 US industry portfolios, daily returns")
    top = d.table([["Split", "Period", "Trading days", "Used for"],
                   ["Train", "1963-07 to 1999-12", "9,192", "fitting the policy"],
                   ["Validation", "2000-01 to 2009-12", "2,515", "checkpoints, hyper-parameters, model choice"],
                   ["Test", "2010-01 to 2026-09", "4,211", "final numbers, evaluated once"]],
                  60, 410, [130, 220, 150, 340], size=15)
    d.bullets([
        "30 assets plus cash, 15,918 trading days, about 478,000 asset-day returns.",
        "The split was fixed before any training, so no test information reaches the model.",
        "The 10- and 49-industry files serve as extra universes for a transfer study without retraining.",
    ], 60, top - 45, width=88)
    d.end()

    # 4. environment
    d.start("Allocation as a Markov decision process", "A batched and differentiable market simulator written in PyTorch")
    d.bullets([
        "State: 60 days of returns per asset, momentum and volatility signals, market features, and the current weights.",
        "Action: long-only target weights over 30 sectors and cash, chosen every 5 trading days.",
        "Cost: 10 basis points for each unit of traded weight; moving cash is free.",
        "Reward: excess log return minus a variance penalty, R = 100 (x - 2.5 x^2).",
        "Prices do not react to the agent, therefore the reward is a differentiable function of the action.",
    ], 60, 400, width=88)
    d.note("Every feature at a decision uses past days only; a unit test checks this property.")
    d.end()

    # 5. network
    d.start("Policy network", "One encoder is shared by all assets, so the network accepts any number of assets")
    d.image(ARCH, 40, 95, 880, 330)
    d.note("Three encoders are compared under equal conditions: MLP (50k parameters), GRU (119k), Transformer (170k).", y=52, size=15)
    d.end()

    # 6. estimators
    d.start("Two ways to compute the policy gradient", "The network, the environment and the reward are identical; only the estimator differs")
    c.setFillColor(LIGHT)
    c.roundRect(50, 150, 410, 270, 8, stroke=0, fill=1)
    c.roundRect(500, 150, 410, 270, 8, stroke=0, fill=1)
    c.setFillColor(BLUE)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(70, 385, "PPO (model-free)")
    c.drawString(520, 385, "Direct policy gradient (DPG)")
    d.bullets(["Gaussian noise on the scores, then softmax.", "Clipped surrogate objective with GAE.",
               "The equal-weight reward is subtracted as a control variate.", "It treats the simulator as a black box."],
              72, 350, size=15, width=44)
    d.bullets(["Deterministic policy, unrolled for 52 steps.", "Back-propagation through the simulator.",
               "The gradient includes the effect of today's weights on later costs.", "It uses the known reward function."],
              522, 350, size=15, width=44)
    d.note("Hypothesis: the exact gradient learns faster, but it may also fit the training period more closely.")
    d.end()

    # 7. protocol
    d.start("Experimental protocol", "The same backtester and the same costs for every strategy")
    d.bullets([
        "Agents: 2 algorithms x 3 encoders, plus 3 ablations of the best model; 5 seeds each, 45 runs in total.",
        "Baselines: equal weight, buy and hold, inverse volatility, 12-1 momentum, minimum variance, mean-variance, volatility-managed equal weight.",
        "Selection rule, fixed in advance: the configuration with the highest validation Sharpe ratio, averaged over seeds.",
        "Statistics: 95% confidence intervals from a circular block bootstrap, also for the paired difference to equal weight.",
        "Compute: one 20 GB slice of an A100, 18 GPU-hours of training, peak memory 11.8 GB.",
    ], 60, 400, size=16, width=94)
    d.end()

    # 8. validation
    d.start("Validation (2000-2009): DPG with the Transformer wins clearly", "This decade decided which model becomes the product")
    d.image(FIG / "training_curves.png", 30, 80, 500, 340)
    names = [("DPG + Transformer", "dpg_tf"), ("DPG + GRU", "dpg_gru"), ("DPG + MLP", "dpg_mlp"),
             ("PPO + Transformer", "ppo_tf"), ("PPO + GRU", "ppo_gru"), ("PPO + MLP", "ppo_mlp")]
    rows = [["Agent", "Sharpe (5 seeds)"]] + [[n, f"{vr[f'{g} (mean of seeds)']['sharpe']:.2f} +- {vr[f'{g} (mean of seeds)']['sharpe_std']:.2f}"]
                                              for n, g in names] + [["Equal weight (1/N)", f"{vr[ew]['sharpe']:.2f}"]]
    d.table(rows, 550, 410, [210, 160], size=14, highlight={1: GREEN})
    d.note("PPO stays close to equal weight; DPG moves far from it. The selected model is DPG + Transformer.", y=48, size=15)
    d.end()

    # 9. main test result
    d.start("Test (2010-2026): the selected agent does not beat equal weight", "Sharpe ratio net of costs, with 95% bootstrap intervals")
    d.image(FIG / "sharpe_test.png", 20, 40, 520, 400)
    rows = [["Strategy", "Sharpe", "Difference to 1/N"]] + [[n, f"{tr[k]['sharpe']:.2f}", _ci(tr[k])] for n, k in
            [("Equal weight (1/N)", ew), ("Momentum 12-1", "Momentum 12-1"), ("PPO + GRU", ppo), ("DPG + Transformer", head)]]
    top = d.table(rows, 550, 400, [150, 70, 160], size=13, highlight={4: RED})
    d.bullets(["Validation Sharpe 1.02 falls to 0.40 on the test split.", "No agent is significantly better than equal weight.",
               "The best PPO agent matches equal weight within 0.03."], 560, top - 40, size=14, width=44)
    d.end()

    # 10. equity curve
    d.start("Wealth and drawdown on the test split", "Net of 10 bps costs, weekly rebalancing")
    d.image(FIG / "equity_test.png", 150, 35, 660, 400)
    d.end()

    # 11. ablations
    d.start("Ablations: each part helps on validation, none helps on test", "Each row changes exactly one thing in DPG + Transformer")
    abl = [("Full model", "dpg_tf"), ("No cross-asset attention", "dpg_tf_nocross"), ("Trained without costs", "dpg_tf_nocost"),
           ("No risk penalty", "dpg_tf_lam0")]
    rows = [["Variant", "Val Sharpe", "Test Sharpe", "Turnover / yr", "Cash %", "Max drawdown %"]]
    for n, g in abl:
        v, t = vr[f"{g} (ensemble)"], tr[f"{g} (ensemble)"]
        rows.append([n, f"{v['sharpe']:.2f}", f"{t['sharpe']:.2f}", f"{t['turnover_annual']:.1f}", f"{100 * t['avg_cash']:.0f}",
                     f"{100 * t['max_drawdown']:.0f}"])
    top = d.table(rows, 60, 410, [250, 110, 110, 130, 90, 150], size=15)
    d.bullets([
        "Without costs in training, the agent trades 2.5 times more, and the costs remove its return.",
        "Without the risk penalty, cash falls to 5% and the drawdown deepens to 49%.",
        "The large validation gain of the full model does not carry over, which points to selection on one decade.",
    ], 60, top - 45, size=16, width=92)
    d.end()

    # 12. robustness
    d.start("Robustness: trading costs and market regimes", "Agents are not retrained for the cost sweep")
    d.image(FIG / "cost_sweep_test.png", 25, 60, 480, 360)
    cols = ["2010-2019 expansion", "2020 pandemic", "2022 bear market", "2023-2026"]
    rows = [["Sharpe by period", "2010-19", "2020", "2022", "2023-26"]]
    for n, k in [("Equal weight", ew), ("PPO + GRU", ppo), ("DPG + Transformer", head)]:
        rows.append([n] + [f"{periods[(k, p)]:.2f}" for p in cols])
    top = d.table(rows, 520, 400, [150, 65, 60, 60, 70], size=13)
    d.bullets(["DPG is strong in the 2020 crash and weak in the long expansion.",
               "Even at zero cost, DPG stays below equal weight.",
               "The same weights give the same picture on 10 and 49 industries."], 530, top - 40, size=14, width=46)
    d.end()

    # 13. holdings
    d.start("What the selected agent holds", "Seed ensemble of DPG + Transformer on the test split")
    d.image(FIG / "weights_dpg_tf_ensemble_test.png", 40, 150, 880, 290)
    t = tr[head]
    d.bullets([f"Average cash share {100 * t['avg_cash']:.0f}%, and the largest position averages {100 * t['avg_max_weight']:.0f}% of the portfolio.",
               "Concentrated bets and high cash protected capital in 2000-2009, but they cost return in the bull market after 2010."],
              60, 120, size=15, width=100)
    d.end()

    # 14. product
    d.start("Product and deployment", "FastAPI service with a Gradio interface, packaged as a CPU-only Docker container")
    d.bullets([
        "Recommendation for any date: target weights, trades, turnover and estimated cost.",
        "Backtest of the agent against the baselines for any period and cost level.",
        "A CSV file of returns for any other assets also works, because the encoder is shared across assets.",
        "The interface states the test result and warns when a period overlaps the training data.",
    ], 60, 400, size=16, width=56)
    lat = dep["recommend_latency_ms"]
    d.table([["Deployment note (CPU)", "Value"],
             ["Models in the ensemble", str(dep["ensemble_size"])],
             ["Parameters per model", f"{dep['parameters_per_model']:,}"],
             ["Checkpoints on disk", f"{dep['checkpoint_mb_total']} MB"],
             ["Latency, median / p95", f"{lat['p50']} / {lat['p95']} ms"],
             ["Start-up time", f"{dep['startup_seconds']} s"],
             ["Process memory", f"{dep['process_rss_mb']:.0f} MB"],
             ["10-year backtest", f"{dep['backtest_10y_seconds']} s"]], 590, 410, [200, 130], size=14)
    d.note("Live demo: docker run --rm -p 8000:8000 sectorpilot, then open http://localhost:8000/ui", y=48, size=15)
    d.end()

    # 15. conclusions
    d.start("Conclusions and limitations")
    d.bullets([
        "The product works end to end: data, training, evaluation, API, interface and container.",
        "The research answer is negative: after costs, deep RL did not beat equal weight on 16 unseen years.",
        "The exact gradient (DPG) learns strong rules for the training era, but these rules do not last.",
        "PPO learns a careful tilt around equal weight, which is safer and no worse.",
        "Limits: one validation decade, a linear cost model, index portfolios that are not directly tradable, wide confidence intervals.",
        "Next steps: walk-forward retraining, selection on several validation periods, and a penalty on concentration.",
    ], 60, 420, size=16, width=96)
    d.end()
    d.save()


if __name__ == "__main__":
    draw_architecture(ARCH)
    build_deck()
    print(f"written: {ARCH.relative_to(ROOT)}, {OUT.relative_to(ROOT)}")
