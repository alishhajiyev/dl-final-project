# SectorPilot: a deep reinforcement learning co-pilot for sector allocation

Team 10 · DLE-AI-202 Deep Learning, Cohort II 2026 · Track 3 (Industry product)

SectorPilot recommends, once a week, how to split a long-only portfolio across US industry sectors
and cash. The allocation policy is a neural network (shared per-asset patch-Transformer + cross-asset
attention) trained by reinforcement learning in a simulated market with trading costs and a risk
penalty. We train it with two gradient estimators, model-free **PPO** and a **direct policy gradient**
through the differentiable simulator, compare three encoders (MLP, GRU, Transformer), and evaluate
everything against seven classical baselines on 16 years of held-out data, net of costs.
A FastAPI + Gradio app serves the recommendation, a backtest, and a zero-shot recommendation for a
user's own assets from a CSV file.

> Research prototype trained on historical data. Not investment advice.

## Layout

```
team10-sectorpilot/
|-- README.md, requirements.txt, Makefile, Dockerfile, pyproject.toml
|-- configs/            # one YAML per experiment; app.yaml (demo), final.yaml (test run)
|-- src/
|   |-- config.py       # paths, fixed split, default hyper-parameters
|   |-- data/           # M1: download + parse (prepare.py), causal features (market.py)
|   |-- env/            # M1: vectorised differentiable portfolio environment
|   |-- baselines/      # M1: 1/N, buy-and-hold, inverse vol, momentum, min-variance, mean-variance, vol-managed
|   |-- models/         # M2: policy network (MLP / GRU / Transformer encoders)
|   |-- algos/          # M2: PPO, direct policy gradient
|   |-- train.py        # M2: training loop, validation, checkpoints, resume
|   |-- eval/           # M3: backtester, metrics, bootstrap, comparison, reproduce
|   `-- app/            # M4: service logic, FastAPI + Gradio, benchmark
|-- slurm/              # sbatch scripts (one per GPU job)
|-- runs/               # tracked runs: config.yaml, metrics.jsonl, final_metrics.json per run
|-- checkpoints/        # released weights (best.pt per run, a few hundred kB each)
|-- tests/              # unit tests on a synthetic market
|-- report/             # IEEE paper        presentation/   # slides
`-- contribution_report.pdf
```

## 1. Environment

```bash
# Academy server (JupyterLab terminal)
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# laptop, CPU only
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
```

## 2. Data

| Dataset | Source | Size | Terms |
|---|---|---|---|
| 30 Industry Portfolios, daily, value-weighted (headline) | Kenneth R. French Data Library, https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html | 15,918 trading days x 30 assets, 1963-07-01 to 2026-09-30 | free download; (c) E. F. Fama and K. R. French, cited in the paper; raw files are not redistributed in this repository |
| 10 and 49 Industry Portfolios, daily (transfer study) | same | 15,918 x 10 and 14,006 x 49 | same |
| Fama/French factors, daily (risk-free rate, market return) | same | 15,918 days | same |

```bash
python -m src.data.prepare        # ~12 MB download, writes data/processed/*.parquet and splits.json
```

Fixed chronological split (set before any training, `src/config.py`):
train 1963-07-01..1999-12-31 (9,192 days), validation 2000-01-01..2009-12-31 (2,515 days),
test 2010-01-01..2026-09-30 (4,211 days). All choices are made on validation; the test split is read
by exactly one command (section 5). The library is revised monthly, so `data/raw/MANIFEST.json`
records the sha256 of each download and `reproduce` prints a warning when the downloaded files differ from the vintage used in the paper.

## 3. Training (GPU through Slurm)

```bash
python -m src.train --config configs/smoke_overfit.yaml          # sanity check: the agent overfits five years
python -m src.train --config configs/dpg_tf.yaml --seed 0 --resume
python -m src.train --config configs/dpg_tf.yaml --seed 0 --name dpg_tf_nocost --set env.cost_bps=0
```

Run names are `<name>_s<seed>`. Each run writes `runs/<run>/` (tracked) and
`checkpoints/<run>/{best,last}.pt`; the best checkpoint is chosen by validation Sharpe ratio net of
10 bps costs. `slurm/README.md` lists the job queue; `scripts/bootstrap_server.sh` sets the server up.

## 4. Validation comparison

```bash
python -m src.eval.evaluate --part val                 # -> runs/compare_val/{results_val.md, figures/}
python -m src.eval.evaluate --part val --universe ind49 --groups dpg_tf --out runs/transfer_ind49_val
```

For each agent the table gives mean ± std over seeds and the seed ensemble; every row has a
block-bootstrap 95% confidence interval for the Sharpe ratio and for its difference to 1/N. The
command also writes the sub-period breakdown, the trading-cost sweep and all figures.

## 5. Reproduce the headline result (one command)

```bash
python -m src.eval.reproduce        # or: make reproduce
```

From a clean checkout this downloads the data, loads the released checkpoints named in
`configs/final.yaml`, evaluates baselines and agents on the **test** split and rebuilds `runs/final/`
(about 5 minutes on a laptop CPU, no GPU).

## 6. Demo (Track 3)

```bash
uvicorn src.app.main:app --port 8000           # UI: http://localhost:8000/ui   API docs: /docs
docker build -t sectorpilot . && docker run --rm -p 8000:8000 sectorpilot
python -m src.app.bench                        # latency / size / memory -> runs/deploy_note.json
```

`configs/app.yaml` names the agent group that is served (its seeds are averaged).
Endpoints: `GET /health`, `POST /recommend {date?, holdings?}`, `POST /backtest {start, end, cost_bps?, strategies?}`,
`POST /recommend_csv {csv}` for a user's own assets (`docs/demo_returns.csv` is an example).

## Status (16 Dec 2026)

All 45 runs were trained on the Academy GPU (one 20 GB MIG slice): 2 algorithms x 3 encoders and 3 ablations,
5 seeds each (`runs/`). The headline configuration `dpg_tf` was selected on validation by the rule fixed in
advance (highest seed-averaged validation Sharpe). The test split was evaluated once with
`python -m src.eval.reproduce` (`runs/final/`). On test, the `dpg_tf` ensemble reaches a Sharpe ratio of 0.40
against 0.65 for 1/N (difference -0.26, 95% CI -0.74..+0.20); see the paper for the discussion.

## 7. Tests and CI

`python -m pytest -q tests` (synthetic market; no download, no GPU) and `ruff check src tests`.
Both run on every push through `.github/workflows/ci.yml`.

## 8. Paper and slides

`report/report.tex` is the IEEE paper; its figures are in `report/figures/`.
`python scripts/build_slides.py` rebuilds `presentation/presentation.pdf` and the architecture diagram
from the tracked results.
