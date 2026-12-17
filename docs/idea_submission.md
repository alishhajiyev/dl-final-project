# Idea submission (revised topic) — Team 10

**Project:** SectorPilot, a deep reinforcement learning co-pilot for weekly sector allocation
**Track:** 3, Industry product
**Members:** Hajiyev, Alish · Huseynova, Tahmina · Ismayilzade, Nihat · Samedzade, Elshan

This replaces our earlier submission (electricity-load forecasting). We ask for approval of the change of topic.

## Problem and who cares

Small asset managers, pension and treasury desks rebalance a diversified equity portfolio on a schedule. The decision that matters is how much to hold in each sector and in cash, and how much to trade given costs. Classical tools either ignore return dynamics (equal weight, minimum variance) or are unstable because they plug noisy mean estimates into an optimiser (Markowitz). We build a tool that learns the allocation rule end to end with reinforcement learning, net of trading costs and with an explicit risk penalty, and reports honestly whether it beats the simple rules that practitioners already use.

**User:** a portfolio analyst who needs, once a week, target weights, the trades to get there, and the expected cost, plus a backtest to judge the rule.

## Dataset

Kenneth R. French Data Library, daily value-weighted **30 Industry Portfolios** with the daily risk-free rate (Fama/French factors file). 15,918 trading days, 1963-07-01 to 2026-09-30, 30 assets plus cash, about 478,000 asset-day returns. Free public download, copyright Fama and French, cited in the paper; raw files are not redistributed in our repository. It exceeds the time-series floor (10k timesteps). The 10- and 49-industry files from the same library serve as second and third universes for a zero-shot transfer study.

We chose it over vendor price data because the licence is clear, the history covers many market regimes, and there is no survivorship bias. Limitation: industry portfolios are indices, not single tradable instruments; sector ETFs are the practical counterpart.

**Split, fixed now:** train 1963-07..1999-12 (9,192 days), validation 2000-01..2009-12 (2,515 days), test 2010-01..2026-09 (4,211 days). The test split is evaluated once.

## Model and baselines

- **Environment (ours):** a batched, differentiable portfolio simulator in PyTorch. Every 5 trading days the agent sets long-only weights over 30 sectors and cash; it pays 10 bps per unit of traded weight; reward is the excess log return minus a variance penalty.
- **Policy network (trained from scratch):** a shared per-asset encoder over 60 days of returns in 5-day patches, cross-asset attention over the assets and a cash token, and a shared scoring head with softmax output. The design is independent of the number and order of assets. Three encoders are compared fairly: MLP, GRU, Transformer.
- **Two learning algorithms on the same network and reward:** PPO (model-free, with a market control variate), and a direct policy gradient that back-propagates through the simulator, which is possible because prices do not depend on the agent.
- **Baselines (same backtester and costs):** equal weight, buy and hold, inverse volatility, 12-1 momentum, minimum variance, mean-variance, volatility-managed equal weight.
- **Ablations:** cross-asset attention on/off; training with and without trading costs; risk penalty on/off; trading-cost sweep at test time; transfer to 10 and 49 industries.

## How success is measured

Net-of-cost Sharpe ratio on the test split, with Sortino, maximum drawdown, Calmar, turnover and average cash share; mean ± std over 5 seeds; 95% block-bootstrap confidence intervals for the Sharpe ratio and for its paired difference to equal weight; breakdown by sub-period (2020, 2022). Product quality: recommendation latency, model size and memory on CPU, and a live demo from a Docker container. A result where the agent does not beat equal weight will be reported as such, with analysis.

## Compute plan (one 20 GB slice)

| Item | Estimate |
|---|---|
| Model size | 0.05 to 0.3 M parameters per agent (fp32; mixed precision is not needed at this size) |
| Batch | 128 parallel one-year episodes (direct gradient), 512 (PPO); 30 assets x 12 patch tokens each |
| Peak GPU memory | below 4 GB expected; measured and logged per run |
| Training time | direct gradient: under 30 min per seed; PPO: about 1 h per seed (to be confirmed by the first run) |
| Total | 6 configurations x 5 seeds + 3 ablations x 5 seeds, planned 25 to 35 GPU hours, well inside the team budget |
| Resumability | every run checkpoints at each validation step and resumes with `--resume` |

Prototype status: the full pipeline already runs on a laptop CPU with 14 passing unit tests.

## Split of work

| Member | Module |
|---|---|
| Alish | M1 Data, environment, baselines |
| Tahmina | M2 RL agents and training, GPU queue |
| Elshan | M3 Experiments and evaluation, reproducibility |
| Nihat | M4 Product, deployment, paper assembly |
