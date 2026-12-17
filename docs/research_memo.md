# Research memo — Team 10, SectorPilot

**Question.** Can a deep reinforcement learning agent allocate a long-only sector portfolio better than simple rules once trading costs are paid, and does it matter how the policy is trained?

## Existing approaches

1. **Direct reinforcement and differentiable trading objectives.** Moody and Saffell (2001) optimise a trading rule by gradient ascent on a risk-adjusted return, without a value function. Jiang, Xu and Liang (2017) scale the idea to deep networks for portfolios with their "ensemble of identical independent evaluators" and a portfolio-vector memory that makes the agent aware of transaction costs. Zhang, Zohren and Roberts (2020) train networks to output weights by maximising the Sharpe ratio directly. *Left open:* evidence is mostly on short cryptocurrency or ETF samples of a few years, with one seed and no confidence intervals; comparisons to strong classical baselines after costs are thin.

2. **Model-free deep RL for trading.** FinRL (Liu et al., 2020) packages PPO, A2C, DDPG and SAC (Schulman et al., 2017 for PPO) around gym-style market environments and popularised the approach. *Left open:* these methods treat the market as a black box although, for a price taker, the reward is a known differentiable function of the action. Whether the extra variance of model-free estimators costs performance on the same network and reward is rarely tested head to head.

3. **Classical allocation and the 1/N puzzle.** DeMiguel, Garlappi and Uppal (2009) show that none of 14 optimised portfolio rules consistently beats equal weighting out of sample, because estimation error dominates. Moreira and Muir (2017) show that scaling exposure by recent volatility raises risk-adjusted returns, and Moskowitz and Grinblatt (1999) document industry momentum. *Left open:* these are fixed hand-made rules; they give the bar a learned policy has to clear and the signals it could rediscover.

4. **Sequence models for financial series.** Patch-based Transformers (Nie et al., 2023) are now a standard encoder for long numerical series; their value against a GRU or MLP for allocation, rather than forecasting, is unclear.

5. **Statistics of backtests.** Sharpe ratios estimated on a decade of data have wide sampling error (Ledoit and Wolf, 2008), and selecting among many trials inflates them (Bailey and López de Prado, 2014). Most RL trading papers ignore both.

## Where our project fits

We build one environment, one network and one reward, and vary only what the literature leaves untested:

- **Gradient estimator:** PPO against direct policy gradient through a differentiable simulator, same network and reward.
- **Encoder:** MLP, GRU and patch-Transformer, each with shared weights across assets, so the model applies to any universe.
- **Honest evaluation:** 36 years of training data, a 10-year validation period for every choice, a 16-year test period touched once, 5 seeds, block-bootstrap confidence intervals, seven classical baselines under the same costs, sub-period and cost-sensitivity analysis, and zero-shot transfer to other industry universes.

The product contribution is a working advisor (API, UI, container) built on the selected agent. The research contribution is a controlled answer, positive or negative, to whether deep RL adds value over 1/N and volatility management on long-history sector data.

## References

- D. H. Bailey and M. López de Prado, "The deflated Sharpe ratio," *J. Portfolio Management*, 40(5), 2014.
- V. DeMiguel, L. Garlappi, R. Uppal, "Optimal versus naive diversification: how inefficient is the 1/N portfolio strategy?" *Review of Financial Studies*, 22(5), 2009.
- Z. Jiang, D. Xu, J. Liang, "A deep reinforcement learning framework for the financial portfolio management problem," arXiv:1706.10059, 2017.
- O. Ledoit and M. Wolf, "Robust performance hypothesis testing with the Sharpe ratio," *J. Empirical Finance*, 15(5), 2008.
- X.-Y. Liu et al., "FinRL: a deep reinforcement learning library for automated stock trading in quantitative finance," arXiv:2011.09607, 2020.
- J. Moody and M. Saffell, "Learning to trade via direct reinforcement," *IEEE Trans. Neural Networks*, 12(4), 2001.
- A. Moreira and T. Muir, "Volatility-managed portfolios," *Journal of Finance*, 72(4), 2017.
- T. J. Moskowitz and M. Grinblatt, "Do industries explain momentum?" *Journal of Finance*, 54(4), 1999.
- Y. Nie et al., "A time series is worth 64 words: long-term forecasting with Transformers," ICLR, 2023.
- J. Schulman et al., "Proximal policy optimization algorithms," arXiv:1707.06347, 2017.
- Z. Zhang, S. Zohren, S. Roberts, "Deep learning for portfolio optimization," *J. Financial Data Science*, 2(4), 2020.
