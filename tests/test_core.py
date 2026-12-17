"""Unit tests on a synthetic market: no download and no GPU needed (pytest -q)."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.baselines.strategies import make_baselines
from src.config import load_config
from src.data.market import Market, build_features
from src.data.prepare import parse_french_csv
from src.env.portfolio_env import MarketTensors, VecPortfolioEnv, transition
from src.eval.backtest import bootstrap_sharpe, compute_metrics, max_drawdown, return_metrics, run_backtest
from src.eval.runner import policy_weight_fn
from src.models.policy import PortfolioPolicy, build_policy


def synthetic_market(T=1400, N=6, seed=0) -> Market:
    rng = np.random.default_rng(seed)
    R = rng.normal(0.0004, 0.01, (T, N))
    dates = pd.bdate_range("1990-01-01", periods=T).to_numpy().astype("datetime64[D]")
    return Market(dates, [f"A{i}" for i in range(N)], R, np.full(T, 0.0001), R.mean(1))


@pytest.fixture(scope="module")
def market():
    return synthetic_market()


def test_parse_french_csv():
    text = ("junk header\n\n  Average Value Weighted Returns -- Daily\n,Food ,Beer \n"
            "19260701,   1.00,  -99.99\n19260702,  -0.50,   2.00\n\n  Average Equal Weighted Returns -- Daily\n"
            ",Food ,Beer \n19260701,   9.00,   9.00\n")
    df = parse_french_csv(text, "Average Value Weighted")
    assert list(df.columns) == ["Food", "Beer"] and len(df) == 2
    assert df.iloc[0, 0] == pytest.approx(0.01) and np.isnan(df.iloc[0, 1])
    assert df.index[1] == pd.Timestamp("1926-07-02")


def test_features_are_causal(market):
    """Changing returns on days >= t must not change anything the agent sees at decision index t."""
    t = 900
    f1 = build_features(market.R, market.rf)
    R2 = market.R.copy()
    R2[t:] += 0.05
    f2 = build_features(R2, market.rf)
    assert np.array_equal(f1["seq"][:t], f2["seq"][:t])
    assert np.allclose(f1["static"][: t + 1], f2["static"][: t + 1])
    assert np.allclose(f1["glob"][: t + 1], f2["glob"][: t + 1])
    assert not np.allclose(f1["static"][t + 1], f2["static"][t + 1])
    assert np.isfinite(f1["static"]).all() and np.isfinite(f1["glob"]).all()


def test_env_matches_backtester(market):
    """The training environment and the evaluation backtester are the same simulator."""
    mt = MarketTensors(market, 60)
    lo, k, steps, cost = 300, 5, 40, 10.0
    rng = np.random.default_rng(1)
    targets = rng.dirichlet(np.ones(market.N + 1), steps)
    res = run_backtest(market, lo, lo + k * steps, lambda d, w: targets[(d - lo) // k], k, cost)
    w = torch.zeros(1, market.N + 1)
    w[0, -1] = 1.0
    logret = 0.0
    for s in range(steps):
        _, w, info = transition(mt, torch.tensor([lo + s * k]), w, torch.tensor(targets[s:s + 1], dtype=torch.float32),
                                k, cost / 1e4, 0.0, 1.0)
        logret += info["logret"].item()
    assert logret == pytest.approx(np.log1p(res.ret).sum(), abs=2e-4)


def test_env_shapes_and_reward(market):
    mt = MarketTensors(market, 60)
    env = VecPortfolioEnv(mt, 300, 1200, n_envs=8, horizon=10, cost_bps=10.0, risk_lambda=0.0, reward_scale=1.0)
    obs = env.reset()
    assert obs["seq"].shape == (8, market.N, 60, 3) and obs["w_prev"].sum(1).allclose(torch.ones(8))
    obs, r, done, info = env.step(env.w_prev)  # holding the current portfolio trades nothing
    assert info["turnover"].abs().max() < 1e-6 and r.shape == (8,) and not done
    cash = torch.zeros(8, market.N + 1)
    cash[:, -1] = 1.0
    _, r, _, info = env.step(cash)  # going to cash costs turnover and then earns exactly the risk-free rate
    assert torch.allclose(r, torch.log1p(-0.001 * info["turnover"]), atol=1e-5)
    assert env.w_prev[:, -1].allclose(torch.ones(8))


def test_env_step_is_differentiable(market):
    mt = MarketTensors(market, 60)
    env = VecPortfolioEnv(mt, 300, 1200, n_envs=4, horizon=5)
    env.reset()
    z = torch.zeros(4, market.N + 1, requires_grad=True)
    _, r, _, _ = env.step(torch.softmax(z, -1))
    r.sum().backward()
    assert z.grad is not None and z.grad.abs().sum() > 0


@pytest.mark.parametrize("encoder", ["mlp", "gru", "transformer"])
def test_policy_any_universe_size(encoder):
    torch.manual_seed(0)
    pol = PortfolioPolicy(encoder=encoder, d_model=32, n_layers=1).eval()
    for n in (4, 11):
        mt = MarketTensors(synthetic_market(600, n), 60)
        w0 = torch.full((3, n + 1), 1.0 / (n + 1))
        obs = mt.obs(torch.tensor([300, 400, 500]), w0)
        scores, value = pol(obs)
        assert scores.shape == (3, n + 1) and value.shape == (3,)
        assert pol.act(obs).allclose(w0, atol=1e-6)  # zero-initialised head: starts at the uniform portfolio


def test_policy_is_permutation_equivariant(market):
    torch.manual_seed(0)
    pol = PortfolioPolicy(encoder="transformer", d_model=32, n_layers=1).eval()
    torch.nn.init.normal_(pol.score.weight, std=0.5)
    mt = MarketTensors(market, 60)
    n = market.N
    w0 = torch.softmax(torch.randn(2, n + 1), -1)
    obs = mt.obs(torch.tensor([400, 700]), w0)
    perm = torch.randperm(n)
    full = torch.cat([perm, torch.tensor([n])])
    obs_p = {"seq": obs["seq"][:, perm], "static": obs["static"][:, perm], "glob": obs["glob"], "w_prev": w0[:, full]}
    assert torch.allclose(pol.act(obs)[:, full], pol.act(obs_p), atol=1e-5)


def test_baselines_valid_and_causal(market):
    lo, hi = 300, 700
    for name, fn in make_baselines(market).items():
        res = run_backtest(market, lo, hi, fn)
        assert np.allclose(res.weights.sum(1), 1.0) and (res.weights >= -1e-9).all(), name
        assert np.isfinite(res.ret).all(), name
    m2 = synthetic_market()
    m2.R[500:] += 0.03  # the future changes; decisions before day 500 must not
    for (name, f1), f2 in zip(make_baselines(market).items(), make_baselines(m2).values()):
        a, b = run_backtest(market, lo, 500, f1), run_backtest(m2, lo, 500, f2)
        assert np.allclose(a.weights, b.weights), name


def test_costs_reduce_returns(market):
    fn = make_baselines(market)["Momentum 12-1"]
    free, paid = run_backtest(market, 300, 900, fn, cost_bps=0.0), run_backtest(market, 300, 900, fn, cost_bps=50.0)
    assert np.prod(1 + paid.ret) < np.prod(1 + free.ret)
    assert compute_metrics(paid)["turnover_annual"] == pytest.approx(compute_metrics(free)["turnover_annual"])


def test_metrics():
    ret = np.array([0.10, -0.50, 0.20])
    assert max_drawdown(ret) == pytest.approx(-0.5)
    r = np.tile([0.01, -0.005], 126)
    m = return_metrics(r, np.zeros_like(r))
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    assert m["ann_return"] == pytest.approx(np.prod(1 + r) - 1)
    b = bootstrap_sharpe(r, r * 0.5, n_boot=200)
    assert b["sharpe_lo"] <= m["sharpe"] <= b["sharpe_hi"] and abs(b["diff"]) < 1e-9


@pytest.mark.parametrize("algo", ["ppo", "dpg"])
def test_training_iteration_runs(market, algo):
    from src.algos.dpg import dpg_iteration
    from src.algos.ppo import ppo_iteration
    torch.manual_seed(0)
    cfg = load_config(None, ["model.encoder=mlp", "model.d_model=16", "model.cross_asset=false", "ppo.minibatch=32"])
    mt = MarketTensors(market, 60)
    env = VecPortfolioEnv(mt, 300, 1200, n_envs=8, horizon=6)
    pol = build_policy(cfg)
    before = [p.clone() for p in pol.parameters()]
    opt = torch.optim.Adam(pol.parameters(), lr=1e-3)
    out = (ppo_iteration if algo == "ppo" else dpg_iteration)(pol, opt, env, cfg)
    assert np.isfinite(out["train_reward"])
    assert any(not torch.equal(a, b) for a, b in zip(before, pol.parameters()))
    res = run_backtest(market, 1200, 1300, policy_weight_fn(pol.eval(), mt))
    assert np.allclose(res.weights.sum(1), 1.0, atol=1e-5)
