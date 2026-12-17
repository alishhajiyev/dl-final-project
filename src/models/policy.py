"""Actor-critic policy network for portfolio allocation.

One encoder with shared weights reads every asset's return window (so the network works for any
number of assets and is equivariant to their order), an optional attention layer lets assets and
the cash token look at each other, and a shared head scores every token. Softmax of the scores is
the portfolio. Three interchangeable sequence encoders: MLP, GRU, Transformer.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.data.market import F_GLOB, F_SEQ, F_STATIC


class SeqEncoder(nn.Module):
    """(M, L, F) window -> (M, d). The window is cut into non-overlapping patches of `patch` days."""

    def __init__(self, kind: str, lookback: int, patch: int, d: int, n_layers: int, n_heads: int, dropout: float):
        super().__init__()
        assert lookback % patch == 0
        self.kind, self.patch, self.n_tok = kind, patch, lookback // patch
        if kind == "mlp":
            self.net = nn.Sequential(nn.Linear(lookback * F_SEQ, 2 * d), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(2 * d, d), nn.GELU())
        elif kind == "gru":
            self.embed = nn.Linear(patch * F_SEQ, d)
            self.net = nn.GRU(d, d, num_layers=n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        elif kind == "transformer":
            self.embed = nn.Linear(patch * F_SEQ, d)
            self.pos = nn.Parameter(torch.zeros(1, self.n_tok, d))
            nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.net = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
        else:
            raise ValueError(f"unknown encoder {kind}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = x.shape[0]
        if self.kind == "mlp":
            return self.net(x.reshape(m, -1))
        tok = self.embed(x.reshape(m, self.n_tok, -1))
        if self.kind == "gru":
            return self.net(tok)[0][:, -1]
        return self.norm(self.net(tok + self.pos)).mean(1)


class PortfolioPolicy(nn.Module):
    def __init__(self, encoder: str = "transformer", d_model: int = 64, n_layers: int = 2, n_heads: int = 4,
                 dropout: float = 0.0, cross_asset: bool = True, lookback: int = 60, patch: int = 5,
                 init_log_std: float = -1.0):
        super().__init__()
        d = d_model
        self.lookback = lookback
        self.enc = SeqEncoder(encoder, lookback, patch, d, n_layers, n_heads, dropout)
        self.fuse = nn.Sequential(nn.Linear(d + F_STATIC + F_GLOB + 1, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.cash = nn.Sequential(nn.Linear(F_GLOB + 1, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.cross = None
        if cross_asset:  # no positional encoding: tokens are an unordered set of assets (+ cash)
            self.cross = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout, activation="gelu",
                                                    batch_first=True, norm_first=True)
        self.score = nn.Linear(d, 1)
        self.value = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.log_std = nn.Parameter(torch.tensor(float(init_log_std)))  # exploration noise on the scores (PPO)
        nn.init.zeros_(self.score.weight)  # start from the uniform portfolio
        nn.init.zeros_(self.score.bias)

    def forward(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns scores (B, N+1) (softmax -> weights, cash last) and the state value (B,)."""
        seq, static, glob, w_prev = obs["seq"], obs["static"], obs["glob"], obs["w_prev"]
        b, n = seq.shape[:2]
        h = self.enc(seq.reshape(b * n, *seq.shape[2:])).reshape(b, n, -1)
        ctx = torch.cat([h, static, glob[:, None].expand(b, n, -1), w_prev[:, :n, None] * n], -1)
        tok = torch.cat([self.fuse(ctx), self.cash(torch.cat([glob, w_prev[:, n:]], -1))[:, None]], 1)
        if self.cross is not None:
            tok = self.cross(tok)
        return self.score(tok).squeeze(-1), self.value(tok.mean(1)).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Deterministic portfolio weights (B, N+1)."""
        return torch.softmax(self.forward(obs)[0], -1)


def build_policy(cfg: dict) -> PortfolioPolicy:
    return PortfolioPolicy(**cfg["model"], init_log_std=cfg["ppo"]["init_log_std"])


def load_policy(path, device: str | torch.device = "cpu") -> tuple[PortfolioPolicy, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    policy = build_policy(ck["cfg"]).to(device)
    policy.load_state_dict(ck["model"])
    return policy.eval(), ck
