"""Time-aware Mutation Attention Network (TMAN).

Input per version k: sentence embedding e_k, mutation operator vector m_k of the lineage edge
p(k)->k, local drift kinematics (D, velocity, acceleration, persistence, dispersion) and time
encoding (log-time, log-time increment). A causal GRU reads the sequence; additive attention
pools the hidden states; the pooled vector is fused with the mean content embedding.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class TMAN(nn.Module):
    def __init__(self, emb_dim: int, dyn_dim: int, hidden: int = 64, use_dyn: bool = True,
                 use_emb_seq: bool = True, dropout: float = 0.3, static_dim: int = 0) -> None:
        super().__init__()
        self.use_dyn, self.use_emb_seq = use_dyn, use_emb_seq
        in_dim = (64 if use_emb_seq else 0) + (32 if use_dyn else 0)
        self.emb_proj = nn.Sequential(nn.Linear(emb_dim, 64), nn.GELU())
        self.dyn_proj = nn.Sequential(nn.Linear(dyn_dim, 32), nn.GELU())
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.att = nn.Sequential(nn.Linear(hidden, 32), nn.Tanh(), nn.Linear(32, 1))
        self.content = nn.Sequential(nn.Linear(emb_dim, 64), nn.GELU())
        self.static_dim = static_dim
        if static_dim:
            self.static = nn.Sequential(nn.Linear(static_dim, 32), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden + 64 + (32 if static_dim else 0), 64), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(64, 1))
        self.drop = nn.Dropout(dropout)

    def forward(self, emb, dyn, mask, content=None, static=None):
        parts = []
        if self.use_emb_seq:
            parts.append(self.emb_proj(emb))
        if self.use_dyn:
            parts.append(self.dyn_proj(dyn))
        x = self.drop(torch.cat(parts, -1))
        h, _ = self.gru(x)
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(a, dim=1)
        pooled = (w.unsqueeze(-1) * h).sum(1)
        if content is None:
            content = (emb * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        fused = [pooled, self.content(content)]
        if self.static_dim:
            fused.append(self.static(static))
        return self.head(torch.cat(fused, -1)).squeeze(-1), w


def fit_predict(emb, dyn, lens, y, tr, te, k, seed=42, epochs=60, use_dyn=True, use_emb_seq=True,
                n_seeds=3):
    """Train on indices tr, predict probabilities for te. Sequences truncated to k versions.
    Dynamics features are standardised with training-fold statistics only. Averages n_seeds runs."""
    L = min(k, emb.shape[1])
    emb = torch.tensor(emb[:, :L].astype(np.float32))
    lens_k = np.minimum(lens, L)
    mask = torch.arange(L)[None, :] < torch.tensor(lens_k)[:, None]
    dyn = dyn[:, :L].copy()
    m_tr = mask[tr].numpy()
    mu = dyn[tr][m_tr].mean(0)
    sd = dyn[tr][m_tr].std(0) + 1e-6
    dyn = np.clip((dyn - mu) / sd, -6, 6) * mask.numpy()[..., None]
    dyn = torch.tensor(dyn.astype(np.float32))
    yt = torch.tensor(y.astype(np.float32))
    pos_w = torch.tensor((len(tr) - y[tr].sum()) / max(y[tr].sum(), 1), dtype=torch.float32)
    preds = np.zeros(len(te))
    for s in range(n_seeds):
        torch.manual_seed(seed + s)
        rng = np.random.default_rng(seed + s)
        model = TMAN(emb.shape[-1], dyn.shape[-1], use_dyn=use_dyn, use_emb_seq=use_emb_seq)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        tr_idx = np.array(tr)
        for _ in range(epochs):
            model.train()
            rng.shuffle(tr_idx)
            for b in range(0, len(tr_idx), 32):
                bi = tr_idx[b:b + 32]
                bl = int(lens_k[bi].max())
                logit, _ = model(emb[bi, :bl], dyn[bi, :bl], mask[bi, :bl])
                loss = lossf(logit, yt[bi])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        model.eval()
        with torch.no_grad():
            te_idx = np.array(te)
            out = np.zeros(len(te_idx))
            for b in range(0, len(te_idx), 128):
                bi = te_idx[b:b + 128]
                bl = int(lens_k[bi].max())
                logit, _ = model(emb[bi, :bl], dyn[bi, :bl], mask[bi, :bl])
                out[b:b + 128] = torch.sigmoid(logit).numpy()
            preds += out / n_seeds
    return preds
