"""Verdict-anchored mutation features for FACTors.

For a new claim i, among its top-K admissible earlier neighbours (no threshold), take the most
similar claim that was checked as FALSE (anchor f) and the most similar claim checked as TRUE
(anchor t). The mutation operators of the edges f -> i and t -> i describe how the new claim
differs from the nearest debunked and from the nearest confirmed version.

Outputs PROC/factors_anchor.parquet with
  * soft claim-matching features (baseline, no threshold): cm_sim1, cm_wvote (softmax-weighted verdict
    of the top-K), cm_sim_false, cm_sim_true, cm_sim_gap;
  * verdict-anchored SMD: af_<op>, at_<op> (14 operators each), and their differences ad_<op>.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from common import CACHE, PROC
from features import OPS, Glove, mutation_vector, version_state


def main():
    c = pd.read_parquet(PROC / "factors_claims.parquet")
    E = np.load(CACHE / "factors_emb.npy")
    z = np.load(CACHE / "factors_neighbours.npz")
    idx, sim = z["idx"], z["sim"]
    y = c["label"].to_numpy()
    n = len(c)
    glove, vader = Glove(), SentimentIntensityAnalyzer()
    texts = c["text"].tolist()
    cache: dict[int, dict] = {}

    def st(i):
        if i not in cache:
            cache[i] = version_state(texts[i], glove, vader)
        return cache[i]

    def uvec(toks):
        ids = [glove.index[t] for t in toks if t in glove.index]
        return glove.vecs[ids].mean(0) if ids else np.zeros(glove.vecs.shape[1], dtype=np.float32)

    rows = []
    t0 = time.time()
    for i in range(n):
        f = {}
        ok = idx[i] >= 0
        h, s = idx[i][ok], sim[i][ok]
        if len(h):
            w = np.exp((s - s.max()) / 0.05)
            f["cm_sim1"] = float(s[0])
            f["cm_wvote"] = float((w * y[h]).sum() / w.sum())
            fa = h[y[h] == 1]
            ta = h[y[h] == 0]
            f["cm_sim_false"] = float(s[y[h] == 1][0]) if len(fa) else 0.0
            f["cm_sim_true"] = float(s[y[h] == 0][0]) if len(ta) else 0.0
        else:
            fa = ta = np.array([], dtype=int)
            f.update(cm_sim1=0.0, cm_wvote=0.5, cm_sim_false=0.0, cm_sim_true=0.0)
        f["cm_sim_gap"] = f["cm_sim_false"] - f["cm_sim_true"]
        mf = mutation_vector(st(int(fa[0])), st(i), E[fa[0]], E[i], glove) if len(fa) else np.zeros(len(OPS))
        mt = mutation_vector(st(int(ta[0])), st(i), E[ta[0]], E[i], glove) if len(ta) else np.zeros(len(OPS))
        # unweighted lexical operators (ablation of the norm-based weighting)
        for pre, a in (("uf", fa), ("ut", ta)):
            if len(a):
                P, Cst = st(int(a[0])), st(i)
                tp, tc = P["toks"], Cst["toks"]
                f[f"{pre}_LEX_ADD"] = len(tc - tp) / max(len(tc), 1)
                f[f"{pre}_LEX_DEL"] = len(tp - tc) / max(len(tp), 1)
                f[f"{pre}_WL1"] = float(np.abs(uvec(tp) - uvec(tc)).mean())
            else:
                f[f"{pre}_LEX_ADD"] = f[f"{pre}_LEX_DEL"] = f[f"{pre}_WL1"] = 0.0
        for j, op in enumerate(OPS):
            f[f"af_{op}"] = float(mf[j])
            f[f"at_{op}"] = float(mt[j])
            f[f"ad_{op}"] = float(mf[j] - mt[j])
        rows.append(f)
        if i % 20000 == 0:
            print(f"  {i}/{n} ({time.time() - t0:.0f}s)", flush=True)
    F = pd.DataFrame(rows)
    F.to_parquet(PROC / "factors_anchor.parquet", index=False)
    print("done", F.shape)


if __name__ == "__main__":
    main()
