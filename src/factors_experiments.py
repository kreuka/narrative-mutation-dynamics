"""FACTors experiments: detection of recurring (mutated) disinformation narratives.

Temporal protocol: train on fact-checked claims published before SPLIT, test on claims published
on/after SPLIT. Features of a claim use only claims fact-checked at least one day earlier.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from xgboost import XGBClassifier

import baselines as B
from common import CACHE, PROC, RESULTS, SEED, set_seed
from experiments import metrics
from features import Glove
from tman import TMAN

FEATURE_GROUPS = {
    "knn": ["hist_has", "hist_n_log", "hist_max_sim", "knn_label_wmean", "knn_label_nearest"],
    "mut": None,  # mut_* columns
    "kin": ["kin_D_root", "kin_age_log", "kin_velocity", "kin_D_max", "kin_persist", "kin_accel", "lin_depth"],
    "rec": ["rec_30d", "rec_180d", "rec_365d", "rec_accel", "rec_gap_log"],
    "path": ["path_false_share", "path_flips", "path_root_label", "type_entropy", "type_faithful_share",
             "path_mut_SEM_mean"],
}


def load(tau_tag: str):
    c = pd.read_parquet(PROC / "factors_claims.parquet")
    F = pd.read_parquet(PROC / f"factors_smd_{tau_tag}.parquet")
    FEATURE_GROUPS["mut"] = [x for x in F.columns if x.startswith("mut_")]
    E = np.load(CACHE / "factors_emb.npy")
    z = np.load(PROC / f"factors_seq_{tau_tag}.npz")
    return c, F, E, z


def pca_emb(E, fit_idx, k=64):
    """PCA of the sentence embeddings fitted on training rows only (input of tree models)."""
    from sklearn.decomposition import PCA
    return PCA(n_components=k, random_state=SEED).fit(E[fit_idx]).transform(E).astype(np.float32)


def content_score(E, y, fit_idx, tag, n_folds=5):
    """Content score of every claim from a logistic regression on the full sentence embedding.
    Rows in fit_idx get 5-fold cross-fitted (out-of-fold) scores; all other rows get the score of a
    model trained on the whole fit_idx. Returned as a logit column (input of the stacked models)."""
    from sklearn.model_selection import StratifiedKFold
    path = CACHE / f"factors_content_{tag}.npy"
    if path.exists():
        return np.load(path)
    p = np.zeros(len(E))
    for a, b in StratifiedKFold(n_folds, shuffle=True, random_state=SEED).split(fit_idx, y[fit_idx]):
        m = lr_model(); m.fit(E[fit_idx[a]], y[fit_idx[a]]); p[fit_idx[b]] = m.predict_proba(E[fit_idx[b]])[:, 1]
    rest = np.setdiff1d(np.arange(len(E)), fit_idx)
    m = lr_model(); m.fit(E[fit_idx], y[fit_idx]); p[rest] = m.predict_proba(E[rest])[:, 1]
    p = np.clip(p, 1e-5, 1 - 1e-5)
    out = np.log(p / (1 - p)).astype(np.float32)[:, None]
    np.save(path, out)
    return out


def tfidf_pipe():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100000, sublinear_tf=True),
                         LogisticRegression(C=2.0, max_iter=5000, class_weight="balanced"))


def tfidf_score(texts, y, fit_idx, tag, n_folds=5):
    """Cross-fitted TF-IDF + LR content score (logit), as content_score but on TF-IDF features."""
    from sklearn.model_selection import StratifiedKFold
    path = CACHE / f"factors_tfidf_{tag}.npy"
    if path.exists():
        return np.load(path)
    T = np.array(texts, dtype=object)
    p = np.zeros(len(T))
    for a, b in StratifiedKFold(n_folds, shuffle=True, random_state=SEED).split(fit_idx, y[fit_idx]):
        m = tfidf_pipe(); m.fit(T[fit_idx[a]], y[fit_idx[a]]); p[fit_idx[b]] = m.predict_proba(T[fit_idx[b]])[:, 1]
    rest = np.setdiff1d(np.arange(len(T)), fit_idx)
    m = tfidf_pipe(); m.fit(T[fit_idx], y[fit_idx]); p[rest] = m.predict_proba(T[rest])[:, 1]
    p = np.clip(p, 1e-5, 1 - 1e-5)
    out = np.log(p / (1 - p)).astype(np.float32)[:, None]
    np.save(path, out)
    return out


def cols(groups):
    out = []
    for g in groups:
        out += FEATURE_GROUPS[g]
    return out


def lr_model(C=1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))


def xgb_model(y):
    spw = (len(y) - y.sum()) / max(y.sum(), 1)
    return XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.07, subsample=0.8, colsample_bytree=0.5,
                         max_bin=128, min_child_weight=5, reg_lambda=1.0, scale_pos_weight=spw,
                         eval_metric="logloss", random_state=SEED, n_jobs=4, tree_method="hist")


# per-step dynamics columns (factors_lineage.py): 0..13 mutation operators, 14 D (drift from root),
# 15 log-time since root, 16 log-time increment, 17 verdict of the version (0.5 for the target),
# 18 is-target flag, 19 cosine similarity to the parent
DYN_SETS = {
    "full": list(range(20)),
    "no_smd": [17, 18, 19],                     # lineage + verdicts + similarity only
    "no_ops": [14, 15, 16, 17, 18, 19],         # without mutation operators
    "no_kin": list(range(14)) + [17, 18, 19],   # without drift kinematics / time
}


def train_tman(E, z, y, tr, va, te, dyn_set="full", S=None, epochs=12, n_seeds=3, bs=256):
    """TMAN over the lineage path (root -> ... -> parent -> target); content = target embedding;
    optional static vector S (claim matching and verdict-anchored mutations) fused in the head.
    Epoch selected by validation AUC (validation = latest 10% of the training period)."""
    keep = np.zeros(z["dyn"].shape[-1], dtype=bool)
    keep[DYN_SETS[dyn_set]] = True
    dyn_all = z["dyn"]
    idx_all, lens = z["idx"], z["lens"]
    mask_all = np.arange(dyn_all.shape[1])[None, :] < lens[:, None]
    mu = dyn_all[tr][mask_all[tr]].mean(0)
    sd = dyn_all[tr][mask_all[tr]].std(0) + 1e-6
    Et = torch.tensor(E)
    if S is not None:
        smu, ssd = S[tr].mean(0), S[tr].std(0) + 1e-6
        St = torch.tensor(np.clip((S - smu) / ssd, -6, 6).astype(np.float32))

    def batch(ix):
        bl = int(lens[ix].max())
        d = np.clip((dyn_all[ix, :bl] - mu) / sd, -6, 6) * mask_all[ix, :bl, None] * keep
        ii = idx_all[ix, :bl]
        emb = Et[np.maximum(ii, 0)] * torch.tensor(mask_all[ix, :bl, None], dtype=torch.float32)
        return (emb, torch.tensor(d, dtype=torch.float32), torch.tensor(mask_all[ix, :bl]), Et[ix],
                St[ix] if S is not None else None)

    def predict(model, ix):
        model.eval()
        out = np.zeros(len(ix))
        with torch.no_grad():
            for b in range(0, len(ix), 1024):
                out[b:b + 1024] = torch.sigmoid(model(*batch(ix[b:b + 1024]))[0]).numpy()
        return out

    yt = torch.tensor(y.astype(np.float32))
    pos_w = torch.tensor((len(tr) - y[tr].sum()) / max(y[tr].sum(), 1), dtype=torch.float32)
    P_te = np.zeros(len(te))
    log = []
    for s in range(n_seeds):
        torch.manual_seed(SEED + s)
        rng = np.random.default_rng(SEED + s)
        model = TMAN(E.shape[1], dyn_all.shape[-1], use_dyn=True, use_emb_seq=True,
                     static_dim=0 if S is None else S.shape[1])
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        best, best_state = -1, None
        tri = np.array(tr)
        for ep in range(epochs):
            t0 = time.time()
            model.train()
            rng.shuffle(tri)
            for b in range(0, len(tri), bs):
                bi = tri[b:b + bs]
                loss = lossf(model(*batch(bi))[0], yt[bi])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            auc = roc_auc_score(y[va], predict(model, va))
            log.append({"seed": s, "epoch": ep, "val_auc": auc, "sec": time.time() - t0})
            print(f"    seed {s} epoch {ep} val AUC {auc:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if auc > best:
                best, best_state = auc, {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        P_te += predict(model, te) / n_seeds
    return P_te, log


def _fast(y, p):
    from sklearn.metrics import accuracy_score, f1_score
    yhat = (p >= 0.5).astype(int)
    return {"auc": roc_auc_score(y, p), "f1_macro": f1_score(y, yhat, average="macro"),
            "acc": accuracy_score(y, yhat)}


def boot_ci(y, p, mask=None, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    if mask is not None:
        y, p = y[mask], p[mask]
    vals = {"auc": [], "f1_macro": [], "acc": []}
    for _ in range(n):
        ix = rng.integers(0, len(y), len(y))
        m = _fast(y[ix], p[ix])
        for k in vals:
            vals[k].append(m[k])
    return {f"{k}_ci": (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) for k, v in vals.items()}


def paired_boot(y, pa, pb, mask=None, n=1000, seed=SEED):
    """Paired bootstrap of the difference (a - b) in ROC-AUC and macro-F1; two-sided p-value."""
    rng = np.random.default_rng(seed)
    if mask is not None:
        y, pa, pb = y[mask], pa[mask], pb[mask]
    d = {"auc": [], "f1_macro": []}
    for _ in range(n):
        ix = rng.integers(0, len(y), len(y))
        ma, mb = _fast(y[ix], pa[ix]), _fast(y[ix], pb[ix])
        for k in d:
            d[k].append(ma[k] - mb[k])
    out = {}
    for k, v in d.items():
        v = np.array(v)
        out[k] = {"delta": float(v.mean()), "ci": (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))),
                  "p": float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))}
    return out


def anchor_cols(A):
    CM = [x for x in A.columns if x.startswith("cm_")]
    AF = [x for x in A.columns if x[:3] in ("af_", "at_", "ad_")]
    return CM, AF


def main(tau_tag: str = "tau75", split: str = "2023-01-01", run_tman: bool = True) -> None:
    set_seed()
    c, F, E, z = load(tau_tag)
    A = pd.read_parquet(PROC / "factors_anchor.parquet")
    CM, AF = anchor_cols(A)
    y = c["label"].to_numpy()
    t = c["time"]
    tr = np.where(t < pd.Timestamp(split, tz="UTC"))[0]
    te = np.where(t >= pd.Timestamp(split, tz="UTC"))[0]
    va = tr[int(0.9 * len(tr)):]
    tr_fit = tr[: int(0.9 * len(tr))]
    hist_te = F["hist_has"].to_numpy()[te] > 0
    print(f"train {len(tr)}  test {len(te)}  test-with-history {hist_te.mean():.3f}  pos-rate test {y[te].mean():.3f}")

    preds, timing = {}, {}
    Ec = content_score(E, y, tr, f"split{split[:4]}")  # stacked content score (cross-fitted)

    def fit_tab(name, X, model):
        t0 = time.time()
        m = model(y[tr]) if model is xgb_model else model()
        m.fit(X[tr], y[tr])
        preds[name] = m.predict_proba(X[te])[:, 1]
        timing[name] = time.time() - t0
        print(f"  {name}: AUC={roc_auc_score(y[te], preds[name]):.4f} ({timing[name]:.0f}s)", flush=True)
        return m

    # --- content-only baselines
    t0 = time.time()
    texts = c["text"].tolist()
    Et_ = tfidf_score(texts, y, tr, f"split{split[:4]}")  # cross-fitted; test rows = model trained on all tr
    preds["TF-IDF + LR"] = 1 / (1 + np.exp(-Et_[te, 0]))
    timing["TF-IDF + LR"] = time.time() - t0
    print(f"  TF-IDF: AUC={roc_auc_score(y[te], preds['TF-IDF + LR']):.4f}", flush=True)
    prior_path = CACHE / "factors_prior_feats.npy"
    if prior_path.exists():
        Xp = np.load(prior_path)
    else:
        Xp = B.prior_weighted_similarity(texts, Glove())
        np.save(prior_path, Xp)
    fit_tab("Weighted GloVe [prior] + XGB", Xp, xgb_model)
    fit_tab("SBERT + LR", E, lr_model)
    # --- claim-matching baselines (previously fact-checked claim retrieval)
    preds["Claim matching (kNN verdict)"] = A["cm_wvote"].to_numpy()[te]
    timing["Claim matching (kNN verdict)"] = 0.0
    Xcm = np.hstack([A[CM].to_numpy(np.float32), F[cols(["knn"])].to_numpy(np.float32)])
    fit_tab("SBERT + claim matching + XGB", np.hstack([Ec, Xcm]), xgb_model)
    # --- proposed SMD (verdict-anchored mutations + lineage dynamics)
    Xa = A[AF].to_numpy(np.float32)
    Xl = F[cols(["mut", "kin", "rec", "path"])].to_numpy(np.float32)
    fit_tab("SBERT + claim matching + SMD + XGB", np.hstack([Ec, Xcm, Xa, Xl]), xgb_model)
    fit_tab("TF-IDF + claim matching + XGB", np.hstack([Et_, Xcm]), xgb_model)
    fit_tab("TF-IDF + claim matching + SMD + XGB", np.hstack([Et_, Xcm, Xa, Xl]), xgb_model)
    fit_tab("Weighted GloVe [prior] + claim matching + XGB", np.hstack([Xp, Xcm]), xgb_model)
    fit_tab("Weighted GloVe [prior] + claim matching + SMD + XGB", np.hstack([Xp, Xcm, Xa, Xl]), xgb_model)
    if run_tman:
        for name, dset, S in (("GRU-Attention + claim matching (no SMD)", "no_smd", np.hstack([Et_, Xcm])),
                              ("TMAN (proposed)", "full", np.hstack([Et_, Xcm, Xa]))):
            t0 = time.time()
            p, log = train_tman(E, z, y, tr_fit, va, te, dyn_set=dset, S=S)
            preds[name] = p
            timing[name] = time.time() - t0
            pd.DataFrame(log).to_csv(RESULTS / f"factors_{tau_tag}_{split[:4]}_{dset}_trainlog.csv", index=False)
            print(f"  {name}: AUC={roc_auc_score(y[te], p):.4f} ({timing[name]:.0f}s)", flush=True)

    rows = []
    for name, p in preds.items():
        for subset, mask in (("all", None), ("with history", hist_te), ("no history", ~hist_te)):
            yy, pp = (y[te], p) if mask is None else (y[te][mask], p[mask])
            r = {"model": name, "subset": subset, "n": len(yy), **metrics(yy, pp), "seconds": timing[name]}
            r.update(boot_ci(y[te], p, mask, n=500))
            rows.append(r)
    res = pd.DataFrame(rows)
    tag = f"{tau_tag}_{split[:4]}"
    res.to_csv(RESULTS / f"factors_main_{tag}.csv", index=False)
    np.savez_compressed(RESULTS / f"factors_preds_{tag}.npz", te=te, y=y[te], **{k: v for k, v in preds.items()})
    pairs = [("SBERT + claim matching + SMD + XGB", "SBERT + claim matching + XGB"),
             ("TF-IDF + claim matching + SMD + XGB", "TF-IDF + claim matching + XGB"),
             ("TF-IDF + claim matching + SMD + XGB", "TF-IDF + LR"),
             ("Weighted GloVe [prior] + claim matching + SMD + XGB", "Weighted GloVe [prior] + claim matching + XGB"),
             ("Weighted GloVe [prior] + claim matching + SMD + XGB", "Weighted GloVe [prior] + XGB")]
    if run_tman:
        pairs += [("TMAN (proposed)", "GRU-Attention + claim matching (no SMD)"),
                  ("TMAN (proposed)", "TF-IDF + claim matching + XGB"),
                  ("TMAN (proposed)", "TF-IDF + LR")]
    sig = {}
    for a, b in pairs:
        for subset, mask in (("all", None), ("with history", hist_te)):
            sig[f"{a} vs {b} [{subset}]"] = paired_boot(y[te], preds[a], preds[b], mask)
    (RESULTS / f"factors_sig_{tag}.json").write_text(json.dumps(sig, indent=1))
    show = res[res.subset.isin(["all", "with history"])][["model", "subset", "n", "acc", "f1_macro", "auc", "logloss"]]
    print(show.round(4).to_string(index=False))
    print(json.dumps(sig, indent=1)[:4000])


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "tau75", a[1] if len(a) > 1 else "2023-01-01", not (len(a) > 2 and a[2] == "notman"))
