"""Experiment runner: baselines vs the SMD method, early detection, ablations, significance.

Protocols
  fibvid: repeated stratified 5-fold CV (5 repeats, seed 42) at narrative level;
  pheme : leave-one-event-out (9 events), metrics on pooled out-of-fold predictions.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import baselines as B
from common import CACHE, PROC, RESULTS, SEED, set_seed
from features import Glove

PREFIXES = (5, 10, 20, 40, 80, 128)


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, ds: str, parent_mode: str = "semantic", anchor_mode: str = "first",
                 protocol: str | None = None):
        self.ds = ds
        # pheme: "loeo" (cross-event) or "cv" (in-domain repeated stratified 5-fold); fibvid: "cv"
        self.protocol = protocol or ("loeo" if ds == "pheme" else "cv")
        self.v = pd.read_parquet(PROC / f"{ds}_versions.parquet")
        self.n = pd.read_parquet(PROC / f"{ds}_narratives.parquet")
        self.ids = self.n["narrative_id"].tolist()
        self.y = self.n["label"].to_numpy()
        self.E = np.load(CACHE / f"{ds}_emb.npy")
        self.tag = f"{ds}_{parent_mode}_{anchor_mode}"
        z = np.load(PROC / f"seq_{self.tag}.npz", allow_pickle=False)
        assert (z["ids"] == np.array(self.ids)).all()
        self.seq, self.emb, self.lens = z["seq"], z["emb"], z["lens"]
        self._glove = None

    @property
    def glove(self):
        if self._glove is None:
            self._glove = Glove()
        return self._glove

    def smd(self, k: int, drop_prefix: tuple[str, ...] = ()) -> tuple[np.ndarray, list[str]]:
        f = pd.read_parquet(PROC / f"smd_{self.tag}_k{k}.parquet").set_index("narrative_id").loc[self.ids]
        cols = [c for c in f.columns if not c.startswith(drop_prefix)] if drop_prefix else list(f.columns)
        return f[cols].to_numpy(np.float32), cols

    def splits(self):
        if self.protocol == "loeo":
            ev = self.n["event"].to_numpy()
            for e in sorted(set(ev)):
                yield e, np.where(ev != e)[0], np.where(ev == e)[0]
        else:
            rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
            for i, (tr, te) in enumerate(rskf.split(np.zeros(len(self.y)), self.y)):
                yield f"r{i // 5}f{i % 5}", tr, te


# ---------------------------------------------------------------- models
def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))


def xgb(y_tr):
    spw = (len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1)
    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=2, reg_lambda=1.0,
                         scale_pos_weight=spw, eval_metric="logloss", random_state=SEED, n_jobs=4)


def metrics(y, p) -> dict:
    yhat = (p >= 0.5).astype(int)
    out = {"acc": accuracy_score(y, yhat), "f1_macro": f1_score(y, yhat, average="macro"),
           "prec_fake": precision_score(y, yhat, zero_division=0), "rec_fake": recall_score(y, yhat, zero_division=0)}
    if len(set(y)) > 1:
        out["auc"] = roc_auc_score(y, p)
        out["logloss"] = log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])
    else:
        out["auc"] = out["logloss"] = np.nan
    return out


def run_cv(d: Data, name: str, fit_pred, store: dict) -> pd.DataFrame:
    """fit_pred(tr, te) -> probabilities for te. Collects per-fold metrics and OOF predictions."""
    rows, oof = [], {}
    t0 = time.time()
    for fold, tr, te in d.splits():
        p = fit_pred(tr, te)
        if d.protocol == "loeo":
            for i, pi in zip(te, p):
                oof[i] = pi
        else:
            rows.append({"model": name, "fold": fold, **metrics(d.y[te], p)})
            rep = fold.split("f")[0]
            for i, pi in zip(te, p):
                oof.setdefault(rep, {})[i] = pi
    dt = time.time() - t0
    if d.protocol == "loeo":
        P = np.array([oof[i] for i in range(len(d.y))])
        store[name] = P
        rows.append({"model": name, "fold": "pooled", **metrics(d.y, P)})
        ev = d.n["event"].to_numpy()
        for e in sorted(set(ev)):
            m = ev == e
            if len(set(d.y[m])) > 1:
                rows.append({"model": name, "fold": e, **metrics(d.y[m], P[m])})
    else:
        store[name] = {r: np.array([oof[r][i] for i in range(len(d.y))]) for r in oof}
    df = pd.DataFrame(rows)
    df["seconds"] = dt
    return df


# ---------------------------------------------------------------- feature-set factories
def make_tabular(Xfun, clf):
    def fp(tr, te):
        X = Xfun()
        m = lr() if clf is lr else clf(D_Y[tr])
        m.fit(X[tr], D_Y[tr])
        return m.predict_proba(X[te])[:, 1]
    return fp


def tfidf_fp(docs):
    def fp(tr, te):
        m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True),
                          LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced"))
        m.fit([docs[i] for i in tr], D_Y[tr])
        return m.predict_proba([docs[i] for i in te])[:, 1]
    return fp


D_Y = None  # labels of the current dataset (set in main)


def model_zoo(d: Data, k: int) -> dict:
    """All detectors compared in the main table for prefix k."""
    import tman

    docs = B.narrative_docs(d.v, d.ids, k)
    X_prior = B.prior_weighted_similarity(docs, d.glove)
    X_sbert = B.sbert_mean(d.E, d.v, d.ids, k)
    X_prop = B.propagation_stats(d.v, d.ids, k)
    X_smd, _ = d.smd(k)
    X_fuse = np.hstack([X_sbert, X_smd])
    X_prior_smd = np.hstack([X_prior, X_smd])
    dyn = d.seq.astype(np.float32)
    emb = d.emb.astype(np.float32)
    return {
        "TF-IDF + LR": tfidf_fp(docs),
        "Weighted GloVe [prior] + LR": make_tabular(lambda: X_prior, lr),
        "Weighted GloVe [prior] + XGB": make_tabular(lambda: X_prior, xgb),
        "SBERT mean + LR": make_tabular(lambda: X_sbert, lr),
        "Propagation stats + XGB": make_tabular(lambda: X_prop, xgb),
        "SMD features + XGB": make_tabular(lambda: X_smd, xgb),
        "SMD features + LR": make_tabular(lambda: X_smd, lr),
        "Weighted GloVe [prior] + SMD + XGB": make_tabular(lambda: X_prior_smd, xgb),
        "SBERT + SMD + LR": make_tabular(lambda: X_fuse, lr),
        "SBERT + SMD + XGB": make_tabular(lambda: X_fuse, xgb),
        "GRU-Attention (content only)": lambda tr, te: tman.fit_predict(emb, dyn, d.lens, D_Y, tr, te, k, use_dyn=False),
        "TMAN (proposed)": lambda tr, te: tman.fit_predict(emb, dyn, d.lens, D_Y, tr, te, k, use_dyn=True),
    }


def summarise(df: pd.DataFrame, protocol: str) -> pd.DataFrame:
    cols = ["acc", "f1_macro", "prec_fake", "rec_fake", "auc", "logloss"]
    if protocol == "loeo":
        pooled = df[df.fold == "pooled"].set_index("model")[cols + ["seconds"]]
        per_ev = df[~df.fold.isin(["pooled"])].groupby("model")[["auc", "f1_macro"]].mean()
        pooled["auc_event_mean"] = per_ev["auc"]
        pooled["f1_event_mean"] = per_ev["f1_macro"]
        return pooled
    g = df.groupby("model", sort=False)
    s = g[cols].mean().round(4).astype(str) + " ± " + g[cols].std().round(4).astype(str)
    s["seconds"] = g["seconds"].first().round(1)
    return s


def significance(df: pd.DataFrame, store: dict, d: Data, ref: str, others: list[str], metric="f1_macro") -> list[dict]:
    """FibVID: Nadeau-Bengio corrected resampled t-test + Wilcoxon on per-fold metrics.
    PHEME: paired bootstrap (2000 resamples) on pooled predictions."""
    out = []
    rng = np.random.default_rng(SEED)
    for o in others:
        if d.protocol == "loeo":
            pa, pb, y = store[ref], store[o], d.y
            diffs = []
            for _ in range(2000):
                idx = rng.integers(0, len(y), len(y))
                if len(set(y[idx])) < 2:
                    continue
                ma, mb = metrics(y[idx], pa[idx]), metrics(y[idx], pb[idx])
                diffs.append(ma[metric] - mb[metric])
            diffs = np.array(diffs)
            out.append({"ref": ref, "vs": o, "metric": metric, "delta": float(np.mean(diffs)),
                        "ci_low": float(np.quantile(diffs, 0.025)), "ci_high": float(np.quantile(diffs, 0.975)),
                        "p_boot": float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))})
        else:
            a = df[df.model == ref].sort_values("fold")[metric].to_numpy()
            b = df[df.model == o].sort_values("fold")[metric].to_numpy()
            diff = a - b
            n_tr, n_te = 0.8, 0.2
            var = diff.var(ddof=1) * (1 / len(diff) + n_te / n_tr)
            t = diff.mean() / np.sqrt(var) if var > 0 else np.inf
            p_nb = 2 * stats.t.sf(abs(t), df=len(diff) - 1)
            try:
                p_w = stats.wilcoxon(a, b).pvalue
            except ValueError:
                p_w = 1.0
            out.append({"ref": ref, "vs": o, "metric": metric, "delta": float(diff.mean()),
                        "p_corrected_t": float(p_nb), "p_wilcoxon": float(p_w)})
    return out


# ---------------------------------------------------------------- experiments
def exp_main(ds: str, k: int = 128) -> None:
    global D_Y
    set_seed()
    d = Data(ds)
    D_Y = d.y
    zoo = model_zoo(d, k)
    store, frames = {}, []
    for name, fp in zoo.items():
        t0 = time.time()
        frames.append(run_cv(d, name, fp, store))
        print(f"[{ds} k={k}] {name}: done in {time.time() - t0:.1f}s", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(RESULTS / f"main_{ds}_k{k}.csv", index=False)
    summ = summarise(df, d.protocol)
    summ.to_csv(RESULTS / f"main_{ds}_k{k}_summary.csv")
    print(summ.to_string())
    for metric in ("f1_macro", "auc"):
        sig = significance(df, store, d, "TMAN (proposed)", [m for m in zoo if m != "TMAN (proposed)"], metric)
        sig += significance(df, store, d, "SBERT + SMD + LR", ["SBERT mean + LR"], metric)
        sig += significance(df, store, d, "Weighted GloVe [prior] + SMD + XGB", ["Weighted GloVe [prior] + XGB"], metric)
        pd.DataFrame(sig).to_csv(RESULTS / f"sig_{ds}_k{k}_{metric}.csv", index=False)
    np.save(RESULTS / f"oof_{ds}_k{k}.npy", {k_: v for k_, v in store.items()}, allow_pickle=True)


def exp_early(ds: str) -> None:
    """Early detection: metrics as a function of the number of observed versions k."""
    global D_Y
    set_seed()
    d = Data(ds)
    D_Y = d.y
    rows = []
    for k in PREFIXES:
        zoo = model_zoo(d, k)
        for name in ("SBERT mean + LR", "Weighted GloVe [prior] + XGB", "SBERT + SMD + LR", "TMAN (proposed)",
                     "GRU-Attention (content only)"):
            df = run_cv(d, name, zoo[name], {})
            df["k"] = k
            rows.append(df)
            print(f"[early {ds}] k={k} {name} done", flush=True)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(RESULTS / f"early_{ds}.csv", index=False)


ABLATIONS = {
    "full SMD": (),
    "- mutation operators": ("op_",),
    "- mutation-type distribution": ("type_",),
    "- drift kinematics": ("kin_",),
    "- lineage structure": ("lin_",),
    "- temporal rhythm": ("tmp_",),
    "only mutation operators + types": ("kin_", "lin_", "tmp_"),
    "only kinematics": ("op_", "type_", "lin_", "tmp_"),
}


def exp_ablation(ds: str, k: int = 128) -> None:
    global D_Y
    set_seed()
    d = Data(ds)
    D_Y = d.y
    X_sbert = B.sbert_mean(d.E, d.v, d.ids, k)
    rows = []
    for name, drop in ABLATIONS.items():
        X, cols = d.smd(k, drop)
        for clf_name, Xf, clf in (("SMD + XGB", lambda X=X: X, xgb),
                                  ("SBERT + SMD + LR", lambda X=X: np.hstack([X_sbert, X]), lr)):
            df = run_cv(d, f"{clf_name} | {name}", make_tabular(Xf, clf), {})
            df["ablation"], df["clf"], df["n_features"] = name, clf_name, len(cols)
            rows.append(df)
        print(f"[ablation {ds}] {name} done", flush=True)
    # lineage / anchor variants (FibVID has explicit parents and fact-checked claim anchors)
    variants = [("semantic", "claim"), ("explicit", "first")] if ds == "fibvid" else [("explicit", "first")]
    for pm, am in variants:
        try:
            dv = Data(ds, pm, am)
        except FileNotFoundError:
            continue
        X, cols = dv.smd(k)
        for clf_name, Xf, clf in (("SMD + XGB", lambda X=X: X, xgb),
                                  ("SBERT + SMD + LR", lambda X=X: np.hstack([X_sbert, X]), lr)):
            df = run_cv(d, f"{clf_name} | parent={pm}, anchor={am}", make_tabular(Xf, clf), {})
            df["ablation"], df["clf"], df["n_features"] = f"parent={pm}, anchor={am}", clf_name, len(cols)
            rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(RESULTS / f"ablation_{ds}_k{k}.csv", index=False)
    print(summarise(out, d.protocol).to_string())


if __name__ == "__main__":
    exp, ds = sys.argv[1], sys.argv[2]
    {"main": exp_main, "early": exp_early, "ablation": exp_ablation}[exp](ds)
