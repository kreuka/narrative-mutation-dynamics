"""Ablations on FACTors (temporal split). Tabular (stacked XGBoost) variants of the proposed SMD and
dynamics subsets of TMAN. Usage: python factors_ablation.py tau75 2023-01-01 [notman]"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import PROC, RESULTS, set_seed
from experiments import metrics
from factors_experiments import anchor_cols, cols, load, paired_boot, tfidf_score, train_tman, xgb_model
from features import OPS

LEXW = ["LEX_ADD", "LEX_DEL", "WL1"]           # operators that use the norm-based token weights
SEMANTIC = ["SEM", "WL1"]                      # untyped "how far" operators
TYPED = [o for o in OPS if o not in SEMANTIC]  # typed "what changed" operators


def main(tau_tag="tau75", split="2023-01-01", run_tman=True):
    set_seed()
    c, F, E, z = load(tau_tag)
    A = pd.read_parquet(PROC / "factors_anchor.parquet")
    CM, AF = anchor_cols(A)
    y = c["label"].to_numpy()
    t = c["time"]
    tr = np.where(t < pd.Timestamp(split, tz="UTC"))[0]
    te = np.where(t >= pd.Timestamp(split, tz="UTC"))[0]
    hist = F["hist_has"].to_numpy()[te] > 0
    Ec = tfidf_score(c["text"].tolist(), y, tr, f"split{split[:4]}")  # strongest content baseline
    Xcm = np.hstack([A[CM].to_numpy(np.float32), F[cols(["knn"])].to_numpy(np.float32)])
    rows, P = [], {}

    def anc(ops, prefixes=("af", "at", "ad")):
        return A[[f"{p}_{o}" for p in prefixes for o in ops]].to_numpy(np.float32)

    def unweighted():
        """anchored operators with the weighted lexical operators replaced by unweighted ones"""
        X = A[[f"{p}_{o}" for p in ("af", "at", "ad") for o in OPS if o not in LEXW]].to_numpy(np.float32)
        U = A[[f"{p}_{o}" for p in ("uf", "ut") for o in LEXW]].to_numpy(np.float32)
        return np.hstack([X, U, U[:, :3] - U[:, 3:]])

    def lin(groups):
        return F[cols(groups)].to_numpy(np.float32)

    def run(name, *blocks):
        X = np.hstack([Ec, Xcm, *blocks])
        t0 = time.time()
        m = xgb_model(y[tr])
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        P[name] = p
        for subset, mask in (("all", np.ones(len(te), bool)), ("with history", hist)):
            rows.append({"variant": name, "subset": subset, **metrics(y[te][mask], p[mask]),
                         "seconds": time.time() - t0})
        print(f"  {name}: AUC={roc_auc_score(y[te], p):.4f}  hist AUC={roc_auc_score(y[te][hist], p[hist]):.4f}",
              flush=True)
        return m

    LG = ["mut", "kin", "rec", "path"]
    BASE = "content + claim matching (base)"
    run(BASE)
    run("base + anchored mutations", anc(OPS))
    run("base + lineage dynamics", lin(LG))
    m_full = run("full SMD", anc(OPS), lin(LG))
    run("base + anchored: false anchor only", anc(OPS, ("af",)))
    run("base + anchored: true anchor only", anc(OPS, ("at",)))
    run("base + anchored: semantic distance only (SEM, WL1)", anc(SEMANTIC))
    run("base + anchored: typed operators only", anc(TYPED))
    run("base + anchored: unweighted lexical operators", unweighted())
    run("base + anchored: without lexical operators", anc([o for o in OPS if o not in LEXW]))
    for g in LG:
        run(f"base + anchored + {g}", anc(OPS), lin([g]))
    names = ["content"] + CM + cols(["knn"]) + [f"{p}_{o}" for p in ("af", "at", "ad") for o in OPS] + cols(LG)
    imp = pd.Series(m_full.feature_importances_, index=names).sort_values(ascending=False)
    imp.to_csv(RESULTS / f"factors_importance_{tau_tag}_{split[:4]}.csv")
    print(imp.head(20).round(4).to_string())
    sig = {f"{k} vs base": paired_boot(y[te], P[k], P[BASE]) for k in P if k != BASE}
    sig["weighted vs unweighted lexical"] = paired_boot(y[te], P["base + anchored mutations"],
                                                        P["base + anchored: unweighted lexical operators"])
    sig["typed+semantic vs semantic-only"] = paired_boot(y[te], P["base + anchored mutations"],
                                                         P["base + anchored: semantic distance only (SEM, WL1)"])
    (RESULTS / f"factors_ablation_sig_{tau_tag}_{split[:4]}.json").write_text(json.dumps(sig, indent=1))
    pd.DataFrame(rows).to_csv(RESULTS / f"factors_ablation_{tau_tag}_{split[:4]}.csv", index=False)
    if run_tman:
        va = tr[int(0.9 * len(tr)):]
        tr_fit = tr[: int(0.9 * len(tr))]
        S = np.hstack([Ec, Xcm, anc(OPS)])
        for name, dset, SS in (("TMAN without mutation operators in the sequence", "no_ops", S),
                               ("TMAN without drift kinematics in the sequence", "no_kin", S),
                               ("TMAN without anchored mutations", "full", np.hstack([Ec, Xcm]))):
            t0 = time.time()
            p, _ = train_tman(E, z, y, tr_fit, va, te, dyn_set=dset, S=SS)
            for subset, mask in (("all", np.ones(len(te), bool)), ("with history", hist)):
                rows.append({"variant": name, "subset": subset, **metrics(y[te][mask], p[mask]),
                             "seconds": time.time() - t0})
            print(f"  {name}: AUC={roc_auc_score(y[te], p):.4f}", flush=True)
            pd.DataFrame(rows).to_csv(RESULTS / f"factors_ablation_{tau_tag}_{split[:4]}.csv", index=False)
    out = pd.DataFrame(rows)
    print(out[["variant", "subset", "auc", "f1_macro", "acc"]].round(4).to_string(index=False))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "tau75", a[1] if len(a) > 1 else "2023-01-01", not (len(a) > 2 and a[2] == "notman"))
