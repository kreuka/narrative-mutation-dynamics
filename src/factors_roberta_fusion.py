"""Evaluate the Colab RoBERTa baseline (colab/factors_roberta.csv: row, p_oof) and its fusion with claim matching,
SMD and TMAN, with exactly the same feature sets as factors_experiments.main (RoBERTa logit replaces the TF-IDF score).
Training-period probabilities are 3-fold out-of-fold, test probabilities come from a model fitted on the whole
training period, so stacking is not optimistic.
Usage: python factors_roberta_fusion.py [tau75] [--no-tman]"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import ROOT, RESULTS, PROC, set_seed
from experiments import metrics
from factors_experiments import anchor_cols, boot_ci, cols, load, paired_boot, train_tman, xgb_model

tag = next((a for a in sys.argv[1:] if not a.startswith("--")), "tau75")
run_tman = "--no-tman" not in sys.argv
set_seed()
c, F, E, z = load(tag)
A = pd.read_parquet(PROC / "factors_anchor.parquet")
CM, AF = anchor_cols(A)
y = c["label"].to_numpy()
r = pd.read_csv(ROOT / "colab" / "factors_roberta.csv").sort_values("row")
assert len(r) == len(c) and (r["row"].to_numpy() == np.arange(len(c))).all()
p = np.clip(r["p_oof"].to_numpy(), 1e-5, 1 - 1e-5)
Er = np.log(p / (1 - p))[:, None].astype(np.float32)
t = c["time"]
tr = np.where(t < pd.Timestamp("2023-01-01", tz="UTC"))[0]
te = np.where(t >= pd.Timestamp("2023-01-01", tz="UTC"))[0]
va = tr[int(0.9 * len(tr)):]
tr_fit = tr[: int(0.9 * len(tr))]
hist = F["hist_has"].to_numpy()[te] > 0
print("RoBERTa train OOF AUC", round(roc_auc_score(y[tr], p[tr]), 4), " test AUC", round(roc_auc_score(y[te], p[te]), 4), flush=True)

Xcm = np.hstack([A[CM].to_numpy(np.float32), F[cols(["knn"])].to_numpy(np.float32)])
Xa = A[AF].to_numpy(np.float32)
Xl = F[cols(["mut", "kin", "rec", "path"])].to_numpy(np.float32)
preds, timing = {"RoBERTa (fine-tuned)": p[te]}, {"RoBERTa (fine-tuned)": 0.0}
for name, X in (("RoBERTa + claim matching + XGB", np.hstack([Er, Xcm])),
                ("RoBERTa + claim matching + SMD + XGB", np.hstack([Er, Xcm, Xa, Xl]))):
    t0 = time.time()
    m = xgb_model(y[tr]); m.fit(X[tr], y[tr]); preds[name] = m.predict_proba(X[te])[:, 1]
    timing[name] = time.time() - t0
    print(f"  {name}: AUC={roc_auc_score(y[te], preds[name]):.4f}", flush=True)
if run_tman:
    for name, dset, S in (("GRU-Attention + RoBERTa + claim matching (no SMD)", "no_smd", np.hstack([Er, Xcm])),
                          ("TMAN + RoBERTa", "full", np.hstack([Er, Xcm, Xa]))):
        t0 = time.time()
        pp, log = train_tman(E, z, y, tr_fit, va, te, dyn_set=dset, S=S)
        preds[name] = pp; timing[name] = time.time() - t0
        print(f"  {name}: AUC={roc_auc_score(y[te], pp):.4f} ({timing[name]:.0f}s)", flush=True)

rows = []
for name, pp in preds.items():
    for subset, mask in (("all", np.ones(len(te), bool)), ("with history", hist)):
        rows.append({"model": name, "subset": subset, "n": int(mask.sum()), **metrics(y[te][mask], pp[mask]),
                     "seconds": timing[name], **boot_ci(y[te], pp, None if subset == "all" else mask, n=500)})
res = pd.DataFrame(rows)
res.to_csv(RESULTS / f"factors_roberta_{tag}_2023.csv", index=False)
np.savez_compressed(RESULTS / f"factors_roberta_preds_{tag}_2023.npz", te=te, y=y[te], **preds)

main = np.load(RESULTS / f"factors_preds_{tag}_2023.npz")
assert (main["te"] == te).all()
P = dict(preds); P.update({k: main[k] for k in main.files if k not in ("te", "y")})
pairs = [("RoBERTa + claim matching + SMD + XGB", "RoBERTa + claim matching + XGB"),
         ("RoBERTa + claim matching + SMD + XGB", "RoBERTa (fine-tuned)"),
         ("RoBERTa + claim matching + XGB", "RoBERTa (fine-tuned)"),
         ("RoBERTa (fine-tuned)", "TF-IDF + LR"),
         ("TMAN (proposed)", "RoBERTa (fine-tuned)"),
         ("TMAN + RoBERTa", "GRU-Attention + RoBERTa + claim matching (no SMD)"),
         ("TMAN + RoBERTa", "RoBERTa + claim matching + SMD + XGB"),
         ("TMAN + RoBERTa", "TMAN (proposed)"),
         ("TMAN + RoBERTa", "RoBERTa (fine-tuned)")]
sig = {}
for a, b in pairs:
    if a in P and b in P:
        for subset, mask in (("all", None), ("with history", hist)):
            sig[f"{a} vs {b} [{subset}]"] = s = paired_boot(y[te], P[a], P[b], mask)
            print(f"{a} vs {b} [{subset}]: dAUC={s['auc']['delta']:+.4f} {tuple(round(x, 4) for x in s['auc']['ci'])} "
                  f"p={s['auc']['p']:.3f} | dF1={s['f1_macro']['delta']:+.4f} p={s['f1_macro']['p']:.3f}", flush=True)
(RESULTS / f"factors_roberta_sig_{tag}_2023.json").write_text(json.dumps(sig, indent=1))
print(res[res.subset == "all"][["model", "auc", "f1_macro", "acc"]].round(4).to_string(index=False))
