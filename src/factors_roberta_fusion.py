"""Evaluate the Colab RoBERTa baseline and its fusion with claim matching / SMD (stacking on
cross-fitted training-period probabilities). Needs colab/factors_roberta.csv.
Usage: python factors_roberta_fusion.py tau65"""
import json
import sys

import numpy as np
import pandas as pd

from common import ROOT, RESULTS, set_seed
from experiments import metrics
from factors_experiments import boot_ci, cols, load, paired_boot, xgb_model

tag = sys.argv[1] if len(sys.argv) > 1 else "tau65"
set_seed()
c, F, E, z = load(tag)
y = c["label"].to_numpy()
r = pd.read_csv(ROOT / "colab" / "factors_roberta.csv").sort_values("row")
p = np.clip(r["p_oof"].to_numpy(), 1e-5, 1 - 1e-5)
logit = np.log(p / (1 - p))[:, None]
t = c["time"]
tr = np.where(t < pd.Timestamp("2023-01-01", tz="UTC"))[0]
te = np.where(t >= pd.Timestamp("2023-01-01", tz="UTC"))[0]
hist = F["hist_has"].to_numpy()[te] > 0
preds = {"RoBERTa (fine-tuned)": p[te]}
for name, groups in (("RoBERTa + claim matching + XGB", ["knn"]),
                     ("RoBERTa + claim matching + SMD + XGB", ["knn", "mut", "kin", "rec", "path"])):
    X = np.hstack([logit, F[cols(groups)].to_numpy(np.float32)])
    m = xgb_model(y[tr]); m.fit(X[tr], y[tr]); preds[name] = m.predict_proba(X[te])[:, 1]
rows = []
for name, pp in preds.items():
    for subset, mask in (("all", np.ones(len(te), bool)), ("with history", hist)):
        rows.append({"model": name, "subset": subset, "n": int(mask.sum()), **metrics(y[te][mask], pp[mask]),
                     **boot_ci(y[te], pp, None if subset == "all" else mask, n=500)})
res = pd.DataFrame(rows)
res.to_csv(RESULTS / f"factors_roberta_{tag}.csv", index=False)
sig = {s: paired_boot(y[te], preds["RoBERTa + claim matching + SMD + XGB"], preds["RoBERTa + claim matching + XGB"],
                      None if s == "all" else hist) for s in ("all", "with history")}
(RESULTS / f"factors_roberta_sig_{tag}.json").write_text(json.dumps(sig, indent=1))
print(res[["model", "subset", "auc", "f1_macro", "acc"]].round(4).to_string(index=False))
print(json.dumps(sig, indent=1))
