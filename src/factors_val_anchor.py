"""Validation (fit < 2022, validate 2022) of verdict-anchored SMD vs soft claim matching."""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import PROC, RESULTS, set_seed
from factors_experiments import cols, content_score, load, xgb_model
set_seed()
tag = sys.argv[1] if len(sys.argv) > 1 else "tau70"
c, F, E, z = load(tag)
A = pd.read_parquet(PROC / "factors_anchor.parquet")
y, t = c["label"].to_numpy(), c["time"]
fit = np.where(t < pd.Timestamp("2022-01-01", tz="UTC"))[0]
val = np.where((t >= pd.Timestamp("2022-01-01", tz="UTC")) & (t < pd.Timestamp("2023-01-01", tz="UTC")))[0]
Ec = content_score(E, y, fit, "split2022")
CM = [x for x in A.columns if x.startswith("cm_")]
AF = [x for x in A.columns if x[:3] in ("af_", "at_", "ad_")]
LIN = cols(["mut", "kin", "rec", "path"])
def X(parts):
    out = [Ec]
    if "cm" in parts: out.append(A[CM].to_numpy(np.float32))
    if "knn" in parts: out.append(F[cols(["knn"])].to_numpy(np.float32))
    if "anc" in parts: out.append(A[AF].to_numpy(np.float32))
    if "lin" in parts: out.append(F[LIN].to_numpy(np.float32))
    return np.hstack(out)
rows = []
for name, parts in (("content only", []), ("content + soft CM", ["cm"]), ("content + soft CM + knn(tau)", ["cm", "knn"]),
                    ("+ anchored SMD", ["cm", "knn", "anc"]), ("+ lineage SMD", ["cm", "knn", "lin"]),
                    ("+ anchored + lineage SMD", ["cm", "knn", "anc", "lin"])):
    Xa = X(parts); m = xgb_model(y[fit]); m.fit(Xa[fit], y[fit]); p = m.predict_proba(Xa[val])[:, 1]
    rows.append({"tau": tag, "variant": name, "val_auc": roc_auc_score(y[val], p)}); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(RESULTS / f"factors_val_anchor_{tag}.csv", index=False)
