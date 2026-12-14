"""Select the lineage threshold tau on the training period only (fit < 2022-01-01, validate 2022).
The test period (>= 2023) is not used."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import RESULTS, set_seed
from factors_experiments import cols, content_score, load, xgb_model

set_seed()
rows = []
for tag in ("tau60", "tau65", "tau70", "tau75"):
    c, F, E, z = load(tag)
    y, t = c["label"].to_numpy(), c["time"]
    fit = np.where(t < pd.Timestamp("2022-01-01", tz="UTC"))[0]
    Ep = content_score(E, y, fit, "split2022")
    val = np.where((t >= pd.Timestamp("2022-01-01", tz="UTC")) & (t < pd.Timestamp("2023-01-01", tz="UTC")))[0]
    for name, groups in (("SBERT + claim matching", ["knn"]), ("SBERT + claim matching + SMD", ["knn", "mut", "kin", "rec", "path"])):
        X = np.hstack([Ep, F[cols(groups)].to_numpy(np.float32)])
        m = xgb_model(y[fit]); m.fit(X[fit], y[fit])
        auc = roc_auc_score(y[val], m.predict_proba(X[val])[:, 1])
        rows.append({"tau": tag, "model": name, "val_auc": auc, "hist_share_val": float(F["hist_has"].to_numpy()[val].mean())})
        print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df.to_csv(RESULTS / "factors_tau_selection.csv", index=False)
print(df.pivot(index="tau", columns="model", values="val_auc").round(4))
