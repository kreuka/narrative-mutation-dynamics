"""Paired bootstrap significance from saved predictions. Usage: python factors_significance.py tau75_2023"""
import json, sys
import numpy as np, pandas as pd
from common import RESULTS, PROC
from factors_experiments import paired_boot
tag = sys.argv[1] if len(sys.argv) > 1 else "tau75_2023"
z = np.load(RESULTS / f"factors_preds_{tag}.npz")
te, y = z["te"], z["y"]
F = pd.read_parquet(PROC / f"factors_smd_{tag.split('_')[0]}.parquet")
hist = F["hist_has"].to_numpy()[te] > 0
P = {k: z[k] for k in z.files if k not in ("te", "y")}
pairs = [("SBERT + claim matching + SMD + XGB", "SBERT + claim matching + XGB"),
         ("TF-IDF + claim matching + SMD + XGB", "TF-IDF + claim matching + XGB"),
         ("Weighted GloVe [prior] + claim matching + SMD + XGB", "Weighted GloVe [prior] + claim matching + XGB"),
         ("Weighted GloVe [prior] + claim matching + SMD + XGB", "Weighted GloVe [prior] + XGB"),
         ("TMAN (proposed)", "GRU-Attention + claim matching (no SMD)"),
         ("TMAN (proposed)", "TF-IDF + claim matching + SMD + XGB"),
         ("TMAN (proposed)", "TF-IDF + claim matching + XGB"),
         ("TMAN (proposed)", "TF-IDF + LR"),
         ("TMAN (proposed)", "Claim matching (kNN verdict)")]
sig = {}
for a, b in pairs:
    if a in P and b in P:
        for subset, mask in (("all", None), ("with history", hist)):
            sig[f"{a} vs {b} [{subset}]"] = r = paired_boot(y, P[a], P[b], mask)
            print(f"{a} vs {b} [{subset}]: dAUC={r['auc']['delta']:+.4f} {tuple(round(x,4) for x in r['auc']['ci'])} p={r['auc']['p']:.3f} | dF1={r['f1_macro']['delta']:+.4f} p={r['f1_macro']['p']:.3f}", flush=True)
(RESULTS / f"factors_sig_{tag}.json").write_text(json.dumps(sig, indent=1))
