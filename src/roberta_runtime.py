"""CPU inference time of roberta-base (sequence classification head, max length 96) per claim on the Pi,
for the computational-cost comparison. Weights of the head are untrained: timing does not depend on them."""
import json, time
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from common import RESULTS, PROC
torch.set_num_threads(4)
c = pd.read_parquet(PROC / "factors_claims.parquet")
texts = c["text"].tolist()[-200:]
tok = AutoTokenizer.from_pretrained("roberta-base")
m = AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=2).eval()
with torch.inference_mode():
    for t in texts[:5]:
        m(**tok(t, truncation=True, max_length=96, return_tensors="pt"))
    t0 = time.time()
    for t in texts:
        m(**tok(t, truncation=True, max_length=96, return_tensors="pt"))
    ms = (time.time() - t0) / len(texts) * 1000
out = {"roberta_base_cpu_ms_per_claim": ms, "n": len(texts), "threads": 4}
(RESULTS / "roberta_runtime.json").write_text(json.dumps(out, indent=1)); print(out)
