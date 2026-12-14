"""Colab bundle + notebook for the FACTors RoBERTa baseline (temporal split).

The notebook fine-tunes roberta-base and returns factors_roberta.csv with columns row, p_oof:
  * training period (< SPLIT): 3-fold cross-fitted out-of-fold probabilities (for stacking/fusion);
  * test period (>= SPLIT): probabilities of a model trained on the whole training period.
All metrics and the fusion with SMD are computed on the Pi (factors_roberta_fusion.py)."""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd

from common import PROC, ROOT

COLAB = ROOT / "colab"
SPLIT = "2023-01-01"


def bundle():
    COLAB.mkdir(exist_ok=True)
    c = pd.read_parquet(PROC / "factors_claims.parquet")
    d = pd.DataFrame({"row": np.arange(len(c)), "text": c["text"], "label": c["label"],
                      "test": (c["time"] >= pd.Timestamp(SPLIT, tz="UTC")).astype(int)})
    with zipfile.ZipFile(COLAB / "factors_colab_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("factors_claims.csv", d.to_csv(index=False))


CELLS = [
    ("markdown", "# FACTors: RoBERTa baseline (temporal split)\n"
                 "1. Runtime → Change runtime type → **T4 GPU**.\n2. Runtime → Run all.\n"
                 "3. When asked, upload `factors_colab_bundle.zip`.\n"
                 "4. At the end `factors_roberta.csv` downloads automatically – copy it to "
                 "`~/soi-narrative-mutations/colab/` on the Pi.\nExpected time on a T4: about 40–60 min."),
    ("code", "import os, io, zipfile, random, time\nimport numpy as np, pandas as pd, torch\n"
             "from google.colab import files\n"
             "from sklearn.model_selection import StratifiedKFold\nfrom sklearn.metrics import roc_auc_score\n"
             "from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup\n"
             "print(torch.cuda.get_device_name(0))"),
    ("code", "up = files.upload()\nzipfile.ZipFile(io.BytesIO(up[next(iter(up))])).extractall('bundle')\n"
             "d = pd.read_csv('bundle/factors_claims.csv'); print(d.shape, d.test.mean())"),
    ("code",
     "MODEL='roberta-base'; MAXLEN=96; EPOCHS=2; LR=2e-5; BS=32; SEED=42\n"
     "tok = AutoTokenizer.from_pretrained(MODEL)\n"
     "enc = tok(d.text.astype(str).tolist(), truncation=True, max_length=MAXLEN, padding='max_length', return_tensors='pt')\n"
     "y = d.label.values.astype(int)\n"
     "def seed_all(s):\n    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)\n"
     "def fit_predict(tr, te):\n"
     "    seed_all(SEED)\n"
     "    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).cuda()\n"
     "    pos = y[tr].mean(); w = torch.tensor([1/(1-pos), 1/pos], dtype=torch.float).cuda()/2\n"
     "    lossf = torch.nn.CrossEntropyLoss(weight=w)\n"
     "    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)\n"
     "    steps = EPOCHS*int(np.ceil(len(tr)/BS)); sch = get_linear_schedule_with_warmup(opt, int(0.06*steps), steps)\n"
     "    scaler = torch.amp.GradScaler('cuda')\n"
     "    for ep in range(EPOCHS):\n"
     "        model.train(); idx = np.random.permutation(tr); t0=time.time()\n"
     "        for b in range(0, len(idx), BS):\n"
     "            bi = idx[b:b+BS]\n"
     "            with torch.autocast('cuda', dtype=torch.float16):\n"
     "                out = model(input_ids=enc['input_ids'][bi].cuda(), attention_mask=enc['attention_mask'][bi].cuda())\n"
     "                loss = lossf(out.logits.float(), torch.tensor(y[bi]).cuda())\n"
     "            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)\n"
     "            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()\n"
     "        print(f'  epoch {ep} {time.time()-t0:.0f}s', flush=True)\n"
     "    model.eval(); p = np.zeros(len(te))\n"
     "    with torch.no_grad():\n"
     "        for b in range(0, len(te), 256):\n"
     "            bi = te[b:b+256]\n"
     "            with torch.autocast('cuda', dtype=torch.float16):\n"
     "                lo = model(input_ids=enc['input_ids'][bi].cuda(), attention_mask=enc['attention_mask'][bi].cuda()).logits.float()\n"
     "            p[b:b+256] = torch.softmax(lo, -1)[:, 1].cpu().numpy()\n"
     "    del model; torch.cuda.empty_cache(); return p"),
    ("code",
     "tr_all = np.where(d.test.values == 0)[0]; te_all = np.where(d.test.values == 1)[0]\n"
     "p_oof = np.full(len(d), np.nan)\n"
     "for k, (a, b) in enumerate(StratifiedKFold(3, shuffle=True, random_state=SEED).split(tr_all, y[tr_all])):\n"
     "    print('fold', k); p_oof[tr_all[b]] = fit_predict(tr_all[a], tr_all[b])\n"
     "print('train OOF AUC', roc_auc_score(y[tr_all], p_oof[tr_all]))\n"
     "print('test'); p_oof[te_all] = fit_predict(tr_all, te_all)\n"
     "print('TEST AUC', roc_auc_score(y[te_all], p_oof[te_all]))"),
    ("code", "pd.DataFrame({'row': d.row, 'p_oof': p_oof}).to_csv('factors_roberta.csv', index=False)\n"
             "files.download('factors_roberta.csv')"),
]


def notebook():
    cells = []
    for t, s in CELLS:
        c = {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True)}
        if t == "code":
            c.update({"execution_count": None, "outputs": []})
        cells.append(c)
    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
    (COLAB / "factors_roberta.ipynb").write_text(json.dumps(nb, indent=1))


if __name__ == "__main__":
    bundle()
    notebook()
    print("written", COLAB / "factors_colab_bundle.zip", COLAB / "factors_roberta.ipynb")
