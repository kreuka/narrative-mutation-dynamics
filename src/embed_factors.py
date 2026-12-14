"""Encode FACTors claims with the same frozen Sentence-BERT encoder."""
import time
import numpy as np, pandas as pd, torch
from sentence_transformers import SentenceTransformer
from common import CACHE, PROC, set_seed
from embed import MODEL

set_seed(); torch.set_num_threads(4)
c = pd.read_parquet(PROC / "factors_claims.parquet")
m = SentenceTransformer(MODEL, device="cpu")
t0 = time.time()
E = m.encode(c["text"].tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
dt = time.time() - t0
np.save(CACHE / "factors_emb.npy", E.astype(np.float32))
(CACHE / "factors_embed_time.txt").write_text(f"{len(c)} {dt:.2f}\n")
print(f"{len(c)} claims in {dt:.0f}s ({len(c)/dt:.1f}/s)")
