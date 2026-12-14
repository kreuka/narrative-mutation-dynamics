"""Online cost per new claim on the Raspberry Pi 4: encoding, retrieval of earlier neighbours in an
archive of ~100k claims, mutation features (anchored + lineage edge), TMAN inference."""
import json, time
import numpy as np, pandas as pd, torch
from sentence_transformers import SentenceTransformer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from common import CACHE, PROC, RESULTS
from features import Glove, mutation_vector, version_state
from tman import TMAN
torch.set_num_threads(4)
c = pd.read_parquet(PROC / "factors_claims.parquet")
E = np.load(CACHE / "factors_emb.npy")
texts = c["text"].tolist()
q = np.arange(len(c) - 200, len(c))  # 200 latest claims as "new" claims
arch = E[: len(c) - 200]
out = {"archive_size": int(len(arch))}
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
t0 = time.time()
for i in q:
    m.encode([texts[i]], normalize_embeddings=True)
out["encode_ms"] = (time.time() - t0) / len(q) * 1000
t0 = time.time()
for i in q:
    s = arch @ E[i]
    top = np.argpartition(-s, 16)[:16]
out["retrieval_ms"] = (time.time() - t0) / len(q) * 1000
g, v = Glove(), SentimentIntensityAnalyzer()
t0 = time.time()
for i in q:
    a, b, cc = version_state(texts[i], g, v), version_state(texts[i - 1], g, v), version_state(texts[i - 2], g, v)
    mutation_vector(b, a, E[i - 1], E[i], g); mutation_vector(cc, a, E[i - 2], E[i], g); mutation_vector(cc, b, E[i - 2], E[i - 1], g)
out["mutation_features_ms"] = (time.time() - t0) / len(q) * 1000
net = TMAN(384, 20, static_dim=53).eval()
emb, dyn, mask = torch.randn(1, 4, 384), torch.randn(1, 4, 20), torch.ones(1, 4, dtype=torch.bool)
with torch.no_grad():
    t0 = time.time()
    for _ in range(200):
        net(emb, dyn, mask, torch.randn(1, 384), torch.randn(1, 53))
out["tman_inference_ms"] = (time.time() - t0) / 200 * 1000
out["total_ms"] = out["encode_ms"] + out["retrieval_ms"] + out["mutation_features_ms"] + out["tman_inference_ms"]
(RESULTS / "factors_runtime.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
