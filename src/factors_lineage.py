"""Time-respecting narrative lineage for FACTors claims and SMD features per claim.

For claim i published on day t_i its admissible history is every claim j with day(t_j) < day(t_i)
(fact-checks published at least one day earlier, so their verdicts are known at prediction time).
  * retrieval: top-K earlier neighbours by cosine similarity (frozen Sentence-BERT);
  * narrative membership: cos >= tau;
  * lineage: parent(i) = most similar admissible earlier claim with cos >= tau; following parents
    gives the path root -> ... -> parent -> i;
  * SMD features: mutation operators of the edge parent -> i, anchor(root)-relative drift kinematics,
    recurrence dynamics, mutation-type statistics and verdict history along the path.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from common import CACHE, PROC
from features import OPS, Glove, mutation_vector, version_state

K_NBR = 16
MAX_PATH = 16


def neighbours(E: np.ndarray, day: np.ndarray, k: int = K_NBR, chunk: int = 512):
    """Top-k most similar claims among those published on an earlier day."""
    n = len(E)
    idx = np.full((n, k), -1, dtype=np.int32)
    sim = np.zeros((n, k), dtype=np.float32)
    first_of_day = np.searchsorted(day, day, side="left")  # claims are sorted by time
    t0 = time.time()
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        lim = int(first_of_day[e - 1])
        if lim == 0:
            continue
        S = E[s:e] @ E[:lim].T
        for r in range(e - s):
            L = int(first_of_day[s + r])
            if L == 0:
                continue
            row = S[r, :L]
            kk = min(k, L)
            top = np.argpartition(-row, kk - 1)[:kk]
            top = top[np.argsort(-row[top])]
            idx[s + r, :kk] = top
            sim[s + r, :kk] = row[top]
        if (s // chunk) % 20 == 0:
            print(f"  neighbours {e}/{n} ({time.time() - t0:.0f}s)", flush=True)
    return idx, sim


def build(tau: float = 0.75) -> None:
    c = pd.read_parquet(PROC / "factors_claims.parquet")
    E = np.load(CACHE / "factors_emb.npy")
    day = (c["time"].dt.tz_convert("UTC").dt.floor("D").astype("int64") // 86_400_000_000_000).to_numpy()
    nb_path = CACHE / "factors_neighbours.npz"
    if nb_path.exists():
        z = np.load(nb_path)
        idx, sim = z["idx"], z["sim"]
    else:
        idx, sim = neighbours(E, day)
        np.savez(nb_path, idx=idx, sim=sim)
    y = c["label"].to_numpy()
    n = len(c)
    glove, vader = Glove(), SentimentIntensityAnalyzer()
    texts = c["text"].tolist()
    state_cache: dict[int, dict] = {}

    def st(i: int) -> dict:
        if i not in state_cache:
            state_cache[i] = version_state(texts[i], glove, vader)
        return state_cache[i]

    member = (sim >= tau) & (idx >= 0)
    parent = np.where(member[:, 0], idx[:, 0], -1)

    # label-free operator thresholds from a sample of parent edges
    rng = np.random.default_rng(0)
    edges = np.where(parent >= 0)[0]
    samp = rng.choice(edges, size=min(20000, len(edges)), replace=False)
    Ms = np.vstack([mutation_vector(st(parent[i]), st(i), E[parent[i]], E[i], glove) for i in samp])
    thr = np.quantile(np.abs(Ms), 0.75, axis=0)
    thr[thr == 0] = 0.5

    seq_dyn = np.zeros((n, MAX_PATH, len(OPS) + 6), dtype=np.float32)
    seq_idx = np.full((n, MAX_PATH), -1, dtype=np.int32)
    seq_len = np.zeros(n, dtype=np.int32)
    rows = []
    t0 = time.time()
    for i in range(n):
        f: dict[str, float] = {}
        h = idx[i][member[i]]
        hs = sim[i][member[i]]
        f["hist_has"] = float(len(h) > 0)
        f["hist_n_log"] = float(np.log1p(len(h)))
        f["hist_max_sim"] = float(sim[i, 0]) if idx[i, 0] >= 0 else 0.0
        # claim-matching baseline signals (verdicts of earlier versions are public at time t_i)
        f["knn_label_wmean"] = float((y[h] * hs).sum() / hs.sum()) if len(h) else 0.5
        f["knn_label_nearest"] = float(y[h[0]]) if len(h) else 0.5
        # recurrence dynamics of the narrative (counts of earlier versions in time windows)
        if len(h):
            age = day[i] - day[h]
            for w in (30, 180, 365):
                f[f"rec_{w}d"] = float(np.log1p((age <= w).sum()))
            f["rec_accel"] = float((age <= 180).sum() - ((age > 180) & (age <= 360)).sum())
            f["rec_gap_log"] = float(np.log1p(age.min()))
        else:
            for w in (30, 180, 365):
                f[f"rec_{w}d"] = 0.0
            f["rec_accel"], f["rec_gap_log"] = 0.0, -1.0
        # lineage path root -> ... -> parent -> i
        path = [i]
        while parent[path[-1]] >= 0 and len(path) < MAX_PATH:
            path.append(int(parent[path[-1]]))
        path = path[::-1]
        L = len(path)
        root = path[0]
        M = np.zeros((L, len(OPS)), dtype=np.float32)
        for a in range(1, L):
            M[a] = mutation_vector(st(path[a - 1]), st(path[a]), E[path[a - 1]], E[path[a]], glove)
        D = 1.0 - E[path] @ E[root]
        tdays = (day[path] - day[root]).astype(np.float32)
        tau_t = np.log1p(tdays)
        f["lin_depth"] = float(L - 1)
        f["kin_D_root"] = float(D[-1])
        f["kin_age_log"] = float(tau_t[-1])
        f["kin_velocity"] = float(D[-1] / (tau_t[-1] + 0.05)) if L > 1 else 0.0
        f["kin_D_max"] = float(D.max())
        if L > 2:
            d1 = E[path[-1]] - E[path[-2]]
            d0 = E[path[-2]] - E[path[-3]]
            f["kin_persist"] = float(d1 @ d0 / (np.linalg.norm(d1) * np.linalg.norm(d0) + 1e-9))
            f["kin_accel"] = float((D[-1] - D[-2]) / (tau_t[-1] - tau_t[-2] + 0.05)
                                   - (D[-2] - D[-3]) / (tau_t[-2] - tau_t[-3] + 0.05))
        else:
            f["kin_persist"], f["kin_accel"] = 0.0, 0.0
        anc = np.array(path[:-1], dtype=int)
        f["path_false_share"] = float(y[anc].mean()) if len(anc) else 0.5
        f["path_flips"] = float(np.abs(np.diff(y[anc])).sum()) if len(anc) > 1 else 0.0
        f["path_root_label"] = float(y[root]) if L > 1 else 0.5
        # mutation of the last edge (parent -> i): the core "semantic mutation" signal
        for j, op in enumerate(OPS):
            f[f"mut_{op}"] = float(M[-1, j]) if L > 1 else 0.0
        # mutation-type statistics along the path
        if L > 1:
            absM = np.abs(M[1:]) / (thr + 1e-9)
            dom = np.where(absM.max(1) >= 1.0, absM.argmax(1), len(OPS))
            probs = np.bincount(dom, minlength=len(OPS) + 1) / len(dom)
            nz = probs[probs > 0]
            f["type_entropy"] = float(-(nz * np.log2(nz)).sum())
            f["type_faithful_share"] = float(probs[-1])
            f["path_mut_SEM_mean"] = float(M[1:, 0].mean())
        else:
            f["type_entropy"], f["type_faithful_share"], f["path_mut_SEM_mean"] = 0.0, 0.0, 0.0
        rows.append(f)
        # sequence for TMAN: per step [mutation ops, D, log-time, dlog-time, verdict(known for ancestors), is_target, sim_to_parent]
        Lc = min(L, MAX_PATH)
        seq_idx[i, :Lc] = path[-Lc:]
        dt = np.diff(tau_t, prepend=0.0)
        verd = np.array([y[p] for p in path], dtype=np.float32)
        verd[-1] = 0.5  # unknown verdict of the target claim
        is_t = np.zeros(L, dtype=np.float32)
        is_t[-1] = 1.0
        simp = np.r_[0.0, [float(E[path[a]] @ E[path[a - 1]]) for a in range(1, L)]].astype(np.float32)
        dyn = np.concatenate([M, D[:, None], tau_t[:, None], dt[:, None], verd[:, None], is_t[:, None], simp[:, None]], 1)
        seq_dyn[i, :Lc] = dyn[-Lc:]
        seq_len[i] = Lc
        if i % 20000 == 0:
            print(f"  features {i}/{n} ({time.time() - t0:.0f}s)", flush=True)
    F = pd.DataFrame(rows)
    F.insert(0, "row", np.arange(n))
    tag = f"tau{int(round(tau * 100))}"
    F.to_parquet(PROC / f"factors_smd_{tag}.parquet", index=False)
    np.savez_compressed(PROC / f"factors_seq_{tag}.npz", dyn=seq_dyn, idx=seq_idx, lens=seq_len, thr=thr)
    print(tag, "with history:", F["hist_has"].mean().round(3), "mean depth:", F["lin_depth"].mean().round(2))


if __name__ == "__main__":
    build(float(sys.argv[1]) if len(sys.argv) > 1 else 0.75)
