"""Semantic Mutation Dynamics (SMD): lineage reconstruction, mutation operators, drift kinematics.

For every narrative (time-ordered versions x_0..x_{n-1}) we compute
  * a time-constrained semantic lineage  p(k) = argmax_{j<k} cos(e_j, e_k);
  * a mutation operator vector m_k for every lineage edge p(k) -> k;
  * anchor-relative drift kinematics along time (displacement, velocity, acceleration,
    directional persistence, dispersion);
and aggregate them into narrative-level features for prefixes of K versions
(early-detection setting). Per-step sequences are also stored for the neural model.
"""
from __future__ import annotations

import math
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from common import CACHE, PROC, RAW

PREFIXES = (5, 10, 20, 40, 80, 128)
EPS_T = 0.05  # floor for log-time increments (avoids division by ~0 for simultaneous posts)

# ---------------------------------------------------------------- lexicons
HEDGES = {"may", "might", "could", "possibly", "perhaps", "allegedly", "reportedly", "apparently",
          "seems", "seem", "appears", "appear", "suggest", "suggests", "likely", "unlikely", "unclear",
          "unconfirmed", "rumor", "rumors", "rumour", "rumours", "claim", "claims", "claimed",
          "believed", "potentially", "probably", "uncertain", "unverified", "speculation", "if"}
BOOSTERS = {"definitely", "certainly", "clearly", "undoubtedly", "proven", "proof", "confirmed",
            "confirms", "fact", "facts", "truth", "always", "never", "must", "absolutely", "obviously",
            "guaranteed", "everyone", "nobody", "totally", "exposed", "shocking", "breaking", "urgent",
            "really", "literally", "completely", "actually", "indeed"}
ATTRIB = {"according", "reported", "reports", "reporting", "said", "says", "say", "told", "source",
          "sources", "official", "officials", "spokesman", "spokesperson", "statement", "study",
          "studies", "researchers", "scientists", "cdc", "who", "police", "ministry", "government",
          "via", "per", "url", "confirmed", "announced", "press", "agency"}
NEGATION = {"not", "no", "never", "none", "nothing", "nobody", "neither", "nor", "without", "cannot",
            "deny", "denies", "denied", "false", "fake", "hoax", "debunked", "untrue", "myth", "lie",
            "lies", "wrong"}
STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "at", "by", "with", "is", "are",
        "was", "were", "be", "been", "it", "this", "that", "as", "from", "has", "have", "had", "will",
        "would", "url", "user", "rt", "amp", "i", "you", "he", "she", "we", "they", "his", "her", "its",
        "their", "our", "my", "your", "me", "him", "them", "us", "so", "but", "do", "does", "did", "just"}

_TOK = re.compile(r"[a-z]+(?:'[a-z]+)?")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_CAP = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]{2,}|[A-Z]{2,})\b")
_HASH = re.compile(r"#(\w+)")

OPS = ["SEM", "WL1", "LEX_ADD", "LEX_DEL", "ENT", "NUM_CHG", "NUM_MAG", "CERT", "EMO", "EMPH",
       "ATTR", "ATTR_RM", "NEG", "LEN"]
KIN = ["D", "VEL", "ACC", "PERSIST", "DISP"]


class Glove:
    """GloVe-50 vectors with L2-norm token weights (Ilina & Reuka, 2026)."""

    def __init__(self) -> None:
        cache = CACHE / "glove50.npz"
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            words, vecs = z["words"], z["vecs"]
        else:
            words, vecs = [], []
            with open(RAW / "glove" / "glove.6B.50d.txt", encoding="utf-8") as f:
                for line in f:
                    p = line.rstrip().split(" ")
                    words.append(p[0])
                    vecs.append(np.asarray(p[1:], dtype=np.float32))
            words, vecs = np.array(words), np.vstack(vecs)
            np.savez(cache, words=words, vecs=vecs)
        self.index = {w: i for i, w in enumerate(words.tolist())}
        self.vecs = vecs
        self.norm = np.linalg.norm(vecs, axis=1)
        self.mean_norm = float(self.norm.mean())

    def weight(self, tok: str) -> float:
        i = self.index.get(tok)
        return float(self.norm[i]) if i is not None else self.mean_norm

    def doc_vector(self, toks: list[str]) -> np.ndarray:
        ids = [self.index[t] for t in toks if t in self.index]
        if not ids:
            return np.zeros(self.vecs.shape[1], dtype=np.float32)
        w = self.norm[ids][:, None]
        return (self.vecs[ids] * w).sum(0) / w.sum()


# ---------------------------------------------------------------- per-version state
def version_state(text: str, glove: Glove, vader: SentimentIntensityAnalyzer) -> dict:
    low = text.lower()
    toks = _TOK.findall(low)
    content = [t for t in toks if t not in STOP]
    nums = _NUM.findall(text)
    mags = []
    for s in nums:
        try:
            mags.append(float(s.replace(",", "")))
        except ValueError:
            pass
    ents = {m.lower() for m in _CAP.findall(text)} | {h.lower() for h in _HASH.findall(text)}
    words = text.split()
    caps = sum(1 for w in words if len(w) > 2 and w.isupper() and w not in ("URL", "@USER"))
    n = max(len(toks), 1)
    return {
        "toks": set(content),
        "gvec": glove.doc_vector(content),
        "ents": ents,
        "nums": set(nums),
        "mag": math.log10(1 + max(mags)) if mags else 0.0,
        "cert": (sum(t in BOOSTERS for t in toks) - sum(t in HEDGES for t in toks)) / n,
        "emo": abs(vader.polarity_scores(text)["compound"]),
        "emph": (text.count("!") + text.count("?!") + caps) / max(len(words), 1),
        "attr": sum(t in ATTRIB for t in toks) / n,
        "neg": sum(t in NEGATION for t in toks) + low.count("n't"),
        "len": len(toks),
    }


def mutation_vector(p: dict, c: dict, ep: np.ndarray, ec: np.ndarray, glove: Glove) -> np.ndarray:
    """Operator vector for the lineage edge parent p -> child c."""
    wc = {t: glove.weight(t) for t in c["toks"]}
    wp = {t: glove.weight(t) for t in p["toks"]}
    add = sum(w for t, w in wc.items() if t not in p["toks"]) / (sum(wc.values()) + 1e-9)
    dele = sum(w for t, w in wp.items() if t not in c["toks"]) / (sum(wp.values()) + 1e-9)
    ent_u = p["ents"] | c["ents"]
    ent = 1 - len(p["ents"] & c["ents"]) / len(ent_u) if ent_u else 0.0
    return np.array([
        1.0 - float(ep @ ec),                                   # SEM  semantic displacement
        float(np.abs(p["gvec"] - c["gvec"]).mean()),            # WL1  norm-weighted Manhattan (GloVe)
        add,                                                    # LEX_ADD weighted lexical novelty
        dele,                                                   # LEX_DEL weighted information loss
        ent,                                                    # ENT  entity substitution
        float(p["nums"] != c["nums"]),                          # NUM_CHG
        c["mag"] - p["mag"],                                    # NUM_MAG numeric inflation (signed)
        c["cert"] - p["cert"],                                  # CERT certainty shift (signed)
        c["emo"] - p["emo"],                                    # EMO affective intensification (signed)
        c["emph"] - p["emph"],                                  # EMPH emphasis change (signed)
        c["attr"] - p["attr"],                                  # ATTR attribution change (signed)
        float(p["attr"] > 0 and c["attr"] == 0),                # ATTR_RM attribution removal
        float((p["neg"] % 2) != (c["neg"] % 2)),                # NEG polarity inversion
        math.log((c["len"] + 1) / (p["len"] + 1)),              # LEN compression / expansion
    ], dtype=np.float32)


# ---------------------------------------------------------------- narrative processing
def process_narrative(df: pd.DataFrame, E: np.ndarray, anchor: np.ndarray, glove: Glove,
                      vader: SentimentIntensityAnalyzer, parent_mode: str = "semantic") -> dict:
    n = len(df)
    texts = df["text"].tolist()
    t_hours = (df["time"] - df["time"].iloc[0]).dt.total_seconds().to_numpy() / 3600.0
    tau = np.log1p(np.maximum(t_hours, 0))
    S = E @ E.T
    states = [version_state(t, glove, vader) for t in texts]

    parent = np.full(n, -1)
    for k in range(1, n):
        if parent_mode == "explicit" and df["explicit_parent"].iloc[k] >= 0:
            parent[k] = int(df["explicit_parent"].iloc[k])
        else:
            parent[k] = int(np.argmax(S[k, :k]))
    M = np.zeros((n, len(OPS)), dtype=np.float32)
    for k in range(1, n):
        M[k] = mutation_vector(states[parent[k]], states[k], E[parent[k]], E[k], glove)

    # kinematics relative to the anchor (earliest version unless an external anchor is given)
    D = 1.0 - E @ anchor
    dtau = np.maximum(np.diff(tau, prepend=tau[0]), EPS_T)
    vel = np.zeros(n, dtype=np.float32)
    vel[1:] = np.diff(D) / dtau[1:]
    acc = np.zeros(n, dtype=np.float32)
    acc[2:] = np.diff(vel[1:]) / dtau[2:]
    delta = np.zeros_like(E)
    delta[1:] = E[1:] - E[parent[1:]]
    persist = np.zeros(n, dtype=np.float32)
    for k in range(1, n):
        pk = parent[k]
        if pk > 0:
            a, b = delta[k], delta[pk]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            persist[k] = float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0
    csum = np.cumsum(E, axis=0)
    cent = csum / np.arange(1, n + 1)[:, None]
    disp = np.array([np.linalg.norm(E[: k + 1] - cent[k], axis=1).mean() for k in range(n)], dtype=np.float32)
    K = np.stack([D, vel, acc, persist, disp], axis=1).astype(np.float32)
    depth = np.zeros(n, dtype=int)
    for k in range(1, n):
        depth[k] = depth[parent[k]] + 1
    return {"M": M, "K": K, "parent": parent, "depth": depth, "tau": tau, "t_hours": t_hours, "E": E}


def aggregate(r: dict, k: int, op_thresholds: np.ndarray) -> dict:
    """Narrative-level SMD features over the first k versions."""
    n = min(k, len(r["tau"]))
    M, K, par, dep, tau = r["M"][1:n], r["K"][:n], r["parent"][:n], r["depth"][:n], r["tau"][:n]
    f: dict[str, float] = {}
    if len(M) == 0:
        M = np.zeros((1, len(OPS)), dtype=np.float32)
    for j, op in enumerate(OPS):
        f[f"op_{op}_mean"] = float(M[:, j].mean())
        f[f"op_{op}_std"] = float(M[:, j].std())
        f[f"op_{op}_absmax"] = float(np.abs(M[:, j]).max())
    # dominant mutation type per edge (label-free thresholds) -> distribution, entropy, persistence
    absM = np.abs(M) / (op_thresholds + 1e-9)
    dom = np.where(absM.max(1) >= 1.0, absM.argmax(1), len(OPS))  # len(OPS) = faithful re-statement
    cnt = Counter(dom.tolist())
    tot = max(len(dom), 1)
    probs = np.array([cnt.get(i, 0) / tot for i in range(len(OPS) + 1)])
    for i, op in enumerate(OPS + ["FAITHFUL"]):
        f[f"type_{op}"] = float(probs[i])
    nz = probs[probs > 0]
    f["type_entropy"] = float(-(nz * np.log2(nz)).sum())
    f["type_selfloop"] = float(np.mean(dom[1:] == dom[:-1])) if len(dom) > 1 else 0.0
    # kinematics
    D = K[:, 0]
    f["kin_D_final"], f["kin_D_mean"], f["kin_D_max"] = float(D[-1]), float(D.mean()), float(D.max())
    f["kin_D_slope"] = float(np.polyfit(tau, D, 1)[0]) if n > 2 and np.ptp(tau) > 0 else 0.0
    f["kin_vel_mean"], f["kin_vel_std"] = float(K[1:, 1].mean()) if n > 1 else 0.0, float(K[1:, 1].std()) if n > 1 else 0.0
    f["kin_acc_absmean"] = float(np.abs(K[2:, 2]).mean()) if n > 2 else 0.0
    f["kin_persist_mean"] = float(K[1:, 3].mean()) if n > 1 else 0.0
    f["kin_disp_final"] = float(K[-1, 4])
    f["kin_D_auc"] = float(np.trapezoid(D, tau) / (np.ptp(tau) + 1e-9)) if n > 1 else float(D[0])
    # lineage structure
    children = np.bincount(par[1:], minlength=n) if n > 1 else np.zeros(1)
    internal = children[children > 0]
    f["lin_depth_max"], f["lin_depth_mean"] = float(dep.max()), float(dep.mean())
    f["lin_root_share"] = float(np.mean(par[1:] == 0)) if n > 1 else 1.0
    f["lin_branching"] = float(internal.mean()) if len(internal) else 0.0
    srt = np.sort(children)
    f["lin_gini"] = float((2 * np.arange(1, len(srt) + 1) - len(srt) - 1).dot(srt) / (len(srt) * srt.sum() + 1e-9))
    # temporal rhythm
    gaps = np.diff(r["t_hours"][:n])
    f["tmp_span_log"] = float(np.log1p(r["t_hours"][n - 1]))
    f["tmp_gap_log_mean"] = float(np.log1p(np.maximum(gaps, 0)).mean()) if len(gaps) else 0.0
    mu, sd = (gaps.mean(), gaps.std()) if len(gaps) else (0.0, 0.0)
    f["tmp_burstiness"] = float((sd - mu) / (sd + mu + 1e-9))
    return f


def main(ds: str, parent_mode: str = "semantic", anchor_mode: str = "first") -> None:
    v = pd.read_parquet(PROC / f"{ds}_versions.parquet")
    nar = pd.read_parquet(PROC / f"{ds}_narratives.parquet")
    E = np.load(CACHE / f"{ds}_emb.npy")
    A = np.load(CACHE / f"{ds}_anchor_emb.npy")
    glove, vader = Glove(), SentimentIntensityAnalyzer()
    v["row"] = np.arange(len(v))
    groups = {nid: g for nid, g in v.groupby("narrative_id", sort=False)}
    res = {}
    for i, row in nar.iterrows():
        g = groups[row["narrative_id"]].sort_values("v")
        Eg = E[g["row"].to_numpy()]
        anchor = Eg[0] if anchor_mode == "first" else A[i]
        res[row["narrative_id"]] = process_narrative(g, Eg, anchor, glove, vader, parent_mode)
    # label-free operator thresholds: 75th percentile of |m| over all edges of the dataset
    allM = np.vstack([r["M"][1:] for r in res.values()])
    thr = np.quantile(np.abs(allM), 0.75, axis=0)
    thr[thr == 0] = 0.5  # binary operators: fire when flag = 1
    tag = f"{ds}_{parent_mode}_{anchor_mode}"
    for k in PREFIXES:
        feats = []
        for nid in nar["narrative_id"]:
            f = aggregate(res[nid], k, thr)
            f["narrative_id"] = nid
            feats.append(f)
        pd.DataFrame(feats).to_parquet(PROC / f"smd_{tag}_k{k}.parquet", index=False)
    # per-step sequences for the neural model (max length 128)
    L = max(PREFIXES)
    seq = np.zeros((len(nar), L, len(OPS) + len(KIN) + 2), dtype=np.float32)
    emb = np.zeros((len(nar), L, E.shape[1]), dtype=np.float16)
    lens = np.zeros(len(nar), dtype=np.int32)
    for i, nid in enumerate(nar["narrative_id"]):
        r = res[nid]
        n = min(L, len(r["tau"]))
        dtau = np.diff(r["tau"][:n], prepend=0.0)
        seq[i, :n] = np.concatenate([r["M"][:n], r["K"][:n], r["tau"][:n, None], dtau[:, None]], axis=1)
        emb[i, :n] = r["E"][:n]
        lens[i] = n
    np.savez_compressed(PROC / f"seq_{tag}.npz", seq=seq, emb=emb, lens=lens, thr=thr,
                        ids=nar["narrative_id"].to_numpy().astype(str))
    print(tag, "narratives", len(nar), "edges", len(allM), "thresholds", dict(zip(OPS, np.round(thr, 3))))


if __name__ == "__main__":
    main(*sys.argv[1:])
