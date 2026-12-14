"""Feature extractors for baseline detectors (computed on the first k versions)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from common import CACHE

_NLTK_DIR = str(CACHE / "nltk")


def _nltk():
    import nltk

    nltk.data.path.insert(0, _NLTK_DIR)
    for pkg, path in (("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab"),
                      ("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet")):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, download_dir=_NLTK_DIR, quiet=True)
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize

    return set(stopwords.words("english")), WordNetLemmatizer(), word_tokenize


def narrative_docs(v: pd.DataFrame, ids: list[str], k: int) -> list[str]:
    g = v[v["v"] < k].groupby("narrative_id")["text"].apply(lambda s: " \n ".join(s))
    return [g.get(i, "") for i in ids]


def prior_weighted_similarity(docs: list[str], glove) -> np.ndarray:
    """Exact re-implementation of Ilina & Reuka (2026): mean GloVe-50 vector + L2-norm-weighted
    Manhattan similarity score -> 51 features."""
    stop, lem, tok = _nltk()
    out = np.zeros((len(docs), 51), dtype=np.float32)
    for i, d in enumerate(docs):
        t = re.sub(r"[^a-z0-9\s]", "", d.lower())
        toks = [lem.lemmatize(w) for w in tok(t) if w not in stop]
        ids = [glove.index[w] for w in toks if w in glove.index]
        if not ids:
            continue
        V = glove.vecs[ids]
        mean = V.mean(0)
        sims = 1.0 / (1.0 + np.abs(V - mean).sum(1))
        w = glove.norm[ids]
        out[i, :50] = mean
        out[i, 50] = float(np.average(sims, weights=w))
    return out


def sbert_mean(emb_by_row: np.ndarray, v: pd.DataFrame, ids: list[str], k: int) -> np.ndarray:
    v = v.assign(row=np.arange(len(v)))
    sub = v[v["v"] < k]
    out = np.zeros((len(ids), emb_by_row.shape[1]), dtype=np.float32)
    rows = sub.groupby("narrative_id")["row"].apply(np.array)
    for i, nid in enumerate(ids):
        out[i] = emb_by_row[rows[nid]].mean(0)
    return out


def propagation_stats(v: pd.DataFrame, ids: list[str], k: int) -> np.ndarray:
    """Context-only baseline: size, structure and engagement statistics of the cascade."""
    sub = v[v["v"] < k].copy()
    sub["t"] = (sub["time"] - sub.groupby("narrative_id")["time"].transform("min")).dt.total_seconds() / 3600
    feats = []
    for nid in ids:
        g = sub[sub["narrative_id"] == nid]
        gaps = np.diff(np.sort(g["t"].to_numpy()))
        ep = g["explicit_parent"].to_numpy()
        feats.append([
            len(g), np.log1p(g["t"].max()), np.log1p(np.maximum(gaps, 0)).mean() if len(gaps) else 0,
            g["depth"].mean(), g["depth"].max(), (ep >= 0).mean(),
            np.log1p(g["likes"].fillna(0)).mean(), np.log1p(g["likes"].fillna(0)).max(),
            np.log1p(g["retweets"].fillna(0)).mean(), np.log1p(g["retweets"].fillna(0)).max(),
            g["text"].str.len().mean(),
        ])
    return np.nan_to_num(np.asarray(feats, dtype=np.float32))
