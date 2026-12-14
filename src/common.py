"""Shared utilities: paths, text normalisation, reproducibility."""
from __future__ import annotations

import os
import random
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
CACHE = ROOT / "data" / "cache"
RESULTS = ROOT / "results"
FIGS = ROOT / "paper" / "figures"
for _p in (PROC, CACHE, RESULTS, FIGS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_RT = re.compile(r"^RT\s+@\w+:\s*")
_WS = re.compile(r"\s+")
_AMP = {"&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'"}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def clean_text(text: str) -> str:
    """Normalise a social-media post while keeping case, digits and punctuation
    (they carry mutation signal: numbers, emphasis, attribution)."""
    if not isinstance(text, str):
        return ""
    for k, v in _AMP.items():
        text = text.replace(k, v)
    text = _RT.sub("", text)
    text = _URL.sub(" URL ", text)
    text = _MENTION.sub(" @USER ", text)
    text = _WS.sub(" ", text).strip()
    return text


def content_key(text: str) -> str:
    """Key used to drop exact re-posts (identical content after normalisation)."""
    t = text.lower().replace("url", "").replace("@user", "")
    return re.sub(r"[^a-z0-9]+", "", t)
