"""Prepare FACTors (Altuncu et al., 2025) for recurring-narrative experiments.

Each fact-checked claim is a dated *version*; narratives emerge from time-respecting semantic
retrieval of earlier versions (built later, in factors_lineage.py). The provided `claim_id`
clusters are NOT used as features because they were built with knowledge of future claims.
Label: 1 = disinformation (false, misleading); 0 = true or partially true; other/unverifiable dropped.
"""
from __future__ import annotations

import pandas as pd

from common import PROC, RAW, clean_text

POS = {"false", "misleading"}
NEG = {"true", "partially true"}


def main() -> None:
    f = pd.read_csv(RAW / "factors" / "F.csv")
    f = f[f["normalised_rating"].isin(POS | NEG)].copy()
    f["time"] = pd.to_datetime(f["date_published"], errors="coerce", utc=True)
    f = f[f["time"].notna() & (f["time"].dt.year >= 2010)]
    f["text"] = f["claim"].map(clean_text)
    f = f[f["text"].str.len() >= 20]
    f["label"] = f["normalised_rating"].isin(POS).astype(int)
    f["key"] = f["text"].str.lower().str.replace(r"[^a-z0-9]+", "", regex=True)
    # identical claim text from the same organisation = one version (keep the earliest)
    f = f.sort_values(["time", "row_id"]).drop_duplicates(["key", "organisation"], keep="first")
    f = f.reset_index(drop=True)
    out = f[["row_id", "article_id", "claim_id", "time", "text", "organisation", "normalised_rating", "label"]]
    out.to_parquet(PROC / "factors_claims.parquet", index=False)
    print(out.shape)
    print(out["label"].value_counts().to_dict())
    print(out.groupby(out["time"].dt.year)["label"].agg(["size", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
