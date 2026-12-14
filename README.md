# Semantic mutation dynamics of narratives for the detection of recurring disinformation

Code for the article “Semantic mutation dynamics of narratives for the detection of recurring disinformation
with a time-aware attention network” (K. Reuka, I. Ilina; Kharkiv National University of Radio Electronics).

The method links every new claim to (i) its time-constrained semantic lineage and (ii) the nearest earlier claims
checked as false and as true (verdict anchors), describes the claim by 14 interpretable mutation operators and drift
kinematics, and classifies it with gradient boosting or with a time-aware mutation attention network (TMAN).
All experiments run on a CPU (developed and measured on a Raspberry Pi 4, 8 GB).

## Data
FACTors (Altuncu et al., SIGIR 2025, doi:10.1145/3726302.3730339). Put `F.csv` into `data/raw/factors/`.
GloVe 6B 50d into `data/raw/glove/glove.6B.50d.txt`.

## Pipeline
```bash
pip install -r requirements.txt
cd src
python prepare_factors.py          # filtering, labels (false/misleading = 1; true/partially true = 0)
python embed_factors.py            # all-MiniLM-L6-v2 sentence embeddings
python factors_lineage.py 0.75     # earlier-day neighbours, lineage, SMD lineage features (also 0.60/0.65/0.70)
python factors_anchor_feats.py     # verdict-anchored mutation operators and claim-matching features
python factors_select_tau.py       # threshold selection on the training period only (fit <2022, validate 2022)
python factors_experiments.py tau75 2023-01-01      # main temporal evaluation (train <2023, test >=2023)
python factors_significance.py tau75_2023           # paired bootstrap
python factors_ablation.py tau75 2023-01-01         # ablations
python factors_runtime.py                           # online cost per claim
```
`src/run_all.sh tau75` runs the evaluation chain. `colab/factors_roberta.ipynb` fine-tunes a RoBERTa baseline on a
GPU (bundle built by `src/make_colab_factors.py`); `src/factors_roberta_fusion.py` evaluates it and its fusion with SMD.

## Leakage control
Features of a claim use only claims fact-checked at least one calendar day earlier; their verdicts are public at
prediction time. Content scores used in stacked models are 5-fold cross-fitted on the training period. The
threshold and hyperparameters were selected on the training period; the test period was used once.

## Files
`src/features.py` – mutation operators (Table 1 of the paper); `src/tman.py` – TMAN; `results/` – result tables.

## License

The code is released under the MIT License (see `LICENSE`). The FACTors dataset is distributed by its authors under its own terms.
