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
`src/run_all.sh tau75` runs the evaluation chain.

### RoBERTa baseline (GPU, Google Colab)
1. `python src/make_colab_factors.py` builds `colab/factors_colab_bundle.zip` (claim texts, labels, split).
2. Open `colab/factors_roberta.ipynb` in Colab, select a T4 GPU, *Run all*, upload the bundle when asked
   (about 40–60 min). It fine-tunes roberta-base (3-fold out-of-fold on the training period, full model for the test
   period) and downloads `factors_roberta.csv`; the file used in the paper is included in `colab/`.
3. `python src/factors_roberta_fusion.py tau75` evaluates RoBERTa, its fusion with claim matching and SMD, and
   TMAN / TMAN-L with the RoBERTa content score; `python src/roberta_runtime.py` measures its CPU inference time.

## Main results (test period from 1 January 2023, 36 376 claims; ROC-AUC)
| Method | ROC-AUC |
|---|---|
| TF-IDF + logistic regression | 0.797 |
| TF-IDF + claim matching + SMD (gradient boosting) | 0.805 |
| TMAN, TF-IDF content (CPU only) | 0.810 |
| RoBERTa (fine-tuned) | 0.844 |
| RoBERTa + claim matching + SMD | 0.845 |
| TMAN-L (lineage and verdicts, no mutation inputs), RoBERTa content | 0.851 |

Full tables with confidence intervals and paired bootstrap tests are in `results/`.

## Leakage control
Features of a claim use only claims fact-checked at least one calendar day earlier; their verdicts are public at
prediction time. Content scores used in stacked models are cross-fitted on the training period (5 folds; 3 folds for RoBERTa). The
threshold and hyperparameters were selected on the training period; the test period was used once.

## Files
`src/features.py` – mutation operators (Table 1 of the paper); `src/tman.py` – TMAN; `results/` – result tables;
`results/factors_claim_splits.csv` – FACTors identifiers, dates, labels and the train/test membership of every claim
in both temporal splits.
