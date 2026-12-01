# Late Vote Shifting in the 2023 Dutch General Election

Master's thesis, Data Science & Society, Tilburg University
Klasietha Iedema · supervisor: dr. Michał Klincewicz

**Research question:** To what extent does political cynicism predict late-decider
voting shifts in the 2023 Dutch general election?

## Data
Dutch Parliamentary Election Study 2023 (DPES/NKO 2023), SKON.
Jacobs, K., Lubbers, M., Spierings, N., & Voogd, R. (2024). DANS Data Station Social
Sciences and Humanities, V3. https://doi.org/10.17026/SS/D62YTH

The data are **not included** in this repository. Access is restricted under the DANS
Licence for restricted-access data and the Centerdata statement on the use of LISS
panel data. To reproduce the analysis, request access via DANS and place
`DPES2023DATASET.sav` in the project folder (next to `scripts/`).

## Scripts
| Script | What it does | Thesis |
|---|---|---|
| `scripts/preprocessing.py` | Builds the target (shifted vs. stayed), the cynicism index and all features | Section 4.8 |
| `scripts/helpers.py` | Shared settings (seed 42, 5-fold CV) and helper functions | – |
| `scripts/eda.py` | Descriptive analysis: class balance, missingness, distributions, correlations | Section 4.8.5, Table 2 |
| `scripts/main_analysis.py` | Logit, XGBoost and random forest; imbalance strategies; evaluation and bootstrap tests; SHAP; cynicism × age; error analysis (SRQ1–3) | Sections 5.1–5.5 |
| `scripts/exploratory_analysis.py` | Robustness checks and types of shifters: destination logits, multiclass XGBoost, how each type moved (SRQ4). Runs `main_analysis.py` first | Sections 5.6–5.7, Appendices E and G |

## How to run
From the project folder:

```
pip install -r requirements.txt
python scripts/eda.py
python scripts/exploratory_analysis.py    # also runs main_analysis.py
```

All random processes use seed 42, so results are reproducible. Figures (.png) and
tables (.csv) are saved in the project folder.

## Main outputs
| File | Thesis |
|---|---|
| `roc_pr_curves.png` | Figure 2 |
| `shap_beeswarm.png` | Figure 3 |
| `confusion_matrix_xgb_final.png` | Figure 4 |
| `shifter_types_multiclass_shap.png` | Figure 5 |
| `shifter_types_how_they_moved.csv`, `shifter_types_origin_destination.csv` | Appendix E |

## Software
Python 3.13 · pandas 2.3.3 · NumPy 2.3.5 · pyreadstat 1.3.4 · statsmodels 0.14.5 ·
scikit-learn 1.7.2 · XGBoost 3.4.1 · SHAP 0.52.0 · imbalanced-learn 0.14.0 ·
SciPy 1.16.3 · matplotlib 3.10.6

## Use of generative AI
Generative AI (Claude, Anthropic) was used to help write, restructure and comment the
code; all code was checked and run by the author.