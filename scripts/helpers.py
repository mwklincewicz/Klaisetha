"""
DPES 2023 late-decider thesis -- shared set-up for the analysis scripts.

Imports, fixed settings (random seed, number of bootstrap resamples, cross-validation folds)
and the helper functions used by main_analysis.py and exploratory_analysis.py.
"""
# ------------------------------------------------------------------------------
# IMPORTS
# The other scripts do "from helpers import *", so everything imported here is
# also available there. Short overview of what each library is used for:
#   matplotlib / numpy / pandas  -> figures, arrays and data tables
#   shap                         -> explaining the tree models (SHAP values)
#   statsmodels                  -> logistic regressions with p-values (the baseline)
#   xgboost                      -> the gradient-boosted tree model (main ML model)
#   imblearn                     -> SMOTE and undersampling (imbalance strategies)
#   scipy.stats                  -> statistical tests (chi-square, t-tests, correlations)
#   sklearn                      -> random forest, metrics, cross-validation, tuning
# ------------------------------------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
import statsmodels.formula.api as smf
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, brier_score_loss,
                             classification_report, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Column names and the data-loading function come from preprocessing.py, so the
# variable definitions live in one place only.
from preprocessing import (CONTROL_COLS, CYNICISM_COL, IMMIG_ITEMS, LEADER_VARS,
                           N76_PARTY_NAMES, POPULISM_ITEMS, PTV_VARS, TARGET_COL, load_and_prepare)

# Wider console output, so printed tables are not wrapped over several lines.
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# fixed seed, so every run splits the data and builds the models in
# exactly the same way and gives the same numbers.
RANDOM_STATE = 42

# how many times the test set is resampled to check whether two models really
# differ (paired bootstrap).
N_BOOT = 2000


# Short alias for the cynicism column name, because it is used very often.
CYN = CYNICISM_COL
# The numeric predictors of Proulx et al. (2025): cynicism plus their controls.
BASE_NUMERIC_COLS = [CYN, "political_interest_reversed", "urbanization", "is_woman", "edu_class",
                     "income_class", "social_media_use", "leader_program_importance",
                     "party_id_strength", "left_right_self", "leader_sympathy_own_party"]
# Variables that are now in the main model:
# how sure people were of their party (PTV), whether they had already switched since 2021, and
# the two attitudes next to cynicism (populism, dissatisfaction with democracy).
NEW_MAIN_COLS = ["ptv_intended", "ptv_margin", "switched_since_2021", "populism", "dissatisfied_democracy"]
# The full ("extended") feature set = Proulx variables + the five new features.
NUMERIC_COLS = BASE_NUMERIC_COLS + NEW_MAIN_COLS
# 5-fold stratified cross-validation, used for all tuning and threshold choices.
# "Stratified" = every fold has the same share of shifters (about 29%) as the whole
# training set; "shuffle" with a fixed seed = the folds are random but reproducible.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
# Prints a section heading.
def banner(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}", flush=True)

# Saves the current figure as a PNG file and closes it.
def savefig(name):
    plt.tight_layout()               # removes overlapping labels / extra white space
    plt.savefig(name, dpi=200)       # 200 dpi is sharp enough for the thesis document
    plt.close("all")                 # frees memory; otherwise figures pile up during a long run
    print(f"Saved {name}")

# Calculates the four performance measures: F1 (at a given cut-off), ROC-AUC, PR-AUC and the
# Brier score.
def scores(y, proba, threshold):
    # Turn predicted probabilities into 0/1 predictions: 1 (shifter) when the
    # probability is at or above the threshold.
    pred = (np.asarray(proba) >= threshold).astype(int)
    # F1 needs the 0/1 predictions; ROC-AUC, PR-AUC and Brier use the probabilities
    # themselves, so they do not depend on the threshold.
    #   ROC-AUC: chance that a random shifter gets a higher probability than a random stayer
    #   PR-AUC : average precision over all recall levels (stricter with a small positive class)
    #   Brier  : mean squared difference between probability and the true 0/1 outcome (lower = better)
    return {"F1": f1_score(y, pred), "ROC-AUC": roc_auc_score(y, proba),
            "PR-AUC": average_precision_score(y, proba), "Brier": brier_score_loss(y, proba)}

# Prints a table of model results.
def print_table(rows):
    """rows: list of (label, n, scores dict)."""
    # Header line; the numbers after < and > set the column widths.
    print(f"{'Model':<46}{'N':>6}{'F1':>8}{'ROC-AUC':>9}{'PR-AUC':>8}{'Brier':>8}")
    for label, n, s in rows:
        # One line per model, scores rounded to three decimals.
        print(f"{label:<46}{n:>6}{s['F1']:>8.3f}{s['ROC-AUC']:>9.3f}{s['PR-AUC']:>8.3f}{s['Brier']:>8.3f}")

# Tries cut-offs from 0.05 to 0.95 and returns the one that gives the highest F1. Above the cut-
# off, a person is predicted to be a shifter.
def best_threshold(y, proba):
    """Threshold in 0.05-0.95 that maximises F1."""
    grid = np.arange(0.05, 0.96, 0.05)   # 0.05, 0.10, ..., 0.95
    #for each of the 19 cut-offs function labels everyone with predicted probability at or 
    #above it as shifter, then computes F1. 
    # Compute F1 for every candidate threshold, then take the threshold with the
    # highest F1 (argmax gives its position in the grid (grid= list of the cut-offs it tries)).
    #grid[...] turns position back into the cut-off itself
    return grid[int(np.argmax([f1_score(y, (proba >= t).astype(int)) for t in grid]))]

# Gives shifters a bigger weight so that the rarer group counts as much as the larger group
# (used only in the weighted variants).
def class_weights(y):
    y = np.asarray(y)
    # Weight for a shifter = number of stayers / number of shifters (about 2.4 here);
    # stayers keep weight 1. max(..., 1) avoids dividing by zero.
    return np.where(y == 1, (y == 0).sum() / max((y == 1).sum(), 1), 1.0)

# Creates an XGBoost model with the standard settings used everywhere in this script.
def make_xgb(scale_pos_weight=1.0, **params):
    # objective="binary:logistic" -> the model outputs a probability of shifting
    # eval_metric="logloss"       -> the internal loss used while building the trees
    # scale_pos_weight            -> extra weight for shifters (1.0 = no reweighting)
    # missing=np.nan              -> NaN means "missing"; at every split XGBoost learns
    #                                whether missing values go left or right
    # **params                    -> tuned hyperparameters (depth, learning rate, ...)
    return xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                             scale_pos_weight=scale_pos_weight, random_state=RANDOM_STATE,
                             missing=np.nan, **params)

# Creates a random forest with the standard settings. Missing values are handled by the forest
# itself (scikit-learn >= 1.4), so it gets exactly the same input as XGBoost.
# n_jobs=1 inside a parallel search, so the two levels of parallelism do not compete for cores.
def make_rf(class_weight=None, n_jobs=-1, **params):
    # n_jobs=-1 uses all CPU cores to build the trees in parallel.
    return RandomForestClassifier(class_weight=class_weight, random_state=RANDOM_STATE, n_jobs=n_jobs, **params)

# Trains a model, picks its best cut-off using only training data, and scores it once on the
# test set.
def evaluate(model, X_tr, y_tr, X_te, y_te):
    """Fit, pick the F1-optimal threshold from out-of-fold TRAIN predictions, score on test."""
    # 1. Fit the final model on the whole training set.
    model.fit(X_tr, y_tr)
    # 2. Out-of-fold (OOF) predictions: each training respondent is predicted by a
    #    model that did NOT see them (5-fold CV). This gives honest probabilities to
    #    choose the threshold on, without touching the test set.
    oof = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    # 3. Threshold that maximises F1 on those OOF predictions.
    thr = best_threshold(y_tr, oof)
    # 4. Predict the test set once and score it with that threshold.
    #    [:, 1] = probability of class 1 (shifter).
    proba = model.predict_proba(X_te)[:, 1]
    return model, thr, proba, scores(y_te, proba, thr)

# Builds the table of predictors for the logistic regression: numeric variables, age groups and
# marital status/religion as yes/no columns, plus a constant(intercept)
#The constant lets the model fit the overall level of shifting, and the other coefficients 
# then only describe differences
# cols = which numeric variables to use (default: the full main model; BASE_NUMERIC_COLS gives
# the original Proulx et al. model).
def logit_design(df, ref_cols=None, age_dummies=True, cols=None):
    parts = [df[cols or NUMERIC_COLS]]
    if age_dummies:
        # Age bands as dummy (0/1) columns. drop_first=True leaves out the first band
        # (18-25), which becomes the reference category; otherwise the dummies would
        # be perfectly collinear with the constant.
        parts.append(pd.get_dummies(df["age_band"], prefix="age", drop_first=True))
    # Same for marital status and religion (categorical variables -> dummies).
    parts += [pd.get_dummies(df["marital_status"], prefix="marital", drop_first=True),
              pd.get_dummies(df["religion"], prefix="religion", drop_first=True)]
    # Add the intercept column ("const") and make everything float for statsmodels, statsmodels
    #doesn't add intercept by itself. 
    X = sm.add_constant(pd.concat(parts, axis=1), has_constant="add").astype(float)
    # ref_cols: make the test set have exactly the same columns, in the same order,
    # as the training set (a category missing in one set becomes a column of zeros).
    return X if ref_cols is None else X.reindex(columns=ref_cols, fill_value=0.0)

# Builds the table of predictors for XGBoost. Age stays a number and missing values are left in,
# because XGBoost handles them natively.
def xgb_design(df, ref_cols=None, cols=None):
    """Continuous age, all dummy levels kept, NaN left in for XGBoost's native handling."""
    # All numeric columns except cynicism (which is put first, next to age).
    num = [c for c in (cols or NUMERIC_COLS) if c != CYN]
    # Trees do not need a reference category, so all dummy levels are kept
    # (no drop_first) and no constant is added.
    X = pd.concat([df[[CYN, "age"] + num],
                   pd.get_dummies(df["marital_status"], prefix="marital"),
                   pd.get_dummies(df["religion"], prefix="religion")], axis=1)
    # Same column alignment between train and test as in logit_design.
    return X if ref_cols is None else X.reindex(columns=ref_cols, fill_value=0)

# Fits a logistic regression (optionally with class weights).
def glm(y, X, weighted=False):
    """Binomial GLM (logit). weighted=True adds class weights via freq_weights, which makes
    SEs/p-values approximate, so all inference uses the unweighted model."""
    w = class_weights(y) if weighted else None
    # A GLM with a binomial family and (default) logit link is a logistic regression.
    # .fit() estimates the coefficients by maximum likelihood.
    return sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=w).fit()

# Fits a logistic regression written as a formula, e.g. 'shift ~ cynicism * age'
def formula_glm(formula, data):
    # In a formula, "a * b" means a + b + a:b (both main effects plus their interaction).
    return smf.glm(formula, data=data, family=sm.families.Binomial()).fit()

# Compares two models fairly: it draws the same test respondents many times at random and
# records how much better one model is each time. This gives a confidence interval and p-value
# for the difference.
def paired_bootstrap(y, pa, ta, pb, tb):
    """Metric differences (model a minus model b) over N_BOOT paired resamples of the same respondents."""
    # y = true outcomes; pa/pb = probabilities of model a/b; ta/tb = their thresholds.
    rng = np.random.default_rng(RANDOM_STATE)
    diffs = []
    for _ in range(N_BOOT):
        # Draw len(y) respondents WITH replacement (some appear twice, some not at all).
        # "Paired": the same drawn respondents are used for both models.
        i = rng.integers(0, len(y), len(y))
        # Skip a resample that happens to contain only one class (AUC is undefined then).
        if y[i].min() == y[i].max():
            continue
        a, b = scores(y[i], pa[i], ta), scores(y[i], pb[i], tb)
        # Store the difference a - b for every metric.
        diffs.append({k: a[k] - b[k] for k in a})
    # One row per resample. The 2.5th and 97.5th percentiles of each column give the
    # 95% confidence interval of the difference (computed in the calling script).
    return pd.DataFrame(diffs)
