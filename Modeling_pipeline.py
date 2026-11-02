"""
DPES 2023 late-decider thesis -- modelling pipeline.

  1. Data and train/test split
  2. Baseline logit (complete cases, unweighted; class-weighted variant as robustness) + VIF
  3. XGBoost tuning (class-weighted, two-stage search, training folds only)
  4. Imbalance handling -> final model (unweighted, tuned architecture, OOF-tuned threshold)
  5. Evaluation: metrics, same-sample comparison + paired bootstrap test, calibration
  6. SHAP on the FINAL model: importance, interaction values
  7. Cynicism x age: robustness checks
  8. Is the age gradient a proxy? Surrogate search + partial correlation
  9. Disparate impact and error analysis
 10. Feature pruning

Requires: pandas numpy pyreadstat scikit-learn statsmodels xgboost shap matplotlib scipy imbalanced-learn
Run from the folder containing preprocessing.py and DPES2023DATASET.sav.
"""
import pickle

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
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, brier_score_loss,
                             classification_report, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_val_score, train_test_split)
from sklearn.tree import DecisionTreeRegressor, export_text, plot_tree
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.outliers_influence import variance_inflation_factor

from preprocessing import CONTROL_COLS, CYNICISM_COL, TARGET_COL, load_and_prepare

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

RANDOM_STATE = 42
N_BOOT = 2000
CYN = CYNICISM_COL
NUMERIC_COLS = [CYN, "political_interest_reversed", "urbanization", "is_woman", "edu_class",
                "income_class", "social_media_use", "leader_program_importance",
                "party_id_strength", "left_right_self", "leader_sympathy_own_party"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
def banner(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def savefig(name):
    plt.tight_layout()
    plt.savefig(name, dpi=200)
    plt.close("all")
    print(f"Saved {name}")


def scores(y, proba, threshold):
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {"F1": f1_score(y, pred), "ROC-AUC": roc_auc_score(y, proba),
            "PR-AUC": average_precision_score(y, proba), "Brier": brier_score_loss(y, proba)}


def print_table(rows):
    """rows: list of (label, n, scores dict)."""
    print(f"{'Model':<46}{'N':>6}{'F1':>8}{'ROC-AUC':>9}{'PR-AUC':>8}{'Brier':>8}")
    for label, n, s in rows:
        print(f"{label:<46}{n:>6}{s['F1']:>8.3f}{s['ROC-AUC']:>9.3f}{s['PR-AUC']:>8.3f}{s['Brier']:>8.3f}")


def best_threshold(y, proba):
    """Threshold in 0.05-0.95 that maximises F1."""
    grid = np.arange(0.05, 0.96, 0.05)
    return grid[int(np.argmax([f1_score(y, (proba >= t).astype(int)) for t in grid]))]


def class_weights(y):
    y = np.asarray(y)
    return np.where(y == 1, (y == 0).sum() / max((y == 1).sum(), 1), 1.0)


def make_xgb(scale_pos_weight=1.0, **params):
    return xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                             scale_pos_weight=scale_pos_weight, random_state=RANDOM_STATE,
                             missing=np.nan, **params)


def evaluate(model, X_tr, y_tr, X_te, y_te):
    """Fit, pick the F1-optimal threshold from out-of-fold TRAIN predictions, score on test."""
    model.fit(X_tr, y_tr)
    oof = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    thr = best_threshold(y_tr, oof)
    proba = model.predict_proba(X_te)[:, 1]
    return model, thr, proba, scores(y_te, proba, thr)


def logit_design(df, ref_cols=None, age_dummies=True):
    parts = [df[NUMERIC_COLS]]
    if age_dummies:
        parts.append(pd.get_dummies(df["age_band"], prefix="age", drop_first=True))
    parts += [pd.get_dummies(df["marital_status"], prefix="marital", drop_first=True),
              pd.get_dummies(df["religion"], prefix="religion", drop_first=True)]
    X = sm.add_constant(pd.concat(parts, axis=1), has_constant="add").astype(float)
    return X if ref_cols is None else X.reindex(columns=ref_cols, fill_value=0.0)


def xgb_design(df, ref_cols=None):
    """Continuous age, all dummy levels kept, NaN left in for XGBoost's native handling."""
    X = pd.concat([df[[CYN, "age"] + NUMERIC_COLS[1:]],
                   pd.get_dummies(df["marital_status"], prefix="marital"),
                   pd.get_dummies(df["religion"], prefix="religion")], axis=1)
    return X if ref_cols is None else X.reindex(columns=ref_cols, fill_value=0)


def glm(y, X, weighted=False):
    """Binomial GLM (logit). weighted=True adds class weights via freq_weights, which makes
    SEs/p-values approximate, so all inference uses the unweighted model."""
    w = class_weights(y) if weighted else None
    return sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=w).fit()


def formula_glm(formula, data):
    return smf.glm(formula, data=data, family=sm.families.Binomial()).fit()


def paired_bootstrap(y, pa, ta, pb, tb):
    """Metric differences (model a minus model b) over N_BOOT paired resamples of the same respondents."""
    rng = np.random.default_rng(RANDOM_STATE)
    diffs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        a, b = scores(y[i], pa[i], ta), scores(y[i], pb[i], tb)
        diffs.append({k: a[k] - b[k] for k in a})
    return pd.DataFrame(diffs)


def partial_corr(df, x, y, controls):
    """Raw and partial Pearson r between x and y, partialling out `controls` via OLS residuals."""
    C = sm.add_constant(df[controls])
    resid = lambda s: s - sm.OLS(s, C).fit().fittedvalues  # noqa: E731
    return stats.pearsonr(df[x], df[y]), stats.pearsonr(resid(df[x]), resid(df[y]))


# ==============================================================================
# 1. DATA AND TRAIN/TEST SPLIT (test set held out before any fitting)
# ==============================================================================
banner("1. DATA AND TRAIN/TEST SPLIT")
df_clean, norm_cols = load_and_prepare("DPES2023DATASET.sav")
model_df = df_clean.dropna(subset=[TARGET_COL]).copy()  # "don't know yet" respondents excluded
train_df, test_df = train_test_split(model_df, test_size=0.2, stratify=model_df[TARGET_COL],
                                     random_state=RANDOM_STATE)
print(f"N={len(model_df)}  shift rate={model_df[TARGET_COL].mean():.3f}  "
      f"train={len(train_df)}  test={len(test_df)}")

print("Items answered by respondents with a missing cynicism score (analysis sample):\n"
      + model_df.loc[model_df[CYN].isna(), norm_cols].notna().sum(axis=1).value_counts().sort_index().to_string())
# ==============================================================================
# 2. BASELINE LOGIT -- Proulx et al. (2025) controls + extensions; complete cases only
# ==============================================================================
banner("2. BASELINE LOGIT")
baseline_cols = [CYN, "age_band"] + CONTROL_COLS
print("Missingness per baseline feature (train set):")
print(train_df[baseline_cols].isna().mean().sort_values(ascending=False).round(3).to_string())

base_train, base_test = train_df.dropna(subset=baseline_cols), test_df.dropna(subset=baseline_cols)
X_tr_l = logit_design(base_train)
X_te_l = logit_design(base_test, X_tr_l.columns)
y_tr_l, y_te_l = base_train[TARGET_COL], base_test[TARGET_COL]
print(f"\nComplete-case N: train={len(base_train)}, test={len(base_test)}")

# Is the complete-case loss random -> the outcome? (train + test combined)
kept = model_df.index.isin(base_train.index.union(base_test.index))
chi2, p_cc, _, _ = stats.chi2_contingency(pd.crosstab(kept, model_df[TARGET_COL]))
print(f"Shift rate: complete cases={model_df.loc[kept, TARGET_COL].mean():.3f} (n={kept.sum()}), "
      f"dropped={model_df.loc[~kept, TARGET_COL].mean():.3f} (n={(~kept).sum()}); "
      f"chi2={chi2:.2f}, p={p_cc:.4f}")

# Main baseline: unweighted, like the final XGBoost; imbalance handled by threshold tuning.
logit = glm(y_tr_l, X_tr_l)
print(logit.summary())
logit_proba = logit.predict(X_te_l)
logit_thr = best_threshold(y_tr_l, logit.predict(X_tr_l))  # in-sample: no CV wrapper for GLM

# Robustness: class-weighted logit (SEs approximate)
logit_w = glm(y_tr_l, X_tr_l, weighted=True)
logit_w_proba = logit_w.predict(X_te_l)
logit_w_thr = best_threshold(y_tr_l, logit_w.predict(X_tr_l))
side = pd.DataFrame({"b": logit.params, "SE": logit.bse, "p": logit.pvalues,
                     "b_weighted": logit_w.params, "SE_weighted": logit_w.bse,
                     "p_weighted": logit_w.pvalues}).drop(index="const")
print("\nUnweighted (main) vs. class-weighted (robustness) logit -- weighting changes the SEs, "
      "not the estimates:\n" + side.round(3).to_string())

# Joint likelihood-ratio test: do the age-band dummies matter together? combines all six age bands
# into 1 test with 1 p-value
age_cols = [c for c in X_tr_l.columns if c.startswith("age_")]
lr = 2 * (logit.llf - glm(y_tr_l, X_tr_l.drop(columns=age_cols)).llf)
print(f"\nJoint LR test, age bands ({len(age_cols)} dummies vs. none): chi2={lr:.2f}, df={len(age_cols)}, "
      f"p={stats.chi2.sf(lr, len(age_cols)):.4f}")

# VIF to see if predictors overlap with each other (multicollinearity)
const_i = X_tr_l.columns.get_loc("const")
vif = pd.Series({c: variance_inflation_factor(X_tr_l.values, i)
                 for i, c in enumerate(X_tr_l.columns) if i != const_i}).sort_values(ascending=False)
print("\nVIF (>5 moderate, >10 severe):\n" + vif.round(2).to_string())
print("\nCorrelations: cynicism and the political-alignment variables")
print(X_tr_l[[CYN, "party_id_strength", "left_right_self", "leader_sympathy_own_party"]].corr().round(3))

# ==============================================================================
# 3. XGBOOST TUNING -- stage 1 random search, stage 2 exhaustive grid around winner stage 1
# ==============================================================================
banner("3. XGBOOST TUNING")
X_train, y_train = xgb_design(train_df), train_df[TARGET_COL]
X_test, y_test = xgb_design(test_df, X_train.columns), test_df[TARGET_COL]
spw = (y_train == 0).sum() / (y_train == 1).sum()

param_dist = {"max_depth": [3, 4, 5, 6], "learning_rate": [0.01, 0.03, 0.05, 0.1],
              "n_estimators": [100, 200, 300, 500], "subsample": [0.7, 0.8, 0.9, 1.0],
              "colsample_bytree": [0.7, 0.8, 0.9, 1.0], "min_child_weight": [1, 3, 5]}
stage1 = RandomizedSearchCV(make_xgb(spw), param_dist, n_iter=40, scoring="f1", cv=cv,
                            random_state=RANDOM_STATE, n_jobs=-1).fit(X_train, y_train)


def neighbours(values, best):
    i = values.index(best)
    return values[max(0, i - 1): i + 2]


grid = {p: neighbours(v, stage1.best_params_[p]) for p, v in param_dist.items()}
stage2 = GridSearchCV(make_xgb(spw), grid, scoring="f1", cv=cv, n_jobs=-1).fit(X_train, y_train)
best_params = (stage2 if stage2.best_score_ > stage1.best_score_ else stage1).best_params_
print(f"Stage 1: CV F1={stage1.best_score_:.3f}  {stage1.best_params_}")
print(f"Stage 2: CV F1={stage2.best_score_:.3f}  {stage2.best_params_}")
print(f"Selected architecture: {best_params}")

# ==============================================================================
# 4. IMBALANCE HANDLING -> FINAL MODEL
# All variants share the tuned architecture except "own search". SMOTE needs
# distances (no NaN), so it runs on complete cases only.
# ==============================================================================
banner("4. IMBALANCE HANDLING (tuned thresholds from out-of-fold train predictions)")
own_search = RandomizedSearchCV(make_xgb(1.0), param_dist, n_iter=40, scoring="f1", cv=cv,
                                random_state=RANDOM_STATE, n_jobs=-1).fit(X_train, y_train)
cc_tr, cc_te = X_train.notna().all(axis=1), X_test.notna().all(axis=1)
full = (X_train, y_train, X_test, y_test)
variants = {
    "None (unweighted) -- FINAL": (make_xgb(1.0, **best_params), *full),
    "Class weighting": (make_xgb(spw, **best_params), *full),
    "None, own hyperparameter search": (own_search.best_estimator_, *full),
    "Random undersampling": (ImbPipeline([("under", RandomUnderSampler(random_state=RANDOM_STATE)),
                                          ("clf", make_xgb(1.0, **best_params))]), *full),
    "SMOTE (complete cases)": (ImbPipeline([("smote", SMOTE(random_state=RANDOM_STATE)),
                                            ("clf", make_xgb(1.0, **best_params))]),
                               X_train[cc_tr], y_train[cc_tr], X_test[cc_te], y_test[cc_te]),
}
results = {name: evaluate(*args) for name, args in variants.items()}
print(f"No-skill Brier benchmark: {y_train.mean() * (1 - y_train.mean()):.4f}")
print_table([(f"{name} (thr {r[1]:.2f})", len(variants[name][4]), r[3]) for name, r in results.items()])

final_model, final_thr, final_proba, final_scores = results["None (unweighted) -- FINAL"]
weighted_proba = results["Class weighting"][2]
final_pred = (final_proba >= final_thr).astype(int)
with open("xgb_model.pkl", "wb") as f:
    pickle.dump(final_model, f)
print("Saved xgb_model.pkl (final model)")

# ==============================================================================
# 5. EVALUATION
# ==============================================================================
banner("5. EVALUATION")
train_scores = scores(y_train, final_model.predict_proba(X_train)[:, 1], final_thr)
print(f"Overfitting check (final model): train F1={train_scores['F1']:.3f} ROC-AUC={train_scores['ROC-AUC']:.3f}"
      f" | test F1={final_scores['F1']:.3f} ROC-AUC={final_scores['ROC-AUC']:.3f}\n")
print_table([(f"Logit (tuned thr {logit_thr:.2f})", len(base_test), scores(y_te_l, logit_proba, logit_thr)),
             (f"Logit, class-weighted (tuned thr {logit_w_thr:.2f})", len(base_test),
              scores(y_te_l, logit_w_proba, logit_w_thr)),
             (f"XGBoost final (thr {final_thr:.2f})", len(test_df), final_scores)])
print("\n" + classification_report(y_test, final_pred))

# --- Same-sample comparison + paired bootstrap on the logit's complete-case test respondents ---
y_p = y_te_l.to_numpy()
px = pd.Series(final_proba, index=X_test.index).loc[base_test.index].to_numpy()
logits = {  # label: (test probabilities, threshold)
    f"Logit (tuned thr {logit_thr:.2f})": (np.asarray(logit_proba), logit_thr),
    f"Logit, class-weighted (tuned thr {logit_w_thr:.2f})": (np.asarray(logit_w_proba), logit_w_thr),
}
s_xgb = scores(y_p, px, final_thr)
print(f"Same-sample comparison (N={len(y_p)}):")
print_table([(lab, len(y_p), scores(y_p, pr, t)) for lab, (pr, t) in logits.items()]
            + [(f"XGBoost final (thr {final_thr:.2f})", len(y_p), s_xgb)])

# Fair comparisons: XGBoost at its tuned threshold vs. each logit at ITS tuned threshold
for lab, (pl, tl) in logits.items():
    d, s_l = paired_bootstrap(y_p, px, final_thr, pl, tl), scores(y_p, pl, tl)
    print(f"\nPaired bootstrap, XGBoost minus {lab} ({N_BOOT} resamples; Brier: negative = XGBoost better):")
    for k in d:
        lo, hi = np.percentile(d[k], [2.5, 97.5])
        p = min(1.0, 2 * min((d[k] <= 0).mean(), (d[k] >= 0).mean()))
        print(f"  {k:<8} diff={s_xgb[k] - s_l[k]:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  p={p:.3f}")

# --- Calibration (quantile bins = equal-sized bins) and confusion matrices ---
fig, ax = plt.subplots(figsize=(6, 6))
for name, yt, pr, col, ls in [("Logit (unweighted, final)", y_te_l, logit_proba, "tab:blue", "-"),
                              ("Logit (class-weighted)", y_te_l, logit_w_proba, "tab:blue", "--"),
                              ("XGBoost (unweighted, final)", y_test, final_proba, "tab:orange", "-"),
                              ("XGBoost (class-weighted)", y_test, weighted_proba, "tab:orange", "--")]:
    frac, mean = calibration_curve(yt, pr, n_bins=10, strategy="quantile")
    ax.plot(mean, frac, marker="o", color=col, linestyle=ls, label=name)
ax.plot([0, 1], [0, 1], ":", color="grey", label="Perfectly calibrated")
ax.set(xlabel="Mean predicted probability", ylabel="Fraction of actual shifters",
       title="Calibration: unweighted vs. class-weighted models", xlim=(0, 0.8), ylim=(0, 0.8))
ax.legend()
savefig("calibration_curve.png")

for name, yt, pred in [("xgb_final", y_test, final_pred),
                       ("logit", y_te_l, (logit_proba >= logit_thr).astype(int))]:
    ConfusionMatrixDisplay(confusion_matrix(yt, pred), display_labels=["Stable", "Shifter"]).plot(cmap="Blues")
    plt.title(f"Confusion matrix: {name} (test set)")
    savefig(f"confusion_matrix_{name}.png")

# ==============================================================================
# 6. SHAP -- final (unweighted) model, test set
# ==============================================================================
banner("6. SHAP (final model)")
explainer = shap.TreeExplainer(final_model)
shap_values = explainer.shap_values(X_test)
inter = explainer.shap_interaction_values(X_test)
col = {c: i for i, c in enumerate(X_test.columns)}
cyn_i, age_i = col[CYN], col["age"]
abs_shap_cyn = np.abs(shap_values[:, cyn_i])

importance = pd.Series(np.abs(shap_values).mean(axis=0), index=X_test.columns).sort_values(ascending=False)
print("Mean |SHAP|:\n" + importance.round(4).to_string())

shap.summary_plot(shap_values, X_test, max_display=10, show=False)
savefig("shap_beeswarm.png")
for feat, colour_by in [(CYN, "age"), ("age", CYN), (CYN, "political_interest_reversed")]:
    shap.dependence_plot(feat, shap_values, X_test, interaction_index=colour_by, show=False)
    savefig(f"shap_dependence_{feat}_by_{colour_by}.png")

# Interaction strength = both symmetric off-diagonal cells; normalised version divides by the
# geometric mean of the two main effects, so important features don't win by size alone.
main = pd.Series({c: np.abs(inter[:, i, i]).mean() for c, i in col.items()})
raw = pd.Series({c: np.abs(inter[:, cyn_i, i] + inter[:, i, cyn_i]).mean() for c, i in col.items() if c != CYN})
sweep = pd.DataFrame({"raw": raw, "normalised": raw / np.sqrt(main[CYN] * main[raw.index])})
print(f"\nMain effects: cynicism={main[CYN]:.4f}  age={main['age']:.4f}  "
      f"political interest={main['political_interest_reversed']:.4f}")
print(f"Cynicism x age: {raw['age']:.4f}   Cynicism x political interest: {raw['political_interest_reversed']:.4f}")
print("\nCynicism interaction sweep (sorted by raw):\n" + sweep.sort_values("raw", ascending=False).round(4).to_string())
print("\nSorted by normalised:\n" + sweep.sort_values("normalised", ascending=False).round(4).to_string())

plt.figure(figsize=(7, 5))
plt.scatter(X_test["age"], inter[:, cyn_i, age_i] + inter[:, age_i, cyn_i], alpha=0.5, s=18, color="tab:purple")
plt.axhline(0, color="grey", linestyle="--")
plt.xlabel("age")
plt.ylabel("Cynicism x age SHAP interaction value")
plt.ylim(-0.2, 0.27)
savefig("shap_cyn_age_interaction_by_age.png")

# ==============================================================================
# 7. CYNICISM x AGE: ROBUSTNESS CHECKS
# ==============================================================================
banner("7. CYNICISM x AGE ROBUSTNESS")

# 7a. Logit median-age split (Proulx et al. style), full complete-case sample, no age dummies
base_full = pd.concat([base_train, base_test])
med_l = base_full["age"].median()
print(f"Logit median-age split (median={med_l:.0f}, N={len(base_full)}):")
for label, half in [("below", base_full[base_full["age"] < med_l]), ("at/above", base_full[base_full["age"] >= med_l])]:
    m = glm(half[TARGET_COL], logit_design(half, age_dummies=False))
    print(f"  {label:<9} N={len(half):<5} cynicism b={m.params[CYN]:.3f} SE={m.bse[CYN]:.3f} p={m.pvalues[CYN]:.3f}")

# 7b. XGBoost median-age split (median from TRAIN data)
med_x = X_train["age"].median()
below = (X_test["age"] < med_x).to_numpy()
print(f"\nXGBoost median-age split (train median={med_x:.0f}):")
for label, m in [("below", below), ("at/above", ~below)]:
    print(f"  {label:<9} N={m.sum():<4} F1={f1_score(y_test[m], final_pred[m]):.3f}  "
          f"mean |SHAP cyn|={abs_shap_cyn[m].mean():.4f}")

plt.figure(figsize=(7, 5))
for m, colour, lab in [(below, "tab:blue", f"Below median age (<{med_x:.0f})"),
                       (~below, "tab:red", f"At/above median age (≥{med_x:.0f})")]:
    plt.scatter(X_test.loc[m, CYN], shap_values[m, cyn_i], color=colour, alpha=0.6, s=18, label=lab)
plt.xlabel(CYN)
plt.ylabel(f"SHAP value for {CYN}")
plt.legend()
savefig("shap_cynicism_median_age_split.png")

# 7c. Age-binned trend: sextiles, 12 finer bins, LOWESS (no bin edges)
#(lowess creates smooth line through  scatterplot)
abs_cyn = pd.Series(abs_shap_cyn, index=X_test.index)
sextile = pd.qcut(X_test["age"], q=6, duplicates="drop")
print("\nSanity check by age sextile (cynicism level, mean # valid cynicism items):")
print(pd.DataFrame({"cynicism_mean": test_df[CYN].groupby(sextile, observed=True).mean(),
                    "n_valid_items": test_df[norm_cols].notna().sum(axis=1).groupby(sextile, observed=True).mean()}
                   ).round(3).to_string())

for q, fname in [(6, "shap_cynicism_by_age_bin.png"), (12, "shap_cynicism_by_age_bin_fine.png")]:
    summary = abs_cyn.groupby(pd.qcut(X_test["age"], q=q, duplicates="drop"), observed=True).agg(["mean", "sem", "count"])
    print(f"\nMean |SHAP| for cynicism, {q} age bins:\n" + summary.round(4).to_string())
    plt.figure(figsize=(8, 5))
    plt.errorbar(range(len(summary)), summary["mean"], yerr=1.96 * summary["sem"], marker="o", capsize=4)
    plt.axhline(abs_shap_cyn.mean(), color="grey", linestyle="--", linewidth=1,
                label=f"Overall mean ({abs_shap_cyn.mean():.3f})")
    plt.xticks(range(len(summary)), [f"{iv.left:.0f}–{iv.right:.0f}" for iv in summary.index],
               rotation=0 if q == 6 else 40)
    plt.ylim(0, None)
    plt.xlabel("Age group (equal-sized bins)")
    plt.ylabel("Mean |SHAP| for cynicism (95% CI)")
    plt.legend()
    savefig(fname)

f_stat, p_anova = stats.f_oneway(*[g.to_numpy() for _, g in abs_cyn.groupby(sextile, observed=True)])
age = X_test["age"]
print(f"\nANOVA |SHAP cyn| across sextiles: F={f_stat:.3f} p={p_anova:.4f}")

smoothed = lowess(abs_shap_cyn, age.to_numpy(), frac=0.35)
plt.figure(figsize=(8, 5))
plt.scatter(age, abs_shap_cyn, alpha=0.15, s=12, color="grey")
plt.plot(smoothed[:, 0], smoothed[:, 1], color="tab:blue", linewidth=2.5, label="LOWESS (frac=0.35)")
plt.xlabel("age")
plt.ylabel("|SHAP| for cynicism")
plt.axhline(abs_shap_cyn.mean(), color="grey", linestyle="--", linewidth=1,
            label=f"Overall mean ({abs_shap_cyn.mean():.3f})")
plt.legend()
savefig("shap_cynicism_age_lowess.png")

top = importance.index[:12]
imp_b = pd.Series(np.abs(shap_values[below]).mean(axis=0), index=X_test.columns)[top]
imp_a = pd.Series(np.abs(shap_values[~below]).mean(axis=0), index=X_test.columns)[top]
print(f"Cynicism relative to party ID: below={imp_b[CYN] / imp_b['party_id_strength']:.3f}, "
      f"at/above={imp_a[CYN] / imp_a['party_id_strength']:.3f}")
pos = np.arange(len(top))
plt.figure(figsize=(8, 6))
plt.barh(pos - 0.2, imp_b, 0.4, color="tab:blue", label=f"Below median age (<{med_x:.0f})")
plt.barh(pos + 0.2, imp_a, 0.4, color="tab:red", label=f"At/above median age (≥{med_x:.0f})")
plt.yticks(pos, top)
plt.gca().invert_yaxis()
plt.xlabel("Mean |SHAP value|")
plt.title("Feature importance, split at median age (final model)")
plt.legend()
savefig("shap_importance_by_median_age.png")


# 7e. Formal three-way test (train set) + cynicism x age split by party-ID group
glm_cols = [CYN, "age", "party_id_strength", "left_right_self", "political_interest_reversed", "urbanization",
            "is_woman", "edu_class", "income_class", "marital_status", "religion", "social_media_use",
            "leader_program_importance", "leader_sympathy_own_party", TARGET_COL]
idf = train_df.dropna(subset=glm_cols).copy()
for c in [CYN, "age", "party_id_strength"]:
    idf[f"{c}_z"] = (idf[c] - idf[c].mean()) / idf[c].std()
controls = ("left_right_self + political_interest_reversed + urbanization + is_woman + C(edu_class) "
            "+ C(income_class) + C(marital_status) + C(religion) + social_media_use "
            "+ leader_program_importance + leader_sympathy_own_party")
m3 = formula_glm(f"{TARGET_COL} ~ {CYN}_z * age_z * party_id_strength_z + {controls}", idf)
term3, term2 = f"{CYN}_z:age_z:party_id_strength_z", f"{CYN}_z:age_z"
print(f"\nThree-way GLM (N={len(idf)}): cynicism x age x party ID  b={m3.params[term3]:.4f} "
      f"SE={m3.bse[term3]:.4f} p={m3.pvalues[term3]:.4f}")

idf["pid_group"] = pd.cut(idf["party_id_strength"], [-np.inf, 0, 1, np.inf], labels=["none", "weak", "strong"])
print("Cynicism x age by party-ID group:")
for g, sub in idf.groupby("pid_group", observed=True):
    m = formula_glm(f"{TARGET_COL} ~ {CYN}_z * age_z + {controls}", sub)
    print(f"  {g:<7} N={len(sub):<5} b={m.params[term2]:.4f} SE={m.bse[term2]:.4f} p={m.pvalues[term2]:.4f}")

# 7f. Age partial dependence (final model)
age_grid = np.linspace(age.min(), age.max(), 25)
plt.figure(figsize=(7, 5))
plt.plot(age_grid, [final_model.predict_proba(X_test.assign(age=a))[:, 1].mean() for a in age_grid],
         marker="o", markersize=4)
plt.xlabel("age")
plt.ylabel("Mean predicted probability of shifting")
savefig("pdp_age.png")

# ==============================================================================
# 8. IS THE AGE PATTERN REALLY ABOUT AGE?
# Here it is checked whether composition of age group, not age itself, explains why 
# cynicism matters slightly more for older respondents. A helper model predicts how 
# much cynicism matters for each person from all other features; permutation importance
# then shows which features that helper model relies on most.
# ==============================================================================
banner("8. AGE AS PROXY")
sur_X = X_test.drop(columns=CYN)
tree = DecisionTreeRegressor(max_depth=4, min_samples_leaf=30, random_state=RANDOM_STATE)
rf = RandomForestRegressor(n_estimators=300, max_depth=5, min_samples_leaf=20, random_state=RANDOM_STATE, n_jobs=-1)
for name, model in [("Decision tree", tree), ("Random forest", rf)]:
    r2 = cross_val_score(model, sur_X, abs_shap_cyn, cv=5, scoring="r2")
    model.fit(sur_X, abs_shap_cyn)
    perm = permutation_importance(model, sur_X, abs_shap_cyn, n_repeats=30, random_state=RANDOM_STATE,
                                  scoring="r2", n_jobs=-1)
    ranking = pd.DataFrame({"impurity": model.feature_importances_, "permutation": perm.importances_mean},
                           index=sur_X.columns).sort_values("permutation", ascending=False)
    print(f"\n--- {name} surrogate: CV R^2={r2.mean():.3f} (+/- {r2.std():.3f}) ---")
    print(ranking.head(10).round(4).to_string())
print("\nDecision tree split rules:\n" + export_text(tree, feature_names=list(sur_X.columns)))
plt.figure(figsize=(22, 9))
plot_tree(tree, feature_names=list(sur_X.columns), filled=True, rounded=True, impurity=False,
          precision=3, fontsize=9)
savefig("surrogate_tree_sklearn.png")

print("Seed stability, random forest top 2:")
for seed in range(5):
    fi = RandomForestRegressor(n_estimators=300, max_depth=5, min_samples_leaf=20, random_state=seed,
                               n_jobs=-1).fit(sur_X, abs_shap_cyn).feature_importances_
    print(f"  seed={seed}: {list(pd.Series(fi, index=sur_X.columns).nlargest(2).round(3).items())}")

PartialDependenceDisplay.from_estimator(rf, sur_X, ["party_id_strength", "left_right_self", "age"])
plt.gcf().set_size_inches(15, 4.5)
plt.gcf().suptitle("Partial dependence of |SHAP cynicism| (random forest surrogate)")
savefig("surrogate_pdp_party_leftright_age.png")

# Partial correlation: does age's link with |SHAP cyn| survive controlling for party ID + left-right?
proxy = pd.DataFrame({"age": age, "party_id_strength": X_test["party_id_strength"],
                      "left_right_self": X_test["left_right_self"], "abs_shap_cyn": abs_cyn}).dropna()
print(f"\nProxy check on {len(proxy)} of {len(X_test)} test respondents (complete party ID + left-right):")
for c in ["party_id_strength", "left_right_self"]:
    r, p = stats.pearsonr(proxy["age"], proxy[c])
    rho, p_rho = stats.spearmanr(proxy["age"], proxy[c])
    print(f"  age vs {c}: r={r:.3f} (p={p:.4f})  rho={rho:.3f} (p={p_rho:.4f})")
print(proxy.groupby(pd.qcut(proxy["age"], q=6, duplicates="drop"), observed=True)
      [["party_id_strength", "left_right_self"]].agg(["mean", "sem"]).round(3).to_string())

## Does age still relate to how much cynicism matters once party loyalty and
# left-right placement are taken into account? (partial correlation)
ctrl_cols = ["party_id_strength", "left_right_self"]
(raw_r, raw_p), (par_r, par_p) = partial_corr(proxy, "age", "abs_shap_cyn", ctrl_cols)
print(f"\nage vs |SHAP cyn| (N={len(proxy)}), controlling for {', '.join(ctrl_cols)}:\n"
      f"  raw r={raw_r:.3f} (p={raw_p:.4f}) -> partial r={par_r:.3f} (p={par_p:.4f}); "
      f"change in |r| = {(abs(par_r) - abs(raw_r)) / abs(raw_r) * 100:+.1f}%")

# Conditional effects in the logit (exploratory): do the patterns XGBoost uses show up as
# interaction terms? Same complete-case train set as section 7e; 4 tests, uncorrected.
terms = [f"{CYN}:leader_sympathy_own_party", f"{CYN}:party_id_strength",
         f"{CYN}:leader_program_importance", "party_id_strength:leader_sympathy_own_party"]
m_int = formula_glm(f"{TARGET_COL} ~ {CYN} + age + party_id_strength + {' + '.join(terms)} + {controls}", idf)
print(f"\nLogit interaction terms (complete-case train set, N={len(idf)}):")
for t in terms:
    print(f"  {t:<50} b={m_int.params[t]:+.4f} SE={m_int.bse[t]:.4f} p={m_int.pvalues[t]:.4f}")

# ==============================================================================
# 9. DISPARATE IMPACT AND ERROR ANALYSIS (final model, tuned threshold)
# ==============================================================================
banner("9. DISPARATE IMPACT AND ERROR ANALYSIS")
subgroups = {"is_woman": {0: "Men", 1: "Women"},
             "edu_class": {1: "Low education", 2: "Mid education", 3: "High education"},
             "income_class": {1: "Low income", 2: "Mid income", 3: "High income"},
             "urbanization": {},  # 1 = very strongly urban ... 5 = not urban
             "marital_status": {1: "Married/registered partnership", 2: "Divorced", 3: "Widowed", 4: "Never married"},
             "religion": {0: "No religion", 1: "Christianity", 2: "Islam", 3: "Buddhism", 6: "Other",
                          99: "Other (collapsed)"}}
overall_f1 = final_scores["F1"]
print(f"Overall: shift rate={y_test.mean():.3f} precision={precision_score(y_test, final_pred):.3f} "
      f"recall={recall_score(y_test, final_pred):.3f} F1={overall_f1:.3f}")
flagged = []
y_arr = y_test.to_numpy()
for c, labels in subgroups.items():
    print(f"\n--- {c} ---")
    for val in sorted(test_df[c].dropna().unique()):
        m = (test_df[c] == val).to_numpy()
        label, yt, yp = labels.get(val, val), y_arr[m], final_pred[m]
        if m.sum() < 20 or yt.min() == yt.max():
            print(f"  {str(label):<32} N={m.sum():<5} (too small / no class variation)")
            continue
        f1 = f1_score(yt, yp)
        flag = abs(f1 - overall_f1) > 0.10
        flagged += [(c, label)] if flag else []
        print(f"  {str(label):<32} N={m.sum():<5} shift rate={yt.mean():.3f} "
              f"precision={precision_score(yt, yp, zero_division=0):.3f} "
              f"recall={recall_score(yt, yp):.3f} F1={f1:.3f}{'  <-- >0.10 from overall' if flag else ''}")
print(f"\nSubgroups with |F1 - overall| > 0.10 (reporting convenience, not a fairness standard): {flagged or 'none'}")

outcome = np.select([(y_arr == 1) & (final_pred == 1), (y_arr == 0) & (final_pred == 0),
                     (y_arr == 0) & (final_pred == 1)], ["TP", "TN", "FP"], default="FN")
print("\nMean feature values by prediction outcome:")
print(X_test[[CYN, "age", "political_interest_reversed", "party_id_strength"]].groupby(outcome).mean().round(3))

# ==============================================================================
# 10. FEATURE PRUNING -- drop columns with mean |SHAP| < 0.01
# ==============================================================================
banner("10. FEATURE PRUNING")
importance_train = pd.Series(np.abs(explainer.shap_values(X_train)).mean(axis=0), index=X_train.columns)
low = importance_train[importance_train < 0.01].index.tolist()
keep = [c for c in X_train.columns if c not in low]
print(f"Dropped ({len(low)}): {low}")
_, thr_r, _, s_reduced = evaluate(make_xgb(1.0, **best_params), X_train[keep], y_train, X_test[keep], y_test)
print_table([(f"Full feature set ({X_train.shape[1]} features)", len(X_test), final_scores),
             (f"Reduced feature set ({len(keep)} features, thr {thr_r:.2f})", len(X_test), s_reduced)])