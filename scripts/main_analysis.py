"""
DPES 2023 late-decider thesis -- main analysis (research question and SRQ1-SRQ3).

  1. Data and train/test split
  2. Baseline logit (complete cases, unweighted; class-weighted variant as robustness) + VIF;
     reference logit with only the original Proulx et al. (2025) variables
  3. XGBoost tuning (class-weighted, two-stage search, training folds only)
  4. Imbalance handling -> final model (unweighted, tuned architecture, OOF-tuned threshold)
     4b. Random forest, tuned the same way (second machine-learning comparison model)
  5. Evaluation: metrics, same-sample comparison + paired bootstrap tests, calibration
  6. SHAP on the final model: importance, interaction values
  7. Cynicism x age: robustness checks
  8. Logit check of the strongest SHAP interactions with cynicism
  9. Disparate impact and error analysis
 10. Feature pruning

Requires: pandas numpy pyreadstat scikit-learn statsmodels xgboost shap matplotlib scipy imbalanced-learn
Run from the DPES folder (where DPES2023DATASET.sav is): python scripts/main_analysis.py
"""
from helpers import *  # imports, settings and helper functions

# ==============================================================================
# 1. DATA AND TRAIN/TEST SPLIT (test set held out before any fitting)
# ==============================================================================
# Load the survey data, keep everyone whose shifting status is known, and set
# 20% aside as a test set. The test set is not touched until the final evaluation.
banner("1. DATA AND TRAIN/TEST SPLIT")
df_clean, norm_cols = load_and_prepare("DPES2023DATASET.sav")
model_df = df_clean.dropna(subset=[TARGET_COL]).copy()  # "don't know yet" respondents excluded
# test_size=0.2 -> 80% train (2,628) / 20% test (657). stratify keeps the share of
# shifters (29.2%) the same in both sets; random_state makes the split reproducible.
train_df, test_df = train_test_split(model_df, test_size=0.2, stratify=model_df[TARGET_COL],
                                     random_state=RANDOM_STATE)
print(f"N={len(model_df)}  shift rate={model_df[TARGET_COL].mean():.3f}  "
      f"train={len(train_df)}  test={len(test_df)}")

# Check: respondents without a cynicism score answered how many of the 6 items?
# (Mostly 0-3, i.e. below the 4-item minimum set in preprocessing.)
print("Items answered by respondents with a missing cynicism score (analysis sample):\n"
      + model_df.loc[model_df[CYN].isna(), norm_cols].notna().sum(axis=1).value_counts().sort_index().to_string())

# ==============================================================================
# 2. BASELINE LOGIT -- Proulx et al. (2025) controls + extensions; complete cases only
# ==============================================================================
# The model from the literature (Proulx et al.). It uses only
# respondents with no missing answers. It is checked whether those dropped respondents differ, fit
# the model, and test whether predictors overlap too much (VIF).
banner("2. BASELINE LOGIT")
# Main model = Proulx et al. controls + the variables kept from the earlier model runs (NEW_MAIN_COLS).
proulx_cols = [CYN, "age_band"] + CONTROL_COLS      # reference model
baseline_cols = proulx_cols + NEW_MAIN_COLS         # main model
print("Missingness per baseline feature (train set):")
print(train_df[baseline_cols].isna().mean().sort_values(ascending=False).round(3).to_string())

# Complete cases: drop everyone with a missing value on any baseline variable.
# Then build the design matrices (dummies + constant); the test matrix gets the same
# columns as the training matrix.
base_train, base_test = train_df.dropna(subset=baseline_cols), test_df.dropna(subset=baseline_cols)
X_tr_l = logit_design(base_train)
X_te_l = logit_design(base_test, X_tr_l.columns)
y_tr_l, y_te_l = base_train[TARGET_COL], base_test[TARGET_COL]
print(f"\nComplete-case N: train={len(base_train)}, test={len(base_test)}")

# Fit the main logit and choose its best cut-off.
# Main baseline: unweighted, like the final XGBoost; imbalance handled by threshold tuning.
logit = glm(y_tr_l, X_tr_l)
print(logit.summary())   # coefficients (b), standard errors, z, p-values, pseudo-R2
# .predict gives the predicted probability of shifting for each test respondent.
logit_proba = logit.predict(X_te_l)
logit_thr = best_threshold(y_tr_l, logit.predict(X_tr_l))  # in-sample: no CV wrapper for GLM

# Same model, but with shifters weighted more; used only to check that weighting does not change
# the conclusions.
# Robustness: class-weighted logit (SEs approximate)
logit_w = glm(y_tr_l, X_tr_l, weighted=True)
logit_w_proba = logit_w.predict(X_te_l)
logit_w_thr = best_threshold(y_tr_l, logit_w.predict(X_tr_l))
# Side-by-side table of the unweighted and weighted coefficients.
side = pd.DataFrame({"b": logit.params, "SE": logit.bse, "p": logit.pvalues,
                     "b_weighted": logit_w.params, "SE_weighted": logit_w.bse,
                     "p_weighted": logit_w.pvalues}).drop(index="const")
print("\nUnweighted (main) vs. class-weighted (robustness) logit -- weighting changes the SEs, "
      "not the estimates:\n" + side.round(3).to_string())

# Reference: the original Proulx et al. model, (a) on the same respondents as the main model, so
# a likelihood-ratio test shows whether the new variables improve the fit, and (b) on its own
# (larger) complete-case sample, so a change in the cynicism effect can be traced to the new
# variables rather than to the smaller sample.
ref_X_tr = logit_design(base_train, cols=BASE_NUMERIC_COLS)
ref_X_te = logit_design(base_test, ref_X_tr.columns, cols=BASE_NUMERIC_COLS)
logit_ref = glm(y_tr_l, ref_X_tr)
logit_ref_proba = logit_ref.predict(ref_X_te)
logit_ref_thr = best_threshold(y_tr_l, logit_ref.predict(ref_X_tr))
# Likelihood-ratio test: 2 x (log-likelihood of the bigger model - that of the
# smaller one) follows a chi-square distribution with df = number of extra
# parameters. A small p means the five new variables improve the fit. Both models
# are fitted on exactly the same respondents, which the test requires.
# AIC (lower = better) gives the same comparison with a penalty for extra parameters.
lr_new = 2 * (logit.llf - logit_ref.llf)
df_new = X_tr_l.shape[1] - ref_X_tr.shape[1]
print(f"\nLR test, new variables ({', '.join(NEW_MAIN_COLS)}): chi2={lr_new:.2f}, df={df_new}, "
      f"p={stats.chi2.sf(lr_new, df_new):.4g};  AIC main={logit.aic:.1f} vs. reference={logit_ref.aic:.1f}")
# The Proulx model on its own (larger) complete-case sample: only needs the
# Proulx variables to be non-missing.
ref_own = train_df.dropna(subset=proulx_cols)
logit_ref_own = glm(ref_own[TARGET_COL], logit_design(ref_own, cols=BASE_NUMERIC_COLS))
print("Cynicism coefficient across specifications:")
# Print the cynicism coefficient (b), its SE, p-value and odds ratio (OR = e^b)
# in the three models. Cynicism runs 0-1, so the OR compares the least and the
# most cynical respondent.
for lab, mod, n in [("Proulx variables, own complete cases", logit_ref_own, len(ref_own)),
                    ("Proulx variables, main-model sample", logit_ref, len(base_train)),
                    ("Main model (with new variables)", logit, len(base_train))]:
    print(f"  {lab:<40} N={n:<5} b={mod.params[CYN]:+.3f} SE={mod.bse[CYN]:.3f} p={mod.pvalues[CYN]:.4f} "
          f"OR={np.exp(mod.params[CYN]):.3f}")

# Joint likelihood-ratio test: does age matter as a whole? Refit the model without the
# six age-band dummies and compare the fit (one test, one p-value, df = 6).
age_cols = [c for c in X_tr_l.columns if c.startswith("age_")]
lr = 2 * (logit.llf - glm(y_tr_l, X_tr_l.drop(columns=age_cols)).llf)
print(f"\nJoint LR test, age bands ({len(age_cols)} dummies vs. none): chi2={lr:.2f}, df={len(age_cols)}, "
      f"p={stats.chi2.sf(lr, len(age_cols)):.4f}")

# VIF to see if predictors overlap with each other (multicollinearity)
# VIF of a variable = 1 / (1 - R2) when that variable is regressed on all the others.
# VIF 1 = no overlap; above 5-10 = so much overlap that coefficients become unstable.
# The constant is skipped (its VIF is not meaningful).
const_i = X_tr_l.columns.get_loc("const")
vif = pd.Series({c: variance_inflation_factor(X_tr_l.values, i)
                 for i, c in enumerate(X_tr_l.columns) if i != const_i}).sort_values(ascending=False)
print("\nVIF (>5 moderate, >10 severe):\n" + vif.round(2).to_string())
print("\nCorrelations: cynicism and the political-alignment variables")
print(X_tr_l[[CYN, "populism", "dissatisfied_democracy", "party_id_strength", "left_right_self",
              "leader_sympathy_own_party", "ptv_intended", "ptv_margin"]].corr().round(3))

# ==============================================================================
# 3. XGBOOST TUNING -- stage 1 random search, stage 2 exhaustive grid around winner stage 1
# ==============================================================================

# Hyperparameters (settings that are not learned from the data, such as tree depth)
# are chosen by cross-validation on the training set only.
banner("3. XGBOOST TUNING")
# Design matrices for the tree models: ALL respondents (missing values stay NaN).
X_train, y_train = xgb_design(train_df), train_df[TARGET_COL]
X_test, y_test = xgb_design(test_df, X_train.columns), test_df[TARGET_COL]
# scale_pos_weight = stayers / shifters (about 2.4): weight for shifters during tuning.
spw = (y_train == 0).sum() / (y_train == 1).sum()

# Search space (4*4*4*4*4*3 = 3,072 combinations):
#   max_depth        - how many splits deep each tree may grow (deeper = more complex)
#   learning_rate    - how much each new tree corrects the previous ones (smaller = slower, safer)
#   n_estimators     - number of trees
#   subsample        - share of respondents each tree sees (randomness against overfitting)
#   colsample_bytree - share of features each tree sees
#   min_child_weight - minimum "amount" of data in a leaf (higher = simpler trees)
param_dist = {"max_depth": [3, 4, 5, 6], "learning_rate": [0.01, 0.03, 0.05, 0.1],
              "n_estimators": [100, 200, 300, 500], "subsample": [0.7, 0.8, 0.9, 1.0],
              "colsample_bytree": [0.7, 0.8, 0.9, 1.0], "min_child_weight": [1, 3, 5]}
# For the fine-tuning step: the best value plus the values just below and above it.
# Example: values [3, 4, 5, 6] and best 5 -> [4, 5, 6]; best 3 -> [3, 4].
def neighbours(values, best):
    i = values.index(best)
    return values[max(0, i - 1): i + 2]

# Stage 1: random search (40 combinations) on the class-weighted model; stage 2: grid search
# around the best values. A separate random search on the unweighted model is kept as a check.
# All searches use the 5 training folds only.
# RandomizedSearchCV tries 40 random combinations; each is scored by its mean F1
# over the 5 folds (n_jobs=-1 = use all CPU cores). GridSearchCV then tries every
# combination of the neighbouring values.
stage1 = RandomizedSearchCV(make_xgb(spw), param_dist, n_iter=40, scoring="f1", cv=cv,
                            random_state=RANDOM_STATE, n_jobs=-1).fit(X_train, y_train)
grid = {p: neighbours(v, stage1.best_params_[p]) for p, v in param_dist.items()}
stage2 = GridSearchCV(make_xgb(spw), grid, scoring="f1", cv=cv, n_jobs=-1).fit(X_train, y_train)
own_search = RandomizedSearchCV(make_xgb(1.0), param_dist, n_iter=40, scoring="f1", cv=cv,
                                random_state=RANDOM_STATE, n_jobs=-1).fit(X_train, y_train)

s1 = {"score": stage1.best_score_, "params": stage1.best_params_}
s2 = {"score": stage2.best_score_, "params": stage2.best_params_}
# Keep whichever stage reached the higher cross-validated F1.
best_params = (s2 if s2["score"] > s1["score"] else s1)["params"]
own_params = own_search.best_params_
print(f"Stage 1: CV F1={s1['score']:.3f}  {s1['params']}")
print(f"Stage 2: CV F1={s2['score']:.3f}  {s2['params']}")
print(f"Selected architecture: {best_params}")

# ==============================================================================
# 4. IMBALANCE HANDLING -> FINAL MODEL
# All variants share the tuned architecture except "own search". SMOTE needs
# distances (no NaN), so it runs on complete cases only.
# ==============================================================================
# only 29% of people are shifters. Different ways of dealing with that (nothing, weighting, 
# removing stayers, creating synthetic shifters with SMOTE) are compared. Keep the best one 
# as the final model, which turned out to be 'nothing' plus a tuned cut-off.
banner("4. IMBALANCE HANDLING (tuned thresholds from out-of-fold train predictions)")
# cc_tr / cc_te: True for respondents without any missing value (needed for SMOTE).
cc_tr, cc_te = X_train.notna().all(axis=1), X_test.notna().all(axis=1)
full = (X_train, y_train, X_test, y_test)
# Each variant: (model, X_train, y_train, X_test, y_test). The imblearn Pipeline
# applies undersampling/SMOTE only when fitting, i.e. only to the training folds
# inside cross-validation, never to the validation or test data.
variants = {
    "None (unweighted) -- FINAL": (make_xgb(1.0, **best_params), *full),
    "Class weighting": (make_xgb(spw, **best_params), *full),
    "None, own hyperparameter search": (make_xgb(1.0, **own_params), *full),
    "Random undersampling": (ImbPipeline([("under", RandomUnderSampler(random_state=RANDOM_STATE)),
                                          ("clf", make_xgb(1.0, **best_params))]), *full),
    "SMOTE (complete cases)": (ImbPipeline([("smote", SMOTE(random_state=RANDOM_STATE)),
                                            ("clf", make_xgb(1.0, **best_params))]),
                               X_train[cc_tr], y_train[cc_tr], X_test[cc_te], y_test[cc_te]),
}
# evaluate() fits each variant, picks its threshold from out-of-fold predictions
# and scores it on the test set. Result per variant: (model, threshold, test probabilities, scores).
results = {name: evaluate(*args) for name, args in variants.items()}
# No-skill Brier = the Brier score of always predicting the shift rate p: p(1-p).
print(f"No-skill Brier benchmark: {y_train.mean() * (1 - y_train.mean()):.4f}")
print_table([(f"{name} (thr {r[1]:.2f})", len(variants[name][4]), r[3]) for name, r in results.items()])

# Unpack the final model and its outputs; final_pred = 0/1 predictions at the threshold.
final_model, final_thr, final_proba, final_scores = results["None (unweighted) -- FINAL"]
weighted_proba = results["Class weighting"][2]
final_pred = (final_proba >= final_thr).astype(int)

# ==============================================================================
# 4b. RANDOM FOREST -- second machine-learning model, tuned and evaluated the same way as XGBoost
# ==============================================================================
# Bagging (many independent trees, averaged) instead of boosting (trees that correct each other).
# Same steps as XGBoost: class-weighted random search, grid around the winner, then the final
# model is unweighted with a cut-off chosen on out-of-fold training predictions.
banner("4b. RANDOM FOREST")
# Search space for the forest:
#   n_estimators     - number of trees
#   max_depth        - maximum depth (None = grow until leaves are pure / too small)
#   min_samples_leaf - minimum respondents in a leaf (higher = smoother predictions)
#   max_features     - share of features considered at each split ("sqrt" = square root of the number)
# "balanced" class weights during tuning play the same role as scale_pos_weight for XGBoost.
rf_dist = {"n_estimators": [200, 300, 500], "max_depth": [4, 6, 8, 12, None],
           "min_samples_leaf": [1, 5, 10, 20], "max_features": ["sqrt", 0.3, 0.5]}
rf_stage1 = RandomizedSearchCV(make_rf("balanced", n_jobs=1), rf_dist, n_iter=40, scoring="f1", cv=cv,
                               random_state=RANDOM_STATE, n_jobs=-1).fit(X_train, y_train)
rf_grid = {p: neighbours(v, rf_stage1.best_params_[p]) for p, v in rf_dist.items()}
rf_stage2 = GridSearchCV(make_rf("balanced", n_jobs=1), rf_grid, scoring="f1", cv=cv, n_jobs=-1).fit(X_train, y_train)
rf_params = (rf_stage2 if rf_stage2.best_score_ > rf_stage1.best_score_ else rf_stage1).best_params_
print(f"Stage 1: CV F1={rf_stage1.best_score_:.3f}  {rf_stage1.best_params_}")
print(f"Stage 2: CV F1={rf_stage2.best_score_:.3f}  {rf_stage2.best_params_}")
print(f"Selected architecture: {rf_params}")
rf_results = {"Random forest, unweighted -- FINAL": evaluate(make_rf(None, **rf_params), *full),
              "Random forest, class-weighted": evaluate(make_rf("balanced", **rf_params), *full)}
print_table([(f"{name} (thr {r[1]:.2f})", len(y_test), r[3]) for name, r in rf_results.items()])
rf_model, rf_thr, rf_proba, rf_scores = rf_results["Random forest, unweighted -- FINAL"]
rf_pred = (rf_proba >= rf_thr).astype(int)

# ==============================================================================
# 5. EVALUATION
# ==============================================================================
# Compare train and test scores (overfitting check), XGBoost compared with the logit 
# on the same people, test whether the difference is real (bootstrap), and calibration curves
# drawn as well as confusion matrices.
banner("5. EVALUATION")
# Scores on the data the model was trained on; much better than on the test set
# would mean overfitting (memorising instead of generalising).
train_scores = scores(y_train, final_model.predict_proba(X_train)[:, 1], final_thr)
print(f"Overfitting check (final model): train F1={train_scores['F1']:.3f} ROC-AUC={train_scores['ROC-AUC']:.3f}"
      f" | test F1={final_scores['F1']:.3f} ROC-AUC={final_scores['ROC-AUC']:.3f}\n")

# Cross-validated performance on the training set (mean +/- SD over the same 5 folds), each model at
# its tuned threshold. This is the train/validation result; the test-set scores below are confirmatory.
# fit_predict = a small function that fits a model on the training part (a, b) and
# returns probabilities for the validation part (c). For every fold, score the
# validation part; the result has one row per fold, so mean and SD can be computed.
def cv_scores(fit_predict, X, y, thr):
    rows = []
    for tr, va in cv.split(X, y):   # tr / va = row positions of the training / validation part
        rows.append(scores(y.iloc[va], fit_predict(X.iloc[tr], y.iloc[tr], X.iloc[va]), thr))
    return pd.DataFrame(rows)


cv_tabs = {
    f"Logit (thr {logit_thr:.2f}, complete cases)":
        cv_scores(lambda a, b, c: glm(b, a).predict(c), X_tr_l, y_tr_l, logit_thr),
    f"XGBoost final (thr {final_thr:.2f})":
        cv_scores(lambda a, b, c: make_xgb(1.0, **best_params).fit(a, b).predict_proba(c)[:, 1],
                  X_train, y_train, final_thr),
    f"Random forest final (thr {rf_thr:.2f})":
        cv_scores(lambda a, b, c: make_rf(None, **rf_params).fit(a, b).predict_proba(c)[:, 1],
                  X_train, y_train, rf_thr),
}
print("5-fold cross-validation on the training set, mean +/- SD:")
for lab, tab in cv_tabs.items():
    print(f"  {lab:<44} " + "  ".join(f"{k}={tab[k].mean():.3f}+/-{tab[k].std():.3f}" for k in tab))
print()
print_table([(f"Logit (tuned thr {logit_thr:.2f})", len(base_test), scores(y_te_l, logit_proba, logit_thr)),
             (f"Logit, class-weighted (tuned thr {logit_w_thr:.2f})", len(base_test),
              scores(y_te_l, logit_w_proba, logit_w_thr)),
             (f"Logit, Proulx variables only (thr {logit_ref_thr:.2f})", len(base_test),
              scores(y_te_l, logit_ref_proba, logit_ref_thr)),
             (f"XGBoost final (thr {final_thr:.2f})", len(test_df), final_scores),
             (f"Random forest final (thr {rf_thr:.2f})", len(test_df), rf_scores)])
# Precision, recall and F1 per class (stayer and shifter) for the final XGBoost.
print("\n" + classification_report(y_test, final_pred))

# What do the new variables add for XGBoost? Same architecture, only the original variables.
X_train_ref = xgb_design(train_df, cols=BASE_NUMERIC_COLS)
X_test_ref = xgb_design(test_df, X_train_ref.columns, cols=BASE_NUMERIC_COLS)
_, xgb_ref_thr, xgb_ref_proba, xgb_ref_scores = evaluate(make_xgb(1.0, **best_params),
                                                         X_train_ref, y_train, X_test_ref, y_test)
print_table([(f"XGBoost, Proulx variables only (thr {xgb_ref_thr:.2f})", len(test_df), xgb_ref_scores),
             (f"XGBoost, main model (thr {final_thr:.2f})", len(test_df), final_scores)])
# Bootstrap confidence interval for "main model minus Proulx-only model": if the
# whole interval is above zero, the new variables clearly improve that metric.
d_ref = paired_bootstrap(y_test.to_numpy(), final_proba, final_thr, xgb_ref_proba, xgb_ref_thr)
for k in d_ref:
    lo, hi = np.percentile(d_ref[k], [2.5, 97.5])
    print(f"  main minus Proulx-only XGBoost, {k:<8} 95% CI [{lo:+.3f}, {hi:+.3f}]")

# The same comparison for the random forest, so every model is shown with both feature sets.
_, rf_ref_thr, rf_ref_proba, rf_ref_scores = evaluate(make_rf(None, **rf_params),
                                                      X_train_ref, y_train, X_test_ref, y_test)
d_rf = paired_bootstrap(y_test.to_numpy(), rf_proba, rf_thr, rf_ref_proba, rf_ref_thr)
for k in d_rf:
    lo, hi = np.percentile(d_rf[k], [2.5, 97.5])
    print(f"  main minus Proulx-only random forest, {k:<8} 95% CI [{lo:+.3f}, {hi:+.3f}]")
print("\nFeature set x model (logit on its 450 complete-case test respondents, trees on all 657):")
print_table([(f"Logit, Proulx variables (thr {logit_ref_thr:.2f})", len(base_test),
              scores(y_te_l, logit_ref_proba, logit_ref_thr)),
             (f"Logit, main model (thr {logit_thr:.2f})", len(base_test), scores(y_te_l, logit_proba, logit_thr)),
             (f"Random forest, Proulx variables (thr {rf_ref_thr:.2f})", len(y_test), rf_ref_scores),
             (f"Random forest, main model (thr {rf_thr:.2f})", len(y_test), rf_scores),
             (f"XGBoost, Proulx variables (thr {xgb_ref_thr:.2f})", len(y_test), xgb_ref_scores),
             (f"XGBoost, main model (thr {final_thr:.2f})", len(y_test), final_scores)])

# --- Same-sample comparison + paired bootstrap on the logit's complete-case test respondents ---
# The logit is scored on 450 complete-case test respondents and the trees on all 657,
# so their test scores are not directly comparable. Here the tree predictions are
# restricted to the same 450 respondents: put the probabilities in a Series indexed
# by respondent, then select the logit's test respondents (.loc[base_test.index]).
y_p = y_te_l.to_numpy()
px = pd.Series(final_proba, index=X_test.index).loc[base_test.index].to_numpy()
logits = {  # label: (test probabilities, threshold)
    f"Logit (tuned thr {logit_thr:.2f})": (np.asarray(logit_proba), logit_thr),
    f"Logit, class-weighted (tuned thr {logit_w_thr:.2f})": (np.asarray(logit_w_proba), logit_w_thr),
}
prf = pd.Series(rf_proba, index=X_test.index).loc[base_test.index].to_numpy()
s_xgb = scores(y_p, px, final_thr)
print(f"Same-sample comparison (N={len(y_p)}):")
print_table([(lab, len(y_p), scores(y_p, pr, t)) for lab, (pr, t) in logits.items()]
            + [(f"XGBoost final (thr {final_thr:.2f})", len(y_p), s_xgb),
               (f"Random forest final (thr {rf_thr:.2f})", len(y_p), scores(y_p, prf, rf_thr))])

# Fair comparisons, each model at its own tuned threshold: XGBoost vs. each logit, the random
# forest vs. the main logit, and XGBoost vs. the random forest.
main_logit = f"Logit (tuned thr {logit_thr:.2f})"
pairs = [("XGBoost", px, final_thr, lab, pl, tl) for lab, (pl, tl) in logits.items()]
pairs += [("Random forest", prf, rf_thr, main_logit, *logits[main_logit]),
          ("XGBoost", px, final_thr, "Random forest", prf, rf_thr)]
for name_a, pa, ta, name_b, pb, tb in pairs:
    d, s_a, s_b = paired_bootstrap(y_p, pa, ta, pb, tb), scores(y_p, pa, ta), scores(y_p, pb, tb)
    print(f"\nPaired bootstrap, {name_a} minus {name_b} ({N_BOOT} resamples; Brier: negative = {name_a} better):")
    for k in d:
        # 95% CI = 2.5th and 97.5th percentile of the bootstrap differences.
        # Two-sided p-value: twice the share of resamples on the "wrong" side of zero.
        lo, hi = np.percentile(d[k], [2.5, 97.5])
        p = min(1.0, 2 * min((d[k] <= 0).mean(), (d[k] >= 0).mean()))
        print(f"  {k:<8} diff={s_a[k] - s_b[k]:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  p={p:.3f}")

# --- Calibration (quantile bins = equal-sized bins) and confusion matrices ---
fig, ax = plt.subplots(figsize=(6, 6))
for name, yt, pr, col, ls in [("Logit (unweighted, final)", y_te_l, logit_proba, "tab:blue", "-"),
                              ("Logit (class-weighted)", y_te_l, logit_w_proba, "tab:blue", "--"),
                              ("XGBoost (unweighted, final)", y_test, final_proba, "tab:orange", "-"),
                              ("XGBoost (class-weighted)", y_test, weighted_proba, "tab:orange", "--"),
                              ("Random forest (unweighted, final)", y_test, rf_proba, "tab:green", "-")]:
    # Sort respondents by predicted probability into 10 equal-sized groups; for each
    # group compare the mean predicted probability (x) with the actual share of
    # shifters (y). A well-calibrated model lies on the diagonal.
    frac, mean = calibration_curve(yt, pr, n_bins=10, strategy="quantile")
    ax.plot(mean, frac, marker="o", color=col, linestyle=ls, label=name)
ax.plot([0, 1], [0, 1], ":", color="grey", label="Perfectly calibrated")
ax.set(xlabel="Mean predicted probability", ylabel="Fraction of actual shifters",
       title="Calibration: logit, XGBoost and random forest", xlim=(0, 0.8), ylim=(0, 0.8))
ax.legend()
savefig("calibration_curve.png")

# Confusion matrix of the final XGBoost model (Figure 3 in the thesis; rows = true
# class, columns = predicted class).
ConfusionMatrixDisplay(confusion_matrix(y_test, final_pred), display_labels=["Stable", "Shifter"]).plot(cmap="Blues")
plt.title("Confusion matrix: xgb_final (test set)")
savefig("confusion_matrix_xgb_final.png")
# Counts, recall and specificity for all three models.
# cm = [[tn, fp], [fn, tp]]: tn = stayer predicted stayer, fp = false alarm,
# fn = missed shifter, tp = shifter found. ravel() flattens it to four numbers.
print("\nConfusion matrices, test set (tn, fp, fn, tp; recall = tp/(tp+fn), specificity = tn/(tn+fp)):")
for lab, yt, pred in [("Logit (N = 450)", y_te_l, (logit_proba >= logit_thr).astype(int)),
                      ("XGBoost (N = 657)", y_test, final_pred),
                      ("Random forest (N = 657)", y_test, rf_pred)]:
    tn, fp, fn, tp = confusion_matrix(yt, pred).ravel()
    print(f"  {lab:<24} tn={tn} fp={fp} fn={fn} tp={tp}  recall={tp / (tp + fn):.3f} "
          f"specificity={tn / (tn + fp):.3f}")

# ROC and precision-recall curves (stacked vertically, as the thesis template prefers).
curve_sets = [("Logit, main model (N = 450)", y_te_l, logit_proba, "tab:blue"),
              ("XGBoost (N = 657)", y_test, final_proba, "tab:orange"),
              ("Random forest (N = 657)", y_test, rf_proba, "tab:green")]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 10))
for lab, yt, pr, col in curve_sets:
    # ROC curve: for every possible threshold, the share of stayers wrongly flagged
    # (x) against the share of shifters found (y). PR curve: recall (x) against
    # precision (y). Both are computed over all thresholds at once.
    fpr, tpr, _ = roc_curve(yt, pr)
    ax1.plot(fpr, tpr, color=col, label=f"{lab}, AUC = {roc_auc_score(yt, pr):.3f}")
    prec, rec, _ = precision_recall_curve(yt, pr)
    ax2.plot(rec, prec, color=col, label=f"{lab}, AP = {average_precision_score(yt, pr):.3f}")
ax1.plot([0, 1], [0, 1], ":", color="grey", label="No skill")
ax1.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curves (test set)")
ax2.axhline(y_test.mean(), linestyle=":", color="grey", label=f"No skill (shift rate {y_test.mean():.2f})")
ax2.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (test set)", ylim=(0, 1))
ax1.legend(fontsize=8, loc="lower right")
ax2.legend(fontsize=8, loc="upper right")
savefig("roc_pr_curves.png")

# ==============================================================================
# 6. SHAP -- final (unweighted) model, test set
# ==============================================================================
# SHAP explains the model. For every person it shows how much each variable
# pushed the prediction up or down. Averaging those gives the importance of each variable.
# Interaction values show whether two variables work together
banner("6. SHAP (final model)")
# TreeExplainer computes exact SHAP values for tree models.
# shap_values: one row per test respondent, one column per feature; the values in a
#   row add up to (the model's log-odds prediction - the average log-odds).
# inter: a feature x feature matrix per respondent; the diagonal holds each feature's
#   own (main) effect, the off-diagonal cells the joint effect of each pair.
explainer = shap.TreeExplainer(final_model)
shap_values = explainer.shap_values(X_test)
inter = explainer.shap_interaction_values(X_test)
col = {c: i for i, c in enumerate(X_test.columns)}
cyn_i, age_i = col[CYN], col["age"]
abs_shap_cyn = np.abs(shap_values[:, cyn_i])

# Global importance = mean absolute SHAP value per feature (how much it moves
# predictions on average, regardless of direction).
importance = pd.Series(np.abs(shap_values).mean(axis=0), index=X_test.columns).sort_values(ascending=False)
print("Mean |SHAP|:\n" + importance.round(4).to_string())

# ---- Robustness: does the random forest rank the features the same way? ----
# SHAP is also computed for the final random forest, so the interpretation does not rest
# on one algorithm. The XGBoost values are in log-odds and the forest's in probability
# units, so only the RANKING of features is compared, not the size of the values.
# Wrapped in try/except: if this shap version cannot explain a forest with missing
# values, the run continues and prints why.
try:
    rf_explainer = shap.TreeExplainer(rf_model)
    rf_sv = rf_explainer.shap_values(X_test, check_additivity=False)
    # Newer shap returns (respondents, features, classes), older a list per class;
    # take the values for class 1 (shifter).
    rf_sv = np.asarray(rf_sv[1] if isinstance(rf_sv, list) else rf_sv)
    rf_sv = rf_sv[:, :, 1] if rf_sv.ndim == 3 else rf_sv
    # Sanity check: SHAP values + expected value should add up to the predicted probability.
    ev = np.atleast_1d(rf_explainer.expected_value)
    ev = ev[1] if len(ev) > 1 else ev[0]
    add_err = np.abs(rf_sv.sum(axis=1) + ev - rf_model.predict_proba(X_test)[:, 1]).max()
    rf_importance = pd.Series(np.abs(rf_sv).mean(axis=0), index=X_test.columns)
    # Rank 1 = most important feature, for both models side by side.
    rank_cmp = pd.DataFrame({"XGBoost rank": importance.rank(ascending=False).astype(int),
                             "RF rank": rf_importance.rank(ascending=False).astype(int),
                             "RF mean |SHAP|": rf_importance.round(4)}).sort_values("XGBoost rank")
    print("\nSHAP ranking, XGBoost vs. random forest (RF values in probability units):")
    print(rank_cmp.head(15).to_string())
    # Spearman rank correlation of the importances over all features, and how many of
    # the top 5 / top 10 features the two models share.
    rho_imp, p_imp = stats.spearmanr(importance, rf_importance.reindex(importance.index))
    top5 = len(set(importance.index[:5]) & set(rf_importance.nlargest(5).index))
    top10 = len(set(importance.index[:10]) & set(rf_importance.nlargest(10).index))
    print(f"Spearman rho of the importances = {rho_imp:.2f} (p={p_imp:.3g}); shared top-5: {top5}/5, "
          f"shared top-10: {top10}/10; cynicism rank: XGBoost {rank_cmp.loc[CYN, 'XGBoost rank']}, "
          f"RF {rank_cmp.loc[CYN, 'RF rank']}")
    print(f"(Additivity check, max |sum of SHAP + expected - predicted|: {add_err:.4f}; "
          f"should be close to 0)")
except Exception as e:
    print(f"\nRandom-forest SHAP skipped: {type(e).__name__}: {e}")

# Beeswarm plot: one dot per respondent per feature; position = SHAP value (left =
# lowers the predicted chance of shifting, right = raises it), colour = feature value.
shap.summary_plot(shap_values, X_test, max_display=10, show=False)
savefig("shap_beeswarm.png")
# Dependence plots: feature value (x) against its SHAP value (y), coloured by a second
# feature. A colour pattern would suggest an interaction between the two.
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

# The cynicism x age interaction value per respondent, plotted against age. Points
# scattered around zero = no interaction.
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
# Three further ways of testing whether age changes the effect of cynicism:
# a logit split at the median age, cynicism's SHAP importance across six age
# groups, and a formal three-way test with party attachment.
banner("7. CYNICISM x AGE ROBUSTNESS")

# logit separately fitted for younger and older respondents and compare the cynicism effect.
# 7a. Logit median-age split (Proulx et al. style), full complete-case sample, no age dummies
# Uses train + test together because this is an explanatory check, not prediction.
# age_dummies=False: within a half, age is not added as dummies.
base_full = pd.concat([base_train, base_test])
med_l = base_full["age"].median()
print(f"Logit median-age split (median={med_l:.0f}, N={len(base_full)}):")
for label, half in [("below", base_full[base_full["age"] < med_l]), ("at/above", base_full[base_full["age"] >= med_l])]:
    m = glm(half[TARGET_COL], logit_design(half, age_dummies=False))
    print(f"  {label:<9} N={len(half):<5} cynicism b={m.params[CYN]:.3f} SE={m.bse[CYN]:.3f} p={m.pvalues[CYN]:.3f}")


# How much cynicism matters in each age group.
# 7b. Cynicism's importance across six age groups
# |SHAP| of cynicism per test respondent, and six equal-sized age groups (sextiles).
abs_cyn = pd.Series(abs_shap_cyn, index=X_test.index)
sextile = pd.qcut(X_test["age"], q=6, duplicates="drop")
# Mean |SHAP| of cynicism per age group, with its standard error (sem).
summary = abs_cyn.groupby(sextile, observed=True).agg(["mean", "sem", "count"])
print("\nMean |SHAP| for cynicism per age sextile:\n" + summary.round(4).to_string())


# One-way ANOVA: do the six age groups differ in mean |SHAP| of cynicism?
f_stat, p_anova = stats.f_oneway(*[g.to_numpy() for _, g in abs_cyn.groupby(sextile, observed=True)])
print(f"\nANOVA |SHAP cyn| across sextiles: F={f_stat:.3f} p={p_anova:.4f}")



# Statistical test: does the cynicism-by-age interaction depend on party attachment?
# 7c. Formal three-way test (train set)
glm_cols = [CYN, "age", "party_id_strength", "left_right_self", "political_interest_reversed", "urbanization",
            "is_woman", "edu_class", "income_class", "marital_status", "religion", "social_media_use",
            "leader_program_importance", "leader_sympathy_own_party"] + NEW_MAIN_COLS + [TARGET_COL]
# Complete cases on the training set; cynicism, age and party ID are standardised
# (z-scores: mean 0, SD 1), so the interaction coefficients are on a common scale
# and the main effects are evaluated at average values of the other variables.
idf = train_df.dropna(subset=glm_cols).copy()
for c in [CYN, "age", "party_id_strength"]:
    idf[f"{c}_z"] = (idf[c] - idf[c].mean()) / idf[c].std()
# Control variables as a formula string; C(...) treats a variable as categorical
# (dummies), the rest enter as numbers.
controls = ("left_right_self + political_interest_reversed + urbanization + is_woman + C(edu_class) "
            "+ C(income_class) + C(marital_status) + C(religion) + social_media_use "
            "+ leader_program_importance + leader_sympathy_own_party + " + " + ".join(NEW_MAIN_COLS))
# "a * b * c" in a formula = all main effects, all two-way interactions and the
# three-way interaction a:b:c. term3 is the three-way term, term2 the cynicism x age term.
m3 = formula_glm(f"{TARGET_COL} ~ {CYN}_z * age_z * party_id_strength_z + {controls}", idf)
term3, term2 = f"{CYN}_z:age_z:party_id_strength_z", f"{CYN}_z:age_z"
print(f"\nThree-way GLM (N={len(idf)}): cynicism x age x party ID  b={m3.params[term3]:.4f} "
      f"SE={m3.bse[term3]:.4f} p={m3.pvalues[term3]:.4f}")


# ==============================================================================
# 8. LOGIT CHECK OF THE STRONGEST SHAP INTERACTIONS WITH CYNICISM
# Do the interactions XGBoost uses most also show up in the logit?
# ==============================================================================
banner("8. LOGIT CHECK OF SHAP INTERACTIONS")
# The two features with the largest SHAP interaction with cynicism (the "sweep" in
# section 6) are added as product terms ("a:b") to a logit with all controls, to test
# whether these interactions are also significant in the regression.
top_pairs = list(sweep["raw"].sort_values(ascending=False).index[:2])
terms = [f"{CYN}:{c}" for c in top_pairs]
m_int = formula_glm(f"{TARGET_COL} ~ {CYN} + age + {' + '.join(top_pairs)} + {' + '.join(terms)} + {controls}", idf)
print(f"\nLogit interaction terms (complete-case train set, N={len(idf)}):")
for t in terms:
    print(f"  {t:<50} b={m_int.params[t]:+.4f} SE={m_int.bse[t]:.4f} p={m_int.pvalues[t]:.4f}")

# ==============================================================================
# 9. DISPARATE IMPACT AND ERROR ANALYSIS (final model, tuned threshold)
# ==============================================================================

# Does the final model work equally well for different social groups? And what
# do the correctly and incorrectly predicted respondents look like?
banner("9. DISPARATE IMPACT AND ERROR ANALYSIS")
# Variable -> {code: label}. Codes without a label (urbanisation) are printed as numbers.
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
        # m = True for test respondents in this group; skip groups with fewer than
        # 20 respondents or with only stayers/only shifters (F1 not meaningful).
        m = (test_df[c] == val).to_numpy()
        label, yt, yp = labels.get(val, val), y_arr[m], final_pred[m]
        if m.sum() < 20 or yt.min() == yt.max():
            print(f"  {str(label):<32} N={m.sum():<5} (too small / no class variation)")
            continue
        f1 = f1_score(yt, yp)
        # Flag groups whose F1 differs from the overall F1 by more than 0.10.
        flag = abs(f1 - overall_f1) > 0.10
        flagged += [(c, label)] if flag else []
        print(f"  {str(label):<32} N={m.sum():<5} shift rate={yt.mean():.3f} "
              f"precision={precision_score(yt, yp, zero_division=0):.3f} "
              f"recall={recall_score(yt, yp):.3f} F1={f1:.3f}{'  <-- >0.10 from overall' if flag else ''}")
print(f"\nSubgroups with |F1 - overall| > 0.10 (reporting convenience, not a fairness standard): {flagged or 'none'}")

# Average values of key variables for correct and incorrect predictions (TP = correctly found
# shifter, FP = false alarm, FN = missed shifter, TN = correctly found stayer).
# Label every test respondent TP/TN/FP/FN, then average the key features per label.
outcome = np.select([(y_arr == 1) & (final_pred == 1), (y_arr == 0) & (final_pred == 0),
                     (y_arr == 0) & (final_pred == 1)], ["TP", "TN", "FP"], default="FN")
print("\nMean feature values by prediction outcome:")
print(X_test[[CYN, "age", "political_interest_reversed", "party_id_strength", "ptv_margin", "populism"]]
      .groupby(outcome).mean().round(3))

# ==============================================================================
# 10. FEATURE PRUNING -- drop columns with mean |SHAP| < 0.01
# ==============================================================================
# Removing variables that the model hardly uses and check whether a simpler model
# does just as well.
banner("10. FEATURE PRUNING")
# Importance is computed on the TRAINING set, so the choice of features to drop
# does not use the test set. Features with mean |SHAP| < 0.01 are removed and the
# same model is refitted and scored on the test set.
importance_train = pd.Series(np.abs(explainer.shap_values(X_train)).mean(axis=0), index=X_train.columns)
low = importance_train[importance_train < 0.01].index.tolist()
keep = [c for c in X_train.columns if c not in low]
print(f"Dropped ({len(low)}): {low}")
_, thr_r, proba_r, s_reduced = evaluate(make_xgb(1.0, **best_params), X_train[keep], y_train, X_test[keep], y_test)
print_table([(f"Full feature set ({X_train.shape[1]} features)", len(X_test), final_scores),
             (f"Reduced feature set ({len(keep)} features, thr {thr_r:.2f})", len(X_test), s_reduced)])
