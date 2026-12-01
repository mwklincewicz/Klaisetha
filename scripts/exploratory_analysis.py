"""
DPES 2023 late-decider thesis -- exploratory analyses (beyond the main model).

Importing main_analysis runs sections 1-10 first, because these analyses build on its
train/test split, tuned XGBoost settings and final model. Variables from the earlier
exploratory work that made a difference (PTV, switching since 2021, populism,
dissatisfaction with democracy) are now part of the main model; what is left here are the
analyses that go beyond it.

 11. Shared set-up (discontent index, party groups)
 12. Robustness: one discontent index instead of the three separate attitudes
 13. Cynicism and moving to the PVV (with a pre-election check)
 14. Immigration attitudes and the destination of shifters
 15. Validity and robustness checks (decision timing, panel, survey weights)
 16. Types of shifters by destination (profiles; (d) NSC/BBB-origin vs. other shifters)
 17. Types of shifters: multiclass XGBoost with SHAP per type
 18. Pre-election PTV of the party shifters voted for
 19. Cynicism and the direction of shifting (full main-model controls) -- the main test
 20. How each type moved: PTV and leader change, decision timing, returners (one table)

Requires: pandas numpy pyreadstat scikit-learn statsmodels xgboost shap matplotlib scipy imbalanced-learn
Run from the DPES folder (where DPES2023DATASET.sav is): python scripts/exploratory_analysis.py
"""
from main_analysis import *  # runs sections 1-10 and reuses their results
# Extra tools only needed here: balanced accuracy and Cohen's kappa (agreement
# between two measures), and sample weights that balance several classes.
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
from sklearn.utils.class_weight import compute_sample_weight

# ==============================================================================
# 11. SHARED SET-UP
# (a) Discontent index: cynicism, populism and dissatisfaction with democracy combined as the
#     mean of their z-scores (train means/SDs), requiring at least 2 of the 3. Used as a
#     robustness check (section 12) and in the destination analyses.
# (b) Party groups: parties with at least 40 training respondents; the rest is 'Other'.
# ==============================================================================
banner("11. SHARED SET-UP")
DISC_PARTS = [CYN, "populism", "dissatisfied_democracy"]
# Means and SDs from the TRAINING set only, so the test set does not influence the scaling.
mu, sd = train_df[DISC_PARTS].mean(), train_df[DISC_PARTS].std()

# Adds two columns to a copy of df: "discontent" (mean of the three z-scores, if at
# least 2 are present) and "cynicism_z" (cynicism in SD units, so odds ratios below
# are "per SD of cynicism").
def add_discontent(df):
    z = (df[DISC_PARTS] - mu) / sd
    out = df.copy()
    out["discontent"] = z.mean(axis=1).where(z.notna().sum(axis=1) >= 2)
    out["cynicism_z"] = z[CYN]
    return out

tr13, te13 = add_discontent(train_df), add_discontent(test_df)
# Cronbach's alpha of the three z-scored parts (same formula as in eda.py).
zc = ((tr13[DISC_PARTS] - mu) / sd).dropna()
k = len(DISC_PARTS)
alpha = k / (k - 1) * (1 - zc.var().sum() / zc.sum(axis=1).var())
print(f"Discontent index: Cronbach's alpha={alpha:.3f} (N={len(zc)} complete on all 3); "
      f"missing in train={tr13['discontent'].isna().mean():.3f}")

# Number of training respondents per intended party; parties with >= 40 keep their own group.
party_counts = train_df["intended_party"].value_counts()
big_parties = party_counts[party_counts >= 40].index
largest = party_counts.index[0]

# Keeps parties with at least 40 training respondents; smaller parties are grouped as 'Other'.
def party_group(s):
    return s.where(s.isin(big_parties), "Other")

# ==============================================================================
# 12. ROBUSTNESS: ONE DISCONTENT INDEX INSTEAD OF THREE SEPARATE ATTITUDES
# The main model has cynicism, populism and dissatisfaction as separate variables. Does
# combining them into one index change the fit (logit) or the prediction (XGBoost)?
# ==============================================================================
banner("12. DISCONTENT INDEX (robustness check)")
# Both logits on the same complete cases: X_sep has the three attitudes separately,
# X_idx replaces them with the one discontent index. Lower AIC = better fit.
d_cc = tr13.dropna(subset=baseline_cols + ["discontent"])
X_sep = logit_design(d_cc)
X_idx = pd.concat([X_sep.drop(columns=DISC_PARTS), d_cc[["discontent"]].astype(float)], axis=1)
m_sep, m_idx = glm(d_cc[TARGET_COL], X_sep), glm(d_cc[TARGET_COL], X_idx)
print(f"Logit, same complete cases (train, N={len(d_cc)}):")
for v in DISC_PARTS:
    print(f"  separate: {v:<24} b={m_sep.params[v]:+.3f} SE={m_sep.bse[v]:.3f} p={m_sep.pvalues[v]:.4f}")
print(f"  index:    {'discontent (per SD)':<24} b={m_idx.params['discontent']:+.3f} "
      f"SE={m_idx.bse['discontent']:.3f} p={m_idx.pvalues['discontent']:.4f}")
print(f"  AIC separate={m_sep.aic:.1f}  index={m_idx.aic:.1f}")

# Same for XGBoost: swap the three attitude columns for the index, refit with the
# tuned settings, and compare with the main model (bootstrap CI of the difference).
X_tr_d = pd.concat([X_train.drop(columns=DISC_PARTS), tr13["discontent"]], axis=1)
X_te_d = pd.concat([X_test.drop(columns=DISC_PARTS), te13["discontent"]], axis=1)
d_model, d_thr, d_proba, d_scores = evaluate(make_xgb(1.0, **best_params), X_tr_d, y_train, X_te_d, y_test)
print()
print_table([(f"XGBoost main model, separate attitudes (thr {final_thr:.2f})", len(X_test), final_scores),
             (f"XGBoost, discontent index instead (thr {d_thr:.2f})", len(X_test), d_scores)])
d = paired_bootstrap(y_test.to_numpy(), d_proba, d_thr, final_proba, final_thr)
for key in d:
    lo, hi = np.percentile(d[key], [2.5, 97.5])
    print(f"  index minus separate, {key:<8} diff={d_scores[key] - final_scores[key]:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")

# ==============================================================================
# 13. CYNICISM AND MOVING TO THE PVV (exploratory)
# Among shifters (who did not already intend the PVV): does discontent measured BEFORE the
# election predict a move to the PVV? Cynicism was asked after the vote, so its answers could be
# coloured by that vote; this check uses pre-election measures instead. (The main test of
# cynicism and the direction of shifting, with all main-model controls, is in section 19.)
# (a) pre-election discontent + controls; (b) together with post-election cynicism
# ==============================================================================
banner("13. CYNICISM AND MOVING TO THE PVV (exploratory)")
NEW_PARTIES = ["NSC", "BBB"]
# all18 = ALL respondents (train + test) with discontent, cynicism_z, their intended
# party group ("party") and the party they actually voted for ("voted_party", a name).
all18 = add_discontent(model_df).assign(party=party_group(model_df["intended_party"]))
all18["voted_party"] = model_df["V163"].map(N76_PARTY_NAMES).fillna("Other")

# Same as glm(), but first removes columns that have the same value for everyone (otherwise the
# model cannot be fitted). Used in the destination analyses below.
def safe_glm(y, X):
    keep = [c for c in X.columns if c == "const" or X[c].nunique() > 1]
    return glm(y, X[keep])

# sh = all shifters (train + test).
sh = all18[all18[TARGET_COL] == 1]

# Controls used in the destination checks (sections 13, 14 and 20).
DEST_CTRL = ["age", "is_woman", "edu_class", "left_right_self", "party_id_strength"]

# dissatisfied_democracy (V240_Pre) and trust_politics (S049/S050/S056) are pre-election.
# All are z-scored on the analysis sample; distrust = reversed trust, so higher = more discontent.
print("\nMove to the PVV among shifters, PRE-election discontent (OR per SD; higher = more discontent)")
# pre = table of pre-election discontent measures (z-scores); pre_discontent = the
# mean of the two, only when both are present.
pre = pd.DataFrame(index=all18.index)
pre["dissatisfied_democracy_z"] = (all18["dissatisfied_democracy"] - all18["dissatisfied_democracy"].mean()) \
    / all18["dissatisfied_democracy"].std()
pre["distrust_politics_z"] = -(all18["trust_politics"] - all18["trust_politics"].mean()) / all18["trust_politics"].std()
pre["pre_discontent"] = pre[["dissatisfied_democracy_z", "distrust_politics_z"]].mean(axis=1) \
    .where(pre[["dissatisfied_democracy_z", "distrust_politics_z"]].notna().sum(axis=1) == 2)
# join adds the pre-election columns to the shifters by respondent (index).
sh_pre = sh.join(pre)
for label, grp_mask in [("NSC/BBB shifters", sh_pre["party"].isin(NEW_PARTIES)),
                        ("All shifters who did not intend PVV", sh_pre["party"] != "PVV")]:
    g = sh_pre[grp_mask].copy()
    g["to_pvv"] = (g["voted_party"] == "PVV").astype(int)
    print(f"  {label}: N={len(g)}, share to PVV={g['to_pvv'].mean():.3f}")
    # (a) Pre-election discontent + controls.
    d_ = g.dropna(subset=["pre_discontent"] + DEST_CTRL)
    m = glm(d_["to_pvv"], sm.add_constant(d_[["pre_discontent"] + DEST_CTRL].astype(float)))
    print(f"    (a) pre-election discontent (+ controls), N={len(d_)}: OR {np.exp(m.params['pre_discontent']):.2f} "
          f"p={m.pvalues['pre_discontent']:.4g}")
    # (b) Both together: does post-election cynicism still add something once pre-election
    # discontent is controlled?
    d_ = g.dropna(subset=["cynicism_z", "pre_discontent"] + DEST_CTRL)
    m = glm(d_["to_pvv"], sm.add_constant(d_[["cynicism_z", "pre_discontent"] + DEST_CTRL].astype(float)))
    print(f"    (b) both together (+ controls), N={len(d_)}: cynicism OR {np.exp(m.params['cynicism_z']):.2f} "
          f"p={m.pvalues['cynicism_z']:.4g} | pre-election discontent OR {np.exp(m.params['pre_discontent']):.2f} "
          f"p={m.pvalues['pre_discontent']:.4g}")


# ==============================================================================
# 14. IMMIGRATION ATTITUDES AND THE DESTINATION OF SHIFTERS (exploratory, all pre-election)
# (0) Immigration-attitude index (4 items) and immigration priority (the index is also
#     used in the shifter profiles of section 16 and the multiclass model of section 17)
# (a) Does cynicism still predict a move to the PVV once immigration attitudes are controlled?
# ==============================================================================
banner("14. IMMIGRATION ATTITUDES AND DESTINATION (exploratory)")
# is_train = True for training respondents (used to compute the scaling on the
# training set only).
is_train = model_df.index.isin(train_df.index)

# Build one immigration score from four questions and check that they fit together (Cronbach's
# alpha).
# --- (0) Immigration index: z-scores on the training set, mean of at least 3 of 4 items ---
imm_mu, imm_sd = train_df[IMMIG_ITEMS].mean(), train_df[IMMIG_ITEMS].std()
zi_tr = ((train_df[IMMIG_ITEMS] - imm_mu) / imm_sd).dropna()
k_i = len(IMMIG_ITEMS)
alpha_imm = k_i / (k_i - 1) * (1 - zi_tr.var().sum() / zi_tr.sum(axis=1).var())
print(f"Immigration index ({', '.join(IMMIG_ITEMS)}): Cronbach's alpha={alpha_imm:.3f} "
      f"(train, N={len(zi_tr)} complete on all {k_i})")

# iss = issue variables for all respondents: the immigration index (mean of >= 3 of
# the 4 z-scored items, then re-standardised on train) and immigration priority (z).
iss = pd.DataFrame(index=model_df.index)
zi = (model_df[IMMIG_ITEMS] - imm_mu) / imm_sd
iss["imm_index"] = zi.mean(axis=1).where(zi.notna().sum(axis=1) >= 3)
iss["imm_index"] = (iss["imm_index"] - iss.loc[is_train, "imm_index"].mean()) / iss.loc[is_train, "imm_index"].std()
iss["imm_priority_z"] = ((model_df["prio_immigration"] - train_df["prio_immigration"].mean())
                         / train_df["prio_immigration"].std())


# --- (a) Destination check ---
# Logit among shifters: voted PVV (1) vs. another party (0) ~ cynicism + immigration index +
# immigration priority + the five controls (OR per SD). The sample is everyone with cynicism,
# pre-election discontent, both immigration measures and the controls (the sample used when this
# check was reported).
print("\n(a) Move to the PVV among shifters: cynicism with immigration attitudes controlled (OR per SD); "
      "controls = " + ", ".join(DEST_CTRL))
sh20 = sh.join(iss).join(pre)
IMM_VARS = ["cynicism_z", "imm_index", "imm_priority_z"]
for label, grp_mask in [("NSC/BBB shifters", sh20["party"].isin(NEW_PARTIES)),
                        ("All shifters who did not intend PVV", sh20["party"] != "PVV")]:
    g = sh20[grp_mask].copy()
    g["to_pvv"] = (g["voted_party"] == "PVV").astype(int)
    g = g.dropna(subset=["cynicism_z", "pre_discontent", "imm_index", "imm_priority_z"] + DEST_CTRL)
    print(f"  {label}: N={len(g)}, share to PVV={g['to_pvv'].mean():.3f}; "
          f"r(cynicism, immigration index)={g[['cynicism_z', 'imm_index']].corr().iloc[0, 1]:.2f}")
    m = glm(g["to_pvv"], sm.add_constant(g[IMM_VARS + DEST_CTRL].astype(float)))
    print("    " + "  ".join(f"{v} OR {np.exp(m.params[v]):.2f} (p={m.pvalues[v]:.3g})" for v in IMM_VARS))

# ==============================================================================
# 15. VALIDITY AND ROBUSTNESS CHECKS (not new predictors)
# (a) Validity of the target: do measured shifters SAY they decided late? (V165, post-election)
#     + the main logit re-estimated with self-reported late deciding as the outcome
# (b) Panel: LISS vs. I&O (Sample_Group) -- cynicism effect and model performance per panel
# (c) Survey weights (Wgth_Dem, the demographic weight) -- weighted logit
# ==============================================================================
banner("15. VALIDITY AND ROBUSTNESS CHECKS (exploratory)")

WHEN = {1: "Election day", 2: "Last days", 3: "Last weeks", 4: "Few months before", 5: "Longer before"}
# V165 = self-reported moment of deciding (asked after the election), as labels and
# as a 0/1 "decided late" variable.
when = model_df["V165"].map(WHEN)
late_self = model_df["V165"].map({1: 1, 2: 1, 3: 1, 4: 0, 5: 0})       # decided in the last weeks or later

# --- (a) Target validity ---
# Cross-table of measured shifting x self-reported timing, as row percentages.
grp_lbl = model_df[TARGET_COL].map({0: "Stayed", 1: "Shifted"})
ct = pd.crosstab(grp_lbl, when).reindex(index=["Shifted", "Stayed"], columns=list(WHEN.values()))
ct_pct = ct.div(ct.sum(axis=1), axis=0)
print(f"(a) When did respondents decide (V165, post-election)? Row %, N={int(ct.values.sum())} "
      f"(missing {when.isna().mean():.1%}):")
print((ct_pct * 100).round(1).to_string())
ok_ = late_self.notna()
print(f"Self-reported late decision (last weeks or later): shifters {late_self[model_df[TARGET_COL] == 1].mean():.1%}"
      f" vs. stayers {late_self[model_df[TARGET_COL] == 0].mean():.1%}")
# Cohen's kappa: agreement between the two 0/1 measures corrected for chance
# (0 = chance level, 1 = perfect agreement).
print(f"Agreement measured shift vs. self-reported late decision: Cohen's kappa="
      f"{cohen_kappa_score(model_df.loc[ok_, TARGET_COL], late_self[ok_]):.3f}")

# Re-run the main logit with the self-reported outcome instead of the measured shift,
# on the same respondents.
cc21 = train_df.assign(late_self=late_self).dropna(subset=baseline_cols + ["late_self"])
X21 = logit_design(cc21)
print(f"\nCynicism with two outcomes (logit, main controls, train, same N={len(cc21)}; cynicism on its 0-1 scale):")
for label, yv in [("Measured shift (main target)", cc21[TARGET_COL]), ("Self-reported late decision", cc21["late_self"])]:
    m = glm(yv, X21)
    print(f"  {label:<30} rate={yv.mean():.3f}  cynicism b={m.params[CYN]:+.3f} p={m.pvalues[CYN]:.4f}")

# (b) Comparing the LISS and I&O panels: cynicism effect and model performance.
# Sample_Group codes 1-2 are LISS sub-samples and 3-5 are I&O sub-samples.
panel = model_df["Sample_Group"].map({1: "LISS", 2: "LISS", 3: "I&O", 4: "I&O", 5: "I&O"})
print(f"\n(b) Panel (Sample_Group): " + ", ".join(f"{k}={v}" for k, v in panel.value_counts(dropna=False).items()))
if panel.nunique() < 2:
    print("  Only one panel in the analysis sample -- skipped.")
else:
    # Main logit fitted separately in each panel (io = 1 for I&O respondents).
    ccp = train_df.assign(io=(panel.loc[train_df.index] == "I&O").astype(float)
                          .where(panel.loc[train_df.index].notna())).dropna(subset=baseline_cols + ["io"])
    print(f"Logit per panel (train, N={len(ccp)}):")
    for pn in ["LISS", "I&O"]:
        g = ccp[ccp["io"] == (pn == "I&O")]
        m = safe_glm(g[TARGET_COL], logit_design(g))
        print(f"  {pn:<5} N={len(g):<5} cynicism b={m.params[CYN]:+.3f} SE={m.bse[CYN]:.3f} p={m.pvalues[CYN]:.4f}")
    # Score the final XGBoost separately on the LISS and the I&O test respondents.
    pt = panel.loc[test_df.index].to_numpy()
    print("Final XGBoost model on the test set, per panel:")
    for pn in ["LISS", "I&O"]:
        mk = pt == pn
        s_ = scores(y_test.to_numpy()[mk], final_proba[mk], final_thr)
        print(f"  {pn:<5} N={mk.sum():<4} shift rate={y_test.to_numpy()[mk].mean():.3f}  "
              + "  ".join(f"{k}={v:.3f}" for k, v in s_.items()))

# --- (c) Survey weights ---
# Wgth_Dem is the demographic weight. (Wgth_Total is not used: it also weights on the 2023 vote,
# which is part of the outcome.)
print("\n(c) Survey weights (normalised to mean 1 in each sample; robust HC1 standard errors)")
for wname in ["Wgth_Dem"]:
    w_all = model_df[wname]
    okw = w_all.notna()
    print(f"  {wname}: shift rate unweighted={model_df.loc[okw, TARGET_COL].mean():.3f}, "
          f"weighted={np.average(model_df.loc[okw, TARGET_COL], weights=w_all[okw]):.3f}; "
          f"weight range {w_all.min():.2f}-{w_all.max():.2f}")
    # Weights rescaled to mean 1, so the effective sample size stays the same.
    # var_weights weights each respondent's contribution to the likelihood;
    # cov_type="HC1" gives robust standard errors, which are needed with weights.
    ccw = train_df.dropna(subset=baseline_cols + [wname])
    Xw = logit_design(ccw)
    ww = ccw[wname] / ccw[wname].mean()
    for lab, wts in [("unweighted", None), ("weighted", ww)]:
        kw = {} if wts is None else {"var_weights": wts}
        m = sm.GLM(ccw[TARGET_COL], Xw, family=sm.families.Binomial(), **kw).fit(cov_type="HC1")
        print(f"    {lab:<11} N={len(ccw)}  cynicism b={m.params[CYN]:+.3f} SE={m.bse[CYN]:.3f} p={m.pvalues[CYN]:.4f}")


# ==============================================================================
# 16. TYPES OF SHIFTERS: WHERE DID THEY GO, AND HOW DO THEY DIFFER? (exploratory)
# Every shifter is grouped by the bloc of the party they actually voted for, and each group's
# profile (mean in SD units) is compared with the stayers. (a) Group sizes, origin x destination
# table and profiles; (b) where shifters who intended NSC/BBB went, compared with other shifters.
# The tests of whether cynicism predicts the direction of a shift are in section 19.
# All respondents are used (as in section 13): the groups are small and the aim is explanatory.
# ==============================================================================
banner("16. TYPES OF SHIFTERS BY DESTINATION (exploratory)")
# Party name -> bloc. Parties not listed (e.g. SGP, FvD, DENK) become "other party".
BLOC_OF = {"PVV": "PVV",
           "VVD": "centre-right", "CDA": "centre-right", "JA21": "centre-right",
           "NSC": "NSC/BBB", "BBB": "NSC/BBB",
           "GL-PvdA": "left", "SP": "left", "PvdD": "left", "D66": "left", "Volt": "left"}
GROUP_ORDER = ["Stayed", "To PVV", "To centre-right", "To NSC/BBB", "To left", "To other party"]

# df22 = all respondents with all variables needed below. "group" = Stayed for
# stayers, or "To <bloc of the party voted for>" for shifters. "origin" = bloc of the
# intended party.
df22 = all18.join(pre[["pre_discontent"]]).join(iss[["imm_index"]])
dest_bloc = df22["voted_party"].map(BLOC_OF).fillna("other party")
df22["group"] = np.where(df22[TARGET_COL] == 1, "To " + dest_bloc, "Stayed")
df22["origin"] = model_df["intended_party"].map(BLOC_OF).fillna("other party")
groups22 = [g for g in GROUP_ORDER if (df22["group"] == g).any()]

# --- (a) Who are they? Group sizes, where they came from, and their profile ---
n_sh = int(df22[TARGET_COL].sum())
sizes = df22["group"].value_counts().reindex(groups22)
print("(a) Group sizes (all respondents):")
for g, n_ in sizes.items():
    extra = "" if g == "Stayed" else f"  ({n_ / n_sh:.1%} of the {n_sh} shifters)"
    print(f"  {g:<16} n={n_:<5}{extra}")
# Origin x destination table for shifters (counts), saved as a CSV.
od = pd.crosstab(df22.loc[df22[TARGET_COL] == 1, "origin"], df22.loc[df22[TARGET_COL] == 1, "group"])
od = od.reindex(columns=[g for g in groups22 if g != "Stayed"], fill_value=0)
print("\nShifters: intended bloc (rows) x destination group (columns), counts:")
print(od.to_string())
od.to_csv("shifter_types_origin_destination.csv")
print("Saved shifter_types_origin_destination.csv")

# Label -> variable for the group profiles.
PROFILE = {"Political cynicism": "cynicism_z",
           "Pre-election discontent": "pre_discontent",
           "Populist attitudes": "populism",
           "Immigration: restrictive": "imm_index",
           "Left-right (higher = right)": "left_right_self",
           "Climate: go further": "issue_climate",
           "Party ID strength": "party_id_strength",
           "PTV margin of intended party": "ptv_margin",
           "Education (1-3)": "edu_class"}
prof_raw = df22[list(PROFILE.values())].astype(float)
prof_z = (prof_raw - prof_raw.mean()) / prof_raw.std()           # SD units vs. all respondents
# Mean z-score per group; .T transposes so variables are rows and groups columns.
prof_table = prof_z.groupby(df22["group"]).mean().reindex(groups22).T
prof_table.index = list(PROFILE.keys())
sh_mask = df22[TARGET_COL] == 1          # True for shifters
print("\nProfile per group: mean in SD units (0 = average respondent; positive = higher):")
print(prof_table.round(2).to_string())


# --- (b) Shifters who intended NSC/BBB vs. shifters who intended another party ---
# Most shifters came from NSC/BBB. Where did they go, compared with shifters who intended
# another party? (Destination mix, row percentages.)
print("\n(b) Shifters who intended NSC/BBB vs. shifters who intended another party")
# from_nb / from_ot: shifters who intended NSC/BBB vs. shifters who intended another
# party.
from_nb = sh_mask & (df22["origin"] == "NSC/BBB")
from_ot = sh_mask & (df22["origin"] != "NSC/BBB")
print(f"  n: from NSC/BBB={int(from_nb.sum())}, from other parties={int(from_ot.sum())}")
orig_lbl = pd.Series(np.where(from_nb, "from NSC/BBB", "from other"), index=df22.index)[sh_mask]
print("  Destination (row %):")
print((pd.crosstab(orig_lbl, df22.loc[sh_mask, "group"], normalize="index") * 100).round(1).to_string())


# ==============================================================================
# 17. TYPES OF SHIFTERS: MULTICLASS XGBOOST WITH SHAP PER TYPE (exploratory)
# Instead of shifted yes/no, the model predicts WHERE someone ended up: stayed, or shifted to
# the PVV, the centre-right, NSC/BBB, the left or another party. Same train/test split and the
# same predictors as the main model, plus issue positions (destination is about content).
# 'To other party' is left out: too small (about 12 test respondents) for a stable model.
# Classes are weighted (balanced) because the stayers are by far the largest group. SHAP then
# shows, per type, which variables push someone towards that type.
# ==============================================================================
banner("17. TYPES OF SHIFTERS: MULTICLASS XGBOOST")
MC_EXTRA = ["issue_eu", "issue_income", "issue_climate"]
# Classes 0-4: Stayed, To PVV, To centre-right, To NSC/BBB, To left. pd.Categorical
# gives code -1 to groups not in the list (To other party), which are then left out.
mc_classes = [g for g in groups22 if g != "To other party"]
y_mc = pd.Series(pd.Categorical(df22["group"], categories=mc_classes).codes, index=df22.index)
in_mc = y_mc >= 0   # code -1 = left-out group
# Same features as the main XGBoost plus three issue positions and the immigration
# index; same train/test respondents (minus the left-out group).
X_mc_tr = pd.concat([X_train, train_df[MC_EXTRA], iss.loc[train_df.index, ["imm_index"]]], axis=1)
X_mc_te = pd.concat([X_test, test_df[MC_EXTRA], iss.loc[test_df.index, ["imm_index"]]], axis=1)
X_mc_tr, X_mc_te = X_mc_tr[in_mc.loc[X_mc_tr.index]], X_mc_te[in_mc.loc[X_mc_te.index]]
y_mc_tr, y_mc_te = y_mc.loc[X_mc_tr.index], y_mc.loc[X_mc_te.index]
print("Class sizes, train / test: " + ", ".join(
    f"{g}={(y_mc_tr == i).sum()}/{(y_mc_te == i).sum()}" for i, g in enumerate(mc_classes)))

# Multiclass XGBoost: "multi:softprob" outputs one probability per class (they add
# up to 1); "mlogloss" is the multiclass version of the log loss.
def make_xgb_mc(**params):
    return xgb.XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                             random_state=RANDOM_STATE, missing=np.nan, **params)

# Tuning: random search on the training folds (macro-F1 = every type counts equally).
# "balanced" weights: each class gets total weight proportional to 1 / its size, so
# the large stayer class does not dominate. Passed as sample_weight when fitting.
w_mc_tr = compute_sample_weight("balanced", y_mc_tr)
mc_search = RandomizedSearchCV(make_xgb_mc(), param_dist, n_iter=20, scoring="f1_macro", cv=cv,
                               random_state=RANDOM_STATE, n_jobs=-1).fit(X_mc_tr, y_mc_tr, sample_weight=w_mc_tr)
print(f"Random search: CV macro-F1={mc_search.best_score_:.3f}  {mc_search.best_params_}")
mc_model = make_xgb_mc(**mc_search.best_params_).fit(X_mc_tr, y_mc_tr, sample_weight=w_mc_tr)
# Predicted class = the class with the highest probability.
mc_pred = mc_model.predict(X_mc_te)
# Benchmark: guess a class at random with probabilities equal to the class shares in
# the training set. A useful model should clearly beat this.
naive = np.random.default_rng(RANDOM_STATE).choice(len(mc_classes), size=len(y_mc_te),
                                                   p=np.bincount(y_mc_tr, minlength=len(mc_classes)) / len(y_mc_tr))
print(f"\nTest set (N={len(y_mc_te)}): macro-F1={f1_score(y_mc_te, mc_pred, average='macro'):.3f}  "
      f"balanced accuracy={balanced_accuracy_score(y_mc_te, mc_pred):.3f}  "
      f"| random guess by class share: macro-F1={f1_score(y_mc_te, naive, average='macro'):.3f}  "
      f"balanced accuracy={balanced_accuracy_score(y_mc_te, naive):.3f}")
print(classification_report(y_mc_te, mc_pred, labels=range(len(mc_classes)), target_names=mc_classes,
                            zero_division=0))
cm_mc = pd.DataFrame(confusion_matrix(y_mc_te, mc_pred, labels=range(len(mc_classes))),
                     index=[f"true {g}" for g in mc_classes], columns=[f"pred {g}" for g in mc_classes])
print("Confusion matrix (test):\n" + cm_mc.to_string())

# SHAP per type. Newer shap versions return (respondents, features, classes); older ones a list.
sv_mc = shap.TreeExplainer(mc_model).shap_values(X_mc_te)
sv_mc = np.stack(sv_mc, axis=-1) if isinstance(sv_mc, list) else np.asarray(sv_mc)
# Mean |SHAP| per feature (rows) and class (columns): how much each feature matters
# for predicting each type. top_mc = the 15 features with the highest value for any type.
imp_mc = pd.DataFrame(np.abs(sv_mc).mean(axis=0), index=X_mc_te.columns, columns=mc_classes)
top_mc = imp_mc.max(axis=1).sort_values(ascending=False).index[:15]
print("\nMean |SHAP| per type (top 15 features by their largest value):")
print(imp_mc.loc[top_mc].round(4).to_string())

# Direction: does a higher value push TOWARDS (+) or AWAY from (-) a type? Spearman correlation
# between the feature value and its SHAP value for that type (test set, respondents with a value).
DIR_VARS = [CYN, "populism", "dissatisfied_democracy", "imm_index", "left_right_self", "issue_eu",
            "ptv_margin", "party_id_strength", "age", "edu_class"]
dir_tab = pd.DataFrame({g: {v: stats.spearmanr(X_mc_te[v], sv_mc[:, X_mc_te.columns.get_loc(v), i],
                                               nan_policy="omit")[0] for v in DIR_VARS}
                        for i, g in enumerate(mc_classes)})
print("\nDirection per type (Spearman r between value and SHAP; + = higher value pushes towards that type):")
print(dir_tab.round(2).to_string())

# Two heatmaps side by side: importance (left) and direction (right).
fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
for ax, tab, title, cmap, fmt in [(axes[0], imp_mc.loc[top_mc], "Mean |SHAP| per type", "Blues", "{:.3f}"),
                                  (axes[1], dir_tab, "Direction (Spearman r, value vs. SHAP)", "RdBu_r", "{:+.2f}")]:
    vmax = np.nanmax(np.abs(tab.values))
    im = ax.imshow(tab.values, cmap=cmap, vmin=0 if cmap == "Blues" else -vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(tab.shape[1]))
    ax.set_xticklabels(tab.columns, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(tab.shape[0]))
    ax.set_yticklabels(tab.index, fontsize=8)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.5,
                        color="white" if abs(v) > 0.6 * vmax else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title, fontsize=10)
fig.suptitle("Types of shifters: what drives each destination (multiclass XGBoost, test set)", fontsize=11)
savefig("shifter_types_multiclass_shap.png")

# ==============================================================================
# 18. PRE-ELECTION PTV OF THE DESTINATION (exploratory)
# Before the election, everyone rated how likely they were to ever vote for each party (PTV).
# Did shifters move to a party they already liked (their second choice)?
# ==============================================================================
banner("18. PTV OF THE DESTINATION (exploratory)")

# PTV for every party (columns named after the party), for all respondents, plus the
# names of the intended and the voted-for party.
ptv_all = pd.DataFrame({N76_PARTY_NAMES[code]: model_df[var].where(model_df[var].between(1, 10))
                        for code, var in PTV_VARS.items()})
intended_name = model_df["N76"].map(N76_PARTY_NAMES)
voted_name = model_df["V163"].map(N76_PARTY_NAMES)
is_sh = model_df[TARGET_COL] == 1

# --- (a) PTV of the party shifters actually voted for ---
# dest_ptv: for each respondent, their pre-election PTV for the party they actually
# voted for (looked up row by row: respondent i, column = voted party).
dest_ptv = pd.Series([ptv_all.at[i, p] if pd.notna(p) and p in ptv_all.columns else np.nan
                      for i, p in voted_name.items()], index=model_df.index)
alt_ptv = ptv_all.copy()
for p_ in alt_ptv.columns:
    alt_ptv.loc[intended_name == p_, p_] = np.nan          # leave out the intended party
second = (dest_ptv == alt_ptv.max(axis=1)) & dest_ptv.notna()  # ties count as second choice
a_ = is_sh & dest_ptv.notna() & model_df["ptv_intended"].notna()
print(f"(a) Shifters with PTV for both parties: N={a_.sum()} of {is_sh.sum()}")
print(f"  mean PTV of the intended party={model_df.loc[a_, 'ptv_intended'].mean():.2f}, "
      f"of the party actually voted for={dest_ptv[a_].mean():.2f}")
print(f"  voted for a party rated >= 7 beforehand: {(dest_ptv[a_] >= 7).mean():.1%}; "
      f"voted for their (joint) second choice: {second[a_].mean():.1%}")
print("  by destination group (share to their second choice):")
print(pd.DataFrame({"n": a_.groupby(df22["group"]).sum(),
                    "second_choice": second[a_].groupby(df22.loc[a_, "group"]).mean(),
                    "mean_ptv_destination": dest_ptv[a_].groupby(df22.loc[a_, "group"]).mean()})
      .reindex([g for g in groups22 if g != "Stayed"]).round(3).to_string())


# ==============================================================================
# 19. DOES CYNICISM PREDICT THE DIRECTION OF SHIFTING? (full main-model controls)
# The yes/no model finds no cynicism effect. Sections 16-18 suggest this hides opposite effects:
# cynicism pushes towards the PVV and away from the left. Here this is tested with ALL main-model
# controls (PTV, switched since 2021, populism, dissatisfaction, ...), on all respondents with
# complete data (explanatory, as in section 16). Cynicism in SD units.
# (a) One logit per destination: shifted to X vs. stayed
# (b) Shifters only, multinomial logit: does cynicism distinguish the destinations at all?
#     Likelihood-ratio test with vs. without cynicism.
# (c) By origin: the cynicism effect on shifting (yes/no) within each intended bloc, plus a
#     likelihood-ratio test of whether it differs between blocs.
# ==============================================================================
banner("19. CYNICISM AND THE DIRECTION OF SHIFTING (exploratory)")
DEST4 = ["To PVV", "To centre-right", "To NSC/BBB", "To left"]
# Complete cases on all main-model variables. X19 = full main-model design, X19_base
# = Proulx variables only; in both, cynicism is replaced by its z-score.
c19 = df22.dropna(subset=baseline_cols + ["cynicism_z"])
X19 = pd.concat([logit_design(c19).drop(columns=CYN), c19[["cynicism_z"]].astype(float)], axis=1)
X19_base = pd.concat([logit_design(c19, cols=BASE_NUMERIC_COLS).drop(columns=CYN),
                      c19[["cynicism_z"]].astype(float)], axis=1)
print(f"Complete cases: N={len(c19)}; " + ", ".join(f"{g}={(c19['group'] == g).sum()}" for g in ["Stayed"] + DEST4))

# --- (a) Per destination vs. stayers ---
print("\n(a) Shifted to X vs. stayed; cynicism OR per SD (95% CI):")
for g in DEST4:
    # Keep the stayers and the shifters to destination g; outcome = 1 for those
    # shifters. Fit with both sets of controls and print the cynicism OR and CI.
    d = c19[c19["group"].isin(["Stayed", g])]
    y_ = (d["group"] == g).astype(int)
    for spec, X_ in [("Proulx controls", X19_base), ("Full main model", X19)]:
        m = safe_glm(y_, X_.loc[d.index])
        lo, hi = np.exp(m.conf_int().loc["cynicism_z"])
        print(f"  {g:<16} {spec:<16} N={len(d):<5} n={y_.sum():<4} OR={np.exp(m.params['cynicism_z']):.2f} "
              f"[{lo:.2f}, {hi:.2f}] p={m.pvalues['cynicism_z']:.4g}")

# --- (b) Shifters only: does cynicism distinguish destinations? ---
# Shifters only. Constant columns are removed (they would make the model unfittable).
# The multinomial logit is fitted with and without cynicism; the LR test (df = number
# of destinations - 1) shows whether cynicism helps to tell the destinations apart.
s19 = c19[c19["group"].isin(DEST4)]
Xs = X19.loc[s19.index]
Xs = Xs[[c for c in Xs.columns if c == "const" or Xs[c].nunique() > 1]]
ys = pd.Categorical(s19["group"], categories=DEST4).codes
fit = lambda X_: sm.MNLogit(ys, X_).fit(method="bfgs", maxiter=5000, disp=False)
m_with, m_without = fit(Xs), fit(Xs.drop(columns="cynicism_z"))
lr19 = 2 * (m_with.llf - m_without.llf)
print(f"\n(b) Shifters only (N={len(s19)}), multinomial logit with all main-model controls, reference = To PVV:")
print(f"  LR test, cynicism distinguishes destinations: chi2={lr19:.2f}, df={len(DEST4) - 1}, "
      f"p={stats.chi2.sf(lr19, len(DEST4) - 1):.4g}")
for j, g in enumerate(DEST4[1:]):
    b, se = m_with.params.loc["cynicism_z"].iloc[j], m_with.bse.loc["cynicism_z"].iloc[j]
    print(f"  {g:<16} vs. To PVV: cynicism OR={np.exp(b):.2f} p={m_with.pvalues.loc['cynicism_z'].iloc[j]:.4g}")
if not (m_with.mle_retvals.get("converged", True) and m_without.mle_retvals.get("converged", True)):
    print("  WARNING: a multinomial logit did not converge")

# --- (c) By origin (intended bloc) ---
print("\n(c) Shift (yes/no) ~ cynicism + all main-model controls, within each intended bloc:")
for b_ in ["NSC/BBB", "left", "centre-right", "PVV", "other party"]:
    d = c19[c19["origin"] == b_]
    if d[TARGET_COL].sum() < 30:
        print(f"  {b_:<13} N={len(d):<5} shifters={int(d[TARGET_COL].sum())} (too few shifters, skipped)")
        continue
    m = safe_glm(d[TARGET_COL], X19.loc[d.index])
    print(f"  {b_:<13} N={len(d):<5} shifters={int(d[TARGET_COL].sum()):<4} OR={np.exp(m.params['cynicism_z']):.2f} "
          f"p={m.pvalues['cynicism_z']:.4g}")
# Origin dummies (left = reference) and their products with cynicism. Comparing the
# model with and without these products tests whether the cynicism effect differs
# between intended blocs.
odum = pd.get_dummies(c19["origin"], prefix="origin").drop(columns="origin_left").astype(float)
X_o = pd.concat([X19, odum], axis=1)
X_oi = pd.concat([X_o, odum.mul(c19["cynicism_z"], axis=0).add_suffix("_x_cyn")], axis=1)
m_o, m_oi = safe_glm(c19[TARGET_COL], X_o), safe_glm(c19[TARGET_COL], X_oi)
lr_o, df_o = 2 * (m_oi.llf - m_o.llf), odum.shape[1]
print(f"  LR test, cynicism effect differs between intended blocs: chi2={lr_o:.2f}, df={df_o}, "
      f"p={stats.chi2.sf(lr_o, df_o):.4g}")


# ==============================================================================
# 20. HOW DID EACH TYPE OF SHIFTER MOVE? (descriptive, exploratory)
# One table with one row per destination group, describing HOW the shifters moved:
#   - PTV change: pre-election PTV of the party voted for minus that of the intended party
#     (negative = a 'downgrade' to a party they liked less, e.g. strategic voting)
#   - leader change: sympathy for the leader of the party voted for minus the intended party's leader
#   - decision timing: share who say they decided a few months before the election or earlier
#   - returners: share who voted for the party they had voted for in 2021
# plus mean cynicism (SD units) for reference. Purely descriptive: no tests per variable.
# One test is kept: does cynicism predict a move to the PVV among 'new movers' (shifters who did
# not return to their 2021 party)? This checks that the PVV result is not only about returners.
# ==============================================================================
banner("20. HOW DID EACH TYPE OF SHIFTER MOVE? (exploratory)")
DEST5 = [g for g in groups22 if g != "Stayed"]

# PTV change; down = 1 if they voted for a party they had rated lower than the intended one.
ptv_diff = (dest_ptv - model_df["ptv_intended"]).where(is_sh)
down = (ptv_diff < 0).astype(float).where(ptv_diff.notna())

# Sympathy (0-10) for every party leader, one column per party; then, per respondent, the
# sympathy for the leader of the intended party and of the party voted for.
lead_all = pd.DataFrame({N76_PARTY_NAMES[c]: model_df[v].where(model_df[v].between(0, 10))
                         for c, v in LEADER_VARS.items()})


def leader_of(names):
    return pd.Series([lead_all.at[i, p_] if pd.notna(p_) and p_ in lead_all.columns else np.nan
                      for i, p_ in names.items()], index=names.index)


lead_diff = (leader_of(voted_name) - leader_of(intended_name)).where(is_sh)

# early = 1 if they say they decided a few months before or longer (V165 codes 4-5).
early = model_df["V165"].isin([4, 5]).astype(float).where(model_df["V165"].between(1, 5))

# returner = voted for their 2021 party; new mover = 2021 party known but different;
# respondents without a known 2021 vote are left out of the returner share.
party21 = model_df["party_2021"].map(N76_PARTY_NAMES)
mover = pd.Series(np.select([party21.notna() & (voted_name == party21), party21.notna()],
                            ["returner", "new mover"], default="unknown"), index=model_df.index).where(is_sh)
returner = (mover == "returner").astype(float).where(mover.isin(["returner", "new mover"]))

# One table: mean of each measure per destination group (shifters only) + group size.
grp = df22.loc[is_sh, "group"]
move_tab = pd.DataFrame({"n": grp.value_counts(),
                         "cynicism (SD)": df22.loc[is_sh, "cynicism_z"].groupby(grp).mean(),
                         "PTV change": ptv_diff[is_sh].groupby(grp).mean(),
                         "share downgrade": down[is_sh].groupby(grp).mean(),
                         "leader change": lead_diff[is_sh].groupby(grp).mean(),
                         "share decided months before": early[is_sh].groupby(grp).mean(),
                         "share returners": returner[is_sh].groupby(grp).mean()}).reindex(DEST5)
print("How each type of shifter moved (means per destination group):")
print(move_tab.round(2).to_string())
move_tab.round(3).to_csv("shifter_types_how_they_moved.csv")
print("Saved shifter_types_how_they_moved.csv")
ok = ptv_diff.notna()
print(f"All shifters with both PTVs (N={int(ok.sum())}): voted for a party rated at least as high as the "
      f"intended one: {(ptv_diff[ok] >= 0).mean():.1%}")

# Does cynicism predict a move to the PVV for new movers too (i.e. not only through returning)?
# Shifters who intended the PVV are left out (they cannot move TO the PVV).
known = is_sh & mover.isin(["returner", "new mover"])
g_e = df22[known & (df22["origin"] != "PVV")].dropna(subset=["cynicism_z"] + DEST_CTRL)
g_e = g_e[mover.loc[g_e.index] == "new mover"]
m_e = glm((g_e["group"] == "To PVV").astype(int), sm.add_constant(g_e[["cynicism_z"] + DEST_CTRL].astype(float)))
print(f"New movers only (not intending PVV, N={len(g_e)}): move to PVV ~ cynicism + controls: "
      f"OR={np.exp(m_e.params['cynicism_z']):.2f} p={m_e.pvalues['cynicism_z']:.4g}")
