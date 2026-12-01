"""
DPES 2023 late-decider thesis -- exploratory data analysis for the main model.

Uses the same data preparation as the models (load_and_prepare), so every variable here is
exactly the one the models see. Descriptives use the full analysis sample (everyone whose
shifting status is known); nothing in this script is used to choose model settings.

  1. Sample and class balance
  2. Missingness per model variable and complete-case sample
  3. Descriptives: shifters vs. stayers (with tests)
  4. Distributions of cynicism and the new main-model variables
  5. Correlations between the predictors
  6. Shift rate by level of the key predictors
  7. Cynicism x age: shift rate by cynicism tertile within age band
  8. Reliability of the scales (cynicism, populism) and where shifters went

Run from the DPES folder (where DPES2023DATASET.sav is): python scripts/eda.py
"""
from helpers import *  # imports, settings, variable lists, load_and_prepare

# Readable labels for the figures and printed tables (variable name -> label).
# NICE.get(c, c) is used below: it returns the label if there is one, otherwise
# the variable name itself.
NICE = {CYN: "Political cynicism", "age": "Age", "political_interest_reversed": "Political interest",
        "urbanization": "Urbanisation (1 = very urban)", "is_woman": "Woman", "edu_class": "Education (1-3)",
        "income_class": "Income (1-3)", "social_media_use": "Social media use",
        "leader_program_importance": "Leader vs. programme", "party_id_strength": "Party ID strength",
        "left_right_self": "Left-right (0-10)", "leader_sympathy_own_party": "Sympathy own leader",
        "ptv_intended": "PTV intended party", "ptv_margin": "PTV margin over best alternative",
        "switched_since_2021": "Switched since 2021",
        "populism": "Populist attitudes", "dissatisfied_democracy": "Dissatisfied with democracy"}

# Cronbach's alpha: how consistently a set of items measures one construct.
# Formula: k/(k-1) * (1 - sum of item variances / variance of the total score),
# where k = number of items. Uses complete cases only (dropna). Returns alpha
# and the number of respondents it was computed on.
def cronbach(items):
    items = items.dropna()
    k = items.shape[1]
    return k / (k - 1) * (1 - items.var().sum() / items.sum(axis=1).var()), len(items)

# ==============================================================================
# 1. SAMPLE AND CLASS BALANCE
# ==============================================================================
banner("1. SAMPLE AND CLASS BALANCE")
df_clean, norm_cols = load_and_prepare("DPES2023DATASET.sav")
# Keep everyone whose shifting status is known; y = the target (1 = shifter).
model_df = df_clean.dropna(subset=[TARGET_COL]).copy()
y = model_df[TARGET_COL]
print(f"Respondents in the file: {len(df_clean)}; with known shifting status: {len(model_df)}")
print(f"Shifters: {int(y.sum())} ({y.mean():.1%})  Stayers: {int((y == 0).sum())} ({1 - y.mean():.1%})")

# Bar chart of stayers vs. shifters, with the count and share written above
# each bar. reindex([0, 1]) makes sure stayers come first.
fig, ax = plt.subplots(figsize=(4.5, 4))
counts = y.value_counts().reindex([0, 1])
ax.bar(["Stayed", "Shifted"], counts, color=["#9aa7c7", "#1f3b8c"])
for i, n_ in enumerate(counts):
    ax.text(i, n_, f"{n_}\n({n_ / len(y):.0%})", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, counts.max() * 1.18)
ax.set_ylabel("Respondents")
ax.set_title("Class balance of the target")
savefig("eda_class_balance.png")

# ==============================================================================
# 2. MISSINGNESS
# ==============================================================================
banner("2. MISSINGNESS")
# All model variables (NUMERIC_COLS[1:] skips cynicism, which is already first).
# .isna().mean() = share of missing values per column.
model_vars = [CYN, "age"] + NUMERIC_COLS[1:] + ["marital_status", "religion"]
miss = model_df[model_vars].isna().mean().sort_values(ascending=False)
print("Share missing per model variable (analysis sample):\n" + miss.round(3).to_string())
# Complete cases = respondents with no missing value on any variable of the model.
# cc_old: the Proulx et al. variables only; cc_new: with the five new variables.
# These are the respondents the logit can use (it cannot handle missing values).
cc_old = model_df.dropna(subset=[CYN, "age_band"] + CONTROL_COLS)
cc_new = model_df.dropna(subset=[CYN, "age_band"] + CONTROL_COLS + NEW_MAIN_COLS)
print(f"\nComplete cases: Proulx et al. variables N={len(cc_old)} (shift rate {cc_old[TARGET_COL].mean():.3f}); "
      f"with the new variables N={len(cc_new)} (shift rate {cc_new[TARGET_COL].mean():.3f})")
# Are the dropped respondents different? kept = True for complete cases.
# Chi-square test on the 2x2 table kept/dropped x shifted/stayed tests whether
# the shift rate differs between the two groups.
kept = model_df.index.isin(cc_new.index)
chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(kept, y))
print(f"Shift rate, complete vs. dropped: {y[kept].mean():.3f} vs. {y[~kept].mean():.3f} (chi2={chi2:.2f}, p={p:.4f})")
print("Who is dropped? Means, complete cases vs. dropped:")
print(pd.DataFrame({"complete": model_df.loc[kept, [CYN, "age", "edu_class", "political_interest_reversed"]].mean(),
                    "dropped": model_df.loc[~kept, [CYN, "age", "edu_class", "political_interest_reversed"]].mean()})
      .round(3).to_string())

# Horizontal bar chart of missingness; [::-1] reverses the order so the most
# missing variable is at the top. New main-model variables are coloured red.
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.barh([NICE.get(c, c) for c in miss.index][::-1], miss.values[::-1],
        color=["#d62728" if c in NEW_MAIN_COLS else "#1f77b4" for c in miss.index][::-1])
ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel("Share missing (red = new in the main model)")
ax.set_title("Missingness per model variable")
savefig("eda_missingness.png")

# ==============================================================================
# 3. DESCRIPTIVES: SHIFTERS VS. STAYERS
# ==============================================================================
banner("3. DESCRIPTIVES: SHIFTERS VS. STAYERS")
# For every numeric variable: overall mean/SD/min/max, the mean for shifters (a)
# and stayers (b), a Welch t-test (t-test that does not assume equal variances)
# and Cohen's d (difference in means divided by the pooled SD = effect size).
num = [CYN, "age"] + NUMERIC_COLS[1:]
rows = []
for c in num:
    a, b = model_df.loc[y == 1, c].dropna(), model_df.loc[y == 0, c].dropna()
    t, p_t = stats.ttest_ind(a, b, equal_var=False)
    pooled = np.sqrt((a.var() + b.var()) / 2)
    rows.append({"variable": NICE.get(c, c), "n": int(model_df[c].notna().sum()),
                 "mean": model_df[c].mean(), "sd": model_df[c].std(), "min": model_df[c].min(),
                 "max": model_df[c].max(), "mean_shifters": a.mean(), "mean_stayers": b.mean(),
                 "cohens_d": (a.mean() - b.mean()) / pooled, "p (Welch t)": p_t})
desc = pd.DataFrame(rows).set_index("variable")
print(desc.round(3).to_string())
desc.round(4).to_csv("eda_descriptives.csv")
print("Saved eda_descriptives.csv")
# The two categorical variables: shift rate per category, and a chi-square test
# of whether the shift rate differs between categories.
for c in ["marital_status", "religion"]:
    ct = pd.crosstab(model_df[c], y)
    chi2, p, _, _ = stats.chi2_contingency(ct)
    print(f"\n{c}: shift rate per category (chi2={chi2:.2f}, p={p:.4f})")
    print(model_df.groupby(c)[TARGET_COL].agg(n="count", shift_rate="mean").round(3).to_string())

# ==============================================================================
# 4. DISTRIBUTIONS
# ==============================================================================
banner("4. DISTRIBUTIONS")
# One panel per variable (cynicism + the five new ones), stayers and shifters
# overlaid. density=True scales the histograms to the same area, so groups of
# different size can be compared. Binary variables (<= 2 values) are shown as
# side-by-side bars of the share No/Yes instead of a histogram.
dist_vars = [CYN] + NEW_MAIN_COLS
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, c in zip(axes.flat, dist_vars):
    for val, lab, col in [(0, "Stayed", "#9aa7c7"), (1, "Shifted", "#1f3b8c")]:
        x = model_df.loc[y == val, c].dropna()
        if x.nunique() <= 2:
            ax.bar([0 + 0.4 * val, 1 + 0.4 * val], [(x == 0).mean(), (x == 1).mean()], width=0.4,
                   color=col, label=lab)
            ax.set_xticks([0.2, 1.2])
            ax.set_xticklabels(["No", "Yes"])
        else:
            ax.hist(x, bins=min(20, x.nunique()), density=True, alpha=0.55, color=col, label=lab)
    ax.set_title(NICE[c], fontsize=10)
axes.flat[0].legend(fontsize=8)
fig.suptitle("Distributions by group (density; binary variables as shares)")
savefig("eda_distributions.png")

# ==============================================================================
# 5. CORRELATIONS
# ==============================================================================
banner("5. CORRELATIONS")
# Spearman (rank) correlations: robust to skewed and ordinal variables, which
# most survey items are. Then list every pair with |rho| >= 0.4 (possible overlap, moderate correlation).
corr = model_df[num].corr(method="spearman")
print("Spearman correlations with cynicism:\n" + corr[CYN].drop(CYN).sort_values().round(3).to_string())
high = [(a, b, corr.loc[a, b]) for i, a in enumerate(num) for b in num[i + 1:] if abs(corr.loc[a, b]) >= 0.4]
print("\nPairs with |rho| >= 0.4:")
for a, b, r in sorted(high, key=lambda t: -abs(t[2])):
    print(f"  {NICE.get(a, a):<34} {NICE.get(b, b):<34} rho={r:+.3f}")
# Heatmap of the correlation matrix (red = positive, blue = negative), with the
# value printed in every cell (white text on dark cells for readability).
fig, ax = plt.subplots(figsize=(11, 9.5))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
labels = [NICE.get(c, c) for c in num]
ax.set_xticks(range(len(num)))
ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(num)))
ax.set_yticklabels(labels, fontsize=8)
for i in range(len(num)):
    for j in range(len(num)):
        ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=6,
                color="white" if abs(corr.iat[i, j]) > 0.5 else "black")
fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman rho")
ax.set_title("Correlations between the main-model predictors")
savefig("eda_correlations.png")

# ==============================================================================
# 6. SHIFT RATE BY LEVEL OF THE KEY PREDICTORS
# ==============================================================================
banner("6. SHIFT RATE BY PREDICTOR LEVEL")
# Variables with few values (<= 6) are used as they are; continuous ones are cut
# into quintiles (five groups of about equal size). duplicates="drop" merges
# cut points that coincide because of many tied values.
def levels(c):
    s = model_df[c]
    if s.nunique() <= 6:
        return s
    return pd.qcut(s, 5, duplicates="drop")   # quintiles

key = [CYN, "populism", "dissatisfied_democracy", "ptv_intended", "ptv_margin", "left_right_self",
       "switched_since_2021", "party_id_strength", "age"]
fig, axes = plt.subplots(3, 3, figsize=(15, 11))
for ax, c in zip(axes.flat, key):
    tab = model_df.groupby(levels(c), observed=True)[TARGET_COL].agg(n="count", rate="mean")
    ct = pd.crosstab(levels(c), y)
    chi2, p, _, _ = stats.chi2_contingency(ct)
    print(f"\n{NICE[c]} (chi2={chi2:.1f}, p={p:.3g}):\n" + tab.round(3).to_string())
    # 95% confidence interval of a proportion: 1.96 * sqrt(p(1-p)/n).
    # The dotted grey line is the overall shift rate (29.2%).
    ci = 1.96 * np.sqrt(tab["rate"] * (1 - tab["rate"]) / tab["n"])
    xs = np.arange(len(tab))
    ax.bar(xs, tab["rate"], yerr=ci, capsize=3, color="#2a9d8f")
    ax.axhline(y.mean(), color="grey", linestyle=":")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(i) for i in tab.index], rotation=30, ha="right", fontsize=7)
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(f"{NICE[c]} (p={p:.2g})", fontsize=9)
fig.suptitle("Share who shifted by level of each predictor (quintiles for continuous variables; 95% CI)")
savefig("eda_shift_rate_by_predictor.png")

# ==============================================================================
# 7. CYNICISM x AGE  (SRQ3)
# ==============================================================================
banner("7. CYNICISM x AGE")
# Split cynicism into three equal-sized groups (tertiles), then compute the shift
# rate for every combination of age band x cynicism tertile. unstack() turns the
# tertiles into columns, giving a table with age bands as rows. If the cynicism
# effect depended on age (the Proulx et al. (2025) interaction), the gap between high
# and low cynicism would differ clearly between age bands.
cyn_t = pd.qcut(model_df[CYN], 3, labels=["Low", "Middle", "High"], duplicates="drop")
ca = model_df.groupby([model_df["age_band"], cyn_t], observed=True)[TARGET_COL].mean().unstack()
ca["High minus low (points)"] = (ca["High"] - ca["Low"]) * 100
print("Shift rate by age band (rows) and cynicism tertile (columns):")
print(ca.round(3).to_string())
fig, ax = plt.subplots(figsize=(7, 4.5))
for lvl, col in [("Low", "#9aa7c7"), ("Middle", "#5b6fa8"), ("High", "#1f3b8c")]:
    ax.plot([str(i) for i in ca.index], ca[lvl], marker="o", color=col, label=f"{lvl} cynicism")
ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel("Age band")
ax.set_ylabel("Share who shifted")
ax.legend()
ax.set_title("Shift rate by age band and cynicism tertile")
savefig("eda_cynicism_by_age.png")

# ==============================================================================
# 8. SCALE RELIABILITY AND DESTINATIONS
# ==============================================================================
banner("8. SCALE RELIABILITY AND DESTINATIONS")
# Reliability of the cynicism items (already rescaled in preprocessing) and of the
# populism items (reversed here in the same way as in preprocessing).
a_c, n_c = cronbach(model_df[norm_cols])
pop = pd.DataFrame({c: 6 - model_df[c].where(model_df[c].between(1, 5)) for c in POPULISM_ITEMS})
a_p, n_p = cronbach(pop)
print(f"Cronbach's alpha: cynicism ({len(norm_cols)} items) = {a_c:.3f} (N={n_c}); "
      f"populism ({len(POPULISM_ITEMS)} items) = {a_p:.3f} (N={n_p})")
# Among shifters only: the party they actually voted for (V163) and the party
# they had intended (N76), as names, with the ten most common of each.      (SRQ4)
sh = model_df[y == 1]
dest = sh["V163"].map(N76_PARTY_NAMES).fillna("Other")
origin = sh["intended_party"]
print("\nShifters: where they went (actual vote), top 10:\n" + dest.value_counts().head(10).to_string())
print("\nShifters: what they intended (pre-election), top 10:\n" + origin.value_counts().head(10).to_string())