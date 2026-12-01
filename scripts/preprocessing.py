"""
Shared preprocessing module for the DPES 2023 late-decider thesis.

Builds the feature set and target variable: the 6-item political cynicism
index, age (continuous, plus a 7-band Proulx-et-al.-style categorical
version for the baseline model), target_shifter, the twelve control
variables (political interest, urbanization, gender, education, income,
marital status, religion, social media use, leader-vs-program importance,
party identification strength, left-right self-placement and sympathy for
the leader of the respondent's own intended party), the five added
main-model variables (PTV of the intended party, PTV margin, switched since
2021, populism, dissatisfaction with democracy), and the variables used in
the shifter-type analyses (2021 party, trust, issue positions).

"""
import numpy as np
import pandas as pd
import pyreadstat


# The party codes used in the vote-intention question, and the party names they
# stand for.
N76_PARTY_NAMES = {1: "VVD", 2: "D66", 3: "GL-PvdA", 4: "PVV", 5: "CDA", 6: "SP", 7: "FvD", 8: "PvdD",
                   9: "ChristenUnie", 10: "Volt", 11: "JA21", 12: "SGP", 13: "DENK", 14: "50Plus",
                   15: "BBB", 16: "Bij1", 17: "NSC", 18: "BVNL"}
# Probability-to-vote (PTV) question per party (1-10; 11 = "don't know this party"). Keys are the
# N76/V163 party codes, so the intended and the actual party can be looked up. 50Plus has none.
PTV_VARS = {1: "S090", 2: "S095", 3: "P35", 4: "S092", 5: "S094", 6: "S093", 7: "S102",
            8: "S099", 9: "S096", 10: "P36", 11: "N74", 12: "S098", 13: "S101",
            15: "P37", 16: "P38", 17: "P39", 18: "P40"}
# Sympathy question for each party leader (0-10), keyed by the same party codes.
LEADER_VARS = {1: "V213", 2: "V218", 3: "P52", 4: "V215", 5: "V216", 6: "V217",
               7: "V225", 8: "V222", 9: "V219", 10: "N145", 11: "N144", 12: "V221",
               13: "V224", 15: "N146", 16: "N147", 17: "P53", 18: "P54"}
# The six survey questions that make up the populism scale.
POPULISM_ITEMS = ["V320", "V325", "V327", "V328", "V329", "V330"]


# Reads the SPSS survey file and builds every variable the pipeline uses. It
# returns the cleaned table and the list of cynicism items.
def load_and_prepare(sav_path="DPES2023DATASET.sav"):
    # pyreadstat reads the SPSS (.sav) file into a pandas table: one row per
    # respondent, one column per survey question (named as in the codebook).
    # The second return value (metadata such as value labels) is not needed.
    df, _ = pyreadstat.read_sav(sav_path)

    # ==========================================================================
    # POLITICAL CYNICISM INDEX (6-item scale)
    # Cronbach's alpha = 0.805 on all-6 complete cases (N = 2,865); on the
    # analysis sample (valid target, >=4 items) alpha = 0.799 complete-case
    # (N = 2,186), 0.792 from the pairwise-complete covariance matrix.
    # Items are split across waves: V252/V253/V326 in post-election wave I,
    # V261/V262/V322 in post-election wave II.
    # ==========================================================================
    # Six questions about distrust of politicians. Answers are flipped where
    # needed so that a higher score always means more cynical, rescaled to 0-1 and averaged.
    # At least 4 of the 6 questions must be answered.
    # V252 and V253 are yes/no items (1 = agree, 2 = disagree). Anything else
    # (don't know, won't say, empty) becomes missing (NaN). Agree -> 1 (cynical),
    # disagree -> 0.
    binary_items = ["V252", "V253"]
    for col in binary_items:
        valid = df[col].apply(lambda x: x if x in [1, 2] else np.nan)
        df[f"{col}_norm"] = valid.map({1.0: 1.0, 2.0: 0.0})

    # V262 ("politicians keep their promises") and V322 ("most politicians are
    # trustworthy") are positive statements on a 1-5 scale (1 = strongly agree).
    # (x - 1) / 4 maps 1..5 to 0..1, so strongly AGREEING with a positive statement
    # gives 0 (not cynical) and strongly disagreeing gives 1 (cynical).
    pos_items = ["V262", "V322"]
    for col in pos_items:
        valid = df[col].apply(lambda x: x if x in [1, 2, 3, 4, 5] else np.nan)
        df[f"{col}_norm"] = (valid - 1) / 4.0

    # V261 ("politicians are profiteers") and V326 ("politicians care only about
    # the rich and powerful") are negative statements, so the scale is flipped:
    # (5 - x) / 4 maps strongly agree (1) to 1 (cynical) and strongly disagree (5) to 0.
    neg_items = ["V261", "V326"]
    for col in neg_items:
        valid = df[col].apply(lambda x: x if x in [1, 2, 3, 4, 5] else np.nan)
        df[f"{col}_norm"] = (5 - valid) / 4.0

    norm_cols = [f"{c}_norm" for c in ["V252", "V253", "V326", "V261", "V262", "V322"]]
    
    # Prorated scale score: average whatever items are present, but only for
    # respondents who answered at least MIN_VALID_CYNICISM_ITEMS of the 6 
    # This recovers a chunk of the complete-case N lost to the previous 
    # all-6-required rule (skipna=False), without diluting the scale for 
    # respondents who barely answered it.
    # A threshold of 4 forces at least one item from each wave's 3-item
    # block; at <=3, single-wave respondents get scored on half the construct.
    MIN_VALID_CYNICISM_ITEMS = 4  # out of 6
    n_valid_items = df[norm_cols].notna().sum(axis=1)
    cynicism_mean = df[norm_cols].mean(axis=1, skipna=True)
    df["political_cynicism_index"] = cynicism_mean.where(
        n_valid_items >= MIN_VALID_CYNICISM_ITEMS, np.nan
    )

    # Diagnostic: how many respondents are recovered at each threshold, vs.
    # the all-6-items rule (printed to the console at every run).
    print("Cynicism index: respondents with >=N of 6 items present:")
    for n in range(6, 0, -1):
        print(f"  >={n} items: {(n_valid_items >= n).sum()}")

    # ==========================================================================
    # TARGET VARIABLE: target_shifter
    # ==========================================================================
    # Remove people without a valid vote intention or vote. A person is a
    # shifter (1) if the party they voted for differs from the party they planned to vote
    # for.
    intent_col, vote_col = "N76", "V163"
    invalid_intent_codes = [96, 97, 98, 993, 995, 999]
    invalid_vote_codes = [30, 31, 993, 994, 995, 999]

    # Codes such as 96-98 / 30-31 mean "will not vote", "blank vote", "don't know"
    # etc.; 993-999 are missing-value codes. "~" means NOT, so this keeps only the
    # rows with a real party in BOTH the intention (N76) and the vote (V163).
    df_clean = df[
        ~df[intent_col].isin(invalid_intent_codes)
        & ~df[vote_col].isin(invalid_vote_codes)
    ].copy()
    df_clean = df_clean.dropna(subset=[intent_col, vote_col]).copy()
    # N76 and V163 use the same party codes, so a simple comparison works:
    # True (different party) -> 1 = shifter, False (same party) -> 0 = stayer.
    df_clean["target_shifter"] = (df_clean[intent_col] != df_clean[vote_col]).astype(int)

    # ==========================================================================
    # AGE -- a primary variable
    # Continuous version for XGBoost and the random forest, which can learn a non-linear age
    # effect directly; a 7-band Proulx-et-al.-style categorical version for
    # the logit baseline, which needs explicit bins for the same purpose.
    # ==========================================================================
    # Age in years (for XGBoost and the random forest) and age groups (for the logit).
    df_clean["age"] = df_clean["V012"].replace(999, np.nan)
    age_bins = [17, 25, 35, 45, 55, 65, 75, 120]
    age_labels = ["18-25", "26-35", "36-45", "46-55", "56-65", "66-75", "76+"]
    # pd.cut puts each age into a band; the bins are "right-closed", so (17, 25]
    # becomes 18-25, (25, 35] becomes 26-35, and so on.
    df_clean["age_band"] = pd.cut(df_clean["age"], bins=age_bins, labels=age_labels)

    # ==========================================================================
    # CONTROL VARIABLES -- the background controls of Proulx et al. (2025)
    # and the switching literature (the party-attachment controls follow below).
    # ==========================================================================
    # The background variables from the literature. Codes like 994/995/999
    # ('don't know', 'won't say', no answer) are turned into missing values, and some
    # answers are grouped into classes.
    df_clean["political_interest"] = df_clean["S043"].replace([994, 995, 999], np.nan)
    # Reversed version for readability: S043 runs 1 = very interested ..
    # 4 = not interested, so 5 - x makes higher = more interested.
    df_clean["political_interest_reversed"] = 5 - df_clean["political_interest"]
    df_clean["urbanization"] = df_clean["Urbanity"]
    # Gender: 1 = man -> 0, 2 = woman -> 1, 3 = other -> missing (too few for a category).
    df_clean["is_woman"] = df_clean["V010"].map({1: 0, 2: 1, 3: np.nan})

    # Education: six recoded levels grouped into three classes. np.select checks
    # the conditions in order and gives the matching value:
    #   levels 1-2 -> 1 (low), 3-4 -> 2 (middle), 5-6 -> 3 (high); otherwise missing.

    edu_clean = df_clean["V368_recode"].replace([7, 8, 9, 994, 995, 999], np.nan)
    df_clean["edu_class"] = np.select(
        [edu_clean.between(1, 2), edu_clean.between(3, 4), edu_clean.between(5, 6)],
        [1, 2, 3], default=np.nan,
    )

    # Income: 15 brackets grouped into three classes the same way
    # (1-5 low, 6-10 middle, 11-15 high).
    income_clean = df_clean["N92"].replace([994, 995, 999], np.nan)
    df_clean["income_class"] = np.select(
        [income_clean.between(1, 5), income_clean.between(6, 10), income_clean.between(11, 15)],
        [1, 2, 3], default=np.nan,
    )

    df_clean["marital_status"] = df_clean["N94"].replace([995, 999], np.nan)
    df_clean["religion"] = df_clean["V351"].replace([994, 995, 999], np.nan)

    # Collapse religion categories with very few respondents (< 30) into a shared
    # "other" bucket (coded 99). This is needed for the logit baseline: a dummy
    # with only a handful of respondents gives unstable or infinite coefficients.
    rare_threshold = 30
    religion_counts = df_clean["religion"].value_counts()
    rare_categories = religion_counts[religion_counts < rare_threshold].index
    df_clean["religion"] = df_clean["religion"].replace(
        {cat: 99 for cat in rare_categories}
    )

    # --- Social media use (Q02f) ---
    # Raw 0-7 (days/week social media was used to follow party/candidate
    # news during the campaign)
    df_clean["social_media_use"] = df_clean["Q02f"].replace([993, 994, 995, 999], np.nan)

    # --- Leader vs. program importance (P55) ---
    # Raw 0-10 (0 = party leaders much more important, 10 = party programs
    # much more important)
    df_clean["leader_program_importance"] = df_clean["P55"].replace(
        [993, 994, 995, 999], np.nan
    )

    # ==========================================================================
    # PARTY IDENTIFICATION, LEFT-RIGHT AND LEADER SYMPATHY (controls)
    # ==========================================================================
    # Party attachment, left-right position and sympathy for the leader of
    # one's own party.

    # --- Party identification strength (S110 + S111) ---
    # S110: "Do you consider yourself an adherent of a political party?"
    # (1=yes, 2=no). S111: "Would you consider yourself a strongly convinced /
    # convinced / not so convinced adherent of this party?" (1=very convinced,
    # 2=convinced, 3=not so convinced). Combined into one 0-3 ordinal
    # scale, higher = stronger identification:
    #   0 = not a party adherent at all (S110 == 2)
    #   1 = adherent, "not so convinced"   (S111 == 3)
    #   2 = adherent, "convinced"          (S111 == 2)
    #   3 = adherent, "very convinced"     (S111 == 1)
    # np.select checks the conditions in this order, so a non-adherent (S110 == 2)
    # gets 0 before S111 (which they were not asked) is looked at.
    s110 = df_clean["S110"].replace([994, 995, 999], np.nan)
    s111 = df_clean["S111"].replace([993, 994, 995, 999], np.nan)
    df_clean["party_id_strength"] = np.select(
        [s110 == 2, s111 == 3, s111 == 2, s111 == 1],
        [0, 1, 2, 3],
        default=np.nan,
    )

    # --- Left-right self-placement (V133) ---
    # 0 = left .. 10 = right; 11 = "don't know" and the 99x codes become missing.
    df_clean["left_right_self"] = df_clean["V133"].replace(
        [11, 993, 994, 995, 999], np.nan
    )

    # --- Sympathy for the leader of the respondent's own intended party ---
    # Party-leader sympathy (0-10 "how sympathetic do you find this leader")
    # is asked once per leader, in 17 separate columns (one per party).
    # Mapping each respondent's own pre-election vote intention (N76) to the
    # matching leader-sympathy column, built by matching the codebook's N76
    # party-code list against its leader-sympathy variable/name lists
    # positionally (both lists are given in the same party order):
    #   V213=Yesilgöz(VVD) V218=Jetten(D66) P52=Timmermans(PvdA/GL)
    #   V215=Wilders(PVV) V216=Bontenbal(CDA) V217=Marijnissen(SP)
    #   V225=Baudet(FvD) V222=Ouwehand(PvdD) V219=Bikker(CU)
    #   N145=Dassen(Volt) N144=Eerdmans(JA21) V221=Stoffer(SGP)
    #   V224=van Baarle(DENK) N146=van der Plas(BBB) N147=Olf(Bij1)
    #   P53=Omtzigt(NSC) P54=van Haga(BVNL)
    _leader_sympathy_var = LEADER_VARS   # defined at the top of this file
    # Start with an empty (all-missing) column, then fill it party by party:
    # for everyone who intends to vote for party X, take their answer to the
    # sympathy question about party X's leader.
    leader_sympathy_values = pd.Series(np.nan, index=df_clean.index, dtype=float)
    intended_party = df_clean["N76"]
    for party_code, varname in _leader_sympathy_var.items():
        mask = intended_party == party_code
        if mask.any():
            raw = df_clean.loc[mask, varname].replace([11, 994, 995, 999], np.nan)
            leader_sympathy_values.loc[mask] = raw
    df_clean["leader_sympathy_own_party"] = leader_sympathy_values

    # ==========================================================================
    # PARTY-ATTACHMENT FEATURES (main model + shifter types). All come from the
    # PRE-election survey, so they were measured before the vote and cannot leak the outcome.
    # ==========================================================================
    # How much people liked each party (PTV), trust in politics, and their 2021 vote.
    intended = df_clean["N76"]

    # Probability to ever vote for each party (PTV_VARS, defined at the top of this file).
    _ptv_var = PTV_VARS
    # One column per party with the respondent's PTV (1-10). .where(...) keeps
    # values between 1 and 10 and turns everything else (11 = "don't know this
    # party", missing codes) into NaN.
    ptv = pd.DataFrame({code: df_clean[var].where(df_clean[var].between(1, 10))
                        for code, var in _ptv_var.items()})
    ptv_intended = pd.Series(np.nan, index=df_clean.index)
    ptv_alt = ptv.copy()
    # For each party: for respondents who intend to vote for it, copy their PTV
    # for that party into ptv_intended, and blank it out in ptv_alt. After the
    # loop, ptv_alt holds only the PTVs for the OTHER parties.
    for code in ptv.columns:
        m = intended == code
        ptv_intended[m] = ptv.loc[m, code]
        ptv_alt.loc[m, code] = np.nan
    df_clean["ptv_intended"] = ptv_intended                              # how likely to vote for own choice
    df_clean["ptv_margin"] = ptv_intended - ptv_alt.max(axis=1)          # own choice minus best alternative

    # Trust in government, parliament and parties (S049, S050, S056), averaged -> higher = more trust
    trust = pd.DataFrame({c: 5 - df_clean[c].where(df_clean[c].between(1, 4)) for c in ["S049", "S050", "S056"]})
    df_clean["trust_politics"] = trust.mean(axis=1)

    # 2021 vote: did they vote, and does their 2023 intention differ from their 2021 party?
    # V071 uses different codes than N76; PvdA and GroenLinks both map to the joint 2023 list.
    v070 = df_clean["V070"]
    df_clean["voted_2021"] = np.select([v070 == 1, v070.isin([2, 3])], [1.0, 0.0], default=np.nan)
    _v071_to_n76 = {1: 1, 2: 2, 3: 4, 4: 5, 5: 6, 6: 3, 7: 3, 8: 7, 9: 8, 10: 9, 11: 10,
                    12: 11, 13: 12, 14: 13, 15: 14, 16: 15, 17: 16}
    party_2021 = df_clean["V071"].map(_v071_to_n76)
    df_clean["party_2021"] = party_2021.where(df_clean["voted_2021"] == 1)   # 2021 party, N76 codes
    # 1 = the 2023 intention differs from the 2021 vote, 0 = same party.
    # Respondents who did not vote in 2021 have no 2021 party; they are set to 0
    # (not a switch), so they are not lost from the analysis.
    switched = (party_2021 != intended).astype(float).where(party_2021.notna())
    df_clean["switched_since_2021"] = switched.where(df_clean["voted_2021"] != 0, 0.0)  # non-voters = 0

    # ==========================================================================
    # ATTITUDES NEXT TO CYNICISM (main model). V240_Pre is PRE-election; the populism
    # items are from post-election wave 1 (same wave as part of the cynicism index),
    # so they have the same timing status as cynicism itself.
    # ==========================================================================
    # Dissatisfaction with democracy (V240_Pre: 1 = very satisfied ... 4 = not at all) -> higher = more dissatisfied
    df_clean["dissatisfied_democracy"] = df_clean["V240_Pre"].where(df_clean["V240_Pre"].between(1, 4))
    # Populist attitudes: the six-item scale of Akkerman, Mudde & Zaslove (2014), all in post-election wave 1
    # (1 = strongly agree ... 5 = strongly disagree) -> reversed so higher = more populist; mean of >=4 of 6
    #   V320 compromise = selling out principles      V325 the people, not politicians, should decide
    #   V327 MPs should follow the will of the people V328 differences elite-people bigger than among people
    #   V329 rather represented by ordinary citizen   V330 politicians talk too much, do too little
    # 6 - x reverses the 1-5 scale; then average the items, but only when at
    # least 4 of the 6 were answered (same rule as for cynicism).
    pop = pd.DataFrame({c: 6 - df_clean[c].where(df_clean[c].between(1, 5)) for c in POPULISM_ITEMS})
    df_clean["populism"] = pop.mean(axis=1).where(pop.notna().sum(axis=1) >= 4)

    # Intended party (N76) as a name, for party groups in the exploratory analyses
    df_clean["intended_party"] = df_clean["N76"].map(N76_PARTY_NAMES).fillna("Other / none")

    # ==========================================================================
    # ISSUE POSITIONS (shifter-type analyses), all PRE-election wave.
    # ==========================================================================
    # Opinions on political issues, coded so that the immigration items all point the same
    # way (higher = stricter).
    # Immigration items, all coded so that higher = more restrictive
    df_clean["imm_culture"] = df_clean["V118"].where(df_clean["V118"].between(1, 7))           # 1 keep own culture .. 7 fully adapt
    df_clean["imm_asylum_muni"] = df_clean["V146"].where(df_clean["V146"].between(1, 4))       # 1 should shelter .. 4 should not
    df_clean["imm_mosques"] = 5 - df_clean["V143"].where(df_clean["V143"].between(1, 4))       # 1 disagree .. 4 prevent new mosques
    df_clean["imm_less_aid"] = 5 - df_clean["V140"].where(df_clean["V140"].between(1, 4))      # 1 disagree .. 4 less development aid
    # Other 7-point self-placements (native direction; used in the shifter-type profiles
    # and the multiclass model)
    df_clean["issue_income"] = df_clean["V098"].where(df_clean["V098"].between(1, 7))          # 1 bigger .. 7 smaller differences
    df_clean["issue_eu"] = df_clean["V108"].where(df_clean["V108"].between(1, 7))              # 1 go further .. 7 gone too far
    df_clean["issue_climate"] = df_clean["N44"].where(df_clean["N44"].between(1, 7))           # 1 gone too far .. 7 go further
    # Priority of immigration for the next government (P15, 0-10)
    df_clean["prio_immigration"] = df_clean["P15"].where(df_clean["P15"].between(0, 10))

    # df_clean = the cleaned table with all constructed variables (3,285 rows);
    # norm_cols = the names of the six rescaled cynicism items (used for alpha).
    return df_clean, norm_cols


# Names and lists of variables that the pipeline imports, grouped by the section
# that uses them.
CYNICISM_COL = "political_cynicism_index"
TARGET_COL = "target_shifter"
CONTROL_COLS = [
    "political_interest", "urbanization", "is_woman",
    "edu_class", "income_class", "marital_status", "religion",
    "social_media_use", "leader_program_importance",
    "party_id_strength", "left_right_self", "leader_sympathy_own_party",
]

# Immigration items (pre-election), used in the shifter-type analyses
IMMIG_ITEMS = ["imm_culture", "imm_asylum_muni", "imm_mosques", "imm_less_aid"]

