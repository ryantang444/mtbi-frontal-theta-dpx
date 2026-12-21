"""Does the mTBI lapse elevation recover, and does it track clinical state?

Lapses are the one behavioural measure that separates the groups at session 1
(OR 4.5, p=0.0001; errors and the whole RT distribution are flat). Two
follow-ups that need no EEG:

  1. Longitudinal: sessions 2 (~2 mo) and 3 (~4 mo). Attrition is differential
     (mTBI retain 54% to ses-03 vs Control 76%, EDA_NOTES.md section 2), so raw
     session means are not interpretable -- everything is reported both as a
     mixed model over all sessions and restricted to completers.
  2. Clinical: does lapse rate track injury severity and symptom load within
     the mTBI group, as a marker should?

Lapse rate is zero-inflated (36% of subjects have none), so subject-level
tests use rank statistics and trial-level tests use binomial GEE/GLMM.
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
ROOT = "/Users/ryantang/school/sem7/NDS/subproj"


def load():
    tr = pd.read_csv(f"{ROOT}/data/behavior_trials.csv.gz")
    p = pd.read_csv(f"{ROOT}/data/participants.tsv", sep="\t")
    tr = tr.merge(p[["participant_id", "Original_ID", "Group", "age", "sex"]], on="participant_id")
    tr["grp"] = tr.Group.map({0: "mTBI", 1: "Control"})
    tr["is_tbi"] = (tr.Group == 0).astype(int)
    # Cast the binary outcomes to int. With a BOOLEAN left-hand side patsy
    # treats the outcome as categorical and fits P(outcome == False), silently
    # inverting every coefficient sign (p-values are unaffected).
    for c in ("late", "error", "correct"):
        if c in tr.columns:
            tr[c] = tr[c].astype(int)
    tr["ses_n"] = tr.session.str[-1].astype(int)
    n = tr.groupby(["participant_id", "session"]).size().rename("n")
    tr = tr.merge(n, on=["participant_id", "session"])
    return tr[tr.n > 150]


if __name__ == "__main__":
    pd.set_option("display.width", 240)
    tr = load()
    sub = (tr.groupby(["participant_id", "grp", "is_tbi", "ses_n", "Original_ID", "age", "sex"])
             .agg(late=("late", "mean"), err=("error", "mean"), acc=("correct", "mean"),
                  rt=("rt", "median"), n=("late", "size")).reset_index())
    print("=== sessions passing QC ===")
    print(sub.pivot_table(index="ses_n", columns="grp", values="n", aggfunc="size").to_string())

    print("\n=== lapse rate by session x group (raw means -- attrition-confounded) ===")
    print((sub.pivot_table(index="ses_n", columns="grp", values="late") * 100).round(3).to_string())

    print("\n=== trial-level GEE over all sessions: late ~ session * group ===")
    m = smf.gee("late ~ ses_n * is_tbi", "participant_id", data=tr,
                family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    for k in ["is_tbi", "ses_n", "ses_n:is_tbi"]:
        print(f"  {k:14s} beta={m.params[k]:+.4f}  OR={np.exp(m.params[k]):.3f}  p={m.pvalues[k]:.4f}")

    print("\n=== completers only (all three sessions) ===")
    comp = sub.groupby("participant_id").ses_n.nunique()
    comp = comp[comp == 3].index
    c = sub[sub.participant_id.isin(comp)]
    print(f"  n completers: {c[c.ses_n==1].grp.value_counts().to_dict()}")
    print((c.pivot_table(index="ses_n", columns="grp", values="late") * 100).round(3).to_string())
    w = c.pivot_table(index=["participant_id", "grp"], columns="ses_n", values="late").reset_index()
    for a, b in [(1, 2), (1, 3)]:
        d = w.dropna(subset=[a, b]).copy()
        d["delta"] = d[b] - d[a]
        x = d.loc[d.grp == "mTBI", "delta"]
        y = d.loc[d.grp == "Control", "delta"]
        print(f"  delta ses{a}->ses{b}: mTBI={x.mean()*100:+.3f}pp (n={len(x)}, within p="
              f"{stats.wilcoxon(x).pvalue:.3f})  Control={y.mean()*100:+.3f}pp (n={len(y)})  "
              f"between MW p={stats.mannwhitneyu(x, y).pvalue:.3f}")
    # does the GROUP DIFFERENCE shrink? test group effect separately per session
    print("\n  group effect on lapses at each session (trial-level GEE, completers):")
    tc = tr[tr.participant_id.isin(comp)]
    for s in [1, 2, 3]:
        d = tc[tc.ses_n == s]
        mm = smf.gee("late ~ is_tbi", "participant_id", data=d,
                     family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        print(f"    ses-0{s}: OR(mTBI)={np.exp(-mm.params['is_tbi']):.2f}  p={mm.pvalues['is_tbi']:.4f}")

    print("\n=== clinical: does lapse rate track injury severity / symptoms (mTBI, ses-01)? ===")
    xl = pd.ExcelFile(f"{ROOT}/data/BigAgg_4BIDS.xlsx")
    S1 = xl.parse("S1")
    s1 = sub[(sub.ses_n == 1) & (sub.grp == "mTBI")].copy()
    for col in ["DaysSinceInjuryVisit1", "GCS", "DurationLOC_InMinutes", "NSIsoma", "NSIcog",
                "NSIemo", "BDItotal", "RivermeadTotal", "Exec_Composite", "CogCtl_Fac",
                "WM_Fac", "DelayedRecallTscore", "TOPF_ComplexPredictedIQ", "YearsEducation"]:
        if col not in S1.columns:
            continue
        s1[col] = pd.to_numeric(s1.Original_ID.map(dict(zip(S1.SubID, S1[col]))), errors="coerce")
        d = s1[["late", col]].dropna()
        if len(d) < 20:
            continue
        r, pv = stats.spearmanr(d.late, d[col])
        print(f"  lapse rate ~ {col:26s} n={len(d):3d}  rho={r:+.3f}  p={pv:.4f}"
              + ("  *" if pv < 0.05 else ""))
