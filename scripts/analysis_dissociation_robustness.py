"""Robustness suite for the single-trial double dissociation.

Claim under test (ses-01, 21,340 trials, 86 subjects, all predictors z-scored
WITHIN subject so every estimate is a within-subject effect):

    pre-cue FCz theta  -> complete response failures (lapses), not RT
    cue-evoked FCz theta -> response speed (RT), not lapses

Attacks:
  A  permutation -- shuffle the predictor within subject, preserving each
     subject's lapse count and the predictor's distribution exactly
  B  leave-one-subject-out -- is it carried by a few subjects?
  C  artifact -- a generic amplitude artifact (movement, drowsiness) would
     inflate the WHOLE epoch, so it would show up in the evoked window too.
     Also re-run excluding each subject's most extreme-power trials.
  D  specificity -- does the pre-cue effect survive dropping the trials that
     immediately follow a lapse, and dropping subjects with very few lapses?
  E  temporal -- lapses drift upward with time on task; is the effect
     independent of that drift and of the preceding trial's outcome?
"""
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
sys.path.insert(0, "/Users/ryantang/school/sem7/NDS/subproj/scripts")
from analysis_single_trial import load, gee     # noqa: E402

N_PERM = 500


def beta_of(formula, data, key, binom=True):
    m = gee(formula, data, binom=binom)
    return m.params[key], m.pvalues[key]


if __name__ == "__main__":
    pd.set_option("display.width", 240)
    t = load("ses-01")
    rt = t[t.correct == 1].dropna(subset=["rt"]).copy()
    rt["z_rt"] = rt.groupby("participant_id").rt.transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    F_LATE = "late ~ z_base + z_trial + C(cond)"
    F_RT = "z_rt ~ z_fcz + z_base + z_trial + C(cond)"
    b_late, p_late = beta_of(F_LATE, t, "z_base")
    b_rt, p_rt = beta_of(F_RT, rt, "z_fcz", binom=False)
    print(f"observed:  pre-cue -> lapse  OR={np.exp(b_late):.4f} p={p_late:.2e}")
    print(f"           evoked  -> RT     beta={b_rt:+.4f} p={p_rt:.4f}")

    # ------------------------------------------------- A permutation
    print(f"\n=== A. within-subject permutation of the predictor ({N_PERM} each) ===")
    rng = np.random.default_rng(0)
    null_l, null_r = [], []
    for _ in range(N_PERM):
        s = t.copy()
        s["z_base"] = s.groupby("participant_id").z_base.transform(lambda v: rng.permutation(v.values))
        null_l.append(gee(F_LATE, s).params["z_base"])
    for _ in range(N_PERM):
        s = rt.copy()
        s["z_fcz"] = s.groupby("participant_id").z_fcz.transform(lambda v: rng.permutation(v.values))
        null_r.append(gee(F_RT, s, binom=False).params["z_fcz"])
    null_l, null_r = np.array(null_l), np.array(null_r)
    print(f"  pre-cue -> lapse: observed {b_late:+.4f}, null {null_l.mean():+.4f} "
          f"+/- {null_l.std():.4f}, perm p={(np.abs(null_l) >= abs(b_late)).mean():.4f}")
    print(f"  evoked  -> RT:    observed {b_rt:+.4f}, null {null_r.mean():+.4f} "
          f"+/- {null_r.std():.4f}, perm p={(np.abs(null_r) >= abs(b_rt)).mean():.4f}")

    # ------------------------------------------------- B leave-one-out
    print("\n=== B. leave-one-subject-out ===")
    bl, br = [], []
    for pid in t.participant_id.unique():
        bl.append(beta_of(F_LATE, t[t.participant_id != pid], "z_base")[0])
        br.append(beta_of(F_RT, rt[rt.participant_id != pid], "z_fcz", binom=False)[0])
    bl, br = np.array(bl), np.array(br)
    print(f"  pre-cue -> lapse beta: range [{bl.min():+.4f}, {bl.max():+.4f}], "
          f"sign stable: {bool((np.sign(bl) == np.sign(b_late)).all())}")
    print(f"  evoked  -> RT    beta: range [{br.min():+.4f}, {br.max():+.4f}], "
          f"sign stable: {bool((np.sign(br) == np.sign(b_rt)).all())}")

    # ------------------------------------------------- C artifact
    print("\n=== C. artifact checks ===")
    me = gee("late ~ z_fcz + z_trial + C(cond)", t)
    print(f"  evoked-window power -> lapse (generic artifact would show here too): "
          f"OR={np.exp(me.params['z_fcz']):.3f} p={me.pvalues['z_fcz']:.4f}")
    for q in [0.95, 0.90]:
        keep = t.groupby("participant_id", group_keys=False).apply(
            lambda g: g[(g.z_base < g.z_base.quantile(q)) & (g.z_fcz < g.z_fcz.quantile(q))],
            include_groups=True)
        b, p = beta_of(F_LATE, keep, "z_base")
        print(f"  dropping each subject's top {100*(1-q):.0f}% power trials "
              f"(n={len(keep)}): OR={np.exp(b):.3f} p={p:.4f}")

    # ------------------------------------------------- D specificity
    print("\n=== D. specificity ===")
    t2 = t.sort_values(["participant_id", "trial_num"]).copy()
    t2["prev_late"] = t2.groupby("participant_id").late.shift(1).fillna(0)
    b, p = beta_of("late ~ z_base + z_trial + C(cond) + prev_late", t2, "z_base")
    print(f"  + previous-trial-was-a-lapse covariate: OR={np.exp(b):.3f} p={p:.4f}")
    d = t2[t2.prev_late == 0]
    b, p = beta_of(F_LATE, d, "z_base")
    print(f"  excluding trials right after a lapse (n={len(d)}): OR={np.exp(b):.3f} p={p:.4f}")
    lap = t.groupby("participant_id").late.sum()
    d = t[t.participant_id.isin(lap[lap >= 3].index)]
    print(f"  only subjects with >=3 lapses (n_subj={d.participant_id.nunique()}): ", end="")
    b, p = beta_of(F_LATE, d, "z_base")
    print(f"OR={np.exp(b):.3f} p={p:.4f}")

    # ------------------------------------------------- E by group
    print("\n=== E. within each group separately ===")
    for g, lab in [(1, "mTBI"), (0, "Control")]:
        b, p = beta_of(F_LATE, t[t.is_tbi == g], "z_base")
        b2, p2 = beta_of(F_RT, rt[rt.is_tbi == g], "z_fcz", binom=False)
        print(f"  {lab:8s} pre-cue->lapse OR={np.exp(b):.3f} p={p:.4f}   "
              f"evoked->RT beta={b2:+.4f} p={p2:.4f}   "
              f"(n_subj={t[t.is_tbi==g].participant_id.nunique()})")
