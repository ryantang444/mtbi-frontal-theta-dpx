"""Single-trial tests of the neural predictions (P5-P7), plus the
condition-resolved theta analysis the pooled pipeline could not do.

Why trial-level: EEG data quality correlates with behaviour in this dataset
(n_bad_channels ~ lapse rate rho=+0.29, p=0.006 -- see FINDINGS_LOG.md), which
contaminates every between-subject brain-behaviour correlation. A subject's
bad-channel count does not vary across their own trials, so a within-subject
analysis is immune to it. All trial-level predictors are therefore
**z-scored within subject** (log power first -- power is lognormal), making
every coefficient a purely within-subject effect, and models use GEE with
subject clusters.

Tests:
  P5  trial-to-trial variability of theta elevated in mTBI despite equal mean
  P6  within subject, does theta on trial t predict the response on trial t
  P7  does conditioning on trial-to-trial theta variability attenuate the
      ISPC group effect (the discriminating test between "reduced coupling"
      and "increased variability")
  C   condition-resolved: is the B-cue vs A-cue theta modulation -- the
      proactive-control signal -- reduced in mTBI? The paper and our v2
      pipeline pool all cue types, so this has not been looked at.

ISPC for any subset of trials is abs(mean(ispc*_re + 1j*ispc*_im)) over that
subset; ISPC is biased upward at small trial counts, so every ISPC comparison
across conditions uses equal-n subsampling.
"""
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
ROOT = "/Users/ryantang/school/sem7/NDS/subproj"
MIN_TRIALS = 150
N_SUB = 200          # subsamples for equal-n ISPC


def load(session="ses-01"):
    t = pd.read_csv(f"{ROOT}/data/trial_theta.csv.gz")
    t = t[t.session == session].copy()
    n = t.groupby("participant_id").size()
    t = t[t.participant_id.isin(n[n > MIN_TRIALS].index)]
    t["is_tbi"] = (t.group == 0).astype(int)
    t["grp"] = t.group.map({0: "mTBI", 1: "Control"})
    for c in ("correct", "error", "late"):
        t[c] = t[c].astype(int)           # boolean LHS inverts patsy signs
    # log power, then z within subject -> purely within-subject predictor
    t["log_fcz"] = np.log(t.fcz_pow)
    t["log_base"] = np.log(t.fcz_base)
    t["db"] = 10 * (t.log_fcz - t.log_base) / np.log(10)
    g = t.groupby("participant_id")
    for src, dst in [("log_fcz", "z_fcz"), ("db", "z_db"), ("log_base", "z_base")]:
        t[dst] = g[src].transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    t["z_trial"] = g.trial_num.transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    return t


def ispc(df, tag="L"):
    return abs(np.mean(df[f"ispc{tag}_re"].values + 1j * df[f"ispc{tag}_im"].values))


def ispc_equal_n(df, tag, n, rng):
    """Equal-n ISPC: ISPC is biased upward when trial count is small."""
    if len(df) < n:
        return np.nan
    v = df[f"ispc{tag}_re"].values + 1j * df[f"ispc{tag}_im"].values
    return float(np.mean([abs(np.mean(rng.choice(v, n, replace=False))) for _ in range(N_SUB)]))


def gee(formula, data, cluster="participant_id", binom=True):
    fam = sm.families.Binomial() if binom else sm.families.Gaussian()
    return smf.gee(formula, cluster, data=data, family=fam,
                   cov_struct=sm.cov_struct.Exchangeable()).fit()


if __name__ == "__main__":
    pd.set_option("display.width", 240)
    session = sys.argv[1] if len(sys.argv) > 1 else "ses-01"
    t = load(session)
    rng = np.random.default_rng(0)
    print(f"{session}: {len(t)} trials, {t.participant_id.nunique()} subjects "
          f"({t[t.is_tbi==1].participant_id.nunique()} mTBI / "
          f"{t[t.is_tbi==0].participant_id.nunique()} Control)")

    # ---------------------------------------------------------------- P5
    print("\n=== P5: is trial-to-trial theta VARIABILITY elevated in mTBI? ===")
    sub = t.groupby(["participant_id", "grp", "is_tbi"]).agg(
        mean_db=("db", "mean"), sd_logpow=("log_fcz", "std"),
        mad_logpow=("log_fcz", lambda s: stats.median_abs_deviation(s)),
        n_bad=("n_bad_channels", "first"), sd_ratio=("max_sd_ratio", "first"),
        age=("age", "first"), sex=("sex", "first"), n=("db", "size")).reset_index()
    for m in ["mean_db", "sd_logpow", "mad_logpow"]:
        a, b = sub.loc[sub.grp == "mTBI", m], sub.loc[sub.grp == "Control", m]
        d = (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        print(f"  {m:12s} mTBI={a.mean():7.4f}  Control={b.mean():7.4f}  d={d:+.2f}  "
              f"Welch p={stats.ttest_ind(a,b,equal_var=False).pvalue:.4f}  "
              f"MW p={stats.mannwhitneyu(a,b).pvalue:.4f}")
    m = smf.ols("sd_logpow ~ is_tbi + age + sex + n_bad + np.log10(sd_ratio)", data=sub).fit()
    print(f"  sd_logpow ~ group + age + sex + data-quality: beta={m.params['is_tbi']:+.4f} "
          f"p={m.pvalues['is_tbi']:.4f}")

    # ---------------------------------------------------------------- P6
    print("\n=== P6: within subject, does theta on trial t predict trial t? ===")
    print("   (z_fcz is log FCz theta power z-scored WITHIN subject)")
    for out, binom in [("late", True), ("error", True), ("correct", True)]:
        m0 = gee(f"{out} ~ z_fcz", t, binom=binom)
        m1 = gee(f"{out} ~ z_fcz + z_base + z_trial + C(cond)", t, binom=binom)
        print(f"  {out:8s} unadj OR={np.exp(m0.params['z_fcz']):.3f} p={m0.pvalues['z_fcz']:.4f}"
              f"   | +baseline,time,condition OR={np.exp(m1.params['z_fcz']):.3f} "
              f"p={m1.pvalues['z_fcz']:.4f}")
    rt = t[t.correct == 1].dropna(subset=["rt"]).copy()
    rt["z_rt"] = rt.groupby("participant_id").rt.transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    m0 = gee("z_rt ~ z_fcz", rt, binom=False)
    m1 = gee("z_rt ~ z_fcz + z_base + z_trial + C(cond)", rt, binom=False)
    print(f"  {'RT (z)':8s} unadj beta={m0.params['z_fcz']:+.4f} p={m0.pvalues['z_fcz']:.4f}"
          f"   | adjusted beta={m1.params['z_fcz']:+.4f} p={m1.pvalues['z_fcz']:.4f}")

    print("\n  does the within-subject coupling differ by group?")
    for out in ["late", "error"]:
        m = gee(f"{out} ~ z_fcz * is_tbi + z_base + z_trial", t)
        k = "z_fcz:is_tbi"
        print(f"    {out:7s} interaction beta={m.params[k]:+.4f}  p={m.pvalues[k]:.4f}")
    m = gee("z_rt ~ z_fcz * is_tbi + z_base + z_trial", rt, binom=False)
    print(f"    RT      interaction beta={m.params['z_fcz:is_tbi']:+.4f}  "
          f"p={m.pvalues['z_fcz:is_tbi']:.4f}")

    # ---------------------------------------------------------------- C
    print("\n=== C: condition-resolved theta (A-cue vs B-cue modulation) ===")
    t["cue_type"] = np.where(t.cue_id == 0, "A", "B")
    cs = t.groupby(["participant_id", "grp", "cue_type"]).db.mean().unstack()
    cs["mod"] = cs["B"] - cs["A"]           # proactive-control recruitment
    cs = cs.reset_index()
    for m in ["A", "B", "mod"]:
        a, b = cs.loc[cs.grp == "mTBI", m], cs.loc[cs.grp == "Control", m]
        d = (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        lab = {"A": "theta, A cue", "B": "theta, B cue", "mod": "B - A modulation"}[m]
        print(f"  {lab:20s} mTBI={a.mean():+7.4f}  Control={b.mean():+7.4f}  d={d:+.2f}  "
              f"Welch p={stats.ttest_ind(a,b,equal_var=False).pvalue:.4f}")
    print(f"  within-subject B>A at all? one-sample t on (B-A): "
          f"mean={cs['mod'].mean():+.4f}  p={stats.ttest_1samp(cs['mod'].dropna(),0).pvalue:.4g}")

    print("\n  condition-resolved ISPC (equal-n subsampled):")
    nmin = int(t.groupby(["participant_id", "cond"]).size().groupby("cond").min().min())
    nsub = max(min(nmin, 25), 8)
    rows = []
    for (pid, grp), g in t.groupby(["participant_id", "grp"]):
        r = dict(participant_id=pid, grp=grp)
        for c in ["AX", "AY", "BX", "BY"]:
            gg = g[g.cond == c]
            r[f"L_{c}"] = ispc_equal_n(gg, "L", nsub, rng)
        rows.append(r)
    ci = pd.DataFrame(rows)
    print(f"  (n={nsub} trials per condition per subject, {N_SUB} subsamples)")
    for c in ["AX", "AY", "BX", "BY"]:
        a, b = ci.loc[ci.grp == "mTBI", f"L_{c}"].dropna(), ci.loc[ci.grp == "Control", f"L_{c}"].dropna()
        print(f"    ispc_left {c}: mTBI={a.mean():.4f} (n={len(a)})  Control={b.mean():.4f} "
              f"(n={len(b)})  MW p={stats.mannwhitneyu(a,b).pvalue:.4f}")

    # ---------------------------------------------------------------- P7
    print("\n=== P7: does theta variability explain the ISPC group effect? ===")
    s2 = sub.merge(
        t.groupby("participant_id").apply(lambda g: ispc(g, "L"), include_groups=False)
         .rename("ispc_left").reset_index(), on="participant_id")
    for formula in ["ispc_left ~ is_tbi",
                    "ispc_left ~ is_tbi + mean_db",
                    "ispc_left ~ is_tbi + sd_logpow",
                    "ispc_left ~ is_tbi + mean_db + sd_logpow",
                    "ispc_left ~ is_tbi + mean_db + sd_logpow + age + sex + n_bad"]:
        m = smf.ols(formula, data=s2).fit()
        print(f"  {formula:58s} beta(mTBI)={m.params['is_tbi']:+.4f}  "
              f"p={m.pvalues['is_tbi']:.4f}  R2={m.rsquared:.3f}")
    print("\n  (P7 predicts: adding sd_logpow attenuates the group effect, "
          "adding mean_db does not)")
