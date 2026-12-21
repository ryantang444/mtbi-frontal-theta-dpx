"""Definitive out-of-sample test of the two single-trial effects.

ses-01 is where both effects were discovered, so it cannot test them. ses-02
(~2 months) and ses-03 (~4 months) are independent recordings of largely the
same people and are the real test. Reported:

  - each effect in each session separately
  - a fixed-effects meta-analysis across the two held-out sessions
  - the pooled held-out estimate from one model over ses-02 + ses-03

Everything is within-subject (predictors z-scored within subject within
session) with subject-clustered GEE, as in analysis_single_trial.py.
"""
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
ROOT = "/Users/ryantang/school/sem7/NDS/subproj"
sys.path.insert(0, f"{ROOT}/scripts")
from analysis_single_trial import load, gee  # noqa: E402

F_LATE = "late ~ z_base + z_fcz + z_trial + C(cond)"
F_RT = "z_rt ~ z_fcz + z_base + z_trial + C(cond)"


def prep_rt(t):
    rt = t[t.correct == 1].dropna(subset=["rt"]).copy()
    rt["z_rt"] = rt.groupby("participant_id").rt.transform(
        lambda s: (s - s.mean()) / s.std(ddof=0))
    return rt


def meta(betas, ses):
    """Inverse-variance fixed-effects pooling."""
    w = 1 / np.array(ses) ** 2
    b = float(np.sum(w * np.array(betas)) / np.sum(w))
    se = float(np.sqrt(1 / np.sum(w)))
    z = b / se
    from scipy import stats as st
    return b, se, 2 * (1 - st.norm.cdf(abs(z)))


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    out = {}
    for ses in ["ses-01", "ses-02", "ses-03"]:
        try:
            t = load(ses)
        except Exception as e:
            print(f"{ses}: unavailable ({e})")
            continue
        if t.participant_id.nunique() < 5:
            print(f"{ses}: too few subjects")
            continue
        rt = prep_rt(t)
        ml = gee(F_LATE, t)
        mr = gee(F_RT, rt, binom=False)
        out[ses] = dict(
            n_tr=len(t), n_sub=t.participant_id.nunique(), n_lapse=int(t.late.sum()),
            b_lapse=ml.params["z_base"], se_lapse=ml.bse["z_base"], p_lapse=ml.pvalues["z_base"],
            b_rt=mr.params["z_fcz"], se_rt=mr.bse["z_fcz"], p_rt=mr.pvalues["z_fcz"])

    print("=== pre-cue theta -> LAPSE ===")
    print(f"  {'session':9s}{'subj':>6s}{'trials':>8s}{'lapses':>8s}{'OR':>8s}{'95% CI':>20s}{'p':>10s}")
    for s, r in out.items():
        lo, hi = np.exp(r['b_lapse'] - 1.96*r['se_lapse']), np.exp(r['b_lapse'] + 1.96*r['se_lapse'])
        print(f"  {s:9s}{r['n_sub']:6d}{r['n_tr']:8d}{r['n_lapse']:8d}"
              f"{np.exp(r['b_lapse']):8.3f}{f'[{lo:.3f}, {hi:.3f}]':>20s}{r['p_lapse']:10.4f}")
    print("\n=== cue-evoked theta -> RT ===")
    print(f"  {'session':9s}{'subj':>6s}{'trials':>8s}{'beta':>10s}{'95% CI':>22s}{'p':>10s}")
    for s, r in out.items():
        lo, hi = r['b_rt'] - 1.96*r['se_rt'], r['b_rt'] + 1.96*r['se_rt']
        print(f"  {s:9s}{r['n_sub']:6d}{r['n_tr']:8d}{r['b_rt']:+10.4f}"
              f"{f'[{lo:+.4f}, {hi:+.4f}]':>22s}{r['p_rt']:10.4f}")

    held = [s for s in ["ses-02", "ses-03"] if s in out]
    if held:
        print(f"\n=== fixed-effects meta-analysis over HELD-OUT sessions {held} ===")
        b, se, p = meta([out[s]["b_lapse"] for s in held], [out[s]["se_lapse"] for s in held])
        print(f"  pre-cue -> lapse: OR={np.exp(b):.3f}  95% CI "
              f"[{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}")
        b, se, p = meta([out[s]["b_rt"] for s in held], [out[s]["se_rt"] for s in held])
        print(f"  evoked  -> RT   : beta={b:+.4f}  95% CI "
              f"[{b-1.96*se:+.4f}, {b+1.96*se:+.4f}]  p={p:.4f}")

        print(f"\n=== pooled model over held-out sessions ===")
        t = pd.concat([load(s) for s in held], ignore_index=True)
        rt = prep_rt(t)
        ml, mr = gee(F_LATE, t), gee(F_RT, rt, binom=False)
        print(f"  {len(t)} trials, {t.participant_id.nunique()} subjects, "
              f"{int(t.late.sum())} lapses")
        print(f"  pre-cue -> lapse: OR={np.exp(ml.params['z_base']):.3f} "
              f"p={ml.pvalues['z_base']:.4f}")
        print(f"  evoked  -> RT   : beta={mr.params['z_fcz']:+.4f} p={mr.pvalues['z_fcz']:.4f}")
