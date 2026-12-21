"""What exactly is the pre-cue lapse predictor: which band, which site?

The headline single-trial result is that pre-cue FCz theta predicts complete
response failures while cue-evoked FCz theta predicts RT. But the classic
pre-stimulus lapse marker in the vigilance literature is POSTERIOR ALPHA, and
the first extraction only had FCz theta, so the result could be:

  (a) frontal-theta specific                        -> novel
  (b) a posterior-alpha effect visible at FCz       -> the known mechanism
  (c) broadband (all bands, all sites)              -> arousal / artifact

Reads data/trial_bands.csv.gz (delta/theta/alpha/beta x FCz/F5/F6/Pz/POz/Oz,
pre-cue -0.5..0 and evoked 0.3..0.6, longer epochs so the pre-cue window is
clear of wavelet edge effects). Every predictor is log-power z-scored WITHIN
subject; GEE with subject clusters, so all estimates are within-subject.
"""
import itertools
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
ROOT = "/Users/ryantang/school/sem7/NDS/subproj"
BANDS = ["delta", "theta", "alpha", "beta"]
CHANS = ["FCz", "F5", "F6", "Pz", "POz", "Oz"]


def load():
    t = pd.read_csv(f"{ROOT}/data/trial_bands.csv.gz")
    n = t.groupby("participant_id").size()
    t = t[t.participant_id.isin(n[n > 150].index)].copy()
    t["is_tbi"] = (t.group == 0).astype(int)
    for c in ("correct", "error", "late"):
        t[c] = t[c].astype(int)
    g = t.groupby("participant_id")
    t["z_trial"] = g.trial_num.transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    for w, b, ch in itertools.product(["pre", "evo"], BANDS, CHANS):
        col = f"{w}_{b}_{ch}"
        if col in t.columns:
            t["z_" + col] = t.groupby("participant_id")[col].transform(
                lambda s: (np.log(s) - np.log(s).mean()) / np.log(s).std(ddof=0))
    return t


def gee(formula, data, binom=True):
    fam = sm.families.Binomial() if binom else sm.families.Gaussian()
    return smf.gee(formula, "participant_id", data=data, family=fam,
                   cov_struct=sm.cov_struct.Exchangeable()).fit()


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    t = load()
    chans = [c for c in CHANS if f"pre_theta_{c}" in t.columns]
    print(f"{len(t)} trials, {t.participant_id.nunique()} subjects, channels {chans}")

    print("\n=== PRE-CUE power -> lapse, every band x site (OR per within-subject SD) ===")
    print(f"  {'':8s}" + "".join(f"{c:>16s}" for c in chans))
    res = {}
    for b in BANDS:
        cells = []
        for c in chans:
            col = f"z_pre_{b}_{c}"
            if col not in t.columns:
                cells.append("     --"); continue
            m = gee(f"late ~ {col} + z_trial + C(cond)", t)
            orr, p = np.exp(m.params[col]), m.pvalues[col]
            res[(b, c)] = (orr, p)
            cells.append(f"{orr:7.3f}{'*' if p < .05 else ' '}(p{p:5.3f})")
        print(f"  {b:8s}" + "".join(f"{x:>16s}" for x in cells))

    print("\n=== EVOKED power -> RT, every band x site (beta per SD) ===")
    rt = t[t.correct == 1].dropna(subset=["rt"]).copy()
    rt["z_rt"] = rt.groupby("participant_id").rt.transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    print(f"  {'':8s}" + "".join(f"{c:>16s}" for c in chans))
    for b in BANDS:
        cells = []
        for c in chans:
            col = f"z_evo_{b}_{c}"
            if col not in rt.columns:
                cells.append("     --"); continue
            m = gee(f"z_rt ~ {col} + z_trial + C(cond)", rt, binom=False)
            cells.append(f"{m.params[col]:+7.4f}{'*' if m.pvalues[col] < .05 else ' '}"
                         f"(p{m.pvalues[col]:5.3f})")
        print(f"  {b:8s}" + "".join(f"{x:>16s}" for x in cells))

    print("\n=== horse race: all four bands at FCz in ONE model (pre-cue -> lapse) ===")
    cols = [f"z_pre_{b}_FCz" for b in BANDS if f"z_pre_{b}_FCz" in t.columns]
    m = gee(f"late ~ {' + '.join(cols)} + z_trial + C(cond)", t)
    for c in cols:
        print(f"  {c:22s} OR={np.exp(m.params[c]):.3f}  p={m.pvalues[c]:.4f}"
              + ("  *" if m.pvalues[c] < 0.05 else ""))

    print("\n=== horse race: theta at frontal vs posterior sites in ONE model ===")
    cols = [f"z_pre_theta_{c}" for c in ["FCz", "Pz", "POz", "Oz"] if f"z_pre_theta_{c}" in t.columns]
    if len(cols) > 1:
        m = gee(f"late ~ {' + '.join(cols)} + z_trial + C(cond)", t)
        for c in cols:
            print(f"  {c:22s} OR={np.exp(m.params[c]):.3f}  p={m.pvalues[c]:.4f}"
                  + ("  *" if m.pvalues[c] < 0.05 else ""))
    print("\n=== horse race: alpha at frontal vs posterior sites in ONE model ===")
    cols = [f"z_pre_alpha_{c}" for c in ["FCz", "Pz", "POz", "Oz"] if f"z_pre_alpha_{c}" in t.columns]
    if len(cols) > 1:
        m = gee(f"late ~ {' + '.join(cols)} + z_trial + C(cond)", t)
        for c in cols:
            print(f"  {c:22s} OR={np.exp(m.params[c]):.3f}  p={m.pvalues[c]:.4f}"
                  + ("  *" if m.pvalues[c] < 0.05 else ""))

    print("\n=== interpretation guide ===")
    print("  (a) only theta/FCz significant      -> frontal-theta specific, novel")
    print("  (b) alpha at Pz/POz/Oz dominates    -> the known posterior-alpha vigilance marker")
    print("  (c) everything significant          -> broadband arousal, not band-specific")
