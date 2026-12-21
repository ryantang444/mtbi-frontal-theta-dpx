"""Is lapse clustering genuine burstiness, or just a time-on-task trend?

analysis_lapse_timescale.py showed Fano over-dispersion that grows with bin
width (z = +1.6 / +1.8 / +2.1 at 25 / 40 / 50-trial bins, nothing below 15).
But mTBI lapse rate rises across the session (1.66% -> 3.35% from the first to
the last fifth), and a monotonic trend alone inflates the Fano factor relative
to a plain shuffle, because shuffling destroys the trend as well as any
bursting. The plain-shuffle null therefore cannot separate the two.

Fix: a trend-preserving null. Per subject, fit logistic late ~ trial_num, then
simulate surrogate lapse sequences as independent Bernoulli draws with that
subject's *fitted trial-wise probabilities*. Those surrogates contain the time
trend but no bursting by construction. Observed Fano above this null is
burstiness over and above the trend.

Both nulls are reported side by side so the contribution of the trend is
visible.
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

warnings.filterwarnings("ignore")
ROOT = "/Users/ryantang/school/sem7/NDS/subproj"
N_PERM = 2000
MIN_LAPSES = 4
BINS = [25, 40, 50]


def fano(x, binw):
    nb = len(x) // binw
    if nb < 4:
        return np.nan
    c = x[:nb * binw].reshape(nb, binw).sum(axis=1)
    return np.nan if c.mean() == 0 else c.var(ddof=1) / c.mean()


def trend_probs(x):
    """Fitted P(lapse) per trial from logistic late ~ trial_num."""
    t = np.arange(len(x))
    X = sm.add_constant((t - t.mean()) / t.std())
    try:
        m = sm.GLM(x, X, family=sm.families.Binomial()).fit()
        return np.clip(m.predict(X), 1e-6, 1 - 1e-6), m.pvalues[1]
    except Exception:
        return np.full(len(x), x.mean()), np.nan


if __name__ == "__main__":
    tr = pd.read_csv(f"{ROOT}/data/behavior_trials.csv.gz")
    p = pd.read_csv(f"{ROOT}/data/participants.tsv", sep="\t")
    tr = tr.merge(p[["participant_id", "Group"]], on="participant_id")
    tr["grp"] = tr.Group.map({0: "mTBI", 1: "Control"})
    tr = tr[tr.session == "ses-01"].sort_values(["participant_id", "trial_num"])
    n = tr.groupby("participant_id").size()
    tr = tr[tr.participant_id.isin(n[n > 150].index)]

    rng = np.random.default_rng(0)
    rows = []
    for (pid, grp), g in tr.groupby(["participant_id", "grp"]):
        x = g.late.values.astype(int)
        if x.sum() < MIN_LAPSES:
            continue
        pr, p_trend = trend_probs(x)
        shuf = [rng.permutation(x) for _ in range(N_PERM)]
        surr = [(rng.random(len(x)) < pr).astype(int) for _ in range(N_PERM)]
        rec = dict(participant_id=pid, grp=grp, n_lapse=int(x.sum()), p_trend=p_trend)
        for b in BINS:
            obs = fano(x, b)
            for tag, pool in (("shuf", shuf), ("trend", surr)):
                nv = np.array([fano(y, b) for y in pool], dtype=float)
                nv = nv[~np.isnan(nv)]
                rec[f"{tag}_z{b}"] = np.nan if (np.isnan(obs) or len(nv) < 10 or nv.std() == 0) \
                    else (obs - nv.mean()) / nv.std()
        rows.append(rec)
    t = pd.DataFrame(rows)
    t.to_csv(f"{ROOT}/eda/lapse_burstiness.csv", index=False)

    print(f"{len(t)} subjects ({(t.grp=='mTBI').sum()} mTBI / {(t.grp=='Control').sum()} Control)")
    print(f"subjects with a significant within-subject time trend (p<.05): "
          f"{int((t.p_trend < 0.05).sum())}/{len(t)}\n")
    print(f"  {'bin':>4s} | {'plain-shuffle null':>26s} | {'trend-preserving null':>26s}")
    print(f"  {'':>4s} | {'mean z':>10s} {'Wilcoxon p':>14s} | {'mean z':>10s} {'Wilcoxon p':>14s}")
    for b in BINS:
        a = t[f"shuf_z{b}"].dropna()
        c = t[f"trend_z{b}"].dropna()
        pa = stats.wilcoxon(a).pvalue
        pc = stats.wilcoxon(c).pvalue
        print(f"  {b:4d} | {a.mean():+10.3f} {pa:14.5f} | {c.mean():+10.3f} {pc:14.5f}"
              + ("  *" if pc < 0.05 else ""))
    print("\n  (* = burstiness survives removal of the time-on-task trend)")
