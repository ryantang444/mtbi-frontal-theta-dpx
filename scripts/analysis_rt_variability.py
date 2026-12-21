"""P3: is the mTBI RT deficit in the tail of the distribution or in the mode?

The "instability" hypothesis (FINDINGS_LOG.md) predicts the group difference
sits in the exponential tail (ex-Gaussian tau) and in intra-individual
variability, NOT in the modal/normal component (mu). A generic slowing account
predicts mu shifts too.

ex-Gaussian via scipy's exponnorm(K, loc, scale): mu = loc, sigma = scale,
tau = K * scale, and mu + tau must reproduce the empirical mean (checked).
Fitted on correct responses only, 0.15-2.0 s, so outright timeouts (trigger
code 46, median RT 3.09 s) are excluded -- those are counted separately as
lapses and are a different process.
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = "/Users/ryantang/school/sem7/NDS/subproj"
MIN_TRIALS_SESSION, MIN_TRIALS_FIT = 150, 80
RT_LO, RT_HI = 0.15, 2.0


def exgauss_fit(rt):
    """MLE with a method-of-moments start (plain .fit() is unstable here)."""
    m, s, sk = rt.mean(), rt.std(ddof=1), max(stats.skew(rt), 1e-3)
    tau0 = float(np.clip(s * (abs(sk) / 2) ** (1 / 3), 1e-3, s * 0.99))
    sig0 = float(max(np.sqrt(max(s ** 2 - tau0 ** 2, 1e-6)), 1e-3))
    K, loc, scale = stats.exponnorm.fit(rt, tau0 / sig0, loc=m - tau0, scale=sig0)
    return loc, scale, K * scale


def load(session="ses-01"):
    tr = pd.read_csv(f"{ROOT}/data/behavior_trials.csv.gz")
    p = pd.read_csv(f"{ROOT}/data/participants.tsv", sep="\t")
    tr = tr.merge(p[["participant_id", "Group", "age", "sex"]], on="participant_id")
    tr["grp"] = tr.Group.map({0: "mTBI", 1: "Control"})
    tr = tr[tr.session == session]
    n = tr.groupby("participant_id").size()
    return tr[tr.participant_id.isin(n[n > MIN_TRIALS_SESSION].index)]


def per_subject(tr):
    d = tr[tr.correct & tr.rt.between(RT_LO, RT_HI)]
    rows = []
    for (pid, grp), g in d.groupby(["participant_id", "grp"]):
        rt = g.rt.values
        if len(rt) < MIN_TRIALS_FIT:
            continue
        mu, sigma, tau = exgauss_fit(rt)
        lapse = tr[tr.participant_id == pid].late.mean()
        rows.append(dict(
            participant_id=pid, grp=grp, n_fit=len(rt),
            mu=mu, sigma=sigma, tau=tau,
            rt_mean=rt.mean(), rt_sd=rt.std(ddof=1), rt_cv=rt.std(ddof=1) / rt.mean(),
            p10=np.percentile(rt, 10), p50=np.percentile(rt, 50),
            p90=np.percentile(rt, 90), p99=np.percentile(rt, 99),
            rt_skew=stats.skew(rt), lapse_rate=lapse))
    f = pd.DataFrame(rows)
    f["upper_spread"] = f.p90 - f.p50
    f["lower_spread"] = f.p50 - f.p10
    f["spread_ratio"] = f.upper_spread / f.lower_spread
    return f


def compare(f, measures):
    out = []
    for m in measures:
        a, b = f.loc[f.grp == "mTBI", m], f.loc[f.grp == "Control", m]
        d = (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        out.append(dict(measure=m, mTBI=round(a.mean(), 4), Control=round(b.mean(), 4),
                        d=round(d, 3),
                        p_welch=round(stats.ttest_ind(a, b, equal_var=False).pvalue, 4),
                        p_MW=round(stats.mannwhitneyu(a, b).pvalue, 4)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 240)
    tr = load()
    f = per_subject(tr)
    err = np.abs((f.mu + f.tau) - f.rt_mean).max()
    print(f"ses-01: {len(f)} subjects, {f.n_fit.sum()} correct trials fitted")
    print(f"fit sanity -- max |(mu+tau) - empirical mean| = {err:.5f} s "
          f"({'OK' if err < 0.01 else 'SUSPECT'})")
    f.to_csv(f"{ROOT}/eda/rt_exgaussian_ses01.csv", index=False)

    print("\n=== P3: where does the group difference live? ===")
    print(compare(f, ["mu", "sigma", "tau", "rt_mean", "rt_sd", "rt_cv", "p10", "p50",
                      "p90", "p99", "rt_skew", "upper_spread", "lower_spread",
                      "spread_ratio", "lapse_rate"]).to_string(index=False))

    # within-subject contrast: tail inflated relative to that subject's own modal speed
    z = lambda s: (s - s.mean()) / s.std()
    f["dz"] = z(f.tau) - z(f.mu)
    a, b = f.loc[f.grp == "mTBI", "dz"], f.loc[f.grp == "Control", "dz"]
    print(f"\n  z(tau) - z(mu) per subject: mTBI={a.mean():+.3f}  Control={b.mean():+.3f}  "
          f"Welch p={stats.ttest_ind(a, b, equal_var=False).pvalue:.4f}  "
          f"MW p={stats.mannwhitneyu(a, b).pvalue:.4f}")

    print("\n=== do tau and lapses index the same instability? ===")
    for m in ["tau", "rt_cv", "mu", "sigma"]:
        r, pv = stats.spearmanr(f[m], f.lapse_rate)
        rt_, pt = stats.spearmanr(f.loc[f.grp == "mTBI", m], f.loc[f.grp == "mTBI", "lapse_rate"])
        print(f"  {m:6s} ~ lapse rate:  all rho={r:+.3f} p={pv:.4f}   "
              f"mTBI-only rho={rt_:+.3f} p={pt:.4f}")
