"""P3b and P3c: is the mTBI lapse elevation a separate discrete failure
process, and is it state-like?

P3b -- does the group effect on lapse rate survive conditioning on that
subject's own RT tail (tau)? tau and lapse rate correlate rho=+0.62, so if the
group difference is just "the tail of a continuum" it should vanish once tau
is in the model.

P3c -- are lapses temporally clustered? Independent Bernoulli lapses would
show no autocorrelation and runs of length ~geometric. A state-like process
(patient drops out of the task for a stretch) produces bursts. Tested three
ways: lag-1 autocorrelation of the per-trial lapse indicator, a Wald-Wolfowitz
runs test, and the Fano factor of lapse counts in fixed-width trial bins
(Fano = 1 under Poisson, > 1 under bursting).

Each subject is their own control for overall lapse rate: every statistic is
compared against a per-subject permutation null that shuffles the order of
that subject's own trials, which preserves the lapse count exactly and
destroys only the temporal structure.
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
ROOT = "/Users/ryantang/school/sem7/NDS/subproj"
BIN = 25          # trials per bin for the Fano factor (10 bins per 250-trial session)
N_PERM = 2000
MIN_LAPSES = 4    # temporal structure is undefined for subjects with almost none


def load(session="ses-01"):
    tr = pd.read_csv(f"{ROOT}/data/behavior_trials.csv.gz")
    p = pd.read_csv(f"{ROOT}/data/participants.tsv", sep="\t")
    tr = tr.merge(p[["participant_id", "Group", "age", "sex"]], on="participant_id")
    tr["grp"] = tr.Group.map({0: "mTBI", 1: "Control"})
    tr["is_tbi"] = (tr.Group == 0).astype(int)
    # Cast the binary outcomes to int. With a BOOLEAN left-hand side patsy
    # treats the outcome as categorical and fits P(outcome == False), silently
    # inverting every coefficient sign (p-values are unaffected).
    for c in ("late", "error", "correct"):
        if c in tr.columns:
            tr[c] = tr[c].astype(int)
    tr = tr[tr.session == session].sort_values(["participant_id", "trial_num"])
    n = tr.groupby("participant_id").size()
    return tr[tr.participant_id.isin(n[n > 150].index)]


def lag1(x):
    if x.std() == 0:
        return np.nan
    return np.corrcoef(x[:-1], x[1:])[0, 1]


def n_runs(x):
    return 1 + int((np.diff(x) != 0).sum())


def fano(x, binw=BIN):
    nb = len(x) // binw
    if nb < 4:
        return np.nan
    c = x[:nb * binw].reshape(nb, binw).sum(axis=1)
    return np.nan if c.mean() == 0 else c.var(ddof=1) / c.mean()


def temporal_stats(x, rng):
    """Observed stats plus their per-subject shuffle null (count preserved)."""
    obs = dict(lag1=lag1(x), runs=n_runs(x), fano=fano(x))
    null = {k: [] for k in obs}
    for _ in range(N_PERM):
        y = rng.permutation(x)
        null["lag1"].append(lag1(y))
        null["runs"].append(n_runs(y))
        null["fano"].append(fano(y))
    out = {}
    for k, v in obs.items():
        nv = np.asarray(null[k], dtype=float)
        nv = nv[~np.isnan(nv)]
        out[k] = v
        out[k + "_z"] = np.nan if (len(nv) < 10 or nv.std() == 0) else (v - nv.mean()) / nv.std()
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 240)
    tr = load()
    rng = np.random.default_rng(0)

    # ---------------- P3b
    ex = pd.read_csv(f"{ROOT}/eda/rt_exgaussian_ses01.csv")
    dem = pd.read_csv(f"{ROOT}/data/participants.tsv", sep="\t")[["participant_id", "age", "sex"]]
    ex = ex.merge(dem, on="participant_id")
    print("=== P3b: does the lapse group effect survive conditioning on tau? ===")
    ex["is_tbi"] = (ex.grp == "mTBI").astype(int)
    ex["log_lapse"] = np.log(ex.lapse_rate + 0.002)   # lapse rates are zero-inflated
    for formula in ["log_lapse ~ is_tbi",
                    "log_lapse ~ is_tbi + tau",
                    "log_lapse ~ is_tbi + tau + mu + sigma",
                    "log_lapse ~ is_tbi + tau + mu + sigma + age + sex"]:
        m = smf.ols(formula, data=ex).fit()
        print(f"  {formula:48s} beta(mTBI)={m.params['is_tbi']:+.3f}  p={m.pvalues['is_tbi']:.4f}")
    # non-parametric version: rank-residualise lapse on tau, then compare groups
    r = smf.ols("log_lapse ~ tau + mu + sigma", data=ex).fit().resid
    a, b = r[ex.is_tbi == 1], r[ex.is_tbi == 0]
    print(f"  residual lapse (tau/mu/sigma removed): mTBI={a.mean():+.3f} Control={b.mean():+.3f}  "
          f"MW p={stats.mannwhitneyu(a, b).pvalue:.4f}")

    # Subject-level log-rate regression is underpowered on a zero-inflated rate.
    # The trial-level GEE keeps every trial and clusters within subject, so
    # redo the same conditioning there -- this is the better-powered test.
    import statsmodels.api as sm
    tl = tr.merge(ex[["participant_id", "tau", "mu", "sigma"]], on="participant_id")
    print("  trial-level GEE (binomial, exchangeable within subject):")
    for formula in ["late ~ is_tbi", "late ~ is_tbi + tau",
                    "late ~ is_tbi + tau + mu + sigma",
                    "late ~ is_tbi + tau + mu + sigma + age + sex + cond"]:
        m = smf.gee(formula, "participant_id", data=tl, family=sm.families.Binomial(),
                    cov_struct=sm.cov_struct.Exchangeable()).fit()
        print(f"    {formula:52s} OR(mTBI)={np.exp(m.params['is_tbi']):.2f}  "
              f"p={m.pvalues['is_tbi']:.4f}")

    # ---------------- P3c
    print(f"\n=== P3c: are lapses temporally clustered? (N_PERM={N_PERM}, bin={BIN}) ===")
    rows = []
    for (pid, grp), g in tr.groupby(["participant_id", "grp"]):
        x = g.late.values.astype(int)
        if x.sum() < MIN_LAPSES:
            continue
        s = temporal_stats(x, rng)
        s.update(participant_id=pid, grp=grp, n_lapse=int(x.sum()), n_trials=len(x))
        rows.append(s)
    t = pd.DataFrame(rows)
    t.to_csv(f"{ROOT}/eda/lapse_temporal_structure.csv", index=False)
    print(f"  subjects with >={MIN_LAPSES} lapses: {len(t)} "
          f"({(t.grp=='mTBI').sum()} mTBI / {(t.grp=='Control').sum()} Control)")

    print("\n  z-scores vs each subject's own trial-order shuffle "
          "(positive fano/lag1 = bursty; negative runs = bursty):")
    for k, direction in [("lag1_z", "+"), ("runs_z", "-"), ("fano_z", "+")]:
        v = t[k].dropna()
        w = stats.wilcoxon(v)
        print(f"    {k:8s} mean={v.mean():+.3f}  median={v.median():+.3f}  "
              f"n={len(v)}  Wilcoxon vs 0 p={w.pvalue:.5f}   (bursty if {direction})")

    print("\n  by group:")
    for k in ["lag1_z", "runs_z", "fano_z"]:
        a = t.loc[t.grp == "mTBI", k].dropna()
        b = t.loc[t.grp == "Control", k].dropna()
        print(f"    {k:8s} mTBI={a.mean():+.3f} (n={len(a)})  Control={b.mean():+.3f} (n={len(b)})  "
              f"MW p={stats.mannwhitneyu(a, b).pvalue:.4f}")
