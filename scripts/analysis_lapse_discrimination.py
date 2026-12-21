"""How well does any single behavioural measure separate acute mTBI from
control, and is the lapse rate the best of them?

Context: main_proj got a clean null from a P300 feature baseline, a binary CNN
and a 3-way CNN on a different mTBI dataset (ds003522). If one interpretable
behavioural number from this task discriminates better than those models did,
that is worth stating plainly.

Everything is cross-validated (stratified 5-fold x 20 repeats) so no measure
is scored on data used to choose it, and CIs come from 2,000 bootstrap
resamples of subjects. Single measures are scored by rank (AUC is
threshold-free), so no fitting is involved for those -- the CV only matters
for the multivariate models.
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = "/Users/ryantang/school/sem7/NDS/subproj"
N_BOOT = 2000


def boot_auc(y, s, rng, n=N_BOOT):
    out = []
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) < 2:
            continue
        out.append(roc_auc_score(y[b], s[b]))
    return np.percentile(out, [2.5, 97.5])


if __name__ == "__main__":
    pd.set_option("display.width", 240)
    b = pd.read_csv(f"{ROOT}/data/behavior_summary.csv")
    p = pd.read_csv(f"{ROOT}/data/participants.tsv", sep="\t")
    b = b[(b.session == "ses-01") & (b.n_trials > 150)].merge(
        p[["participant_id", "Group", "age", "sex"]], on="participant_id")
    ex = pd.read_csv(f"{ROOT}/eda/rt_exgaussian_ses01.csv")[
        ["participant_id", "mu", "sigma", "tau", "rt_cv"]]
    d = b.merge(ex, on="participant_id")
    y = (d.Group == 0).astype(int).values     # 1 = mTBI
    print(f"n = {len(d)}  ({y.sum()} mTBI / {(1-y).sum()} Control)   "
          f"majority-class baseline accuracy = {max(y.mean(), 1-y.mean()):.3f}")

    rng = np.random.default_rng(0)
    print("\n=== single-measure discrimination (AUC, higher-is-mTBI orientation) ===")
    rows = []
    for m in ["late_rate", "rt_all", "acc", "err_rate", "err_BX", "err_AY",
              "tau", "mu", "sigma", "rt_cv", "cue_rt_A", "reactive_cost_rt",
              "proactive_cost_err"]:
        s = d[m].values.astype(float)
        ok = ~np.isnan(s)
        a = roc_auc_score(y[ok], s[ok])
        if a < 0.5:                      # orient so the measure points at mTBI
            s, a = -s, 1 - a
        lo, hi = boot_auc(y[ok], s[ok], rng)
        rows.append(dict(measure=m, AUC=round(a, 3), lo=round(lo, 3), hi=round(hi, 3),
                         sig="yes" if lo > 0.5 else ""))
    r = pd.DataFrame(rows).sort_values("AUC", ascending=False)
    print(r.to_string(index=False))

    print("\n=== cross-validated multivariate models (5-fold x 20 repeats) ===")
    from sklearn.model_selection import StratifiedKFold
    sets = {
        "lapse rate alone": ["late_rate"],
        "conventional (RT + accuracy)": ["rt_all", "acc"],
        "conventional + error breakdown": ["rt_all", "acc", "err_AY", "err_BX"],
        "RT distribution (mu, sigma, tau)": ["mu", "sigma", "tau"],
        "all behaviour": ["late_rate", "rt_all", "acc", "err_AY", "err_BX",
                          "mu", "sigma", "tau", "cue_rt_A"],
        "all behaviour + age + sex": ["late_rate", "rt_all", "acc", "err_AY", "err_BX",
                                      "mu", "sigma", "tau", "cue_rt_A", "age", "sex"],
    }
    for name, cols in sets.items():
        X = d[cols].astype(float)
        X = X.fillna(X.median()).values
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))
        # cross_val_predict needs a partition, so average over repeats manually
        aucs, last = [], None
        for seed in range(20):
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            pr = cross_val_predict(pipe, X, y, cv=skf, method="predict_proba")[:, 1]
            aucs.append(roc_auc_score(y, pr))
            last = pr
        a = float(np.mean(aucs))
        lo, hi = boot_auc(y, last, rng)
        print(f"  {name:36s} CV-AUC={a:.3f} (sd {np.std(aucs):.3f})  boot CI [{lo:.3f}, {hi:.3f}]"
              + ("  *" if lo > 0.5 else ""))

    print("\n=== sanity: label-permutation null for the best single measure ===")
    s = d.late_rate.values
    obs = roc_auc_score(y, s)
    null = np.array([roc_auc_score(rng.permutation(y), s) for _ in range(5000)])
    print(f"  late_rate AUC={obs:.3f}   permutation p={(null >= obs).mean():.4f}  "
          f"(null mean {null.mean():.3f})")
