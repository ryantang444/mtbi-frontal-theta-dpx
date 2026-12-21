"""At what timescale do lapses cluster?

analysis_lapse_structure.py found over-dispersion at 25-trial bins (Fano z =
+1.62, p = 0.002) but nothing at lag 1. Sweeping the bin width localises the
timescale of the underlying state. Null is again each subject's own shuffled
trial order, so lapse count is held exactly fixed and only temporal structure
varies.

A trial is ~8.8 s on average (cue -> 2.5-5 s delay -> probe -> response ->
ITI), so bin width in trials maps to roughly binwidth * 8.8 s of task time.
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = "/Users/ryantang/school/sem7/NDS/subproj"
N_PERM = 2000
MIN_LAPSES = 4
BINS = [5, 10, 15, 25, 40, 50]


def fano(x, binw):
    nb = len(x) // binw
    if nb < 4:
        return np.nan
    c = x[:nb * binw].reshape(nb, binw).sum(axis=1)
    return np.nan if c.mean() == 0 else c.var(ddof=1) / c.mean()


if __name__ == "__main__":
    tr = pd.read_csv(f"{ROOT}/data/behavior_trials.csv.gz")
    p = pd.read_csv(f"{ROOT}/data/participants.tsv", sep="\t")
    tr = tr.merge(p[["participant_id", "Group"]], on="participant_id")
    tr["grp"] = tr.Group.map({0: "mTBI", 1: "Control"})
    tr = tr[tr.session == "ses-01"].sort_values(["participant_id", "trial_num"])
    n = tr.groupby("participant_id").size()
    tr = tr[tr.participant_id.isin(n[n > 150].index)]

    # mean trial duration, to convert bin width into seconds
    dur = tr.groupby("participant_id").cue_onset.apply(lambda s: s.diff().median()).median()
    print(f"median inter-cue interval: {dur:.1f} s/trial\n")

    rng = np.random.default_rng(0)
    rows = []
    for (pid, grp), g in tr.groupby(["participant_id", "grp"]):
        x = g.late.values.astype(int)
        if x.sum() < MIN_LAPSES:
            continue
        perms = [rng.permutation(x) for _ in range(N_PERM)]
        rec = dict(participant_id=pid, grp=grp, n_lapse=int(x.sum()))
        for b in BINS:
            obs = fano(x, b)
            nv = np.array([fano(y, b) for y in perms], dtype=float)
            nv = nv[~np.isnan(nv)]
            rec[f"z{b}"] = np.nan if (np.isnan(obs) or len(nv) < 10 or nv.std() == 0) \
                else (obs - nv.mean()) / nv.std()
        rows.append(rec)
    t = pd.DataFrame(rows)
    t.to_csv(f"{ROOT}/eda/lapse_timescale.csv", index=False)

    print(f"{len(t)} subjects with >= {MIN_LAPSES} lapses "
          f"({(t.grp=='mTBI').sum()} mTBI / {(t.grp=='Control').sum()} Control)\n")
    print(f"  {'bin':>5s} {'~sec':>7s} {'mean z':>8s} {'median z':>9s} {'n>0':>6s} {'Wilcoxon p':>11s}")
    for b in BINS:
        v = t[f"z{b}"].dropna()
        w = stats.wilcoxon(v)
        print(f"  {b:5d} {b*dur:7.0f} {v.mean():+8.3f} {v.median():+9.3f} "
              f"{int((v>0).sum()):3d}/{len(v):<3d} {w.pvalue:11.5f}"
              + ("  *" if w.pvalue < 0.05 else ""))
