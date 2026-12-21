"""Figure for the single-trial double dissociation (ses-01).

Left:  lapse rate by within-subject quintile of PRE-CUE theta
Right: RT by within-subject quintile of CUE-EVOKED theta
Each panel also plots the other predictor, which should be flat -- that
contrast is the finding, so both lines belong in both panels.

Within-subject throughout: trials are binned by each subject's own quintiles,
the statistic is computed per subject per bin, then averaged across subjects
(so no subject's overall rate or speed can drive a slope). Error bars are
SEM across subjects.
"""
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")
ROOT = "/Users/ryantang/school/sem7/NDS/subproj"
sys.path.insert(0, f"{ROOT}/scripts")
from analysis_single_trial import load  # noqa: E402

C_PRE, C_EVO = "#eb6834", "#2a78d6"      # validated categorical slots 2 and 1
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 9,
    "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.labelcolor": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight"})


def despine(ax):
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", visible=False)


def binned(t, predictor, outcome, nq=5):
    """Per-subject quintile means of `outcome` against within-subject `predictor`."""
    d = t.dropna(subset=[predictor, outcome]).copy()
    d["q"] = d.groupby("participant_id")[predictor].transform(
        lambda s: pd.qcut(s, nq, labels=False, duplicates="drop"))
    per = d.groupby(["participant_id", "q"])[outcome].mean().unstack()
    return per.mean(axis=0).values, per.sem(axis=0).values, per.shape[0]


if __name__ == "__main__":
    t = load("ses-01")
    t["late_pct"] = t.late * 100
    rt = t[t.correct == 1].dropna(subset=["rt"]).copy()
    rt["z_rt"] = rt.groupby("participant_id").rt.transform(lambda s: (s - s.mean()) / s.std(ddof=0))

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    x = np.arange(5)

    ax = axes[0]
    for pred, col, lab in [("z_base", C_PRE, "pre-cue theta"),
                           ("z_fcz", C_EVO, "cue-evoked theta")]:
        m, se, n = binned(t, pred, "late_pct")
        ax.errorbar(x, m, yerr=se, color=col, lw=2.2, marker="o", ms=6, capsize=3,
                    mec="#fcfcfb", mew=0.8, zorder=3, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(["1\nlow", "2", "3", "4", "5\nhigh"])
    ax.set_xlabel("within-subject quintile of theta power")
    ax.set_ylabel("lapse rate (%)")
    ax.set_title("Pre-cue theta predicts complete failures\nOR 1.21 per SD, p < 1e-4", loc="left")
    ax.legend(loc="upper left")
    despine(ax)

    ax = axes[1]
    for pred, col, lab in [("z_base", C_PRE, "pre-cue theta"),
                           ("z_fcz", C_EVO, "cue-evoked theta")]:
        m, se, n = binned(rt, pred, "z_rt")
        ax.errorbar(x, m, yerr=se, color=col, lw=2.2, marker="o", ms=6, capsize=3,
                    mec="#fcfcfb", mew=0.8, zorder=3, label=lab)
    ax.axhline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks(x); ax.set_xticklabels(["1\nlow", "2", "3", "4", "5\nhigh"])
    ax.set_xlabel("within-subject quintile of theta power")
    ax.set_ylabel("response time (z, within subject)")
    ax.set_title("Cue-evoked theta predicts speed\nbeta −0.018, p = 0.023", loc="left")
    despine(ax)

    n_sub = t.participant_id.nunique()
    fig.suptitle(f"A double dissociation in frontal-midline theta  ·  {len(t):,} trials, "
                 f"{n_sub} subjects, all within-subject",
                 x=0.012, ha="left", fontsize=11.5, weight="bold")
    fig.subplots_adjust(top=0.80)
    fig.savefig(f"{ROOT}/eda/fig7_double_dissociation.png")
    print("wrote eda/fig7_double_dissociation.png")
    for pred in ["z_base", "z_fcz"]:
        m, se, n = binned(t, pred, "late_pct")
        print(f"  lapse% by {pred} quintile: {np.round(m,3)}  (n={n} subjects)")
    for pred in ["z_base", "z_fcz"]:
        m, se, n = binned(rt, pred, "z_rt")
        print(f"  z_rt   by {pred} quintile: {np.round(m,4)}")
