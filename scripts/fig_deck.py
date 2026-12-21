"""Presentation figures for the final deck.

fig8 -- replication forest: both single-trial effects across the discovery
        session and the two held-out sessions, with the held-out meta estimate.
        This supersedes fig7, whose left panel plots the pre-cue -> lapse
        effect that held-out data later excluded.
fig9 -- the behavioural finding: lapse elevation by session, and the
        lapse <-> cognitive-control relationship that is specific to mTBI.
"""
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")
ROOT = "/Users/ryantang/school/sem7/NDS/subproj"
sys.path.insert(0, f"{ROOT}/scripts")
from analysis_single_trial import load, gee  # noqa: E402

C_TBI, C_CTRL, C_ACC, C_DEAD = "#eb6834", "#2a78d6", "#1baf7a", "#8a8984"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "font.size": 9.5, "axes.titlesize": 11, "axes.labelsize": 9.5,
    "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.labelcolor": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "savefig.dpi": 170, "savefig.bbox": "tight"})


def despine(ax, keep=("left",)):
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(s in keep)


def meta(bs, ses):
    w = 1 / np.array(ses) ** 2
    b = float((w * np.array(bs)).sum() / w.sum())
    se = float(np.sqrt(1 / w.sum()))
    return b, se


# ---------------------------------------------------------------- gather
rows = {"lapse": [], "rt": []}
for ses in ["ses-01", "ses-02", "ses-03"]:
    t = load(ses)
    rt = t[t.correct == 1].dropna(subset=["rt"]).copy()
    rt["z_rt"] = rt.groupby("participant_id").rt.transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    ml = gee("late ~ z_base + z_fcz + z_trial + C(cond)", t)
    mr = gee("z_rt ~ z_fcz + z_base + z_trial + C(cond)", rt, binom=False)
    rows["lapse"].append((ses, ml.params["z_base"], ml.bse["z_base"], t.participant_id.nunique()))
    rows["rt"].append((ses, mr.params["z_fcz"], mr.bse["z_fcz"], t.participant_id.nunique()))
for k in rows:
    b, se = meta([r[1] for r in rows[k][1:]], [r[2] for r in rows[k][1:]])
    rows[k].append(("held-out meta", b, se, None))

# ---------------------------------------------------------------- fig 8
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
labels = ["Session 1\n(discovery)", "Session 2\n(held out)", "Session 3\n(held out)",
          "Held-out\nmeta-analysis"]
for ax, key, title, xlab, null, transform in [
        (axes[0], "rt", "Cue-evoked theta → response speed", "β per SD of theta", 0.0, lambda x: x),
        (axes[1], "lapse", "Pre-cue theta → lapses", "odds ratio per SD of theta", 1.0, np.exp)]:
    for i, (lab, b, se, n) in enumerate(rows[key]):
        y = len(labels) - 1 - i
        lo, hi = transform(b - 1.96 * se), transform(b + 1.96 * se)
        pt = transform(b)
        sig = (lo > null) or (hi < null)
        col = (C_ACC if key == "rt" else C_DEAD) if sig else C_DEAD
        if key == "lapse" and i == 0:
            col = C_TBI
        lw = 2.6 if lab.startswith("Held") else 1.8
        ax.plot([lo, hi], [y, y], color=col, lw=lw, solid_capstyle="round", zorder=3)
        ax.plot([pt], [y], "o", ms=9 if lab.startswith("Held") else 7, color=col,
                mec="#fcfcfb", mew=1.0, zorder=4)
        ax.annotate(f"{pt:.3f}" if key == "rt" else f"{pt:.2f}",
                    xy=(lo, y), xytext=(-7, 0), textcoords="offset points",
                    fontsize=8.5, color=INK2, va="center", ha="right")
    ax.axvline(null, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels[::-1], fontsize=8.5)
    ax.set_xlabel(xlab)
    ax.set_title(title, loc="left", pad=22)
    ax.grid(axis="y", visible=False)
    lo_all = min(transform(b - 1.96*se) for _, b, se, _ in rows[key])
    hi_all = max(transform(b + 1.96*se) for _, b, se, _ in rows[key])
    pad = 0.34 * (hi_all - lo_all)
    ax.set_xlim(lo_all - pad, hi_all + pad * 0.5)
    despine(ax, keep=())
    ax.set_ylim(-0.6, len(labels) + 0.15)
axes[0].text(0.0, 1.0, "REPLICATES — held-out p < 0.0001", color=C_ACC,
             fontsize=9.5, weight="bold", ha="left", va="top",
             transform=axes[0].transAxes)
axes[1].text(0.0, 1.0, "FALSE POSITIVE — held-out CI excludes it", color=C_DEAD,
             fontsize=9.5, weight="bold", ha="left", va="top",
             transform=axes[1].transAxes)
fig.suptitle("Only one of the two single-trial effects survived held-out data",
             x=0.008, ha="left", fontsize=12, weight="bold")
fig.subplots_adjust(top=0.80, wspace=0.42)
fig.savefig(f"{ROOT}/eda/fig8_replication_forest.png")
plt.close(fig)
print("wrote eda/fig8_replication_forest.png")
for k in rows:
    for lab, b, se, n in rows[k]:
        tf = np.exp if k == "lapse" else (lambda x: x)
        print(f"  {k:6s} {lab:16s} {tf(b):+.4f} [{tf(b-1.96*se):+.4f}, {tf(b+1.96*se):+.4f}]")

# ---------------------------------------------------------------- fig 9
tr = pd.read_csv(f"{ROOT}/data/behavior_trials.csv.gz")
p = pd.read_csv(f"{ROOT}/data/participants.tsv", sep="\t")
tr = tr.merge(p[["participant_id", "Original_ID", "Group"]], on="participant_id")
tr["is_tbi"] = (tr.Group == 0).astype(int)
for c in ("late", "error", "correct"):
    tr[c] = tr[c].astype(int)
n = tr.groupby(["participant_id", "session"]).size().rename("n")
tr = tr.merge(n, on=["participant_id", "session"])
tr = tr[tr.n > 150]

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
ax = axes[0]
labs = ["Session 1\n3-14 days", "Session 2\n~2 months", "Session 3\n~4 months"]
x = np.arange(3)
for i, (g, col, name) in enumerate([(1, C_TBI, "mTBI"), (0, C_CTRL, "Control")]):
    vals, ors = [], []
    for s in ["ses-01", "ses-02", "ses-03"]:
        d = tr[tr.session == s]
        vals.append(100 * d[d.is_tbi == g].late.mean())
    bars = ax.bar(x + (i - 0.5) * 0.40, vals, 0.36, color=col, linewidth=0, label=name)
    for b2, v in zip(bars, vals):
        ax.text(b2.get_x() + b2.get_width() / 2, v + 0.08, f"{v:.2f}%", ha="center",
                va="bottom", fontsize=8, color=INK2)
for xi, s in zip(x, ["ses-01", "ses-02", "ses-03"]):
    d = tr[tr.session == s]
    m = smf.gee("late ~ is_tbi", "participant_id", data=d, family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable()).fit()
    orr, pv = np.exp(m.params["is_tbi"]), m.pvalues["is_tbi"]
    ax.text(xi, 5.35, f"OR {orr:.1f}\n{'p='+format(pv,'.3f') if pv>=0.001 else 'p<0.001'}",
            ha="center", fontsize=8, color=INK if pv < 0.05 else MUTED,
            weight="bold" if pv < 0.05 else "normal")
ax.set_xticks(x); ax.set_xticklabels(labs)
ax.set_ylabel("lapse rate (%)"); ax.set_ylim(0, 6.2)
ax.set_title("Complete response failures, by session", loc="left")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.80), ncol=2)
despine(ax); ax.grid(axis="x", visible=False)

ax = axes[1]
S1 = pd.ExcelFile(f"{ROOT}/data/BigAgg_4BIDS.xlsx").parse("S1")
s1 = tr[tr.session == "ses-01"].groupby(["participant_id", "is_tbi", "Original_ID"]).late.mean().reset_index()
s1["cog"] = pd.to_numeric(s1.Original_ID.map(dict(zip(S1.SubID, S1.CogCtl_Fac))), errors="coerce")
for g, col, name in [(1, C_TBI, "mTBI"), (0, C_CTRL, "Control")]:
    d = s1[(s1.is_tbi == g)].dropna(subset=["cog"])
    ax.scatter(d.cog, 100 * d.late, s=26, color=col, alpha=0.7,
               edgecolor="#fcfcfb", linewidth=0.6, zorder=3, label=name)
    r, pv = stats.spearmanr(d.cog, d.late)
    z = np.polyfit(d.cog, 100 * d.late, 1)
    xs = np.linspace(d.cog.min(), d.cog.max(), 50)
    ax.plot(xs, np.polyval(z, xs), color=col, lw=2,
            ls="-" if pv < 0.05 else (0, (4, 3)), zorder=2)
    ax.text(0.98, 0.955 - 0.085 * (1 - g), f"{name}  \u03c1 = {r:+.2f}" + ("**" if pv < 0.01 else ("*" if pv < 0.05 else "  n.s.")),
            transform=ax.transAxes, color=col, fontsize=9, ha="right",
            weight="bold" if pv < 0.05 else "normal")
# one mTBI subject lapses on 29% of trials; plotting the full range flattens
# everyone else, so cap the axis and label the off-scale point rather than drop it
_off = s1[(100 * s1.late) > 13]
ax.set_ylim(-0.6, 13.5)
for _, _r in _off.iterrows():
    ax.annotate(f"{100*_r.late:.0f}%", xy=(_r.cog, 13.2), xytext=(-9, 0),
                textcoords="offset points", ha="right", va="center",
                fontsize=8, color=C_TBI)
    ax.plot([_r.cog], [13.2], marker="^", ms=7, color=C_TBI, clip_on=False, zorder=5)
ax.set_xlabel("cognitive-control factor score (session 1)")
ax.set_ylabel("lapse rate (%)")
ax.set_title("Lapses track cognitive control — only in the injured", loc="left")
despine(ax)
fig.suptitle("Acute mTBI elevates complete response failures more than errors or slowing",
             x=0.008, ha="left", fontsize=12, weight="bold")
fig.subplots_adjust(top=0.80, wspace=0.28)
fig.savefig(f"{ROOT}/eda/fig9_lapse_finding.png")
plt.close(fig)
print("wrote eda/fig9_lapse_finding.png")


# ---------------------------------------------------------------- fig 10
# The replicated effect, shown as a within-subject dose-response pooled over
# all three sessions. Supersedes fig7, whose left panel plots the pre-cue ->
# lapse effect that held-out data later excluded.
allses = []
for _s in ["ses-01", "ses-02", "ses-03"]:
    _t = load(_s)
    _r = _t[_t.correct == 1].dropna(subset=["rt"]).copy()
    _r["z_rt"] = _r.groupby("participant_id").rt.transform(lambda v: (v - v.mean()) / v.std(ddof=0))
    _r["ses"] = _s
    allses.append(_r)
A = pd.concat(allses, ignore_index=True)
A["uid"] = A.participant_id + "_" + A.ses

fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
ax = axes[0]
for nq, col, lab in [(5, C_ACC, None)]:
    A["q"] = A.groupby("uid").z_fcz.transform(
        lambda v: pd.qcut(v, nq, labels=False, duplicates="drop"))
    per = A.groupby(["uid", "q"]).z_rt.mean().unstack()
    m, se = per.mean(axis=0).values, per.sem(axis=0).values
    ax.errorbar(np.arange(nq), m, yerr=se, color=col, lw=2.4, marker="o", ms=7,
                capsize=3, mec="#fcfcfb", mew=0.9, zorder=3)
ax.axhline(0, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
ax.set_xticks(range(5)); ax.set_xticklabels(["1\nlow", "2", "3", "4", "5\nhigh"])
ax.set_xlabel("within-subject quintile of cue-evoked theta")
ax.set_ylabel("response time (z, within subject)")
ax.set_title(f"Stronger cue-evoked theta → faster response\n"
             f"{len(A):,} correct trials, {A.uid.nunique()} subject-sessions", loc="left")
despine(ax); ax.grid(axis="x", visible=False)

ax = axes[1]
for g, col, name in [(1, C_TBI, "mTBI"), (0, C_CTRL, "Control")]:
    d = A[A.is_tbi == g].copy()
    d["q"] = d.groupby("uid").z_fcz.transform(
        lambda v: pd.qcut(v, 5, labels=False, duplicates="drop"))
    per = d.groupby(["uid", "q"]).z_rt.mean().unstack()
    ax.errorbar(np.arange(5), per.mean(axis=0).values, yerr=per.sem(axis=0).values,
                color=col, lw=2.2, marker="o", ms=6, capsize=3, mec="#fcfcfb",
                mew=0.8, zorder=3, label=name)
ax.axhline(0, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
ax.set_xticks(range(5)); ax.set_xticklabels(["1\nlow", "2", "3", "4", "5\nhigh"])
ax.set_xlabel("within-subject quintile of cue-evoked theta")
ax.set_ylabel("response time (z, within subject)")
ax.set_title("Identical in both groups\ninteraction 95% CI [−0.040, +0.035]", loc="left")
ax.legend(loc="upper right")
despine(ax); ax.grid(axis="x", visible=False)
fig.suptitle("The one effect that replicated out-of-sample",
             x=0.008, ha="left", fontsize=12, weight="bold")
fig.subplots_adjust(top=0.78, wspace=0.30)
fig.savefig(f"{ROOT}/eda/fig10_theta_rt_coupling.png")
plt.close(fig)
print("wrote eda/fig10_theta_rt_coupling.png")
