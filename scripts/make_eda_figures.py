"""EDA figures for ds005114 (DPX, mTBI vs Control). Writes PNGs to eda/."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDA = os.path.join(HERE, "eda")

# validated categorical slots 1-2 (see dataviz validator: all checks pass, light mode)
C_TBI, C_CTRL = "#eb6834", "#2a78d6"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BAD = "#b0382a"

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 9,
    "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.labelcolor": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight",
})

def despine(ax, keep=("left",)):
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(s in keep)
    ax.grid(axis="x", visible=False)

# ---------------------------------------------------------------- load
p = pd.read_csv(f"{HERE}/data/participants.tsv", sep="\t")
p["grp"] = p.Group.map({0: "mTBI", 1: "Control"})
v1feat = pd.read_csv(f"{HERE}/data/theta_features_csd.csv")
v1feat["grp"] = v1feat.group.map({0: "mTBI", 1: "Control"})
feat = pd.read_csv(f"{HERE}/data/theta_features_csd_v2.csv")
feat["grp"] = feat.group.map({0: "mTBI", 1: "Control"})
feat["qc_fail"] = False          # v2 rejects bad sessions at extraction time
clean = feat
beh = pd.read_csv(f"{HERE}/data/behavior_summary.csv").merge(
    p[["participant_id", "Group", "grp"]], on="participant_id")
beh = beh[beh.n_trials > 150]
avail = pd.read_csv(f"{HERE}/eda/session_availability.csv")

GRPS = ["mTBI", "Control"]
COL = {"mTBI": C_TBI, "Control": C_CTRL}

def legend_groups(ax, **kw):
    ax.legend(handles=[Line2D([], [], color=COL[g], lw=2.4, label=g) for g in GRPS], **kw)

# ---------------------------------------------- fig 1: cohort & attrition
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
ax = axes[0]
sess = ["ses-01", "ses-02", "ses-03"]
x = np.arange(3); w = 0.36
for i, g in enumerate(GRPS):
    n = [int((avail[avail.grp == g][s] > 0).sum()) for s in sess]
    bars = ax.bar(x + (i - 0.5) * (w + 0.02), n, w, color=COL[g], label=g,
                  linewidth=0)
    base = n[0]
    for xi, v in zip(bars, n):
        ax.text(xi.get_x() + xi.get_width() / 2, v + 1.2, f"{v}\n{100*v/base:.0f}%",
                ha="center", va="bottom", fontsize=7.5, color=INK2, linespacing=1.3)
ax.set_xticks(x); ax.set_xticklabels(["Session 1\n(3-14 d)", "Session 2\n(~2 mo)", "Session 3\n(~4 mo)"])
ax.set_ylabel("subjects with EEG on S3"); ax.set_ylim(0, 70)
ax.set_title("Differential attrition: mTBI drop out faster", loc="left")
legend_groups(ax, loc="upper right"); despine(ax)

ax = axes[1]
for i, g in enumerate(GRPS):
    v = p[p.grp == g].age.values
    jit = np.random.default_rng(0).normal(0, 0.055, len(v))
    ax.scatter(np.full(len(v), i) + jit, v, s=16, color=COL[g], alpha=0.65,
               edgecolor="#fcfcfb", linewidth=0.6, zorder=3)
    ax.plot([i - 0.22, i + 0.22], [v.mean()] * 2, color=INK, lw=2, zorder=4)
    ax.text(i + 0.27, v.mean(), f"mean {v.mean():.1f}", va="center", fontsize=7.5, color=INK2)
ax.set_xticks([0, 1]); ax.set_xticklabels([f"mTBI\nn={(p.grp=='mTBI').sum()}",
                                           f"Control\nn={(p.grp=='Control').sum()}"])
ax.set_ylabel("age (years)"); ax.set_xlim(-0.5, 1.6)
ax.set_title("Groups matched on age (p = 0.59) and sex (p = 0.40)", loc="left")
despine(ax)
fig.savefig(f"{EDA}/fig1_cohort_attrition.png"); plt.close(fig)

# ------------------------------------- fig 2: task decode validation
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
conds = ["AX", "AY", "BX", "BY"]
pct = {"AX": "70%", "AY": "12.5%", "BX": "12.5%", "BY": "5%"}
s1 = beh[beh.session == "ses-01"]
for ax, (pre, lab, fmt) in zip(axes, [("rt_", "median RT, correct trials (s)", "{:.3f}"),
                                      ("err_", "error rate", "{:.1%}")]):
    xx = np.arange(4)
    for i, g in enumerate(GRPS):
        vals = [s1.loc[s1.grp == g, pre + c].mean() for c in conds]
        bars = ax.bar(xx + (i - 0.5) * 0.40, vals, 0.36, color=COL[g], linewidth=0)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, " " + fmt.format(v), ha="center",
                    va="bottom", fontsize=7, color=INK2, rotation=90)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{c}\n{pct[c]}" for c in conds])
    ax.set_ylabel(lab); despine(ax)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
axes[0].set_title("AY is slowest (conflict); BX is fastest (proactive)", loc="left")
axes[1].set_title("BX is most error-prone (prepotent-X capture)", loc="left")
legend_groups(axes[0], loc="upper left")
fig.savefig(f"{EDA}/fig2_task_validation.png"); plt.close(fig)

# ------------------------------------- fig 3: theta features by group
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
rng = np.random.default_rng(1)
for ax, featname, ttl in zip(axes, ["ispc_left", "ispc_right"],
                             ["Left FCz-F5 ISPC: mTBI < Control (p = 0.034)",
                              "Right FCz-F6 ISPC: no group difference (p = 0.22)"]):
    for i, g in enumerate(GRPS):
        d = clean[clean.grp == g]
        v = d[featname].values
        ax.scatter(np.full(len(v), i) + rng.normal(0, 0.06, len(v)), v, s=18,
                   color=COL[g], alpha=0.6, edgecolor="#fcfcfb", linewidth=0.6, zorder=3)
        ax.plot([i - 0.24, i + 0.24], [v.mean()] * 2, color=INK, lw=2.2, zorder=5)
        ax.text(i + 0.29, v.mean(), f"{v.mean():.3f}", va="center", fontsize=8, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(GRPS)
    ax.set_ylabel("inter-site phase clustering"); ax.set_xlim(-0.55, 1.7)
    ax.set_title(ttl, loc="left"); despine(ax)
fig.savefig(f"{EDA}/fig3_theta_by_group.png"); plt.close(fig)

# ------------------------------------- fig 4: the artifact, before and after
fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0), sharey=True)
from scipy import stats as st
for ax, d, ttl in [(axes[0], v1feat, "v1 — CSD with no bad-channel handling"),
                   (axes[1], feat, "v2 — bad channels interpolated first")]:
    d = d.copy(); d["lp"] = np.log10(d.fcz_theta_power)
    for g in GRPS:
        sdf = d[d.grp == g]
        ax.scatter(sdf.lp, sdf.ispc_left, s=28, color=COL[g], alpha=0.75,
                   edgecolor="#fcfcfb", linewidth=0.7, zorder=3, label=g)
    r, pv = st.pearsonr(d.lp, d.ispc_left)
    span = np.log10(d.fcz_theta_power.max() / d.fcz_theta_power.min())
    ax.set_xlabel("log$_{10}$ FCz theta power")
    ax.set_title(f"{ttl}\nspans {span:.1f} orders of magnitude · r = {r:+.3f}",
                 loc="left", fontsize=9.5)
    ax.set_xlim(-3.8, 2.6); despine(ax)
axes[0].set_ylabel("ispc_left")
axes[0].legend(loc="upper left")
fig.savefig(f"{EDA}/fig4_power_artifact.png"); plt.close(fig)

# ------------------------------------- fig 5: longitudinal
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
for ax, m, lab in zip(axes, ["err_BX", "rt_all"],
                      ["BX error rate", "median RT, correct (s)"]):
    for g in GRPS:
        s = beh[beh.grp == g].groupby("session")[m].agg(["mean", "sem", "size"])
        xs = np.arange(len(s))
        ax.errorbar(xs, s["mean"], yerr=s["sem"], color=COL[g], lw=2.2, marker="o",
                    ms=6, capsize=3, mec="#fcfcfb", mew=0.8, zorder=3)
        ax.text(xs[-1] + 0.08, s["mean"].iloc[-1], g, color=COL[g], va="center", fontsize=8.5)
        for xi, (mu, _, n) in zip(xs, s.values):
            ax.text(xi, ax.get_ylim()[0], f"n={int(n)}", ha="center", fontsize=6.5, color=MUTED)
    ax.set_xticks(range(3)); ax.set_xticklabels(["S1", "S2", "S3"]); ax.set_xlim(-0.25, 2.5)
    ax.set_ylabel(lab); despine(ax)
axes[0].set_title("Apparent divergence…", loc="left")
axes[1].set_title("…but driven by who dropped out, not within-subject change", loc="left")
fig.savefig(f"{EDA}/fig5_longitudinal.png"); plt.close(fig)

# ------------------------------------- fig 6: data availability map
xl = pd.ExcelFile(f"{HERE}/data/BigAgg_4BIDS.xlsx")
sym = {k: xl.parse(k) for k in ["S1", "S2", "S3"]}
rows = []
bset = set(beh[beh.session == "ses-01"].participant_id)
for _, r in p.sort_values(["Group", "participant_id"]).iterrows():
    pid, oid = r.participant_id, r.Original_ID
    a = avail.set_index("sub")
    def has_sym(k, oid):
        df = sym[k]; row = df[df.SubID == oid]
        if not len(row): return 0
        cols = [c for c in df.columns if c not in ("URSI", "SubID", "ControlEquals1")]
        return int(pd.to_numeric(row[cols].iloc[0], errors="coerce").notna().any())
    rows.append([
        int(a.loc[pid, "ses-01"] > 0) if pid in a.index else 0,
        int(a.loc[pid, "ses-02"] > 0) if pid in a.index else 0,
        int(a.loc[pid, "ses-03"] > 0) if pid in a.index else 0,
        int(pid in bset),
        int(pid in set(clean.participant_id)),
        has_sym("S1", oid), has_sym("S2", oid), has_sym("S3", oid), r.Group])
M = pd.DataFrame(rows, columns=["EEG S1", "EEG S2", "EEG S3", "behavior S1",
                                "theta (QC-pass)", "sympt S1", "sympt S2", "sympt S3", "g"])
fig, ax = plt.subplots(figsize=(9.6, 3.3))
cols = [c for c in M.columns if c != "g"]
img = np.zeros((len(cols), len(M)))
for j, c in enumerate(cols):
    img[j] = M[c].values
rgb = np.ones(img.shape + (3,))
for j in range(img.shape[0]):
    for i in range(img.shape[1]):
        if img[j, i]:
            h = C_TBI if M.g.iloc[i] == 0 else C_CTRL
            rgb[j, i] = matplotlib.colors.to_rgb(h)
        else:
            rgb[j, i] = matplotlib.colors.to_rgb("#efeee9")
ax.imshow(rgb, aspect="auto", interpolation="nearest")
ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=8)
ntbi = int((M.g == 0).sum())
ax.axvline(ntbi - 0.5, color=INK, lw=1.2)
ax.set_xticks([ntbi / 2, ntbi + (len(M) - ntbi) / 2])
ax.set_xticklabels([f"mTBI (n={ntbi})", f"Control (n={len(M)-ntbi})"], fontsize=9)
for j, c in enumerate(cols):
    ax.text(len(M) + 0.8, j, f"{int(M[c].sum())}", va="center", fontsize=8, color=INK2)
ax.text(len(M) + 0.8, -1.0, "total", va="center", fontsize=7.5, color=MUTED)
ax.set_title("Data availability per subject (filled = present, grey = missing)", loc="left")
ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
fig.savefig(f"{EDA}/fig6_availability.png"); plt.close(fig)
print("wrote 6 figures to eda/")
