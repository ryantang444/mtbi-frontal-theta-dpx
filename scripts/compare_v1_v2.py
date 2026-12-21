"""Compare the v1 (no bad-channel handling) and v2 (interpolated) theta
features, and re-run the headline group test plus the robustness checks that
v1 failed."""
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
pd.set_option("display.width", 240)

ROOT = "/Users/ryantang/school/sem7/NDS/subproj"
v1 = pd.read_csv(f"{ROOT}/data/theta_features_csd.csv")
v2 = pd.read_csv(f"{ROOT}/data/theta_features_csd_v2.csv")
for d in (v1, v2):
    d["grp"] = d.group.map({0: "mTBI", 1: "Control"})

print(f"=== coverage ===\n  v1: {len(v1)} subjects   v2: {len(v2)} subjects")
print(f"  v1 only: {sorted(set(v1.participant_id)-set(v2.participant_id))}")
print(f"  v2 only: {sorted(set(v2.participant_id)-set(v1.participant_id))}")
print(f"  v2 group split: mTBI={int((v2.group==0).sum())}  Control={int((v2.group==1).sum())}")

print("\n=== bad channels found ===")
print(f"  subjects with >=1 bad channel: {(v2.n_bad_channels>0).sum()}/{len(v2)}"
      f"   median={v2.n_bad_channels.median():.0f}  max={v2.n_bad_channels.max()}")
print(f"  max_sd_ratio: median={v2.max_sd_ratio.median():.0f}x  "
      f"min={v2.max_sd_ratio.min():.1f}x  max={v2.max_sd_ratio.max():.0f}x")
print(f"  by group: mTBI={v2[v2.group==0].n_bad_channels.mean():.2f}  "
      f"Control={v2[v2.group==1].n_bad_channels.mean():.2f}  "
      f"p={stats.mannwhitneyu(v2[v2.group==0].n_bad_channels, v2[v2.group==1].n_bad_channels).pvalue:.3f}")
top = v2.nlargest(5, "n_bad_channels")[["participant_id","grp","n_bad_channels","bad_channels","max_sd_ratio"]]
print(top.to_string(index=False))

print("\n=== fcz_theta_power: the artifact ===")
for name, d in [("v1", v1), ("v2", v2)]:
    p = d.fcz_theta_power
    print(f"  {name}: median={p.median():.3e}  min={p.min():.3e}  max={p.max():.3e}  "
          f"spread={np.log10(p.max()/p.min()):.1f} orders   n>1: {(p>1).sum()}")
print(f"  v2 fcz_theta_db: median={v2.fcz_theta_db.median():+.2f}  "
      f"range=[{v2.fcz_theta_db.min():+.2f}, {v2.fcz_theta_db.max():+.2f}]")
r1 = stats.pearsonr(v1.ispc_left, np.log10(v1.fcz_theta_power))
r2 = stats.pearsonr(v2.ispc_left, np.log10(v2.fcz_theta_power))
print(f"  ispc_left ~ log10(power):  v1 r={r1[0]:+.3f} p={r1[1]:.4f}   "
      f"v2 r={r2[0]:+.3f} p={r2[1]:.4f}")

print("\n=== n_cue_trials ===")
for name, d in [("v1", v1), ("v2", v2)]:
    print(f"  {name}: median={d.n_cue_trials.median():.0f}  "
          f"min={d.n_cue_trials.min()}  max={d.n_cue_trials.max()}")

print("\n=== headline group test ===")
def gtest(d, feat):
    a, b = d.loc[d.grp == "mTBI", feat], d.loc[d.grp == "Control", feat]
    dd = (a.mean()-b.mean())/np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)
    return dict(n=f"{len(a)}/{len(b)}", mTBI=round(a.mean(),4), Ctrl=round(b.mean(),4),
                d=round(dd,3), p_welch=round(stats.ttest_ind(a,b,equal_var=False).pvalue,4),
                p_MW=round(stats.mannwhitneyu(a,b).pvalue,4))
rows=[]
V1C = v1[~v1.participant_id.isin(["sub-056","sub-079"]) & (v1.n_cue_trials>=150)]
for feat in ["ispc_left","ispc_right","ispc_diff"]:
    rows.append(dict(version="v1 (as published in notes)", feature=feat, **gtest(v1,feat)))
    rows.append(dict(version="v1 + QC exclusions",        feature=feat, **gtest(V1C,feat)))
    rows.append(dict(version="v2 (bads interpolated)",    feature=feat, **gtest(v2,feat)))
print(pd.DataFrame(rows).sort_values(["feature","version"]).to_string(index=False))
for feat in ["fcz_theta_db"]:
    print(f"\n  {feat}: ", gtest(v2, feat))

print("\n=== the robustness check v1 failed ===")
for name, d in [("v1", v1), ("v2", v2)]:
    d = d.copy(); d["lp"]=np.log10(d.fcz_theta_power); d["is_ctrl"]=(d.group==1).astype(int)
    m0 = smf.ols("ispc_left ~ is_ctrl", data=d).fit()
    m1 = smf.ols("ispc_left ~ is_ctrl + lp", data=d).fit()
    m2 = smf.ols("ispc_left ~ is_ctrl + lp + age + sex + n_cue_trials", data=d).fit()
    hi = d[d.fcz_theta_power > d.fcz_theta_power.median()*100]
    print(f"  {name}: group alone p={m0.pvalues['is_ctrl']:.4f}  "
          f"| +log power p={m1.pvalues['is_ctrl']:.4f}  "
          f"| +power,age,sex,ntrials p={m2.pvalues['is_ctrl']:.4f}"
          f"  (n extreme-power subjects: {len(hi)})")

print("\n=== did individual subjects move? ===")
j = v1.merge(v2, on="participant_id", suffixes=("_v1","_v2"))
print(f"  ispc_left  v1 vs v2: r={stats.pearsonr(j.ispc_left_v1, j.ispc_left_v2)[0]:+.3f}  "
      f"mean |delta|={np.abs(j.ispc_left_v2-j.ispc_left_v1).mean():.3f}")
print(f"  ispc_right v1 vs v2: r={stats.pearsonr(j.ispc_right_v1, j.ispc_right_v2)[0]:+.3f}")
j["dl"] = j.ispc_left_v2 - j.ispc_left_v1
print("  biggest movers:")
print(j.reindex(j.dl.abs().nlargest(5).index)[
    ["participant_id","grp_v2","n_bad_channels","ispc_left_v1","ispc_left_v2"]].round(3).to_string(index=False))
v2.to_csv(f"{ROOT}/data/theta_features_csd_v2.csv", index=False)
