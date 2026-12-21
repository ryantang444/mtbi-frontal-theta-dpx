# ds005114 (DPX, mTBI vs Control) — exploratory data analysis

Run 2026-12-12. Complements `PROJECT_NOTES.md` (which documents the theta
pipeline and the CSD replication). Everything here is reproducible from
`scripts/` + `eda/`; figures in `eda/fig*.png`.

**Headline: the CSD bad-channel bug was found here and has since been fixed.**
§5 is the diagnosis; **§8 is the result of the fix** (`extract_theta_features_v2.py`,
`data/theta_features_csd_v2.csv`, run 2026-12-12). Short version: the artifact
is gone (power spread 5.6 -> 1.7 orders of magnitude), the left-ISPC
replication *survives and is now robust* to the adjustment that previously
killed it (p=0.034; covarying power p=0.029 where v1 gave p=0.107), the
right-hemisphere effect disappears entirely — which matches the paper better
than v1 did — and a newly usable baseline-normalised power feature turns out
to be the one that tracks behaviour.

---

## 1. What was pulled

- All 223 `*_events.tsv` from the OpenNeuro S3 bucket (~12.5 MB total) into
  `data/events/`. These are small enough to keep locally, unlike the raw
  `.set`/`.fdt` (~56 GB).
- Full S3 key listing in `data/s3_manifest.tsv` (1865 keys) — lets us map
  session availability without downloading any EEG.
- Four subjects' raw EEG streamed and deleted again, for the §5 diagnosis.

New scripts: `fetch_manifest_and_events.py`, `extract_behavior.py`,
`check_amplitude_scale.py`, `check_csd_blowup.py`, `make_eda_figures.py`.

## 2. Cohort and design (fig1, fig6)

91 participants, 57 mTBI / 34 Control. **Well matched**: age 29.5 vs 30.8
(p=0.59), sex 61% vs 50% female (p=0.40).

mTBI injury profile: median 11 days post-injury at visit 1 (IQR 9–13, range
1–16), GCS median 15 (range 13–15, n=44 recorded), LOC in 55/57, median LOC
duration 5 min (range 0.5–240). Mechanism is dominated by car accidents
(23/57).

**Session availability** (from the S3 manifest, `eda/session_availability.csv`):

| | ses-01 | ses-02 | ses-03 |
|---|---|---|---|
| mTBI | 57 (100%) | 44 (77%) | 31 (**54%**) |
| Control | 34 (100%) | 31 (91%) | 26 (**76%**) |

Attrition is **differential** — mTBI drop out substantially faster. Any
longitudinal claim compared across raw session means is confounded by this
(see §6). 223 subject-sessions of EEG exist in total.

**The `Notes` sheet of `BigAgg_4BIDS.xlsx` has an `Excludes` column** listing
10 participant IDs with reasons (pre-existing TBI, >14 days post-injury, no
LOC, intervening TBI between S2 and S3, three mid-assessment disenrollments).
Checked: **all 10 were already removed before BIDS conversion** — none appear
in `participants.tsv`. No filtering needed. (S1/S2/S3 sheets have 93 rows vs
91 participants for this reason.)

Merge key confirmed again: `participants.tsv.Original_ID` <-> sheet `SubID`,
91/91, and `Group` agrees with `ControlEquals1` 100%. Do **not** use `URSI`.

**Data-cleaning trap**: the symptom sheets use the strings `'m'` and `'na'` as
missing-value sentinels inside otherwise numeric columns, so a naive read
gives object-dtype columns and silently breaks arithmetic. Always
`pd.to_numeric(..., errors='coerce')`. `RivermeadTotal` is `'na'` for every
Control (it is an mTBI-only instrument) — usable within mTBI only.

## 3. Symptom and neuropsych data (eda/s1_symptom_group_diffs.csv)

Large, coherent group differences at session 1 — this cohort is genuinely
symptomatic, which matters because it means there is real variance to predict:

| measure | mTBI | Control | d | p |
|---|---|---|---|---|
| NSI somatic | 11.56 | 2.55 | 1.15 | <1e-4 |
| Pain rating | 4.96 | 1.00 | 1.87 | <1e-4 |
| NSI cognitive | 5.02 | 1.48 | 0.94 | <1e-4 |
| HVLT-R delayed recall (T) | 37.14 | 48.85 | −0.98 | <1e-4 |
| NSI emotional | 8.33 | 3.55 | 0.89 | 1e-4 |
| BDI total | 12.89 | 6.26 | 0.71 | 0.001 |
| Exec composite | 0.60 | 0.95 | −0.71 | 0.001 |
| FrSBe total (after) | 60.37 | 52.27 | 0.49 | 0.025 |

Follow-up coverage: S2 symptom data for 78/91, S3 for 62/91. Median S1→S2
gap 58 days, S2→S3 63 days.

## 4. Behavior — recovered from the trigger codes (fig2)

**The BIDS `trial_type` column is unusable and was never used before.** For
sub-001 it labels 205 events `CueAOnset` vs 7 `CueBOnset`, never emits
`Probe_bX_onset` at all, and files 60 real cue/probe events under `STATUS`
(every trigger code ≥13 is misfiled). `PROJECT_NOTES.md` recorded this as
"inconsistent labeling" and pooled all trial types as a result.

The raw `value` codes are completely clean and fully decode. Scheme recovered
in `scripts/extract_behavior.py`:

```
cue    1..36 = 1 + 6*cue_id + probe_id        cue_id, probe_id in 0..5
probe 51..86 = cue code + 50                  (0 mismatches in 51,786 trials)
cue_id   0 = valid cue "A",   1..5 = invalid cues B1..B5
probe_id 0 = valid probe "X", 1..5 = invalid probes Y1..Y5
cue-slot responses    37 correct | 38, 40 error/omission
probe-slot responses  43 correct target (AX only) | 41 correct non-target
                      42 error on AX | 44 error on non-AX | 46 late/no response
non-trial  99 practice, 149 block marker, rare 50/100/101/200/201/255
```

Three independent lines of evidence fix the `cue_id`/`probe_id` assignment
(the code arithmetic alone leaves AY and BX interchangeable, since both are
12.5% of trials):

1. **Causal** — the probe is not yet on screen when the cue response is
   emitted, so only the true cue factor can modulate cue-locked RT.
   `cue_id = (code-1)//6` gives a −0.176 s valid-vs-invalid effect with levels
   1–5 flat (0.638–0.650 s); the transposed reading gives only −0.029 s.
2. **Behavioral** — the resulting conditions show the textbook dual-mechanisms
   pattern (below).
3. It agrees with the dataset's own labeler on the one factor that labeler got
   right (it calls codes 2–6 `Probe_aY_onset`).

Decoded proportions match the stated design almost exactly — **AX 68.8%,
AY 12.6%, BX 12.4%, BY 6.2%** (design: 70 / 12.5 / 12.5 / 5), across 51,786
trials in 218 subject-sessions.

Pooled ses-01 condition means (this is the validation that the decode is real):

| | AX | AY | BX | BY |
|---|---|---|---|---|
| median RT, correct | 0.571 | **0.784** | **0.533** | 0.567 |
| error rate | 0.037 | 0.099 | **0.248** | 0.032 |

AY slowest (expectancy violation → conflict), BX fastest (the cue already
specifies the answer → proactive preparation) but most error-prone (X is the
prepotent target stimulus). Overall accuracy 90.9%.

**Group differences at ses-01 are weak**, consistent with Cavanagh et al.
reporting no accuracy difference and only general RT slowing:

- late/no-response rate **2.4% mTBI vs 0.5% Control, d=0.47, p=0.019** (Welch;
  MW p=0.094) — the one measure that separates groups, and it is an omission
  measure rather than a speed or accuracy one.
- accuracy 0.899 vs 0.934, p=0.058 (MW p=0.49)
- RT 0.597 vs 0.570 s, d=0.21, p=0.34 — right direction, not significant
- the derived dual-mechanisms indices (reactive RT cost, proactive error cost,
  PBI) show nothing (all p>0.48)

Outputs: `data/behavior_trials.csv.gz` (51,786 trials),
`data/behavior_summary.csv` (218 subject-sessions),
`eda/behavior_group_diffs_ses01.csv`, `eda/behavior_qc.csv`.

### Sessions that do not decode

- **sub-056 ses-01 and sub-079 ses-01 use a completely different trigger
  scheme** (BrainVision `R`-port codes `R 2`, `R 3`, … plus `S 1`–`S 13`).
  Not decodable with the above — and see §5, they also corrupt the EEG features.
- sub-047 ses-02, sub-090 ses-03: practice block only, task aborted.
- sub-048 ses-02: events file is empty (one `boundary` row).

## 5. The CSD / bad-channel problem (fig3, fig4) — **fix this first**

### 5a. Two subjects' theta features are built on garbage epochs

`extract_theta_features.py` selects epochs with
`events_df["trial_type"].isin(["CueAOnset","CueBOnset"])` — i.e. it trusts the
broken label column. For the two odd-scheme subjects that filter matches
~1270 events instead of ~213:

| | n_cue_trials | should be |
|---|---|---|
| sub-056 (mTBI) | **1269** | ~213 |
| sub-079 (Control) | **1271** | ~213 |

Their `ispc_left` values (0.283 and 0.139) are currently in the headline
result. sub-063 is also marginal at n=27 epochs.

Removing them does **not** hurt the result — it slightly helps:

| set | n | mTBI | Control | Welch p | MW p |
|---|---|---|---|---|---|
| as-is (88), what PROJECT_NOTES reports | 56/32 | 0.161 | 0.233 | 0.0405 | 0.0279 |
| drop sub-056, sub-079 | 55/31 | 0.159 | 0.236 | **0.0323** | 0.0208 |
| also drop n_cue_trials<150 | 54/31 | 0.161 | 0.236 | 0.0374 | 0.0262 |

Right-hemisphere stays a trend throughout (p≈0.09–0.10), so the published
asymmetry still replicates.

### 5b. The real problem: CSD with no bad-channel handling

`fcz_theta_power` spans **5.6 orders of magnitude** across subjects (median
0.0014, max 141.8) — not biologically possible. Seven subjects sit above 1,
and they skew Control (5/31 Control vs 2/55 mTBI, Fisher p=0.093) and have
higher ISPC (mean 0.274 vs 0.179). `ispc_left` correlates with
log10(power) at **r=+0.395, p<0.001**.

Diagnosed directly from the raw data (`eda/amplitude_scale_check.log`,
`eda/csd_blowup_check.log`). It is **not** a units problem and **not** raw
artifacts — raw FCz amplitude is near-identical across subjects. It is bad
channels interacting with CSD:

| subject | fcz_theta_power | worst channel SD ÷ median SD | post-CSD FCz SD |
|---|---|---|---|
| sub-074 | 141.8 | **1295×** (CP4, 33 mV) | 3.67 |
| sub-051 | 35.8 | **1703×** (CP3, 18 mV) | 1.82 |
| sub-001 | 0.056 | 912× (T7, 9 mV) | 0.26 |
| sub-002 | 0.00054 | **6.5×** (no bad channel) | 0.0062 |

Most subjects carry one or two dead/railing electrodes at ~1000× normal
amplitude. The spherical-spline Laplacian is a spatial high-pass: a single
railing electrode contaminates the whole montage, FCz/F5/F6 included. The
subject with no bad channel has by far the lowest power, and the ordering of
`fcz_theta_power` tracks bad-channel severity exactly.

This matters for ISPC, not just power: a contaminating component shared across
FCz, F5 and F6 inflates their apparent phase synchrony. Which is visible
statistically:

| model for ispc_left | p(group) |
|---|---|
| group alone | **0.016** |
| excluding the 7 high-power subjects | 0.065 (MW 0.036) |
| + log10(power) covariate | 0.088 |
| + log10(power) + age + sex + n_trials | 0.130 |
| rank(ispc) ~ group + rank(log power) | **0.044** |

So the replication is **not robust to the artifact**. It is not refuted either
— the rank-based version survives, and the CSD-vs-no-CSD contrast in
`PROJECT_NOTES.md` still stands. But the honest statement right now is "p≈0.03
unadjusted, p≈0.09 adjusted for an artifact we should have removed instead of
adjusted for."

**The fix** — done, see §8: before `compute_current_source_density`, detect bad
channels per subject by channel SD relative to the across-channel median, mark
them in `raw.info['bads']`, and `raw.interpolate_bads()`; report theta power as
dB relative to baseline as well as absolute.

Other QC notes: 3 subjects (sub-036, sub-066, sub-073) are missing from
`theta_features_csd.csv` entirely. `data/_tmp_raw/` still holds 88 MB of
sub-036 raw files from a crashed run on 2026-12-02 — that is the same subject,
so its extraction likely died mid-subject. `ispc_right` correlates with age
(r=0.272, p=0.012); groups are age-matched so this does not drive the group
effect, but it is worth carrying as a covariate.

## 6. Longitudinal structure (fig5)

Raw session means look like a clean dissociation — Controls improve, mTBI
don't:

| BX error rate | ses-01 | ses-02 | ses-03 |
|---|---|---|---|
| Control | 0.219 | 0.156 | 0.132 |
| mTBI | 0.265 | 0.300 | 0.208 |

**This is mostly an attrition artifact.** Mixed models
(`outcome ~ session * group + (1|subject)`, n=204 sessions) give only trends:
err_BX interaction p=0.079, overall error rate p=0.085, RT p=0.18. Restricted
to the 48 completers with all three sessions, the ses-01→ses-03 change does
not differ by group for any measure (err_BX: mTBI +0.048 vs Control −0.019,
p=0.19). Do not report the marginal means without the completers analysis.

## 7. Direction #1 (predict symptom change) — coverage and a warning

`PROJECT_NOTES.md` flagged "need to check exact overlap of EEG-subjects ×
S2-symptom-subjects, not yet done". Now done.

**n = 43.** mTBI subjects with QC-clean ses-01 EEG features *and* both S1 and
S2 symptom scores: 43 for NSI/BDI/FrSBe, 42 for Rivermead and the neuropsych
factors. (Controls: 28–29, usable as a comparison arm.) Analysis-ready joined
table written to `data/analysis_table_ses01.csv` (86 rows × 39 cols, with
`d_<measure>` change scores precomputed).

Symptoms do improve: NSI somatic −3.3 on average (53% improved), NSI cognitive
−0.8, BDI −0.3. FrSBe total change is +2.0 with SD 15.8 — very noisy.

**The warning:** every univariate ses-01-EEG → symptom-change correlation in
the mTBI group is null.

| | ΔNSIsoma | ΔNSIcog | ΔNSIemo | ΔBDI | ΔFrSBe |
|---|---|---|---|---|---|
| ispc_left | +0.01 | −0.04 | +0.08 | +0.05 | −0.04 |
| ispc_right | +0.05 | +0.19 | +0.07 | +0.10 | +0.16 |
| ispc_diff | −0.06 | −0.24 | +0.04 | −0.09 | −0.11 |

(Spearman rho, n=43, all p>0.12.) In particular **the paper's own reported
result — bilateral ses-1 ISPC predicting 2-month FrSBe change, r=−0.34,
p=.05 — does not reproduce** in these features (rho=−0.04).

EEG↔behavior at ses-01 is also null: 24 feature×behavior correlations, one
nominal hit (ispc_right ~ RT within mTBI, rho=+0.298, p=0.029), which does not
survive any correction.

So direction #1 as planned is likely to produce another null, from n=43 with
no univariate signal. Three options, in order of my preference:

1. **Fix §5b first, then re-check.** The features feeding all of this are
   contaminated. It is premature to call direction #1 dead on artifact-laden
   predictors; this is cheap (one pipeline change, one re-run) and it is
   required for any writeup regardless.
2. **Switch the outcome from symptoms to behavior.** The late-response rate
   (2.4% vs 0.5%, the only ses-01 group separator) and the BX error rate are
   now available for all 218 sessions at zero extra cost, and behavior is
   measured far more reliably than self-reported symptom change.
3. Direction #2 (does the EEG deficit normalize?) reuses the extraction code
   unchanged except for the session, and now has an attrition-aware framing
   from §6 — but needs the §5b fix even more, since it compares across sessions.

---

## 8. Result of the fix — `theta_features_csd_v2.csv` (fig3, fig4)

`scripts/extract_theta_features_v2.py`, run over all 91 subjects on
2026-12-12 (889 s). v1's `extract_theta_features.py` and its output are kept
as the "before" half. Three changes: bad-channel interpolation before CSD;
cue onsets decoded from trigger codes instead of the broken `trial_type`
column; theta power additionally reported as dB relative to the pre-cue
baseline.

**86 subjects (54 mTBI / 32 Control).** Five rejected, all for principled
reasons visible in the log: sub-056 and sub-079 (the odd trigger scheme — 0
decodable cues, exactly the outcome §5a wanted), and sub-063 / sub-066 /
sub-073 (29, 1 and 8 decodable cues — genuinely aborted sessions). sub-036,
which v1 lost to a mid-run crash, is now included.

### The artifact is gone

| | v1 | v2 |
|---|---|---|
| `fcz_theta_power` spread | **5.6 orders of magnitude** | **1.7** |
| subjects with power > 1 | 7 | **0** |
| `n_cue_trials` (median / min) | 213 / 27 | **250 / 200** |

Trial counts now hit 250 exactly — the true design count — because the
trigger-code decode recovers the ~17% of cues the label column misfiled.

Bad channels were widespread: **32/86 subjects had at least one** (median 0,
max 10, worst channel 2255× the median channel SD). Not confounded with group
(mTBI 0.61 vs Control 1.38 bad channels on average, p=0.145), though the
imbalance runs in the direction that would have inflated Control ISPC — which
is what v1 showed.

### The replication survives and is now robust

| feature | version | mTBI | Control | d | Welch p | MW p |
|---|---|---|---|---|---|---|
| ispc_left | v1 (as PROJECT_NOTES reports) | 0.161 | 0.233 | −0.49 | 0.0405 | 0.0279 |
| ispc_left | **v2** | 0.143 | 0.195 | **−0.51** | **0.0336** | **0.0449** |
| ispc_right | v1 | 0.160 | 0.214 | −0.39 | 0.0973 | 0.0950 |
| ispc_right | **v2** | 0.141 | 0.168 | −0.28 | **0.2248** | 0.3413 |

Effect size on the left is unchanged (d −0.49 → −0.51) but now comes from
clean data. The right-hemisphere trend **disappears** (p 0.097 → 0.225) — v2
is therefore a *better* match to the paper, which reported no right-hemisphere
group difference at all, not a trend.

The robustness check v1 failed now passes:

| model for ispc_left | v1 | v2 |
|---|---|---|
| group alone | 0.0215 | 0.0172 |
| + log10(power) | **0.1073** | **0.0292** |
| + log10(power) + age + sex + n_trials | 0.1335 | 0.0570 |

Individual subjects moved a lot (ispc_left v1 vs v2 r=+0.735, mean |Δ|=0.044),
and the biggest movers are exactly the subjects with the most bad channels —
sub-054 0.661 → 0.171 (2 bads), sub-010 0.746 → 0.272 (3), sub-033 0.586 →
0.209 (6). The v1 outliers were artifact, not biology.

ispc_left still correlates with log-power (r=+0.344, p=0.001). With the
railing electrodes gone this is plausibly real — stronger theta gives more
reliable phase estimates — rather than artifactual, and it no longer
overwhelms the group effect.

### The new power feature is the one that tracks behaviour

`fcz_theta_db` (baseline-normalised; median +0.55 dB, range −3.3 to +6.5) was
impossible to use in v1. It shows no group difference (p=0.286, consistent
with the paper), but unlike ISPC it correlates with behaviour:

| | all 86 | within mTBI (n=54) |
|---|---|---|
| ~ median RT | **rho −0.330, p=0.002** | −0.241, p=0.079 |
| ~ accuracy | +0.224, p=0.038 | +0.280, p=0.040 |
| ~ late-response rate | −0.269, p=0.012 | **rho −0.371, p=0.006** |
| ~ BX error rate | −0.183, p=0.091 | −0.235, p=0.088 |

ISPC remains unrelated to behaviour (best: ispc_right ~ RT within mTBI,
rho=+0.232, p=0.091). These are uncorrected across ~20 tests, so treat the
p≈0.04 entries as suggestive; the RT (p=0.002) and within-mTBI late-response
(p=0.006) results are the ones worth building on.

**This joins up with §4.** The one behavioural measure that separates the
groups is the late/no-response rate (2.4% vs 0.5%, p=0.019), and within mTBI
the strongest neural correlate of that same measure is weaker cue-locked
frontal theta (rho=−0.371). "Acute mTBI patients lapse more, and the patients
who lapse most have the weakest cue-locked frontal-midline theta" is a
coherent, behaviourally-anchored claim, and it is *new* rather than a
replication.

### Direction #1 is still null on clean features

n=42 mTBI with v2 features and S1+S2 symptom scores. Every ISPC → symptom
change correlation remains null (|rho| ≤ 0.20, all p > 0.19), including the
paper's FrSBe result (rho=−0.004). The only nominal hit is fcz_theta_db →
ΔBDI (rho=−0.340, p=0.03), which would not survive correction across the 20
tests run. So the predictors were not the problem: the §7 recommendation
stands and is now better supported — **switch the outcome from self-reported
symptom change to behaviour**, where real signal exists.

`data/analysis_table_ses01.csv` has been rebuilt on v2 features and now also
carries the ses-01 behavioural summary columns (86 rows).
