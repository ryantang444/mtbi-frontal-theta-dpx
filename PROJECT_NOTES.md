# subproj: mTBI frontal theta synchrony (DPX task, ds005114)

> **READ `EDA_NOTES.md` FIRST (2026-12-12).** A full EDA found a real bug in
> the pipeline described below, and **it has since been fixed** — the live
> feature table is now `data/theta_features_csd_v2.csv` from
> `scripts/extract_theta_features_v2.py`. Everything below describes v1, which
> is kept only as the "before" half of the comparison. What changed:
>
> 1. **v1 applied CSD with no bad-channel handling.** 32/86 subjects carry at
>    least one railing electrode (up to 2255x the median channel SD), and CSD
>    is a spatial high-pass, so that contaminated FCz/F5/F6. `fcz_theta_power`
>    spanned 5.6 orders of magnitude in v1 and 1.7 in v2.
> 2. **v1 selected epochs from the broken `trial_type` column.** v2 decodes the
>    raw trigger codes instead, which gives the full 250 design trials per
>    subject (v1 median: 213) and correctly rejects sub-056/sub-079, whose
>    recordings use a different trigger scheme and whose v1 features were built
>    from ~1270 garbage epochs.
> 3. **v2 adds `fcz_theta_db`**, theta power relative to the pre-cue baseline,
>    which is comparable across subjects in a way absolute CSD power is not.
>
> **The headline result survived the fix and got more robust**: ispc_left
> mTBI 0.143 vs Control 0.195, d=-0.51, p=0.034 — and covarying log-power now
> gives p=0.029, where v1 gave p=0.107. The right-hemisphere trend disappeared
> (p=0.097 -> 0.225), which matches the paper *better* than v1 did. The §5/§8
> tables in EDA_NOTES.md supersede the "Key result so far" table below.
>
> Two other things EDA_NOTES.md establishes: per-trial behaviour (trial type,
> accuracy, RT) now exists for all 218 usable subject-sessions, so the "pooled
> all cue onsets" deviation below is a choice rather than a limitation; and the
> planned "predict symptom change" direction has usable n=42 with every
> EEG->symptom correlation null even on clean features — behaviour is the
> better outcome variable.

Status as of 2026-12-02. This is a second, independent course project alongside
`../main_proj` (which uses a different dataset, ds003522, and got a clean null
result across three models — see `../main_proj/scripts/` and its logs).

## Dataset

**OpenNeuro ds005114** — "EEG: DPX Cog Ctl Task in Acute Mild TBI" (James F.
Cavanagh, UNM Center for Brain Recovery and Repair, 2016-2018). CC0, BIDS.
Not fully downloaded locally (47.8GB zip / 56.5GB uncompressed — doesn't fit
in the ~23GB free on this machine). Instead, files are pulled directly from
OpenNeuro's public S3 bucket per-subject as needed:
`https://s3.amazonaws.com/openneuro.org/ds005114/<sub>/<ses>/eeg/...`
(public, anonymous GET and bucket-listing both work, no AWS credentials
needed).

- 91 participants: **57 mTBI, 34 Control** (binary; no "Chronic" group, unlike
  main_proj's dataset).
- mTBI diagnosed via ACRM criteria (LOC <=30min, GCS 13-15), recruited within
  ~2 weeks of injury from UNM Neurosurgery/ED. Controls age/sex-matched from
  the community.
- **Longitudinal with real attrition**: ses-01 (3-14 days post-injury, everyone
  has this), ses-02 (~2mo, ~79% of mTBI returned), ses-03 (~4mo, ~58%
  returned). Verified directly via S3 listing, not just the README's claim.
- 64-ch EEG (BrainVision ActiChamp, ref=CPz, ground=AFz), 500Hz, ~36.6min
  continuous recording per session, stored as EEGLAB `.set`/`.fdt` (NOT
  BrainVision format — use `mne.io.read_raw_eeglab`).
- **Task**: DPX / AX-CPT. Cue (A or B) -> random 2500-5000ms delay -> probe (X
  or Y) -> response. 250 trials/session, 5 blocks. Trial-type proportions:
  70% AX (habitual), 12.5% AY (reactive control), 12.5% BX (proactive
  control), 5% BY. In practice, raw trigger labeling for B-cue trials was
  inconsistent in at least one inspected subject (`Probe_bX_onset` label
  never appears; `CueBOnset` count didn't match `Probe_bY_onset` count) — so
  the current pipeline pools all cue onsets (A or B) rather than splitting by
  trial type. Splitting properly would need per-subject trigger-scheme
  validation first.
- **Extra metadata goldmine**: `code/BigAgg_4BIDS.xlsx` on the S3 bucket
  (sheets S1/S2/S3, ~375KB, trivial to pull) has symptom/outcome measures NOT
  in `participants.tsv`: NSI (somatic/cognitive/emotional), BDI, **FrSBe**
  (before/after), Rivermead, full neuropsych battery (TOMM, TOPF, HVLT-R,
  digit span, executive/WM composite factors), and real days-since-injury per
  visit. Joins to `participants.tsv` via `Original_ID` <-> `SubID` (NOT via
  `URSI` — the URSI values in the two files use different ID schemes and will
  NOT merge directly; verified this by trial and error, see below).
  Confirmed: 91/91 participants match on Original_ID/SubID; 88/88 of our EEG
  subjects have S1 symptom data; 75/88 have S2 follow-up.

## Why this dataset over the obvious alternative

Reference paper's key finding: **Cavanagh et al., PMC6992511** ("Joint
analysis of frontal theta synchrony and white matter following mild traumatic
brain injury"). No behavioral group differences in accuracy (mTBI just
overall slower RT). EEG: left-hemisphere FCz-F5 theta (4-8Hz) phase synchrony
(ISPC, inter-site phase clustering) reduced in mTBI vs Control; no
right-hemisphere (FCz-F6) group difference. Session-1 bilateral ISPC
predicted 2-month FrSBe symptom change *within* the mTBI group (r=-0.34,
p=.05) — a single correlation, not a model.

## Pipeline built so far

`scripts/extract_theta_features.py` — streams one subject at a time:
download raw `.set`/`.fdt` from S3 -> compute features -> append to CSV ->
**delete the raw files** (peak disk usage stays ~1 subject, ~300MB,
regardless of how many subjects get processed — necessary because the full
dataset doesn't fit on this machine). Resumable: re-running skips subjects
already in the output CSV.

Per subject: load with MNE, set VEOG/EKG channel types, bandpass 1-30Hz,
**set a standard 10-05 montage** (the .set file's own montage has channel
*names* but all-NaN positions — this is NOT optional, CSD needs it), apply
**current source density** (`mne.preprocessing.compute_current_source_density`)
as a Laplacian proxy, epoch around all cue onsets (-0.5 to 1.2s, baseline
-0.3 to 0s), Morlet TFR (4-8Hz, 3 cycles, complex output) at FCz/F5/F6,
compute FCz theta power (300-600ms window) and ISPC between FCz-F5 ("left")
and FCz-F6 ("right") (400-700ms window) — window choices and electrode pairs
match the paper.

## Key result so far: the CSD step matters enormously

Two runs, same pipeline, only the CSD step differs:

| | N | ISPC left: mTBI vs Control | ISPC right: mTBI vs Control |
|---|---|---|---|
| **Without CSD** (`data/theta_features.csv`) | 80 (55 mTBI/25 Ctrl) | 0.511 vs 0.490, p=0.45 (Welch) — **wrong direction** | 0.475 vs 0.476, p=0.96 |
| **With CSD** (`data/theta_features_csd.csv`) | 88 (56 mTBI/32 Ctrl) | 0.161 vs 0.233, **p=0.0405 (Welch) / p=0.0279 (MW)** — correct direction, significant | 0.160 vs 0.214, p=0.097 (trend only) |

The CSD version **replicates the paper's asymmetric pattern**: left
significant, right trend-only. Mechanism: CSD removes volume-conduction-
inflated apparent synchrony between physically nearby electrodes on a shared
reference, which is exactly what was masking the real effect without it.
FCz theta power alone was never significant in either version — consistent
with the paper (their significant group effect was on synchrony, not raw
power).

**Gotcha hit and fixed along the way**: the first CSD attempt used
`reject=dict(eeg=REJECT_UV)` (150-300uV) left over from the pre-CSD version —
CSD output is in different units (not volts), so an EEG-uV amplitude
threshold is meaningless post-CSD and was silently destroying most epochs.
Fixed by dropping hard rejection entirely for the CSD path (relying on the
>=15-epoch minimum and averaging over 100+ trials instead) — this actually
*improved* subject yield (88/91 vs 80/91 pre-CSD, since the old threshold was
too strict even for the non-CSD version: originally 150uV was dropping
~90% of trials for some subjects before being loosened to 300uV).

## Where main_proj and subproj stand relative to each other

- `main_proj` (ds003522, 3-stim oddball, mTBI/Control/Chronic 3-way): feature
  baseline, binary CNN, and 3-way CNN **all null** — every model landed at or
  below the majority-class baseline. Passive listening task, no behavioral
  readout to cross-check against.
- `subproj` (ds005114, DPX/AX-CPT, mTBI/Control binary): theory-driven feature
  (left frontal theta ISPC) **replicates a published effect** once CSD is
  applied. Active cognitive-control task with real per-trial behavior (RT,
  accuracy) and a genuine longitudinal design.

This contrast (passive oddball = nothing; active cognitive-control = real
effect) is itself worth a sentence in any writeup, independent of whatever
gets built next.

## Where this was headed next (not yet built)

Discussed and judged novel (replicating the paper is validation, not a new
result — these would be new):

1. **Predictive model of recovery** (top pick, builds directly on current
   pipeline): regress session-1 EEG features (ispc_left, ispc_right,
   fcz_theta_power) + baseline symptom severity against session-2 symptom
   *change* (FrSBe, NSI subscales, or Rivermead) within the mTBI group
   (n~56, fewer with confirmed S2 symptom data — need to check exact overlap
   of EEG-subjects x S2-symptom-subjects, not yet done). The paper only ran
   one univariate correlation; a cross-validated multivariate model would be
   a real step beyond that, and a modest/negative R^2 is still a reportable,
   honest result given the sample size.
2. **Does the EEG deficit itself resolve over time?** Re-run
   `extract_theta_features.py` pointed at ses-02/ses-03 (currently hardcoded
   to `ses-01` in `download()` and the events filename — needs a small
   parameterization) and test whether the mTBI-vs-Control ISPC-left gap
   shrinks from session 1 to later sessions as symptoms improve. The paper
   never tested whether the marker itself normalizes, only correlated
   baseline EEG with later symptoms.
3. **Behavior x neural coupling by control-demand trial type**: once the
   A/B x X/Y trigger-labeling inconsistency is sorted out per-subject,
   compute reactive-control cost (RT: AY vs AX) and proactive-control cost
   (RT: BX vs AX), and test whether those correlate with ispc_left deficit in
   mTBI but not Control. Paper didn't connect behavior to the synchrony
   measure at the individual-subject level.

No decision made yet on which to build first; #1 was favored in discussion
since it reuses the already-validated features directly, #2 is a close
second since it reuses the exact same extraction code unchanged except for
which session it points at.

## Practical notes for resuming

- Disk is tight (~23GB free on this machine) — do NOT bulk-download the
  dataset; keep using the per-subject stream-and-delete pattern.
- `data/_tmp_raw/` is scratch space for in-flight downloads; should be empty
  between runs (cleaned up automatically in `process_subject`'s `finally`
  block) — if a run crashes mid-subject, check it's not left full.
- `data/theta_features.csv` (no CSD) and `data/theta_features_csd.csv` (with
  CSD) are both kept for comparison — don't delete the non-CSD one, it's the
  "before" half of the key result above.
- torch has MPS available on this machine (`torch.backends.mps.is_available()
  == True`, no CUDA) — relevant if a model gets built here too, as it was in
  main_proj's CNN scripts (`device: mps` in their logs).
