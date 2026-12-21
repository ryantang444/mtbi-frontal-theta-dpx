# Working log — ds005114 novel-result hunt

Append-only running log so this work can be resumed or audited by a different
session. Started 2026-12-12, continuing from `EDA_NOTES.md` (EDA + the CSD
bad-channel fix) and `PROJECT_NOTES.md` (original replication).

**Read order for a fresh session:** `PROJECT_NOTES.md` banner -> `EDA_NOTES.md`
(esp. §4 trigger decode, §5 the CSD bug, §8 the fix) -> this file.

---

## The hypothesis being tested

**mTBI is not a deficit of cognitive control; it is a deficit of control
*stability*.** Acute mild TBI patients are not reliably worse at the DPX task
— they are *intermittently* worse, and the same instability shows up in the
EEG as increased trial-to-trial variability rather than a weaker mean
response.

### Why this framing, and why it is not just a relabelling

The motivating observation is an apparent contradiction in our own v2 results:

- mean cue-locked frontal theta power (`fcz_theta_db`): **no group difference**
  (p=0.286)
- FCz-F5 theta ISPC: **reduced in mTBI** (p=0.034)

ISPC is *by construction* a measure of across-trial consistency — it is the
resultant length of per-trial phase-difference vectors. A reduction in ISPC
with no reduction in mean power is exactly the signature of a response that is
equally strong on average but less reproducible from trial to trial. The
standard reading in this literature (including the reference paper) is
"reduced fronto-lateral synchrony/connectivity". The variability account is a
competing, more parsimonious explanation of the same number, and it makes
*different, falsifiable predictions* about measures nobody has looked at.

### Predictions

| # | Prediction | Status |
|---|---|---|
| P1 | mean theta power: no group difference | confirmed (p=0.286, §8 EDA_NOTES) |
| P2 | ISPC (across-trial consistency): reduced in mTBI | confirmed (p=0.034) |
| P3 | behaviour: the RT *tail* (ex-Gaussian tau) is elevated in mTBI, the modal RT (mu) is not | |
| P4 | lapses (late/no-response) elevated, but *errors* are not | confirmed, see below |
| P5 | trial-to-trial *variability* of theta power elevated in mTBI, despite equal mean | |
| P6 | within subjects, neural variability tracks behavioural variability / lapse rate | |
| P7 | discriminating test: adjusting for trial-to-trial theta variability should attenuate the ISPC group effect (if ISPC loss *is* variability); adjusting for mean power should not | |

### The competing explanation that must be ruled out

Low SNR mechanically depresses ISPC. If mTBI recordings are simply noisier,
every prediction above could be an artifact of data quality rather than
neurobiology. Controls used throughout: `n_bad_channels` and `max_sd_ratio`
(per-subject data-quality metrics recorded by the v2/trial extractors) as
covariates, equal-trial-count subsampling for ISPC, and checking whether
broadband (non-theta) variance shows the same group difference — it should
*not*, if the effect is specific to the task-locked theta response.

---

## Log

### 2026-12-12 — single-trial extraction

`scripts/extract_trial_theta.py` written and launched over all 3 sessions
(223 subject-sessions, ~11 s each, ~40 min). Output `data/trial_theta.csv.gz`
(append-mode gzip, multi-member — pandas reads it fine), resume list
`data/trial_theta_done.txt`. Preprocessing identical to v2 (bad-channel
interpolation before CSD).

**Validation:** per-trial decomposition reconstructs the v2 subject-level
numbers exactly for sub-001 — ispc_left 0.2032 vs 0.2032, ispc_right 0.3846 vs
0.3846, fcz_theta_db +1.793 vs +1.793. ISPC is stored as per-trial complex
phase-difference vectors (`ispcL_re/im`, `ispcR_re/im`) so ISPC for any subset
of trials is `abs(mean(re + 1j*im))` over that subset.

### 2026-12-12 — P4 confirmed: lapses, not errors (trial-level)

21,340 ses-01 trials, 86 subjects (sessions with >150 trials).

- **late/no-response: OR = 4.5 for mTBI, p = 0.0001** (GEE, binomial,
  exchangeable within subject). With age + sex + condition: OR = 4.0,
  p = 0.0026.
- **errors: OR = 1.28, p = 0.27 — no group difference.** A clean dissociation:
  mTBI patients do not make more *mistakes*, they intermittently *drop out*.
- Permutation test on per-subject lapse rates (20k shuffles): p = 0.0073.
- Lapse rates: mTBI 2.44% vs Control 0.54%. Concentrated but not an artifact of
  outliers — 35% of mTBI and 38% of Controls have zero lapses, and the top 5
  subjects contribute 58% of all late trials, yet the permutation test on
  subject means still gives p = 0.0073.
- **Not control-demand specific**: mTBI/Control lapse ratio is ~3.5-5.8x in
  *every* condition (AX 5.1x, AY 3.5x, BX 3.6x, BY 5.8x). This is a global
  attentional phenomenon, not a failure of the specific control process the
  task manipulates — which is itself evidence against a "cognitive control
  deficit" reading and for an "instability" reading.
- Weak time-on-task interaction (group x trial_num p = 0.087): mTBI lapse rate
  climbs across the session (1.66% -> 3.35% from first to last fifth) while
  Controls stay flat.

### 2026-12-12 — P3 REFUTED (and the refutation sharpens the hypothesis)

`scripts/analysis_rt_variability.py`, ses-01, 86 subjects, 19,334 correct
trials, ex-Gaussian fitted per subject (fit validated: max |(mu+tau) −
empirical mean| = 1e-5 s).

**There is no group difference anywhere in the RT distribution.**

| measure | mTBI | Control | d | p |
|---|---|---|---|---|
| mu (modal RT) | 0.422 | 0.399 | 0.24 | 0.28 |
| sigma | 0.078 | 0.078 | 0.01 | 0.97 |
| **tau (tail)** | 0.229 | 0.215 | 0.19 | **0.38** |
| RT CV | 0.365 | 0.373 | −0.13 | 0.56 |
| skew | 1.398 | 1.560 | −0.23 | 0.35 |
| p99 | 1.407 | 1.365 | 0.13 | 0.56 |
| **lapse rate** | 0.0244 | 0.0054 | **0.47** | **0.019** |

I predicted the tail would be heavier in mTBI. It is not. Every graded
measure of response-time variability — tau, sigma, CV, skew, even the 99th
percentile — is flat. The *only* thing that separates the groups is the rate
of outright lapses.

**This makes the hypothesis more specific, not less.** The deficit is
**discrete, not graded**: when an mTBI patient responds, their response is
statistically indistinguishable from a control's, including in its slow tail.
What differs is how often they fail to respond at all. They are not noisier —
they intermittently disappear.

Note tau and lapse rate are strongly coupled *in general* (rho = +0.62 across
all subjects, +0.69 within mTBI), so they do index a shared instability — yet
the group difference lives only in lapses. Next test: does the group effect on
lapses survive conditioning on each subject's own tau? If yes, mTBI patients
lapse *more than their own RT distribution predicts*, which is strong evidence
for a separate discrete failure process rather than the tail of a continuum.

Revised predictions:
- P3 refuted (no RT-distribution difference).
- **P3b (new): mTBI lapse rate is elevated beyond what that subject's tau predicts.**
- **P3c (new): lapses are temporally clustered (state-like), not independent
  Bernoulli events** — a discrete failure process should come in bursts.

### 2026-12-12 — P3b CONFIRMED, P3c partly confirmed

`scripts/analysis_lapse_structure.py`.

**P3b: the lapse elevation is a separate process, not the tail of a continuum.**
Trial-level GEE (binomial, exchangeable within subject), conditioning on each
subject's own fitted RT-distribution parameters:

| model | OR (mTBI) | p |
|---|---|---|
| late ~ group | 4.5 | 0.0001 |
| + tau | 3.1 | 0.0011 |
| + tau + mu + sigma | 2.9 | 0.0036 |
| + tau + mu + sigma + age + sex + condition | 3.1 | 0.0048 |

mTBI patients lapse roughly **3x more often than their own response-time
distribution predicts**. Since tau is the single best predictor of lapse rate
across subjects (rho = +0.62), this is the key control, and the effect
survives it.

(The subject-level regression of log lapse-rate gives only p = 0.10-0.12 after
the same conditioning. That is a power artifact of collapsing a zero-inflated
rate to one number per subject — 36% of subjects have zero lapses. The
trial-level GEE uses all 21,340 trials and is the appropriate test. Both are
reported in the script output so the discrepancy is visible rather than
hidden.)

**P3c: lapses are over-dispersed in time, but not trial-adjacent.** Each
subject compared against 2,000 shuffles of their *own* trial order, which
preserves their lapse count exactly and destroys only temporal structure
(20 subjects have >= 4 lapses: 17 mTBI, 3 Control):

| statistic | mean z | Wilcoxon vs 0 |
|---|---|---|
| Fano factor, 25-trial bins | **+1.62** | **p = 0.002** |
| lag-1 autocorrelation | +0.40 | p = 0.50 |
| number of runs | −0.34 | p = 0.45 |

So lapses **cluster**, but not on consecutive trials — the signature appears
at the 25-trial bin scale (~2-3 min) and not at lag 1. That is what a slow
state fluctuation looks like rather than a trial-to-trial dependency. Group
comparison of clustering is underpowered (only 3 Controls clear the >=4-lapse
threshold) and is not interpretable; the clustering claim is about lapses in
general, not about a group difference in clustering.

Next: confirm the timescale by sweeping bin width, then test the neural
prediction (P5-P7) once the single-trial extraction lands.

### 2026-12-12 — timescale sweep, then P3c REFUTED under a proper null

`scripts/analysis_lapse_timescale.py` then `scripts/analysis_lapse_burstiness.py`.

Sweeping Fano bin width (median inter-cue interval 6.2 s, so bins map to task
time) showed over-dispersion appearing only at coarse bins and growing with
them — nothing at 5-15 trials, then z = +1.61 (p=0.002) at 25 trials (~2.6
min), +1.84 (p=0.044) at 40, +2.15 (p=0.002) at 50 (~5 min). That looked like
a slow state fluctuation.

**It is not.** The plain-shuffle null destroys the time-on-task trend as well
as any bursting, and mTBI lapse rate rises across the session. Re-testing
against a **trend-preserving null** (per subject, fit logistic late ~
trial_num, then simulate independent Bernoulli draws from those fitted
trial-wise probabilities — trend present, bursting absent by construction):

| bin | plain-shuffle z (p) | trend-preserving z (p) |
|---|---|---|
| 25 | +1.61 (0.002) | +0.80 (0.43) |
| 40 | +1.84 (0.044) | +0.77 (0.78) |
| 50 | +2.15 (0.002) | +0.91 (0.45) |

**P3c refuted.** The apparent clustering was the slow drift, not state-like
bursting. Lapses are approximately independent Bernoulli events whose rate
drifts upward with time on task. The simpler reading is a **vigilance
decrement**, not a bistable attentional state. Logged because the plain-shuffle
version would have been a confident false positive.

### Status of the hypothesis after the behavioural round

Of the behavioural predictions, P4 survives strongly and P3/P3c are dead; the
framing has to narrow accordingly. What is actually established:

> **Acute mTBI produces a selective elevation of complete response failures,
> with a fully normal response-time distribution when a response is made and
> no increase in errors.** The lapse elevation (OR 4.5 unadjusted, 3.1
> adjusted for the subject's own RT distribution) is a *discrete* failure
> process, not the tail of a graded slowing, and it is not state-like
> bursting — it is an elevated, slowly-drifting per-trial failure probability.

"Instability" was the wrong word. "Intermittent complete failure against an
intact response process" is the right one. The remaining question — and the
one the single-trial EEG is for — is whether these failures have a neural
signature in the cue-locked theta response.

### 2026-12-12 — a confound that invalidates subject-level brain-behaviour claims

Checked whether EEG data quality predicts behaviour. It should not: button
presses and electrode impedance are physically independent measurements.

| | ~ lapse rate | ~ accuracy | ~ BX errors |
|---|---|---|---|
| n_bad_channels | rho +0.292, **p=0.006** | −0.265, **p=0.014** | +0.236, **p=0.029** |
| max_sd_ratio | rho +0.291, **p=0.007** | −0.324, **p=0.002** | +0.281, **p=0.009** |

It does. The obvious shared cause is participant state: restless, uncomfortable
or poorly-cooperating participants both lose electrode contact *and* perform
worse. Data quality does not differ significantly by group (bad channels 0.61
mTBI vs 1.38 Control, p=0.145), so this is not a group confound — but it is a
**third variable contaminating every between-subject brain-behaviour
correlation in this dataset**, including our own.

Consequence: the subject-level theta-lapse link reported in EDA_NOTES.md §8
(rho = −0.371, p=0.006 within mTBI) does **not** hold up.

| model for log lapse rate | beta(theta_db) | p |
|---|---|---|
| theta alone | −0.162 | 0.036 |
| + group | −0.147 | 0.055 |
| + group, age, sex | −0.142 | 0.070 |
| + group, age, sex, n_bad_channels, max_sd_ratio | −0.145 | 0.062 |
| + group, ispc_left, median RT | −0.062 | 0.384 |

Treat that correlation as not established. (It is specific to theta power at
least — ISPC shows no relationship to lapses at all, rho = +0.05.)

**This is the methodological reason the single-trial extraction matters, over
and above power.** A subject's bad-channel count does not vary from trial to
trial. A within-subject trial-level model with subject intercepts absorbs data
quality, age, sex, symptom severity and every other between-subject nuisance
by construction. The question "does cue-locked theta on trial t predict
whether trial t is a lapse?" is immune to the confound that kills the
between-subject version. That is now the primary analysis.

### 2026-12-12 — the lapse effect is real, and it tracks cognition not symptoms

`scripts/analysis_lapse_longitudinal.py` plus the cognitive-control models.

**Survives cognitive-ability confounding.** The groups differ on premorbid IQ
(TOPF 98.0 vs 103.4, p=0.006) and education (13.4 vs 14.6 yrs, p=0.033), so
the lapse elevation could have been an ability artifact. It is not:

| trial-level GEE model | OR (mTBI) | p |
|---|---|---|
| late ~ group | 4.63 | 0.0001 |
| + premorbid IQ (TOPF) | 3.07 | 0.0041 |
| + IQ + education | 2.96 | 0.0033 |
| + IQ + education + age + sex | 3.00 | 0.0042 |
| + IQ + education + CogCtl factor + age + sex | 2.22 | 0.0434 |

Attenuated but robust. Acute mTBI patients lapse ~3x more than demographically
and cognitively comparable controls.

**Lapses track objective cognition, not subjective symptoms or injury
severity** (within mTBI, n=54, ses-01):

| correlate | rho | p |
|---|---|---|
| CogCtl factor | **−0.446** | **0.0007** |
| premorbid IQ (TOPF) | **−0.422** | **0.0018** |
| Executive composite | **−0.400** | **0.0027** |
| HVLT-R delayed recall | −0.292 | 0.032 |
| years education | −0.233 | 0.090 |
| days since injury | +0.249 | 0.070 |
| NSI somatic / cognitive / emotional | −0.04 / −0.06 / +0.03 | all ns |
| BDI, Rivermead | +0.19, −0.15 | ns |
| GCS, LOC duration | −0.16, +0.06 | ns |

A clean dissociation: the measure tracks what patients *can do* and not what
they *report*, nor how hard they were hit. Given that mTBI outcome research
leans heavily on self-report (NSI, Rivermead, BDI), a behavioural marker
orthogonal to all of it is worth something.

**And the cognition link is injury-specific**, which the IQ link is not:

| | within mTBI | within Control |
|---|---|---|
| CogCtl factor ~ lapses | **rho −0.446, p=0.0007** | +0.203, p=0.27 |
| Exec composite ~ lapses | **rho −0.400, p=0.0027** | −0.034, p=0.86 |
| premorbid IQ ~ lapses | rho −0.422, p=0.0018 | −0.311, p=0.095 |

So general ability predicts lapsing in everyone (IQ, both groups), but
*cognitive-control capacity* predicts lapsing only in the injured.

**Longitudinal: inconclusive, do not over-read.** Completers (24 mTBI / 18
Control) give group ORs of 3.4 (p=0.074) at ses-01, 7.8 (p=0.017) at ses-02,
0.84 (p=0.80) at ses-03 — but the ses-03 null is driven by the Control lapse
rate tripling (0.57% -> 1.95%), not by mTBI improving (1.91% -> 1.65%). With
18 controls and lapse rates under 2% that is noise. The session x group
interaction over all sessions is p=0.075. No recovery claim is supportable.

### 2026-12-12 — gotcha: boolean outcome silently inverts GEE/GLM coefficient signs

`behavior_trials.csv.gz` stores `late`/`error`/`correct` as booleans, and they
read back as dtype `bool`. With a **boolean left-hand side**, patsy treats the
outcome as a 2-level categorical and fits **P(outcome == False)** — every
coefficient sign is inverted, with p-values and magnitudes unchanged.

Caught by noticing that `beta(is_tbi)` was *negative* for lapses when mTBI
visibly lapse 4.5x more. Verified: boolean LHS gives beta = −1.533, int LHS
gives +1.533, both p = 0.0001, and exp(+1.533) = 4.63 which matches the raw
rate ratio 2.44%/0.54% = 4.53.

Impact on what is already logged: **none**. Every odds ratio above was
computed as `exp(-beta)` and is correct, and all p-values are unaffected. The
one place the raw sign was read directly was the group x cognition
interaction, re-reported with the correct sign below. The analysis scripts now
cast these columns to int in `load()` so the issue cannot recur.

**Formal group x cognition interaction on lapses** (trial-level GEE, cognition
z-scored across the whole sample; signs below are for P(lapse)):

| moderator | slope in Controls | slope in mTBI | interaction p |
|---|---|---|---|
| CogCtl factor | +0.27 | **−0.67** | **0.038** |
| Executive composite | +0.12 | −0.53 | 0.069 |
| premorbid IQ (TOPF) | −0.36 | −0.69 | 0.254 |

Confirms the split seen in the correlations: the **cognitive-control**-lapse
coupling is significantly stronger in the injured group, whereas the
**premorbid-IQ**-lapse coupling is a general-ability effect present in both
(no interaction).

### 2026-12-12 — reliable group difference, but NOT an individual-level marker

`scripts/analysis_lapse_discrimination.py`. 86 subjects, majority-class
baseline 0.628.

Single-measure AUC (bootstrap CI over 2,000 subject resamples):

| measure | AUC | 95% CI |
|---|---|---|
| cue RT to the valid A cue | 0.635 | [0.514, 0.751] |
| **lapse rate** | **0.606** | [0.483, 0.718] |
| ex-Gaussian mu | 0.579 | [0.446, 0.700] |
| median RT | 0.570 | [0.449, 0.694] |
| accuracy | 0.545 | [0.419, 0.668] |
| tau | 0.545 | [0.423, 0.669] |
| BX error rate | 0.514 | [0.385, 0.642] |

Cross-validated multivariate models (5-fold x 20 repeats) do no better — they
are at or below chance, the usual small-n overfitting:

| feature set | CV-AUC |
|---|---|
| lapse rate alone | 0.592 |
| conventional (RT + accuracy) | 0.495 |
| RT distribution (mu, sigma, tau) | 0.471 |
| all behaviour | 0.490 |
| all behaviour + age + sex | 0.548 |

**The lapse effect is a reliable group difference and a poor classifier, and
those are not in conflict.** The trial-level GEE reaches p=0.0001 because it
uses all 21,340 trials; at the subject level with n=86 the distributions
overlap heavily (36% of subjects in *both* groups have zero lapses), so AUC
sits at 0.61 with a CI touching 0.5 (label-permutation p=0.046). This must be
stated explicitly in any writeup: it is a group-level effect about a
mechanism, not a diagnostic test. It also lines up with `main_proj`'s null —
nothing in either dataset supports individual-level classification.

Incidental: **cue RT to the valid "A" cue** is the numerically best single
discriminator (AUC 0.635, the only one whose CI excludes 0.5). It was
MW-significant (p=0.038) in the §4 behavioural table and worth a look if the
lapse line stalls.

### 2026-12-12 — reproducibility notes for a fresh session

**Pipeline order (each depends on the previous):**

| step | script | output |
|---|---|---|
| 1 | `fetch_manifest_and_events.py` | `data/events/*.tsv`, `data/s3_manifest.tsv` |
| 2 | `extract_behavior.py` | `data/behavior_trials.csv.gz`, `data/behavior_summary.csv` |
| 3 | `extract_theta_features_v2.py` | `data/theta_features_csd_v2.csv` (subject level) |
| 4 | `extract_trial_theta.py [sessions]` | `data/trial_theta.csv.gz` (single trial) |
| — | `compare_v1_v2.py` | v1-vs-v2 sanity table |

Steps 3 and 4 stream ~300 MB per subject-session from OpenNeuro's public S3
and delete it immediately; peak disk stays ~1 subject. Both are resumable —
step 3 skips participants already in its CSV, step 4 keys off
`data/trial_theta_done.txt`. Step 4 over all 3 sessions takes ~50 min.

**Analysis scripts** (all read from `data/`, print to stdout, write any tables
to `eda/`): `analysis_rt_variability.py`, `analysis_lapse_structure.py`,
`analysis_lapse_timescale.py`, `analysis_lapse_burstiness.py`,
`analysis_lapse_longitudinal.py`, `analysis_lapse_discrimination.py`,
`analysis_single_trial.py`.

**Three traps already paid for — do not re-learn these:**

1. **Bad channels before CSD.** Omitting bad-channel interpolation makes
   absolute theta power span 5.6 orders of magnitude and destroys the ISPC
   group effect under covariate adjustment. EDA_NOTES.md §5/§8.
2. **Boolean outcome columns invert patsy coefficient signs** (it fits
   P(outcome == False)). Cast to int. p-values are unaffected.
3. **A plain trial-order shuffle is the wrong null for temporal clustering**
   — it destroys the time-on-task trend too, and that alone produced an
   apparently significant Fano over-dispersion (p=0.002) that vanished
   (p=0.43) against a trend-preserving null.

Two further standing cautions for anything new:
- **EEG data quality predicts behaviour here** (n_bad_channels ~ lapse rate
  rho=+0.29, p=0.006), so *any* between-subject brain-behaviour correlation in
  this dataset is confounded. Prefer within-subject trial-level models.
- **ISPC is biased upward at low trial counts**, so never compare it across
  conditions with unequal n — subsample to equal n.

---

## THE RESULT — a within-subject double dissociation in frontal-midline theta

`scripts/analysis_single_trial.py`, ses-01, **21,340 trials / 86 subjects**
(54 mTBI, 32 Control). All EEG predictors are log-power **z-scored within
subject**, so every coefficient is a within-subject effect; GEE with subject
clusters. Two theta measures from the same epochs:

- **`z_base`** — pre-cue FCz theta power, −0.3 to 0 s (before the cue appears)
- **`z_fcz`** — cue-evoked FCz theta power, 0.3 to 0.6 s

Both entered in the *same* model, for each outcome:

| outcome | pre-cue theta | cue-evoked theta |
|---|---|---|
| **lapse** (complete response failure) | **OR 1.208 per SD, p < 1e-4** | OR 1.030, p = 0.48 |
| **RT** (correct trials, z within subject) | beta +0.008, p = 0.32 | **beta −0.018, p = 0.023** |
| error | OR 0.97, p = 0.25 | OR 0.95, p = 0.12 |

Each measure predicts its own outcome and not the other's. Stated plainly:

> **A moment of elevated frontal theta *before* the cue predicts that the
> trial will be missed entirely. Strong theta *evoked by* the cue predicts
> that the response will be fast. Neither predicts the other.**

### Why this is not the data-quality confound

Decomposing the pre-cue effect into within- and between-subject components:

| component | OR | p |
|---|---|---|
| **within subject** (`z_base`) | **1.211** | **0.00002** |
| between subject (that subject's mean pre-cue power) | 0.717 | 0.32 |

The effect is **entirely within-subject and has no between-subject
counterpart**. The data-quality confound (n_bad_channels ~ lapse rate,
rho=+0.29) is purely between-subject and cannot produce this. Temporal
precedence is also clean: the baseline window ends at cue onset, while the
lapse is registered ~7 s later.

### What it means for the mTBI group difference — a well-controlled negative

- mean pre-cue theta does **not** differ by group (d = +0.23, p = 0.32)
- the group lapse effect **survives** adjusting for the pre-cue state
  (OR 4.63 -> 4.48, p = 0.0045 in the full model)
- neither coupling differs by group: pre-cue->lapse interaction p = 0.19;
  evoked->RT interaction beta = −0.002, **95% CI [−0.040, +0.035]**, p = 0.91
- **P5 refuted**: trial-to-trial theta *variability* is not elevated in mTBI
  (d = −0.24, p = 0.33; with data-quality covariates p = 0.73) — so the
  "reduced ISPC = increased neural variability" reading fails its own test
- **condition-resolved (new)**: B cues evoke more theta than A cues
  (+0.57 dB, p = 0.0009) — a real proactive-control recruitment signal — and
  this modulation is **intact** in mTBI (d = +0.10, p = 0.67)

So the frontal-midline theta system in acute mTBI is functioning normally on
every dimension measurable here: it scales with control demand, it predicts
trial-by-trial response speed with the same slope as in controls, and its
trial-to-trial variability is unremarkable. What is elevated — by 3-4.5x — is
a class of event that this system does **not** predict in either group.

> **The mTBI lapse deficit is dissociable from the frontal-theta control
> system.** It is not a weaker control signal, a noisier control signal, or a
> failure to recruit control when the task demands it.

That is a direct constraint on how the reduced-ISPC finding (ours and the
reference paper's) can be interpreted: whatever the ISPC reduction reflects,
it is not an impairment of the theta mechanism that actually drives behaviour
on this task.

**Caveat to carry:** only FCz theta (4-8 Hz) was extracted, so "pre-cue theta"
cannot yet be separated from a broadband or alpha-range pre-stimulus state —
the classic vigilance-lapse marker is pre-stimulus *alpha*. Testing band
specificity requires re-extracting with more bands and is the obvious next
step. The dissociation between the pre-cue and evoked *windows* argues against
a generic amplitude artifact (which would inflate both), and this is being
checked directly in `analysis_dissociation_robustness.py`.

### 2026-12-12 — the dissociation survives everything I threw at it

`scripts/analysis_dissociation_robustness.py` (full output in the script's
stdout; re-runnable, ~15 min).

**A. Within-subject permutation (500 each).** Shuffling the predictor within
each subject preserves that subject's lapse count and power distribution
exactly and destroys only the trial-wise pairing.

| effect | observed | null | perm p |
|---|---|---|---|
| pre-cue -> lapse | +0.191 | +0.003 ± 0.048 | **< 0.002 (0/500)** |
| evoked -> RT | −0.0176 | +0.0001 ± 0.0070 | **0.014** |

**B. Leave-one-subject-out.** pre-cue->lapse beta ranges [+0.178, +0.209];
evoked->RT ranges [−0.0196, −0.0158]. Sign stable across all 86 deletions —
no subject carries either effect.

**C. Artifact. This is the important one.** A generic amplitude artifact
(movement, drowsiness, electrode drift) inflates the entire epoch, so it
would have to show up in the evoked window too. It does not: evoked-window
power predicts lapses at OR 1.043, p = 0.33. And dropping each subject's
highest-power trials — exactly the trials an artifact account implicates —
makes the effect **stronger**, not weaker:

| | OR | p |
|---|---|---|
| all trials | 1.211 | 2.8e-5 |
| drop top 5% power trials | 1.158 | 0.0018 |
| drop top 10% power trials | **1.227** | **0.0003** |

**D. Specificity.** Survives adding a previous-trial-was-a-lapse covariate
(OR 1.218, p=0.0001), excluding trials immediately following a lapse
(OR 1.186, p=0.0010), and restricting to the 25 subjects with >= 3 lapses
(OR 1.190, p=0.0002). So it is not a carry-over effect and not a few
lapse-prone subjects.

**E. Independently significant in each group.**

| | pre-cue -> lapse | evoked -> RT |
|---|---|---|
| mTBI (n=54) | OR 1.168, **p=0.0008** | beta −0.0216, **p=0.017** |
| Control (n=32) | OR 1.553, **p=0.0011** | beta −0.0103, p=0.47 |

The pre-cue->lapse effect replicates separately in both groups — effectively
an internal replication. The evoked->RT effect reaches significance only in
the larger group, but the formal interaction is null (95% CI [−0.040,
+0.035]), so that is a power difference, not evidence of a group difference.

**F. Model-free confirmation (no regression at all).** Per subject, mean
z-power on lapse trials minus mean on non-lapse trials, then a one-sample
test across the 38 subjects with >= 2 lapses:

| | mean difference | positive | p |
|---|---|---|---|
| pre-cue theta | **+0.29 SD** | 27/38 | **t 0.010, Wilcoxon 0.011** |
| evoked theta | −0.09 SD | 21/38 | 0.36, 0.94 |

And per-subject Spearman of theta with RT, averaged over 86 subjects:
evoked rho = −0.025 (**p = 0.007**), pre-cue rho = −0.002 (p = 0.86).

Same double dissociation, no model, no covariates, no GEE. It cannot be a
modelling artifact.

**Effect sizes are small.** Lapse rate rises from 1.12% in the lowest
within-subject pre-cue quintile to ~2.05% in the middle quintiles and
plateaus (it is not cleanly monotone); the RT effect spans ~0.08 z across the
evoked-theta range. These are small effects made visible by 21,340 trials,
and `eda/fig7_double_dissociation.png` plots them with SEMs rather than
hiding the noise. This is a mechanism-level claim, not a marker with
individual-level utility — the same caveat that applies to the lapse group
difference itself.

### 2026-12-12 — OUT-OF-SAMPLE TEST: the dissociation half-replicates

Session 2 is independent data from the same subjects, and it is the only test
that the within-ses-01 robustness suite could not do — permutation, LOO and
artifact checks all resample the *same* session, so none of them can detect a
session-specific fluke.

**Partial ses-02 (41 subjects, 10,250 trials, 318 lapses — extraction still
running):**

| effect | ses-01 | ses-02 |
|---|---|---|
| **evoked theta -> RT** | beta −0.018, p=0.023 | **beta −0.022, p=0.035 — replicates** |
| **pre-cue theta -> lapse** | OR 1.211, p=2.8e-5 | **OR 0.988, p=0.84 — does NOT replicate** |
| pre-cue -> RT | beta +0.008, p=0.32 | beta +0.028, p=0.019 (new, opposite panel) |
| evoked -> lapse | OR 1.030, p=0.48 | OR 1.038, p=0.66 |

The RT half of the dissociation replicates cleanly with a near-identical
coefficient. **The lapse half does not — the ses-02 estimate is dead null
(OR 0.99), not merely attenuated**, and ses-02 has *more* lapses than ses-01
(3.1% vs 1.9%), so it is not a power problem.

This has to be taken seriously and stated up front in any writeup. The
pre-cue -> lapse effect passed a permutation test at p < 0.002, leave-one-out,
three artifact controls, a model-free re-derivation, and was independently
significant within each group — and still failed the first genuinely
out-of-sample test. That is a clean demonstration that within-sample
robustness checks do not substitute for replication, and it is the single
most useful methodological lesson in this log.

Status: **pre-cue -> lapse is provisionally withdrawn** pending the full
ses-02 and ses-03 data. Do not cite it as established. The evoked-theta ->
RT coupling now carries the finding, and that one has replicated.

### 2026-12-12 — band and site specificity

`scripts/extract_prestim_bands.py` (delta/theta/alpha/beta x FCz/F5/F6/Pz/POz/
Oz, pre-cue −0.5..0 and evoked 0.3..0.6, epochs −1.5..1.5 so the pre-cue
window sits >=1 s inside the epoch and is clear of wavelet edge effects) then
`scripts/analysis_band_specificity.py`. 86 subjects, 21,340 trials, ses-01.

First, an internal consistency check that matters: with completely different
epoching and a different pre-cue window, FCz theta -> lapse comes out at
**OR 1.169, p = 0.006** against OR 1.211, p = 2.8e-5 from the original
extraction. So the ses-01 effect is not an artifact of the short epochs or
the wavelet edge.

**Site: frontal, not posterior.** Putting all four sites in one model:

| | theta horse race | alpha horse race |
|---|---|---|
| **FCz** | **OR 1.159, p=0.003** | **OR 1.165, p=0.002** |
| Pz | 1.029, p=0.75 | 0.985, p=0.87 |
| POz | 1.081, p=0.53 | 1.076, p=0.59 |
| Oz | 0.937, p=0.43 | 0.888, p=0.22 |

**This is not the classic posterior-alpha vigilance marker.** Pre-stimulus
alpha over parietal/occipital sites — the standard predictor of attentional
lapses — does nothing here. The effect is fronto-central at both frequencies.

**Band: not broadband either.** All four bands at FCz in one model:

| band | OR | p |
|---|---|---|
| delta | **0.817** | 0.009 |
| **theta** | **1.388** | **0.001** |
| alpha | 0.843 | 0.159 |
| beta | 1.256 | 0.040 |

The bands take **opposite signs** — theta and beta up, delta down. A generic
arousal or amplitude artifact would push every band the same way, so this is
further evidence against the artifact account (on top of the evoked-window
and trial-trimming checks).

**Evoked -> RT also shows an anterior/posterior split.** Frontal delta
(β −0.019, p=0.038) and frontal theta (β −0.017, p=0.026) predict *faster*
responses, while posterior theta/alpha at Pz predict *slower* ones
(θ +0.025, p=0.003; α +0.027, p<0.001) and beta is positive across the scalp.
So the speed effect is specific to frontal low-frequency activity in sign as
well as site.

Net: *if* the pre-cue lapse effect is real, it is a fronto-central
theta/beta phenomenon and a genuinely different thing from the posterior
alpha lapse literature. That conditional is doing a lot of work — see the
replication entry above and below.

---

## FINAL — the three-session verdict

`scripts/analysis_replication.py` plus the per-session group tests. ses-01 is
the discovery session and cannot test anything; ses-02 and ses-03 are the
held-out data.

### 1. Cue-evoked frontal theta -> response speed: **REPLICATES**

| session | subjects | trials | beta | 95% CI | p |
|---|---|---|---|---|---|
| ses-01 (discovery) | 86 | 21,340 | −0.0176 | [−0.033, −0.002] | 0.023 |
| ses-02 | 65 | 16,229 | −0.0122 | [−0.031, +0.007] | 0.202 |
| ses-03 | 52 | 12,889 | **−0.0384** | [−0.055, −0.022] | **<0.0001** |
| **held-out meta** | | **29,118** | **−0.0270** | **[−0.039, −0.015]** | **<0.0001** |

Held-out pooled model: beta −0.0234, p = 0.0007. The effect is **larger** in
held-out data than in the discovery session. Within-subject, frontal-specific
(posterior theta/alpha at Pz run the *opposite* way, +0.025/+0.027), and
present in both groups with no interaction (95% CI [−0.040, +0.035]).

### 2. Pre-cue theta -> lapses: **FALSE POSITIVE, withdrawn**

| session | OR | 95% CI | p |
|---|---|---|---|
| ses-01 (discovery) | 1.208 | [1.105, 1.319] | <0.0001 |
| ses-02 | 0.974 | [0.890, 1.067] | 0.575 |
| ses-03 | 1.096 | [0.965, 1.246] | 0.159 |
| **held-out meta** | **1.014** | **[0.941, 1.092]** | **0.721** |

The held-out CI **excludes the discovery estimate of 1.21**. This is not an
underpowered replication — 29,118 trials and 647 lapses positively rule out an
effect of the size discovered. It is a false positive, and it had passed:
permutation (p<0.002), leave-one-subject-out, three artifact controls, a
model-free re-derivation, independent significance in *both* groups, and
reproduction under completely different epoching. **Within-sample robustness
checks cannot detect a session-specific fluke.** That is the most transferable
lesson here.

### 3. The mTBI lapse elevation: **REPLICATES at 2 months, gone by 4**

| session | mTBI | Control | OR | 95% CI | p |
|---|---|---|---|---|---|
| ses-01 (3-14 days) | 2.44% | 0.54% | 4.63 | [2.15, 9.99] | 0.0001 |
| ses-02 (~2 months) | 4.01% | 0.83% | **5.10** | [1.91, 13.64] | **0.0012** |
| ses-03 (~4 months) | 1.48% | 1.63% | 0.89 | [0.27, 2.93] | 0.843 |
| **held-out meta** | | | **2.51** | **[1.18, 5.37]** | **0.017** |

A genuine out-of-sample replication at 2 months, and complete normalisation
by 4 months (1.48% vs 1.63%). Tempting to call that recovery, and it may be —
but control lapse rates also rise monotonically across sessions (0.54 ->
0.83 -> 1.63%), so part of the convergence is controls getting worse, not
only patients getting better. State it as "the group difference is absent at
4 months", not as "the deficit recovers".

### 4. Correction to an earlier claim: errors are not cleanly spared

I wrote earlier that mTBI show elevated lapses with *no* increase in errors.
Across sessions that is too strong: error OR = 1.28 (p=0.27) at ses-01, **1.76
(p=0.017)** at ses-02, 1.25 (p=0.34) at ses-03. The lapse effect is larger and
more consistent, but "errors are unaffected" is not supportable — soften to
"the lapse effect is substantially larger than the error effect".

---

## What to report, and what not to

**Report (replicated, held-out):**
1. Within subject, **cue-evoked frontal-midline theta predicts trial-by-trial
   response speed** — meta beta −0.027, p<0.0001 over 29,118 held-out trials,
   frontal-specific, equal in both groups. Immune to the between-subject
   data-quality confound by construction.
2. **Acute mTBI elevates complete response failures** ~2.5-5x at 3-14 days and
   2 months (held-out meta OR 2.51, p=0.017), absent at 4 months, surviving
   premorbid IQ, education, age and sex, and tracking objective cognitive
   control (rho −0.45) rather than self-reported symptoms (all null).
3. The theta system is **functionally intact** in mTBI: it scales with
   proactive-control demand (B>A cue, +0.57 dB, p=0.0009, no group
   difference), its coupling to response speed is identical across groups, and
   its trial-to-trial variability is not elevated. Whatever the reduced ISPC
   reflects, it is not an impairment of the theta mechanism that drives
   behaviour on this task.

**Do not report:** pre-cue theta -> lapses (§2 above); increased RT
variability or neural variability in mTBI (refuted); lapse burstiness
(refuted); any between-subject brain-behaviour correlation in this dataset
(confounded by data quality); any individual-level classification claim
(best CV-AUC 0.59).
