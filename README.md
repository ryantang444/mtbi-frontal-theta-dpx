# Acute mild TBI spares the frontal theta control signal

### A replication, two pipeline bugs, and a held-out verdict — on OpenNeuro ds005114

This project set out to replicate one published marker of acute mild traumatic
brain injury: **reduced left frontal theta phase synchrony** (FCz–F5 inter-site
phase clustering) during the DPX cognitive-control task. It turned into
something else.

**The replication succeeds — but only after two pipeline bugs are fixed, and
the behaviour changes the question.** Acute mTBI patients are not slower, not
more variable, and only modestly more error-prone. What is elevated, about four-
to five-fold, is how often they **fail to respond at all**.

## Start here

| what | where |
|---|---|
| **the analysis, start to finish** | **[`TBI_analysis.ipynb`](TBI_analysis.ipynb)** |
| the paper (23 pp.) | [`paper/writeup.pdf`](paper/writeup.pdf) |
| the original pipeline, one script per stage | [`scripts/`](scripts/) |
| how the findings were arrived at, in order | [`FINDINGS_LOG.md`](FINDINGS_LOG.md) |
| exploratory notes, including both bug hunts | [`EDA_NOTES.md`](EDA_NOTES.md) |

**There is no data in this repository.** ds005114 is public, and the notebook
fetches and re-derives everything it needs. See [`data/README.md`](data/README.md).

## What was found

- **The published effect replicates.** Left FCz–F5 theta ISPC is reduced in
  acute mTBI (0.143 vs 0.195, *d* = −0.51, *p* = 0.034), with no
  right-hemisphere difference — matching the original asymmetry.
- **Fixing the first bug made it stronger.** A surface Laplacian applied with no
  bad-channel handling had been manufacturing between-subject variance: 32 of 86
  subjects carry a railing electrode (worst at 2255× the median channel
  amplitude), and absolute theta power spanned 5.6 orders of magnitude.
  Interpolating bad channels *before* CSD cut that to 1.7, and the group effect
  now survives the power adjustment that previously killed it
  (*p* = 0.107 → 0.029).
- **The dataset's trial labels are wrong.** Every trigger code ≥ 13 is misfiled
  in the BIDS `trial_type` column. Decoding the raw trigger codes recovers
  **51,786 fully labelled trials** with accuracy and response time.
- **What differs is complete response failures.** 2.44% of trials against 0.54%
  (OR = 4.63, *p* = 0.0001). It survives premorbid IQ, education, age and sex;
  replicates at two months; is gone at four; and tracks objective cognitive
  control (ρ = −0.45) while tracking no self-reported symptom at all.
- **EEG data quality predicts behaviour here**, which contaminates every
  between-subject brain–behaviour correlation in this dataset — including one of
  ours, which is withdrawn.
- **Held-out sessions settled two single-trial effects.** Cue-evoked frontal
  theta predicts trial-by-trial response speed (β = −0.027, *p* < 0.0001 over
  29,118 held-out trials), identically in both groups. Pre-cue theta predicting
  lapses **is a false positive**, despite having passed a permutation test,
  leave-one-subject-out, three artifact controls, a model-free re-derivation and
  independent significance in each group.
- **The theta control system is intact.** It scales with control demand,
  predicts response speed with the same slope in both groups, and its
  trial-to-trial variability is normal. The lapse elevation is real and
  dissociable from it.

## The most transferable lesson

The false positive was not a fragile result. It survived every within-sample
check we could devise. **None of those checks can detect a session-specific
fluke, because all of them resample the same session.** Only held-out data can.

## Running it

```sh
pip install numpy pandas scipy statsmodels scikit-learn matplotlib mne \
            openpyxl jupyter
jupyter lab TBI_analysis.ipynb
```

The notebook runs top to bottom. First run fetches ~12 MB of events files and
then streams EEG for the two extraction stages (~45 min and ~50 min, both
resumable); later runs load what is already in `data/`. Where a cell reproduces
a value quoted in the paper, the expected value is written into the cell, so a
mismatch is visible rather than silent.

To rebuild the paper:

```sh
cd paper && pdflatex writeup.tex && pdflatex writeup.tex && pdflatex writeup.tex
```

## Status and scope

The effects are **small and group-level**, visible because of 20–50 thousand
trials rather than because they are large. No measure here supports diagnosing
an individual: the best cross-validated AUC is 0.59, against a majority-class
baseline of 0.63. Attrition is differential (54% vs 76% retained to session 3),
so session-3 comparisons are the weakest. Only FCz, F5 and F6 theta were
examined, plus four bands at six sites in one re-extraction — so "the theta
system is intact" is a claim about this montage and these measures.

Unpublished and unrefereed coursework. The dataset is
[ds005114](https://openneuro.org/datasets/ds005114) (Cavanagh); the effect being
replicated is from Cavanagh et al., *Joint analysis of frontal theta synchrony
and white matter following mild traumatic brain injury* (PMC6992511).
