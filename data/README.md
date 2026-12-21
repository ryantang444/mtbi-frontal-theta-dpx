# `data/` — intentionally empty

No data is committed to this repository. Everything in this directory is
fetched or derived at run time.

Open **[`../TBI_analysis.ipynb`](../TBI_analysis.ipynb)** and run it. The first
cells pull what they need from OpenNeuro's public S3 bucket and write their
results here. Every stage is resumable — re-running skips whatever is already
present.

## What lands here, and from where

| file | source | size |
|---|---|---|
| `participants.tsv` | fetched from the bucket | 3 KB |
| `BigAgg_4BIDS.xlsx` | fetched from the bucket (`code/`) — the symptom and neuropsychology sheet | 368 KB |
| `events/*.tsv` | fetched, one per subject-session (225 files) | 12 MB |
| `behavior_trials.csv.gz` | derived — 51,786 decoded trials | 1.3 MB |
| `theta_features_csd_v2.csv` | derived — subject-level theta, streams EEG | 11 KB |
| `trial_theta.csv.gz` | derived — single-trial theta, all sessions, streams EEG | 5.1 MB |

## Why nothing is committed

Two reasons.

1. **`BigAgg_4BIDS.xlsx` holds per-participant clinical scores** — NSI, BDI,
   Rivermead, GCS, loss-of-consciousness duration, premorbid IQ. It is public as
   part of ds005114, but this repository does not re-host it. The notebook pulls
   it from the authoritative source instead.
2. **The derived tables are reproducible**, and shipping them would invite
   trusting a CSV over the code that made it.

## Disk

The full dataset is **56.5 GB**, which will not fit on most machines. Every
extraction streams one subject-session, computes its features, and deletes the
raw files before moving on, so peak disk stays at roughly **one subject
(~300 MB)** no matter how many are processed.
