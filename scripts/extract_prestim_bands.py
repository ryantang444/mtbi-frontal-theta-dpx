"""Band- and site-resolved PRE-CUE power, to test what the lapse predictor is.

analysis_single_trial.py found that pre-cue FCz theta predicts complete
response failures (OR 1.21/SD, p<1e-4, purely within-subject) while
cue-evoked FCz theta predicts RT and not lapses. Two things that result
cannot yet distinguish:

  1. band    -- the classic pre-stimulus lapse marker in the vigilance
                literature is ALPHA, not theta. Only 4-8 Hz was extracted.
  2. site    -- and it is classically POSTERIOR alpha. Only FCz was extracted.

So: delta/theta/alpha/beta at FCz, F5, F6, Pz, POz, Oz, for a pre-cue window
and the evoked window.

Two deliberate differences from extract_trial_theta.py:
  - epochs are -1.5 to 1.5 s rather than -0.5 to 1.2, so that the pre-cue
    analysis window (-0.5 to 0) sits >= 1 s inside the epoch. A 3-cycle
    wavelet at 4 Hz is 750 ms long, so with the short epochs the old -0.3..0
    baseline was partly inside the wavelet edge. (That is a magnitude bias
    shared across trials rather than a trial-wise confound, so it does not
    invalidate the earlier result -- but it should not be carried forward.)
  - no baseline correction is applied to the epochs, because here the
    pre-cue window IS the measurement, not the reference.

Median inter-cue interval is 6.2 s and the previous trial's probe lands
~2-3 s before the next cue, so a -0.5..0 window is clear of the preceding
trial's evoked response.
"""
import os
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
import mne

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")

ROOT = "/Users/ryantang/school/sem7/NDS/subproj"
TMP = f"{ROOT}/data/_tmp_bands"
OUT = f"{ROOT}/data/trial_bands.csv.gz"
DONE = f"{ROOT}/data/trial_bands_done.txt"
BASE_URL = "https://s3.amazonaws.com/openneuro.org/ds005114"

BANDS = {"delta": np.arange(2, 4.5, 0.5), "theta": np.arange(4, 8.5, 0.5),
         "alpha": np.arange(8, 13.5, 0.5), "beta": np.arange(14, 30.5, 2.0)}
CHANS = ["FCz", "F5", "F6", "Pz", "POz", "Oz"]
EPOCH_TMIN, EPOCH_TMAX = -1.5, 1.5
PRE_WIN, EVO_WIN = (-0.5, 0.0), (0.3, 0.6)
BAD_HI, BAD_LO, MAX_BAD_FRAC, MIN_TRIALS = 10.0, 0.1, 0.25, 100

os.makedirs(TMP, exist_ok=True)
sys.path.insert(0, f"{ROOT}/scripts")
from extract_trial_theta import decode_trials, mark_bad_channels  # noqa: E402

participants = pd.read_csv(f"{ROOT}/data/participants.tsv", sep="\t").set_index("participant_id")


def download(sub, ses):
    local = {}
    for suffix in ["eeg.set", "eeg.fdt", "events.tsv"]:
        key = f"{sub}_{ses}_task-DPX_{suffix}"
        path = f"{TMP}/{key}"
        if subprocess.run(["curl", "-sL", "-f",
                           f"{BASE_URL}/{sub}/{ses}/eeg/{key}", "-o", path]).returncode:
            for p in local.values():
                os.path.exists(p) and os.remove(p)
            return None
        local[suffix] = path
    return local


def process(sub, ses):
    local = download(sub, ses)
    if local is None:
        return None, "download failed"
    try:
        trials = decode_trials(local["events.tsv"])
        if len(trials) < MIN_TRIALS:
            return None, f"only {len(trials)} decodable cues"
        raw = mne.io.read_raw_eeglab(local["eeg.set"], preload=True)
        raw.set_channel_types({c: "eog" for c in ["VEOG"] if c in raw.ch_names})
        raw.set_channel_types({c: "ecg" for c in ["EKG"] if c in raw.ch_names})
        raw.filter(1.0, 40.0, picks="eeg", verbose=False)
        raw.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="ignore")
        bads, max_ratio, n_eeg = mark_bad_channels(raw)
        if len(bads) > MAX_BAD_FRAC * n_eeg:
            return None, f"{len(bads)}/{n_eeg} channels bad"
        raw.info["bads"] = bads
        if bads:
            raw.interpolate_bads(reset_bads=True)
        raw = mne.preprocessing.compute_current_source_density(raw)

        sfreq = raw.info["sfreq"]
        ev = np.column_stack([(trials.cue_onset.values * sfreq).astype(int),
                              np.zeros(len(trials), int), np.ones(len(trials), int)])
        ep = mne.Epochs(raw, ev, event_id={"cue": 1}, tmin=EPOCH_TMIN, tmax=EPOCH_TMAX,
                        baseline=None, picks="csd", preload=True, on_missing="ignore",
                        metadata=trials.reset_index(drop=True))
        if len(ep) < MIN_TRIALS:
            return None, f"only {len(ep)} epochs"
        chans = [c for c in CHANS if c in ep.ch_names]
        if "FCz" not in chans:
            return None, "no FCz"
        md = ep.metadata.copy()
        times = ep.times
        pm = (times >= PRE_WIN[0]) & (times <= PRE_WIN[1])
        em = (times >= EVO_WIN[0]) & (times <= EVO_WIN[1])
        X = ep.get_data(picks=chans)
        for bname, freqs in BANDS.items():
            tfr = mne.time_frequency.tfr_array_morlet(
                X, sfreq=sfreq, freqs=freqs, n_cycles=3, output="power")
            for i, ch in enumerate(chans):
                md[f"pre_{bname}_{ch}"] = tfr[:, i][:, :, pm].mean(axis=(1, 2))
                md[f"evo_{bname}_{ch}"] = tfr[:, i][:, :, em].mean(axis=(1, 2))
        row = participants.loc[sub]
        md.insert(0, "session", ses)
        md.insert(0, "participant_id", sub)
        md["group"] = int(row["Group"])
        md["age"], md["sex"] = row["age"], row["sex"]
        md["n_bad_channels"], md["max_sd_ratio"] = len(bads), round(max_ratio, 1)
        return md, None
    except Exception as e:
        return None, f"ERROR {type(e).__name__}: {e}"
    finally:
        for p in local.values():
            if os.path.exists(p):
                os.remove(p)


if __name__ == "__main__":
    sessions = sys.argv[1:] or ["ses-01"]
    done = set(open(DONE).read().split()) if os.path.exists(DONE) else set()
    todo = [(s, ses) for ses in sessions for s in sorted(participants.index)]
    t0 = time.time()
    for i, (sub, ses) in enumerate(todo, 1):
        tag = f"{sub}/{ses}"
        if tag in done:
            continue
        md, why = process(sub, ses)
        if md is not None:
            md.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False, compression="gzip")
            print(f"[{i}/{len(todo)}] {tag}: {len(md)} trials ({time.time()-t0:.0f}s)", flush=True)
        else:
            print(f"[{i}/{len(todo)}] {tag}: skipped -- {why} ({time.time()-t0:.0f}s)", flush=True)
        with open(DONE, "a") as f:
            f.write(tag + "\n")
    print(f"Done in {time.time()-t0:.0f}s.")
