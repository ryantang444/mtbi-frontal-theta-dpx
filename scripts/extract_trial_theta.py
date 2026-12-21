"""Single-trial cue-locked theta features for ds005114, all sessions.

Why this exists: v2 (extract_theta_features_v2.py) gives one number per
subject, pooled over all cue types -- which is what Cavanagh et al. did, and
which caps every analysis at n~86. Now that the trigger codes decode
(scripts/extract_behavior.py), every epoch can be labelled with its DPX
condition and joined to that trial's actual response, so the same recordings
support ~21,500 trial-level observations per session with within-subject
controls. That buys two things the subject-average approach cannot:

  1. condition-resolved theta (is the A-cue vs B-cue theta *modulation* --
     the proactive-control signal -- reduced in mTBI, rather than overall
     theta?), and
  2. single-trial brain-behaviour coupling (does theta on trial t predict the
     response on trial t, and does that coupling differ by group?).

Preprocessing is identical to v2 -- bad-channel interpolation before CSD is
load-bearing, see EDA_NOTES.md section 5 -- so numbers here are comparable to
theta_features_csd_v2.csv.

ISPC note: ISPC is an across-trial quantity, so it cannot be "per trial".
What is stored per trial is that trial's mean complex phase-difference vector
over the frequency x time window, exp(i*dphi) averaged within trial. ISPC for
ANY subset of trials is then just |mean(real + i*imag)| over that subset,
which is how condition-resolved ISPC is computed downstream without
re-reading the raw data.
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
TMP = f"{ROOT}/data/_tmp_trial"
OUT = f"{ROOT}/data/trial_theta.csv.gz"
DONE = f"{ROOT}/data/trial_theta_done.txt"
BASE_URL = "https://s3.amazonaws.com/openneuro.org/ds005114"

FREQS = np.arange(4, 8.5, 0.5)
N_CYCLES = 3
EPOCH_TMIN, EPOCH_TMAX = -0.5, 1.2
BASELINE = (-0.3, 0.0)
POWER_WINDOW = (0.3, 0.6)
ISPC_WINDOW = (0.4, 0.7)
BAD_HI, BAD_LO = 10.0, 0.1
MAX_BAD_FRAC = 0.25
MIN_TRIALS = 100
NON_TRIAL = {99, 149, 100, 101, 200, 201, 255, 50}

os.makedirs(TMP, exist_ok=True)
participants = pd.read_csv(f"{ROOT}/data/participants.tsv", sep="\t").set_index("participant_id")


def download(sub, ses):
    local = {}
    for suffix in ["eeg.set", "eeg.fdt", "events.tsv"]:
        key = f"{sub}_{ses}_task-DPX_{suffix}"
        path = f"{TMP}/{key}"
        if subprocess.run(["curl", "-sL", "-f",
                           f"{BASE_URL}/{sub}/{ses}/eeg/{key}", "-o", path]).returncode:
            cleanup(local)
            return None
        local[suffix] = path
    return local


def cleanup(local):
    for p in local.values():
        if os.path.exists(p):
            os.remove(p)


def decode_trials(events_path):
    """One row per cue whose own probe (code+50) follows it, with condition
    and that trial's response. Mirrors scripts/extract_behavior.py."""
    df = pd.read_csv(events_path, sep="\t")
    v = df["value"].astype(str).str.replace("S", "", regex=False).str.strip()
    m = v.str.fullmatch(r"\d+")
    if not m.any():
        return pd.DataFrame()
    df = df[m].copy()
    df["code"] = v[m].astype(int).values
    df = df[~df.code.isin(NON_TRIAL)].reset_index(drop=True)
    code, ons = df.code.values, df.onset.astype(float).values

    out = []
    cues = np.flatnonzero((code >= 1) & (code <= 36))
    for a, b in zip(cues, list(cues[1:]) + [len(code)]):
        seg, segons = code[a + 1:b], ons[a + 1:b]
        hit = np.flatnonzero(seg == code[a] + 50)
        if not len(hit):
            continue
        j = hit[0]
        pr = [(c, o) for c, o in zip(seg[j + 1:], segons[j + 1:]) if 41 <= c <= 46]
        cue_r = [(c, o) for c, o in zip(seg[:j], segons[:j]) if 37 <= c <= 40]
        cc = int(code[a])
        cue_id, probe_id = (cc - 1) // 6, (cc - 1) % 6
        resp = pr[0][0] if pr else -1
        out.append(dict(
            cue_onset=ons[a], cue_id=cue_id, probe_id=probe_id,
            cond=("A" if cue_id == 0 else "B") + ("X" if probe_id == 0 else "Y"),
            delay=segons[j] - ons[a],
            rt=(pr[0][1] - segons[j]) if pr else np.nan,
            cue_rt=(cue_r[0][1] - ons[a]) if cue_r else np.nan,
            probe_resp=resp,
            correct=int(resp in (41, 43)), error=int(resp in (42, 44)), late=int(resp == 46),
        ))
    t = pd.DataFrame(out)
    if len(t):
        t["trial_num"] = np.arange(1, len(t) + 1)
    return t


def mark_bad_channels(raw):
    picks = mne.pick_types(raw.info, eeg=True)
    names = [raw.ch_names[i] for i in picks]
    sds = raw.get_data(picks=picks).std(axis=1)
    ratio = sds / np.median(sds)
    return [n for n, r in zip(names, ratio) if r > BAD_HI or r < BAD_LO], float(ratio.max()), len(names)


def process(sub, ses):
    local = download(sub, ses)
    if local is None:
        return None, "download failed"
    try:
        trials = decode_trials(local["events.tsv"])
        if len(trials) < MIN_TRIALS:
            return None, f"only {len(trials)} decodable cues"

        raw = mne.io.read_raw_eeglab(local["eeg.set"], preload=True)
        raw.set_channel_types({ch: "eog" for ch in ["VEOG"] if ch in raw.ch_names})
        raw.set_channel_types({ch: "ecg" for ch in ["EKG"] if ch in raw.ch_names})
        raw.filter(1.0, 30.0, picks="eeg", verbose=False)
        raw.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="ignore")

        bads, max_ratio, n_eeg = mark_bad_channels(raw)
        if len(bads) > MAX_BAD_FRAC * n_eeg:
            return None, f"{len(bads)}/{n_eeg} channels bad"
        raw.info["bads"] = bads
        if bads:
            raw.interpolate_bads(reset_bads=True)
        raw = mne.preprocessing.compute_current_source_density(raw)

        sfreq = raw.info["sfreq"]
        samples = (trials.cue_onset.values * sfreq).astype(int)
        events = np.column_stack([samples, np.zeros_like(samples), np.ones_like(samples)])
        epochs = mne.Epochs(
            raw, events, event_id={"cue": 1}, tmin=EPOCH_TMIN, tmax=EPOCH_TMAX,
            baseline=BASELINE, picks="csd", preload=True, on_missing="ignore",
            metadata=trials.reset_index(drop=True),
        )
        if len(epochs) < MIN_TRIALS:
            return None, f"only {len(epochs)} epochs survived"
        for ch in ("FCz", "F5", "F6"):
            if ch not in epochs.ch_names:
                return None, f"missing {ch}"

        tfr = mne.time_frequency.tfr_array_morlet(
            epochs.get_data(picks=["FCz", "F5", "F6"]),
            sfreq=sfreq, freqs=FREQS, n_cycles=N_CYCLES, output="complex",
        )
        times = epochs.times
        pw = (times >= POWER_WINDOW[0]) & (times <= POWER_WINDOW[1])
        bw = (times >= BASELINE[0]) & (times <= BASELINE[1])
        iw = (times >= ISPC_WINDOW[0]) & (times <= ISPC_WINDOW[1])

        fcz, f5, f6 = tfr[:, 0], tfr[:, 1], tfr[:, 2]
        p_fcz = np.abs(fcz) ** 2
        md = epochs.metadata.copy()
        md["fcz_pow"] = p_fcz[:, :, pw].mean(axis=(1, 2))
        md["fcz_base"] = p_fcz[:, :, bw].mean(axis=(1, 2))
        md["f5_pow"] = (np.abs(f5) ** 2)[:, :, pw].mean(axis=(1, 2))
        md["f6_pow"] = (np.abs(f6) ** 2)[:, :, pw].mean(axis=(1, 2))
        for tag, other in (("L", f5), ("R", f6)):
            z = np.exp(1j * (np.angle(fcz) - np.angle(other)))[:, :, iw].mean(axis=(1, 2))
            md[f"ispc{tag}_re"], md[f"ispc{tag}_im"] = z.real, z.imag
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
        cleanup(local)


if __name__ == "__main__":
    sessions = sys.argv[1:] or ["ses-01", "ses-02", "ses-03"]
    done = set(open(DONE).read().split()) if os.path.exists(DONE) else set()
    todo = [(s, ses) for ses in sessions for s in sorted(participants.index)]
    t0 = time.time()
    for i, (sub, ses) in enumerate(todo, 1):
        tag = f"{sub}/{ses}"
        if tag in done:
            continue
        md, why = process(sub, ses)
        if md is not None:
            md.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False,
                      compression="gzip")
            print(f"[{i}/{len(todo)}] {tag}: {len(md)} trials, {md.n_bad_channels.iloc[0]} bads "
                  f"({time.time()-t0:.0f}s)", flush=True)
        else:
            print(f"[{i}/{len(todo)}] {tag}: skipped -- {why} ({time.time()-t0:.0f}s)", flush=True)
        with open(DONE, "a") as f:
            f.write(tag + "\n")
    print(f"Done in {time.time()-t0:.0f}s.")
