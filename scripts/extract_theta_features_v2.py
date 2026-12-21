"""Extract cue-locked frontal theta features from ds005114 (DPX task, mTBI vs
Control), session 1, replicating the key measures from Cavanagh et al.
(PMC6992511): frontal-midline theta power at FCz and medio-lateral theta phase
synchrony (ISPC) between FCz-F5 (left) and FCz-F6 (right) in the cue-probe
interval.

v2 (2026-12-12). Supersedes extract_theta_features.py, which stays on disk as
the "before" half of the comparison. Three changes, all from EDA_NOTES.md:

  1. BAD-CHANNEL INTERPOLATION BEFORE CSD -- the reason for this rewrite.
     Most subjects carry one or two railing electrodes at ~1000x the median
     channel amplitude (sub-074: CP4 at 1295x; sub-051: CP3 at 1703x). The
     spherical-spline Laplacian is a spatial high-pass, so a single bad
     electrode contaminates the whole montage including FCz/F5/F6. v1 did no
     bad-channel handling at all, which made fcz_theta_power span 5.6 orders
     of magnitude and correlated ispc_left with log-power at r=+0.395; the
     group effect fell from p=0.032 to p=0.088 once power was covaried.
     Channels whose SD is >BAD_HI x or <BAD_LO x the across-channel median are
     marked bad and interpolated from the montage before CSD. The one subject
     checked with no bad channel (sub-002) peaked at 6.5x, while genuinely bad
     channels sit at 200-1700x, so the 10x cut separates them cleanly.

  2. CUE ONSETS FROM TRIGGER CODES, NOT THE `trial_type` COLUMN. The BIDS
     label column is broken (it misfiles every code >=13 as "STATUS", and for
     the two subjects whose recordings use a different trigger scheme it
     matched ~1270 events instead of ~213, so v1 built their features from
     garbage epochs). Codes decode as cue = 1 + 6*cue_id + probe_id in 1..36
     with its probe at cue+50; a cue counts only if its own probe follows it,
     which is also what makes the odd-scheme subjects fall out rather than
     silently produce nonsense. See scripts/extract_behavior.py for the full
     scheme and how the factor assignment was established.

  3. THETA POWER REPORTED IN dB RELATIVE TO THE PRE-CUE BASELINE
     (`fcz_theta_db`) as well as raw (`fcz_theta_power`). Absolute CSD power
     is not comparable across subjects; the dB version is.

Also recorded per subject for QC: n_bad_channels, which channels, and the
max/median channel-SD ratio before cleaning.

Other deviations from the paper (unchanged from v1, documented not hidden):
  - CSD via mne.preprocessing.compute_current_source_density on a standard
    10-05 montage (the .set file's own montage has channel names but all-NaN
    positions, so it must be set explicitly) -- same spatial-sharpening idea
    as the paper's Laplacian, not necessarily the same spline parameters.
  - Trial types pooled (all valid cue onsets, A or B). Now a choice rather
    than a limitation: per-trial types are available from extract_behavior.py.
  - Reference kept as recorded (CPz); CSD is reference-free.

Streams one subject at a time: download raw .set/.fdt from OpenNeuro's public
S3 bucket -> compute features -> append to CSV -> delete the raw files. Peak
disk stays ~1 subject (~300MB) regardless of how many are processed, since the
full dataset (~56GB) doesn't fit in the free space on this machine.
"""
import os
import re
import subprocess
import time
import warnings

import numpy as np
import pandas as pd
import mne

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")

ROOT = "/Users/ryantang/school/sem7/NDS/subproj"
TMP = f"{ROOT}/data/_tmp_raw_v2"
OUT = f"{ROOT}/data/theta_features_csd_v2.csv"
BASE_URL = "https://s3.amazonaws.com/openneuro.org/ds005114"
SESSION = "ses-01"

FREQS = np.arange(4, 8.5, 0.5)  # theta band, 4-8 Hz
N_CYCLES = 3
EPOCH_TMIN, EPOCH_TMAX = -0.5, 1.2
BASELINE = (-0.3, 0.0)
POWER_WINDOW = (0.3, 0.6)   # FCz theta power, matches paper
ISPC_WINDOW = (0.4, 0.7)    # FCz-F5 / FCz-F6 synchrony, matches paper

BAD_HI, BAD_LO = 10.0, 0.1  # channel SD relative to across-channel median
MAX_BAD_FRAC = 0.25         # beyond this the montage is too damaged to trust
MIN_TRIALS = 100            # real sessions decode ~175-250 valid cues

os.makedirs(TMP, exist_ok=True)
participants = pd.read_csv(f"{ROOT}/data/participants.tsv", sep="\t").set_index("participant_id")


def download(sub):
    local = {}
    for suffix in ["eeg.set", "eeg.fdt", "events.tsv"]:
        key = f"{sub}_{SESSION}_task-DPX_{suffix}"
        path = f"{TMP}/{key}"
        r = subprocess.run(["curl", "-sL", "-f", f"{BASE_URL}/{sub}/{SESSION}/eeg/{key}", "-o", path])
        if r.returncode != 0:
            cleanup(local)
            return None
        local[suffix] = path
    return local


def cleanup(local):
    for p in local.values():
        if os.path.exists(p):
            os.remove(p)


def cue_onsets(events_path):
    """Onsets (s) of cues whose own probe (code+50) follows them.

    Requiring the matching probe is what rejects the two subjects whose
    recordings use an unrelated trigger scheme: their S-codes land in the
    1..36 cue range by coincidence but no 51..86 probe ever follows.
    """
    df = pd.read_csv(events_path, sep="\t")
    v = df["value"].astype(str).str.replace("S", "", regex=False).str.strip()
    m = v.str.fullmatch(r"\d+")
    if not m.any():
        return np.array([])
    df = df[m].copy()
    df["code"] = v[m].astype(int).values
    df = df[~df.code.isin([99, 149, 100, 101, 200, 201, 255, 50])].reset_index(drop=True)
    code, ons = df.code.values, df.onset.astype(float).values

    cues = np.flatnonzero((code >= 1) & (code <= 36))
    keep = []
    for a, b in zip(cues, list(cues[1:]) + [len(code)]):
        if np.any(code[a + 1:b] == code[a] + 50):
            keep.append(ons[a])
    return np.asarray(keep)


def mark_bad_channels(raw):
    """Flag railing / dead electrodes by SD relative to the across-channel median."""
    picks = mne.pick_types(raw.info, eeg=True)
    names = [raw.ch_names[i] for i in picks]
    sds = raw.get_data(picks=picks).std(axis=1)
    med = np.median(sds)
    ratio = sds / med
    bads = [n for n, r in zip(names, ratio) if r > BAD_HI or r < BAD_LO]
    return bads, float(ratio.max()), len(names)


def process_subject(sub):
    local = download(sub)
    if local is None:
        return None, "download failed"

    try:
        onsets = cue_onsets(local["events.tsv"])
        if len(onsets) < MIN_TRIALS:
            return None, f"only {len(onsets)} decodable cues (<{MIN_TRIALS})"

        raw = mne.io.read_raw_eeglab(local["eeg.set"], preload=True)
        raw.set_channel_types({ch: "eog" for ch in ["VEOG"] if ch in raw.ch_names})
        raw.set_channel_types({ch: "ecg" for ch in ["EKG"] if ch in raw.ch_names})
        raw.filter(1.0, 30.0, picks="eeg", verbose=False)

        # Montage first: interpolation and CSD both need real positions, and
        # the .set file's own montage has names but all-NaN coordinates.
        raw.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="ignore")

        bads, max_ratio, n_eeg = mark_bad_channels(raw)
        if len(bads) > MAX_BAD_FRAC * n_eeg:
            return None, f"{len(bads)}/{n_eeg} channels bad (>{MAX_BAD_FRAC:.0%})"
        if any(ch in bads for ch in ("FCz", "F5", "F6")):
            # interpolated anyway, but the feature channels themselves being
            # bad is worth knowing about rather than silently averaging over
            print(f"  note: feature channel(s) interpolated: "
                  f"{[c for c in ('FCz','F5','F6') if c in bads]}", flush=True)
        raw.info["bads"] = bads
        if bads:
            raw.interpolate_bads(reset_bads=True)

        raw = mne.preprocessing.compute_current_source_density(raw)

        sfreq = raw.info["sfreq"]
        samples = (onsets * sfreq).astype(int)
        events = np.column_stack([samples, np.zeros_like(samples), np.ones_like(samples)])

        # No amplitude rejection: CSD output is not in volts, so a uV
        # threshold is meaningless here (that bug silently destroyed most
        # epochs in an earlier version). Robustness comes from the bad-channel
        # interpolation above plus averaging over 175+ trials.
        epochs = mne.Epochs(
            raw, events, event_id={"cue": 1}, tmin=EPOCH_TMIN, tmax=EPOCH_TMAX,
            baseline=BASELINE, picks="csd", preload=True, on_missing="ignore",
        )
        if len(epochs) < MIN_TRIALS:
            return None, f"only {len(epochs)} epochs survived"
        for target in ["FCz", "F5", "F6"]:
            if target not in epochs.ch_names:
                return None, f"missing channel {target}"

        tfr = mne.time_frequency.tfr_array_morlet(
            epochs.get_data(picks=["FCz", "F5", "F6"]),
            sfreq=sfreq, freqs=FREQS, n_cycles=N_CYCLES, output="complex",
        )  # (n_epochs, 3, n_freqs, n_times)

        times = epochs.times
        pow_mask = (times >= POWER_WINDOW[0]) & (times <= POWER_WINDOW[1])
        base_mask = (times >= BASELINE[0]) & (times <= BASELINE[1])
        ispc_mask = (times >= ISPC_WINDOW[0]) & (times <= ISPC_WINDOW[1])

        fcz_c, f5_c, f6_c = tfr[:, 0], tfr[:, 1], tfr[:, 2]
        fcz_pow = np.abs(fcz_c) ** 2
        power = fcz_pow[:, :, pow_mask].mean()
        base = fcz_pow[:, :, base_mask].mean()
        power_db = 10.0 * np.log10(power / base) if base > 0 else np.nan

        def ispc(a, b, mask):
            d = (np.angle(a) - np.angle(b))[:, :, mask]
            return float(np.abs(np.mean(np.exp(1j * d))))

        ispc_left = ispc(fcz_c, f5_c, ispc_mask)
        ispc_right = ispc(fcz_c, f6_c, ispc_mask)

        row = participants.loc[sub]
        return {
            "participant_id": sub,
            "group": int(row["Group"]),
            "age": row["age"],
            "sex": row["sex"],
            "n_cue_trials": len(epochs),
            "n_bad_channels": len(bads),
            "bad_channels": "|".join(bads),
            "max_sd_ratio": round(max_ratio, 1),
            "fcz_theta_power": power,
            "fcz_theta_db": power_db,
            "ispc_left": ispc_left,
            "ispc_right": ispc_right,
            "ispc_diff": ispc_left - ispc_right,
        }, None
    except Exception as e:
        return None, f"ERROR {type(e).__name__}: {e}"
    finally:
        cleanup(local)


if __name__ == "__main__":
    subjects = sorted(participants.index)
    done = set(pd.read_csv(OUT)["participant_id"]) if os.path.exists(OUT) else set()
    t0 = time.time()
    for i, sub in enumerate(subjects, 1):
        if sub in done:
            continue
        print(f"[{i}/{len(subjects)}] {sub} ... ({time.time()-t0:.0f}s elapsed)", flush=True)
        row, why = process_subject(sub)
        if row is not None:
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"  -> group={row['group']} n={row['n_cue_trials']} "
                  f"bads={row['n_bad_channels']}({row['max_sd_ratio']}x) "
                  f"ispc_L={row['ispc_left']:.3f} ispc_R={row['ispc_right']:.3f} "
                  f"dB={row['fcz_theta_db']:+.2f}", flush=True)
        else:
            print(f"  -> skipped: {why}", flush=True)
    print(f"Done in {time.time()-t0:.0f}s.")
