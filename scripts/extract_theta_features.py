"""
Extract cue-locked frontal theta features from ds005114 (DPX task, mTBI vs
Control), session 1 only, replicating (approximately) the key measures from
Cavanagh et al. (PMC6992511): frontal-midline theta power at FCz and
medio-lateral theta phase synchrony (ISPC) between FCz-F5 (left) and
FCz-F6 (right), in the cue-probe interval.

Deviations from the original paper (documented, not hidden):
  - Laplacian/CSD applied via mne.preprocessing.compute_current_source_density,
    using a standard 10-05 montage (the .set file's own montage has channel
    *names* but no real positions, so this is set explicitly) -- not
    necessarily the exact spline parameters Cavanagh et al. used, but the
    same spatial-sharpening idea.
  - Trial types pooled (all cue onsets, A or B) rather than split by
    A/B x X/Y, because raw trigger labeling for B-cue trials was
    inconsistent across at least one inspected subject.
  - Reference kept as recorded (CPz) rather than re-referenced (CSD is
    reference-free, so this matters less than it would otherwise).

Streams one subject at a time: download raw .set/.fdt from OpenNeuro's
public S3 bucket -> compute features -> append to CSV -> delete raw files.
This keeps peak disk usage to ~1 subject (~300MB) regardless of how many
subjects are processed, since the full dataset (~50GB) doesn't fit in the
available ~23GB free.
"""
import os
import subprocess
import warnings

import numpy as np
import pandas as pd
import mne

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")

ROOT = "/Users/ryantang/school/sem7/NDS/subproj"
TMP = f"{ROOT}/data/_tmp_raw"
OUT = f"{ROOT}/data/theta_features_csd.csv"
BASE_URL = "https://s3.amazonaws.com/openneuro.org/ds005114"

FREQS = np.arange(4, 8.5, 0.5)  # theta band, 4-8 Hz
N_CYCLES = 3
EPOCH_TMIN, EPOCH_TMAX = -0.5, 1.2
BASELINE = (-0.3, 0.0)
POWER_WINDOW = (0.3, 0.6)   # FCz theta power, matches paper
ISPC_WINDOW = (0.4, 0.7)    # FCz-F5 / FCz-F6 synchrony, matches paper
REJECT_UV = 300e-6

os.makedirs(TMP, exist_ok=True)
participants = pd.read_csv(f"{ROOT}/data/participants.tsv", sep="\t").set_index("participant_id")


def download(sub):
    files = ["eeg.set", "eeg.fdt", "events.tsv"]
    local = {}
    for suffix in files:
        key = f"{sub}_ses-01_task-DPX_{suffix}"
        url = f"{BASE_URL}/{sub}/ses-01/eeg/{key}"
        path = f"{TMP}/{key}"
        r = subprocess.run(["curl", "-sL", "-f", url, "-o", path])
        if r.returncode != 0:
            return None
        local[suffix] = path
    return local


def cleanup(local):
    for p in local.values():
        if os.path.exists(p):
            os.remove(p)


def process_subject(sub):
    local = download(sub)
    if local is None:
        return None

    try:
        raw = mne.io.read_raw_eeglab(local["eeg.set"], preload=True)
        raw.set_channel_types({ch: "eog" for ch in ["VEOG"] if ch in raw.ch_names})
        raw.set_channel_types({ch: "ecg" for ch in ["EKG"] if ch in raw.ch_names})
        raw.filter(1.0, 30.0, picks="eeg", verbose=False)

        # The .set file's montage has channel names but no real positions
        # (all-NaN) -- set a standard 10-05 montage so CSD has something to
        # work with. on_missing="ignore" drops any channel not in the
        # standard montage (shouldn't be any here).
        raw.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="ignore")
        raw = mne.preprocessing.compute_current_source_density(raw)

        events_df = pd.read_csv(local["events.tsv"], sep="\t")
        cue_rows = events_df[events_df["trial_type"].isin(["CueAOnset", "CueBOnset"])]
        if len(cue_rows) < 20:
            return None

        sfreq = raw.info["sfreq"]
        samples = (cue_rows["onset"].astype(float).values * sfreq).astype(int)
        events = np.column_stack([samples, np.zeros_like(samples), np.ones_like(samples)])

        # CSD-transformed data is in different units (V/m^2-ish) than raw EEG
        # uV, so the REJECT_UV amplitude threshold no longer applies -- no
        # hard rejection here; relying on >=15-epoch minimum and averaging
        # over ~100+ trials to be robust to the occasional artifact.
        epochs = mne.Epochs(
            raw, events, event_id={"cue": 1}, tmin=EPOCH_TMIN, tmax=EPOCH_TMAX,
            baseline=BASELINE, picks="csd", preload=True, on_missing="ignore",
        )
        if len(epochs) < 15:
            return None

        for target in ["FCz", "F5", "F6"]:
            if target not in epochs.ch_names:
                return None

        tfr = mne.time_frequency.tfr_array_morlet(
            epochs.get_data(picks=["FCz", "F5", "F6"]),
            sfreq=sfreq, freqs=FREQS, n_cycles=N_CYCLES, output="complex",
        )  # shape: (n_epochs, 3, n_freqs, n_times)

        times = epochs.times
        pow_mask = (times >= POWER_WINDOW[0]) & (times <= POWER_WINDOW[1])
        ispc_mask = (times >= ISPC_WINDOW[0]) & (times <= ISPC_WINDOW[1])

        fcz_complex = tfr[:, 0]  # (n_epochs, n_freqs, n_times)
        f5_complex = tfr[:, 1]
        f6_complex = tfr[:, 2]

        fcz_power = (np.abs(fcz_complex) ** 2)[:, :, pow_mask].mean()

        def ispc(a, b, mask):
            phase_diff = np.angle(a) - np.angle(b)
            phase_diff = phase_diff[:, :, mask]
            return np.abs(np.mean(np.exp(1j * phase_diff)))

        ispc_left = ispc(fcz_complex, f5_complex, ispc_mask)
        ispc_right = ispc(fcz_complex, f6_complex, ispc_mask)

        row = participants.loc[sub]
        return {
            "participant_id": sub,
            "group": int(row["Group"]),
            "age": row["age"],
            "sex": row["sex"],
            "n_cue_trials": len(epochs),
            "fcz_theta_power": fcz_power,
            "ispc_left": ispc_left,
            "ispc_right": ispc_right,
            "ispc_diff": ispc_left - ispc_right,
        }
    except Exception as e:
        print(f"  {sub}: ERROR {e}", flush=True)
        return None
    finally:
        cleanup(local)


if __name__ == "__main__":
    subjects = sorted(participants.index)
    results = []
    if os.path.exists(OUT):
        done = set(pd.read_csv(OUT)["participant_id"])
    else:
        done = set()

    for i, sub in enumerate(subjects, 1):
        if sub in done:
            continue
        print(f"[{i}/{len(subjects)}] {sub}...", flush=True)
        row = process_subject(sub)
        if row is not None:
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(f"  -> group={row['group']} ispc_left={row['ispc_left']:.3f} ispc_right={row['ispc_right']:.3f}", flush=True)
        else:
            print("  -> skipped", flush=True)

    print("Done.")
