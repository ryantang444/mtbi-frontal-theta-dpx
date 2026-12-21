"""The raw FCz amplitude is near-identical across subjects, so the 5.6-orders-of-
magnitude spread in fcz_theta_power is introduced downstream. This replays the
exact pipeline steps (set channel types -> bandpass -> 10-05 montage -> CSD) and
reports amplitude before and after CSD, plus any flat/extreme channels, which are
the usual cause of a spherical-spline Laplacian blowing up."""
import os, subprocess
import numpy as np, mne
mne.set_log_level("ERROR")
BASE = "https://s3.amazonaws.com/openneuro.org/ds005114"
TMP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "_tmp_scale")
os.makedirs(TMP, exist_ok=True)
SUBS = [("sub-074", 141.77), ("sub-051", 35.75), ("sub-001", 0.0562), ("sub-002", 0.00054)]

for sub, pw in SUBS:
    paths = {}
    try:
        for suf in ["eeg.set", "eeg.fdt"]:
            k = f"{sub}_ses-01_task-DPX_{suf}"
            p = os.path.join(TMP, k)
            if not os.path.exists(p):
                if subprocess.run(["curl","-sL","-f",f"{BASE}/{sub}/ses-01/eeg/{k}","-o",p]).returncode:
                    raise RuntimeError("dl fail")
            paths[suf] = p
        raw = mne.io.read_raw_eeglab(paths["eeg.set"], preload=True)
        for ch, ty in (("VEOG","eog"), ("EKG","ecg")):
            if ch in raw.ch_names:
                raw.set_channel_types({ch: ty})
        raw.filter(1., 30., verbose=False)
        eeg = mne.pick_types(raw.info, eeg=True)
        sds = raw.get_data(picks=eeg).std(axis=1)
        names = [raw.ch_names[i] for i in eeg]
        print(f"\n=== {sub}  (reported fcz_theta_power={pw:g}) ===", flush=True)
        print(f"  post-filter EEG channel SD: median={np.median(sds):.3e}  "
              f"min={sds.min():.3e} ({names[sds.argmin()]})  max={sds.max():.3e} ({names[sds.argmax()]})")
        print(f"  max/median channel-SD ratio = {sds.max()/np.median(sds):.1f}")
        flat = [(names[i], sds[i]) for i in np.argsort(sds)[:3]]
        loud = [(names[i], sds[i]) for i in np.argsort(sds)[-3:]]
        print(f"  quietest 3: {[(n, f'{v:.2e}') for n,v in flat]}")
        print(f"  loudest  3: {[(n, f'{v:.2e}') for n,v in loud]}")
        raw.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="ignore")
        csd = mne.preprocessing.compute_current_source_density(raw.copy().pick("eeg"))
        c = csd.get_data()
        cn = csd.ch_names
        fi = cn.index("FCz")
        print(f"  AFTER CSD: all-ch SD median={np.median(c.std(axis=1)):.3e}  "
              f"max={c.std(axis=1).max():.3e} ({cn[int(c.std(axis=1).argmax())]})")
        print(f"  AFTER CSD: FCz SD={c[fi].std():.3e}   -> FCz CSD/raw SD ratio="
              f"{c[fi].std()/sds[names.index('FCz')]:.1f}")
    except Exception as e:
        print(f"\n=== {sub}: FAILED ({e}) ===", flush=True)
    finally:
        for p in paths.values():
            if os.path.exists(p): os.remove(p)
print("\ndone", flush=True)
