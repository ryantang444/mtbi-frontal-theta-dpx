"""Diagnose why fcz_theta_power spans 5.6 orders of magnitude across subjects.

Two competing explanations, with different fixes:
  (a) per-subject units/scaling difference -> fix by within-subject normalisation
  (b) large artifacts retained (the CSD path does NO amplitude rejection)
      -> fix by reinstating rejection in CSD-appropriate units

(a) predicts a roughly uniform amplitude ratio between a high-power and a
normal subject. (b) predicts similar median/quantile amplitudes but wildly
different extremes (kurtosis, max/median ratio).
"""
import os, subprocess, sys
import numpy as np, mne
mne.set_log_level("ERROR")

BASE = "https://s3.amazonaws.com/openneuro.org/ds005114"
TMP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "_tmp_scale")
os.makedirs(TMP, exist_ok=True)
# sub-074: fcz_theta_power=141.8 (highest)  sub-051: 35.8   sub-001: 0.056 (typical)
SUBS = ["sub-074", "sub-051", "sub-001", "sub-002"]

for sub in SUBS:
    paths = {}
    try:
        for suf in ["eeg.set", "eeg.fdt"]:
            k = f"{sub}_ses-01_task-DPX_{suf}"
            p = os.path.join(TMP, k)
            if not os.path.exists(p):
                r = subprocess.run(["curl", "-sL", "-f", f"{BASE}/{sub}/ses-01/eeg/{k}", "-o", p])
                if r.returncode != 0:
                    raise RuntimeError("download failed")
            paths[suf] = p
        raw = mne.io.read_raw_eeglab(paths["eeg.set"], preload=True)
        picks = mne.pick_types(raw.info, eeg=True)
        d = raw.get_data(picks=picks)            # volts as MNE reports them
        fcz = raw.ch_names.index("FCz") if "FCz" in raw.ch_names else picks[0]
        x = raw.get_data(picks=[fcz])[0]
        from scipy import stats as st
        print(f"\n=== {sub}  ({d.shape[0]} eeg ch, {d.shape[1]/raw.info['sfreq']:.0f}s) ===", flush=True)
        print(f"  all-channel  SD={d.std():.3e}  median|x|={np.median(np.abs(d)):.3e}  "
              f"p99|x|={np.percentile(np.abs(d),99):.3e}  max|x|={np.abs(d).max():.3e}")
        print(f"  FCz          SD={x.std():.3e}  median|x|={np.median(np.abs(x)):.3e}  "
              f"p99|x|={np.percentile(np.abs(x),99):.3e}  max|x|={np.abs(x).max():.3e}")
        print(f"  FCz  max/median ratio={np.abs(x).max()/np.median(np.abs(x)):.1f}   "
              f"kurtosis={st.kurtosis(x):.1f}   p99/median={np.percentile(np.abs(x),99)/np.median(np.abs(x)):.1f}")
        print(f"  frac of FCz samples > 10x median|x|: {np.mean(np.abs(x) > 10*np.median(np.abs(x))):.4f}")
    except Exception as e:
        print(f"\n=== {sub}: FAILED ({e}) ===", flush=True)
    finally:
        for p in paths.values():
            if os.path.exists(p):
                os.remove(p)
print("\ndone", flush=True)
