"""Decode ds005114 DPX trigger codes into trial-level behavior for every
subject-session (trial type, accuracy, RT, cue-locked RT).

Why not use the BIDS `trial_type` column: it is unreliable. For sub-001 it
assigns 205 events to CueAOnset vs 7 to CueBOnset, never emits
Probe_bX_onset at all, and dumps 60 real cue/probe events into "STATUS"
(every trigger code >= 13 is misfiled). The raw `value` trigger codes are
clean and completely structured, so we decode those instead.

Trigger scheme (recovered empirically -- see EDA_NOTES.md):

  cue    1..36  = 1 + 6*cue_id + probe_id      cue_id, probe_id in 0..5
  probe 51..86  = cue code + 50                (always matches its own cue;
                                                verified 0 mismatches / 51786 trials)
  cue_id   0 = valid cue "A",   1..5 = invalid cues "B1..B5"
  probe_id 0 = valid probe "X", 1..5 = invalid probes "Y1..Y5"
  target response is required only on AX (cue A + probe X), 70% of trials.

  cue-slot responses      37 correct | 38, 40 error/omission
  probe-slot responses    43 correct target (AX only)
                          41 correct non-target (AY/BX/BY only)
                          42 error on AX
                          44 error on non-AX (false alarm)
                          46 late / no response (median RT 3.09s)
  non-trial codes         99 practice filler, 149 block marker,
                          100/101/200/201/255/50 (rare, <25 total), 'boundary'

The cue_id/probe_id factor assignment is NOT arbitrary: because the probe is
not yet on screen when the cue response is emitted, only the true cue factor
can modulate cue-locked RT. cue_id = (code-1)//6 produces a -0.176s
valid-vs-invalid effect with levels 1-5 flat (0.638-0.650s); the transposed
reading produces only -0.029s. The behavioral signature agrees (AY slow and
accurate = conflict; BX fast and error-prone = prepotent-X capture).
"""
import glob, os, re
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(HERE, "data", "events")
NON_TRIAL = {99, 149, 100, 101, 200, 201, 255, 50}
CUE_OK, CUE_BAD = 37, (38, 40)
PROBE_CORRECT, PROBE_ERROR, PROBE_LATE = (41, 43), (42, 44), 46


def decode_session(path):
    df = pd.read_csv(path, sep="\t")
    v = df["value"].astype(str).str.replace("S", "", regex=False).str.strip()
    m = v.str.fullmatch(r"\d+")
    if not m.any():
        return pd.DataFrame()
    df = df[m].copy()
    df["code"] = v[m].astype(int).values
    df = df[~df.code.isin(NON_TRIAL)].reset_index(drop=True)
    code, ons = df.code.values, df.onset.values

    cues = np.flatnonzero((code >= 1) & (code <= 36))
    out = []
    for a, b in zip(cues, list(cues[1:]) + [len(code)]):
        seg, segons = code[a + 1:b], ons[a + 1:b]
        hit = np.flatnonzero(seg == code[a] + 50)
        if not len(hit):
            continue                      # cue with no probe: dropped (none observed)
        j = hit[0]
        cue_r = [(c, o) for c, o in zip(seg[:j], segons[:j]) if 37 <= c <= 40]
        probe_r = [(c, o) for c, o in zip(seg[j + 1:], segons[j + 1:]) if 41 <= c <= 46]
        cc = int(code[a])
        cue_id, probe_id = (cc - 1) // 6, (cc - 1) % 6
        pr = probe_r[0][0] if probe_r else -1
        out.append(dict(
            cue_code=cc, cue_id=cue_id, probe_id=probe_id,
            cond=("A" if cue_id == 0 else "B") + ("X" if probe_id == 0 else "Y"),
            cue_onset=ons[a], probe_onset=segons[j],
            delay=segons[j] - ons[a],
            cue_resp=cue_r[0][0] if cue_r else -1,
            cue_rt=(cue_r[0][1] - ons[a]) if cue_r else np.nan,
            probe_resp=pr,
            rt=(probe_r[0][1] - segons[j]) if probe_r else np.nan,
            n_probe_resp=len(probe_r),
        ))
    t = pd.DataFrame(out)
    if not len(t):
        return t
    t["correct"] = t.probe_resp.isin(PROBE_CORRECT)
    t["error"] = t.probe_resp.isin(PROBE_ERROR)
    t["late"] = t.probe_resp == PROBE_LATE
    t["cue_correct"] = t.cue_resp == CUE_OK
    t["trial_num"] = np.arange(1, len(t) + 1)
    return t


frames = []
for f in sorted(glob.glob(os.path.join(EV, "*_events.tsv"))):
    t = decode_session(f)
    if not len(t):
        print(f"  no trials decoded: {os.path.basename(f)}")
        continue
    t.insert(0, "session", re.search(r"(ses-\d+)", f).group(1))
    t.insert(0, "participant_id", re.search(r"(sub-\d+)", f).group(1))
    frames.append(t)

trials = pd.concat(frames, ignore_index=True)
trials.to_csv(os.path.join(HERE, "data", "behavior_trials.csv.gz"), index=False, compression="gzip")

# per subject-session summary
g = trials.groupby(["participant_id", "session"])
summ = g.agg(n_trials=("cond", "size"), acc=("correct", "mean"),
             err_rate=("error", "mean"), late_rate=("late", "mean"),
             cue_acc=("cue_correct", "mean"), median_delay=("delay", "median")).reset_index()
for c in ["AX", "AY", "BX", "BY"]:
    sub = trials[trials.cond == c]
    s = sub.groupby(["participant_id", "session"]).agg(**{
        f"n_{c}": ("cond", "size"), f"err_{c}": ("error", "mean"),
        f"rt_{c}": ("rt", lambda s: s[sub.loc[s.index, "correct"]].median()),
    }).reset_index()
    summ = summ.merge(s, on=["participant_id", "session"], how="left")
summ["rt_all"] = g.apply(lambda d: d.loc[d.correct, "rt"].median(), include_groups=False).values
summ["cue_rt_A"] = trials[trials.cue_correct & (trials.cue_id == 0)].groupby(
    ["participant_id", "session"]).cue_rt.median().reindex(
    pd.MultiIndex.from_frame(summ[["participant_id", "session"]])).values
summ["cue_rt_B"] = trials[trials.cue_correct & (trials.cue_id != 0)].groupby(
    ["participant_id", "session"]).cue_rt.median().reindex(
    pd.MultiIndex.from_frame(summ[["participant_id", "session"]])).values
# dual-mechanisms indices
summ["reactive_cost_rt"] = summ.rt_AY - summ.rt_AX      # AY conflict slowing
summ["proactive_cost_err"] = summ.err_BX - summ.err_AX  # BX proactive-control failure
summ["pbi_err"] = (summ.err_AY - summ.err_BX) / (summ.err_AY + summ.err_BX)
summ.to_csv(os.path.join(HERE, "data", "behavior_summary.csv"), index=False)
print(f"\ntrials={len(trials)}  subject-sessions={len(summ)}")
print(f"saved data/behavior_trials.csv.gz and data/behavior_summary.csv")
