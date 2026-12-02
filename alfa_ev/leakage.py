"""Leakage and data-quality audit of candidate telemetry signals.

Each raw grid signal is measured, and the keep/exclude decision follows explicit
criteria instead of a name blacklist:

* ``unusable``     - the signal is missing, or constant (zero variance), in more than
                     half of the sequences; a model cannot learn from it reliably.
* ``injection_artifact`` - in fault sequences the signal becomes *frozen* (exactly
                     constant) or *exactly zero* after onset much more often than before.
                     This is how the firmware fault switch shows up, not the physical
                     response of the aircraft. Example: a real engine failure would make the
                     autopilot command more throttle; ALFA's DisableEngine shows throttle = 0.
* ``by_design``    - commanded/plan signals (commanded attitude, waypoint distance,
                     internal autopilot command). Their raw values describe the mission
                     plan and, in ``*_with_emr_traj`` sequences, the emergency trajectory
                     that was started *because of* the ground-truth fault. Only residuals
                     (measured - commanded) are used.
* ``keep``         - none of the above.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BY_DESIGN = {
    "roll_cmd": "commanded value: plan / emergency-trajectory reaction; used only inside roll_res",
    "pitch_cmd": "commanded value: plan / emergency-trajectory reaction; used only inside pitch_res",
    "yaw_cmd": "commanded value: plan / emergency-trajectory reaction; used only inside yaw_res",
    "airspeed_cmd": "commanded airspeed is a mission constant (16 m/s), no information",
    "wp_dist": "distance to next waypoint describes the mission plan, not aircraft health",
    "mavctrl_roll": "internal autopilot attitude command: reacts to the emergency trajectory",
    "mavctrl_pitch": "internal autopilot attitude command: reacts to the emergency trajectory",
    "yaw_meas": "absolute heading depends on the route; used only inside yaw_res",
    "vel_x": "NED velocity depends on route direction; used as horizontal speed (speed_h)",
    "vel_y": "NED velocity depends on route direction; used as horizontal speed (speed_h)",
    "wind_x": "used as wind speed magnitude (wind_speed)",
    "wind_y": "used as wind speed magnitude (wind_speed)",
    "pressure": "absolute pressure depends on weather/day; used as pressure_rate",
    "rel_alt": "absolute altitude depends on the flight plan; vertical motion is covered by vel_z/climb",
}

DEPENDS_ON_UNUSABLE = {
    "aspd_error": ("airspeed_meas", "airspeed error = commanded - measured airspeed, and measured "
                                     "airspeed is missing (reads 0) in most sequences"),
}

NON_SIGNAL_COLS = {"sequence", "recording_id", "fault_type", "emergency_traj", "t", "t_rel",
                   "onset_t", "t_since_onset", "fault_active", "fault_codes"}


def _frozen(x: np.ndarray) -> bool:
    x = x[~np.isnan(x)]
    return len(x) >= 5 and np.nanstd(x) == 0


def audit_signals(grid: pd.DataFrame, post_window_s: float = 8.0, pre_window_s: float = 20.0,
                  skip_after_onset_s: float = 0.5) -> pd.DataFrame:
    """Per-signal audit metrics over all labelled sequences.

    Columns
    -------
    unusable_seq_frac      share of sequences where the signal is all-NaN or constant
    frozen_post_frac       share of fault sequences where the signal is exactly constant
                           in (onset+0.5 s, onset+8 s] while it varied in the 20 s before
    zero_post_frac/zero_pre_frac  mean share of exact zeros after/before onset
    auc_pre_vs_post        univariate ROC-AUC (max(AUC, 1-AUC)) separating the last 20 s
                           before onset from the first 8 s after onset (pooled)
    """
    sigs = [c for c in grid.columns if c not in NON_SIGNAL_COLS]
    rows = []
    labelled = grid[grid["fault_type"] != "unlabelled"]
    for sig in sigs:
        unusable, frozen, zp, zpre, ftypes = [], [], [], [], []
        pre_vals, post_vals = [], []
        for _, s in labelled.groupby("sequence", sort=False):
            x = s[sig].to_numpy(float)
            unusable.append(np.all(np.isnan(x)) or np.nanstd(x) == 0)
            if s["onset_t"].notna().iloc[0]:
                tso = s["t_since_onset"].to_numpy()
                pre = x[(tso < 0) & (tso >= -pre_window_s)]
                post = x[(tso > skip_after_onset_s) & (tso <= post_window_s)]
                if len(pre) and len(post):
                    frozen.append(_frozen(post) and not _frozen(pre))
                    zp.append(np.mean(post == 0))
                    zpre.append(np.mean(pre == 0))
                    ftypes.append(s["fault_type"].iloc[0])
                    pre_vals.append(pre[~np.isnan(pre)])
                    post_vals.append(post[~np.isnan(post)])
        pv, qv = np.concatenate(pre_vals), np.concatenate(post_vals)
        auc = np.nan
        if len(pv) and len(qv) and np.std(np.r_[pv, qv]) > 0:
            a = roc_auc_score(np.r_[np.zeros(len(pv)), np.ones(len(qv))], np.r_[pv, qv])
            auc = max(a, 1 - a)
        # per-fault-type rates (types with >= 2 sequences), so that an artefact specific
        # to a rare fault type (e.g. 3 rudder sequences) is not diluted by the 23 engine ones
        per = pd.DataFrame(dict(ft=ftypes, frozen=frozen,
                                zjump=np.array(zp) - np.array(zpre)))
        per = per.groupby("ft").agg(n=("frozen", "size"), frozen=("frozen", "mean"),
                                    zjump=("zjump", "mean"))
        per = per[per["n"] >= 2]
        fz_type = per["frozen"].idxmax() if len(per) and per["frozen"].max() > 0 else ""
        zj_type = per["zjump"].idxmax() if len(per) and per["zjump"].max() > 0 else ""
        rows.append(dict(signal=sig,
                         unusable_seq_frac=np.mean(unusable),
                         frozen_post_frac=np.mean(frozen) if frozen else np.nan,
                         frozen_max_type_frac=per["frozen"].max() if len(per) else np.nan,
                         frozen_max_type=fz_type,
                         zero_pre_frac=np.mean(zpre) if zpre else np.nan,
                         zero_post_frac=np.mean(zp) if zp else np.nan,
                         zero_jump_max_type=per["zjump"].max() if len(per) else np.nan,
                         zero_jump_type=zj_type,
                         auc_pre_vs_post=auc))
    return pd.DataFrame(rows)


def decide(audit: pd.DataFrame, unusable_thr: float = 0.5, frozen_type_thr: float = 0.5,
           zero_jump_thr: float = 0.3) -> pd.DataFrame:
    """Apply the documented criteria.

    * unusable: missing/constant in more than ``unusable_thr`` of the sequences;
    * injection artefact (frozen): for at least one fault type with >= 2 sequences, the
      signal freezes after onset in at least ``frozen_type_thr`` of that type's sequences;
    * injection artefact (zeros): for at least one fault type, the share of exact zeros
      rises by at least ``zero_jump_thr`` after onset;
    * depends on an unusable signal (DEPENDS_ON_UNUSABLE);
    * by design (BY_DESIGN): raw plan/command signals, used only through derived features.
    """
    a = audit.copy()
    unusable = set(a.loc[a.unusable_seq_frac > unusable_thr, "signal"])
    decision, reason = [], []
    for _, r in a.iterrows():
        if r.signal in unusable:
            decision.append("exclude")
            reason.append(f"unusable: missing or constant in {r.unusable_seq_frac:.0%} of sequences")
        elif (r.frozen_max_type_frac or 0) >= frozen_type_thr:
            decision.append("exclude")
            reason.append(f"injection artefact: frozen after onset in {r.frozen_max_type_frac:.0%} "
                          f"of '{r.frozen_max_type}' fault sequences")
        elif (r.zero_jump_max_type or 0) >= zero_jump_thr:
            decision.append("exclude")
            reason.append(f"injection artefact: exact zeros rise by {r.zero_jump_max_type:.0%} after "
                          f"onset in '{r.zero_jump_type}' sequences")
        elif r.signal in DEPENDS_ON_UNUSABLE and DEPENDS_ON_UNUSABLE[r.signal][0] in unusable:
            decision.append("exclude")
            reason.append(DEPENDS_ON_UNUSABLE[r.signal][1])
        elif r.signal in BY_DESIGN:
            decision.append("exclude (raw) / derived only")
            reason.append(BY_DESIGN[r.signal])
        else:
            decision.append("keep")
            reason.append("no artefact detected by the audit criteria")
    a["decision"] = decision
    a["reason"] = reason
    return a
