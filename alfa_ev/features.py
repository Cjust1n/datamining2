"""Causal, time-aware feature engineering.

Every feature at decision time t uses only grid samples with timestamp <= t:
pandas ``rolling`` windows are trailing (``center=False``) and ``shift`` uses lags >= 0.
Features are computed separately per sequence, so windows never span two flights.

Design constants
----------------
GRID_HZ          10 Hz grid produced by ``data.build_grid``
WINDOW_S         3 s observation window (main statistics)
SHORT_WINDOW_S   1 s window (fast changes)
BASELINE_S       30 s trailing baseline (to express "change vs recent normal")
DECISION_STEP_S  0.5 s between decisions
WARMUP_S         first 3 s of each sequence are not decision points (incomplete window)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import wrap_deg

GRID_HZ = 10
WINDOW_S = 3.0
SHORT_WINDOW_S = 1.0
BASELINE_S = 30.0
DECISION_STEP_S = 0.5
WARMUP_S = 3.0

ID_COLS = ["sequence", "recording_id", "fault_type", "emergency_traj", "t", "t_rel",
           "onset_t", "t_since_onset", "fault_active", "transition"]

# Derived base signals used as model inputs (after the leakage audit, see leakage.py).
MODEL_BASE_SIGNALS = [
    "roll_res", "pitch_res", "yaw_res",            # measured - commanded attitude
    "roll_meas", "pitch_meas",                      # measured attitude
    "gyro_x", "gyro_y", "gyro_z",                   # body rates
    "acc_x", "acc_y", "acc_z",                      # body accelerations
    "vel_z", "speed_h", "climb", "groundspeed",     # kinematics
    "alt_error", "xtrack_error",                    # guidance errors
    "pressure_rate", "wind_speed",
]

# Signals excluded from the model; kept only to demonstrate leakage (see leakage.py).
LEAKY_BASE_SIGNALS = ["throttle", "rcout_ch1", "rcout_ch2", "rcout_ch3", "rcout_ch4"]

RESIDUALS = ["roll_res", "pitch_res", "yaw_res"]
BASELINE_SIGNALS = ["roll_res", "pitch_res", "yaw_res", "climb", "vel_z", "groundspeed",
                    "speed_h", "alt_error", "gyro_x", "gyro_y", "gyro_z"]


def add_derived_signals(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    g["roll_res"] = g["roll_meas"] - g["roll_cmd"]
    g["pitch_res"] = g["pitch_meas"] - g["pitch_cmd"]
    g["yaw_res"] = wrap_deg(g["yaw_meas"] - g["yaw_cmd"])
    g["speed_h"] = np.hypot(g["vel_x"], g["vel_y"])
    g["wind_speed"] = np.hypot(g["wind_x"], g["wind_y"])
    # pressure change over the last second, per sequence (causal backward difference)
    g["pressure_rate"] = g.groupby("sequence", sort=False)["pressure"].diff(int(GRID_HZ))
    return g


def _seq_features(s: pd.DataFrame, base: list[str]) -> pd.DataFrame:
    w = int(WINDOW_S * GRID_HZ)
    ws = int(SHORT_WINDOW_S * GRID_HZ)
    wb = int(BASELINE_S * GRID_HZ)
    lag = int(GRID_HZ)  # 1 s
    X = s[base]
    roll = X.rolling(w, min_periods=w // 2)
    feats = {
        **{f"{c}__mean{WINDOW_S:g}s": v for c, v in roll.mean().items()},
        **{f"{c}__std{WINDOW_S:g}s": v for c, v in roll.std().items()},
        **{f"{c}__min{WINDOW_S:g}s": v for c, v in roll.min().items()},
        **{f"{c}__max{WINDOW_S:g}s": v for c, v in roll.max().items()},
        **{f"{c}__diff1s": v for c, v in (X - X.shift(lag)).items()},
        **{f"{c}__last": v for c, v in X.items()},
    }
    rs = X.rolling(ws, min_periods=ws // 2)
    for c, v in rs.mean().items():
        feats[f"{c}__mean{SHORT_WINDOW_S:g}s"] = v
    for c, v in rs.std().items():
        feats[f"{c}__std{SHORT_WINDOW_S:g}s"] = v
    for c in [c for c in RESIDUALS if c in base]:
        feats[f"{c}__absmean{WINDOW_S:g}s"] = X[c].abs().rolling(w, min_periods=w // 2).mean()
    bl_cols = [c for c in BASELINE_SIGNALS if c in base]
    if bl_cols:
        long_mean = X[bl_cols].rolling(wb, min_periods=wb // 3).mean()
        short_mean = X[bl_cols].rolling(w, min_periods=w // 2).mean()
        for c in bl_cols:
            feats[f"{c}__dev_from_{BASELINE_S:g}s"] = short_mean[c] - long_mean[c]
    return pd.DataFrame(feats, index=s.index)


def decision_mask(g: pd.DataFrame) -> pd.Series:
    """Decision timestamps: every DECISION_STEP_S after WARMUP_S, per sequence."""
    k = int(round(DECISION_STEP_S * GRID_HZ))
    idx_in_seq = g.groupby("sequence", sort=False).cumcount()
    return (idx_in_seq % k == 0) & (g["t_rel"] >= WARMUP_S - 1e-9)


def build_features(grid: pd.DataFrame, base: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Return (table with id columns + features at decision timestamps, feature names)."""
    base = list(base or MODEL_BASE_SIGNALS)
    g = add_derived_signals(grid)
    parts = [_seq_features(s, base) for _, s in g.groupby("sequence", sort=False)]
    F = pd.concat(parts).loc[g.index]
    feat_names = list(F.columns)
    out = pd.concat([g[[c for c in ID_COLS if c in g.columns and c != "transition"]], F], axis=1)
    # Transition rows: the observation window straddles the onset (label 1, mixed data).
    tso = out["t_since_onset"]
    out["transition"] = (tso >= 0) & (tso < WINDOW_S)
    out = out.loc[decision_mask(g)].reset_index(drop=True)
    out[feat_names] = out[feat_names].replace([np.inf, -np.inf], np.nan)
    return out, feat_names
