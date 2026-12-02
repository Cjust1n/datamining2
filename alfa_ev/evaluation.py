"""Economic evaluation of the abort decision.

Two levels are evaluated, with the same Delta EV = p*B - (1-p)*K logic:

1. Decision (window) level - every decision step is an independent choice.
   Expected Delta EV per decision under a deployment prevalence pi:
       ML policy        : pi * TPR * B  -  (1 - pi) * FPR * K
       Always ABORT     : pi * B        -  (1 - pi) * K
       Always CONTINUE  : 0
       Perfect oracle   : pi * B
   TPR/FPR are measured on the held-out ALFA test windows; pi is an assumption.

2. Flight / event level - the first alarm ends the flight (the aircraft aborts).
   Overlapping windows are NOT counted as independent false alarms: consecutive alarm
   steps form one alarm *episode*. Measured on the test flights:
       detection rate r, detection delays d_i, false-alarm episodes per normal flight hour.
   Expected Delta EV per mission (relative to always continuing):
       rho_m * mean_i[ B * g(d_i) * detected_i ]  -  (1 - rho_m) * P_FA(T) * K
   with P_FA(T) = 1 - exp(-lambda_FA * T) (Poisson assumption) and g(d) a benefit decay
   with detection delay (assumption; g = 1 means no decay).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .ev import decision_threshold, prior_shift


# ---------------------------------------------------------------- decision level
def rates_at_threshold(y, p, thr) -> tuple[float, float]:
    y = np.asarray(y).astype(bool)
    a = np.asarray(p) > thr
    tpr = a[y].mean() if y.any() else np.nan
    fpr = a[~y].mean() if (~y).any() else np.nan
    return float(tpr), float(fpr)


def window_level_ev(y, p_cal, train_prev: float, deploy_prev: float, B: float, K: float) -> dict:
    """Expected Delta EV per decision step for ML / always-abort / always-continue / oracle."""
    p_dep = prior_shift(p_cal, train_prev, deploy_prev)
    thr = decision_threshold(B, K)
    tpr, fpr = rates_at_threshold(y, p_dep, thr)
    pi = deploy_prev
    return {
        "B": B, "K": K, "deploy_prev": pi, "threshold": thr, "tpr": tpr, "fpr": fpr,
        "ev_ml": pi * tpr * B - (1 - pi) * fpr * K,
        "ev_always_abort": pi * B - (1 - pi) * K,
        "ev_always_continue": 0.0,
        "ev_oracle": pi * B,
    }


def window_level_grid(y, p_cal, train_prev, deploy_prevs, bk_ratios, K: float = 1.0) -> pd.DataFrame:
    rows = []
    for pi in deploy_prevs:
        for r in bk_ratios:
            rows.append(window_level_ev(y, p_cal, train_prev, pi, B=r * K, K=K))
    df = pd.DataFrame(rows)
    df["bk_ratio"] = df["B"] / df["K"]
    df["ev_best_trivial"] = np.maximum(df["ev_always_abort"], df["ev_always_continue"])
    df["ml_advantage"] = df["ev_ml"] - df["ev_best_trivial"]
    df["share_of_oracle"] = np.where(df["ev_oracle"] > 0, df["ev_ml"] / df["ev_oracle"], np.nan)
    return df


# ---------------------------------------------------------------- event level
def alarm_episodes(alarm: np.ndarray) -> int:
    """Number of contiguous runs of True."""
    a = np.asarray(alarm, bool).astype(int)
    return int(np.sum(np.diff(np.r_[0, a]) == 1))


def simulate_flights(df: pd.DataFrame, p_dep: np.ndarray, thr: float, persistence: int = 1,
                     step_s: float = 0.5) -> pd.DataFrame:
    """Replay each flight through the policy.

    df must contain sequence, fault_type, t_since_onset (NaN for normal flights), t_rel.
    ``persistence`` k: raise the alarm only after k consecutive steps above threshold.
    Returns one row per sequence with the first alarm, outcome and false-alarm statistics.
    """
    d = df[["sequence", "fault_type", "t_rel", "t_since_onset"]].copy()
    d["p"] = p_dep
    out = []
    for seq, s in d.groupby("sequence", sort=False):
        s = s.sort_values("t_rel")
        above = (s["p"].to_numpy() > thr).astype(int)
        if persistence > 1:
            run = pd.Series(above).groupby((pd.Series(above) == 0).cumsum()).cumsum().to_numpy()
            alarm = run >= persistence
        else:
            alarm = above.astype(bool)
        tso = s["t_since_onset"].to_numpy()
        is_fault = not np.all(np.isnan(tso))
        normal_mask = np.isnan(tso) | (tso < 0)
        normal_hours = normal_mask.sum() * step_s / 3600.0
        fa_episodes = alarm_episodes(alarm[normal_mask])
        first_idx = np.flatnonzero(alarm)
        row = dict(sequence=seq, fault_type=s["fault_type"].iloc[0], is_fault=is_fault,
                   normal_hours=normal_hours, fa_episodes=fa_episodes,
                   post_fault_s=float(np.nanmax(tso)) if is_fault else 0.0)
        if len(first_idx) == 0:
            row.update(first_alarm_t=np.nan, outcome="missed" if is_fault else "no_alarm",
                       delay_s=np.nan)
        else:
            i = first_idx[0]
            t_alarm = s["t_rel"].iloc[i]
            if is_fault and tso[i] >= 0:
                row.update(first_alarm_t=t_alarm, outcome="detected", delay_s=float(tso[i]))
            else:
                row.update(first_alarm_t=t_alarm, outcome="false_abort", delay_s=np.nan)
        out.append(row)
    return pd.DataFrame(out)


def poisson_rate_ci(events: int, exposure_h: float, alpha: float = 0.05) -> tuple[float, float, float]:
    """Point estimate and exact (Garwood) CI of a Poisson rate per hour."""
    if exposure_h <= 0:
        return np.nan, np.nan, np.nan
    lo = 0.0 if events == 0 else stats.chi2.ppf(alpha / 2, 2 * events) / 2
    hi = stats.chi2.ppf(1 - alpha / 2, 2 * events + 2) / 2
    return events / exposure_h, lo / exposure_h, hi / exposure_h


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    z = stats.norm.ppf(1 - alpha / 2)
    ph = k / n
    den = 1 + z ** 2 / n
    c = (ph + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def event_summary(sim: pd.DataFrame) -> dict:
    f = sim[sim["is_fault"]]
    n_det = int((f["outcome"] == "detected").sum())
    lam, lam_lo, lam_hi = poisson_rate_ci(int(sim["fa_episodes"].sum()), sim["normal_hours"].sum())
    r_lo, r_hi = wilson_ci(n_det, len(f))
    normal_flights = sim[~sim["is_fault"]]
    return {
        "n_flights": len(sim), "n_fault_flights": len(f), "n_detected": n_det,
        "detection_rate": n_det / len(f) if len(f) else np.nan,
        "detection_rate_ci": (r_lo, r_hi),
        "n_false_abort_flights": int((sim["outcome"] == "false_abort").sum()),
        "n_normal_flights_with_alarm": int((normal_flights["outcome"] == "false_abort").sum()),
        "n_normal_flights": len(normal_flights),
        "pre_onset_false_aborts_in_fault_flights": int((f["outcome"] == "false_abort").sum()),
        "fa_episodes": int(sim["fa_episodes"].sum()),
        "normal_hours": float(sim["normal_hours"].sum()),
        "fa_per_hour": lam, "fa_per_hour_ci": (lam_lo, lam_hi),
        "median_delay_s": float(f["delay_s"].median()) if n_det else np.nan,
        "max_delay_s": float(f["delay_s"].max()) if n_det else np.nan,
    }


def benefit_decay(delay_s, d_max_s: float | None):
    """g(d): share of B still achievable after a detection delay d (assumption).
    None -> no decay (g = 1 for any detection within the recorded post-fault period)."""
    d = np.asarray(delay_s, float)
    if d_max_s is None:
        return np.ones_like(d)
    return np.clip(1.0 - d / d_max_s, 0.0, 1.0)


def mission_level_ev(sim: pd.DataFrame, fa_per_hour: float, B: float, K: float, rho_m: float,
                     mission_h: float, d_max_s: float | None) -> dict:
    """Expected Delta EV per mission (relative to always continuing)."""
    f = sim[sim["is_fault"]]
    det = (f["outcome"] == "detected").to_numpy()
    g = benefit_decay(f["delay_s"].fillna(np.inf).to_numpy(), d_max_s)
    mean_benefit = float(np.mean(np.where(det, B * g, 0.0))) if len(f) else np.nan
    p_fa = 1.0 - np.exp(-fa_per_hour * mission_h)
    return {
        "B": B, "K": K, "rho_m": rho_m, "mission_h": mission_h, "d_max_s": d_max_s,
        "fa_per_hour": fa_per_hour, "p_false_abort_per_mission": p_fa,
        "mean_benefit_given_fault": mean_benefit,
        "ev_ml": rho_m * mean_benefit - (1 - rho_m) * p_fa * K,
        "ev_always_abort": rho_m * B - (1 - rho_m) * K,
        "ev_always_continue": 0.0,
        "ev_oracle": rho_m * B,
        "cost_false_aborts": (1 - rho_m) * p_fa * K,
        "benefit_detected_faults": rho_m * mean_benefit,
        "benefit_forgone_missed_or_late": rho_m * (B - mean_benefit),
    }


def break_even_bk(sim: pd.DataFrame, fa_per_hour: float, rho_m: float, mission_h: float,
                  d_max_s: float | None) -> float:
    """Smallest B/K at which the ML policy beats always-continue at mission level.
    Delta EV_ml = rho*B*m - (1-rho)*P_FA*K > 0  <=>  B/K > (1-rho)*P_FA / (rho*m),
    where m = mean_i g(d_i)*detected_i. Returns inf if the model detects nothing."""
    f = sim[sim["is_fault"]]
    det = (f["outcome"] == "detected").to_numpy()
    m = float(np.mean(np.where(det, benefit_decay(f["delay_s"].fillna(np.inf).to_numpy(), d_max_s), 0.0)))
    p_fa = 1.0 - np.exp(-fa_per_hour * mission_h)
    if m == 0:
        return np.inf
    return (1 - rho_m) * p_fa / (rho_m * m)
