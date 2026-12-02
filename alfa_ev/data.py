"""Discovery, loading and causal synchronisation of the ALFA processed CSV sequences.

Dataset facts this module relies on (verified against the files and the ALFA paper,
Keipour et al., IJRR 2021):

* ``<root>/<sequence>/<sequence>-<topic>.csv`` - one CSV per ROS topic.
* Column ``%time`` is the ROS receive time in nanoseconds (Unix epoch).
* Topics are asynchronous (about 2-50 Hz) and must not be concatenated row-wise.
* Ground truth: ``failure_status-{engines,aileron,rudder,elevator}.csv`` exist only
  in faulty sequences and are published only while the fault is active.
* Several sequences can be cut from the same original recording; the recording id
  is the date-time stamp in the sequence name.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SEQ_RE = re.compile(r"^carbonZ_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})(?:_(\d))?_(.+)$")

FAILURE_TOPICS = ("engines", "aileron", "rudder", "elevator")

# Signals loaded onto the common grid: name -> (topic, column).
# The selection covers every candidate the leakage audit needs plus the feature set.
SIGNALS: dict[str, tuple[str, str]] = {
    # attitude, commanded vs measured (nav_info, ~20 Hz)
    "roll_cmd": ("mavros-nav_info-roll", "field.commanded"),
    "roll_meas": ("mavros-nav_info-roll", "field.measured"),
    "pitch_cmd": ("mavros-nav_info-pitch", "field.commanded"),
    "pitch_meas": ("mavros-nav_info-pitch", "field.measured"),
    "yaw_cmd": ("mavros-nav_info-yaw", "field.commanded"),
    "yaw_meas": ("mavros-nav_info-yaw", "field.measured"),
    "airspeed_cmd": ("mavros-nav_info-airspeed", "field.commanded"),
    "airspeed_meas": ("mavros-nav_info-airspeed", "field.measured"),
    # navigation errors (~20 Hz)
    "alt_error": ("mavros-nav_info-errors", "field.alt_error"),
    "aspd_error": ("mavros-nav_info-errors", "field.aspd_error"),
    "xtrack_error": ("mavros-nav_info-errors", "field.xtrack_error"),
    "wp_dist": ("mavros-nav_info-errors", "field.wp_dist"),
    # raw IMU (~10 Hz)
    "gyro_x": ("mavros-imu-data_raw", "field.angular_velocity.x"),
    "gyro_y": ("mavros-imu-data_raw", "field.angular_velocity.y"),
    "gyro_z": ("mavros-imu-data_raw", "field.angular_velocity.z"),
    "acc_x": ("mavros-imu-data_raw", "field.linear_acceleration.x"),
    "acc_y": ("mavros-imu-data_raw", "field.linear_acceleration.y"),
    "acc_z": ("mavros-imu-data_raw", "field.linear_acceleration.z"),
    # velocities (~4 Hz)
    "vel_x": ("mavros-local_position-velocity", "field.twist.linear.x"),
    "vel_y": ("mavros-local_position-velocity", "field.twist.linear.y"),
    "vel_z": ("mavros-local_position-velocity", "field.twist.linear.z"),
    # HUD (~2.6 Hz)
    "climb": ("mavros-vfr_hud", "field.climb"),
    "groundspeed": ("mavros-vfr_hud", "field.groundspeed"),
    "throttle": ("mavros-vfr_hud", "field.throttle"),
    "hud_airspeed": ("mavros-vfr_hud", "field.airspeed"),
    "rel_alt": ("mavros-global_position-rel_alt", "field.data"),
    "pressure": ("mavros-imu-atm_pressure", "field.fluid_pressure"),
    "wind_x": ("mavros-wind_estimation", "field.twist.linear.x"),
    "wind_y": ("mavros-wind_estimation", "field.twist.linear.y"),
    # actuator outputs (~3 Hz) - leakage candidates
    "rcout_ch1": ("mavros-rc-out", "field.channels0"),
    "rcout_ch2": ("mavros-rc-out", "field.channels1"),
    "rcout_ch3": ("mavros-rc-out", "field.channels2"),
    "rcout_ch4": ("mavros-rc-out", "field.channels3"),
    # battery - leakage/quality candidate
    "batt_voltage": ("mavros-battery", "field.voltage"),
    "batt_current": ("mavros-battery", "field.current"),
    # autopilot internal attitude command (50 Hz) - reaction candidate
    "mavctrl_roll": ("mavctrl-rpy", "field.x"),
    "mavctrl_pitch": ("mavctrl-rpy", "field.y"),
}

ANGLE_SIGNALS = ("yaw_cmd", "yaw_meas")

# Maximum age (s) of the last observation that may be carried forward onto the grid.
# Slowest used topic is ~2.1 Hz (wind estimation), so 1.5 s covers normal jitter
# without carrying stale values across telemetry drop-outs.
MAX_STALENESS_S = 1.5


@dataclass
class SequenceInfo:
    name: str
    path: Path
    recording_id: str
    part: int
    label_text: str
    has_ground_truth: bool
    is_fault: bool
    fault_type: str
    emergency_traj: bool
    failure_topics: list[str] = field(default_factory=list)


def default_data_root() -> Path:
    """Locate the processed ALFA folder. ``ALFA_DATA_ROOT`` overrides the default."""
    env = os.environ.get("ALFA_DATA_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent.parent
    return here / "Dataset" / "processed" / "processed"


def parse_sequence_name(name: str) -> dict:
    m = SEQ_RE.match(name)
    if not m:
        raise ValueError(f"Unrecognised ALFA sequence name: {name}")
    rec, part, label = m.groups()
    label_l = label.lower()
    if "no_ground_truth" in label_l:
        ftype = "unlabelled"
    elif "no_failure" in label_l:
        ftype = "no_fault"
    elif "engine" in label_l:
        ftype = "engine"
    elif "rudder" in label_l and "aileron" in label_l:
        ftype = "rudder+aileron"
    elif "rudder" in label_l:
        ftype = "rudder"
    elif "elevator" in label_l:
        ftype = "elevator"
    elif "aileron" in label_l:
        ftype = "aileron"
    else:
        ftype = "unknown"
    return dict(
        recording_id=rec,
        part=int(part) if part else 1,
        label_text=label,
        fault_type=ftype,
        emergency_traj="emr_traj" in label_l,
    )


def discover_sequences(root: Path | str | None = None) -> list[SequenceInfo]:
    root = Path(root) if root else default_data_root()
    if not root.is_dir():
        raise FileNotFoundError(f"ALFA processed folder not found: {root}")
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("carbonZ_")):
        meta = parse_sequence_name(d.name)
        ftopics = sorted(
            f.name.split("failure_status-")[1][:-4]
            for f in d.glob(f"{d.name}-failure_status-*.csv")
        )
        out.append(
            SequenceInfo(
                name=d.name,
                path=d,
                has_ground_truth=meta["fault_type"] != "unlabelled",
                is_fault=len(ftopics) > 0,
                failure_topics=ftopics,
                **meta,
            )
        )
    return out


def sequences_table(seqs: list[SequenceInfo]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            dict(
                sequence=s.name,
                recording_id=s.recording_id,
                part=s.part,
                fault_type=s.fault_type,
                is_fault=s.is_fault,
                has_ground_truth=s.has_ground_truth,
                emergency_traj=s.emergency_traj,
                failure_topics="+".join(s.failure_topics),
            )
            for s in seqs
        ]
    )


def topic_path(seq: SequenceInfo, topic: str) -> Path:
    return seq.path / f"{seq.name}-{topic}.csv"


def load_topic(seq: SequenceInfo, topic: str, columns: list[str] | None = None) -> pd.DataFrame | None:
    """Load one topic CSV with time in seconds (column ``t``). Returns None if absent."""
    p = topic_path(seq, topic)
    if not p.exists():
        return None
    usecols = None if columns is None else ["%time", *columns]
    df = pd.read_csv(p, usecols=usecols)
    df.insert(0, "t", df.pop("%time").astype("int64") / 1e9)
    return df.sort_values("t", kind="stable").reset_index(drop=True)


def fault_onset(seq: SequenceInfo) -> tuple[float | None, dict]:
    """Earliest timestamp at which any failure_status topic reports a non-zero value.

    Returns (onset_time_s or None, {topic: first code}).
    """
    onset, codes = None, {}
    for topic in seq.failure_topics:
        df = load_topic(seq, f"failure_status-{topic}")
        if df is None or df.empty:
            continue
        vals = pd.to_numeric(df["field.data"], errors="coerce")
        active = df.loc[vals.fillna(0) != 0]
        if active.empty:
            continue
        t0 = float(active["t"].iloc[0])
        codes[topic] = int(vals.loc[active.index[0]])
        onset = t0 if onset is None else min(onset, t0)
    return onset, codes


def wrap_deg(x):
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def build_grid(seq: SequenceInfo, hz: float = 10.0, signals: dict | None = None) -> pd.DataFrame:
    """Synchronise the selected signals onto a regular grid with *causal* alignment.

    For each grid time t, the value is the most recent observation with timestamp <= t
    (``merge_asof`` direction='backward'), and only if it is at most MAX_STALENESS_S old.
    No interpolation is used, because interpolation would use the next (future) sample.
    Missing topics produce NaN columns; nothing is fabricated.
    """
    signals = signals or SIGNALS
    by_topic: dict[str, list[tuple[str, str]]] = {}
    for name, (topic, col) in signals.items():
        by_topic.setdefault(topic, []).append((name, col))

    frames = {}
    starts, ends = [], []
    for topic, items in by_topic.items():
        df = load_topic(seq, topic, [c for _, c in items])
        if df is None or df.empty:
            frames[topic] = None
            continue
        df = df.rename(columns={c: n for n, c in items})
        for n, _ in items:
            df[n] = pd.to_numeric(df[n], errors="coerce").astype(float)
        frames[topic] = df
        starts.append(df["t"].iloc[0])
        ends.append(df["t"].iloc[-1])

    # Grid spans the period in which the core attitude topic exists.
    core = frames.get("mavros-nav_info-roll")
    if core is None:
        raise ValueError(f"{seq.name}: core topic mavros-nav_info-roll missing")
    t0, t1 = core["t"].iloc[0], core["t"].iloc[-1]
    step = 1.0 / hz
    grid = pd.DataFrame({"t": np.arange(np.ceil(t0 * hz) / hz, t1 + 1e-9, step)})

    for topic, items in by_topic.items():
        df = frames[topic]
        names = [n for n, _ in items]
        if df is None:
            for n in names:
                grid[n] = np.nan
            continue
        src = df[["t", *names]].rename(columns={"t": "t_src"})
        merged = pd.merge_asof(
            grid[["t"]], src, left_on="t", right_on="t_src", direction="backward"
        )
        stale = (merged["t"] - merged["t_src"]) > MAX_STALENESS_S
        for n in names:
            v = merged[n].to_numpy(copy=True)
            v[stale.to_numpy() | merged["t_src"].isna().to_numpy()] = np.nan
            grid[n] = v

    for n in ANGLE_SIGNALS:
        if n in grid:
            grid[n] = wrap_deg(grid[n])
    return grid


def load_sequence(seq: SequenceInfo, hz: float = 10.0) -> pd.DataFrame:
    """Grid + labels + identifiers for one sequence."""
    g = build_grid(seq, hz=hz)
    onset, codes = fault_onset(seq)
    g.insert(0, "sequence", seq.name)
    g.insert(1, "recording_id", seq.recording_id)
    g.insert(2, "fault_type", seq.fault_type)
    g.insert(3, "emergency_traj", seq.emergency_traj)
    g["t_rel"] = g["t"] - g["t"].iloc[0]
    if onset is None:
        g["onset_t"] = np.nan
        g["t_since_onset"] = np.nan
        g["fault_active"] = 0
    else:
        g["onset_t"] = onset
        g["t_since_onset"] = g["t"] - onset
        g["fault_active"] = (g["t"] >= onset).astype(int)
    g["fault_codes"] = ";".join(f"{k}={v}" for k, v in codes.items())
    return g


def load_all(seqs: list[SequenceInfo], hz: float = 10.0, cache: Path | None = None,
             verbose: bool = False) -> pd.DataFrame:
    """Load every sequence onto its own grid and stack them (each row keeps its ids).

    ``cache`` is a pandas pickle file (pickle needs no extra binary dependency; parquet
    via pyarrow was blocked by the Windows Application Control policy on the
    development machine). The cache is used only if it holds exactly the same sequences.
    """
    if cache is not None and Path(cache).exists():
        cached = pd.read_pickle(cache)
        if set(cached["sequence"].unique()) == {s.name for s in seqs}:
            return cached
    parts = []
    for s in seqs:
        if verbose:
            print("loading", s.name)
        parts.append(load_sequence(s, hz=hz))
    df = pd.concat(parts, ignore_index=True)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cache)
    return df
