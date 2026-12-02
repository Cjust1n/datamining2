"""Generate ALFA_Expected_Value_Abort_Decision.ipynb from the cell list below.

Run:  python build_notebook.py
The notebook logic lives in the tested package ``alfa_ev``; this file only defines cells.
"""
from pathlib import Path

import nbformat as nbf

cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# =========================================================================== 1
md(r"""
# Expected-Value Abort Decision Support for Autonomous Fixed-Wing UAVs (ALFA dataset)

## 1. Introduction and Research Objective

An autonomous fixed-wing UAV can suffer a **sudden actuator or engine fault** in flight.
The operator (or the onboard system) must then choose between

* **CONTINUE**: carry on with the mission, or
* **ABORT**: stop the mission and recover the aircraft (return to base / land),

and must choose **while the fault is happening**, from telemetry alone.

This notebook builds a Data Mining-based decision support system that

1. estimates, every 0.5 s, the probability **p** that a fault is active, using only past and current telemetry;
2. converts p into a recommendation with the lecturer's Expected Value framework;
3. evaluates the economic value of the decisions against simple policies, and finds the conditions under which the model is worth using.

> **Scope.** This is *in-flight fault detection and abort decision support*.
> It is **not** predictive maintenance: ALFA faults are injected suddenly by modified autopilot firmware and have no degradation before the onset, so nothing here predicts a fault before it happens.
""")

# =========================================================================== 2
md(r"""
## 2. Research Problem and Expected Value Framework

The lecturer's general formula is $EV=\sum_i p(o_i)\,v(o_i)$. For the binary choice ABORT vs CONTINUE we measure every outcome relative to CONTINUE:

| | fault active (prob. $p$) | no fault (prob. $1-p$) |
|---|---|---|
| **ABORT** | $+B$: expected loss avoided | $-K$: unnecessary recovery, inspection, re-flight |
| **CONTINUE** | 0 (reference) | 0 (reference) |

$$\Delta EV = EV(\text{ABORT})-EV(\text{CONTINUE}) = pB-(1-p)K$$

$$\text{ABORT if } \Delta EV>0 \iff p > p^* = \frac{K}{B+K}$$

This is the targeting example in the lecture notes ($p_R(x)V_R + [1-p_R(x)]V_{NR}$), with $V_R=B$ and $V_{NR}=-K$.

**What comes from where (Expected Value decomposition):**

| Element | Source in this notebook |
|---|---|
| Structure of the problem (actions, outcomes) | this section |
| $p$, the probability of an active fault | **Data Mining model trained on ALFA** (measured) |
| How often the detector raises alarms, detects faults, and how late | **measured on held-out ALFA flights** |
| $B$, $K$, the operational fault prevalence, mission length | **external assumptions**. ALFA contains no costs and no crash outcomes, so they are given in *normalised units* ($K=1$) and varied in a sensitivity analysis |
""")

# =========================================================================== 3
md("## 3. Environment and Reproducibility")
code(r"""
import os, sys, json, time, platform, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn, scipy, joblib, psutil
from IPython.display import display, Markdown

PROJECT = Path.cwd()
sys.path.insert(0, str(PROJECT))
from alfa_ev import data as D, features as F, leakage as L, modeling as M, ev as EV, evaluation as E, patterns as P
import mlxtend

SEED = 42
np.random.seed(SEED)
SMOKE = os.environ.get("ALFA_SMOKE", "0") == "1"      # smoke test = small subset of real ALFA data
ART = PROJECT / ("artifacts_smoke" if SMOKE else "artifacts")
FIG = ART / "figures"
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

PROC = psutil.Process()
RUN = {"t_start": time.time(), "peak_rss_mb": 0.0, "sections": {}}
def checkpoint(name):
    rss = PROC.memory_info().rss / 1e6
    RUN["peak_rss_mb"] = max(RUN["peak_rss_mb"], rss)
    RUN["sections"][name] = {"elapsed_s": round(time.time() - RUN["t_start"], 1), "rss_mb": round(rss, 1)}
    print(f"[{name}] elapsed {RUN['sections'][name]['elapsed_s']} s, RSS {rss:.0f} MB")

def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    display(Markdown(f"![{name}]({(FIG / f'{name}.png').relative_to(PROJECT).as_posix()})"))

env = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
       "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
       "matplotlib": matplotlib.__version__, "mlxtend": mlxtend.__version__, "seed": SEED, "smoke_mode": SMOKE}
print(json.dumps(env, indent=1))
checkpoint("environment")
""")

# =========================================================================== 4
md(r"""
## 4. Dataset Discovery

The processed ALFA release is expected at `Dataset/processed/processed/` (or wherever `ALFA_DATA_ROOT` points).
Each sequence is a folder holding one CSV **per ROS topic**.
The `.bag` and `.mat` copies hold the same data, and the raw, telemetry and dataflash archives have **no fault ground truth** (ALFA paper, Sec. 3.1), so only the processed CSVs are used.
""")
code(r"""
ROOT = D.default_data_root()
assert ROOT.is_dir(), f"ALFA data not found at {ROOT}"
seqs_all = D.discover_sequences(ROOT)
seq_table_all = D.sequences_table(seqs_all)
print("data root:", ROOT)
print("sequences:", len(seqs_all), "| original recordings:", seq_table_all.recording_id.nunique())
display(seq_table_all.groupby(["fault_type"]).agg(sequences=("sequence", "size"),
                                                  recordings=("recording_id", "nunique")))
ext = pd.Series([p.suffix for s in seqs_all for p in s.path.iterdir()]).value_counts()
print("file types inside sequence folders:", ext.to_dict())
""")

# =========================================================================== 5
md("## 5. Dataset Structure Inspection")
code(r"""
example = next(s for s in seqs_all if s.fault_type == "engine")
topics = sorted(p.name[len(example.name) + 1:-4] for p in example.path.glob("*.csv"))
rows = []
for tp in topics:
    df = D.load_topic(example, tp)
    dur = df["t"].iloc[-1] - df["t"].iloc[0]
    rows.append({"topic": tp, "rows": len(df), "columns": df.shape[1] - 1,
                 "rate_hz": round((len(df) - 1) / dur, 1) if dur > 0 else np.nan})
print("example sequence:", example.name)
display(pd.DataFrame(rows))
gt = D.load_topic(example, "failure_status-engines")
print("ground-truth topic head (time in s, value):"); display(gt.head(3))
print("first label time minus first telemetry time [s]:",
      round(gt.t.iloc[0] - D.load_topic(example, "mavros-nav_info-roll").t.iloc[0], 2))
""")
md(r"""
**Observations**

* Timestamps (`%time`) are ROS receive times in nanoseconds. The topics are **asynchronous**, at 1–50 Hz, so they cannot be concatenated row by row.
* Ground truth: the `failure_status-*` topics are published **only while a fault is active** (no zero rows). The fault onset is therefore the first label timestamp. The labels are published at about 2–5 Hz, so the label can lag the true onset by up to about 0.2–0.5 s.
* Several sequences come from the same original recording (suffix `_1`, `_2`, ...). The recording id is the date-time stamp, and it is the unit of independence used for splitting.
""")

# =========================================================================== 6
md(r"""
## 6. Data Loading (causal time synchronisation)

Every sequence is put on its own regular **10 Hz grid**. For each grid time $t$, each signal takes its **most recent observation with timestamp $\le t$** (`merge_asof`, backward), provided that observation is at most 1.5 s old; otherwise the value is NaN. No interpolation is used, because interpolation would read the next (future) sample. Sequences are never merged with each other.
""")
code(r"""
labelled = [s for s in seqs_all if s.has_ground_truth]
if SMOKE:
    # Smoke test: a small, deterministic subset of REAL recordings covering every coarse class.
    st = D.sequences_table(labelled)
    st["coarse"] = st.fault_type.map(M.coarse_type)
    rng = np.random.default_rng(SEED)
    keep = set()
    for c in ["no_fault", "engine", "control_surface"]:
        recs = sorted(st.loc[st.coarse == c, "recording_id"].unique())
        keep |= set(rng.choice(recs, size=min(4, len(recs)), replace=False))
    seqs = [s for s in labelled if s.recording_id in keep]
else:
    seqs = labelled
unlabelled = [s.name for s in seqs_all if not s.has_ground_truth]
# minimum test composition used by EVERY call of the recording split (sections 10 and 12)
MIN_TEST = ({"no_fault": 1, "engine": 1, "control_surface": 1} if SMOKE
            else {"no_fault": 2, "engine": 2, "control_surface": 2})
print("excluded (no ground truth):", unlabelled)

cache = ART / "cache" / "grid.pkl"
t0 = time.time()
grid = D.load_all(seqs, hz=F.GRID_HZ, cache=cache)
seq_table = D.sequences_table(seqs)
print(f"loaded {grid.sequence.nunique()} sequences from {grid.recording_id.nunique()} recordings "
      f"-> grid {grid.shape} in {time.time() - t0:.1f} s")
assert grid.groupby("sequence").t.apply(lambda t: t.is_monotonic_increasing).all()
assert (grid.groupby("sequence").recording_id.nunique() == 1).all()
display(grid.head(3))
checkpoint("loading")
""")

# =========================================================================== 7
md("## 7. Data Quality Assessment")
code(r"""
signals = list(D.SIGNALS)
q = pd.DataFrame({
    "nan_share": grid[signals].isna().mean(),
    "seq_all_zero_or_const": [np.mean([s[c].isna().all() or (np.nanstd(s[c].to_numpy(float)) == 0)
                                       for _, s in grid.groupby("sequence")]) for c in signals],
}).round(3)
display(q.sort_values("seq_all_zero_or_const", ascending=False).head(12))

asp = grid.groupby("sequence").agg(airspeed_all_zero=("airspeed_meas", lambda x: bool((x.fillna(0) == 0).all())),
                                   date=("recording_id", lambda r: r.iloc[0][:10]))
print("sequences whose measured airspeed is always 0, by test day:")
display(asp.groupby("date").airspeed_all_zero.agg(["sum", "size"]))
""")
md(r"""
**Quality findings (measured):**

* **Battery** voltage is always 0 and current almost always constant: the topic carries no information.
* **Measured airspeed** (`nav_info/airspeed`, `vfr_hud/airspeed`) reads exactly 0 in every September and October sequence, because the airspeed sensor was not reporting. Missing values are **not filled with made-up numbers**: airspeed and the airspeed error derived from it are excluded.
* RC-out channel 1 is constant (1500 µs) in every sequence.
* NaN shares of the signals used by the model are small (from the start-up of slower topics). Signals with more NaNs (e.g. `mavctrl`) are not used. Remaining NaNs are imputed with the training median *inside* the model pipeline.
""")

# =========================================================================== 8
md(r"""
## 8. Ground Truth Construction

Target: **`fault_active` = 1 if decision time $t \ge$ fault onset**, where the onset is the first non-zero `failure_status` message, else 0.
No-fault sequences are 0 throughout. Decisions are taken every **0.5 s**, using a **3 s** trailing observation window.
Decision rows whose window **straddles the onset** (0 ≤ t − onset < 3 s) are labelled 1 but **dropped from training**, because they mix normal and faulty data. They are kept for testing, since a deployed system must decide there too.
""")
code(r"""
gt_tab = (grid.groupby("sequence")
          .agg(fault_type=("fault_type", "first"), recording=("recording_id", "first"),
               duration_s=("t_rel", "max"), onset_s=("onset_t", "first"), t0=("t", "first"),
               fault_share=("fault_active", "mean"), codes=("fault_codes", "first")))
gt_tab["onset_after_start_s"] = gt_tab.onset_s - gt_tab.t0
gt_tab["post_fault_s"] = gt_tab.duration_s - gt_tab.onset_after_start_s
display(gt_tab.drop(columns=["onset_s", "t0"]).round(1).head(10))
f = gt_tab.dropna(subset=["onset_after_start_s"])
print(f"fault sequences: {len(f)}; pre-fault flight {f.onset_after_start_s.sum()/60:.1f} min, "
      f"post-fault flight {f.post_fault_s.sum()/60:.1f} min (median {f.post_fault_s.median():.1f} s per sequence)")
print(f"normal flight in no-fault sequences: {gt_tab.loc[gt_tab.fault_type=='no_fault','duration_s'].sum()/60:.1f} min")
assert (grid.loc[grid.onset_t.isna(), "fault_active"] == 0).all()
""")

# =========================================================================== 9
md("## 9. Exploratory Data Analysis")
code(r"""
cls = seq_table.assign(coarse=seq_table.fault_type.map(M.coarse_type))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
cls.fault_type.value_counts().plot.bar(ax=ax[0], color="#4C72B0"); ax[0].set_title("Sequences per fault type")
tl = grid.fault_active.value_counts().rename({0: "normal", 1: "fault active"}) / F.GRID_HZ / 60
tl.plot.bar(ax=ax[1], color=["#55A868", "#C44E52"]); ax[1].set_title("Flight time [min] by label")
savefig(fig, "eda_class_distribution")

gd = F.add_derived_signals(grid)
show = ["roll_res", "pitch_res", "climb", "acc_x", "gyro_z", "throttle"]
fig, axes = plt.subplots(len(show), 3, figsize=(13, 10), sharex=True)
for j, ft in enumerate(["engine", "aileron", "rudder"]):
    cand = [s for s in gd[gd.fault_type == ft].sequence.unique()]
    if not cand:
        continue
    s = gd[gd.sequence == cand[0]]
    m = s.t_since_onset.between(-20, 10)
    for i, c in enumerate(show):
        axes[i, j].plot(s.t_since_onset[m], s[c][m], lw=0.8)
        axes[i, j].axvline(0, color="r", ls="--", lw=1)
        axes[i, j].set_ylabel(c, fontsize=8)
    axes[0, j].set_title(f"{ft}: {cand[0][8:30]}", fontsize=9)
axes[-1, 1].set_xlabel("time since fault onset [s]")
savefig(fig, "eda_signals_around_onset")
""")
md(r"""
The fault onset (red line) changes the attitude residuals (measured − commanded), the climb rate and the longitudinal acceleration (loss of thrust).
**Throttle drops to exactly 0** at engine onset. That is the firmware switch, not physics, and Section 10 examines it.
""")

# =========================================================================== 10
md(r"""
## 10. Leakage Investigation

A feature is **leaky** if it reveals the *fault injection mechanism* (or the experimenters' reaction to the known ground truth) rather than the aircraft's physical response.
A model using it would score well on ALFA and fail on real faults.
Instead of excluding signals by name, every candidate is **measured** (`alfa_ev.leakage.audit_signals`), and explicit criteria decide (`decide`):

* **unusable**: missing or constant in more than 50% of sequences;
* **injection artefact (frozen)**: for some fault type, the signal becomes exactly constant after onset in at least 50% of that type's sequences, although it varied before;
* **injection artefact (zeros)**: exact zeros jump by at least 30 percentage points after onset;
* **by design**: raw commanded/plan signals (commanded attitude, waypoint distance, internal autopilot command). In the 14 `*_with_emr_traj` sequences an emergency trajectory was started *at the labelled onset*, so raw commands react to the label. Only residuals (measured − commanded) are used.
""")
code(r"""
audit = L.decide(L.audit_signals(grid))
cols = ["signal", "unusable_seq_frac", "frozen_max_type_frac", "frozen_max_type", "zero_jump_max_type",
        "auc_pre_vs_post", "decision", "reason"]
display(audit[cols].round(2))
audit.to_csv(ART / "leakage_audit.csv", index=False)
excluded = audit.loc[audit.decision == "exclude", "signal"].tolist()
print("excluded signals:", excluded)
""")
code(r"""
# Demonstration: what happens if the leaky signals are used anyway (same split, same model type).
X_leak, names_leak = F.build_features(grid, base=F.MODEL_BASE_SIGNALS + F.LEAKY_BASE_SIGNALS)
train_recs_demo, test_recs_demo = M.recording_split(seq_table, test_size=1/3, seed=SEED, min_test=MIN_TEST)  # same split as Sec. 12
def quick_lr(Xdf, names):
    tr = Xdf[Xdf.recording_id.isin(train_recs_demo) & ~Xdf.transition]
    te = Xdf[Xdf.recording_id.isin(test_recs_demo)]
    m = M.make_models()["LogisticRegression"].fit(tr[names].to_numpy(), tr.fault_active.to_numpy())
    return M.score_probs(te.fault_active.to_numpy(), m.predict_proba(te[names].to_numpy())[:, 1])
clean_names = [n for n in names_leak if n.split("__")[0] in F.MODEL_BASE_SIGNALS]
leaky_only = [n for n in names_leak if n.split("__")[0] in F.LEAKY_BASE_SIGNALS]
leak_cmp = pd.DataFrame({"clean features": quick_lr(X_leak, clean_names),
                         "clean + throttle + rc-out": quick_lr(X_leak, names_leak),
                         "throttle + rc-out only": quick_lr(X_leak, leaky_only)}).T.round(3)
display(leak_cmp)
# Engine faults: how well does throttle alone separate post-onset from pre-onset windows?
te_eng = X_leak[X_leak.recording_id.isin(test_recs_demo) & (X_leak.fault_type == "engine")]
thr_feat = te_eng["throttle__mean1s"]
thr_auc = M.score_ranking(te_eng.fault_active, -thr_feat.fillna(thr_feat.median()))["roc_auc"]
display(Markdown(
    f"Test PR-AUC: clean {leak_cmp.loc['clean features','pr_auc']:.3f}; clean + leaky "
    f"{leak_cmp.loc['clean + throttle + rc-out','pr_auc']:.3f}; leaky signals alone "
    f"{leak_cmp.loc['throttle + rc-out only','pr_auc']:.3f}. On the test engine-failure flights, low 1 s mean "
    f"throttle alone separates fault from normal windows with ROC-AUC {thr_auc:.3f}."))
""")
md(r"""
How to read this: the leaky signals carry the **simulator artefact**. Throttle becomes exactly 0 and servo PWM values freeze when the firmware disables an actuator, so a single throttle feature almost perfectly flags engine faults in ALFA.
Whether adding them to the full feature set changes the pooled PR-AUC depends on the model and the split; the numbers above are measured, not assumed.
Either way, the information is not physically valid: in a real engine failure the autopilot would command *more* throttle. These signals are therefore excluded, and the decision is documented in `artifacts/leakage_audit.csv`.
""")

# =========================================================================== 11
md(r"""
## 11. Feature Engineering (causal)

Base signals (after the audit): attitude residuals (roll, pitch, yaw, the yaw wrapped to ±180°), measured roll and pitch, body rates, body accelerations, vertical and horizontal speed, climb rate, ground speed, altitude and cross-track errors, pressure rate and wind speed.

For each base signal, at decision time $t$, using **only samples at or before $t$**:

* 3 s trailing mean, std, min and max; 1 s trailing mean and std; the last value; a 1 s backward difference;
* for residuals, the 3 s mean absolute value;
* the **deviation of the 3 s mean from a 30 s trailing baseline** (change relative to recent normal flight).

Settings: observation window **3 s**, decision interval **0.5 s**, warm-up 3 s, grid 10 Hz.
All rolling windows are trailing (`center=False`) and computed per sequence.

**History for sequential pattern mining.** The sequential-pattern model needs the states of the previous decision steps. Each decision row therefore also carries **lag blocks**: copies of its features taken from the 1st … 5th *previous* decision row of the same sequence (0.5–2.5 s earlier). The lags only look back, so they are causal. The other models ignore them.
""")
code(r"""
t0 = time.time()
X_all, FEATURES = F.build_features(grid)
print(f"decision rows: {len(X_all)}, features: {len(FEATURES)} ({time.time()-t0:.1f} s)")
bases = sorted({n.split("__")[0] for n in FEATURES})
assert set(bases) <= set(F.MODEL_BASE_SIGNALS)
assert not set(bases) & set(excluded), "an excluded signal reached the feature set"
assert np.isfinite(X_all[FEATURES].to_numpy()[~np.isnan(X_all[FEATURES].to_numpy())]).all()
print("max NaN share in features (imputed later inside the pipeline):", X_all[FEATURES].isna().mean().max().round(3))

# Causality check: features at time t computed on data truncated at t must equal the full-data features.
s0 = grid[grid.sequence == grid.sequence.iloc[0]]
cut = s0.t.iloc[len(s0) // 2]
full_f, _ = F.build_features(s0)
trunc_f, _ = F.build_features(s0[s0.t <= cut])
a = full_f[full_f.t <= cut][FEATURES].to_numpy(); b = trunc_f[FEATURES].to_numpy()
assert a.shape == b.shape and np.allclose(a, b, equal_nan=True), "features use future data"
print("causality check passed: truncating the future does not change any feature value")

SEQ_LAGS = 5                                   # previous decision steps used by the sequential-pattern model
X_all, LAG_COLS = P.add_lag_blocks(X_all, FEATURES, SEQ_LAGS)
MODEL_COLS = FEATURES + LAG_COLS               # current window first, then lag 1 ... lag SEQ_LAGS
_s = X_all[X_all.sequence == X_all.sequence.iloc[0]]
assert np.allclose(_s[[P.lag_name(n, 1) for n in FEATURES]].to_numpy()[1:], _s[FEATURES].to_numpy()[:-1], equal_nan=True)
print(f"lag blocks: {SEQ_LAGS} x {len(FEATURES)} columns; lag 1 equals the previous decision row of the same sequence")
checkpoint("features")
""")

# =========================================================================== 12
md(r"""
## 12. Recording-Level Train / Validation / Test Split

* **Unit of independence = original recording** (sequences `_1`, `_2` from one flight stay together).
* **Test set**: about one third of the recordings, chosen by `StratifiedGroupKFold` with at least two no-fault, engine and control-surface sequences in it. It is **not touched** until Section 14's final evaluation.
* **Validation**: 5-fold `StratifiedGroupKFold` over the *training* recordings. It is used for model comparison, tuning and fitting the calibrator (out-of-fold predictions).
""")
code(r"""
train_recs, test_recs = M.recording_split(seq_table, test_size=1/3, seed=SEED, min_test=MIN_TEST)
assert (train_recs, test_recs) == (train_recs_demo, test_recs_demo)
assert not (train_recs & test_recs)
is_test = X_all.recording_id.isin(test_recs)
TR = X_all[~is_test & ~X_all.transition].reset_index(drop=True)
TE = X_all[is_test].reset_index(drop=True)
assert set(TR.recording_id).isdisjoint(TE.recording_id) and set(TR.sequence).isdisjoint(TE.sequence)
Xtr, ytr, gtr = TR[MODEL_COLS].to_numpy(), TR.fault_active.to_numpy(), TR.recording_id.to_numpy()
Xte, yte = TE[MODEL_COLS].to_numpy(), TE.fault_active.to_numpy()
N_FOLDS = 3 if SMOKE else 5
folds = M.grouped_folds(ytr, gtr, n_splits=N_FOLDS, seed=SEED)
for k, (a_, b_) in enumerate(folds):
    assert set(gtr[a_]).isdisjoint(gtr[b_])
split_tab = pd.DataFrame({
    "recordings": [len(train_recs), len(test_recs)],
    "sequences": [TR.sequence.nunique(), TE.sequence.nunique()],
    "decision rows": [len(TR), len(TE)],
    "fault prevalence (rows)": [ytr.mean().round(3), yte.mean().round(3)]}, index=["train", "test"])
display(split_tab)
display(seq_table.assign(split=np.where(seq_table.recording_id.isin(test_recs), "test", "train"))
        .pivot_table(index="fault_type", columns="split", values="sequence", aggfunc="count", fill_value=0))
RHO_TRAIN = float(ytr.mean())
print("folds are recording-disjoint; dataset (training) fault prevalence per decision =", round(RHO_TRAIN, 3))
""")

# =========================================================================== 12b
md(r"""
## 12b. Clustering of Flight-State Windows (K-Means)

Before any supervised model, the decision windows are **clustered without labels** to see what flight states exist in the telemetry and whether faults fall into distinct states.

* Input: the 166 causal features of the current window, with median imputation, standardisation and PCA to 10 components. Everything is fitted on the **training recordings only**.
* Algorithm: K-Means. The number of clusters is compared by silhouette score (on a sample) and inertia.
* The cluster labels are used afterwards as **items** (frequent pattern mining) and as **sequence elements** (sequential pattern mining). Inside the models, K-Means is refitted on each training fold, so validation recordings never influence their own states.
""")
code(r"""
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
NF = len(FEATURES)
enc_probe = P.StateEncoder(n_clusters=2, seed=SEED).fit(Xtr[:, :NF])
Z_tr = enc_probe.embed(Xtr[:, :NF])
rng_ = np.random.default_rng(SEED)
sil_idx = rng_.choice(len(Z_tr), size=min(3000, len(Z_tr)), replace=False)
K_RANGE = list(range(2, 9)) if SMOKE else list(range(2, 17))
sil_rows = []
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=4, random_state=SEED).fit(Z_tr)
    sil_rows.append({"k": k, "silhouette": silhouette_score(Z_tr[sil_idx], km.labels_[sil_idx]), "inertia": km.inertia_})
sil = pd.DataFrame(sil_rows).set_index("k"); display(sil.round(3))
K_SHOW = int(sil.loc[sil.index >= 4, "silhouette"].idxmax())
print("k with the highest silhouette among k >= 4 (used for the profile below):", K_SHOW)

enc_show = P.StateEncoder(n_clusters=K_SHOW, seed=SEED).fit(Xtr[:, :NF])
st_tr = enc_show.predict(Xtr[:, :NF])
cl = pd.DataFrame({"cluster": st_tr, "fault": ytr, "type": TR.fault_type.to_numpy(), "rec": TR.recording_id.to_numpy()})
prof = cl.groupby("cluster").agg(windows=("fault", "size"), fault_rate=("fault", "mean"),
                                 share_of_all_faults=("fault", "sum"), recordings=("rec", "nunique"),
                                 from_engine_flights=("type", lambda t: (t == "engine").mean()),
                                 from_no_fault_flights=("type", lambda t: (t == "no_fault").mean()))
prof["share_of_all_faults"] = prof["share_of_all_faults"] / ytr.sum()
display(prof.sort_values("fault_rate", ascending=False).round(3))
prof.to_csv(ART / "cluster_profile.csv")

st_te = enc_show.predict(Xte[:, :NF])
rate = prof["fault_rate"]
print("PR-AUC of 'fault rate of my cluster': training (in-sample)",
      round(M.score_ranking(ytr, rate.loc[st_tr].to_numpy())["pr_auc"], 3),
      "| test", round(M.score_ranking(yte, rate.reindex(st_te).fillna(RHO_TRAIN).to_numpy())["pr_auc"], 3))

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].plot(sil.index, sil.silhouette, "o-"); axes[0].set_xlabel("k"); axes[0].set_ylabel("silhouette")
axes[0].set_title("Silhouette (training sample)", fontsize=9)
pts = Z_tr[sil_idx]
axes[1].scatter(pts[:, 0], pts[:, 1], c=st_tr[sil_idx], cmap="tab20", s=4)
axes[1].set_title(f"K-Means states (k={K_SHOW}), PCA 1-2", fontsize=9)
yy = ytr[sil_idx]
axes[2].scatter(pts[yy == 0, 0], pts[yy == 0, 1], s=4, c="lightgray", label="no active fault")
axes[2].scatter(pts[yy == 1, 0], pts[yy == 1, 1], s=4, c="crimson", label="fault active")
axes[2].set_title("Same points, coloured by label", fontsize=9); axes[2].legend(fontsize=7, markerscale=3)
for a_ in axes[1:]:
    a_.set_xlabel("PC 1"); a_.set_ylabel("PC 2")
savefig(fig, "clustering_states")
checkpoint("clustering")
""")
md(r"""
**Reading the clustering.** A cluster with a high fault rate is a flight state that mostly occurs while a fault is active. If faults were spread evenly over all clusters, the states would carry no fault information; the profile table shows how concentrated they are, and over how many recordings each cluster is spread.
A cluster drawn from only one or two recordings describes those flights rather than a general fault state. The PR-AUC of "fault rate of my cluster" is the simplest clustering-only detector. It appears as the model `KMeansClusterRate` in Section 14, where it is refitted per fold and judged out-of-fold.
""")

# =========================================================================== 13
md(r"""
## 13. Baseline Models

* **Rule baseline**: a single hand-set limit on the 3 s mean absolute roll residual, with its threshold chosen on the training data. This resembles a fixed residual alarm.
* **Logistic Regression** (scaled, class-weighted): interpretable linear model.
* **KNN** (`KNN`, scaled features): the fault probability is the (optionally distance-weighted) share of faults among the $k$ nearest training windows. Distances in 166 dimensions are dominated by many weak features, and neighbouring windows of one flight are near-duplicates, so KNN is expected to struggle across recordings.
* **ANN** (`ANN_MLP`, scikit-learn `MLPClassifier`): a feed-forward network with ReLU hidden layers, trained with Adam and L2 penalty `alpha`. Early stopping is off, because its internal validation split is row-random and would mix windows of the same flight.
* **GRU** (`GRU`, recurrent network): reads the current window and its 5 lag blocks as a sequence of 6 feature vectors (oldest first, 0.5 s apart):
  $z_t=\sigma(x_tW_z+h_{t-1}U_z+b_z)$, $r_t=\sigma(x_tW_r+h_{t-1}U_r+b_r)$, $n_t=\tanh(x_tW_n+r_t\odot h_{t-1}U_n+b_n)$, $h_t=(1-z_t)\odot n_t+z_t\odot h_{t-1}$, $p=\sigma(h_Tw+b)$.
  PyTorch is blocked on the development machine by Windows Application Control, so the GRU is implemented in NumPy (`alfa_ev/neural.py`: backpropagation through time, Adam, class-weighted cross-entropy). Its gradient is checked against finite differences in the tests. The number of epochs is fixed (30), for the same reason as the MLP.
* **K-Means cluster fault rate** (`KMeansClusterRate`): the fault probability of a window is the Laplace-smoothed fault rate of its cluster (Section 12b).
* **Frequent pattern mining, FP-Growth** (`FPGrowthRules`). Each window is a **transaction**: its K-Means state (`state=C3`) plus the low/mid/high tertile of the `top_k` features that best separate the classes on the training fold (`roll_res__absmean3s=hi`). FP-Growth mines the frequent itemsets among the fault-active transactions (support ≥ `min_support`, at most 3 items). Each itemset $X$ becomes a class-association rule $X \Rightarrow \text{FAULT}$ with confidence $\hat P(\text{fault}\mid X)=(n_{fault,X}+1)/(n_X+2)$, counted on all training windows. Rules are kept only if their confidence exceeds the base rate. A window's score is the confidence of the strongest rule it matches.
* **Apriori** finds exactly the same frequent itemsets as FP-Growth; only the search differs (candidate generation vs. FP-tree). Section 14 checks this on the training data and compares their run times. The classifier is therefore listed once.
* **Sequential pattern mining, GSP** (`GSPSequenceRules`). Each window is a **sequence** of K-Means states of the last 6 decision steps (2.5 s back to now, oldest first). GSP is the **Apriori principle applied to sequences**: length-$k+1$ candidates are joined from frequent length-$k$ patterns and pruned unless all their sub-patterns are frequent. It mines the frequent subsequences (gaps allowed, up to 4 elements) of the fault-active windows, e.g. $\langle C2, C7, C7\rangle$. The rules are scored as above.

Imbalance: Logistic Regression and the GRU use class weights rather than SMOTE (scikit-learn's MLP and KNN have no class weights; calibration corrects their probabilities). SMOTE would interpolate between strongly overlapping windows and blur flight boundaries. The pattern models mine the fault class directly, and their confidences are smoothed rates. All probabilities are then re-calibrated (Section 16).
Imputation, scaling, clustering, discretisation and mining are all fitted inside the pipelines on the training folds only.
""")
code(r"""
rule_feat = FEATURES.index("roll_res__absmean3s")
rule_oof = TR[FEATURES[rule_feat]].fillna(0).to_numpy()
# The rule has a single monotone score and no fitted parameters, so its ranking quality is
# computed directly (it is not a probability, so no Brier score).
print("rule baseline (|roll residual| 3 s mean), training PR-AUC:",
      round(M.score_ranking(ytr, rule_oof)["pr_auc"], 3))
models = M.make_models(seed=SEED, small=SMOKE, n_features=len(FEATURES), n_lags=SEQ_LAGS, feature_names=FEATURES)
base_rows = {}
for name, mdl in models.items():
    t0 = time.time()
    oof = M.oof_predict(mdl, Xtr, ytr, folds)
    base_rows[name] = {**M.score_probs(ytr, oof), "fit_time_s": time.time() - t0}
display(pd.DataFrame(base_rows).T.round(3))
checkpoint("baselines")
""")

# =========================================================================== 14 + 15
md(r"""
## 14. Model Comparison and 15. Hyperparameter Tuning

Grid search on the grouped validation folds (training recordings only), scored by **PR-AUC** (average precision). PR-AUC suits a rare positive class and does not depend on any cost assumption.
The Brier score is reported to show calibration quality.
**The final model is chosen by validation PR-AUC.** Section 19 then checks whether the economic ranking of the models agrees.
""")
code(r"""
t0 = time.time()
tune_res, best_models, best_oof = M.tune(models, M.param_grids(small=SMOKE), Xtr, ytr, folds)
print(f"tuning took {time.time()-t0:.0f} s")
tune_res["params"] = tune_res["params"].astype(str)
display(tune_res.sort_values(["model", "pr_auc"], ascending=[True, False]).round(3))
tune_res.to_csv(ART / "tuning_results.csv", index=False)
summary = (tune_res.sort_values("pr_auc", ascending=False).groupby("model").head(1).set_index("model"))
BEST = summary.pr_auc.idxmax()
print("selected model (highest validation PR-AUC):", BEST)
checkpoint("tuning")
""")
code(r"""
# Final fit of every tuned family on all training recordings; test set used for reporting only.
fitted = {n: m.fit(Xtr, ytr) for n, m in best_models.items()}
test_raw = {n: m.predict_proba(Xte)[:, 1] for n, m in fitted.items()}
for n, p in test_raw.items():
    assert p.shape == (len(TE),) and np.all((p >= 0) & (p <= 1))
Z = fitted["LogisticRegression"][:-1].transform(Xte)
assert np.isfinite(Z).all(), "NaN/inf reached the logistic regression"
print("logistic-regression input after preprocessing: finite, shape", Z.shape)

def seq_bootstrap_ci(df, p, metric, n=300, seed=SEED):
    rng = np.random.default_rng(seed); seqs_ = df.sequence.unique(); idx = df.groupby("sequence").indices
    vals = []
    for _ in range(n):
        pick = np.concatenate([idx[s] for s in rng.choice(seqs_, len(seqs_), replace=True)])
        y_ = df.fault_active.to_numpy()[pick]
        if 0 < y_.mean() < 1:
            vals.append(metric(y_, p[pick]))
    return np.percentile(vals, [2.5, 97.5])

from sklearn.metrics import average_precision_score
cmp = pd.DataFrame({n: {"val_pr_auc": summary.loc[n, "pr_auc"], **{f"test_{k}": v for k, v in M.score_probs(yte, p).items()}}
                    for n, p in test_raw.items()}).T
cmp["test_pr_auc_95ci"] = [tuple(np.round(seq_bootstrap_ci(TE, test_raw[n], average_precision_score), 3)) for n in cmp.index]
cmp.loc["Rule |roll res|", ["test_pr_auc", "test_roc_auc"]] = [
    M.score_ranking(yte, TE[FEATURES[rule_feat]].fillna(0).to_numpy())[k] for k in ["pr_auc", "roc_auc"]]
display(cmp)
cmp.to_csv(ART / "model_comparison.csv")
""")
code(r"""
# What did the pattern miners find? (final models, fitted on all training recordings)
fpm, spm = fitted["FPGrowthRules"][-1], fitted["GSPSequenceRules"][-1]
print(f"FP-Growth: {fpm.n_itemsets_} frequent itemsets in fault windows, {len(fpm.rules_)} rules kept "
      f"(n_clusters={fpm.n_clusters}, top_k={fpm.top_k}, min_support={fpm.min_support})")
display(fpm.rules_table(10).round(3))
print(f"GSP: {spm.n_patterns_} frequent state subsequences in fault windows, {len(spm.rules_)} rules kept "
      f"(n_clusters={spm.n_clusters}, min_support={spm.min_support})")
display(spm.rules_table(10).round(3))
fpm.rules_table(50).to_csv(ART / "rules_fpgrowth_top50.csv", index=False)
spm.rules_table(50).to_csv(ART / "rules_gsp_top50.csv", index=False)

# Apriori vs FP-Growth on the same transactions: same itemsets and supports, different run time.
T_fault = fpm.transactions(Xtr[:, :len(FEATURES)])[ytr == 1]
mine_rows, mined = [], {}
for miner in ["apriori", "fpgrowth"]:
    t0 = time.perf_counter()
    fi = P.mine_frequent_itemsets(T_fault, fpm.min_support, fpm.max_len, miner)
    mine_rows.append({"miner": miner, "itemsets": len(fi), "seconds": time.perf_counter() - t0})
    mined[miner] = dict(zip(fi.itemsets, fi.support))
assert mined["apriori"].keys() == mined["fpgrowth"].keys()
assert all(abs(mined["apriori"][k] - mined["fpgrowth"][k]) < 1e-12 for k in mined["apriori"])
mine_cmp = pd.DataFrame(mine_rows).set_index("miner"); display(mine_cmp.round(3))
mine_cmp.to_csv(ART / "apriori_vs_fpgrowth.csv")
print(f"Apriori and FP-Growth return identical itemsets and supports on {len(T_fault)} fault transactions "
      f"x {T_fault.shape[1]} items, so the classifier built from them is identical.")
""")
code(r"""
from sklearn.metrics import precision_recall_curve
fig, ax = plt.subplots(figsize=(5.5, 4))
for n, p in test_raw.items():
    pr, rc, _ = precision_recall_curve(yte, p); ax.plot(rc, pr, label=f"{n} (AP {average_precision_score(yte, p):.2f})")
ax.axhline(yte.mean(), color="gray", ls=":", label="no-skill (prevalence)")
ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title("Test precision-recall (decision windows)"); ax.legend(fontsize=8)
savefig(fig, "test_pr_curves")
""")

# =========================================================================== 16
md(r"""
## 16. Probability Calibration

The EV rule needs **probabilities**, not just a ranking. Class weighting distorts the raw scores, so a calibrator is fitted on the **out-of-fold validation scores** of the training recordings and then applied to the test scores. Compared: none, sigmoid (Platt), and isotonic.
""")
code(r"""
from sklearn.calibration import calibration_curve
calib_rows, calibrated_test = {}, {}
for n in fitted:
    for method in ["none", "sigmoid", "isotonic"]:
        cal = M.Calibrator(method).fit(best_oof[n], ytr)
        p = cal.transform(test_raw[n])
        calibrated_test[(n, method)] = p
        calib_rows[(n, method)] = {"test_brier": M.score_probs(yte, p)["brier"],
                                   "mean_pred": p.mean(), "test_prevalence": yte.mean()}
calib_tab = pd.DataFrame(calib_rows).T.round(4); display(calib_tab)
calib_tab.to_csv(ART / "calibration.csv")
cv_cal = pd.DataFrame({n: M.crossfit_calibration_brier(best_oof[n], ytr, folds) for n in fitted}).T
display(cv_cal.round(4).rename_axis("validation Brier (cross-fitted)"))
CAL_METHOD = cv_cal.loc[BEST].idxmin()
print(f"calibration method for {BEST} chosen on validation folds:", CAL_METHOD)
n_cols = 4
n_rows = int(np.ceil(len(fitted) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.6 * n_rows), squeeze=False)
for ax in axes.ravel()[len(fitted):]:
    ax.set_visible(False)
for ax, n in zip(axes.ravel(), fitted):
    for method in ["none", "sigmoid", "isotonic"]:
        fr, mp = calibration_curve(yte, calibrated_test[(n, method)], n_bins=8, strategy="quantile")
        ax.plot(mp, fr, "o-", ms=3, label=method)
    ax.plot([0, 1], [0, 1], "k:", lw=1); ax.set_title(n, fontsize=9); ax.set_xlabel("predicted p"); ax.set_ylabel("observed frequency")
    ax.legend(fontsize=7)
fig.suptitle("Reliability diagrams on the test recordings")
savefig(fig, "reliability_diagrams")
""")
md(r"""
**Choosing the calibration method.** The method is chosen by the **cross-fitted validation Brier score**: each validation fold is calibrated by a calibrator fitted on the other folds. The test set plays no part in the choice; its reliability diagrams and Brier scores above are shown for information only.
Sigmoid (Platt) has two parameters and is stable with few recordings. Isotonic regression is more flexible but needs more data. 'none' keeps the class-weighted scores, which are biased towards the positive class.
Reliability on held-out recordings is affected by how much prevalence and behaviour differ between flights, so some miscalibration is expected.
""")
code(r"""
final_cal = M.Calibrator(CAL_METHOD).fit(best_oof[BEST], ytr)
FINAL = M.FaultProbabilityModel(fitted[BEST], final_cal, FEATURES, RHO_TRAIN)
p_test = FINAL.predict_proba(Xte)
assert p_test.shape == (len(TE),) and np.isfinite(p_test).all() and ((p_test >= 0) & (p_test <= 1)).all()
p_val = final_cal.transform(best_oof[BEST])       # validation (out-of-fold) probabilities
joblib.dump(FINAL, ART / "fault_probability_model.joblib")
print("saved", ART / "fault_probability_model.joblib", "| model:", BEST, "| calibration:", CAL_METHOD,
      "| test Brier:", round(M.score_probs(yte, p_test)["brier"], 4))
checkpoint("calibration")
""")

# =========================================================================== 17
md(r"""
## 17. Deployment Prevalence Adjustment

Four different quantities must be kept apart:

| Quantity | Meaning | Value here |
|---|---|---|
| **Dataset fault prevalence** $\rho_{train}$ | share of ALFA training decision steps with an active fault | measured (cell below) |
| **Assumed operational fault prevalence** $\pi$ | share of decision steps in real operations with an active fault | **assumption**, varied |
| **Calibrated model probability** $p_{cal}$ | $P(\text{fault}\mid x)$ at ALFA's prevalence | model output |
| **Adjusted deployment probability** $p_{dep}$ | $P(\text{fault}\mid x)$ at prevalence $\pi$ | Bayes prior correction |

$$\text{odds}(p_{dep}) = \text{odds}(p_{cal})\cdot\frac{\pi/(1-\pi)}{\rho_{train}/(1-\rho_{train})}$$

**Assumption (label shift):** the telemetry seen during faults, and during normal flight, looks the same in ALFA and in operation; only how often faults occur differs. This is plausible for the same airframe and autopilot, and unverifiable for others.

ALFA's fault prevalence is artificially high: faults were deliberately injected into most test flights.
The real operational rate is **not known from ALFA**, so no single value (such as 1%) is claimed. Instead a per-mission fault probability $\rho_m$ is assumed, and a fault that occurs uniformly in time stays active until the flight ends, so on average $\pi = \rho_m/2$.
Scenarios cover several orders of magnitude.
""")
code(r"""
RHO_M_SCENARIOS = [0.1, 0.01, 0.001, 0.0001]          # assumed P(fault during a mission)
PI = {r: r / 2 for r in RHO_M_SCENARIOS}               # per-decision prevalence, assumption pi = rho_m / 2
print(f"dataset (training) prevalence rho_train = {RHO_TRAIN:.3f}")
demo_p = np.array([0.5, 0.9, 0.99])
display(pd.DataFrame({f"rho_m={r:g} (pi={PI[r]:g})": EV.prior_shift(demo_p, RHO_TRAIN, PI[r]) for r in RHO_M_SCENARIOS},
                     index=[f"p_cal={v}" for v in demo_p]).round(5))
fig, ax = plt.subplots(figsize=(6, 3.5))
pp = np.linspace(0.001, 0.999, 300)
for r in RHO_M_SCENARIOS:
    ax.plot(pp, EV.prior_shift(pp, RHO_TRAIN, PI[r]), label=f"rho_m={r:g}")
ax.set_xlabel("calibrated probability (ALFA prevalence)"); ax.set_ylabel("deployment probability"); ax.set_yscale("log")
ax.legend(fontsize=8); ax.set_title("Prior-shift adjustment")
savefig(fig, "prior_shift")
""")

# =========================================================================== 18
md(r"""
## 18. Expected Value Decision Engine

`alfa_ev.ev.expected_value_decision(probability, benefit_abort, cost_false_abort)` returns $\Delta EV = pB-(1-p)K$, the threshold $K/(B+K)$ and the action. It is unit-tested in `tests/test_smoke.py`.
""")
code(r"""
for p_, B_, K_ in [(0.9, 10, 1), (0.01, 10, 1), (1 / 11, 10, 1)]:
    print(f"p={p_:.4f}, B={B_}, K={K_} ->", EV.expected_value_decision(p_, B_, K_))

fig, ax = plt.subplots(figsize=(6, 3.5))
for bk in [1, 10, 100, 1000]:
    ax.plot(pp, EV.expected_value_decision(pp, bk, 1.0)["delta_ev"], label=f"B/K={bk}")
ax.axhline(0, color="k", lw=0.8); ax.set_yscale("symlog", linthresh=1); ax.set_xscale("log")
ax.set_xlabel("probability of active fault p"); ax.set_ylabel("Delta EV (units of K)"); ax.legend(fontsize=8)
ax.set_title("Delta EV = pB - (1-p)K; ABORT where > 0")
savefig(fig, "delta_ev_vs_p")

# Example: one test flight replayed with the engine
# ILLUSTRATIVE reference scenario (normalised units). rho_m = 0.1% is chosen so that rho_m * B < K:
# without any monitoring, flying the mission is worth more than never flying (always-abort < 0).
REF = {"B": 100.0, "K": 1.0, "rho_m": 0.001}
assert REF["rho_m"] * REF["B"] < (1 - REF["rho_m"]) * REF["K"]
ex_seq = TE[TE.fault_type == "engine"].sequence.unique()
ex_seq = ex_seq[0] if len(ex_seq) else TE.sequence.unique()[0]
m_ = (TE.sequence == ex_seq).to_numpy()
p_dep_ex = EV.prior_shift(p_test[m_], RHO_TRAIN, PI[REF["rho_m"]])
dec = EV.expected_value_decision(p_dep_ex, REF["B"], REF["K"])
fig, ax = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
ax[0].plot(TE.t_rel[m_], p_test[m_], label="calibrated p (ALFA prevalence)")
ax[0].plot(TE.t_rel[m_], p_dep_ex, label=f"deployment p (rho_m={REF['rho_m']})")
ax[0].axhline(dec["threshold"], color="r", ls="--", label=f"p* = K/(B+K) = {dec['threshold']:.3f}")
ax[0].set_yscale("log"); ax[0].legend(fontsize=7)
ax[1].plot(TE.t_rel[m_], dec["delta_ev"]); ax[1].axhline(0, color="k", lw=0.8); ax[1].set_ylabel("Delta EV")
on = TE.loc[m_, "t_rel"] - TE.loc[m_, "t_since_onset"]
for a_ in ax: a_.axvline(on.iloc[0], color="gray", ls=":", label="fault onset")
ax[1].set_xlabel("time in sequence [s]"); ax[0].set_title(f"Test flight {ex_seq} (illustrative B/K={REF['B']:g})", fontsize=9)
savefig(fig, "example_flight_decision")
""")

# =========================================================================== 19
md(r"""
## 19. Economic Evaluation

All money values are in **normalised units with K = 1**. The reference scenario **B/K = 100, $\rho_m$ = 0.1%** (one fault per thousand missions) is **illustrative only**: it is not a measured cost of any real UAV operator.
It was chosen so that $\rho_m B < K$, meaning that without any monitoring, flying is still worth more than never flying. Otherwise "Always ABORT", i.e. never flying, would win trivially.

**(a) Decision level.** Expected $\Delta EV$ per decision, using the test-window TPR/FPR at the EV threshold:
ML = $\pi\,TPR\,B-(1-\pi)\,FPR\,K$; Always ABORT = $\pi B-(1-\pi)K$; Always CONTINUE = 0; oracle = $\pi B$.

**(b) Flight / event level.** Each test flight is replayed, and the **first alarm aborts the flight**.
Consecutive alarm steps count as **one** false-alarm episode, so overlapping windows are not counted as independent events. The measured quantities are detection rate, detection delay and false-alarm episodes per hour of normal flight.
Expected $\Delta EV$ per mission $= \rho_m\,\overline{B\,g(d)\,\mathbb{1}_{det}} - (1-\rho_m)\,P_{FA}(T)\,K$, with $P_{FA}(T)=1-e^{-\lambda_{FA}T}$ and mission length $T$ = 1 h (assumption).
$g(d)$ is an optional linear decay of the benefit with detection delay, reaching 0 at $d_{max}$ = 10 s (assumption).
""")
code(r"""
REF_T_H, REF_DMAX = 1.0, 10.0

def thr_cal(B, K, rho_m):
    # threshold on calibrated p equivalent to p_dep > K/(B+K)
    return EV.calibrated_threshold_equivalent(B, K, RHO_TRAIN, PI[rho_m])

# (a) decision level, reference scenario, all models
rows = []
for n in fitted:
    p_n = M.Calibrator(CAL_METHOD).fit(best_oof[n], ytr).transform(test_raw[n])
    r_ = E.window_level_ev(yte, p_n, RHO_TRAIN, PI[REF["rho_m"]], REF["B"], REF["K"]); r_["model"] = n; rows.append(r_)
win_ref = pd.DataFrame(rows).set_index("model")
display(win_ref[["threshold", "tpr", "fpr", "ev_ml", "ev_always_abort", "ev_always_continue", "ev_oracle"]])

# (b) flight level for the selected model; persistence k chosen on VALIDATION flights.
# Validation replay uses out-of-fold probabilities of the training recordings (the calibrator was
# fitted on these same OOF scores, so validation calibration is slightly optimistic; test is unaffected).
from sklearn.base import clone
def flight_eval(frame, p_cal_, B, K, rho_m, k=1):
    sim = E.simulate_flights(frame, p_cal_, thr_cal(B, K, rho_m), persistence=k, step_s=F.DECISION_STEP_S)
    return sim, E.event_summary(sim)
TRv = X_all[~is_test].reset_index(drop=True)                     # all training rows incl. transition
p_val_all = np.full(len(TRv), np.nan)
keep_rows = ~TRv.transition.to_numpy()
p_val_all[keep_rows] = p_val
# transition rows of training flights get OOF predictions from the same folds' models for replay
if (~keep_rows).any():
    Xtv = TRv[MODEL_COLS].to_numpy(); gtv = TRv.recording_id.to_numpy()
    for tr_i, va_i in folds:
        recs_va = set(gtr[va_i]); recs_tr = set(gtr[tr_i])
        mdl = clone(best_models[BEST]).fit(Xtr[tr_i], ytr[tr_i])
        sel = (~keep_rows) & np.isin(gtv, list(recs_va))
        if sel.any():
            p_val_all[sel] = final_cal.transform(mdl.predict_proba(Xtv[sel])[:, 1])
assert np.isfinite(p_val_all).all()
k_rows = []
for k in [1, 2, 3, 4]:
    sim_v, s_v = flight_eval(TRv, p_val_all, REF["B"], REF["K"], REF["rho_m"], k)
    mv = E.mission_level_ev(sim_v, s_v["fa_per_hour"], REF["B"], REF["K"], REF["rho_m"], REF_T_H, REF_DMAX)
    k_rows.append({"k": k, "val_detection_rate": s_v["detection_rate"], "val_fa_per_hour": s_v["fa_per_hour"],
                   "val_median_delay_s": s_v["median_delay_s"], "val_mission_ev": mv["ev_ml"]})
k_tab = pd.DataFrame(k_rows).set_index("k"); display(k_tab.round(4))
K_PERSIST = int(k_tab.val_mission_ev.idxmax())
print("persistence chosen on validation flights: k =", K_PERSIST)
""")
code(r"""
sim_te, s_te = flight_eval(TE, p_test, REF["B"], REF["K"], REF["rho_m"], K_PERSIST)
display(sim_te[["sequence", "fault_type", "outcome", "delay_s", "first_alarm_t", "fa_episodes", "normal_hours", "post_fault_s"]].round(2))
display(pd.Series(s_te, dtype=object).to_frame("test flights (reference scenario)"))
sim_te.to_csv(ART / "test_flight_outcomes_reference.csv", index=False)

mission = {}
for label, lam in [("FA rate point estimate", s_te["fa_per_hour"]), ("FA rate 95% upper bound", s_te["fa_per_hour_ci"][1])]:
    for dmax in [None, REF_DMAX]:
        mission[(label, "no decay" if dmax is None else f"decay d_max={dmax:g}s")] = E.mission_level_ev(
            sim_te, lam, REF["B"], REF["K"], REF["rho_m"], REF_T_H, dmax)
mission_tab = pd.DataFrame(mission).T[["fa_per_hour", "p_false_abort_per_mission", "mean_benefit_given_fault",
                                        "ev_ml", "ev_always_abort", "ev_always_continue", "ev_oracle",
                                        "cost_false_aborts", "benefit_detected_faults", "benefit_forgone_missed_or_late"]]
display(mission_tab.astype(float).round(4))
mission_tab.to_csv(ART / "mission_level_reference.csv")

per_type = sim_te[sim_te.is_fault].groupby("fault_type").agg(flights=("outcome", "size"),
            detected=("outcome", lambda o: (o == "detected").sum()), median_delay_s=("delay_s", "median"))
emr = TE.groupby("sequence").emergency_traj.first()
sim_te["emergency_traj"] = sim_te.sequence.map(emr)
abl = sim_te[sim_te.is_fault].groupby("emergency_traj").agg(flights=("outcome", "size"),
            detected=("outcome", lambda o: (o == "detected").sum()), median_delay_s=("delay_s", "median"))
display(per_type); display(abl.rename_axis("emergency trajectory sequence"))
checkpoint("economic_evaluation")
""")
md(r"""
**Reading the tables.**

* At decision level, the ML policy is compared with the best simple policy. Always ABORT has value $\pi B-(1-\pi)K$, which is negative unless B/K exceeds about $1/\pi$. The relevant baseline is therefore usually Always CONTINUE (value 0).
* At mission level, the cost of false aborts depends on the **false-alarm episodes per hour**. ALFA contains only about one hour of normal flight in total, and the test set only a fraction of that. The **95% upper bound** row shows how much the conclusion depends on this statistical uncertainty.
* The emergency-trajectory ablation checks whether detection relies on the ground-truth-triggered emergency manoeuvre. If detection were similar with and without it, that would be reassuring. With so few flights, differences are only indicative.
""")

# =========================================================================== 20
md(r"""
## 20. Sensitivity Analysis

The analysis varies the benefit-to-cost ratio B/K (10⁰–10⁴), the operational fault prevalence $\rho_m$ (10⁻⁴–10⁻¹), the abort cost K (at fixed B), and the mission length.
For each combination the EV threshold changes, and with it the alarms, detections and false-alarm rate on the test flights.
""")
code(r"""
BK = np.logspace(0, 4, 17)
win_grid = E.window_level_grid(yte, p_test, RHO_TRAIN, [PI[r] for r in RHO_M_SCENARIOS], BK)
win_grid["rho_m"] = win_grid.deploy_prev * 2
win_grid.to_csv(ART / "sensitivity_window_level.csv", index=False)

mrows = []
for r in RHO_M_SCENARIOS:
    for bk in BK:
        sim_, s_ = flight_eval(TE, p_test, bk, 1.0, r, K_PERSIST)
        for T in [0.5, 1.0, 2.0]:
            for lam_lab, lam in [("point", s_["fa_per_hour"]), ("upper95", s_["fa_per_hour_ci"][1])]:
                mv = E.mission_level_ev(sim_, lam, bk, 1.0, r, T, REF_DMAX)
                mrows.append({**mv, "bk_ratio": bk, "fa_rate": lam_lab, "detection_rate": s_["detection_rate"],
                              "median_delay_s": s_["median_delay_s"]})
mis_grid = pd.DataFrame(mrows)
mis_grid["ml_advantage"] = mis_grid.ev_ml - np.maximum(mis_grid.ev_always_abort, 0)
mis_grid.to_csv(ART / "sensitivity_mission_level.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for r in RHO_M_SCENARIOS:
    w = win_grid[win_grid.rho_m.round(6) == r]
    axes[0].plot(w.bk_ratio, w.ml_advantage / (PI[r]), marker=".", label=f"rho_m={r:g}")
    m = mis_grid[(mis_grid.rho_m == r) & (mis_grid.mission_h == REF_T_H) & (mis_grid.fa_rate == "point")]
    axes[1].plot(m.bk_ratio, m.ml_advantage / r, marker=".", label=f"rho_m={r:g}")
for a_, t_ in zip(axes, ["Decision level: ML advantage / pi", "Mission level (T=1 h, d_max=10 s): ML advantage / rho_m"]):
    a_.set_xscale("log"); a_.axhline(0, color="k", lw=0.8); a_.set_xlabel("B / K"); a_.set_title(t_, fontsize=9)
    a_.set_ylabel("EV(ML) - EV(best of always-continue/abort), per unit fault"); a_.legend(fontsize=7)
    a_.set_yscale("symlog", linthresh=1)
savefig(fig, "sensitivity_advantage")

piv = (mis_grid[(mis_grid.mission_h == REF_T_H) & (mis_grid.fa_rate == "point")]
       .pivot_table(index="rho_m", columns="bk_ratio", values="ml_advantage"))
fig, ax = plt.subplots(figsize=(11, 3))
im = ax.imshow(np.sign(piv.to_numpy()), aspect="auto", cmap="RdYlGn", vmin=-1, vmax=1)
ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels([f"{c:.0f}" for c in piv.columns], fontsize=7, rotation=45)
ax.set_yticks(range(len(piv.index))); ax.set_yticklabels([f"{i:g}" for i in piv.index]); ax.set_xlabel("B/K"); ax.set_ylabel("rho_m")
ax.set_title("Mission level: does the ML policy beat the best simple policy? (green = yes, red = no, yellow = tie)", fontsize=9)
savefig(fig, "sensitivity_heatmap_mission")
""")
code(r"""
# Where does the ML policy beat the best simple policy? The beneficial region need NOT be
# "B/K above a break-even value": as B/K grows, the EV threshold K/(B+K) falls, the model alarms
# more often and false aborts accumulate over the ~7200 decisions of a 1-hour mission.
def bk_ranges(bk, ok):
    out, start, prev = [], None, None
    for b, o in zip(bk, ok):
        if o and start is None:
            start = b
        if not o and start is not None:
            out.append(f"{start:.3g}-{prev:.3g}"); start = None
        prev = b
    if start is not None:
        out.append(f"{start:.3g}-{prev:.3g}")
    return ", ".join(out) if out else "none"

be_rows = []
for r in RHO_M_SCENARIOS:
    for T in [0.5, 1.0, 2.0]:
        for lam_lab in ["point", "upper95"]:
            m = mis_grid[(mis_grid.rho_m == r) & (mis_grid.mission_h == T) & (mis_grid.fa_rate == lam_lab)].sort_values("bk_ratio")
            ok = (m.ml_advantage > 1e-12).to_numpy()
            be_rows.append({"rho_m": r, "mission_h": T, "fa_rate": lam_lab,
                            "B/K ranges where ML beats simple policies": bk_ranges(m.bk_ratio, ok),
                            "grid points positive": f"{ok.sum()}/{len(ok)}",
                            "max ML advantage per mission (K)": m.ml_advantage.max()})
be = pd.DataFrame(be_rows); display(be)
be.to_csv(ART / "beneficial_regions.csv", index=False)

w_ref = win_grid[np.isclose(win_grid.rho_m, REF["rho_m"])].sort_values("bk_ratio")
m_ref = mis_grid[(mis_grid.rho_m == REF["rho_m"]) & (mis_grid.mission_h == REF_T_H) & (mis_grid.fa_rate == "point")].sort_values("bk_ratio")
display(Markdown(
    f"At rho_m = {REF['rho_m']}, the ML policy beats the simple policies **per decision** for B/K in "
    f"[{bk_ranges(w_ref.bk_ratio, (w_ref.ml_advantage > 1e-12).to_numpy())}], but **per 1-hour mission** only for B/K in "
    f"[{bk_ranges(m_ref.bk_ratio, (m_ref.ml_advantage > 1e-12).to_numpy())}] at the point false-alarm rate. "
    "Each decision is optimal on its own, but a mission contains thousands of them. A threshold that is right for a single "
    "decision can cause at least one false abort in most missions. This is a measured property of the decision rule "
    "applied to this model on the test flights, and it holds under the stated assumptions."))

# Abort cost sensitivity: fixed B = 100 units, K varies (equivalent to B/K, shown in absolute units)
kr = []
for Kc in [0.1, 0.5, 1, 2, 5, 10, 50]:
    sim_, s_ = flight_eval(TE, p_test, 100.0, Kc, REF["rho_m"], K_PERSIST)
    mv = E.mission_level_ev(sim_, s_["fa_per_hour"], 100.0, Kc, REF["rho_m"], REF_T_H, REF_DMAX)
    kr.append({"K": Kc, "threshold p*": EV.decision_threshold(100.0, Kc), "detection_rate": s_["detection_rate"],
               "fa_per_hour": s_["fa_per_hour"], "ev_ml": mv["ev_ml"], "ev_always_abort": mv["ev_always_abort"]})
display(pd.DataFrame(kr).round(4))

# Does the model ranking change with the economics? (decision level, all models)
rank_rows = []
for n in fitted:
    p_n = M.Calibrator(CAL_METHOD).fit(best_oof[n], ytr).transform(test_raw[n])
    for r in RHO_M_SCENARIOS:
        for bk in [10, 100, 1000]:
            v = E.window_level_ev(yte, p_n, RHO_TRAIN, PI[r], bk, 1.0)
            rank_rows.append({"model": n, "rho_m": r, "B/K": bk, "ev_ml": v["ev_ml"]})
rank = pd.DataFrame(rank_rows).pivot_table(index=["rho_m", "B/K"], columns="model", values="ev_ml")
mods = list(fitted)
rank["best model by EV"] = [("tie: " + "/".join(m for m in mods if np.isclose(r[m], r[mods].max())))
                            if np.isclose(r[mods].astype(float), r[mods].max()).sum() > 1 else r[mods].astype(float).idxmax()
                            for _, r in rank.iterrows()]
display(rank)
rank.to_csv(ART / "model_ranking_by_ev.csv")
checkpoint("sensitivity")
""")

# =========================================================================== 21
md(r"""
## 21. Limitations and Discussion

**Measured from ALFA:** the detection performance (PR-AUC, Brier score, test detection rate and delays, false-alarm episodes per hour) and the leakage findings.
**Model-based estimates:** calibrated and prior-adjusted probabilities.
**External assumptions:** B, K, $\rho_m$, $\pi=\rho_m/2$, mission length, benefit decay $g(d)$, Poisson false alarms, label shift.
**Illustrative scenarios:** every value in normalised units, including the reference B/K = 100, $\rho_m$ = 0.1%.

1. **Few independent recordings.** 46 labelled sequences from 30 recordings on one airframe and five test days. The test set has about 10 recordings, so every test metric carries wide confidence intervals (shown where computed).
2. **Artificially injected faults.** The faults were switched on through modified firmware and are sudden. The results do not transfer to gradual degradation, to sensor faults, or to faults in other aircraft. Injection artefacts (throttle = 0, frozen servo PWM) were found and excluded. Residual artefacts cannot be ruled out entirely, for example the emergency trajectories triggered at the labelled onset.
3. **Prevalence.** ALFA's fault prevalence is set by the experimenters. The operational prevalence is unknown, so it is varied in the analysis; the prior correction assumes label shift.
4. **False-alarm evidence is thin.** Only about an hour of normal flight exists in all of ALFA, and much less in the test set. Even zero observed false alarms is compatible with several false alarms per hour (95% upper bound). In practice this dominates the mission-level economics.
5. **No crash, recovery or cost labels.** The safety pilot always recovered the aircraft, so the benefit of aborting (B) and its decay with delay cannot be estimated from ALFA. They must come from operators, insurers or the literature.
6. **The label lags the onset** by up to about 0.2–0.5 s (label publishing rate), so the measured detection delays are slightly optimistic or pessimistic by that amount.
7. **Missing airspeed** in most sequences removes a physically important engine-failure cue (loss of airspeed). Ground speed and acceleration partly replace it.

8. **Per-decision vs per-mission economics.** The rule $p>K/(B+K)$ is applied to each 0.5 s decision independently. Over a mission, false aborts accumulate. Section 20 shows that the region where the ML policy beats the simple policies is therefore a **band of B/K values**, not "everything above a break-even point". A persistence rule (k consecutive alarms, chosen on validation flights) reduces this effect but does not remove it.
9. **The test set is small** (15 sequences). It has no elevator fault, only two aileron faults, and all its emergency-trajectory sequences are engine faults. The emergency-trajectory ablation is therefore confounded with fault type.
10. **Pattern models discretise.** The frequent-pattern items are tertiles of a few features plus K-Means states, and the sequential patterns see only states. This makes the rules readable, but it discards detail that a model on the continuous features can use. The states are refitted per training fold, so the state numbers (C3, C7, ...) differ between folds and only have meaning inside one fitted model.

**Conclusion of the economic analysis.** The ML policy can only be **conditionally** beneficial, for the B/K bands listed in Section 20 under the assumed prevalence and mission length. When the false-alarm rate is set to its 95% upper bound, those bands shrink or disappear.
This is a **simulated expected value** under stated assumptions, not a measured profit.
""")

# =========================================================================== 22
md("## 22. Conclusion")
code(r"""
best_row = cmp.loc[BEST]
ref_m = mission_tab.loc[("FA rate point estimate", f"decay d_max={REF_DMAX:g}s")]
ref_m_hi = mission_tab.loc[("FA rate 95% upper bound", f"decay d_max={REF_DMAX:g}s")]
be_ref = be[(be.rho_m == REF["rho_m"]) & (be.mission_h == REF_T_H)].set_index("fa_rate")["B/K ranges where ML beats simple policies"]
ci = tuple(round(float(v), 3) for v in best_row["test_pr_auc_95ci"])
lines = [
    f"* Data: {grid.sequence.nunique()} labelled ALFA sequences from {grid.recording_id.nunique()} recordings "
    f"({'SMOKE SUBSET' if SMOKE else 'full processed dataset'}); {len(FEATURES)} causal features; window 3 s, decision every 0.5 s.",
    f"* Selected model: **{BEST}** (validation PR-AUC {summary.loc[BEST, 'pr_auc']:.3f}); test PR-AUC "
    f"{best_row['test_pr_auc']:.3f} (95% CI {ci}, bootstrap over test sequences), test ROC-AUC {best_row['test_roc_auc']:.3f}, "
    f"test Brier score after {CAL_METHOD} calibration {M.score_probs(yte, p_test)['brier']:.3f}.",
    f"* Test flights, illustrative reference scenario (B/K={REF['B']:g}, rho_m={REF['rho_m']}): "
    f"{s_te['n_detected']}/{s_te['n_fault_flights']} faults detected (95% CI {tuple(round(float(v), 2) for v in s_te['detection_rate_ci'])}), "
    f"median delay {s_te['median_delay_s']:.1f} s; {s_te['fa_episodes']} false-alarm episodes in {s_te['normal_hours']:.2f} h of normal flight "
    f"(95% CI {tuple(round(float(v), 2) for v in s_te['fa_per_hour_ci'])} per hour).",
    f"* Mission-level Delta EV per mission vs always-continue (T={REF_T_H} h, d_max={REF_DMAX:g} s): "
    f"{ref_m['ev_ml']:.4f} K at the point FA rate, {ref_m_hi['ev_ml']:.4f} K at the 95% upper FA rate "
    f"(always-abort: {ref_m['ev_always_abort']:.4f} K).",
    f"* B/K ranges (grid 1-10^4) where the ML policy beats the simple policies per mission at rho_m={REF['rho_m']}, "
    f"T={REF_T_H} h: {be_ref.get('point')} (point FA rate); {be_ref.get('upper95')} (95% upper FA rate).",
    "* These are simulated expected values in normalised units under stated assumptions; they are not measured savings.",
]
display(Markdown("\n".join(lines)))
RUN["t_total_s"] = round(time.time() - RUN["t_start"], 1)
RUN["peak_rss_mb"] = round(max(RUN["peak_rss_mb"], PROC.memory_info().rss / 1e6), 1)
results = {"env": env, "run": RUN, "selected_model": BEST, "calibration": CAL_METHOD, "persistence_k": K_PERSIST,
           "rho_train": RHO_TRAIN, "n_sequences": int(grid.sequence.nunique()), "n_recordings": int(grid.recording_id.nunique()),
           "train_recordings": sorted(train_recs), "test_recordings": sorted(test_recs),
           "excluded_signals": excluded, "n_features": len(FEATURES), "seq_lags": SEQ_LAGS,
           "test_metrics": {k: (float(v) if not isinstance(v, tuple) else list(map(float, v))) for k, v in best_row.items()},
           "test_event_summary_reference": {k: (list(map(float, v)) if isinstance(v, tuple) else float(v)) for k, v in s_te.items()},
           "reference_scenario": {**REF, "mission_h": REF_T_H, "d_max_s": REF_DMAX, "illustrative": True}}
(ART / "results.json").write_text(json.dumps(results, indent=1, default=str))
print(json.dumps(RUN, indent=1))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
out = Path(__file__).with_name("ALFA_Expected_Value_Abort_Decision.ipynb")
nbf.write(nb, out)
print("wrote", out, "with", len(cells), "cells")
