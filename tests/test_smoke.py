"""Smoke tests for the ALFA expected-value abort-decision pipeline.

Data tests use the REAL ALFA files (Dataset/processed/processed or $ALFA_DATA_ROOT) and
are skipped with an explicit reason if the dataset is absent - no data is fabricated.
Small hand-written arrays are used only to test pure arithmetic (EV formula, episode
counting); they are never presented as ALFA data.

Run:  pytest -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alfa_ev import data as D  # noqa: E402
from alfa_ev import ev as EV  # noqa: E402
from alfa_ev import evaluation as E  # noqa: E402
from alfa_ev import features as F  # noqa: E402
from alfa_ev import leakage as L  # noqa: E402
from alfa_ev import modeling as M  # noqa: E402
from alfa_ev import neural as NN  # noqa: E402
from alfa_ev import patterns as P  # noqa: E402

ROOT = D.default_data_root()
needs_data = pytest.mark.skipif(not ROOT.is_dir(), reason=f"ALFA dataset not found at {ROOT}")

ENGINE_SEQ = "carbonZ_2018-07-18-16-22-01_engine_failure_with_emr_traj"   # paper Table: 116.6 s pre-failure
NORMAL_SEQ = "carbonZ_2018-07-18-16-37-39_1_no_failure"
RUDDER_SEQ = "carbonZ_2018-09-11-15-06-34_1_rudder_right_failure"


@pytest.fixture(scope="module")
def seqs():
    return D.discover_sequences(ROOT)


@pytest.fixture(scope="module")
def by_name(seqs):
    return {s.name: s for s in seqs}


@pytest.fixture(scope="module")
def small_grid(by_name):
    """Real grids of three sequences from three different recordings."""
    return pd.concat([D.load_sequence(by_name[n]) for n in (ENGINE_SEQ, NORMAL_SEQ, RUDDER_SEQ)],
                     ignore_index=True)


# ------------------------------------------------------------------ data loader
@needs_data
def test_discovery_counts(seqs):
    assert len(seqs) == 47
    assert len({s.recording_id for s in seqs}) == 31
    assert sum(s.is_fault for s in seqs) == 36
    assert sum(s.fault_type == "no_fault" for s in seqs) == 10
    assert sum(not s.has_ground_truth for s in seqs) == 1
    assert sum(s.fault_type == "engine" for s in seqs) == 23


@needs_data
def test_parse_name():
    m = D.parse_sequence_name("carbonZ_2018-09-11-15-06-34_2_rudder_right_failure")
    assert m["recording_id"] == "2018-09-11-15-06-34" and m["part"] == 2 and m["fault_type"] == "rudder"
    m = D.parse_sequence_name(ENGINE_SEQ)
    assert m["emergency_traj"] and m["fault_type"] == "engine" and m["part"] == 1


@needs_data
def test_loader_grid_is_regular_and_single_flight(small_grid):
    for _, s in small_grid.groupby("sequence"):
        dt = np.diff(s["t"].to_numpy())
        assert np.allclose(dt, 0.1, atol=1e-6)
        assert s["recording_id"].nunique() == 1
    assert small_grid["sequence"].nunique() == 3


@needs_data
def test_synchronisation_is_causal(by_name):
    """Every non-NaN grid value equals the latest raw observation with timestamp <= t."""
    seq = by_name[ENGINE_SEQ]
    g = D.build_grid(seq)
    raw = D.load_topic(seq, "mavros-nav_info-roll", ["field.measured"])
    idx = np.searchsorted(raw["t"].to_numpy(), g["t"].to_numpy(), side="right") - 1
    ok = (idx >= 0) & g["roll_meas"].notna().to_numpy()
    expected = raw["field.measured"].to_numpy()[idx[ok]]
    assert np.allclose(g["roll_meas"].to_numpy()[ok], expected)
    assert np.all(raw["t"].to_numpy()[idx[ok]] <= g["t"].to_numpy()[ok] + 1e-9)


@needs_data
def test_missing_topic_is_nan_not_fabricated(by_name):
    seq = by_name[NORMAL_SEQ]
    g = D.build_grid(seq, signals={"roll_meas": ("mavros-nav_info-roll", "field.measured"),
                                   "absent": ("this-topic-does-not-exist", "field.x")})
    assert g["absent"].isna().all()


# ------------------------------------------------------------------ labels
@needs_data
def test_fault_onset_matches_paper_and_labels(by_name):
    seq = by_name[ENGINE_SEQ]
    onset, codes = D.fault_onset(seq)
    g = D.load_sequence(seq)
    pre = onset - g["t"].iloc[0]
    assert abs(pre - 116.6) < 0.5          # ALFA paper / website: 116.6 s pre-failure
    assert codes == {"engines": 1}
    assert (g.loc[g["t"] < onset, "fault_active"] == 0).all()
    assert (g.loc[g["t"] >= onset, "fault_active"] == 1).all()


@needs_data
def test_normal_sequence_has_no_positive_label(by_name):
    g = D.load_sequence(by_name[NORMAL_SEQ])
    assert g["fault_active"].sum() == 0 and g["onset_t"].isna().all()


@needs_data
def test_rudder_code(by_name):
    _, codes = D.fault_onset(by_name[RUDDER_SEQ])
    assert codes == {"rudder": 3}            # paper: rudder 3 = stuck fully right


# ------------------------------------------------------------------ features
@needs_data
def test_feature_engineering_valid(small_grid):
    X, names = F.build_features(small_grid)
    assert len(names) > 50 and len(X) > 0
    vals = X[names].to_numpy()
    assert not np.isinf(vals).any()
    assert X[names].isna().mean().max() < 0.2
    steps = X.groupby("sequence")["t_rel"].diff().dropna()
    assert np.allclose(steps, F.DECISION_STEP_S, atol=1e-6)
    assert (X["t_rel"] >= F.WARMUP_S - 1e-9).all()


@needs_data
def test_features_are_causal(small_grid):
    s = small_grid[small_grid["sequence"] == ENGINE_SEQ]
    cut = s["t"].iloc[len(s) // 2]
    full, names = F.build_features(s)
    trunc, _ = F.build_features(s[s["t"] <= cut])
    a = full.loc[full["t"] <= cut, names].to_numpy()
    b = trunc[names].to_numpy()
    assert a.shape == b.shape
    assert np.allclose(a, b, equal_nan=True)


@needs_data
def test_excluded_signals_not_in_features(small_grid):
    _, names = F.build_features(small_grid)
    bases = {n.split("__")[0] for n in names}
    assert bases <= set(F.MODEL_BASE_SIGNALS)
    for leaky in ["throttle", "rcout_ch1", "rcout_ch2", "rcout_ch3", "rcout_ch4",
                  "airspeed_meas", "aspd_error", "batt_voltage", "batt_current"]:
        assert leaky not in bases


@needs_data
def test_leakage_audit_flags_throttle(seqs):
    eng = [s for s in seqs if s.fault_type == "engine"][:4]
    nf = [s for s in seqs if s.fault_type == "no_fault"][:2]
    g = pd.concat([D.load_sequence(s) for s in eng + nf], ignore_index=True)
    a = L.decide(L.audit_signals(g)).set_index("signal")
    assert a.loc["throttle", "decision"] == "exclude"
    assert a.loc["batt_voltage", "decision"] == "exclude"
    assert a.loc["roll_meas", "decision"] == "keep"


# ------------------------------------------------------------------ splitting
@needs_data
def test_recording_level_split(seqs):
    st = D.sequences_table(seqs)
    tr, te = M.recording_split(st)
    assert tr and te and not (tr & te)
    labelled = set(st.loc[st.has_ground_truth, "recording_id"])
    assert tr | te == labelled
    seq_te = st[st.recording_id.isin(te)]
    assert (seq_te.fault_type.map(M.coarse_type).value_counts() >= 2).all()
    assert M.recording_split(st) == (tr, te)            # deterministic


@needs_data
def test_grouped_folds_disjoint(small_grid):
    X, _ = F.build_features(small_grid)
    y, g = X["fault_active"].to_numpy(), X["recording_id"].to_numpy()
    for tr, va in M.grouped_folds(y, g, n_splits=3):
        assert set(g[tr]).isdisjoint(g[va])


# ------------------------------------------------------------------ models
@needs_data
def test_model_outputs_are_probabilities(small_grid):
    X, names = F.build_features(small_grid)
    X, lags = P.add_lag_blocks(X, names, 3)
    cols = names + lags
    X = X[~X["transition"]]
    tr = X[X["sequence"] != RUDDER_SEQ]
    te = X[X["sequence"] == RUDDER_SEQ]
    models = M.make_models(small=True, n_jobs=1, n_features=len(names), n_lags=3, feature_names=names)
    assert set(models) == {"LogisticRegression", "KNN", "ANN_MLP", "GRU", "KMeansClusterRate", "FPGrowthRules",
                           "GSPSequenceRules"}
    for name, mdl in models.items():
        mdl.fit(tr[cols].to_numpy(), tr["fault_active"].to_numpy())
        p = mdl.predict_proba(te[cols].to_numpy())
        assert p.shape == (len(te), 2), name
        assert np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(1), 1), name
        for method in ["sigmoid", "isotonic", "none"]:
            q = M.Calibrator(method).fit(mdl.predict_proba(tr[cols].to_numpy())[:, 1],
                                         tr["fault_active"].to_numpy()).transform(p[:, 1])
            assert q.shape == (len(te),) and np.all((q >= 0) & (q <= 1))
    Z = models["LogisticRegression"][:-1].transform(te[cols].to_numpy())
    assert Z.shape[1] == len(names) and np.isfinite(Z).all()


@needs_data
def test_lag_blocks_are_causal(small_grid):
    X, names = F.build_features(small_grid)
    X2, lags = P.add_lag_blocks(X, names[:5], 2)
    for _, s in X2.groupby("sequence"):
        a = s[names[:5]].to_numpy()
        assert np.allclose(s[[P.lag_name(n, 1) for n in names[:5]]].to_numpy()[1:], a[:-1], equal_nan=True)
        assert np.isnan(s[[P.lag_name(n, 2) for n in names[:5]]].to_numpy()[:2]).all()


@needs_data
def test_apriori_and_fpgrowth_find_the_same_itemsets(small_grid):
    X, names = F.build_features(small_grid)
    X = X[~X["transition"]]
    clf = P.FrequentPatternClassifier(n_clusters=4, top_k=8, feature_names=names)
    clf.fit(X[names].to_numpy(), X["fault_active"].to_numpy())
    T = clf.transactions(X[names].to_numpy())[X["fault_active"].to_numpy() == 1]
    a = P.mine_frequent_itemsets(T, 0.1, 3, "apriori")
    b = P.mine_frequent_itemsets(T, 0.1, 3, "fpgrowth")
    da, db = dict(zip(a.itemsets, a.support)), dict(zip(b.itemsets, b.support))
    assert da.keys() == db.keys() and all(abs(da[k] - db[k]) < 1e-12 for k in da)


def test_gru_gradient_matches_finite_differences():
    # pure arithmetic on random arrays (not ALFA data)
    rng = np.random.default_rng(0)
    Pm = NN.init_params(5, 4, rng)
    for k in Pm:
        Pm[k] = Pm[k] + rng.normal(0, 0.3, Pm[k].shape)
    X = rng.normal(size=(7, 3, 5))
    y = (rng.random(7) > 0.5).astype(float)
    sw = rng.random(7) + 0.5
    _, G = NN.loss_and_grad(Pm, X, y, sw, 0.01)
    for k in Pm:
        for idx in np.ndindex(Pm[k].shape):
            old = Pm[k][idx]
            Pm[k][idx] = old + 1e-6
            lp, _ = NN.loss_and_grad(Pm, X, y, sw, 0.01)
            Pm[k][idx] = old - 1e-6
            lm, _ = NN.loss_and_grad(Pm, X, y, sw, 0.01)
            Pm[k][idx] = old
            assert abs((lp - lm) / 2e-6 - G[k][idx]) < 1e-7, (k, idx)


def test_gsp_on_hand_written_sequences():
    # pure algorithm test on hand-written integer sequences (not ALFA data); -1 = missing step
    S = np.array([[1, 2, 3], [1, 3, 2], [2, 1, 3], [-1, 1, 3]])
    assert P.contains_subsequence(S, (1, 3)).tolist() == [True, True, True, True]
    assert P.contains_subsequence(S, (2, 3)).tolist() == [True, False, True, False]
    freq = P.gsp(S, min_support=0.75, max_len=3)
    assert freq[(1,)] == 4 and freq[(3,)] == 4 and freq[(1, 3)] == 4 and freq[(2,)] == 3
    assert (2, 3) not in freq and (3, 1) not in freq
    # brute force: every frequent pattern's count equals a direct count
    for pat, c in freq.items():
        assert c == int(P.contains_subsequence(S, pat).sum())


# ------------------------------------------------------------------ expected value (pure maths)
def test_ev_case1_high_probability_aborts():
    r = EV.expected_value_decision(0.9, 10, 1)
    assert r["action"] == "ABORT"
    assert r["delta_ev"] == pytest.approx(0.9 * 10 - 0.1 * 1)


def test_ev_case2_low_probability_continues():
    r = EV.expected_value_decision(0.01, 10, 1)
    assert r["action"] == "CONTINUE"
    assert r["delta_ev"] == pytest.approx(0.01 * 10 - 0.99 * 1)


def test_ev_case3_break_even():
    B, K = 10.0, 1.0
    p = K / (B + K)
    r = EV.expected_value_decision(p, B, K)
    assert r["delta_ev"] == pytest.approx(0.0, abs=1e-12)
    assert r["threshold"] == pytest.approx(p)
    assert r["action"] == "CONTINUE"                     # tie -> no expected advantage in aborting


def test_decision_threshold_and_vectorised():
    assert EV.decision_threshold(99, 1) == pytest.approx(0.01)
    p = np.array([0.0, 0.005, 0.02, 1.0])
    r = EV.expected_value_decision(p, 99, 1)
    assert list(r["action"]) == ["CONTINUE", "CONTINUE", "ABORT", "ABORT"]
    assert np.allclose(r["delta_ev"], p * 99 - (1 - p))
    # decision agrees with the threshold rule p > K/(B+K)
    assert np.array_equal(r["action"] == "ABORT", p > r["threshold"])


def test_ev_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        EV.expected_value_decision(1.2, 10, 1)
    with pytest.raises(ValueError):
        EV.expected_value_decision(np.nan, 10, 1)
    with pytest.raises(ValueError):
        EV.decision_threshold(-1, 1)


def test_prior_shift_properties():
    p = np.linspace(0.01, 0.99, 50)
    assert np.allclose(EV.prior_shift(p, 0.2, 0.2), p)
    q = EV.prior_shift(p, 0.2, 0.01)
    assert np.all(q < p) and np.all(np.diff(q) > 0)
    back = EV.prior_shift(q, 0.01, 0.2)
    assert np.allclose(back, p)
    # equivalence used for plotting: threshold on calibrated p
    t_cal = EV.calibrated_threshold_equivalent(99, 1, 0.2, 0.01)
    assert EV.prior_shift(t_cal, 0.2, 0.01) == pytest.approx(EV.decision_threshold(99, 1))


# ------------------------------------------------------------------ evaluation (pure maths)
def test_alarm_episodes_counts_runs_not_windows():
    assert E.alarm_episodes(np.array([0, 1, 1, 1, 0, 0, 1, 0, 1, 1], bool)) == 3
    assert E.alarm_episodes(np.zeros(5, bool)) == 0


def test_window_level_ev_matches_formula():
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.1, 0.95, 0.05, 0.01])
    r = E.window_level_ev(y, p, train_prev=0.3, deploy_prev=0.3, B=10, K=1)
    thr = 1 / 11
    tpr = np.mean(p[y == 1] > thr)
    fpr = np.mean(p[y == 0] > thr)
    assert r["ev_ml"] == pytest.approx(0.3 * tpr * 10 - 0.7 * fpr * 1)
    assert r["ev_always_abort"] == pytest.approx(0.3 * 10 - 0.7)


def test_poisson_upper_bound_rule_of_three():
    _, lo, hi = E.poisson_rate_ci(0, 1.0)
    assert lo == 0 and hi == pytest.approx(3.689, abs=0.01)   # exact 95% upper bound for 0 events


@needs_data
def test_flight_simulation_on_real_sequence(small_grid):
    X, _ = F.build_features(small_grid)
    p = np.zeros(len(X))
    p[(X["sequence"] == ENGINE_SEQ).to_numpy() & (X["t_since_onset"] >= 2).to_numpy()] = 0.99
    sim = E.simulate_flights(X, p, thr=0.5).set_index("sequence")
    assert sim.loc[ENGINE_SEQ, "outcome"] == "detected"
    assert 2.0 <= sim.loc[ENGINE_SEQ, "delay_s"] <= 2.5
    assert sim.loc[NORMAL_SEQ, "outcome"] == "no_alarm"
    assert sim.loc[RUDDER_SEQ, "outcome"] == "missed"
