# ALFA UAV Expected-Value Abort Decision System

A Data Mining decision support system for autonomous fixed-wing UAVs, built on the
**ALFA dataset** (Keipour, Mousaei & Scherer, *IJRR* 2021, https://theairlab.org/alfa-dataset/).

Every 0.5 s the system estimates the probability **p** that a fault is active, using only past
and current telemetry. It then recommends **CONTINUE** or **ABORT** using the lecturer's
Expected Value framework:

```
Delta EV = p*B - (1 - p)*K          ABORT if Delta EV > 0   <=>   p > K / (B + K)
```

- **B** is the expected loss avoided by aborting when a fault is real.
- **K** is the cost of aborting when there is no fault.

This is **in-flight fault detection with an abort decision**, not predictive maintenance:
ALFA faults are injected suddenly by firmware, with no degradation beforehand.

## Project layout

| Path | Content |
|---|---|
| `ALFA_Expected_Value_Abort_Decision.ipynb` | Main notebook (22 sections), executed on the full dataset |
| `alfa_ev/data.py` | Sequence discovery, topic loading, causal 10 Hz synchronisation, fault-onset labels |
| `alfa_ev/features.py` | Causal trailing-window features (3 s window, 0.5 s decisions) |
| `alfa_ev/leakage.py` | Measured audit of injection artefacts and unusable signals |
| `alfa_ev/modeling.py` | Recording-level split, models, grouped CV, tuning, calibration |
| `alfa_ev/neural.py` | NumPy GRU classifier (BPTT, Adam); used because PyTorch is blocked by Application Control |
| `alfa_ev/patterns.py` | K-Means flight states, FP-Growth/Apriori frequent-pattern rules, GSP sequential-pattern rules |
| `alfa_ev/ev.py` | `expected_value_decision`, decision threshold, deployment prior adjustment |
| `alfa_ev/evaluation.py` | Decision-level and flight/event-level economic evaluation |
| `build_notebook.py` | Generates the notebook from its cell definitions |
| `run_notebook.py` | Executes the notebook in a fresh kernel (`--smoke` for the subset run) |
| `tests/test_smoke.py` | pytest suite (real ALFA data + EV maths) |
| `artifacts/` | Full-run outputs: model, CSV results, figures, `results.json` |
| `artifacts_smoke/` | Smoke-run outputs (small real-data subset) |
| `EXECUTION_REPORT.md` | What was run, which tests passed, results and limitations |
| `research_proposal.md` | Research design behind this implementation |

## 1. Install

Python 3.10 or newer (verified with 3.14.7):

```bash
python -m pip install -r requirements.txt
```

The notebook runs on the `python3` Jupyter kernel of the same interpreter
(`python -m ipykernel install --user` if it is missing).

## 2. Where to put the ALFA dataset

Download `processed.zip` from https://theairlab.org/alfa-dataset/ and extract it so the
sequence folders sit here:

```
Dataset/processed/processed/carbonZ_2018-07-18-12-10-11_no_ground_truth/...
Dataset/processed/processed/carbonZ_2018-07-18-15-53-31_1_engine_failure/...
...  (47 folders)
```

You can also point the environment variable `ALFA_DATA_ROOT` at the folder that holds the
`carbonZ_*` sequence folders. Only the processed CSV files are read. The raw, telemetry
and dataflash archives are not needed: they contain no fault ground truth.

## 3. Run the notebook

```bash
python build_notebook.py          # (re)generate the .ipynb from build_notebook.py
python run_notebook.py --smoke    # quick check on a small subset of real recordings (~1.5 min)
python run_notebook.py            # full dataset, fresh kernel, saves outputs into the .ipynb
```

You can also open `ALFA_Expected_Value_Abort_Decision.ipynb` in Jupyter or VS Code and use
*Run All*. Setting `ALFA_SMOKE=1` in the environment selects the smoke subset.

## 4. Run the tests

```bash
pytest -q
```

The tests read the real dataset and are skipped, with an explicit reason, if it is missing.

## 5. Reproducibility

- Fixed seed 42 for the recording split, CV folds and models.
- The split is by **original recording**: sequences cut from the same flight stay together.
- All features are trailing-window. A test checks that truncating the future leaves
  every feature value unchanged.
- Loaded grids are cached in `artifacts*/cache/grid.pkl`. Delete the cache to rebuild
  it from the CSV files.
- Outputs: `artifacts/results.json` (main numbers, split, timings, peak memory),
  `artifacts/*.csv` (tables) and `artifacts/figures/*.png`.

## Important caveats

- B and K are **not known**: ALFA contains no costs or crash outcomes. All economic results
  use normalised units (K = 1), and the reference scenario B/K = 100 with a 1% per-mission
  fault probability is **illustrative**. The notebook reports break-even conditions rather
  than claiming a profit.
- ALFA's fault prevalence is set by the experiment design. The operational prevalence is a
  configurable assumption, and probabilities are adjusted to it with a Bayes prior shift.
- Throttle, servo outputs (`rc-out`), battery and airspeed are excluded after a measured
  audit. See `artifacts/leakage_audit.csv`.
- On the development machine, Windows Application Control blocked `pyarrow` DLLs, so the
  cache uses pandas pickle instead of parquet.
