# Research Exploration: An Economic Decision Support System Built on Data Mining and the ALFA Dataset

**Status:** research exploration and proposal. No modelling code has been written yet.
**Prepared:** 2026-12-03

### Evidence labels used in this document

| Label | Meaning |
|---|---|
| **[D]** | Verified directly from the local dataset files (`Dataset/processed/processed/*`) with scripts during this exploration |
| **[P]** | Stated in the ALFA paper (Keipour, Mousaei & Scherer, IJRR 2021) or on the official dataset page |
| **[L]** | Taken from other literature (see References) |
| **[A]** | An assumption that must be stated and tested in the sensitivity analysis |
| **[M]** | Proposed methodology (a design choice, not a fact) |

---

## 0. Executive summary: answers to the five questions

1. **Which business problem can ALFA genuinely support?**
   The **in-flight response to a sudden actuator or engine fault**: should an autonomous fixed-wing UAV abort its mission and recover now, or continue? ALFA cannot support predictive maintenance. All of its faults are *sudden*, injected by software through modified autopilot parameters, with no degradation beforehand **[P]**. Nothing in the data happens "before" a failure that a model could learn.

2. **What decision does the software support?**
   At every decision step during a flight, the software chooses between **CONTINUE the mission** and **ABORT** (return to base or land at the nearest safe point). It recommends ABORT only when the expected value of aborting exceeds the expected value of continuing.

3. **How is the decision evaluated with Expected Value?**
   EV = Σ p(oᵢ)·v(oᵢ) is applied to the four outcomes (TP, FP, FN, TN) of the abort decision. The comparison reduces to exactly the targeting form in the lecture notes:

   ΔEV(x) = p(x)·B + [1 − p(x)]·(−K)

   - **B** is the net benefit of aborting when a fault is real.
   - **K** is the cost of a false abort.
   - Abort when ΔEV > 0.

   The probability **p(x)** comes from the data. **B** and **K** come from outside sources such as operator figures, prices and literature.

4. **Which Data Mining approach estimates the probabilities?**
   - **Main model:** a calibrated supervised classifier (logistic regression compared against gradient boosting / random forest) on sliding windows of telemetry. The features are mainly the residuals between commanded and measured attitude and trajectory.
   - **Comparison model:** an unsupervised Isolation Forest trained on normal flight only.
   - **Validation:** split by flight recording, never by row.

5. **How do we show the tool is economically worthwhile?**
   Replay each held-out test flight through the decision policy and record what happens: a false abort, a detection with its delay, or a missed fault. Combine those rates with externally sourced costs and real-world fault rates. Then compare the expected value per mission against operationally meaningful baselines:
   - never abort (no monitoring),
   - a fixed rule threshold,
   - the same model with the default 0.5 threshold,
   - a perfect-information oracle.

   A sensitivity analysis then shows **under which cost conditions** the tool is worthwhile. All economic results are *simulated*, not observed savings.

---

## 1. The lecturer's framework (from `expected-value.pdf`)

The document (Khodra, based on Provost & Fawcett, *Data Science for Business*) sets out these principles, which this proposal keeps without change:

- **Accuracy is unsuitable for imbalanced classification.** Two models with the same 80% accuracy can make completely different errors (one false positives, the other false negatives).
- **Unequal costs and benefits.** FP and FN have different consequences and must be counted separately.
- **The Expected Value framework splits the problem into three parts:**
  1. the structure of the problem;
  2. the elements that can be extracted from the data (the probabilities);
  3. the elements that must come from other sources (values from business or expert knowledge).
- **The general formula** is EV = Σᵢ p(oᵢ)·v(oᵢ). Its classifier form is *Expected benefit = p_R(x)·V_R + [1 − p_R(x)]·V_NR*, and the action is worth taking when EV > 0.
- **"Bentuknya ga harus klasifikasi"** (the model need not be a classifier). Any Data Mining technique that produces the needed probabilities is acceptable.

In this proposal:

| Lecture note | This project |
|---|---|
| "target a customer" | "abort the mission" |
| p_R(x) | p(fault ∣ telemetry window x) |
| V_R | B (benefit of aborting when the fault is real) |
| V_NR | −K (cost of aborting a healthy flight) |

---

## 2. The ALFA dataset: verified characteristics

**Sources:**
- Local copy in `Dataset/`, version v1.0.0 (25 April 2019) **[D]**
- Keipour, Mousaei & Scherer (2021), IJRR 40(2–3):515–520 **[P]**
- https://theairlab.org/alfa-dataset/ **[P]**

### 2.1 Platform and how the faults were created

- **Aircraft:** a modified Carbon Z T-28 fixed-wing model plane with a 2 m wingspan and a single electric engine **[P]**.
- **Equipment:** a Pixhawk autopilot running a modified ArduPlane v3.9.0beta1, a pitot tube, GPS, and an Nvidia Jetson TX2 onboard computer running ROS Kinetic **[P]**.
- **Fault creation:** four custom firmware parameters (`DisableEngine`, `DisableElevator`, `DisableRudder`, `DisableAileron`) were set from the ground control station during autonomous flight to *simulate* the failures **[P]**.
- **Safety pilot:** a safety pilot could take over at any time, which restored all actuators **[P]**. Failures with a potential for complete loss, such as the elevator stuck fully down, were deliberately left out **[P]**.
- **Collection:** one airframe, one airfield near Pittsburgh, and five test days (2018-07-18, 07-30, 09-11, 10-05, 10-18) **[D]**.

### 2.2 The answers to the ten required questions

| # | Question | Finding |
|---|---|---|
| 1 | Number of flight sequences | **47** processed sequences **[D][P]**. They were cut from only **31 distinct source recordings** **[D]**: suffixes `_1`, `_2`, `_3` mark several sequences taken from the same flight. Raw bags, telemetry logs and dataflash logs also exist, but they carry **no fault ground truth** **[P]**. |
| 2 | Failure scenarios | Paper Table 1 **[P]**: engine full power loss 23; rudder stuck left 1; rudder stuck right 2; elevator stuck at zero 2; left aileron 3; right aileron 4; both ailerons 1; rudder and aileron 1; no fault 10. The folders agree **[D]**: 23 engine, 13 control-surface folders (one contains both a left and a right aileron event), 10 `no_failure`, and 1 `no_ground_truth`. **Inconsistency:** the abstract claims "24" control-surface scenarios, but the paper's own table sums to 14. Use the table. |
| 3 | Features | 33 CSV topics per sequence **[D]**: GPS (global, local, raw fix, velocity), IMU (orientation, raw acceleration and gyro, magnetometer, pressure, temperature), local position and velocity, `nav_info` (**commanded vs. measured** roll, pitch, yaw, airspeed and velocity, plus altitude, airspeed and cross-track errors), RC in and out, setpoints, wind estimate, autopilot state, and diagnostics. MATLAB `.mat` and ROS `.bag` copies are included. |
| 4 | Sampling and timestamps | Every row has a nanosecond Unix timestamp (`%time`) **[D]**. Rates differ by topic and are **asynchronous** **[D]**: `nav_info` about 19–20 Hz (paper: 20–25 Hz **[P]**); `mavctrl` and `setpoint_raw` 50 Hz; raw IMU, magnetometer and pressure 10 Hz; position and velocity about 4.2 Hz; GPS 5 Hz; RC out about 3 Hz; `imu/data` about 2.6 Hz; `mavlink-from` about 200 Hz. Topics must be **resampled onto a common time grid**. |
| 5 | Ground-truth labels | Topics `failure_status/{engines, aileron, rudder, elevator}` **[P][D]**. The codes are **[P]**: engine true = failed; aileron 1 = right, 2 = left, 3 = both; rudder 1 = zero, 2 = full left, 3 = full right; elevator 1 = zero, 2 = full down. These topics are published at about 2–5 Hz, so the first label can lag the true fault onset by up to 0.2 s **[P]**. |
| 6 | How normal and failure periods appear | A label topic **appears only once the fault starts** **[P][D]**; no "0" rows exist **[D]**. Normal time is therefore *everything before the first `failure_status` timestamp*, plus the whole of each `no_failure` flight. |
| 7 | Before, during and after failure? | **Before and after the onset, yes.** Pre-failure flight lasts 49–152 s (median 101 s), 3,373 s in total **[D]**. Post-failure flight lasts **7.7–128 s (median 16 s)**, about 769 s in total **[D]**. There are no data after the safety pilot recovers the aircraft, and **no outcome data** (crash or no crash, damage, cost). |
| 8 | Which tasks are supported? | **Fault detection (online), anomaly detection and fault isolation** are supported. These are the uses the authors intended (FDI and AD) **[P]**. **Early prediction (before onset) is NOT supported**: the faults are abrupt, software-triggered events with no physical cause, so pre-onset data carry no information about the coming fault **[P]**. The authors list "gradual errors" as missing from the dataset **[P]**. |
| 9 | Limits for economic analysis | ALFA contains **no** costs, mission values, repair records, crash outcomes, real-world failure rates or fleet-scale exposure. **Every monetary value and every base rate must come from outside the dataset.** |
| 10 | Are there enough independent sequences? | **Barely, and only at flight level.** There are 36 fault sequences and 10 labelled normal sequences from 31 recordings, one aircraft and 5 days. Summed over sequences, normal flight is about 69 min, close to the paper's 66 min **[D][P]**. That is enough for a modest binary detection study with grouped cross-validation. It is not enough for per-fault-type statistics: 5 of the 8 fault types have only 1–2 cases. |

### 2.3 Problems found during this exploration (not documented by the authors)

These were found by scanning all 47 sequences **[D]**. They directly affect how the models must be built.

1. **Label leakage through outputs of the fault injection.**
   - In **all 23 engine-failure sequences**, `vfr_hud.throttle` drops to exactly **0** after onset; it was 0 in at most 10% of pre-onset samples. The RC-out throttle channel freezes as well. The cause is that `DisableEngine` cuts the engine output. In a *real* engine failure the autopilot would usually command **more** throttle, not less.
   - **Elevator faults** freeze RC-out channel 1, and **rudder faults** freeze channel 3 (rudder stuck right gives a constant PWM of 1900).

   A model fed these features would reach almost perfect scores by detecting the *simulator's artefact* instead of the aircraft's physical response. **Throttle and the servo outputs (`rc-out`) must therefore be excluded.**
2. **Missing airspeed.** The measured airspeed is exactly 0 throughout **34 of 47** sequences (every flight from September and October, plus the `no_ground_truth` flight). Airspeed-based features can be used only on the July subset, or not at all.
3. **No battery data.** Battery voltage is constantly 0 and current constantly 0.01, so these fields are unusable.
4. **Test day is confounded with fault type.** July flights are almost all engine failures, September flights are mostly control-surface failures, and October flights are engine and aileron. A fault-type classifier could learn the *day* (wind, sensor configuration, airspeed sensor present or absent) instead of the fault.
5. **The emergency trajectory reacts to the ground truth.** In the `*_with_emr_traj` sequences (14 of 36 faults), an emergency trajectory starts *at* the fault. The commanded setpoints after onset are therefore partly a *reaction to the label*. Raw commanded values and setpoints are leakage-prone; **residuals** (measured − commanded) are safer, and an ablation without these sequences is required.
6. **Class balance is the reverse of reality.** At sequence level 36/46 ≈ 78% of labelled flights contain a fault. At time level about 16% of flight time is post-fault. Real operations have far lower fault rates, so **ALFA's base rates must never be used as p(fault) in the EV calculation** (see §6.4).

---

## 3. Critical assessment of what ALFA can and cannot demonstrate

| Question | Assessment |
|---|---|
| Is the dataset large enough? | Yes for **binary online fault detection** with simple or medium-complexity models and windowed features: thousands of windows, but only **46 labelled sequences** as independent units. No for deep sequence models with reliable estimates, and no for per-fault-type statistics. |
| Are the flight sequences independent? | **No.** 47 sequences come from 31 recordings: sequences from the same recording share weather, battery and trajectory. All 47 come from one airframe. |
| Does a random row-level split leak? | **Yes, severely.** At about 20 Hz, neighbouring samples are almost identical, and overlapping windows share raw data. A row-level split would put near-copies of test windows into training. |
| Is a grouped split needed? | **Yes.** Group by **source recording** (the timestamp prefix), not by sequence, so `_1` and `_2` from the same flight never fall on opposite sides of a split. |
| Can it show genuine early prediction? | **No.** The fault onset is a software command, so nothing before it predicts it. An "early warning" score before onset can only be a false alarm. |
| Do the labels support the business decision? | **Partly.** The labels support "is a fault present now, and how quickly was it detected?", which is exactly the input to an *abort now* decision. They do **not** support any statement about what happens after aborting or after continuing (crash or not), because the safety pilot takes over. |
| Predictive maintenance or only detection? | **Only detection after onset.** Any claim of "predicting failures before they happen" would be unsupported and must not be made. |

---

## 4. Shortlist of candidate topics

### Topic 1: Expected-value-based in-flight abort decision support from real-time fault detection ★ Recommended

| Item | Content |
|---|---|
| 1. Title | *Expected-Value-Based Mission-Abort Decision Support for Autonomous Fixed-Wing UAVs Using Telemetry Fault Detection* |
| 2. Business problem | A sudden actuator or engine fault during an autonomous mission can cost the aircraft and payload and cause third-party damage. Aborting too readily wastes missions, because every false abort means a re-flight and a late delivery. |
| 3. Users | Operators of fixed-wing UAV fleets for surveying and mapping, linear-infrastructure inspection (pipelines, power lines) and agricultural monitoring, where BVLOS autonomous flight and long missions are common. |
| 4. Decision | At each decision step: **CONTINUE** or **ABORT** (return to base or land). Optional extension: **ALERT** (hand over to a remote pilot). |
| 5. Why Data Mining | p(fault ∣ telemetry) must be *learned* from labelled flights. It cannot be read from a single threshold, because commanded/measured residuals vary with manoeuvres and wind. |
| 6. Algorithms | Logistic regression, random forest or gradient boosting with probability calibration; Isolation Forest as an unsupervised comparison. |
| 7. Features | Residuals between commanded and measured roll, pitch, yaw and velocity; altitude and cross-track errors; raw IMU acceleration and angular rate; climb rate; GPS and local velocity. **Excluded:** throttle, RC-out and battery. |
| 8. Economic benefit | Avoided expected loss of aircraft, payload and liability: (π₀ − π₁)·C_loss. |
| 9. Possible losses | False aborts (re-flight cost, SLA penalty, inspection); late detection lowering the chance of recovery; missed faults. |
| 10. Research gap | ALFA work so far reports detection metrics: the authors themselves propose detection time, accuracy, precision and recall, and note that accuracy "works best when the false detections and false negatives have similar costs" **[P]**. A brief search (§16) found no ALFA study that turns detections into an economic decision with explicit, unequal outcome values and detection-delay-dependent benefit. The gap must be **confirmed with a systematic Google Scholar search** before it is stated in the report. |
| 11. Feasibility | **High.** Binary labels and timestamps are ready to use; the pipeline fits scikit-learn and the app fits Streamlit. |
| 12. Dataset limits | No outcome or cost data (all values external); a limited false-alarm budget (about 69 min of normal flight; see §6.5); simulated faults; one airframe. |

### Topic 2: Choosing the alarm threshold of an unsupervised anomaly detector by expected value

| Item | Content |
|---|---|
| Title | *Cost-Sensitive Alarm Threshold Selection for Unsupervised UAV Telemetry Anomaly Detection* |
| Problem and decision | The same abort decision, but the detector is trained only on normal flight. It is meant to catch fault types that have never been seen. The decision is the alarm threshold. |
| Why Data Mining | Unsupervised density or isolation models; probabilities calibrated on a small labelled validation set. |
| Algorithms | Isolation Forest; possibly a Gaussian or Mahalanobis model on residual features. |
| Strengths | Can be tested with *leave-one-fault-type-out* evaluation, which is a realistic "unknown fault" scenario. |
| Weaknesses | Anomaly scores are not probabilities, so EV needs a calibration step that still uses labels. The economic story is the same as Topic 1. |
| Feasibility | High. **Best used as the second model inside Topic 1**, not as a separate project. |

### Topic 3: Fault isolation to select a recovery procedure (multiple actions)

| Item | Content |
|---|---|
| Title | *Expected-Value Selection of UAV Recovery Procedures Using Multiclass Fault Isolation* |
| Decision | Choose among several responses, for example a glide landing (engine failure), a gentle return to base with limited bank (aileron or rudder failure), or continue. EV is computed for each action over the probabilities of each fault class. |
| Algorithms | Multiclass random forest or gradient boosting with calibrated class probabilities. |
| Strengths | A richer EV structure with several actions and a matrix of outcome values. |
| Weaknesses | **Data are too scarce:** 5 of the 8 fault types have only 1–2 sequences, and fault type is confounded with test day (§2.3). The value of each procedure for each fault type has **no source**, because no published table of such outcomes is known. |
| Feasibility | Low to medium. The class-probability results would not be trustworthy. |

### Topic 4: Screening flight logs after landing to decide whether to inspect before the next sortie

| Item | Content |
|---|---|
| Decision | After landing, should the aircraft be grounded for an actuator or engine inspection, or released for the next mission? |
| Why it is weaker | ALFA faults are *software-simulated and reverse fully* when the pilot takes over, so an inspection would find nothing. The data cannot connect a flagged flight to a physical defect. A post-flight classifier would also detect the obvious faults trivially, because the whole post-fault segment is available. |
| Feasibility | Technically easy. The economic justification is weak and not grounded in the data. |

### Topic 5: Predictive maintenance or early failure prediction (rejected)

| Item | Content |
|---|---|
| Why it is rejected | The faults are abrupt and commanded from the ground station, with no degradation precursor **[P]**. There are no remaining-useful-life labels, no component life histories and no gradual faults **[P]**. Any model that seems to "predict" the onset would be fitting noise or leakage. **ALFA cannot support this research objective.** |

### Ranking (1 = weak, 5 = strong)

| Topic | Economic justification | Fit with ALFA | Feasibility | Measurable evaluation | Contribution beyond model comparison | **Total** |
|---|---|---|---|---|---|---|
| **1. In-flight abort decision** | 5 | 5 | 5 | 5 | 5 | **25** |
| 2. Unsupervised alarm threshold | 4 | 4 | 4 | 4 | 3 | 19 |
| 4. Post-flight inspection screening | 3 | 2 | 5 | 3 | 2 | 15 |
| 3. Fault isolation and recovery choice | 4 | 2 | 2 | 2 | 4 | 14 |
| 5. Predictive maintenance | 4 | 1 | 1 | 1 | 1 | 8 |

**Recommendation:** Topic 1, using Topic 2's Isolation Forest as the unsupervised comparison model.

---

## 5. The recommended topic in full

### 5.1 Title
**"Expected-Value-Based Mission-Abort Decision Support for Autonomous Fixed-Wing UAVs: Translating Telemetry Fault-Detection Probabilities into Economic Decisions Using the ALFA Dataset"**

### 5.2 Problem statement
Operators of autonomous fixed-wing UAV fleets face sudden in-flight actuator and engine faults. When a fault occurs, the operator or the onboard system must decide quickly whether to abort the mission and attempt recovery, or to continue. Existing fault-detection research on ALFA reports detection accuracy, precision, recall and detection time. These metrics weight all errors equally, or treat them separately without economic meaning. Yet a false abort and a missed fault have very different costs, and the benefit of a correct detection shrinks as the detection is delayed. Without a link between detector output and the economics of the decision, an operator cannot tell which detector or threshold maximises expected value per mission, or whether monitoring is worthwhile at all for a given aircraft and mission type.

### 5.3 Research objectives
- **O1.** Build a leakage-free, flight-grouped dataset of telemetry windows from ALFA for binary detection of fault presence.
- **O2.** Develop and compare calibrated probabilistic fault detectors (supervised and unsupervised) that estimate p(fault ∣ window).
- **O3.** Formulate the CONTINUE/ABORT decision with the lecturer's Expected Value framework, keeping data-derived probabilities separate from externally sourced economic values.
- **O4.** Evaluate the expected economic value per mission of the EV-based policy against operational baselines.
- **O5.** Find, through sensitivity analysis, the economic conditions (cost ratios, fault prevalence, intervention effectiveness, mission length) under which the tool creates positive value.
- **O6.** Deliver a single-purpose decision support application that implements this workflow.

### 5.4 Research questions
- **RQ1.** How well can a fault be detected from ALFA telemetry when leakage-prone signals are removed and validation is grouped by flight, in terms of PR-AUC, sequence-level recall, false alarms per hour and detection delay?
- **RQ2.** Are the detectors' probability estimates well calibrated after adjustment to realistic base rates, and does the choice of model change once models are ranked by expected value instead of accuracy or F1?
- **RQ3.** Does the EV-optimal threshold p* = K/(B+K) give a higher expected value per mission than (a) never aborting, (b) a fixed rule, and (c) the default 0.5 threshold?
- **RQ4.** For which ranges of cost ratio, fault prevalence, recovery effectiveness and mission length does model-based abort support have a positive expected value?

### 5.5 Research gap and expected contribution
- **Gap (to be confirmed by a systematic search):**
  - ALFA work, including the dataset paper and the authors' ICRA 2019 detector, evaluates *detection*, not *decisions*.
  - The general cost-sensitive learning literature (Elkan 2001) gives the threshold theory but has not been applied here.
  - The decision value of a detection depends on its **delay** through π₁(d). Standard confusion-matrix cost analysis does not capture this.
- **Contribution:**
  1. A reproducible, leakage-audited preparation of ALFA, including the newly identified throttle and RC-out leakage and the missing airspeed (§2.3).
  2. An EV formulation of the abort decision that accounts for detection delay and corrects for prior shift.
  3. An empirical comparison of policies by expected value per mission, with cost curves showing when monitoring pays off.
  4. A working decision support prototype.

---

## 6. Expected Value formulation (the core of the research)

### 6.1 Structure of the problem (step 1 of the lecture framework)

- **Decision epoch:** every Δ = 1 s during autonomous flight **[M]**.
- **Observation:** feature vector x_t computed from the last W seconds of telemetry, for example W = 3 s **[M]**.
- **Unknown state:** F_t = 1 if a fault is active at time t, 0 if not.
- **Actions:** a ∈ {CONTINUE, ABORT}. ABORT means switching to a recovery mode (return to base or land at the nearest safe site) and ending the mission.
- **Data-mined probability:** p_t = P(F_t = 1 ∣ x_t).

### 6.2 Outcomes and their values (steps 2 and 3)

All values are measured **relative to a normal completed mission**, so V(TN) = 0. This is the standard benefit-matrix convention in Provost & Fawcett, ch. 7. Measuring every outcome against one reference mission means no cost or revenue is counted twice.

**External parameters** (none can be estimated from ALFA):

| Symbol | Meaning |
|---|---|
| C_m | Cost of a mission that is not completed: re-flight (crew time, travel, energy) plus delay or SLA penalty. |
| C_chk | Cost of the ground inspection after any abort. |
| C_rep | Repair cost of a component that has actually failed. |
| C_loss | Cost of losing the aircraft: airframe, payload/sensor, recovery, expected third-party damage or liability, incident handling. |
| π₀ | P(aircraft lost ∣ fault present, CONTINUE): the outcome if nobody acts. |
| π₁(d) | P(aircraft lost ∣ fault present, ABORT after detection delay d). It rises with d: **intervention does not always prevent loss**. |
| μ₀ | P(mission not completed ∣ fault present, CONTINUE). |

**The four outcomes:**

| Outcome | What happens in operations | Value v(oᵢ) |
|---|---|---|
| **TP**: abort, fault real | Recovery mode starts *d* seconds after onset. The mission is lost and re-flown, the aircraft is inspected and repaired, and it is still lost with probability π₁(d). | −[C_m + C_chk + C_rep + π₁(d)·C_loss] |
| **FP**: abort, no fault | A healthy aircraft returns and the mission must be re-flown. The inspection finds nothing. | −[C_m + C_chk] |
| **FN**: continue, fault real | The fault goes unanswered. The aircraft is lost with probability π₀; otherwise it lands degraded and is repaired. The mission is not completed with probability μ₀. | −[μ₀·C_m + C_rep + π₀·C_loss] |
| **TN**: continue, no fault | Normal mission. | 0 |

**Avoiding double counting:**
- C_rep appears in both TP and FN, because a failed part must be repaired either way. It therefore **cancels** in the comparison below.
- Mission revenue is never added as a gain in some outcomes; only its *loss* is counted, against the reference mission.

### 6.3 Expected value of each action and the decision rule

Expected value of each action:

- EV(ABORT ∣ x) = p·v(TP) + (1−p)·v(FP)
- EV(CONTINUE ∣ x) = p·v(FN) + (1−p)·v(TN)

The incremental expected value of aborting, which plays the role of the "expected benefit of targeting" in the lecture notes, is:

**ΔEV(x) = EV(ABORT) − EV(CONTINUE) = p·B(d) + (1 − p)·(−K)**

where:
- **B(d) = [π₀ − π₁(d)]·C_loss − (1 − μ₀)·C_m − C_chk** is the net benefit of acting on a real fault (the counterpart of V_R);
- **K = C_m + C_chk** is the cost of acting on a false alarm (the counterpart of −V_NR).

**Decision:** ABORT if and only if ΔEV > 0, which is the same as

**p > p\* = K / (B(d) + K)**, the cost-sensitive threshold of Elkan (2001) **[L]**.

Consequences:
- If B(d) ≤ 0, for example for a cheap aircraft with expensive missions, the rule never aborts. Monitoring then has no decision value. This is a legitimate possible result.
- Delay makes acting less worthwhile: as d grows, π₁(d) → π₀ and B(d) falls. For the first-pass system B is evaluated at d = 0, because the system does not know how long a fault has been active. The policy simulation (§6.5) then charges the *actual* delay.
- **ALERT extension:** a third action, "hand over to a remote pilot", with its own cost C_alert and loss probability π_alert, would be evaluated the same way: EV(ALERT) = p·v_TP,alert + (1−p)·v_FP,alert, and the system picks the action with the highest EV.

### 6.4 Making p a real-world probability (prior-shift correction)

A model trained on ALFA learns ALFA's base rate, in which about 16% of windows are faulty. In operations the share of time with an active fault is far smaller. Before comparing with p\*, the calibrated probability is adjusted with the prior-correction formula of Saerens, Latinne & Decaestecker (2002) / Elkan (2001) **[L]**:

p' = (ρ'/ρ)·p / [ (ρ'/ρ)·p + ((1−ρ')/(1−ρ))·(1−p) ]

- ρ is the window-level fault prevalence in the training data **[D]**.
- ρ' is the operational prevalence, an external input derived from a fault rate per flight hour **[A]**, for example from reliability literature such as Petritoli et al. (2018) or the operator's own logs.

**This correction is central.** At realistic prevalence, the cost of false alarms dominates.

### 6.5 Mission-level (policy) evaluation: what Experiments 4 to 6 compute

For each held-out test flight, the policy is simulated step by step. **The first alarm ends the flight** (the aircraft aborts).

- On a **normal** segment, the first alarm is a **false abort**.
- On a **fault** sequence:
  - an alarm before onset is a false abort;
  - an alarm d seconds after onset, within the post-fault data, is a **TP with delay d**;
  - no alarm within d_max is an **FN**.

From the test flights the study estimates **[D, with uncertainty]**:
- **λ_FA:** false alarms per minute of healthy flight;
- **r:** the fraction of fault sequences detected;
- **{dᵢ}:** the distribution of detection delays.

Assuming false alarms arrive as a Poisson process **[A]**, P_FA(T) = 1 − e^(−λ_FA·T) for a mission of T minutes.

**Expected value per mission of a policy** (for small ρ_m, the probability that a fault occurs during a mission **[A]**, external):

E[V ∣ policy] ≈ (1 − ρ_m)·P_FA(T)·v(FP) + ρ_m·(1/n_f)·Σᵢ vᵢ

where vᵢ = v(TP; dᵢ) if fault i was detected, and v(FN) otherwise.

Comparisons:
- **Expected saving** relative to the no-monitoring baseline: ΔE = E[V ∣ policy] − ρ_m·v(FN).
- **Value of perfect information**, which caps what any detector could add: VPI = ρ_m·[v(TP; 0) − v(FN)].

The result is **reported in two parts** (cost of unnecessary interventions; cost of missed or late faults) as well as the total, as the brief requires.

**Important statistical caveat [D]:** ALFA holds only about 66–69 minutes of normal flight in total. Under the "rule of three", if a detector raises **zero** false alarms over 66 min, the 95% upper bound on λ_FA is still about 3/66 ≈ 0.045 per minute. For a 45-minute mission that allows a false-abort probability of up to about 87%. **ALFA cannot certify a low false-alarm rate.** The sensitivity analysis must therefore treat λ_FA as uncertain and report the λ_FA at which the policy breaks even.

### 6.6 Normalising the costs (so no prices are invented)

Divide every cost by C_loss. The decision then depends only on dimensionless ratios:

- k_m = C_m / C_loss
- k_chk = C_chk / C_loss
- π₀, π₁(·), μ₀, ρ_m, T

Main results are reported as **cost curves over k**, in the manner of Drummond & Holte (2006) **[L]**. A single illustrative scenario in currency is added only when each number is sourced, for example from a named commercial mapping UAV's list price, a local labour rate from national statistics, or an operator interview. Every number used must carry a citation or the label "assumption".

---

## 7. Economic parameters: what is needed and where it comes from

| Parameter | From ALFA? | Possible external source | Notes |
|---|---|---|---|
| p(fault ∣ x) | **Yes** (model) | — | Must be calibrated and then prior-corrected (§6.4). |
| λ_FA, r, detection delays dᵢ | **Yes** (policy simulation) | — | Report bootstrap confidence intervals over flights. |
| ρ, the training prevalence | **Yes** | — | Window-level share of fault time. |
| ρ' and ρ_m, the operational fault rates | No | UAV reliability literature (e.g. Petritoli et al. 2018); operator maintenance logs; incident databases | The value with the greatest effect on the result. Sweep it over orders of magnitude. |
| C_loss (airframe + payload + liability) | No | Manufacturer list prices for a *named* fixed-wing mapping UAV and its sensor; insurance excess; expert interview | State the reference aircraft explicitly. |
| C_m (re-flight + penalty) | No | Operator interview; crew hourly rate × re-flight hours; SLA terms | |
| C_chk | No | Technician hourly rate × inspection hours | |
| C_rep | No | Not needed for the decision (it cancels) | Needed only for absolute totals. |
| π₀, π₁(d) | **No.** ALFA has no outcome data, because the safety pilot always recovers the aircraft. | Expert judgement; fixed-wing glide and recovery reasoning; literature on detection delay and loss of control (the ALFA paper notes that long delays "can lead to … complete loss of control" **[P]**) | Model π₁(d) = π₁(0) + [π₀ − π₁(0)]·min(1, d/d_max) **[A]** and run sensitivity on π₁(0) and d_max. |
| μ₀ | No | Expert judgement | Sensitivity. |
| T (mission length) | No | Typical endurance of the reference aircraft | Sensitivity. |

---

## 8. Data Mining methodology

### 8.1 Which method fits which task

| Task | Appropriate here | Not appropriate, and why |
|---|---|---|
| **Fault detection** (binary, online), the core task | **Logistic regression**: interpretable, gives probabilities, strong baseline. **Random forest** and **gradient boosting** (`HistGradientBoostingClassifier`): non-linear residual patterns. Probabilities are calibrated with Platt/sigmoid scaling, which suits small calibration sets better than isotonic regression (Niculescu-Mizil & Caruana 2005) **[L]**. | **KNN**: poor probability estimates, sensitive to scale and to correlated windows. **SVM**: no native probabilities and adds little over logistic regression here. **Naive Bayes**: residual features are strongly correlated, which breaks its independence assumption and makes its probabilities badly calibrated (usable only as a naive reference). |
| **Anomaly detection** (unknown faults) | **Isolation Forest** (Liu et al. 2008) **[L]**, trained on normal windows only; its scores are mapped to probabilities by logistic calibration on validation folds. | **K-Means**: not a probability estimator. It may be used only in exploration, to see flight regimes such as turns and straight legs. |
| **Fault classification / isolation** | Multiclass gradient boosting is *possible*, but results are unreliable (§4, Topic 3). Report only as an exploratory confusion matrix. | — |
| **Early fault prediction** | **None.** It is not supported by the data (§3). | Any RUL or regression method. |
| **Association rule mining** | — | The data are continuous time series, not transactions, so there are no meaningful itemsets. |

### 8.2 Data transformation

- **Unit of analysis:** **sliding windows** (W = 3 s, step 1 s; sensitivity on W ∈ {1, 2, 3, 5} s) on a common 10 Hz grid, using linear interpolation or the last value carried forward **[M]**. Single rows are not used: they are almost duplicates of their neighbours and carry no dynamics.
- **Labels:**
  - a window is a **fault** window if it ends at or after the onset;
  - windows that **straddle** the onset are dropped from *training* (ambiguous) but kept in the *policy simulation*;
  - the `no_ground_truth` sequence is excluded from supervised training and may be used as unlabelled normal data with care.
- **Features (time-series statistics per window):**
  - for each residual r = measured − commanded (roll, pitch, yaw, velocity), and for altitude and cross-track errors: mean, standard deviation, min, max, slope and RMS;
  - from the raw IMU: per-axis standard deviation and mean of acceleration and angular rate;
  - climb rate; GPS ground speed; change of the wind estimate.
- **Feature exclusions (leakage audit, §2.3):**
  - `vfr_hud.throttle`, all `rc-out` channels, `failure_status/*`, battery;
  - raw setpoint values (`setpoint_raw`, `mavctrl`), which react to the emergency trajectory;
  - airspeed, which is missing in 34 sequences;
  - `mavros-state` mode strings.
- **Feature selection:** grouped-CV permutation importance, then a small subset for logistic regression. No selection may use the test folds.

### 8.3 Class imbalance, calibration and thresholds

- Do **not** use SMOTE across time windows: it interpolates between highly correlated windows and blurs flight boundaries.
- Use `class_weight` (or nothing), **then recalibrate** on grouped inner folds, then apply the prior correction (§6.4).
- Threshold:
  - the **EV threshold p\*** is computed from external costs, not tuned on the test set;
  - the F1-optimal and 0.5 thresholds are reported only as comparisons.
- Optional persistence rule ("alarm only after k consecutive steps above p\*"). This lowers λ_FA at the cost of delay. Choose k by EV on the inner folds.

### 8.4 Validation protocol

- **Outer loop:** `StratifiedGroupKFold` (5 folds), grouped by **source recording** (31 groups) and stratified by fault presence.
- **Inner loop** (within training folds): hyperparameters and calibration.
- **Harder generalisation checks:**
  - **leave-one-day-out** (5 folds), which exposes the day/fault-type confound;
  - **leave-one-fault-type-out** for the Isolation Forest comparison.
- **Uncertainty:** bootstrap resampling of *flights* (not windows) for confidence intervals on every metric and every EV.

---

## 9. Experimental design

### Experiment 1: Data understanding and preprocessing
- Inventory per sequence: duration, onset, fault type, recording group, day. This is already done in this exploration and must be reproduced in code.
- Plot signals across the onset for each fault type.
- Audit missing values:
  - airspeed equal to 0, battery equal to 0;
  - `NaN` fields (e.g. battery charge);
  - asynchronous topics.
- **Leakage audit:** for each candidate feature, compare its pre- and post-onset distributions. Flag features that become constant or take values the aircraft's physics would not produce (throttle → 0; frozen servo PWM).
- Class distribution at three levels: sequence, time, window.
- Segmentation into windows and feature engineering (§8.2).
- **Output:** a clean window table with columns `group_id`, `seq_id`, `t_rel_onset` and `label`.

### Experiment 2: Model development
- **Models:**
  - a fixed rule baseline (a threshold on |roll residual| RMS, tuned on training folds);
  - logistic regression;
  - random forest;
  - HistGradientBoosting;
  - Isolation Forest (normal windows only);
  - optionally Naive Bayes as a naive reference.
- Nested grouped cross-validation (§8.4) and calibration.
- **Model selection is made by expected value per mission** at the baseline cost scenario, with PR-AUC as a secondary criterion. The final model is not chosen by accuracy.

### Experiment 3: Predictive performance

| Metric | Level | Why |
|---|---|---|
| PR-AUC | window | Ranking quality under imbalance; more informative than ROC on rare positives (Saito & Rehmsmeier 2015) **[L]** |
| ROC-AUC | window | Comparable with the literature; reported but not the main criterion |
| Brier score + reliability diagram | window | **Calibration**: EV needs true probabilities, not just a good ranking |
| Precision, recall, F1, confusion matrix | **sequence** (paper's definitions **[P]**) and window | Comparable with the ALFA metrics; shows FP and FN separately, as the lecture notes require |
| Average and maximum detection time | sequence | The ALFA authors' metrics **[P]**; they feed π₁(d) |
| False alarms per flight-hour (λ_FA) with a 95% confidence interval | normal time | Drives P_FA(T), and through it the cost of false aborts |
| Accuracy | sequence | Reported only to show it is misleading: with 36/46 positive sequences, "always fault" scores 78% |

### Experiment 4: Expected-value evaluation
- For each model at its p\*, simulate the policy on the test flights (§6.5) and obtain λ_FA, r and {dᵢ}.
- Compute v(TP; dᵢ), v(FP), v(FN) and E[V ∣ policy] under **one shared baseline set of economic assumptions** for every model.
- Report the total and its two parts:
  - expected cost of unnecessary aborts;
  - expected cost of missed or late detections.

### Experiment 5: Economic comparison against baselines (§10)
- Report expected value per mission, expected saving versus no monitoring, and the share of VPI captured (ΔE / VPI).
- Use the same economic assumptions and the same test flights for every policy.

### Experiment 6: Sensitivity analysis
One-at-a-time sweeps, plus two-way heatmaps for the most influential pairs:

| Parameter | Range | What it represents |
|---|---|---|
| k_m = C_m / C_loss | 10⁻³ to 1 | Missions cheap relative to the aircraft, up to very valuable missions |
| ρ_m | several orders of magnitude around the literature value | Fault prevalence |
| π₁(0) and d_max | wide | How effective the intervention is |
| π₀ | wide | Severity of an unanswered fault |
| λ_FA | from the point estimate up to its upper bound | Statistical uncertainty in false alarms (§6.5) |
| T (mission length) | e.g. 10–90 min | |

**Questions to answer:**
- Does the EV-optimal *model* change across scenarios? (Ranking instability is itself a finding.)
- Does the optimal *action* change?
- Where is the **break-even line** at which the tool's ΔE = 0?

---

## 10. Baseline strategies

| Baseline | Operational meaning | Supported by |
|---|---|---|
| **B0: Never abort** (no monitoring) | Equivalent to "run to failure" for the in-flight decision: the mission carries on regardless | Fully defined by v(FN) and ρ_m |
| **B1: Fixed rule** | A simple residual-limit alarm (e.g. RMS roll residual > τ), similar to a hand-set limit | Tuned on training folds only |
| **B2: ML model with threshold 0.5** | An accuracy-oriented deployment with no cost awareness | Same model, different threshold. This isolates the value of the EV threshold itself |
| **B3: Isolation Forest + EV threshold** | Unsupervised alternative | Topic 2 |
| **Upper bound: perfect oracle** | Detects at d = 0 with no false alarms | Gives the VPI cap |

*Fixed inspection intervals* and *preventive maintenance schedules* are **not** used as baselines. They concern degradation, which ALFA does not contain, so the comparison would be meaningless.

---

## 11. Evaluation metrics (summary)

- **Primary (economic):** expected value per mission; expected saving versus B0; share of VPI captured; break-even cost ratio.
- **Secondary (predictive, needed for the economics):** PR-AUC, calibration (Brier score), sequence-level precision and recall, detection delay, false alarms per hour.
- **Diagnostic only:** accuracy and ROC-AUC.

---

## 12. Software design: a single-purpose decision support system

**Working name:** *UAV Abort Decision Advisor*. Python with scikit-learn and Streamlit.

```
┌──────────────────────────────────────────────────────────────────────────┐
│ 1 Data loader      ALFA CSV → per-sequence tables, onset, group id         │
│ 2 Preprocessor     10 Hz resample · leakage-feature filter · windowing     │
│ 3 Model module     train/evaluate (grouped CV) · calibrate · save model    │
│ 4 Probability      p_t per window → prior-corrected p'_t (ρ → ρ')          │
│ 5 Economics config C_m, C_chk, C_loss, π0, π1(d), μ0, ρ_m, T  (+ source)  │
│ 6 EV engine        v(TP,FP,FN,TN) · EV(ABORT), EV(CONTINUE) · ΔEV · p*     │
│ 7 Recommendation   per-step action + "why" (p', p*, ΔEV)                    │
│ 8 Dashboard        policy simulation vs baselines · cost curves · sens.    │
└──────────────────────────────────────────────────────────────────────────┘
```

### Workflow for a UAV fleet operator
1. **Setup (once per aircraft type and mission type).** Enter the economic parameters, each with a source note. The app shows p\* and warns when B ≤ 0, meaning monitoring has no decision value for this aircraft.
2. **Flight monitoring (a replay of an ALFA test flight in the prototype).** A timeline plots p'_t against p\*. At each step the panel answers:
   - What is the predicted condition? Normal or fault.
   - What is the probability of a fault? p'_t.
   - What actions are available? CONTINUE or ABORT.
   - What is the EV of each action? Both values, and ΔEV.
   - Which action is worthwhile? The recommendation.
3. **Economic review.** The dashboard shows expected value per mission for the tool against B0–B2, avoided expected loss, the split between false-abort and missed-fault costs, and the sensitivity heatmaps.

**Kept out of scope on purpose:** live MAVLink connection, fleet databases, user accounts and maintenance scheduling. None of them answers a research question.

**Honesty requirement in the user interface:** label everything as *"simulated on recorded flights with injected faults"*.

---

## 13. Expected results and limitations

### Expected results (hypotheses, not findings)
- Once leakage features are removed, engine failures should remain detectable within seconds: measured pitch falls below commanded pitch, and climb rate and airspeed drop (e.g. pitch residual about +4.6° in the probed engine flight **[D]**). Aileron and rudder faults show large roll residuals and yaw disturbance. The more subtle faults, especially single ailerons, will probably have longer delays.
- The model ranking by PR-AUC may **differ** from the ranking by expected value, because calibration and false alarms per hour matter more for EV.
- At low operational fault rates, the EV-optimal policy will need a **very high p'**. The tool will be worthwhile only when C_loss is large relative to C_m and false alarms are rare. The break-even analysis should show this explicitly.
- The ALFA-based estimate of λ_FA will carry wide uncertainty, which will dominate the economic confidence intervals.

### Limitations (to be stated in the report)
1. The faults are **simulated** by firmware and are sudden. There are no gradual or sensor faults, so the results do not transfer to predictive maintenance.
2. One airframe, one site, five days, 31 recordings. External validity is limited.
3. There are **no outcome data**. π₀ and π₁(d) are expert or assumed values, and the economic results are *conditional on assumptions*.
4. The amount of normal flight is small, which makes λ_FA uncertain (§6.5).
5. The emergency-trajectory sequences mix the response into the post-fault data (§2.3, point 5).
6. Economic gains are **simulated expected values, not realised savings**.

---

## 14. Proposed timeline (10 weeks; adjust to the course calendar)

| Week | Work | Deliverable |
|---|---|---|
| 1 | Systematic literature search (confirm the gap); fix the reference aircraft and mission scenario; gather sourced cost figures | Lit. review notes, parameter sheet with sources |
| 2 | Experiment 1: loader, inventory, leakage audit, missing-data handling | Clean per-sequence tables, EDA notebook |
| 3 | Windowing, feature engineering, grouped folds | Window dataset |
| 4–5 | Experiment 2: models, nested grouped CV, calibration | Trained models, CV results |
| 6 | Experiment 3: predictive metrics, detection delay, λ_FA with confidence intervals | Metrics tables and figures |
| 7 | Experiments 4–5: policy simulator, EV engine, baselines | Economic comparison |
| 8 | Experiment 6: sensitivity and break-even analysis | Cost curves, heatmaps |
| 9 | Streamlit decision support app (modules 1–8) | Working prototype |
| 10 | Report writing, limitations, presentation | Final report + demo |

---

## 15. Next steps before coding
1. Confirm with the lecturer that "in-flight abort decision" is acceptable as the business problem. It concerns operational, not maintenance, decisions.
2. Choose a **reference aircraft and mission type** (e.g. a fixed-wing mapping UAV flying 45-minute survey missions) so that the cost parameters can be sourced.
3. Run a systematic Google Scholar search for "ALFA dataset" together with cost, economic, threshold and decision terms, and record the results to back the research-gap claim.

---

## 16. References

**Dataset and domain**
- Keipour, A., Mousaei, M., & Scherer, S. (2021). ALFA: A dataset for UAV fault and anomaly detection. *The International Journal of Robotics Research*, 40(2–3), 515–520. https://doi.org/10.1177/0278364920966642 · arXiv: https://arxiv.org/abs/1907.06268 · Dataset: https://theairlab.org/alfa-dataset/ · Tools: https://github.com/castacks/alfa-dataset-tools
- Keipour, A., Mousaei, M., & Scherer, S. (2019). Automatic real-time anomaly detection for autonomous aerial vehicles. *2019 IEEE International Conference on Robotics and Automation (ICRA)*, 5679–5685. https://doi.org/10.1109/ICRA.2019.8794286 · https://arxiv.org/abs/1907.00511
- Petritoli, E., Leccese, F., & Ciani, L. (2018). Reliability and maintenance analysis of unmanned aerial vehicles. *Sensors*, 18(9), 3171. https://doi.org/10.3390/s18093171 *(a candidate source for UAV failure rates; read it before quoting any value)*
- A recent ALFA-based anomaly-detection preprint turned up in the search: "TGTV: Interpretable Multivariate Time-Series Anomaly Detection in UAV Telemetry", https://arxiv.org/pdf/2610.38106. It has not been read; check it during the literature review.

**Decision analysis and cost-sensitive learning**
- Provost, F., & Fawcett, T. (2013). *Data Science for Business: What You Need to Know about Data Mining and Data-Analytic Thinking*. O'Reilly Media. (Ch. 7 "Decision Analytic Thinking I"; Ch. 11 "Decision Analytic Thinking II"; the source of the lecture notes.)
- Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of IJCAI-01*, 973–978.
- Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation*, 14(1), 21–41.
- Drummond, C., & Holte, R. C. (2006). Cost curves: An improved method for visualizing classifier performance. *Machine Learning*, 65(1), 95–130.

**Methods and evaluation**
- Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of ICML 2005*, 625–632.
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. *Proceedings of IEEE ICDM 2008*, 413–422.
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3), e0118432.
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 15.
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929.

*Citation details for the methods references are given from knowledge and should be checked against the publishers' records before submission. The ALFA paper details were checked against the paper text during this exploration; note that the arXiv page and the AirLab BibTeX disagree on volume and pages, and the journal DOI record is authoritative.*
