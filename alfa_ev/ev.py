"""Expected-value decision engine (lecturer's framework).

    Delta EV = EV(ABORT) - EV(CONTINUE) = p * B - (1 - p) * K
    ABORT  if Delta EV > 0   <=>   p > K / (B + K)

p : probability that a fault is active *now* (deployment-adjusted, see prior_shift)
B : economic benefit of aborting when a fault is present (expected loss avoided)
K : economic cost of aborting when no fault is present (unnecessary recovery,
    inspection, mission repetition)
"""
from __future__ import annotations

import numpy as np

ABORT = "ABORT"
CONTINUE = "CONTINUE"


def decision_threshold(benefit_abort: float, cost_false_abort: float) -> float:
    """Break-even probability p* = K / (B + K)."""
    B, K = float(benefit_abort), float(cost_false_abort)
    if B < 0 or K < 0:
        raise ValueError("benefit_abort and cost_false_abort must be non-negative")
    if B + K == 0:
        raise ValueError("benefit_abort + cost_false_abort must be positive")
    return K / (B + K)


TIE_TOL = 1e-12  # |Delta EV| below this is treated as break-even (floating-point noise)


def expected_value_decision(probability, benefit_abort: float, cost_false_abort: float) -> dict:
    """Expected-value decision for one probability or an array of probabilities.

    Returns a dict with
      ``delta_ev``  : p*B - (1-p)*K (expected value of ABORT relative to CONTINUE)
      ``threshold`` : K / (B + K)
      ``action``    : "ABORT" if delta_ev > 0 else "CONTINUE". At break-even
                      (|delta_ev| <= TIE_TOL, i.e. p == K/(B+K) up to rounding) the
                      action is CONTINUE: aborting has no expected advantage.
    Scalars in -> scalars out; arrays in -> arrays out.
    """
    p = np.asarray(probability, dtype=float)
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("probability must be finite and within [0, 1]")
    thr = decision_threshold(benefit_abort, cost_false_abort)
    delta = p * benefit_abort - (1.0 - p) * cost_false_abort
    action = np.where(delta > TIE_TOL, ABORT, CONTINUE)
    if p.ndim == 0:
        return {"delta_ev": float(delta), "threshold": thr, "action": str(action)}
    return {"delta_ev": delta, "threshold": thr, "action": action}


def prior_shift(p, train_prevalence: float, deploy_prevalence: float, eps: float = 1e-12):
    """Adjust a calibrated probability from the training prevalence to a deployment prevalence.

    Bayes' rule under the *label-shift* assumption (Saerens et al., 2002; Elkan, 2001):
    the class-conditional telemetry distributions P(x | fault) and P(x | no fault) are the
    same in ALFA and in operation; only the prior P(fault) differs.

        odds' = odds * [pi' / (1 - pi')] / [pi / (1 - pi)]
    """
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    for v in (train_prevalence, deploy_prevalence):
        if not 0 < v < 1:
            raise ValueError("prevalences must be in (0, 1)")
    odds = p / (1 - p)
    ratio = (deploy_prevalence / (1 - deploy_prevalence)) / (train_prevalence / (1 - train_prevalence))
    o2 = odds * ratio
    return o2 / (1 + o2)


def calibrated_threshold_equivalent(benefit_abort: float, cost_false_abort: float,
                                    train_prevalence: float, deploy_prevalence: float) -> float:
    """Threshold on the *calibrated (dataset-prevalence)* probability that is equivalent
    to the EV threshold on the deployment-adjusted probability (useful for plotting)."""
    t = decision_threshold(benefit_abort, cost_false_abort)
    return float(prior_shift(t, deploy_prevalence, train_prevalence))
