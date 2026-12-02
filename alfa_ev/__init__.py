"""ALFA UAV expected-value abort-decision pipeline.

Modules
-------
data        sequence discovery, topic loading, causal time-grid synchronisation, labels
features    causal (trailing-window) feature engineering at decision timestamps
leakage     audit of candidate signals that may reveal the fault injection itself
modeling    recording-level splitting, model zoo, grouped CV, calibration
neural      NumPy GRU classifier (BPTT, Adam)
patterns    K-Means flight states, FP-Growth/Apriori and GSP pattern-mining classifiers
ev          expected-value decision engine and deployment-prior adjustment
evaluation  window-level and flight/event-level economic evaluation
"""

__version__ = "1.0.0"
