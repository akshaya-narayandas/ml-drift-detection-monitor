"""Reference-vs-current ML feature drift detection, stdlib only.

Quick start::

    from drift_monitor import DriftMonitor

    report = DriftMonitor().compare(
        reference={"age": [31, 42, 55], "device": ["mobile", "desktop", "mobile"]},
        current={"age": [33, 47, 61], "device": ["mobile", "mobile", "tablet"]},
    )
    print(report.to_text())
"""

from .metrics import (
    categorical_proportions,
    ks_statistic,
    mean,
    mean_shift_in_pooled_std,
    pooled_std,
    psi_categorical,
    psi_from_proportions,
    psi_numeric,
    std_dev,
    total_variation_distance,
    unseen_categories,
)
from .monitor import (
    CategoricalFeatureDrift,
    DriftMonitor,
    DriftReport,
    DriftThresholds,
    FeatureDrift,
    NumericFeatureDrift,
    Severity,
    classify,
    compare_categorical,
    compare_numeric,
)

__all__ = [
    "CategoricalFeatureDrift",
    "DriftMonitor",
    "DriftReport",
    "DriftThresholds",
    "FeatureDrift",
    "NumericFeatureDrift",
    "Severity",
    "categorical_proportions",
    "classify",
    "compare_categorical",
    "compare_numeric",
    "ks_statistic",
    "mean",
    "mean_shift_in_pooled_std",
    "pooled_std",
    "psi_categorical",
    "psi_from_proportions",
    "psi_numeric",
    "std_dev",
    "total_variation_distance",
    "unseen_categories",
]

__version__ = "0.1.0"
