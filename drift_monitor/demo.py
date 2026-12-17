"""One-command demo on seeded synthetic sample data.

Run with::

    python -m drift_monitor.demo

The data below is synthetic: it is generated in this file from a fixed
seed, it is not measurements of any real system, and every number in the
output describes only this synthetic sample.  The scenario is invented to
exercise the monitor -- one stable numeric feature, one strongly shifted
numeric feature, one mildly shifted numeric feature, one categorical
feature whose mix changes, and one categorical feature that gains a
category the reference window never saw.
"""

from __future__ import annotations

import random

from .monitor import DriftMonitor, DriftReport

SEED = 42
WINDOW_SIZE = 500
DATA_LABEL = "synthetic sample data (seeded, generated in drift_monitor/demo.py)"


def synthetic_windows(
    seed: int = SEED, window_size: int = WINDOW_SIZE
) -> tuple[dict[str, list], dict[str, list]]:
    """Build (reference, current) windows of synthetic sample data.

    Both windows come from the same seeded generator, so the demo output
    is identical on every run.
    """
    rng = random.Random(seed)

    reference: dict[str, list] = {
        # Stable: same generating distribution in both windows.
        "account_age_days": [rng.gauss(730, 180) for _ in range(window_size)],
        # Strong shift in the current window (mean 120 -> 165).
        "transaction_amount": [rng.gauss(120, 30) for _ in range(window_size)],
        # Mild shift in the current window (mean 18 -> 20).
        "session_minutes": [rng.gauss(18, 5) for _ in range(window_size)],
        # Categorical mix changes in the current window.
        "device_type": rng.choices(
            ["mobile", "desktop", "tablet"], weights=[55, 35, 10], k=window_size
        ),
        # A category appears in the current window that the reference
        # window never contained.
        "signup_channel": rng.choices(
            ["organic", "ads", "referral"], weights=[50, 35, 15], k=window_size
        ),
    }
    current: dict[str, list] = {
        "account_age_days": [rng.gauss(730, 180) for _ in range(window_size)],
        "transaction_amount": [rng.gauss(165, 34) for _ in range(window_size)],
        "session_minutes": [rng.gauss(20, 5) for _ in range(window_size)],
        "device_type": rng.choices(
            ["mobile", "desktop", "tablet"], weights=[75, 18, 7], k=window_size
        ),
        "signup_channel": rng.choices(
            ["organic", "ads", "referral", "partner"],
            weights=[42, 30, 13, 15],
            k=window_size,
        ),
    }
    return reference, current


def run_demo() -> DriftReport:
    """Run the monitor over the synthetic sample data and return the report."""
    reference, current = synthetic_windows()
    monitor = DriftMonitor(data_label=DATA_LABEL)
    return monitor.compare(reference, current)


def main() -> None:
    print("Demo on synthetic sample data only -- not real measurements.")
    print(f"Seed {SEED}, {WINDOW_SIZE} synthetic rows per window.\n")
    print(run_demo().to_text())


if __name__ == "__main__":
    main()
