"""Tests for the seeded synthetic demo."""

import unittest

from drift_monitor.demo import DATA_LABEL, run_demo, synthetic_windows
from drift_monitor.monitor import Severity


class TestSyntheticDemo(unittest.TestCase):
    def test_windows_are_deterministic_and_labelled_synthetic(self):
        first_ref, first_cur = synthetic_windows()
        second_ref, second_cur = synthetic_windows()
        self.assertEqual(first_ref, second_ref)
        self.assertEqual(first_cur, second_cur)
        self.assertIn("synthetic", DATA_LABEL)

    def test_demo_detects_planted_synthetic_drift(self):
        report = run_demo()
        by_name = {feature.name: feature for feature in report.features}
        # The synthetic scenario plants a strong shift in
        # transaction_amount and a new signup_channel category.
        self.assertEqual(by_name["transaction_amount"].severity, Severity.CRITICAL)
        self.assertIn("partner", by_name["signup_channel"].new_categories)
        self.assertEqual(report.data_label, DATA_LABEL)
        self.assertIn("synthetic", report.to_text())


if __name__ == "__main__":
    unittest.main()
