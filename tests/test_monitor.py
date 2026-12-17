"""Tests for thresholds, severity classification, and DriftMonitor."""

import json
import math
import unittest

from drift_monitor import (
    DriftMonitor,
    DriftThresholds,
    Severity,
    classify,
    compare_categorical,
    compare_numeric,
)


class TestThresholds(unittest.TestCase):
    def test_defaults_are_valid(self):
        thresholds = DriftThresholds()
        self.assertLess(thresholds.psi_warning, thresholds.psi_critical)

    def test_warning_must_be_below_critical(self):
        with self.assertRaises(ValueError):
            DriftThresholds(psi_warning=0.25, psi_critical=0.25)
        with self.assertRaises(ValueError):
            DriftThresholds(ks_warning=0.3, ks_critical=0.2)

    def test_negative_and_nonfinite_thresholds_rejected(self):
        with self.assertRaises(ValueError):
            DriftThresholds(tvd_warning=-0.1)
        with self.assertRaises(ValueError):
            DriftThresholds(mean_shift_critical=math.inf)
        with self.assertRaises(TypeError):
            DriftThresholds(psi_warning="low")

    def test_classify_boundaries(self):
        self.assertEqual(classify(0.09, 0.1, 0.25), Severity.STABLE)
        self.assertEqual(classify(0.1, 0.1, 0.25), Severity.WARNING)
        self.assertEqual(classify(0.24, 0.1, 0.25), Severity.WARNING)
        self.assertEqual(classify(0.25, 0.1, 0.25), Severity.CRITICAL)
        self.assertLess(Severity.STABLE, Severity.WARNING)
        self.assertLess(Severity.WARNING, Severity.CRITICAL)
        self.assertEqual(Severity.CRITICAL.label, "critical")


class TestCompareNumeric(unittest.TestCase):
    def test_identical_feature_is_stable(self):
        data = [float(i) for i in range(50)]
        result = compare_numeric("x", data, list(data))
        self.assertEqual(result.severity, Severity.STABLE)
        self.assertAlmostEqual(result.psi, 0.0, places=12)
        self.assertEqual(result.ks_statistic, 0.0)
        self.assertEqual(result.mean_shift_pooled_std, 0.0)

    def test_strong_shift_is_critical(self):
        reference = [float(i) for i in range(100)]
        current = [float(i) + 80 for i in range(100)]
        result = compare_numeric("x", reference, current)
        self.assertEqual(result.severity, Severity.CRITICAL)
        self.assertGreater(result.mean_difference, 0)

    def test_custom_thresholds_can_downgrade_alert(self):
        reference = [float(i) for i in range(100)]
        current = [float(i) + 15 for i in range(100)]
        strict = compare_numeric("x", reference, current)
        lenient = compare_numeric(
            "x",
            reference,
            current,
            thresholds=DriftThresholds(
                psi_warning=10, psi_critical=20,
                ks_warning=10, ks_critical=20,
                mean_shift_warning=10, mean_shift_critical=20,
            ),
        )
        self.assertGreaterEqual(strict.severity, Severity.WARNING)
        self.assertEqual(lenient.severity, Severity.STABLE)

    def test_constant_feature_moved_is_critical_with_inf_shift(self):
        result = compare_numeric("flag_score", [1, 1, 1], [2, 2, 2])
        self.assertEqual(result.severity, Severity.CRITICAL)
        self.assertEqual(result.mean_shift_pooled_std, math.inf)
        self.assertEqual(result.to_dict()["mean_shift_pooled_std"], "inf")

    def test_std_ratio(self):
        result = compare_numeric("x", [0, 2], [0, 4])
        self.assertAlmostEqual(result.std_ratio, 2.0)
        constant = compare_numeric("x", [1, 1], [1, 1])
        self.assertEqual(constant.std_ratio, 1.0)


class TestCompareCategorical(unittest.TestCase):
    def test_identical_feature_is_stable(self):
        data = ["a", "b"] * 25
        result = compare_categorical("device", data, list(data))
        self.assertEqual(result.severity, Severity.STABLE)
        self.assertEqual(result.new_categories, ())

    def test_unseen_category_reported(self):
        result = compare_categorical(
            "channel", ["organic", "ads"] * 20, ["organic", "partner"] * 20
        )
        self.assertIn("partner", result.new_categories)
        self.assertIn("ads", result.missing_categories)
        self.assertEqual(result.severity, Severity.CRITICAL)

    def test_largest_category_shift(self):
        result = compare_categorical(
            "device", ["a", "a", "b", "b"], ["a", "b", "b", "b"]
        )
        category, change = result.largest_category_shift
        self.assertIn(category, ("a", "b"))
        self.assertAlmostEqual(abs(change), 0.25)


class TestDriftMonitor(unittest.TestCase):
    def test_mixed_features_sorted_worst_first(self):
        reference = {
            "stable_age": [float(i) for i in range(100)],
            "shifted_amount": [float(i) for i in range(100)],
            "device": ["mobile", "desktop"] * 50,
        }
        current = {
            "stable_age": [float(i) for i in range(100)],
            "shifted_amount": [float(i) + 90 for i in range(100)],
            "device": ["mobile", "desktop"] * 50,
        }
        report = DriftMonitor().compare(reference, current)
        self.assertEqual(report.features[0].name, "shifted_amount")
        self.assertEqual(report.overall_severity, Severity.CRITICAL)
        self.assertEqual(
            report.summary_counts(),
            {"stable": 2, "warning": 0, "critical": 1},
        )
        self.assertEqual(
            [f.name for f in report.alerting_features], ["shifted_amount"]
        )

    def test_feature_mismatch_rejected(self):
        monitor = DriftMonitor()
        with self.assertRaises(ValueError):
            monitor.compare({"a": [1, 2]}, {"a": [1, 2], "b": [3, 4]})
        with self.assertRaises(ValueError):
            monitor.compare({"a": [1, 2], "b": [3, 4]}, {"a": [1, 2]})

    def test_empty_reference_rejected(self):
        with self.assertRaises(ValueError):
            DriftMonitor().compare({}, {})

    def test_mixed_type_feature_rejected(self):
        with self.assertRaises(TypeError):
            DriftMonitor().compare({"x": [1, "a"]}, {"x": [2, "b"]})

    def test_declared_categorical_for_numeric_codes(self):
        report = DriftMonitor().compare(
            {"tier": [1, 1, 2, 2]},
            {"tier": [1, 2, 2, 2]},
            feature_types={"tier": "categorical"},
        )
        self.assertEqual(report.features[0].kind, "categorical")

    def test_invalid_feature_type_rejected(self):
        with self.assertRaises(ValueError):
            DriftMonitor().compare(
                {"x": [1, 2]}, {"x": [1, 2]}, feature_types={"x": "text"}
            )
        with self.assertRaises(ValueError):
            DriftMonitor().compare(
                {"x": [1, 2]}, {"x": [1, 2]}, feature_types={"nope": "numeric"}
            )

    def test_invalid_monitor_config_rejected(self):
        with self.assertRaises(ValueError):
            DriftMonitor(bins=1)
        with self.assertRaises(ValueError):
            DriftMonitor(data_label="  ")

    def test_report_renderings_contain_label_and_features(self):
        monitor = DriftMonitor(data_label="synthetic sample data (seeded)")
        report = monitor.compare(
            {"amount": [float(i) for i in range(50)], "device": ["a", "b"] * 25},
            {
                "amount": [float(i) + 60 for i in range(50)],
                "device": ["a", "c"] * 25,
            },
        )
        text = report.to_text()
        self.assertIn("synthetic sample data (seeded)", text)
        self.assertIn("amount", text)
        self.assertIn("CRITICAL", text)
        self.assertIn("new categories in current: 'c'", text)

        markdown = report.to_markdown()
        self.assertIn("| amount | numeric | critical |", markdown)
        self.assertIn("synthetic sample data (seeded)", markdown)

        parsed = json.loads(report.to_json())
        self.assertEqual(parsed["data_label"], "synthetic sample data (seeded)")
        self.assertEqual(parsed["overall_severity"], "critical")
        self.assertEqual(len(parsed["features"]), 2)
        device = next(f for f in parsed["features"] if f["name"] == "device")
        self.assertEqual(device["new_categories"], ["c"])
        self.assertIn("thresholds", parsed)


if __name__ == "__main__":
    unittest.main()
