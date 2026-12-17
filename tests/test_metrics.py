"""Tests for drift_monitor.metrics, including hand-computed examples."""

import math
import unittest

from drift_monitor.metrics import (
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


class TestMeanAndStd(unittest.TestCase):
    def test_mean(self):
        self.assertAlmostEqual(mean([1, 2, 3, 4]), 2.5)
        self.assertEqual(mean([7]), 7.0)

    def test_std_dev_population(self):
        # Population std of [2, 4, 4, 4, 5, 5, 7, 9] is exactly 2.
        self.assertAlmostEqual(std_dev([2, 4, 4, 4, 5, 5, 7, 9]), 2.0)
        self.assertEqual(std_dev([3, 3, 3]), 0.0)
        self.assertEqual(std_dev([3]), 0.0)

    def test_empty_window_rejected(self):
        with self.assertRaises(ValueError):
            mean([])
        with self.assertRaises(ValueError):
            std_dev([])

    def test_non_numeric_and_bool_rejected(self):
        with self.assertRaises(TypeError):
            mean([1, "two", 3])
        with self.assertRaises(TypeError):
            mean([True, False])

    def test_nan_and_inf_rejected(self):
        with self.assertRaises(ValueError):
            mean([1.0, math.nan])
        with self.assertRaises(ValueError):
            std_dev([1.0, math.inf])


class TestPooledShift(unittest.TestCase):
    def test_identical_windows_zero_shift(self):
        self.assertEqual(mean_shift_in_pooled_std([1, 2, 3], [1, 2, 3]), 0.0)

    def test_hand_computed_shift(self):
        # ref [0, 2]: mean 1, sample var 2. cur [2, 4]: mean 3, sample var 2.
        # Pooled std = sqrt(2); shift = (3 - 1) / sqrt(2) = sqrt(2).
        self.assertAlmostEqual(pooled_std([0, 2], [2, 4]), math.sqrt(2))
        self.assertAlmostEqual(
            mean_shift_in_pooled_std([0, 2], [2, 4]), math.sqrt(2)
        )

    def test_negative_shift_sign(self):
        self.assertLess(mean_shift_in_pooled_std([2, 4], [0, 2]), 0.0)

    def test_constant_windows_same_value(self):
        self.assertEqual(mean_shift_in_pooled_std([5, 5], [5, 5, 5]), 0.0)
        self.assertEqual(pooled_std([5, 5], [5, 5]), 0.0)

    def test_constant_windows_different_value_is_signed_inf(self):
        self.assertEqual(mean_shift_in_pooled_std([5, 5], [6, 6]), math.inf)
        self.assertEqual(mean_shift_in_pooled_std([6, 6], [5, 5]), -math.inf)

    def test_single_value_windows(self):
        self.assertEqual(mean_shift_in_pooled_std([4], [4]), 0.0)
        self.assertEqual(mean_shift_in_pooled_std([4], [9]), math.inf)


class TestPsiFromProportions(unittest.TestCase):
    def test_identical_proportions_zero(self):
        self.assertEqual(psi_from_proportions([0.5, 0.5], [0.5, 0.5]), 0.0)

    def test_hand_computed_example(self):
        # (0.25-0.5)*ln(0.25/0.5) + (0.75-0.5)*ln(0.75/0.5)
        # = 0.25*ln(2) + 0.25*ln(1.5) = 0.2746530721670274...
        self.assertAlmostEqual(
            psi_from_proportions([0.5, 0.5], [0.25, 0.75]),
            0.27465307216702745,
            places=12,
        )

    def test_psi_is_non_negative_and_symmetric_in_swap(self):
        forward = psi_from_proportions([0.9, 0.1], [0.5, 0.5])
        backward = psi_from_proportions([0.5, 0.5], [0.9, 0.1])
        self.assertGreater(forward, 0.0)
        self.assertAlmostEqual(forward, backward)

    def test_zero_proportion_uses_epsilon_not_error(self):
        value = psi_from_proportions([1.0, 0.0], [0.5, 0.5])
        self.assertTrue(math.isfinite(value))
        self.assertGreater(value, 1.0)

    def test_invalid_proportions_rejected(self):
        with self.assertRaises(ValueError):
            psi_from_proportions([0.5, 0.5], [1.0])  # length mismatch
        with self.assertRaises(ValueError):
            psi_from_proportions([], [])  # empty
        with self.assertRaises(ValueError):
            psi_from_proportions([0.5, 0.6], [0.5, 0.5])  # does not sum to 1
        with self.assertRaises(ValueError):
            psi_from_proportions([1.5, -0.5], [0.5, 0.5])  # negative
        with self.assertRaises(ValueError):
            psi_from_proportions([0.5, 0.5], [0.5, 0.5], epsilon=0)


class TestPsiNumeric(unittest.TestCase):
    def test_identical_distributions_near_zero(self):
        data = list(range(100))
        self.assertAlmostEqual(psi_numeric(data, list(data)), 0.0, places=12)

    def test_shifted_distribution_large_psi(self):
        reference = [float(i) for i in range(100)]
        current = [float(i) + 50 for i in range(100)]
        self.assertGreater(psi_numeric(reference, current), 0.25)

    def test_constant_reference_same_constant(self):
        self.assertEqual(psi_numeric([5, 5, 5], [5, 5]), 0.0)

    def test_constant_reference_moved_current(self):
        self.assertGreater(psi_numeric([5, 5, 5], [5, 6, 6]), 0.25)

    def test_single_value_windows(self):
        self.assertEqual(psi_numeric([1], [1]), 0.0)
        self.assertGreater(psi_numeric([1], [2]), 0.25)

    def test_invalid_bins_rejected(self):
        with self.assertRaises(ValueError):
            psi_numeric([1, 2], [1, 2], bins=1)
        with self.assertRaises(ValueError):
            psi_numeric([1, 2], [1, 2], bins=2.5)

    def test_empty_window_rejected(self):
        with self.assertRaises(ValueError):
            psi_numeric([], [1, 2])
        with self.assertRaises(ValueError):
            psi_numeric([1, 2], [])


class TestKsStatistic(unittest.TestCase):
    def test_identical_samples_zero(self):
        self.assertEqual(ks_statistic([1, 2, 3], [3, 2, 1]), 0.0)

    def test_hand_computed_example(self):
        # ECDFs of [1,2,3] and [2,3,4] differ by 1/3 at x=1, 2, and 3.
        self.assertAlmostEqual(ks_statistic([1, 2, 3], [2, 3, 4]), 1 / 3)

    def test_disjoint_ranges_give_one(self):
        self.assertEqual(ks_statistic([1, 2], [3, 4]), 1.0)

    def test_ties_handled(self):
        # At x=1: 2/3 vs 1/3 -> 1/3. At x=2: 1 vs 1 -> 0.
        self.assertAlmostEqual(ks_statistic([1, 1, 2], [1, 2, 2]), 1 / 3)

    def test_single_values_and_empty(self):
        self.assertEqual(ks_statistic([1], [1]), 0.0)
        self.assertEqual(ks_statistic([1], [2]), 1.0)
        with self.assertRaises(ValueError):
            ks_statistic([], [1])


class TestCategoricalMetrics(unittest.TestCase):
    def test_identical_categorical_zero_drift(self):
        data = ["a", "b", "a", "c"]
        self.assertEqual(total_variation_distance(data, list(data)), 0.0)
        self.assertEqual(psi_categorical(data, list(data)), 0.0)

    def test_hand_computed_tvd(self):
        # ref shares a=0.5, b=0.5; cur shares a=0.25, b=0.75.
        # TVD = 0.5 * (|0.25-0.5| + |0.75-0.5|) = 0.25.
        reference = ["a", "a", "b", "b"]
        current = ["a", "b", "b", "b"]
        self.assertAlmostEqual(
            total_variation_distance(reference, current), 0.25
        )

    def test_disjoint_categories_tvd_one(self):
        self.assertEqual(total_variation_distance(["a"], ["b"]), 1.0)

    def test_unseen_and_missing_categories(self):
        new, missing = unseen_categories(["a", "b"], ["b", "c"])
        self.assertEqual(new, ["c"])
        self.assertEqual(missing, ["a"])

    def test_proportions_cover_union(self):
        proportions = categorical_proportions(["a", "b"], ["b", "c"])
        self.assertEqual(proportions["a"], (0.5, 0.0))
        self.assertEqual(proportions["c"], (0.0, 0.5))

    def test_categorical_psi_hand_example(self):
        # Same shares as the PSI-from-proportions hand example.
        reference = ["a", "b"]
        current = ["a", "b", "b", "b"]
        self.assertAlmostEqual(
            psi_categorical(reference, current), 0.27465307216702745, places=12
        )

    def test_invalid_categorical_input(self):
        with self.assertRaises(ValueError):
            total_variation_distance([], ["a"])
        with self.assertRaises(ValueError):
            total_variation_distance(["a", None], ["a"])
        with self.assertRaises(TypeError):
            total_variation_distance([["a"]], ["a"])


if __name__ == "__main__":
    unittest.main()
