"""Hand-computable CRC formula, denominator, and input boundary checks."""

import math
import unittest

from compcrc.crc import CRCResult, certify


class CRCTest(unittest.TestCase):
    def test_zero_losses(self):
        result = certify([0] * 100, 0.05)
        self.assertIsInstance(result, CRCResult)
        self.assertEqual(result.sample_count, 100)
        self.assertEqual(result.loss_sum, 0)
        self.assertEqual(result.empirical_risk, 0)
        self.assertEqual(result.corrected_risk, 1 / 101)
        self.assertEqual(result.risk_budget, 0.05)
        self.assertIs(result.certified, True)

    def test_binary_losses_keep_complete_denominator(self):
        result = certify([0] * 98 + [1, 1], 0.05)
        self.assertEqual(result.sample_count, 100)
        self.assertEqual(result.loss_sum, 2)
        self.assertEqual(result.empirical_risk, 0.02)
        self.assertEqual(result.corrected_risk, 3 / 101)
        self.assertIs(result.certified, True)

    def test_continuous_losses(self):
        result = certify((0, 0.25, 0.5, 1), 0.6)
        self.assertEqual(result.sample_count, 4)
        self.assertEqual(result.loss_sum, 1.75)
        self.assertEqual(result.empirical_risk, 0.4375)
        self.assertEqual(result.corrected_risk, 0.55)
        self.assertIs(result.certified, True)

    def test_budget_comparison_has_no_tolerance(self):
        boundary = 3 / 101
        for budget, expected in (
            (0.05, True),
            (boundary, True),
            (math.nextafter(boundary, 0), False),
        ):
            with self.subTest(budget=budget):
                result = certify([0] * 98 + [1, 1], budget)
                self.assertEqual(result.risk_budget, budget)
                self.assertIs(result.certified, expected)

    def test_single_sample(self):
        for loss in (0, 0.25, 1):
            with self.subTest(loss=loss):
                result = certify([loss], 1)
                self.assertEqual(result.sample_count, 1)
                self.assertEqual(result.loss_sum, loss)
                self.assertEqual(result.empirical_risk, loss)
                self.assertEqual(result.corrected_risk, (loss + 1) / 2)
                self.assertIs(result.certified, True)

    def test_all_one_losses_and_budget_endpoints(self):
        for losses in ([1] * 100, [0] * 100):
            for budget in (0, 1):
                with self.subTest(loss=losses[0], budget=budget):
                    result = certify(losses, budget)
                    self.assertIs(result.certified, budget == 1)
                    if losses[0] == 1:
                        self.assertEqual(result.empirical_risk, 1)
                        self.assertEqual(result.corrected_risk, 1)

    def test_empty_losses(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            certify([], 0.05)

    def test_invalid_loss_at_every_position(self):
        for invalid in (-0.01, 1.01, math.nan, math.inf, -math.inf):
            for index in range(3):
                losses = [0, 0, 0]
                losses[index] = invalid
                with self.subTest(invalid=invalid, index=index):
                    with self.assertRaisesRegex(ValueError, rf"losses\[{index}\]"):
                        certify(losses, 0.05)

    def test_invalid_budget(self):
        for budget in (-0.01, 1.01, math.nan, math.inf, -math.inf):
            with self.subTest(budget=budget):
                with self.assertRaisesRegex(ValueError, "alpha"):
                    certify([0, 1], budget)

    def test_non_numeric_and_non_vector_inputs(self):
        for losses in (None, 0.5, [[0], [1]], [0, "0.5"], [0, None]):
            with self.subTest(losses=losses):
                with self.assertRaises(ValueError):
                    certify(losses, 0.05)
        for budget in (None, "0.05", [0.05]):
            with self.subTest(budget=budget):
                with self.assertRaisesRegex(ValueError, "alpha"):
                    certify([0], budget)


if __name__ == "__main__":
    unittest.main()
