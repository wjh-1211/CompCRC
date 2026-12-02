import math
import unittest

from compcrc.stage import evaluate_stage


class StageTests(unittest.TestCase):
    def test_complete_denominator_and_diagnostics(self):
        result = evaluate_stage([0.8] * 10 + [0.2] * 90,
                                [1, 1] + [0] * 98,
                                [True] * 20 + [False] * 80, 0.8, 0.05)
        self.assertEqual(result.reach_count, 20)
        self.assertEqual(result.accepted_count, 10)
        self.assertEqual(result.accepted_error_count, 2)
        self.assertEqual(result.crc.sample_count, 100)
        self.assertEqual(result.crc.empirical_risk, 0.02)
        self.assertEqual(result.crc.corrected_risk, 3 / 101)
        self.assertEqual(result.coverage, 0.1)
        self.assertEqual(result.unnecessary_rate, 0.1)
        self.assertEqual(result.conditional_error_rate, 0.2)
        self.assertTrue(result.crc.certified)

    def test_no_acceptance_and_no_reach_still_have_correction(self):
        for reach, threshold, unnecessary in (([1, 1], 1.1, 0.5), ([0, 0], 0, 0)):
            with self.subTest(reach=reach):
                result = evaluate_stage([1, 0], [0, 1], reach, threshold, 0)
                self.assertEqual(result.accepted_count, 0)
                self.assertIsNone(result.conditional_error_rate)
                self.assertEqual(result.unnecessary_rate, unnecessary)
                self.assertEqual(result.crc.corrected_risk, 1 / 3)
                self.assertFalse(result.crc.certified)

    def test_invalid_inputs_including_unreached_values(self):
        cases = [([], [], [], 0.5, 0.1),
                 ([0.5], [0, 1], [1], 0.5, 0.1),
                 ([math.nan], [0], [0], 0.5, 0.1),
                 ([1.1], [0], [0], 0.5, 0.1),
                 ([0.5], [2], [1], 0.5, 0.1),
                 ([0.5], [0], [0.5], 0.5, 0.1),
                 ([0.5], ["0"], [1], 0.5, 0.1),
                 ([0.5], [0], [1], math.inf, 0.1),
                 ([0.5], [0], [1], 0.5, -0.1)]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                evaluate_stage(*args)
