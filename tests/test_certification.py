from dataclasses import FrozenInstanceError, asdict
import math
import unittest

from compcrc.certification import FrozenPolicy, StageData, certify_cascade


def data(n, error_count=0):
    return StageData([[1] * n for _ in range(3)],
                     [[0.5] * n for _ in range(3)],
                     [1] * error_count + [0] * (n - error_count))


class CertificationTests(unittest.TestCase):
    def test_each_stage_uses_its_own_set_errors_and_confidence_column(self):
        policy = FrozenPolicy([0.5] * 3, [0.8] * 3, [0.1] * 3, 0.3)
        sets = []
        for k, n in enumerate((40, 50, 60)):
            crc = [[0.1] * n for _ in range(3)]
            crc[k] = [0.9] * n
            sets.append(StageData([[1] * n for _ in range(3)], crc,
                                  [1] * (k + 1) + [0] * (n - k - 1)))
        result = certify_cascade(policy, d1=sets[0], d2=sets[1], d3=sets[2])
        self.assertEqual([s.accepted_count for s in result.stages], [40, 50, 60])
        self.assertEqual([s.accepted_error_count for s in result.stages], [1, 2, 3])
        self.assertEqual([s.crc.corrected_risk for s in result.stages],
                         [2 / 41, 3 / 51, 4 / 61])
        self.assertTrue(result.all_certified)

    def test_separate_stage_sets_and_unchanged_policy(self):
        policy = FrozenPolicy([0] * 3, [0.5] * 3, [0.05] * 3, 0.15)
        before = asdict(policy)
        result = certify_cascade(policy, d1=data(100, 2), d2=data(50), d3=data(25))
        self.assertTrue(result.all_certified)
        self.assertEqual([s.crc.sample_count for s in result.stages], [100, 50, 25])
        self.assertEqual([s.crc.corrected_risk for s in result.stages], [3 / 101, 1 / 51, 1 / 26])
        self.assertEqual([s.reach_count for s in result.stages], [100, 0, 0])
        self.assertEqual(asdict(policy), before)
        with self.assertRaises(FrozenInstanceError):
            policy.thresholds = (0, 0, 0)

    def test_local_failure_even_when_risk_sum_below_global_budget(self):
        policy = FrozenPolicy([0] * 3, [0.5] * 3, [0.01, 0.1, 0.1], 0.3)
        result = certify_cascade(policy, d1=data(100, 2), d2=data(100), d3=data(100))
        self.assertLess(result.corrected_risk_sum, policy.global_budget)
        self.assertFalse(result.stages[0].crc.certified)
        self.assertFalse(result.all_certified)

    def test_no_reach_does_not_imply_certified(self):
        policy = FrozenPolicy([0] * 3, [0.5] * 3, [0.1, 0, 0.1], 0.2)
        result = certify_cascade(policy, d1=data(20), d2=data(20), d3=data(20))
        self.assertEqual(result.stages[1].reach_count, 0)
        self.assertEqual(result.stages[1].crc.corrected_risk, 1 / 21)
        self.assertFalse(result.all_certified)

    def test_budget_sum_rounding_only_and_no_stage_tolerance(self):
        policy = FrozenPolicy([0] * 3, [0.5] * 3, [0.1, 0.2, 0], 0.3)
        self.assertEqual(policy.global_budget, 0.3)
        boundary = 1 / 21
        policy = FrozenPolicy([0] * 3, [0.5] * 3,
                              [0.1, math.nextafter(boundary, 0), 0.1], 0.3)
        self.assertFalse(certify_cascade(policy, d1=data(20), d2=data(20), d3=data(20))
                         .stages[1].crc.certified)

    def test_policy_copies_mutable_configuration(self):
        thresholds = [0.5] * 3
        budgets = [0.1] * 3
        policy = FrozenPolicy([0] * 3, thresholds, budgets, 0.3)
        thresholds[0] = 1.1
        budgets[0] = 0
        self.assertEqual(policy.thresholds, (0.5,) * 3)
        self.assertEqual(policy.local_budgets, (0.1,) * 3)

    def test_invalid_configuration_and_data(self):
        for budgets, global_budget in (([0.1] * 2, 0.3), ([-0.1, 0.1, 0.1], 0.3),
                                       ([math.nan, 0, 0], 0.3), ([0.2] * 3, 0.3),
                                       ([0.1] * 3, math.inf), ([0.1] * 3, -1)):
            with self.subTest(budgets=budgets), self.assertRaises(ValueError):
                FrozenPolicy([0] * 3, [0.5] * 3, budgets, global_budget)
        policy = FrozenPolicy([0] * 3, [0.5] * 3, [0.1] * 3, 0.3)
        for bad in (data(0), StageData([[1]] * 3, [[1]] * 3, [0, 0])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                certify_cascade(policy, d1=bad, d2=data(20), d3=data(20))
