import math
import unittest

from compcrc.search import search_threshold


class SearchTests(unittest.TestCase):
    def test_five_selection_rules_and_feasibility(self):
        # 0/.2 accept an error and fail; .6/.7 accept two correct samples;
        # .9 accepts one correct sample, 1 rejects all.
        expected = {"max_coverage": 0.7, "min_threshold": 0.6,
                    "max_threshold": 1, "balanced": 0.6, "cost_sensitive": 0.6}
        for prefer, threshold in expected.items():
            with self.subTest(prefer=prefer):
                result = search_threshold([0.2, 0.8, 0.9], [1, 0, 0], [1] * 3,
                                          0.3, prefer, [0, 0.2, 0.6, 0.7, 0.9, 1])
                self.assertEqual(result.selected.threshold, threshold)
                self.assertEqual(len(result.evaluations), 6)
                self.assertFalse(result.evaluations[0].crc.certified)
                self.assertTrue(result.selected.crc.certified)
                if prefer == 'balanced':
                    self.assertEqual(result.selected.coverage, 2 / 3)
                    self.assertEqual(result.selected.unnecessary_rate, 0)

    def test_default_grid_keeps_repeated_endpoints_and_confidence_one(self):
        result = search_threshold([0, 1, 1], [0, 0, 0], [1] * 3, 1)
        self.assertEqual([e.threshold for e in result.evaluations], [0, 0, 1, 1])
        self.assertEqual(result.evaluations[-1].accepted_count, 2)

    def test_no_feasible_and_explicit_reject_all(self):
        result = search_threshold([1], [1], [1], 0.5)
        self.assertIsNone(result.selected)
        self.assertEqual(len(result.evaluations), 3)
        result = search_threshold([1], [1], [1], 0.5, grid=[1.1])
        self.assertEqual(result.selected.accepted_count, 0)
        below = search_threshold([1], [1], [1], math.nextafter(0.5, 0), grid=[1.1])
        self.assertIsNone(below.selected)

    def test_ties_keep_original_candidate(self):
        for prefer in ('balanced', 'cost_sensitive', 'max_coverage',
                       'max_threshold', 'min_threshold'):
            result = search_threshold([0.8], [0], [1], 1, prefer, [0.5, 0.5])
            self.assertIs(result.selected, result.evaluations[0])

    def test_invalid_arguments_even_with_no_feasible_candidates(self):
        for kwargs in ({'prefer': 'unknown'}, {'grid': []}, {'grid': [math.nan]},
                       {'grid': [math.inf]}, {'grid': ['0.5']}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                search_threshold([0.5], [0], [1], 0, **kwargs)
