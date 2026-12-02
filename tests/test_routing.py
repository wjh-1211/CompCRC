import math
import unittest

from compcrc.routing import route_cascade


class RoutingTests(unittest.TestCase):
    def test_arrival_eligibility_acceptance_and_terminal(self):
        # samples: L1 accepts, L2 accepts, L3 accepts, no stage accepts.
        raw = [[0.5, 0.9, 0.1, 0.9], [1, 0.5, 0.9, 0.1], [1, 1, 0.5, 0.9]]
        crc = [[0.5, 0.1, 0.9, 0.1], [1, 0.5, 0.1, 0.9], [1, 1, 0.5, 0.1]]
        result = route_cascade(raw, crc, [0.5] * 3, [0.5] * 3)
        self.assertEqual(result.arrive, ((True, True, True, True),
                                         (False, True, True, True),
                                         (False, False, True, True)))
        self.assertEqual(result.eligible, ((True, True, False, True),
                                           (False, True, True, False),
                                           (False, False, True, True)))
        self.assertEqual(result.accept, ((True, False, False, False),
                                         (False, True, False, False),
                                         (False, False, True, False)))
        self.assertEqual(result.terminal, (False, False, False, True))
        for i in range(4):
            self.assertEqual(sum(stage[i] for stage in result.accept) + result.terminal[i], 1)

    def test_invalid_dimensions_values_and_thresholds(self):
        valid = [[0.5], [0.5], [0.5]]
        for raw, crc, tau, thresholds in (
            (valid[:2], valid, [0.5] * 3, [0.5] * 3),
            ([[], [], []], valid, [0.5] * 3, [0.5] * 3),
            ([[0.5, 0.5], [0.5], [0.5]], valid, [0.5] * 3, [0.5] * 3),
            (valid, [[math.nan], [0.5], [0.5]], [0.5] * 3, [0.5] * 3),
            (valid, valid, [0.5] * 2, [0.5] * 3),
            (valid, valid, [0.5] * 3, [math.inf] * 3),
        ):
            with self.subTest(raw=raw, tau=tau), self.assertRaises(ValueError):
                route_cascade(raw, crc, tau, thresholds)
