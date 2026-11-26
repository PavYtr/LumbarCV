import unittest

import numpy as np

from tools.analyze_signed_max_abs_shifts import LEVELS, select_signed_max_abs


class SignedMaximumTests(unittest.TestCase):
    def select(self, values):
        return select_signed_max_abs(dict(zip(LEVELS, values)))

    def test_preserves_sign_of_largest_magnitude(self):
        self.assertEqual(self.select([-.20, .10, -.05, .03, -.08]), (-.20, 'L1_L2'))
        self.assertEqual(self.select([-.20, .30, -.05, .03, -.08]), (.30, 'L2_L3'))

    def test_all_negative_selects_most_negative(self):
        self.assertEqual(self.select([-.1, -.2, -.3, -.4, -.5]), (-.5, 'L5_S1'))

    def test_equal_magnitudes_use_first_level(self):
        self.assertEqual(self.select([-.2, .2, 0, 0, 0]), (-.2, 'L1_L2'))

    def test_invalid_pairs_are_ignored(self):
        self.assertEqual(self.select([np.nan, -.2, np.inf, 0, 0]), (-.2, 'L2_L3'))
        value, level = self.select([np.nan] * 5)
        self.assertTrue(np.isnan(value))
        self.assertIsNone(level)


if __name__ == '__main__':
    unittest.main()
