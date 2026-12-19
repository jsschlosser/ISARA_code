import unittest

import numpy as np

from External_Closure_Study import _profile_axis_limits, _profile_pair_groups


class ProfilePairGroupTests(unittest.TestCase):
    def test_groups_all_finite_pairs_by_count_for_each_profile(self):
        x = np.array([
            [1, 2, np.nan, 4],
            [5, 6, 7, np.nan],
            [0, np.inf, np.nan, np.nan],
            [np.nan, np.nan, np.nan, np.nan],
        ])
        y = np.array([
            [10, 20, 30, np.nan],
            [50, 60, 70, 80],
            [0, 90, 90, 90],
            [1, 1, 1, 1],
        ])
        xerr = np.full(x.shape, 0.1)
        yerr = np.full(x.shape, 0.2)
        low, high = _profile_pair_groups(x, y, xerr, yerr, np.ones(x.shape, dtype=bool))
        np.testing.assert_array_equal(low[0], [1, 2, 0])
        np.testing.assert_array_equal(low[1], [10, 20, 0])
        np.testing.assert_array_equal(high[0], [5, 6, 7])
        np.testing.assert_array_equal(high[1], [50, 60, 70])
        np.testing.assert_array_equal(low[2], [0.1, 0.1, 0.1])
        np.testing.assert_array_equal(high[3], [0.2, 0.2, 0.2])

    def test_rejects_mismatched_uncertainty_shapes(self):
        with self.assertRaises(ValueError):
            _profile_pair_groups(np.ones((2, 3)), np.ones((2, 3)),
                                 np.ones((2, 2)), np.ones((2, 3)),
                                 np.ones((2, 3), dtype=bool))

    def test_extinction_eligibility_filters_before_counting_profiles(self):
        x = np.arange(8).reshape(2, 4)
        y = x + 10
        isara_extinction = np.array([[0, 1, np.nan, 3], [1, 2, 3, 4]])
        hsrl_extinction = np.array([[0, np.inf, 2, 3], [1, 2, 3, np.nan]])
        eligible = np.isfinite(isara_extinction) & np.isfinite(hsrl_extinction)
        low, high = _profile_pair_groups(x, y, np.ones_like(x), np.ones_like(y), eligible)
        np.testing.assert_array_equal(low[0], [0, 3])
        np.testing.assert_array_equal(high[0], [4, 5, 6])

    def test_rejects_invalid_eligibility(self):
        values = np.ones((2, 3))
        for eligible in (np.ones((2, 2), dtype=bool), np.ones((2, 3))):
            with self.assertRaises(ValueError):
                _profile_pair_groups(values, values, values, values, eligible)

    def test_outliers_expand_axes_without_discarding_small_negative_values(self):
        ticks = np.array([0, 100, 200, 300])
        self.assertEqual(_profile_axis_limits(np.array([-1, 200]), ticks), (-1, 300, False))
        self.assertEqual(_profile_axis_limits(np.array([-1, 56000]), ticks), (-1, 56000, True))
        self.assertEqual(_profile_axis_limits(np.array([-1000, 50]), ticks), (-1000, 300, True))


if __name__ == "__main__":
    unittest.main()
