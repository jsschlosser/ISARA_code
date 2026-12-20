import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import External_Consistency_Procedure as procedure


class _Tree:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=float)


class FineAodQualityTests(unittest.TestCase):
    def test_requires_total_aod_and_fine_fraction_at_both_shared_wavelengths(self):
        total_aod = np.array(
            [
                [0.10, 0.10],
                [0.10, 0.10],
                [0.08, 0.10],
                [0.10, 0.10],
            ]
        )
        fine_aod = np.array(
            [
                [0.095, 0.095],
                [0.095, 0.094],
                [0.076, 0.095],
                [np.nan, 0.095],
            ]
        )

        np.testing.assert_array_equal(
            procedure._fine_aod_quality_mask(total_aod, fine_aod),
            [True, False, False, False],
        )

    def test_selects_only_fine_dominated_rsp_and_aod_qualified_hsrl(self):
        rsp_tree = _Tree([[0, 0], [1, 0], [2, 0]])
        hsrl_tree = _Tree([[0, 0], [1, 0], [2, 0]])
        is_tree = _Tree([[0, 0]])
        rsp_total_aod = np.array([[0.20, 0.12], [0.20, 0.12], [0.07, 0.05]])
        rsp_fine_aod = np.array([[0.18, 0.108], [0.19, 0.114], [0.067, 0.048]])
        hsrl_total_aod = np.array([[0.07, 0.12], [0.20, 0.12], [0.20, 0.12]])

        rsp_points, hsrl_points = procedure._select_aod_consistent_matches(
            [np.array([0, 1, 2])],
            [np.array([0, 1, 2])],
            rsp_tree,
            hsrl_tree,
            is_tree,
            rsp_total_aod,
            rsp_fine_aod,
            hsrl_total_aod,
            np.array([0.1, 0.1, 0.1]),
            0.04,
        )

        np.testing.assert_array_equal(rsp_points, [1])
        np.testing.assert_array_equal(hsrl_points, [1])

    def test_returns_no_match_when_no_rsp_candidate_meets_fine_fraction(self):
        tree = _Tree([[0, 0]])

        rsp_points, hsrl_points = procedure._select_aod_consistent_matches(
            [np.array([0])],
            [np.array([0])],
            tree,
            tree,
            tree,
            np.array([[0.20, 0.12]]),
            np.array([[0.18, 0.10]]),
            np.array([[0.20, 0.12]]),
            np.array([0.1]),
            0.04,
        )

        self.assertEqual(len(rsp_points), 0)
        self.assertEqual(len(hsrl_points), 0)


class RspModeAvailabilityTests(unittest.TestCase):
    def test_ignores_optional_component_modes_missing_from_rsp_file(self):
        indices = procedure._available_rsp_component_indices(
            {
                "aerosol_reff_fine": np.array([0.1]),
                "aerosol_reff_coarse": np.array([1.0]),
            },
            ["fine", "coarse", "dust", "total"],
        )

        self.assertEqual(indices, [0, 1])

    def test_requires_at_least_one_supported_component_mode(self):
        with self.assertRaisesRegex(ValueError, "no supported aerosol component"):
            procedure._available_rsp_component_indices({}, ["fine", "coarse", "total"])


class HsrlLdrTests(unittest.TestCase):
    def test_cloud_screen_keeps_unknown_and_legacy_samples(self):
        indices = np.array([0, 1, 2])
        selected = procedure._cloud_screened_leg_indices(
            indices, {"cloud_screen_flag": np.array([0, 1, 2])}, 3
        )
        np.testing.assert_array_equal(selected, [0, 2])
        np.testing.assert_array_equal(procedure._cloud_screened_leg_indices(indices, {}, 3), indices)
        with self.assertRaises(ValueError):
            procedure._cloud_screened_leg_indices(indices, {"cloud_screen_flag": [0, 1, np.nan]}, 3)

    def test_negative_lidar_ratios_are_removed_before_averaging(self):
        ratios = procedure._nonnegative_lidar_ratio(
            np.array([[-10.0, 20.0], [30.0, np.inf], [0.0, np.nan]])
        )
        np.testing.assert_allclose(np.nanmean(ratios, axis=0), [15, 20])
        self.assertTrue(np.isnan(ratios[0, 0]))
        masked = procedure._nonnegative_lidar_ratio(np.ma.array([10.0], mask=[True]))
        self.assertTrue(np.isnan(masked[0]))

    def test_in_situ_and_hsrl_share_lower_edge_bins(self):
        indices = procedure._altitude_bin_indices(
            np.array([-1, 0, 149.9, 150, 299.9, 300]), [0, 150, 300]
        )
        np.testing.assert_array_equal(indices, [-1, 0, 0, 1, 1, 2])

    def test_extinction_weighted_bins_ignore_invalid_pairs_and_nonpositive_weights(self):
        altitudes = np.array([50, 100, 200])
        ldr = np.array([
            [[0.1, 0.4], [0.3, np.nan], [0.9, 0.5]],
            [[0.5, 0.2], [np.nan, 0.1], [0.7, 0.3]],
        ])
        extinction = np.array([
            [[1, 2], [3, 10], [0, -1]],
            [[2, 1], [9, np.nan], [np.nan, 0]],
        ])
        stats, weights = procedure._rebin_extinction_weighted_ldr(
            altitudes, ldr, extinction, [0, 150, 300],
        )
        self.assertAlmostEqual(stats[0, 0, 0], (0.1 + 0.9 + 1.0) / 6)
        self.assertAlmostEqual(stats[0, 1, 0], (0.8 + 0.2) / 3)
        self.assertAlmostEqual(stats[0, 0, 1], np.sqrt((0.78 - 4 / 6) / (6 - 14 / 6)))
        np.testing.assert_array_equal(weights[0], [6, 3])
        self.assertTrue(np.all(np.isnan(stats[1])))
        np.testing.assert_array_equal(weights[1], [0, 0])

    def test_single_valid_point_has_mean_but_no_sample_spread(self):
        stats, weights = procedure._rebin_extinction_weighted_ldr(
            [50], np.array([[[0.12]]]), np.array([[[2.0]]]), [0, 100],
        )
        self.assertAlmostEqual(stats[0, 0, 0], 0.12)
        self.assertTrue(np.isnan(stats[0, 0, 1]))
        self.assertEqual(weights[0, 0], 2)

    def test_profile_plots_mean_not_sample_spread(self):
        fig, ax = plt.subplots()
        try:
            stats = np.array([[[0.12, 0.03]], [[0.20, 0.04]]])
            insitu = np.array([[[0.08, 0.02]], [[0.10, 0.01]]])
            procedure._plot_ldr_profiles(
                ax, stats, insitu, [1, 2], 1, [532], ["g"], ["y"]
            )
            labels = {text.get_text() for text in ax.get_legend().get_texts()}
            self.assertEqual(labels, {"HSRL-2 532", "ISARA 532"})
            plotted = {line.get_label(): line.get_xdata() for line in ax.lines}
            np.testing.assert_allclose(plotted["HSRL-2 532"], [0.12, 0.20])
            np.testing.assert_allclose(plotted["ISARA 532"], [0.08, 0.10])
            markers = {line.get_label(): line.get_marker() for line in ax.lines}
            self.assertEqual(markers["HSRL-2 532"], "D")
            self.assertEqual(markers["ISARA 532"], "o")
            np.testing.assert_allclose(ax.collections[0].get_segments()[0][:, 0], [0.09, 0.15])
        finally:
            plt.close(fig)


class AccumulationVarianceProfileTests(unittest.TestCase):
    def test_plots_accumulation_not_fine_and_labels_rsp_fine(self):
        veff = np.array([[[0.4, 0.01], [0.2, 0.02]], [[0.5, 0.01], [0.3, 0.02]]])
        fig, ax = plt.subplots()
        try:
            procedure._plot_accumulation_veff(ax, veff, [1, 2], 1, 0.25, 0.03)
            labels = {text.get_text() for text in ax.get_legend().get_texts()}
            self.assertEqual(labels, {"ISARA accumulation", "RSP fine"})
            np.testing.assert_allclose(ax.lines[1].get_xdata(), [0.2, 0.3])
        finally:
            plt.close(fig)


class ProfilePlotThresholdTests(unittest.TestCase):
    def test_requires_more_than_five_finite_paired_extinction_bins(self):
        insitu = np.array([1, 2, 3, 4, 5, 6, np.inf, np.nan])
        hsrl = np.array([1, 2, 3, 4, 5, np.nan, 7, 8])
        self.assertFalse(procedure._plot_profile_has_enough_pairs(insitu, hsrl))
        hsrl[5] = 6
        self.assertTrue(procedure._plot_profile_has_enough_pairs(insitu, hsrl))


class CoarseExtinctionFractionTests(unittest.TestCase):
    def test_uses_coarse_and_total_at_532_and_handles_missing_total(self):
        ext = np.full((3, 3, 3, 2), np.nan)
        ext[0, 0, 1, 0], ext[0, 0, 2, 0] = 50, 10
        ext[0, 1, 1] = [10, 2]
        ext[0, 2, 1] = [50, 5]
        ext[1, 1, 1], ext[1, 2, 1] = [0, 1], [20, 2]
        ext[2, 1, 1], ext[2, 2, 1] = [1, 1], [0, 0]
        result = procedure._coarse_extinction_fraction(ext)
        np.testing.assert_allclose(result[:2, 0], [0.2, 0])
        np.testing.assert_allclose(result[:2, 1], [np.hypot(2 / 50, 0.2 * 5 / 50), 0.05])
        self.assertTrue(np.all(np.isnan(result[2])))


class ExtinctionComponentProfileTests(unittest.TestCase):
    def test_plots_only_selected_coarse_model_at_each_altitude(self):
        ext = np.zeros((3, 3, 3, 2))
        ext[:, 1, :, 0] = np.array([1, 2, 3])[:, None]
        ext[:, 2, :, 0] = np.array([10, 20, 30])[:, None]
        accumulation = np.zeros((3, 3, 2))
        accumulation[:, :, 0] = np.array([4, 5, 6])[:, None]
        bsc = ext * 0.1
        bsc[:, 0, :, 0] = np.array([0.7, 0.8, 0.9])[:, None]
        accumulation_bsc = accumulation * 0.1
        fig = procedure._plot_extinction_components(
            ext, accumulation, bsc, accumulation_bsc,
            np.array([0]), np.array([1]), [1, 2, 3], [355, 532, 1064]
        )
        try:
            ax = fig.axes[1]
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), [1])
            np.testing.assert_array_equal(ax.lines[1].get_xdata(), [2])
            np.testing.assert_array_equal(ax.lines[2].get_xdata(), [3])
            np.testing.assert_array_equal(ax.lines[3].get_xdata(), [4, 5, 6])
            np.testing.assert_array_equal(ax.lines[4].get_xdata(), [10, 20, 30])
            ax = fig.axes[4]
            np.testing.assert_allclose(ax.lines[0].get_xdata(), [0.1])
            np.testing.assert_allclose(ax.lines[1].get_xdata(), [0.2])
            np.testing.assert_allclose(ax.lines[2].get_xdata(), [0.3])
            np.testing.assert_allclose(ax.lines[3].get_xdata(), [0.7, 0.8, 0.9])
            np.testing.assert_allclose(ax.lines[4].get_xdata(), [0.4, 0.5, 0.6])
            np.testing.assert_allclose(ax.lines[5].get_xdata(), [1, 2, 3])
        finally:
            plt.close(fig)


class EffectiveRadiusProfileTests(unittest.TestCase):
    def test_plots_both_in_situ_modes_and_rsp_with_unclipped_uncertainties(self):
        reff = np.array([
            [[0.08, 0.01], [1.2, 0.1], [0.12, 0.02]],
            [[0.10, 0.01], [1.3, 0.1], [0.14, 0.03]],
        ])
        fig, ax = plt.subplots()
        try:
            procedure._plot_fine_accumulation_reff(
                ax, reff, np.array([0.3, 0.6]), 1.5, 0.25, 0.04
            )
            labels = {text.get_text() for text in ax.get_legend().get_texts()}
            self.assertEqual(labels, {"In-situ fine", "In-situ accumulation", "RSP fine"})
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0.08, 0.10])
            np.testing.assert_array_equal(ax.lines[3].get_xdata(), [0.12, 0.14])
            self.assertGreaterEqual(ax.get_xlim()[1], 0.29)
            self.assertEqual(ax.get_xlim()[0], 0)
        finally:
            plt.close(fig)

    def test_plots_accumulation_without_rsp(self):
        reff = np.full((2, 3, 2), np.nan)
        reff[:, -1, 0] = [0.12, 0.14]
        reff[:, -1, 1] = [0.01, 0.02]
        fig, ax = plt.subplots()
        try:
            procedure._plot_fine_accumulation_reff(ax, reff, [0.3, 0.6], 1)
            labels = {text.get_text() for text in ax.get_legend().get_texts()}
            self.assertIn("In-situ accumulation", labels)
            self.assertNotIn("RSP fine", labels)
            self.assertGreaterEqual(ax.get_xlim()[1], 0.2)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
