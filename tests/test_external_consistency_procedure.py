import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import External_Consistency_Procedure as procedure


class _Tree:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=float)


class CoarseSizeProfileTests(unittest.TestCase):
    def test_ambient_merge_keeps_grown_fine_values_in_cas_overlap(self):
        grid = np.array([0.5, 1., 1.1, 1.3, 1.6, 2.])
        fine = np.arange(18, dtype=float).reshape(6, 3)
        coarse = fine + 100
        merged = procedure._merge_ambient_size_distributions(
            grid, np.array([0.5, 1.3]), np.array([4., 1.]), fine, coarse,
        )
        np.testing.assert_array_equal(merged[:4], fine[:4])
        np.testing.assert_array_equal(merged[4:], coarse[4:])
        np.testing.assert_array_equal(fine, np.arange(18).reshape(6, 3))

    def test_plot_grid_resolves_growth_just_above_one_micrometre(self):
        grid = procedure.SIZE_PROFILE_DIAMETER_GRID
        self.assertTrue(np.any((grid > 1) & (grid < 1.01)))

    def test_ambient_merge_handles_missing_sources_per_sample(self):
        grid = np.array([0.5, 1., 1.2, 1.5])
        fine = np.full((4, 3), np.nan)
        coarse = np.full((4, 3), 5.)
        merged = procedure._merge_ambient_size_distributions(
            grid, np.array([np.nan, np.nan]), np.array([1., 2.]), fine, coarse,
        )
        self.assertTrue(np.isnan(merged[:2]).all())
        np.testing.assert_array_equal(merged[2:], coarse[2:])
        fine[:] = 2.
        coarse[:] = np.nan
        merged = procedure._merge_ambient_size_distributions(
            grid, np.array([0.5, 1.2]), np.array([1., 2.]), fine, coarse,
        )
        np.testing.assert_array_equal(merged[:3], fine[:3])
        self.assertTrue(np.isnan(merged[3]).all())

    def test_fine_panels_use_stored_dry_and_ambient_diameters_once(self):
        target = np.array([1., 2., 4., 8., 16.])
        dry, ambient = procedure._fine_size_distributions(
            np.array([1., 2., 4.]), np.array([2., 4., 8.]),
            np.array([1., 2., 4.]), target,
        )
        np.testing.assert_allclose(dry[:, 0], [1, 2, 4, 0, 0])
        np.testing.assert_allclose(ambient[:, 0], [0, 1, 2, 4, 0])
        np.testing.assert_allclose(ambient[:, 1], np.pi * target**2 * ambient[:, 0])
        np.testing.assert_allclose(ambient[:, 2], np.pi * target**3 * ambient[:, 0] / 6)

    def test_missing_ambient_diameters_do_not_hide_dry_distribution(self):
        dry, ambient = procedure._fine_size_distributions(
            np.array([1., 2.]), np.array([np.nan, np.nan]),
            np.array([1., 2.]), np.array([1., 2.]),
        )
        np.testing.assert_allclose(dry[:, 0], [1, 2])
        self.assertTrue(np.isnan(ambient).all())

    def test_interpolation_keeps_each_sample_and_uses_target_diameter(self):
        diameter = np.array([1., 2., 4.])
        target = np.array([0.5, 1., 2., 4., 8.])
        first = procedure._coarse_size_distribution(diameter, np.array([1., 2., 4.]), target)
        second = procedure._coarse_size_distribution(diameter, np.array([3., 6., 12.]), target)
        np.testing.assert_allclose(first[:, 0], [0, 1, 2, 4, 0])
        np.testing.assert_allclose(second[:, 0], 3 * first[:, 0])
        np.testing.assert_allclose(first[:, 1], np.pi * target**2 * first[:, 0])
        np.testing.assert_allclose(first[:, 2], np.pi * target**3 * first[:, 0] / 6)
        self.assertTrue(np.isnan(
            procedure._coarse_size_distribution(diameter, np.array([1., np.nan, 0.]), target)
        ).all())

    def test_color_scale_keeps_discrete_bounds_and_overflow_label(self):
        bounds = np.array([-1., 0., 0.1, 1., 10.])
        cmap, norm, labels = procedure._size_distribution_color_scale(bounds)
        self.assertIsInstance(norm, matplotlib.colors.BoundaryNorm)
        self.assertNotEqual(norm(0.05), norm(0.5))
        np.testing.assert_array_equal(cmap(norm(-0.5)), [0.75, 0.75, 0.75, 1])
        np.testing.assert_array_equal(cmap(norm(20)), [0, 0, 0, 1])
        self.assertEqual(labels, ["", "0", "0.1", ">1", ""])

    def test_coarse_number_scale_distinguishes_requested_high_values(self):
        cmap, norm, labels = procedure._size_distribution_color_scale(
            procedure.COARSE_NUMBER_SD_BOUNDS
        )
        self.assertNotEqual(norm(999), norm(1000))
        self.assertEqual(norm(1000), norm(4999))
        self.assertNotEqual(norm(4999), norm(5000))
        np.testing.assert_array_equal(cmap(norm(5000)), [0, 0, 0, 1])
        self.assertEqual(labels[-3:], ["1000", ">5000", ""])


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
    def test_requires_four_finite_paired_extinction_bins(self):
        insitu = np.array([1, 2, 3, 4, np.inf, np.nan])
        hsrl = np.array([1, 2, 3, np.nan, 7, 8])
        self.assertFalse(procedure._plot_profile_has_enough_pairs(insitu, hsrl))
        hsrl[3] = 4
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
    def test_handles_missing_assumptions_and_spreads(self):
        data = np.full((2, 3, 3, 2), np.nan)
        accumulation = np.full((2, 3, 2), np.nan)
        fig = procedure._plot_extinction_components(
            data, accumulation, data, accumulation, [], [], [1, 2], [355, 532, 1064]
        )
        plt.close(fig)

    def test_plots_only_selected_coarse_model_at_each_altitude(self):
        ext = np.zeros((3, 3, 3, 2))
        ext[:, 0, :, 0] = np.array([7, 8, 9])[:, None]
        ext[:, 1, :, 0] = np.array([1, 2, 3])[:, None]
        ext[:, 1, :, 1] = np.array([0.1, 0.2, 0.3])[:, None]
        ext[:, 2, :, 0] = np.array([10, 20, 30])[:, None]
        accumulation = np.zeros((3, 3, 2))
        accumulation[:, :, 0] = np.array([4, 5, 6])[:, None]
        accumulation[:, :, 1] = np.array([0.4, 0.5, 0.6])[:, None]
        accumulation[1, 1, 1] = np.nan
        bsc = ext * 0.1
        bsc[:, 0, :, 0] = np.array([0.7, 0.8, 0.9])[:, None]
        accumulation_bsc = accumulation * 0.1
        fig = procedure._plot_extinction_components(
            ext, accumulation, bsc, accumulation_bsc,
            np.array([0]), np.array([1]), [1, 2, 3], [355, 532, 1064]
        )
        try:
            np.testing.assert_array_equal(fig.get_size_inches(), [7, 6.7])
            ax = fig.axes[1]
            lines = {line.get_label(): line for line in ax.lines}
            np.testing.assert_array_equal(lines["Coarse: sea salt"].get_xdata(), [1])
            np.testing.assert_array_equal(lines["Coarse: dust"].get_xdata(), [2])
            np.testing.assert_array_equal(lines["Coarse: spherical"].get_xdata(), [3])
            np.testing.assert_array_equal(lines["Fine"].get_xdata(), [7, 8, 9])
            np.testing.assert_array_equal(lines["Accumulation"].get_xdata(), [4, 5, 6])
            np.testing.assert_array_equal(lines["Total: selected model"].get_xdata(), [10, 20, 30])
            sea_salt_error = ax.containers[0].lines[2][0].get_segments()
            np.testing.assert_allclose(sea_salt_error, [[[0.9, 1], [1.1, 1]]])
            accumulation_error = ax.containers[4].lines[2][0].get_segments()
            np.testing.assert_allclose(accumulation_error, [
                [[3.6, 1], [4.4, 1]], [[5.4, 3], [6.6, 3]]
            ])
            self.assertEqual(fig.axes[0].artists[0].txt.get_text(), "(a)")
            self.assertEqual(fig.axes[-1].artists[0].txt.get_text(), "(f)")
            ax = fig.axes[4]
            lines = {line.get_label(): line for line in ax.lines}
            np.testing.assert_allclose(lines["Coarse: sea salt"].get_xdata(), [0.1])
            np.testing.assert_allclose(lines["Coarse: dust"].get_xdata(), [0.2])
            np.testing.assert_allclose(lines["Coarse: spherical"].get_xdata(), [0.3])
            np.testing.assert_allclose(lines["Fine"].get_xdata(), [0.7, 0.8, 0.9])
            np.testing.assert_allclose(lines["Accumulation"].get_xdata(), [0.4, 0.5, 0.6])
            np.testing.assert_allclose(lines["Total: selected model"].get_xdata(), [1, 2, 3])
        finally:
            plt.close(fig)


class CrossSectionProfileTests(unittest.TestCase):
    def test_accumulation_cross_section_uses_its_own_number_and_rejects_invalid(self):
        result = procedure._extinction_cross_section(
            [12, 12, 12, np.nan, 0], [300, 0, np.nan, 20, 20]
        )
        np.testing.assert_allclose(result, [0.04, np.nan, np.nan, np.nan, 0], equal_nan=True)

    def test_profiles_show_both_modes_with_optional_rsp(self):
        cross_sections = np.full((2, 4, 3, 2), np.nan)
        cross_sections[:, 0, 1, :] = [[0.02, 0.005], [0.03, 0.005]]
        cross_sections[:, -1, 1, :] = [[0.04, 0.01], [0.12, 0.01]]
        for rsp in (False, True):
            fig, ax = plt.subplots()
            try:
                ax.set_xlim(0, 0.09)
                procedure._plot_cross_section_profiles(
                    ax, cross_sections, [1, 2], 1,
                    0.08 if rsp else None, 0.01 if rsp else None,
                )
                labels = {text.get_text() for text in ax.get_legend().get_texts()}
                self.assertEqual(labels, {"ISARA fine", "ISARA accumulation"} | ({"RSP fine"} if rsp else set()))
                np.testing.assert_allclose(ax.lines[0].get_xdata(), [0.02, 0.03])
                np.testing.assert_allclose(ax.lines[3].get_xdata(), [0.04, 0.12])
                self.assertGreaterEqual(ax.get_xlim()[1], 0.13)
            finally:
                plt.close(fig)


class EffectiveRadiusProfileTests(unittest.TestCase):
    def test_comparisons_filter_fit_quality_before_binning(self):
        data = {
            "fitted_fine_amb_r_eff": np.array([0.1, 0.2, 0.3]),
            "fitted_accumulation_amb_r_eff": np.array([0.2, 0.3, 0.4]),
            "reff_fit_correlation": np.array([0.95, 0.9, 0.99]),
            "reff_fit_status": np.array([0, 0, 2]),
            "las_dry_r_eff": np.array([0.11, 0.12, 0.13]),
            "smps_dry_r_eff": np.array([0.02, 0.03, 0.04]),
        }
        series = procedure._reff_comparison_series(data, np.arange(3))
        np.testing.assert_allclose(series["fitted_fine_high"], [0.1, np.nan, np.nan], equal_nan=True)
        self.assertNotIn("fitted_fine_low", series)
        self.assertEqual(procedure._reff_comparison_series({}, np.arange(3)), {})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            procedure._reff_comparison_series({"las_dry_r_eff": [0.1]}, np.arange(1))

    def test_plots_fitted_and_dry_comparisons(self):
        reff = np.full((1, 3, 2), 0.1)
        comparison = {
            "fitted_fine_high": np.array([[0.15, 0.01]]),
            "fitted_accumulation_high": np.array([[0.2, 0.02]]),
            "las_dry_reff": np.array([[0.12, 0.01]]),
            "smps_dry_reff": np.array([[0.03, 0.01]]),
        }
        fig, ax = plt.subplots()
        try:
            procedure._plot_fine_accumulation_reff(ax, reff, [0.3], 1, comparisons=comparison)
            labels = {text.get_text() for text in ax.get_legend().get_texts()}
            self.assertIn("Fit fine, R > 0.9", labels)
            self.assertIn("Fit accumulation, R > 0.9", labels)
            self.assertIn("LAS dry, D < 1 um", labels)
            self.assertIn("SMPS dry", labels)
        finally:
            plt.close(fig)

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
