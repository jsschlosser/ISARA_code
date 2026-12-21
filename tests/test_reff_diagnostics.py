import tempfile
import unittest
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

import fit
import nc_Write
import reff_diagnostics as diagnostics


class SourceRadiusTests(unittest.TestCase):
    def test_partial_bin_cutoff_and_missing_coverage(self):
        radius, coverage = diagnostics.source_reff(
            [[10, 10], [10, np.nan]], [0.1, 0.8], [0.8, 1.2], maximum=1
        )
        expected = ((1**3 - 0.1**3) / 3) / (1**2 - 0.1**2)
        self.assertAlmostEqual(radius[0], expected)
        self.assertAlmostEqual(coverage[0], 1)
        self.assertAlmostEqual(coverage[1], np.log(0.8 / 0.1) / np.log(1 / 0.1))

    def test_bad_bin_metadata_is_rejected(self):
        with self.assertRaises(ValueError):
            diagnostics.source_reff([[1]], [0.1], [np.nan])


class InternalFitTests(unittest.TestCase):
    def test_narrow_mode_is_integrated_without_grid_artifacts(self):
        parameters = np.array([100.0, 0.123456, 1.00001, 0, 0.2, 1.5])
        radius = diagnostics._truncated_lognormal_reff(parameters, 0.1, 1.0)
        expected = 0.5 * parameters[1] * np.exp(2.5 * np.log(parameters[2])**2)
        self.assertAlmostEqual(radius, expected, places=10)

    def test_extreme_tail_has_finite_radius_within_interval(self):
        parameters = [100, 0.005, 1.3, 0, 0.2, 1.5]
        radius = diagnostics._truncated_lognormal_reff(parameters, 0.1, 1)
        self.assertTrue(np.isfinite(radius))
        self.assertGreaterEqual(radius, 0.05)
        self.assertLessEqual(radius, 0.5)

    def archive(self, directory):
        times = np.array(["2021-01-01T00:00:00", "2021-01-01T00:01:00"],
                         dtype="datetime64[s]")
        dry = np.array([0.03, 0.1, 0.3])
        params = np.array([100, 0.05, 1.5, 50, 0.2, 1.7])
        observed = fit.number_weighted_two_modes(dry, *params)
        fitdata = {
            "measured_dpg": dry,
            "measured_size_distribution": np.column_stack((observed, observed)),
            "fit_params_0": np.tile(params[:3, None], (1, 2)),
            "fit_params_1": np.tile(params[3:, None], (1, 2)),
            "R": np.array([0.95, 0.8]),
            "log10_P": np.array([-3.0, -1.0]),
        }
        collated = {
            "datetime_Start_UTC": times[:, None],
            "attempt_flag_kappa_unitless": np.array([[2], [2]]),
        }
        for i, value in enumerate(observed):
            collated[f"dndlogdp_bin{i}_cm-3"] = np.array([[value], [value]])
        fit_path, collated_path = Path(directory) / "fit.npy", Path(directory) / "collated.npy"
        np.save(fit_path, fitdata)
        np.save(collated_path, collated)
        return diagnostics.InternalFitArchive(fit_path, collated_path), times, dry, observed, params

    def test_growth_extrapolation_and_invalid_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, times, dry, observed, params = self.archive(directory)
            archive.fits["fit_params_0"][2, 1] = 0.5
            archive.fits["R"][1] = 0.95
            diameters = np.tile(dry, (2, 1))
            result, quality, log10_p, status = archive.calculate(
                times, diameters, diameters * 1.2,
                np.tile(observed / 2, (2, 1)), np.array([2, 2]), np.array([0, 0])
            )
            grid = np.geomspace(0.001, 1, 1001)
            params[[1, 4]] *= 1.2
            values = fit.number_weighted_two_modes(grid, *params)
            expected = np.trapezoid(values * grid**3, x=np.log(grid)) / (
                2 * np.trapezoid(values * grid**2, x=np.log(grid))
            )
            self.assertAlmostEqual(result[0, 0], expected, places=6)
            self.assertTrue(np.isnan(result[1]).all())
            np.testing.assert_array_equal(status, [0, 2])
            np.testing.assert_allclose(quality, [0.95, 0.95])
            np.testing.assert_allclose(log10_p, [-3, -1])

    def test_strict_correlation_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, times, dry, observed, _ = self.archive(directory)
            archive.fits["R"][:] = [0.9, np.nextafter(0.9, 1.0)]
            diameters = np.tile(dry, (2, 1))
            result, quality, _, status = archive.calculate(
                times, diameters, diameters, np.tile(observed, (2, 1)),
                np.ones(2), np.zeros(2)
            )
            self.assertTrue(np.isnan(result[0]).all())
            self.assertTrue(np.isfinite(result[1]).all())
            np.testing.assert_array_equal(status, [4, 0])

    def test_rejects_mismatched_flight_data(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, times, dry, observed, _ = self.archive(directory)
            diameters = np.tile(dry, (2, 1))
            values = np.tile(observed, (2, 1))
            values[0, 0] += 10
            with self.assertRaisesRegex(ValueError, "does not match"):
                archive.calculate(times, diameters, diameters, values,
                                  np.ones(2), np.zeros(2))

    def test_saved_fit_input_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, times, dry, observed, _ = self.archive(directory)
            collated_path = Path(directory) / "collated.npy"
            collated = np.load(collated_path, allow_pickle=True).item()
            collated["dndlogdp_bin0_cm-3"][0, 0] += 1
            np.save(collated_path, collated)
            with self.assertRaisesRegex(ValueError, "differ"):
                diagnostics.InternalFitArchive(Path(directory) / "fit.npy", collated_path)

    def test_record_adds_cloud_screened_shared_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, times, dry, observed, _ = self.archive(directory)
            path = Path(directory)
            for instrument in ("LAS", "SMPS"):
                (path / f"ACTIVATE_bin_sizes - {instrument}.csv").write_text(
                    "Lower Bounds,Upper Bounds\n100,200\n200,400\n", encoding="utf-8"
                )
            diameter = np.tile(dry, (2, 1))
            data = {
                "datetime_Start_UTC": times, "dry_geometric_mean_diameter_um": diameter,
                "amb_geometric_mean_diameter_um": diameter * 1.2,
                "dndlogdp_cm-3": np.tile(observed, (2, 1)),
                "stdPT_ZIEMBA_unitless": np.ones(2),
                "cloud_screen_flag_unitless": np.array([0, 1]),
                "SourceFlag": {}, "Dims": {}, "VariableAttributes": {},
            }
            for instrument in ("LAS", "SMPS"):
                for index in (1, 2):
                    data[f"{instrument}_Bin{index:02}_ZIEMBA_#/cm3"] = np.ones(2)
            diagnostics.add_to_record(data, archive, path)
            for key in ("fitted_fine_amb_r_eff_um", "las_dry_r_eff_um", "smps_dry_r_eff_um"):
                self.assertEqual(data["SourceFlag"][key], "derived")
                self.assertTrue(np.isfinite(data[key][0]))
                self.assertTrue(np.isnan(data[key][1]))
            np.testing.assert_array_equal(data["reff_fit_status_unitless"], [0, 3])
            np.testing.assert_allclose(data["reff_fit_correlation_unitless"], [0.95, 0.8])
            np.testing.assert_allclose(data["reff_fit_log10_p_value_unitless"], [-3, -1])
            self.assertEqual(data["VariableDtypes"]["reff_fit_correlation_unitless"], "f8")
            self.assertEqual(
                data["VariableAttributes"]["reff_fit_status_unitless"]["flag_meanings"],
                "accepted unavailable invalid cloudy low_correlation",
            )

    def test_strict_threshold_correlation_survives_netcdf_round_trip(self):
        above = np.nextafter(0.9, 1.0)
        key = "reff_fit_correlation_unitless"
        data = {
            key: np.array([0.9, above]),
            "SourceFlag": {key: "derived"},
            "Dims": {key: ("time",)},
            "VariableAttributes": {key: {"units": "1"}},
            "VariableDtypes": {key: "f8"},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quality.nc"
            nc_Write.cf19(str(path), data, {"time": 2}, {"format": "NETCDF4"})
            with Dataset(path) as dataset:
                correlation = dataset.groups["derived"]["reff_fit_correlation"][:]
                np.testing.assert_array_equal(correlation > 0.9, [False, True])


if __name__ == "__main__":
    unittest.main()
