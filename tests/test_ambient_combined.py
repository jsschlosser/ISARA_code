import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

import ambient_combined
import nc_Write
from External_Consistency_Procedure import _read_ambient_derived


class CombinedAmbientTests(unittest.TestCase):
    def setUp(self):
        self.assumptions = [
            {
                "name": name, "coarse_shape_distribution": name != "sphere",
                "coarse_lut": "example", "shape_distribution_file": "equiprobable",
                "coarse_kappa": 0.0, "coarse_rri": 1.5, "coarse_iri": 0.0,
            }
            for name in ambient_combined.ASSUMPTION_NAMES
        ]

    def records(self):
        records = []
        for value in (1.0, 2.0, 3.0):
            data = {
                "time": np.array([10.0, 20.0]),
                "wavelength": np.array([532]),
                "coarse-diameter": np.array([2.0, 4.0]),
                "coarse_lower_cutoff_diameter_um": np.array([1.5, 3.0]),
                "coarse_upper_cutoff_diameter_um": np.array([3.0, 6.0]),
                "Time_Start_Seconds": np.array([5.0, 15.0]),
                "Time_Stop_Seconds": np.array([15.0, 25.0]),
                "datetime_Start_UTC": np.array(["2022-03-03T00:00:05", "2022-03-03T00:00:15"]),
                "datetime_Stop_UTC": np.array(["2022-03-03T00:00:15", "2022-03-03T00:00:25"]),
                "LWC_CDP_MOORE_g/m3": np.array([0.0, 0.0]),
                "LWC_CAS_MOORE_g/m3": np.array([0.0, 0.0]),
                "total_amb_back_coef_Mm-1.sr-1": np.full((2, 1), value),
                "SourceFlag": {
                    "time": "", "wavelength": "",
                    "coarse-diameter": "",
                    "coarse_lower_cutoff_diameter_um": "derived",
                    "coarse_upper_cutoff_diameter_um": "derived",
                    "Time_Start_Seconds": "source", "Time_Stop_Seconds": "source",
                    "datetime_Start_UTC": "source", "datetime_Stop_UTC": "source",
                    "LWC_CDP_MOORE_g/m3": "source",
                    "LWC_CAS_MOORE_g/m3": "source",
                    "total_amb_back_coef_Mm-1.sr-1": "derived",
                },
                "Dims": {
                    "Time_Start_Seconds": "time", "Time_Stop_Seconds": "time",
                    "coarse_lower_cutoff_diameter_um": "coarse-diameter",
                    "coarse_upper_cutoff_diameter_um": "coarse-diameter",
                    "datetime_Start_UTC": "time", "datetime_Stop_UTC": "time",
                    "LWC_CDP_MOORE_g/m3": "time",
                    "LWC_CAS_MOORE_g/m3": "time",
                    "total_amb_back_coef_Mm-1.sr-1": ("time", "wavelength"),
                },
                "VariableAttributes": {
                    key: {} for key in (
                        "time", "wavelength", "Time_Start_Seconds", "Time_Stop_Seconds",
                        "coarse-diameter", "coarse_lower_cutoff_diameter_um",
                        "coarse_upper_cutoff_diameter_um",
                        "datetime_Start_UTC", "datetime_Stop_UTC",
                        "LWC_CDP_MOORE_g/m3",
                        "LWC_CAS_MOORE_g/m3",
                        "total_amb_back_coef_Mm-1.sr-1",
                    )
                },
            }
            data["VariableAttributes"]["LWC_CDP_MOORE_g/m3"]["units"] = "g/m3"
            data["VariableAttributes"]["LWC_CAS_MOORE_g/m3"]["units"] = "g/m3"
            records.append((
                "product.nc", data, {"time": 2, "wavelength": 1, "coarse-diameter": 2},
                {
                    "flight_start_date": "20220303", "format": "NETCDF4",
                    "coarse_lut_files_in_weight_order": "example",
                    "coarse_shape_weights_in_lut_order": "1.0",
                },
                ["total_amb_back_coef_Mm-1.sr-1"],
            ))
        return records

    def test_round_trip_retains_assumptions_and_cf_time(self):
        self.assumptions[1]["shape_distribution_file"] = "oblate_1_1"
        _, data, dimensions, attrs = ambient_combined.combine_records(
            self.records(), self.assumptions
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "product.nc"
            nc_Write.cf19(str(path), data, dimensions, attrs)
            with Dataset(path) as dataset:
                self.assertEqual(dataset.Conventions, "CF-1.9")
                self.assertIn("R0:", dataset.revision_history)
                self.assertIn("R7:", dataset.revision_history)
                self.assertIn("negative HSRL lidar ratios", dataset.revision_history)
                self.assertIn("Sea-salt shape profile: oblate_1_1.", dataset.revision_history)
                self.assertNotIn("history", dataset.ncattrs())
                self.assertNotIn("coarse_assumptions", dataset.ncattrs())
                self.assertEqual(len(dataset.dimensions["coarse_assumption"]), 3)
                assumption = dataset.variables["coarse_assumption"]
                self.assertIn("oblate_1_1", assumption.comment)
                self.assertEqual(assumption.flag_meanings, "sphere sea_salt dust")
                for group in dataset.groups.values():
                    for variable in group.variables.values():
                        if "coarse_assumption" in variable.dimensions:
                            self.assertNotIn("Coarse-mode assumptions", getattr(variable, "comment", ""))
                self.assertNotIn("oblate_1_1 distribution", dataset.source)
                np.testing.assert_array_equal(dataset.groups["derived"]["cloud_screen_flag"][:], [0, 0])
                self.assertEqual(dataset.sea_salt_lut_files_in_weight_order, "example")
                self.assertEqual(dataset.variables["time"].bounds, "time_bounds")
                np.testing.assert_array_equal(dataset.variables["time_bounds"][:], [[5, 15], [15, 25]])
                self.assertEqual(dataset.variables["coarse_diameter"].bounds, "coarse_diameter_bounds")
                np.testing.assert_array_equal(dataset.variables["coarse_diameter_bounds"][:], [[1.5, 3], [3, 6]])
                for name, value in zip(ambient_combined.ASSUMPTION_NAMES, (1, 2, 3)):
                    result = _read_ambient_derived(dataset, name)
                    np.testing.assert_array_equal(result["total_amb_back_coef"], [[value], [value]])

    def test_rejects_mismatched_times(self):
        records = copy.deepcopy(self.records())
        records[1][1]["time"][0] = 999
        with self.assertRaisesRegex(ValueError, "different time"):
            ambient_combined.combine_records(records, self.assumptions)

    def test_cloud_screen_preserves_missing_and_masks_cloudy_ambient_outputs(self):
        records = self.records()
        for record in records:
            record[1]["LWC_CDP_MOORE_g/m3"][:] = [np.nan, 0.0]
            record[1]["LWC_CAS_MOORE_g/m3"][:] = [0.0, 0.002]
            record[1]["coarse_dndlogdp_cm-3"] = np.ones((2, 2))
            record[1]["Dims"]["coarse_dndlogdp_cm-3"] = ("time", "coarse-diameter")
            record[1]["SourceFlag"]["coarse_dndlogdp_cm-3"] = "derived"
            record[1]["VariableAttributes"]["coarse_dndlogdp_cm-3"] = {}
            record[1]["dry_diagnostic_unitless"] = np.array([3.0, 4.0])
            record[1]["Dims"]["dry_diagnostic_unitless"] = ("time",)
            record[1]["SourceFlag"]["dry_diagnostic_unitless"] = "derived"
            record[1]["VariableAttributes"]["dry_diagnostic_unitless"] = {}
        _, data, dimensions, attrs = ambient_combined.combine_records(records, self.assumptions)
        np.testing.assert_array_equal(data["cloud_screen_flag_unitless"], [2, 1])
        self.assertTrue(np.all(np.isnan(data["total_amb_back_coef_Mm-1.sr-1"][1])))
        self.assertTrue(np.all(np.isnan(data["coarse_dndlogdp_cm-3"][1])))
        self.assertEqual(data["LWC_CAS_MOORE_g/m3"][1], 0.002)
        np.testing.assert_array_equal(data["dry_diagnostic_unitless"], [3.0, 4.0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "product.nc"
            nc_Write.cf19(str(path), data, dimensions, attrs)
            with Dataset(path) as dataset:
                np.testing.assert_array_equal(_read_ambient_derived(dataset, "sphere")["cloud_screen_flag"], [2, 1])

    def test_both_probes_threshold_and_missing_values(self):
        cdp, cas = ambient_combined.CLOUD_LWC_SOURCES
        data = {
            "time": np.arange(9),
            cdp: np.ma.array([0, 0.001, 0.001001, 0, np.nan, 0.002, 0, 0, np.nan],
                             mask=[False, False, False, False, False, False, True, False, False]),
            cas: np.array([0, 0.001, 0, 0.001001, 0, np.nan, 0, np.nan, 0.002]),
            "ambient": np.ones((9, 2)),
            "VariableAttributes": {cdp: {"units": "g/m3"}, cas: {"units": "g/m3"}},
            "SourceFlag": {}, "Dims": {},
        }
        ambient_combined._apply_cloud_screen(data, ["ambient"])
        np.testing.assert_array_equal(data["cloud_screen_flag_unitless"], [0, 0, 1, 1, 2, 1, 2, 2, 1])
        self.assertTrue(np.isnan(data["ambient"][[2, 3, 5, 8]]).all())
        self.assertTrue(np.isfinite(data["ambient"][[0, 1, 4, 6, 7]]).all())
        del data[cas]
        with self.assertWarnsRegex(UserWarning, "LWC_CAS_MOORE.*unavailable"):
            ambient_combined._apply_cloud_screen(data, ["ambient"])
        np.testing.assert_array_equal(data["cloud_screen_flag_unitless"], [2, 2, 1, 2, 2, 1, 2, 2, 2])
        data[cas] = np.zeros(9)
        data["VariableAttributes"][cas]["units"] = "kg/m3"
        with self.assertRaisesRegex(ValueError, "units"):
            ambient_combined._apply_cloud_screen(data, ["ambient"])


if __name__ == "__main__":
    unittest.main()
