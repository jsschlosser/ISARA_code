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
                "total_amb_back_coef_Mm-1.sr-1": np.full((2, 1), value),
                "SourceFlag": {
                    "time": "", "wavelength": "",
                    "coarse-diameter": "",
                    "coarse_lower_cutoff_diameter_um": "derived",
                    "coarse_upper_cutoff_diameter_um": "derived",
                    "Time_Start_Seconds": "source", "Time_Stop_Seconds": "source",
                    "datetime_Start_UTC": "source", "datetime_Stop_UTC": "source",
                    "total_amb_back_coef_Mm-1.sr-1": "derived",
                },
                "Dims": {
                    "Time_Start_Seconds": "time", "Time_Stop_Seconds": "time",
                    "coarse_lower_cutoff_diameter_um": "coarse-diameter",
                    "coarse_upper_cutoff_diameter_um": "coarse-diameter",
                    "datetime_Start_UTC": "time", "datetime_Stop_UTC": "time",
                    "total_amb_back_coef_Mm-1.sr-1": ("time", "wavelength"),
                },
                "VariableAttributes": {
                    key: {} for key in (
                        "time", "wavelength", "Time_Start_Seconds", "Time_Stop_Seconds",
                        "coarse-diameter", "coarse_lower_cutoff_diameter_um",
                        "coarse_upper_cutoff_diameter_um",
                        "datetime_Start_UTC", "datetime_Stop_UTC",
                        "total_amb_back_coef_Mm-1.sr-1",
                    )
                },
            }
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


if __name__ == "__main__":
    unittest.main()
