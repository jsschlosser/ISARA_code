import unittest
from unittest.mock import patch

import numpy as np

import Calculate_Ambient_Properties


class ZeroWeightShapeTests(unittest.TestCase):
    def test_zero_weight_shape_is_skipped_without_changing_results(self):
        def fake_lut(wavelength, output_type, real, imag, volume, lut):
            values = np.array(lut["values"])
            return {
                "extinction_coefficient": values,
                "scattering_coefficient": values,
                "asymmetry": np.array([0.6, np.nan]),
                "backscattering_coefficient": values,
                "ldr": np.array([0.1, np.nan]),
            }

        grid = {"radii_grid_bins": [0.1, 0.2, 0.4]}
        first = dict(grid, values=[1.0, np.nan])
        zero = dict(grid, values=[50.0, 60.0])
        last = dict(grid, values=[3.0, 4.0])
        data = np.ones((3, 2))
        refraction = {"Nucl": np.ones((1, 2))}

        def calculate(luts, weights):
            return Calculate_Ambient_Properties.Run(
                data, data, data, refraction, refraction, {"Nucl": np.ones(2)},
                {"Nucl": luts}, {"Nucl": weights}, [532], ["Nucl"],
                {"Nucl": [0.1, 1.0]},
            )

        with patch.object(Calculate_Ambient_Properties, "run_LUT", side_effect=fake_lut) as run:
            with_zero = calculate({0: first, 1: zero, 2: last}, [0.4, 0, 0.6])
            self.assertEqual(run.call_count, 2)
            without_zero = calculate({0: first, 1: last}, [0.4, 0.6])
        for key in with_zero:
            np.testing.assert_array_equal(with_zero[key], without_zero[key])


class EffectiveVarianceCombinationTests(unittest.TestCase):
    def test_combines_modes_from_their_fourth_moments(self):
        area = np.array([[1.0], [3.0]])
        reff = np.array([[1.0], [2.0]])
        veff = np.array([[0.2], [0.4]])
        combined_reff = np.array([1.75])

        combined_veff = Calculate_Ambient_Properties._combine_effective_variance(
            area, reff, veff, combined_reff
        )

        expected = (1.0 * 1.0**2 * 1.2 + 3.0 * 2.0**2 * 1.4) / (
            4.0 * 1.75**2
        ) - 1
        np.testing.assert_allclose(combined_veff, [expected])

    def test_ignores_modes_without_valid_area_and_variance(self):
        area = np.array([[1.0], [np.nan]])
        reff = np.array([[1.0], [2.0]])
        veff = np.array([[0.2], [0.4]])

        combined_veff = Calculate_Ambient_Properties._combine_effective_variance(
            area, reff, veff, np.array([1.0])
        )

        np.testing.assert_allclose(combined_veff, [0.2])

    def test_returns_nan_when_no_mode_has_valid_area(self):
        combined_veff = Calculate_Ambient_Properties._combine_effective_variance(
            np.array([[np.nan]]),
            np.array([[1.0]]),
            np.array([[0.2]]),
            np.array([1.0]),
        )

        self.assertTrue(np.isnan(combined_veff[0]))


if __name__ == "__main__":
    unittest.main()
