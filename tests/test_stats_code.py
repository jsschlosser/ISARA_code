import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import Stats_Code


class RegressionConfidenceBandTests(unittest.TestCase):
    def test_returns_fitted_mean_and_two_sided_confidence_band(self):
        x = np.array([0, 1, 2, 3, 4], dtype=float)
        y = np.array([1.0, 2.1, 2.9, 4.2, 4.8])

        x_fit, y_fit, lower, upper = Stats_Code.RegressionConfidenceBand(x, y)

        self.assertEqual(len(x_fit), 200)
        self.assertTrue(np.all(lower <= y_fit))
        self.assertTrue(np.all(y_fit <= upper))
        center = len(x_fit) // 2
        self.assertLess(upper[center] - lower[center], upper[-1] - lower[-1])

    def test_returns_no_band_when_fit_is_undefined(self):
        self.assertIsNone(Stats_Code.RegressionConfidenceBand([1, 2], [1, 2]))
        self.assertIsNone(Stats_Code.RegressionConfidenceBand([1, 1, 1], [1, 2, 3]))

    def test_rejects_mismatched_data_and_invalid_confidence(self):
        with self.assertRaisesRegex(ValueError, "same number"):
            Stats_Code.RegressionConfidenceBand([1, 2, 3], [1, 2])
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            Stats_Code.RegressionConfidenceBand([1, 2, 3], [1, 2, 3], confidence=1)

    def test_plot_helper_adds_fit_confidence_band_and_legend(self):
        figure, axis = plt.subplots()
        try:
            plotted = Stats_Code.AddRegressionConfidenceBand(
                axis, [0, 1, 2, 3], [1, 1.8, 3.2, 4], show_legend=True
            )

            self.assertTrue(plotted)
            self.assertEqual(len(axis.collections), 1)
            self.assertEqual(len(axis.lines), 1)
            self.assertIn("95% CI", axis.get_legend().get_texts()[0].get_text())
        finally:
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
