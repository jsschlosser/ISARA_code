import unittest

from external_closure_files import (
    match_available_flight_legs, match_files_by_flight_leg, select_latest_flight_files,
)


class ExternalClosureFileMatchingTests(unittest.TestCase):
    def test_selects_latest_revision_and_ignores_legacy_all_flights_file(self):
        files = [
            "activate-ISARAProducts-hu25_Analysis_20200228_R6_L1.nc",
            "activate-ISARAProducts-hu25_Analysis_20200228_R6_L2.nc",
            "activate-ISARAProducts-hu25_Analysis_20200228_RAllFlights_L1.nc",
            "activate-ISARAProducts-hu25_Analysis_20200228_RAllFlights_L2.nc",
        ]

        selected = select_latest_flight_files(files)

        self.assertEqual(selected[1], files[0])
        self.assertEqual(selected[2], files[1])

    def test_matches_flight_legs_instead_of_list_positions(self):
        groups = {
            "spherical": select_latest_flight_files(
                ["sphere_R6_L1.nc", "sphere_R6_L2.nc"]
            ),
            "nonspherical": select_latest_flight_files(
                ["nonsphere_R6_L1.nc", "nonsphere_R7_L1.nc", "nonsphere_R7_L2.nc"]
            ),
            "hsrl": select_latest_flight_files(["hsrl_R3_L1.h5", "hsrl_R3_L2.h5"]),
            "rsp": select_latest_flight_files(["rsp_R03.h5"]),
        }

        matches = match_files_by_flight_leg(groups)

        self.assertEqual([leg for leg, _ in matches], [1, 2])
        self.assertEqual(matches[0][1]["nonspherical"], "nonsphere_R7_L1.nc")
        self.assertEqual(matches[1][1]["nonspherical"], "nonsphere_R7_L2.nc")
        self.assertEqual(matches[1][1]["rsp"], "rsp_R03.h5")

    def test_reports_missing_leg_match(self):
        groups = {
            "ambient": select_latest_flight_files(["ambient_L1.nc", "ambient_L2.nc"]),
            "hsrl": select_latest_flight_files(["hsrl_L1.h5"]),
        }

        with self.assertRaisesRegex(ValueError, "No hsrl file matches flight leg L2"):
            match_files_by_flight_leg(groups)

    def test_available_leg_is_not_lost_when_another_is_missing(self):
        groups = {
            "ambient": select_latest_flight_files(["ambient_L2.nc"]),
            "hsrl": select_latest_flight_files(["hsrl_L1.h5", "hsrl_L2.h5"]),
            "rsp": select_latest_flight_files(["rsp.h5"]),
        }
        matches, skipped = match_available_flight_legs(groups)
        self.assertEqual(matches, [(2, {
            "ambient": "ambient_L2.nc", "hsrl": "hsrl_L2.h5", "rsp": "rsp.h5",
        })])
        self.assertEqual(skipped[0][0], 1)
        self.assertIn("ambient", skipped[0][1])

    def test_reports_missing_input_group(self):
        groups = {
            "ambient": select_latest_flight_files(["ambient.nc"]),
            "HSRL": select_latest_flight_files([]),
        }

        with self.assertRaisesRegex(ValueError, "No date-matched files found for: HSRL"):
            match_files_by_flight_leg(groups)


if __name__ == "__main__":
    unittest.main()
