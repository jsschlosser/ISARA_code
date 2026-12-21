import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from package_ambient_deployments import package_deployments


class DeploymentArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.inputs = self.root / "ACTIVATE" / "ambient"
        self.inputs.mkdir(parents=True)
        self.config = {
            "data_root": str(self.root),
            "campaign": "ACTIVATE",
            "input_subdirectory": "ambient",
            "output_subdirectory": "archives",
            "filename_regex": r"flight_(?P<date>[0-9]{8})_R7(?:_L[0-9]+)?\.nc",
            "archive_name_template": "flight_{year}_R7.zip",
            "deployments": [
                {"name": "2021", "start_date": "2021-01-27", "end_date": "2021-06-30"},
                {"name": "2022", "start_date": "2021-11-30", "end_date": "2022-06-18"},
            ],
        }
        self.config_path = self.root / "config.json"

    def write_config(self):
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")

    def make_input(self, name):
        (self.inputs / name).write_bytes(name.encode())

    def test_inclusive_dates_revision_legs_and_year_from_end(self):
        names = [
            "flight_20210126_R7.nc",
            "flight_20210127_R7.nc",
            "flight_20210630_R7_L1.nc",
            "flight_20210701_R7.nc",
            "flight_20211130_R7_L1.nc",
            "flight_20211130_R7_L2.nc",
            "flight_20220618_R7.nc",
            "flight_20220619_R7.nc",
            "flight_20220618_R6.nc",
        ]
        for name in names:
            self.make_input(name)
        self.write_config()
        archives = package_deployments(self.config_path)
        self.assertEqual([path.name for path in archives], ["flight_2021_R7.zip", "flight_2022_R7.zip"])
        with ZipFile(archives[0]) as archive:
            self.assertEqual(archive.namelist(), [names[1], names[2]])
            self.assertEqual(archive.read(names[1]), names[1].encode())
            self.assertIsNone(archive.testzip())
        with ZipFile(archives[1]) as archive:
            self.assertEqual(archive.namelist(), names[4:7])
            self.assertIsNone(archive.testzip())

    def test_existing_archive_is_not_overwritten_and_no_partial_batch_starts(self):
        self.make_input("flight_20210201_R7.nc")
        self.make_input("flight_20220601_R7.nc")
        target = self.root / "ACTIVATE" / "archives" / "flight_2022_R7.zip"
        target.parent.mkdir()
        target.write_bytes(b"existing")
        self.write_config()
        with self.assertRaises(FileExistsError):
            package_deployments(self.config_path)
        self.assertEqual(target.read_bytes(), b"existing")
        self.assertFalse((target.parent / "flight_2021_R7.zip").exists())

    def test_invalid_date_empty_range_and_unsafe_archive_name_fail(self):
        self.make_input("flight_20210201_R7.nc")
        self.make_input("flight_20220601_R7.nc")
        self.config["deployments"][0]["start_date"] = "2021-07-01"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "start date"):
            package_deployments(self.config_path)
        self.config["deployments"][0]["start_date"] = "2019-01-01"
        self.config["deployments"][0]["end_date"] = "2019-12-31"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "No matching"):
            package_deployments(self.config_path)
        self.config["archive_name_template"] = "..\\outside_{year}.zip"
        self.write_config()
        with self.assertRaisesRegex(ValueError, "Invalid archive filename"):
            package_deployments(self.config_path)


if __name__ == "__main__":
    unittest.main()
