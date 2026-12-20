import datetime
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from collect_netcdf import grabRSP


class GrabRSPTests(unittest.TestCase):
    def test_reads_date_from_pace_format_retrieval_filename(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "pace_format_retrieval_20240906.h5"
            with h5py.File(path, "w") as rsp_file:
                rsp_file.create_dataset("rsp_time", data=np.array([12.5]))

            result = None
            try:
                result = grabRSP(path)

                self.assertEqual(result["rsp_Date"], ["2024", "09", "06"])
                self.assertEqual(
                    result["rsp_frmttimedata"][0],
                    datetime.datetime(2024, 9, 6, 12, 30),
                )
            finally:
                if result is not None:
                    result["rsp_time"].file.close()


if __name__ == "__main__":
    unittest.main()
