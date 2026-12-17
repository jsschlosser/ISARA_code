import json
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import ISARA_Workflow
from workflow_config import load_config


CONFIG_FIELDS = {
    "step_1_1": (
        "campaign", "size_modes", "dry_channels", "wet_channels",
        "validation_channels", "insitu_subdirectory", "lut_filename",
    ),
    "step_1_2": ("campaign", "resolution", "reference_platform"),
    "step_1_3": (
        "campaign", "resolution", "reference_platform",
        "scattering_wavelengths", "absorption_wavelengths",
        "rh_variable", "inlet_flag_variable", "altitude_variable",
    ),
    "step_2_1": (
        "campaign", "dataset_length", "dry_channels", "wet_channels",
        "resolution", "reference_platform", "lut_filename",
    ),
    "step_2_2": (
        "campaign", "synthetic_data_filename", "synthetic_data_subdirectory",
        "synthetic_retrieval_filename", "synthetic_retrieval_subdirectory",
        "lut_filename",
    ),
    "step_2_3": (
        "campaign", "synthetic_retrieval_filename",
        "synthetic_retrieval_subdirectory", "internal_stats_filename",
    ),
}


class ConfiguredWorkflowTests(unittest.TestCase):
    def test_campaign_step_configs_contain_required_fields(self):
        repository_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_root = Path(temporary_directory) / "data"
            data_root.mkdir()
            for campaign in ("ACTIVATE", "PACEPAX"):
                for step, required_fields in CONFIG_FIELDS.items():
                    config_dir = repository_root / campaign / "configs"
                    matches = list(config_dir.glob(f"{step}_*.json"))
                    self.assertEqual(len(matches), 1, f"{campaign} {step} config")
                    config = json.loads(matches[0].read_text(encoding="utf-8"))
                    config["data_root"] = str(data_root)
                    temporary_config = Path(temporary_directory) / f"{campaign}_{step}.json"
                    temporary_config.write_text(json.dumps(config), encoding="utf-8")
                    loaded = load_config(temporary_config, required_fields, step)
                    self.assertEqual(loaded["campaign"], campaign)

    def test_launcher_runs_configured_steps_in_dependency_order(self):
        calls = []
        module_specs = (
            ("ISARA_Data_Retrieval", "RunISARA", "real_retrieval_config"),
            ("Collate_Data_Files", "Run", "collation_config"),
            ("Internal_Closure_Study", "Run", "internal_closure_config"),
            ("Synthetic_Data_Creation", "Run", "synthetic_creation_config"),
            ("Synthetic_Data_Retrieval", "Run", "synthetic_retrieval_config"),
            ("Synthetic_Data_Closure_Study", "run", "synthetic_closure_config"),
        )
        modules = {}
        config_values = {}
        for module_name, function_name, argument_name in module_specs:
            config_values[argument_name] = f"{argument_name}.json"
            function = Mock(
                side_effect=lambda config_path, name=argument_name: calls.append(
                    (name, config_path)
                )
            )
            modules[module_name] = SimpleNamespace(**{function_name: function})

        with patch.dict(sys.modules, modules):
            ISARA_Workflow.Run(**config_values)

        self.assertEqual(
            calls,
            [(name, f"{name}.json") for _, _, name in module_specs],
        )

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is required for collation.")
    def test_collation_uses_config_and_does_not_reingest_previous_output(self):
        import numpy as np

        import Collate_Data_Files

        with tempfile.TemporaryDirectory() as temporary_directory:
            data_root = Path(temporary_directory) / "data"
            retrieval_dir = data_root / "ACTIVATE" / "Retrievals"
            retrieval_dir.mkdir(parents=True)
            prefix = "activate-mrg-activate-large-smps_hu25"
            np.save(retrieval_dir / f"{prefix}_20200101.npy", {"sample": np.array([1])})
            np.save(retrieval_dir / f"{prefix}_20200102.npy", {"sample": np.array([2])})
            output_path = retrieval_dir / f"{prefix}_DataRetrievals.npy"
            np.save(output_path, {"sample": np.array([99])})
            config_path = Path(temporary_directory) / "collation.json"
            config_path.write_text(
                json.dumps({
                    "data_root": str(data_root),
                    "campaign": "ACTIVATE",
                    "resolution": "-activate-large-smps",
                    "reference_platform": "hu25",
                }),
                encoding="utf-8",
            )

            Collate_Data_Files.Run(config_path=config_path)

            result = np.load(output_path, allow_pickle=True).item()
            np.testing.assert_array_equal(result["sample"].reshape(-1), [1, 2])


if __name__ == "__main__":
    unittest.main()
