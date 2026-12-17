"""Shared configuration loading for the ambient and external-closure workflows."""

import json
import os
from pathlib import Path


def load_config(config_path, required_fields, workflow_name):
    """Load a JSON workflow configuration and validate its required fields."""
    if not config_path:
        config_path = input(f"Enter the {workflow_name} JSON configuration file: ").strip()
    if not config_path:
        raise ValueError(f"A configuration file is required for {workflow_name}.")

    path = Path(os.path.expandvars(os.path.expanduser(str(config_path)))).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{workflow_name} configuration file does not exist: {path}")

    with path.open("r", encoding="utf-8") as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"{workflow_name} configuration must contain a JSON object: {path}")

    missing = [field for field in required_fields if field not in config]
    if missing:
        raise ValueError(
            f"{workflow_name} configuration is missing required fields: {', '.join(missing)}"
        )

    data_root = config.get("data_root")
    if not isinstance(data_root, str) or not data_root.strip():
        raise ValueError(f"{workflow_name} configuration field 'data_root' must be a non-empty path.")
    data_root = Path(os.path.expandvars(os.path.expanduser(data_root))).resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"Data root directory does not exist: {data_root}")

    config["_config_path"] = path
    config["_data_root"] = data_root
    return config


def resolve_campaign_path(config, relative_path):
    """Resolve a campaign path, allowing absolute overrides and relative subdirectories."""
    path = Path(os.path.expandvars(os.path.expanduser(str(relative_path))))
    if not path.is_absolute():
        path = config["_data_root"] / config["campaign"] / path
    return path.resolve()


def filter_filenames_by_date(filenames, dates):
    """Keep filenames containing one of the configured YYYYMMDD date strings."""
    if not dates:
        return list(filenames)
    date_strings = tuple(str(date) for date in dates)
    return [name for name in filenames if any(date in name for date in date_strings)]
