"""Shared configuration loading and path handling for ISARA workflows."""

import json
import os
from pathlib import Path
from pathlib import PureWindowsPath


def _resolve_path(path_value, platform=None):
    """Resolve native paths and translate Windows drive paths under WSL."""
    expanded_path = os.path.expandvars(os.path.expanduser(str(path_value)))
    windows_path = PureWindowsPath(expanded_path)
    if platform is None:
        platform = os.name
    if platform != "nt" and windows_path.is_absolute() and windows_path.drive:
        drive = windows_path.drive.rstrip(":").lower()
        return Path("/mnt") / drive / Path(*windows_path.parts[1:])
    return Path(expanded_path)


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
    data_root = _resolve_path(data_root).resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"Data root directory does not exist: {data_root}")

    config["_config_path"] = path
    config["_data_root"] = data_root
    return config


def resolve_campaign_path(config, relative_path):
    """Resolve a campaign path, allowing absolute overrides and relative subdirectories."""
    path = _resolve_path(relative_path)
    if not path.is_absolute():
        path = config["_data_root"] / config["campaign"] / path
    return path.resolve()


def filter_filenames_by_date(filenames, dates):
    """Keep filenames containing one of the configured YYYYMMDD date strings."""
    if not dates:
        return list(filenames)
    date_strings = tuple(str(date) for date in dates)
    return [name for name in filenames if any(date in name for date in date_strings)]


def remove_generated_files(
    directory,
    prefixes=(),
    suffixes=None,
    include_tokens=None,
    exact_names=(),
    exclude_names=(),
    exclude_suffixes=(),
):
    """Remove matching direct-child output files without touching inputs or subdirectories."""
    directory = Path(directory)
    if directory.is_symlink():
        raise ValueError(f"Refusing to clean a symlinked output directory: {directory}")
    if not directory.exists():
        return []
    if not directory.is_dir():
        raise NotADirectoryError(f"Output path is not a directory: {directory}")

    prefixes = (prefixes,) if isinstance(prefixes, str) else tuple(prefixes)
    suffixes = None if suffixes is None else tuple(suffixes)
    include_tokens = None if include_tokens is None else tuple(map(str, include_tokens))
    exact_names = set(exact_names)
    exclude_names = set(exclude_names)
    exclude_suffixes = tuple(exclude_suffixes)
    if not prefixes and not exact_names:
        raise ValueError("At least one output filename or prefix is required for cleanup.")
    if any(not prefix for prefix in prefixes):
        raise ValueError("Output filename prefixes must not be empty.")
    removed = []

    for path in directory.iterdir():
        if not path.is_file() or path.is_symlink():
            continue
        if path.name in exclude_names or path.name.endswith(exclude_suffixes):
            continue
        is_exact_match = path.name in exact_names
        if not is_exact_match and prefixes and not path.name.startswith(prefixes):
            continue
        if not is_exact_match and not prefixes:
            continue
        if not is_exact_match and suffixes is not None and path.suffix.lower() not in suffixes:
            continue
        if (
            not is_exact_match
            and include_tokens
            and not any(token in path.name for token in include_tokens)
        ):
            continue
        path.unlink()
        removed.append(path)

    if removed:
        print(f"Removed {len(removed)} previous output file(s) from {directory}")
    return removed
