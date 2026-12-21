"""Package ambient products into deployment-specific ZIP archives."""

import argparse
from datetime import date, datetime
from pathlib import Path, PureWindowsPath
import re
from zipfile import ZIP_DEFLATED, ZipFile

from workflow_config import load_config, resolve_campaign_path


def _deployment_plan(config, input_dir, output_dir):
    pattern = re.compile(config["filename_regex"])
    if "date" not in pattern.groupindex:
        raise ValueError("filename_regex must contain a named 'date' group.")
    if not isinstance(config["deployments"], list) or not config["deployments"]:
        raise ValueError("deployments must be a non-empty list.")

    candidates = []
    for path in sorted(input_dir.iterdir()):
        if not path.is_file() or path.is_symlink():
            continue
        match = pattern.fullmatch(path.name)
        if match:
            try:
                flight_date = datetime.strptime(match.group("date"), "%Y%m%d").date()
            except ValueError as exc:
                raise ValueError(f"Invalid flight date in {path.name}.") from exc
            candidates.append((flight_date, path))

    plans = []
    targets = set()
    for deployment in config["deployments"]:
        name = deployment["name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each deployment must have a non-empty name.")
        start = date.fromisoformat(deployment["start_date"])
        end = date.fromisoformat(deployment["end_date"])
        if start > end:
            raise ValueError(f"Deployment {name!r} has a start date after its end date.")
        archive_name = config["archive_name_template"].format(name=name, year=end.year)
        if (Path(archive_name).name != archive_name or
                PureWindowsPath(archive_name).name != archive_name or
                not archive_name.lower().endswith(".zip")):
            raise ValueError(f"Invalid archive filename: {archive_name!r}")
        target = output_dir / archive_name
        if target in targets:
            raise ValueError(f"Multiple deployments resolve to {archive_name!r}.")
        if target.exists():
            raise FileExistsError(f"Archive already exists: {target}")
        files = [path for flight_date, path in candidates if start <= flight_date <= end]
        if not files:
            raise ValueError(f"No matching ambient files for deployment {name!r}.")
        targets.add(target)
        plans.append((name, target, files))
    return plans


def package_deployments(config_path):
    config = load_config(
        config_path,
        ("campaign", "input_subdirectory", "output_subdirectory",
         "filename_regex", "archive_name_template", "deployments"),
        "ambient deployment packaging",
    )
    input_dir = resolve_campaign_path(config, config["input_subdirectory"])
    output_dir = resolve_campaign_path(config, config["output_subdirectory"])
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Ambient input directory does not exist: {input_dir}")
    plans = _deployment_plan(config, input_dir, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for name, target, files in plans:
        created = False
        complete = False
        try:
            with ZipFile(target, "x", compression=ZIP_DEFLATED, allowZip64=True) as archive:
                created = True
                for path in files:
                    archive.write(path, arcname=path.name)
            with ZipFile(target, "r") as archive:
                if archive.namelist() != [path.name for path in files]:
                    raise ValueError(f"Archive membership verification failed: {target}")
                bad_file = archive.testzip()
                if bad_file:
                    raise ValueError(f"Archive CRC check failed for {bad_file}: {target}")
            complete = True
        finally:
            if created and not complete:
                target.unlink(missing_ok=True)
        print(f"{name}: {len(files)} files -> {target}", flush=True)
        results.append(target)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Deployment packaging JSON configuration")
    args = parser.parse_args()
    package_deployments(args.config)


if __name__ == "__main__":
    main()
