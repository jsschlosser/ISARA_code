"""Helpers for selecting and matching external-closure input files."""

import re


_LEG_PATTERN = re.compile(r"_L(\d+)(?=\.[^.]+$|$)", re.IGNORECASE)
_REVISION_PATTERN = re.compile(r"_R(\d+)(?=_|\.|$)", re.IGNORECASE)


def select_latest_flight_files(filenames):
    """Select the highest numeric revision for each flight leg."""
    selected = {}
    revisions = {}
    for filename in filenames:
        leg_match = _LEG_PATTERN.search(filename)
        leg = int(leg_match.group(1)) if leg_match else None
        revision_match = _REVISION_PATTERN.search(filename)
        revision = int(revision_match.group(1)) if revision_match else -1

        if leg not in selected or revision > revisions[leg]:
            selected[leg] = filename
            revisions[leg] = revision
        elif revision == revisions[leg]:
            raise ValueError(
                f"Multiple files have the same highest revision for leg {leg!r}: "
                f"{selected[leg]!r}, {filename!r}"
            )

    return selected


def match_files_by_flight_leg(file_groups):
    """Match selected file groups by leg, reusing a single untagged file if needed."""
    if not file_groups:
        raise ValueError("No external-closure input groups were provided.")
    missing_groups = [name for name, files in file_groups.items() if not files]
    if missing_groups:
        raise ValueError(
            "No date-matched files found for: " + ", ".join(missing_groups)
        )

    legs = sorted(
        {
            leg
            for files in file_groups.values()
            for leg in files
            if leg is not None
        }
    )
    if not legs:
        if any(len(files) != 1 for files in file_groups.values()):
            raise ValueError("Multiple untagged files cannot be matched unambiguously.")
        return [(None, {name: next(iter(files.values())) for name, files in file_groups.items()})]

    matches = []
    for leg in legs:
        matched_files = {}
        for name, files in file_groups.items():
            if leg in files:
                matched_files[name] = files[leg]
            elif None in files:
                matched_files[name] = files[None]
            else:
                raise ValueError(
                    f"No {name} file matches flight leg L{leg}; "
                    f"available legs: {sorted(files)}"
                )
        matches.append((leg, matched_files))

    return matches


def match_available_flight_legs(file_groups):
    """Match each available leg independently and return unmatched-leg reasons."""
    legs = sorted({leg for files in file_groups.values() for leg in files if leg is not None})
    if not legs:
        legs = [None]
    matches = []
    skipped = []
    for leg in legs:
        groups = {
            name: {key: value for key, value in files.items() if key is None or key == leg}
            for name, files in file_groups.items()
        }
        try:
            matches.extend(match_files_by_flight_leg(groups))
        except ValueError as error:
            skipped.append((leg, str(error)))
    return matches, skipped
