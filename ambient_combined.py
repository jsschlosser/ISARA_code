"""Generate one ambient product containing all configured coarse assumptions."""

import os
from pathlib import Path
import tempfile
import warnings

import numpy as np

import nc_Write
from workflow_config import filter_filenames_by_date


REVISION_HISTORY = (
    "R0: Added 'coarse_dndlogdp' and associated dimensions and lower/upper cutoff "
    "diameters to the 'derived' group.\n"
    "R1: Added veff variable for all modes to 'derived' group.\n"
    "R2: Corrected units of reff to be um. Extended SD truncation to 2 um for the retrieval step.\n"
    "R3: Extended dry RRI search range to 1.51--1.55 from 1.52--1.54.\n"
    "R4: Set coarse-mode non-absorbing portion to 0. Corrected calculation of f(RH) "
    "from ISARA measurements. Lowered gamma adjustment RH to 0 from 40. "
    "Spheres assumed for coarse-mode.\n"
    "R5: Data produced with SIR SCA instead of MOPSMAP.\n"
    "R6: Fixed long names of source variables to include id. Changed cri retrieval "
    "algorithm to allow converging cri solutions by using a scoring method.\n"
    "R7: Revised normalized residual scoring and acceptance diagnostics for dry "
    "refractive-index and wet hygroscopicity retrievals; added fit residuals, "
    "retrieval-gate and grid-edge diagnostics, accepted-candidate uncertainty "
    "diagnostics, and a single-scattering-albedo agreement check and fallback. "
    "Corrected conversion of size "
    "distributions from dN/dlog10(D) to dN/dln(r), eliminated overlapping "
    "nucleation and accumulation ranges, and corrected coarse-probe diameter "
    "rebinning. Corrected effective-variance and depolarization aggregation. "
    "Combined spherical, sea-salt spheroid, and dust spheroid assumptions in "
    "one product with an explicit assumption coordinate; their configured "
    "optical properties and shape weights are recorded in the product. "
    "Ambient properties and size distributions are masked when either CDP or "
    "CAS water-equivalent volume exceeds 0.001 g m-3. When neither exceeds the "
    "threshold but either measurement is missing, the sample is retained with "
    "unknown cloud status. Source observations and dry retrieval diagnostics "
    "are retained. In external closure, negative HSRL lidar ratios are excluded "
    "before altitude averaging."
)

REFF_REVISION_ADDITION = (
    "Added ambient fine and accumulation effective radii from archived dry SMPS+LAS "
    "two-mode fits shifted by the ISARA growth factor, retained only for Pearson "
    "R > 0.9, with fit quality statistics and native dry LAS and SMPS effective radii."
)

ASSUMPTION_NAMES = ("sphere", "sea_salt", "dust")
CLOUD_LWC_SOURCES = ("LWC_CDP_MOORE_g/m3", "LWC_CAS_MOORE_g/m3")
CLOUD_LWC_THRESHOLD = 0.001


def _equal_values(left, right):
    left = np.asarray(left)
    right = np.asarray(right)
    if left.shape != right.shape or left.dtype.kind != right.dtype.kind:
        return False
    if left.dtype.kind in "fc":
        return np.array_equal(left, right, equal_nan=True)
    return np.array_equal(left, right)


def _apply_cloud_screen(data, scenario_keys):
    threshold = CLOUD_LWC_THRESHOLD
    length = len(data["time"])
    measurements = []
    for source_key in CLOUD_LWC_SOURCES:
        if source_key in data:
            units = data["VariableAttributes"][source_key].get("units")
            if units != "g/m3":
                raise ValueError(f"Unexpected water-equivalent volume units for {source_key}: {units!r}")
            lwc = np.ma.asarray(data[source_key], dtype=np.float32).filled(np.nan)
            if lwc.shape != (length,):
                raise ValueError(f"{source_key} must have one value per time.")
        else:
            warnings.warn(f"{source_key} is unavailable; its cloud status is unknown.", stacklevel=2)
            lwc = np.full(length, np.nan, dtype=np.float32)
        measurements.append(lwc)
    lwc = np.stack(measurements)
    status = np.full(length, 2, dtype=np.int8)
    valid = np.isfinite(lwc)
    status[np.all(valid, axis=0) & np.all(lwc <= np.float32(threshold), axis=0)] = 0
    status[np.any(valid & (lwc > np.float32(threshold)), axis=0)] = 1

    distribution_keys = (
        "coarse_dndlogdp_cm-3", "dndlogdp_cm-3",
        "amb_lower_cutoff_diameter_um", "amb_geometric_mean_diameter_um",
        "amb_upper_cutoff_diameter_um",
    )
    for key in list(scenario_keys) + [key for key in distribution_keys if key in data]:
        values = np.ma.asarray(data[key], dtype=float).filled(np.nan).copy()
        if values.shape[0] != length:
            raise ValueError(f"{key} does not have time as its first dimension.")
        values[status == 1, ...] = np.nan
        data[key] = values
    flag_key = "cloud_screen_flag_unitless"
    data[flag_key] = status
    data["SourceFlag"][flag_key] = "derived"
    data["Dims"][flag_key] = ("time",)
    data["VariableAttributes"][flag_key] = {
        "long_name": "Cloud screening status from CDP and CAS water-equivalent volume",
        "units": "1",
        "flag_values": np.array([0, 1, 2], dtype=np.int8),
        "flag_meanings": "cloud_free cloudy unknown",
        "comment": (
            f"Cloudy when CDP or CAS exceeds {threshold:g} g m-3. When neither "
            "exceeds the threshold and either measurement is missing, status is "
            "unknown and the sample is retained."
        ),
    }


def combine_records(records, assumptions):
    """Stack assumption-dependent variables while retaining shared source data."""
    if len(records) != len(ASSUMPTION_NAMES):
        raise ValueError("A combined product requires exactly three assumption results.")
    path, data, dimensions, globals_, keys = records[0]
    key_set = set(keys)
    for other_path, other_data, other_dims, _, other_keys in records[1:]:
        if other_path != path or other_dims != dimensions or set(other_keys) != key_set:
            raise ValueError("Coarse assumptions produced incompatible product structure.")
        for key in ("time", "wavelength", "Time_Start_Seconds", "Time_Stop_Seconds"):
            if not _equal_values(data[key], other_data[key]):
                raise ValueError(f"Coarse assumptions produced different {key} coordinates.")

    descriptions = []
    for assumption, record in zip(assumptions, records):
        name = assumption["name"]
        shape = "spherical" if not assumption["coarse_shape_distribution"] else (
            f"spheroidal, {assumption['shape_distribution_file']} distribution"
        )
        descriptions.append(
            f"{name}: {shape}; coarse kappa={assumption['coarse_kappa']}; "
            f"dry coarse refractive index={assumption['coarse_rri']} + "
            f"{assumption['coarse_iri']}i; LUT={assumption['coarse_lut']}"
        )
        globals_[f"{name}_lut_files_in_weight_order"] = record[3]["coarse_lut_files_in_weight_order"]
        globals_[f"{name}_shape_weights_in_lut_order"] = record[3]["coarse_shape_weights_in_lut_order"]
    description = "; ".join(descriptions)
    dimensions["coarse_assumption"] = len(records)
    data["coarse_assumption_coordinate"] = np.arange(len(records), dtype=np.int32)
    data["SourceFlag"]["coarse_assumption_coordinate"] = ""
    data["Dims"]["coarse_assumption_coordinate"] = ("coarse_assumption",)
    data["VariableAttributes"]["coarse_assumption_coordinate"] = {
        "long_name": "Coarse-mode aerosol assumption",
        "flag_values": np.arange(len(records), dtype=np.int32),
        "flag_meanings": " ".join(ASSUMPTION_NAMES),
        "comment": description,
    }

    for key in keys:
        arrays = [record[1][key] for record in records]
        data[key] = np.stack(arrays, axis=-1)
        variable_dims = data["Dims"][key]
        if isinstance(variable_dims, str):
            variable_dims = (variable_dims,)
        data["Dims"][key] = tuple(variable_dims) + ("coarse_assumption",)
        attributes = data["VariableAttributes"][key]
        if key.endswith("_amb_lidar_ratio_sr"):
            attributes["units"] = "sr"
        for limits in ((0.001, 20), (0.1, 20), (0.001, 1), (0.1, 1), (1, 20)):
            text = str(np.array(limits))
            if "long_name" in attributes:
                attributes["long_name"] = attributes["long_name"].replace(
                    f"{text}-{text}", f"{limits[0]} to {limits[1]}"
                )

    _apply_cloud_screen(data, keys)
    time_attrs = data["VariableAttributes"]["time"]
    date = globals_["flight_start_date"]
    date = f"{date[:4]}-{date[4:6]}-{date[6:8]}"
    time_attrs.update({
        "standard_name": "time",
        "axis": "T",
        "units": f"seconds since {date} 00:00:00 UTC",
        "calendar": "standard",
        "bounds": "time_bounds",
    })
    time_attrs.pop("time_bnds", None)
    dimensions["bounds"] = 2
    data["time_bounds_seconds"] = np.column_stack(
        (data["Time_Start_Seconds"], data["Time_Stop_Seconds"])
    )
    data["Dims"]["time_bounds_seconds"] = ("time", "bounds")
    data["SourceFlag"]["time_bounds_seconds"] = ""
    data["VariableAttributes"]["time_bounds_seconds"] = {}
    if "coarse-diameter" in dimensions:
        dimensions["coarse_diameter"] = dimensions.pop("coarse-diameter")
        for key, value in list(data["Dims"].items()):
            if isinstance(value, str):
                if value == "coarse-diameter":
                    data["Dims"][key] = "coarse_diameter"
            else:
                data["Dims"][key] = tuple(
                    "coarse_diameter" if dim == "coarse-diameter" else dim
                    for dim in value
                )
        data["coarse_diameter_coordinate"] = data.pop("coarse-diameter")
        data["SourceFlag"]["coarse_diameter_coordinate"] = data["SourceFlag"].pop("coarse-diameter")
        data["Dims"]["coarse_diameter_coordinate"] = ("coarse_diameter",)
        coarse_attrs = data["VariableAttributes"].pop("coarse-diameter")
        coarse_attrs["short_name"] = "coarse_diameter"
        coarse_attrs["units"] = "um"
        coarse_attrs["bounds"] = "coarse_diameter_bounds"
        coarse_attrs.pop("coarse_bin_diameter_bnds", None)
        data["VariableAttributes"]["coarse_diameter_coordinate"] = coarse_attrs
        data["coarse_diameter_bounds_um"] = np.column_stack((
            data["coarse_lower_cutoff_diameter_um"], data["coarse_upper_cutoff_diameter_um"]
        ))
        data["SourceFlag"]["coarse_diameter_bounds_um"] = ""
        data["Dims"]["coarse_diameter_bounds_um"] = ("coarse_diameter", "bounds")
        data["VariableAttributes"]["coarse_diameter_bounds_um"] = {}
    globals_["Conventions"] = "CF-1.9"
    globals_.pop("conventions", None)
    revision_history = (
        REVISION_HISTORY
        + f" Sea-salt shape profile: {assumptions[1]['shape_distribution_file']}."
    )
    globals_["revision_history"] = revision_history
    globals_.pop("history", None)
    globals_.pop("coarse_assumptions", None)
    globals_["source"] = (
        "ISARA-derived aerosol size distributions and refractive indices; "
        "SIR SCA lookup tables."
    )
    globals_.pop("coarse_lut_files_in_weight_order", None)
    globals_.pop("coarse_shape_weights_in_lut_order", None)
    globals_["time_coverage_start"] = str(data["datetime_Start_UTC"][0])
    globals_["time_coverage_end"] = str(data["datetime_Stop_UTC"][-1])
    return path, data, dimensions, globals_


def generate_combined(config_path, config, run_single):
    assumptions = config["coarse_assumptions"]
    if not isinstance(assumptions, list) or tuple(
        assumption.get("name") for assumption in assumptions
    ) != ASSUMPTION_NAMES:
        raise ValueError("coarse_assumptions must contain sphere, sea_salt, dust in that order.")
    required = (
        "coarse_shape_distribution", "coarse_lut", "shape_distribution_file",
        "coarse_kappa", "coarse_cri_wavelength_dependent", "coarse_rri", "coarse_iri",
    )
    for assumption in assumptions:
        missing = [key for key in required if key not in assumption]
        if missing:
            raise ValueError(f"Missing fields for {assumption['name']}: {', '.join(missing)}")
        if assumption["coarse_cri_wavelength_dependent"]:
            raise ValueError("Combined products currently require constant coarse refractive indices.")
    campaign_dir = config["_data_root"] / config["campaign"]
    fit_archive = None
    if config.get("reff_comparison"):
        if config["campaign"] != "ACTIVATE":
            raise ValueError("The reff comparison currently supports ACTIVATE only.")
        import reff_diagnostics
        prefix = "activate-mrg-activate-large-smps_hu25"
        fit_archive = reff_diagnostics.InternalFitArchive(
            campaign_dir / "FitSDResults" / f"{prefix}_SD_Fit_Data.npy",
            campaign_dir / "Retrievals" / f"{prefix}_DataRetrievals.npy",
        )
    retrieval_dir = campaign_dir / config["retrieval_subdirectory"]
    prefix = f'{config["campaign"].lower()}-mrg{config["retrieval_prefix"]}_{config["reference_platform"]}'
    files = [
        path.name for path in retrieval_dir.iterdir()
        if path.name.startswith(prefix) and path.name.endswith(".npy")
        and not path.name.endswith("_DataRetrievals.npy")
    ]
    files = filter_filenames_by_date(files, config.get("flight_dates", []))
    if not files:
        raise FileNotFoundError(f"No retrieval files matched {prefix!r} in {retrieval_dir}")
    for filename in sorted(files):
        records = []
        for assumption in assumptions:
            scenario = dict(config)
            scenario.update({key: value for key, value in assumption.items() if key != "name"})
            scenario.pop("coarse_assumptions")
            run_single(config_path, _config=scenario, _input_file=filename,
                       _capture=lambda *record: records.append(record))
        if not records:
            print(f"No valid ambient retrievals for {filename}; no product written.")
            continue
        path, data, dims, attributes = combine_records(records, assumptions)
        if fit_archive is not None:
            reff_diagnostics.add_to_record(data, fit_archive, campaign_dir / "SDBinInfo")
            attributes["revision_history"] += " " + REFF_REVISION_ADDITION
            attributes["reff_comparison_note"] = (
                "Includes additional fitted and native dry size-distribution effective-radius diagnostics."
            )
            attributes["reff_comparison_fit_source"] = fit_archive.fit_filename
            attributes["reff_comparison_retrieval_source"] = fit_archive.collated_filename
        output = Path(path)
        with tempfile.NamedTemporaryFile(
            prefix=output.stem + ".", suffix=".tmp.nc", dir=output.parent, delete=False
        ) as temporary:
            temp_path = Path(temporary.name)
        try:
            nc_Write.cf19(str(temp_path), data, dims, attributes)
            os.replace(temp_path, output)
        finally:
            if temp_path.exists():
                temp_path.unlink()
