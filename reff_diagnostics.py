"""Size-distribution effective-radius diagnostics for ACTIVATE."""

import csv
import argparse
import os
from pathlib import Path
import re
import shutil
import tempfile
import warnings

import numpy as np
from netCDF4 import Dataset
from scipy.special import log_ndtr, logsumexp


def _as_float(values):
    return np.ma.asarray(values, dtype=float).filled(np.nan)


def source_reff(distribution, lower, upper, maximum=None):
    """Integrate native dN/dlog10(D) bins, assuming constant density within bins."""
    distribution = _as_float(distribution)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if distribution.ndim != 2 or distribution.shape[1] != len(lower) or lower.shape != upper.shape:
        raise ValueError("Source distribution and bin bounds do not match.")
    if (np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper))
            or np.any(lower <= 0) or np.any(upper <= lower)):
        raise ValueError("Source diameter bounds must be finite, positive and increasing.")
    if maximum is not None:
        upper = np.minimum(upper, maximum)
    selected = upper > lower
    if not np.any(selected):
        raise ValueError("No source bins lie within the requested diameter range.")
    valid = np.isfinite(distribution) & (distribution >= 0) & selected
    number = np.where(valid, distribution, 0)
    lo = lower[selected]
    hi = upper[selected]
    values = number[:, selected]
    m2 = np.sum(values * (hi**2 - lo**2) / 2, axis=1)
    m3 = np.sum(values * (hi**3 - lo**3) / 3, axis=1)
    result = np.full(distribution.shape[0], np.nan)
    np.divide(m3, 2 * m2, out=result, where=m2 > 0)
    # Fraction of the instrument's selected logarithmic size range represented.
    widths = np.log(hi / lo)
    coverage = np.sum(valid[:, selected] * widths, axis=1) / np.sum(widths)
    return result, coverage


def _timestamps(values):
    return np.array([np.datetime64(str(value).rstrip("Z"), "s") for value in values])


def _truncated_lognormal_reff(parameters, lower, upper):
    """Evaluate the ratio of exact, truncated third and second moments."""
    modes = np.asarray(parameters, dtype=float).reshape(2, 3)
    modes = modes[modes[:, 0] > 0]
    if not len(modes):
        return np.nan
    log_n, mu, sigma = np.log(modes[:, 0]), np.log(modes[:, 1]), np.log(modes[:, 2])
    moments = []
    for order in (2, 3):
        z_low = (np.log(lower) - mu - order * sigma**2) / sigma
        z_high = (np.log(upper) - mu - order * sigma**2) / sigma
        # Use the survival function in the upper tail to avoid cancellation.
        upper_tail = z_low >= 0
        log_a = np.where(upper_tail, log_ndtr(-z_low), log_ndtr(z_high))
        log_b = np.where(upper_tail, log_ndtr(-z_high), log_ndtr(z_low))
        with np.errstate(divide="ignore", invalid="ignore"):
            log_probability = log_a + np.log(-np.expm1(log_b - log_a))
        moments.append(logsumexp(log_n + order * mu + 0.5 * order**2 * sigma**2 + log_probability))
    if not np.isfinite(moments).all():
        return np.nan
    radius = 0.5 * np.exp(moments[1] - moments[0])
    return radius if lower / 2 <= radius <= upper / 2 else np.nan


class InternalFitArchive:
    """Saved internal-closure fits, checked against their collated input."""

    def __init__(self, fit_path, collated_path):
        self.fit_filename = Path(fit_path).name
        self.collated_filename = Path(collated_path).name
        self.fits = np.load(fit_path, allow_pickle=True).item()
        collated = np.load(collated_path, allow_pickle=True).item()
        self.times = _timestamps(np.asarray(collated["datetime_Start_UTC"]).reshape(-1))
        if np.isnat(self.times).any() or len(np.unique(self.times)) != len(self.times):
            raise ValueError("Collated retrieval timestamps must be valid and unique.")
        measured = _as_float(self.fits["measured_size_distribution"])
        if measured.shape[1] != len(self.times):
            raise ValueError("Saved fits and collated retrieval timestamps do not align.")
        flag_keys = [key for key in collated if key.startswith("attempt_flag_kappa")]
        if len(flag_keys) != 1:
            raise ValueError("Expected one collated kappa attempt flag.")
        flags = _as_float(collated[flag_keys[0]]).reshape(-1)
        for i in range(measured.shape[0]):
            key = f"dndlogdp_bin{i}_cm-3"
            actual = _as_float(collated[key]).reshape(-1)
            actual[flags < 2] = np.nan
            if not np.array_equal(actual, measured[i], equal_nan=True):
                raise ValueError(f"Saved fit inputs differ from collated retrievals for bin {i}.")
        for key in ("fit_params_0", "fit_params_1"):
            if np.shape(self.fits[key]) != (3, len(self.times)):
                raise ValueError(f"Unexpected {key} shape in saved fit data.")
        for key in ("R", "log10_P"):
            if np.shape(self.fits[key]) != (len(self.times),):
                raise ValueError(f"Unexpected {key} shape in saved fit data.")
        self.lookup = {time: i for i, time in enumerate(self.times)}

    def calculate(self, times, dry, ambient, distribution, stdpt, cloud_flag):
        times = _timestamps(times)
        try:
            indices = np.array([self.lookup[time] for time in times])
        except KeyError as error:
            raise ValueError(f"Ambient sample is absent from internal fit timestamps: {error}") from error
        dry, ambient, distribution = map(_as_float, (dry, ambient, distribution))
        stdpt = _as_float(stdpt)
        if dry.ndim != 2 or dry.shape != ambient.shape or dry.shape != distribution.shape:
            raise ValueError("Ambient distribution and diameter arrays must have matching shapes.")
        measured = _as_float(self.fits["measured_size_distribution"])[:, indices].T
        if dry.shape != measured.shape or stdpt.shape != (len(times),):
            raise ValueError("Ambient and saved fit dimensions do not match.")
        quality = _as_float(self.fits["R"])[indices].copy()
        available = np.isfinite(quality) & (cloud_flag != 1)
        comparable = available & np.isfinite(stdpt) & (stdpt > 0)
        if not np.all(np.isclose(distribution[comparable] * stdpt[comparable, None],
                                 measured[comparable], rtol=2e-5, atol=1e-4,
                                 equal_nan=True)):
            raise ValueError("Ambient distribution does not match the saved internal-fit measurements.")
        expected_dry = np.broadcast_to(self.fits["measured_dpg"], dry.shape)
        valid_dry = np.isfinite(dry) & comparable[:, None]
        if not np.all(np.isclose(dry[valid_dry], expected_dry[valid_dry],
                                 rtol=2e-5, atol=1e-7)):
            raise ValueError("Ambient dry diameter bins do not match the saved fit bins.")
        result = np.full((len(times), 2), np.nan)
        status = np.ones(len(times), dtype=np.int32)
        for i, index in enumerate(indices):
            if not available[i]:
                continue
            if not comparable[i]:
                status[i] = 2
                continue
            if quality[i] <= 0.9:
                status[i] = 4
                continue
            parameters = np.concatenate((self.fits["fit_params_0"][:, index],
                                         self.fits["fit_params_1"][:, index])).astype(float)
            ratios = np.divide(ambient[i], dry[i], out=np.full(dry.shape[1], np.nan),
                               where=dry[i] > 0)
            ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
            if (not len(ratios) or not np.isfinite(parameters).all()
                    or np.any(parameters[[0, 3]] < 0)
                    or np.any(parameters[[1, 4]] <= 0)
                    or np.any(parameters[[2, 5]] <= 1)):
                status[i] = 2
                continue
            growth = np.median(ratios)
            if not np.allclose(ratios, growth, rtol=2e-5, atol=1e-7):
                raise ValueError("Ambient and dry diameters do not share one growth factor.")
            parameters[[1, 4]] *= growth
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                try:
                    for j, lower in enumerate((0.001, 0.1)):
                        result[i, j] = _truncated_lognormal_reff(parameters, lower, 1.0)
                    status[i] = 0 if np.isfinite(result[i]).all() else 2
                except RuntimeWarning:
                    status[i] = 2
        result[status != 0] = np.nan
        return result, quality, _as_float(self.fits["log10_P"])[indices].copy(), status


def instrument_bins(path):
    with open(path, newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    lower = np.array([float(row["Lower Bounds"]) for row in rows]) / 1000
    upper = np.array([float(row["Upper Bounds"]) for row in rows]) / 1000
    return lower, upper


def source_distribution(data, instrument, count):
    pattern = re.compile(rf"^{instrument}_Bin(\d+)_ZIEMBA(?:_|$)")
    matches = [(int(match.group(1)), key) for key in data if (match := pattern.match(key))]
    matches.sort()
    if [index for index, _ in matches] != list(range(1, count + 1)):
        raise ValueError(f"{instrument} source bins do not match the instrument bin metadata.")
    return np.column_stack([_as_float(data[key][:]) for _, key in matches])


def calculate(archive, times, dry, ambient, distribution, stdpt, source, bin_directory, cloud_flag):
    cloud_flag = np.asarray(cloud_flag)
    if cloud_flag.shape != (len(times),):
        raise ValueError("Cloud screen must have one flag per time.")
    fitted, quality, log10_p, status = archive.calculate(
        times, dry, ambient, distribution, stdpt, cloud_flag
    )
    products = {
        "fitted_fine_amb_r_eff": (fitted[:, 0], "um", "Fitted ambient fine effective radius, diameter 0.001 to 1 um"),
        "fitted_accumulation_amb_r_eff": (fitted[:, 1], "um", "Fitted ambient accumulation effective radius, diameter 0.1 to 1 um"),
        "reff_fit_correlation": (quality, "1", "Pearson correlation of the dry internal-closure fit and its measured number distribution"),
        "reff_fit_log10_p_value": (log10_p, "1", "Base-10 logarithm of the Pearson correlation p-value for the dry internal-closure fit"),
        "reff_fit_status": (status, "1", "Two-mode fit status: 0 accepted, 1 unavailable, 2 invalid fit or growth factor, 3 cloudy, 4 correlation at or below 0.9"),
    }
    for instrument in ("LAS", "SMPS"):
        lower, upper = instrument_bins(bin_directory / f"ACTIVATE_bin_sizes - {instrument}.csv")
        values = source_distribution(source, instrument, len(lower))
        radius, coverage = source_reff(values, lower, upper, maximum=1 if instrument == "LAS" else None)
        products[f"{instrument.lower()}_dry_r_eff"] = (
            radius, "um", f"Native dry {instrument} effective radius" + (" for diameters below 1 um" if instrument == "LAS" else " over measured bins"),
        )
        products[f"{instrument.lower()}_dry_reff_coverage"] = (
            coverage, "1", f"Fraction of {instrument} logarithmic diameter range with valid data",
        )
    for name, (values, _, _) in products.items():
        if name == "reff_fit_status":
            values[cloud_flag == 1] = 3
        elif name not in ("reff_fit_correlation", "reff_fit_log10_p_value"):
            values[cloud_flag == 1] = np.nan
    return products


FIT_COMMENT = (
    "Two-mode number-weighted lognormal fit from internal closure, fit to dry "
    "SMPS+LAS data and shifted to ambient diameter using the ISARA growth factor. "
    "The fitted curve is extrapolated to the stated diameter limits. Correlation "
    "and its p-value describe the dry fit, not the uncertainty of the extrapolated "
    "effective radius. Fitted radii are retained only for R > 0.9 and samples not "
    "flagged cloudy; samples with unknown cloud status are retained."
)
SOURCE_COMMENT = (
    "Native dry instrument distribution; assumes constant dN/dlog10(D) within each "
    "bin. Missing or negative bins are excluded; see the associated coverage variable."
)

def product_attributes(name, units, description):
    attributes = {
        "long_name": description, "units": units,
        "comment": SOURCE_COMMENT if name.startswith(("las_", "smps_")) else FIT_COMMENT,
    }
    if name == "reff_fit_status":
        attributes["flag_values"] = np.arange(5, dtype=np.int32)
        attributes["flag_meanings"] = "accepted unavailable invalid cloudy low_correlation"
    return attributes


def add_to_record(data, archive, bin_directory):
    products = calculate(
        archive, data["datetime_Start_UTC"], data["dry_geometric_mean_diameter_um"],
        data["amb_geometric_mean_diameter_um"], data["dndlogdp_cm-3"],
        data["stdPT_ZIEMBA_unitless"], data, bin_directory,
        data["cloud_screen_flag_unitless"],
    )
    data.setdefault("VariableDtypes", {})["reff_fit_correlation_unitless"] = "f8"
    for name, (values, units, description) in products.items():
        key = name + ("_um" if units == "um" else "_unitless")
        data[key] = values
        data["Dims"][key] = ("time",)
        data["SourceFlag"][key] = "derived"
        data["VariableAttributes"][key] = product_attributes(name, units, description)
    return products


def create_comparison_files(input_dir, output_dir, archive, bin_directory):
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if input_dir == output_dir:
        raise ValueError("Comparison products must be written to a separate directory.")
    files = sorted(input_dir.glob("*.nc"))
    if not files:
        raise FileNotFoundError(f"No ambient products found in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if any((output_dir / path.name).exists() for path in files):
        raise FileExistsError("Comparison output already exists; choose an empty output directory.")
    totals = np.zeros(5, dtype=int)
    for path in files:
        with Dataset(path) as dataset:
            source = dataset.groups["source"].variables
            derived = dataset.groups["derived"].variables
            products = calculate(
                archive, source["datetime_Start"][:],
                derived["dry_geometric_mean_diameter"][:],
                derived["amb_geometric_mean_diameter"][:], derived["dndlogdp"][:],
                source["stdPT_ZIEMBA"][:], source, bin_directory,
                derived["cloud_screen_flag"][:],
            )
        totals += np.bincount(products["reff_fit_status"][0], minlength=5)
        with tempfile.NamedTemporaryFile(dir=output_dir, suffix=".tmp.nc", delete=False) as temp:
            temporary = Path(temp.name)
        try:
            shutil.copyfile(path, temporary)
            with Dataset(temporary, "a") as dataset:
                group = dataset.groups["derived"]
                for name, (values, units, description) in products.items():
                    if name in group.variables:
                        raise ValueError(f"{path.name} already contains {name}.")
                    dtype = "i4" if values.dtype.kind == "i" else (
                        "f8" if name == "reff_fit_correlation" else "f4")
                    variable = group.createVariable(name, dtype,
                                                    ("time",), zlib=True)
                    variable.setncatts(product_attributes(name, units, description))
                    variable[:] = values
                dataset.reff_comparison_note = (
                    "Comparison copy of the original ambient product with additional "
                    "fitted and native dry size-distribution effective-radius diagnostics."
                )
                dataset.reff_comparison_fit_source = archive.fit_filename
                dataset.reff_comparison_retrieval_source = archive.collated_filename
                from ambient_combined import REFF_REVISION_ADDITION
                dataset.revision_history += " " + REFF_REVISION_ADDITION
            os.replace(temporary, output_dir / path.name)
        finally:
            if temporary.exists():
                temporary.unlink()
    print(f"Created {len(files)} comparison products in {output_dir}; fit statuses 0/1/2/3/4: {totals.tolist()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    base = args.campaign_dir
    prefix = "activate-mrg-activate-large-smps_hu25"
    archive = InternalFitArchive(
        base / "FitSDResults" / f"{prefix}_SD_Fit_Data.npy",
        base / "Retrievals" / f"{prefix}_DataRetrievals.npy",
    )
    create_comparison_files(args.input_dir, args.output_dir, archive, base / "SDBinInfo")


if __name__ == "__main__":
    main()
