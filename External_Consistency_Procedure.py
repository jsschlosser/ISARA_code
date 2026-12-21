import Stats_Code
import Load_Size_Dists
import collect_netcdf as Collect_netCDF
import numpy as np
import numpy.matlib
import datetime
import itertools
from netCDF4 import Dataset
import matplotlib as mpl
import matplotlib.pyplot as plt 
from matplotlib.ticker import MaxNLocator
from matplotlib.dates import DayLocator, HourLocator, DateFormatter
from matplotlib import cm
from matplotlib.collections import PolyCollection
import matplotlib.colors as mcolors
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, LogNorm
from matplotlib.offsetbox import AnchoredText
from mpl_toolkits.basemap import Basemap
from mpl_toolkits import mplot3d
from mpl_toolkits.mplot3d import Axes3D
from pylab import rcParams
from statsmodels.stats.weightstats import DescrStatsW
from scipy.spatial import KDTree
from scipy.interpolate import pchip_interpolate
import warnings
warnings.simplefilter('ignore')
from pathlib import Path


MIN_TOTAL_AOD = 0.08
MIN_FINE_AOD_FRACTION = 0.95
COARSE_NUMBER_SD_BOUNDS = np.array(
    [-1, 0, .01, .03, .1, .3, 1, 3, 10, 30, 100, 400, 1000, 5000, 12000]
)
SIZE_PROFILE_DIAMETER_GRID = np.logspace(-3, np.log10(20), 150)


def _paired_extinction_mask(insitu, hsrl):
    """Identify finite paired extinction values on the same altitude grid."""
    return np.isfinite(insitu) & np.isfinite(hsrl)


def _nonnegative_lidar_ratio(values):
    values = np.ma.asarray(values, dtype=float).filled(np.nan)
    return np.where(np.isfinite(values) & (values >= 0), values, np.nan)


def _cloud_screened_leg_indices(indices, derived, time_count):
    if "cloud_screen_flag" not in derived:
        return indices
    flags = np.asarray(derived["cloud_screen_flag"])
    if flags.shape != (time_count,) or not np.isin(flags, (0, 1, 2)).all():
        raise ValueError("cloud_screen_flag must contain one valid status per time.")
    return indices[flags[indices] != 1]


def _plot_profile_has_enough_pairs(insitu, hsrl):
    return np.count_nonzero(_paired_extinction_mask(insitu, hsrl)) >= 4


def _available_rsp_component_indices(rsp_dictionary, rsp_modes):
    indices = [
        index for index, mode in enumerate(rsp_modes[:-1])
        if f"aerosol_reff_{mode}" in rsp_dictionary
    ]
    if not indices:
        raise ValueError("RSP file contains no supported aerosol component modes.")
    return indices


def _coarse_extinction_fraction(extinction, wavelength_index=1):
    """Ratio of binned coarse to total extinction at the same wavelength."""
    coarse = extinction[:, 1, wavelength_index, 0]
    total = extinction[:, -1, wavelength_index, 0]
    coarse_spread = extinction[:, 1, wavelength_index, 1]
    total_spread = extinction[:, -1, wavelength_index, 1]
    valid = np.isfinite(coarse) & np.isfinite(total) & (total > 0)
    fraction = np.divide(coarse, total, out=np.full_like(total, np.nan), where=valid)
    spread = np.full_like(total, np.nan)
    valid_spread = valid & np.isfinite(coarse_spread) & np.isfinite(total_spread)
    spread[valid_spread] = np.hypot(
        coarse_spread[valid_spread] / total[valid_spread],
        fraction[valid_spread] * total_spread[valid_spread] / total[valid_spread],
    )
    return np.column_stack((fraction, spread))


def _size_distribution_on_grid(diameter, number, target_diameter, min_valid):
    """Interpolate one distribution and calculate its area and volume."""
    valid = np.isfinite(diameter) & (diameter > 0) & np.isfinite(number) & (number > 0)
    if np.count_nonzero(valid) < min_valid:
        return np.full((len(target_diameter), 3), np.nan)
    source_diameter = diameter[valid]
    interpolated = pchip_interpolate(
        np.log10(source_diameter), number[valid], np.log10(target_diameter)
    )
    interpolated = np.maximum(interpolated, 0)
    interpolated[(target_diameter < source_diameter.min()) |
                 (target_diameter > source_diameter.max())] = 0
    return np.column_stack((
        interpolated,
        np.pi * target_diameter**2 * interpolated,
        np.pi * target_diameter**3 * interpolated / 6,
    ))


def _coarse_size_distribution(diameter, number, target_diameter):
    return _size_distribution_on_grid(diameter, number, target_diameter, 3)


def _fine_size_distributions(dry_diameter, ambient_diameter, number, target_diameter):
    return (
        _size_distribution_on_grid(dry_diameter, number, target_diameter, 2),
        _size_distribution_on_grid(ambient_diameter, number, target_diameter, 2),
    )


def _merge_ambient_size_distributions(target_diameter, fine_diameter, fine_number,
                                      fine_distribution, coarse_distribution):
    """Prefer fine data over CAS within the fine interpolation range."""
    valid = (np.isfinite(fine_diameter) & (fine_diameter > 0) &
             np.isfinite(fine_number) & (fine_number > 0))
    fine_support = np.zeros(len(target_diameter), dtype=bool)
    if np.count_nonzero(valid) >= 2:
        fine_support = ((target_diameter >= fine_diameter[valid].min()) &
                        (target_diameter <= fine_diameter[valid].max()))
    merged = fine_distribution.copy()
    use_coarse = (target_diameter > 1) & ~fine_support
    merged[use_coarse] = coarse_distribution[use_coarse]
    return merged


def _size_distribution_color_scale(bounds):
    """Build the existing discrete jet scale with white, gray, and black ends."""
    n_colors = len(bounds) - 1
    colors = plt.get_cmap("jet", n_colors)(np.linspace(0, 1, n_colors))
    colors[0] = [1, 1, 1, 1]
    colors[-1] = [0, 0, 0, 1]
    colors = np.vstack(([0.75, 0.75, 0.75, 1], colors))
    cmap = ListedColormap(colors)
    labels = [f"{value:g}" for value in bounds]
    labels[0], labels[-2], labels[-1] = "", f">{labels[-2]}", ""
    return cmap, mpl.colors.BoundaryNorm(bounds, cmap.N), labels


def _plot_extinction_components(
    extinction, accumulation_ext, backscatter, accumulation_bsc,
    sea_salt, dust, altitude_km, wavelengths,
):
    """Plot extinction and backscatter for selected modes and coarse assumptions."""
    sea_salt_mask = np.zeros(len(altitude_km), dtype=bool)
    dust_mask = np.zeros(len(altitude_km), dtype=bool)
    sea_salt_mask[sea_salt] = True
    dust_mask[dust] = True
    spherical_mask = ~(sea_salt_mask | dust_mask)
    all_bins = np.ones(len(altitude_km), dtype=bool)
    altitude_km = np.asarray(altitude_km)
    fig, axes = plt.subplots(2, len(wavelengths), figsize=(7, 6.7), sharey=True, squeeze=False)
    for wavelength_index, wavelength in enumerate(wavelengths):
        for row, (data, accumulation, xlabel) in enumerate((
            (extinction, accumulation_ext, r"$C_{\rm ext}$ (Mm$^{-1}$)"),
            (backscatter, accumulation_bsc, r"$C_{\rm bsc}$ (Mm$^{-1}$ sr$^{-1}$)"),
        )):
            ax = axes[row, wavelength_index]
            series = [
                ("Coarse: sea salt", data[:, 1, wavelength_index], sea_salt_mask, "tab:blue", "o"),
                ("Coarse: dust", data[:, 1, wavelength_index], dust_mask, "tab:orange", "s"),
                ("Coarse: spherical", data[:, 1, wavelength_index], spherical_mask, "tab:gray", "x"),
                ("Fine", data[:, 0, wavelength_index], all_bins, "tab:purple", "v"),
                ("Accumulation", accumulation[:, wavelength_index], all_bins, "tab:green", "^"),
                ("Total: selected model", data[:, -1, wavelength_index], all_bins, "black", "d"),
            ]
            for label, values, mask, color, marker in series:
                mean, spread = values[:, 0], values[:, 1]
                valid_error = mask & np.isfinite(mean) & np.isfinite(spread) & (spread >= 0)
                ax.errorbar(mean[valid_error], altitude_km[valid_error],
                            xerr=spread[valid_error], fmt="none", ecolor=color,
                            elinewidth=1.5, capsize=3)
                ax.plot(mean[mask], altitude_km[mask], linestyle="none",
                        marker=marker, markersize=7.5, color=color,
                        markeredgecolor=color if marker == "x" else "black",
                        markeredgewidth=1.5, label=label)
            if row == 0:
                ax.set_title(f"{wavelength} nm", fontsize=14)
            ax.set_xlabel(xlabel, fontsize=14)
            ax.set_xlim(left=0)
            ax.set_ylim(0, 6)
            ax.set_yticks(np.arange(0, 6))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            for spine in ax.spines.values():
                spine.set_linewidth(2)
            ax.tick_params(direction="in", length=8, width=2, labelsize=14)
            ax.add_artist(AnchoredText(
                f"({chr(ord('a') + row * len(wavelengths) + wavelength_index)})",
                prop=dict(size=14), frameon=False, loc="upper right",
            ))
    for row in range(2):
        axes[row, 0].set_ylabel("Altitude (km)", fontsize=14)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig


def _altitude_bin_indices(altitudes, bin_edges):
    """Assign samples to bins labeled by their lower altitude edge."""
    return np.digitize(altitudes, bin_edges) - 1


def _read_ambient_derived(dataset, assumption):
    """Read one assumption from combined products or a legacy single-assumption file."""
    scenario_index = None
    if "coarse_assumption" in dataset.dimensions:
        coordinate = dataset.variables["coarse_assumption"]
        meanings = coordinate.flag_meanings.split()
        flags = np.asarray(coordinate.flag_values)
        if assumption not in meanings or len(meanings) != len(flags):
            raise ValueError(f"Missing coarse assumption {assumption!r} in ambient product.")
        matches = np.flatnonzero(np.asarray(coordinate[:]) == flags[meanings.index(assumption)])
        if len(matches) != 1:
            raise ValueError(f"Invalid coordinate for coarse assumption {assumption!r}.")
        scenario_index = int(matches[0])
    output = {}
    for key, variable in dataset.groups["derived"].variables.items():
        if "time" not in variable.dimensions:
            continue
        selection = [slice(None)] * variable.ndim
        if "coarse_assumption" in variable.dimensions:
            if scenario_index is None:
                raise ValueError(f"Missing coarse-assumption coordinate for {key}.")
            selection[variable.dimensions.index("coarse_assumption")] = scenario_index
        output[key] = np.ma.asarray(variable[tuple(selection)], dtype=float).filled(np.nan)
    return output


def _rebin_extinction_weighted_ldr(altitudes, ldr, extinction, bin_edges):
    """Return altitude-binned LDR mean, sample spread, and valid extinction sums."""
    ldr = np.asarray(ldr, dtype=float)
    extinction = np.asarray(extinction, dtype=float)
    altitudes = np.asarray(altitudes)
    if ldr.ndim != 3 or extinction.shape != ldr.shape or altitudes.shape != (ldr.shape[1],):
        raise ValueError("LDR and extinction must match (profile, altitude, wavelength) and the altitude grid.")

    bin_indices = _altitude_bin_indices(altitudes, bin_edges)
    stats = np.full((len(bin_edges), ldr.shape[2], 2), np.nan)
    weight_sums = np.zeros((len(bin_edges), ldr.shape[2]))
    for bin_index in range(len(bin_edges)):
        selected = bin_indices == bin_index
        values = ldr[:, selected, :].reshape(-1, ldr.shape[2])
        weights = extinction[:, selected, :].reshape(-1, ldr.shape[2])
        valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
        weights = np.where(valid, weights, 0)
        values = np.where(valid, values, 0)
        total = np.sum(weights, axis=0)
        weight_sums[bin_index] = total
        mean = np.divide(
            np.sum(values * weights, axis=0), total,
            out=np.full(ldr.shape[2], np.nan), where=total > 0,
        )
        denominator = total**2 - np.sum(weights**2, axis=0)
        squared_deviation = np.where(valid, values - mean, 0)**2
        variance = np.divide(
            total * np.sum(weights * squared_deviation, axis=0),
            denominator, out=np.full(ldr.shape[2], np.nan), where=denominator > 0,
        )
        stats[bin_index, :, 0] = mean
        stats[bin_index, :, 1] = np.sqrt(variance)
    return stats, weight_sums


def _plot_ldr_profiles(ax, hsrl, insitu, altitude_km, line_width, wavelengths,
                       hsrl_colors, insitu_colors):
    for wavelength, hsrl_color, insitu_color, index in zip(
        wavelengths, hsrl_colors, insitu_colors, range(len(wavelengths))
    ):
        ax.errorbar(
            hsrl[:, index, 0], altitude_km, xerr=hsrl[:, index, 1],
            linestyle="none", elinewidth=line_width, ecolor=hsrl_color, capsize=3,
        )
        ax.plot(
            hsrl[:, index, 0], altitude_km, "D", color=hsrl_color,
            markeredgewidth=1.5, markersize=7.5, markeredgecolor="k",
            label=f"HSRL-2 {wavelength}",
        )
        ax.errorbar(
            insitu[:, index, 0], altitude_km, xerr=insitu[:, index, 1],
            linestyle="none", elinewidth=line_width, ecolor=insitu_color, capsize=3,
        )
        ax.plot(
            insitu[:, index, 0], altitude_km, "o", color=insitu_color,
            markeredgewidth=1.5, markersize=7.5, markeredgecolor="k",
            label=f"ISARA {wavelength}",
        )
    ax.legend(fontsize=5.5, loc="upper left", ncol=2, markerscale=0.7,
              handlelength=1, handletextpad=0.2, columnspacing=0.3, borderpad=0.3,
              title="Wavelength (nm)", title_fontsize=5.5)


def _plot_accumulation_veff(ax, veff, altitude_km, line_width,
                            rsp_value=None, rsp_uncertainty=None):
    if rsp_value is not None and np.isfinite(rsp_value):
        if rsp_uncertainty is not None and np.isfinite(rsp_uncertainty) and rsp_uncertainty >= 0:
            ax.axvspan(rsp_value - rsp_uncertainty, rsp_value + rsp_uncertainty,
                       alpha=0.3, color="xkcd:fuchsia")
        ax.axvline(rsp_value, color="xkcd:fuchsia", linestyle="--",
                   linewidth=line_width, label="RSP fine")
    ax.errorbar(
        veff[:, -1, 0], altitude_km, xerr=veff[:, -1, 1], fmt="o",
        color="black", markeredgewidth=1.5, markersize=7.5,
        elinewidth=line_width, capsize=3, linestyle="none", label="ISARA accumulation",
    )
    ax.legend(fontsize=6, loc="upper left")


def _extinction_cross_section(extinction, number):
    extinction = np.asarray(extinction, dtype=float)
    number = np.asarray(number, dtype=float)
    return np.divide(
        extinction, number, out=np.full_like(extinction, np.nan),
        where=np.isfinite(extinction) & np.isfinite(number) & (number > 0),
    )


def _plot_cross_section_profiles(ax, cross_sections, altitude_km, line_width,
                                 rsp_value=None, rsp_uncertainty=None):
    upper = ax.get_xlim()[1]
    for index, label, color, marker in (
        (0, "ISARA fine", "black", "o"),
        (-1, "ISARA accumulation", "tab:blue", "^"),
    ):
        values = cross_sections[:, index, 1, 0]
        spread = cross_sections[:, index, 1, 1]
        ax.errorbar(values, altitude_km, xerr=spread, fmt=marker, color=color,
                    markeredgecolor="black", markeredgewidth=1, markersize=5,
                    elinewidth=line_width, capsize=3, linestyle="none", label=label)
        finite = np.isfinite(values)
        if np.any(finite):
            errors = np.where(np.isfinite(spread[finite]), np.abs(spread[finite]), 0)
            upper = max(upper, np.max(values[finite] + errors))
    if rsp_value is not None and np.isfinite(rsp_value):
        bound = rsp_value
        if rsp_uncertainty is not None and np.isfinite(rsp_uncertainty) and rsp_uncertainty >= 0:
            ax.axvspan(rsp_value - rsp_uncertainty, rsp_value + rsp_uncertainty,
                       alpha=0.3, color="xkcd:fuchsia")
            bound += rsp_uncertainty
        ax.axvline(rsp_value, color="xkcd:fuchsia", linestyle="--",
                   linewidth=line_width, label="RSP fine")
        upper = max(upper, bound)
    ax.set_xlim(0, np.ceil(upper / 0.03) * 0.03)
    ax.legend(fontsize=6, loc="best")


def _reff_comparison_series(derived, indices):
    keys = ("fitted_fine_amb_r_eff", "fitted_accumulation_amb_r_eff",
            "reff_fit_correlation", "reff_fit_status", "las_dry_r_eff", "smps_dry_r_eff")
    available = [key in derived for key in keys]
    if not any(available):
        return {}
    if not all(available):
        raise ValueError("Ambient reff comparison diagnostics are incomplete.")
    correlation = np.ma.asarray(derived["reff_fit_correlation"], dtype=float).filled(np.nan)[indices]
    status = np.asarray(derived["reff_fit_status"])[indices]
    output = {}
    for mode in ("fine", "accumulation"):
        values = np.ma.asarray(derived[f"fitted_{mode}_amb_r_eff"], dtype=float).filled(np.nan)[indices]
        output[f"fitted_{mode}_high"] = np.where(
            (status == 0) & (correlation > 0.9), values, np.nan
        )
    for instrument in ("las", "smps"):
        output[f"{instrument}_dry_reff"] = np.ma.asarray(
            derived[f"{instrument}_dry_r_eff"], dtype=float
        ).filled(np.nan)[indices]
    return output


def _plot_fine_accumulation_reff(ax, reff, altitude_km, line_width, rsp_value=None,
                                 rsp_uncertainty=None, comparisons=None):
    """Plot in-situ fine and accumulation radii alongside the RSP fine radius."""
    upper_bounds = []
    for mode_index, label, color, marker in (
        (0, "In-situ fine", "black", "o"),
        (-1, "In-situ accumulation", "tab:blue", "^"),
    ):
        values = reff[:, mode_index, 0]
        uncertainty = reff[:, mode_index, 1]
        ax.errorbar(
            values, altitude_km, xerr=uncertainty, fmt=marker, color=color,
            markeredgecolor="black", markeredgewidth=1.0, markersize=5,
            elinewidth=line_width, capsize=3, linestyle="none", label=label,
        )
        finite = np.isfinite(values)
        if np.any(finite):
            errors = np.where(np.isfinite(uncertainty[finite]), np.abs(uncertainty[finite]), 0)
            upper_bounds.extend(values[finite] + errors)

    styles = (
        ("fitted_fine_high", "Fit fine, R > 0.9", "tab:green", "s", True),
        ("fitted_accumulation_high", "Fit accumulation, R > 0.9", "tab:purple", "D", True),
        ("las_dry_reff", "LAS dry, D < 1 um", "tab:orange", "v", True),
        ("smps_dry_reff", "SMPS dry", "tab:red", "P", True),
    )
    for key, label, color, marker, filled in styles:
        if comparisons is None or key not in comparisons:
            continue
        values, uncertainty = comparisons[key][:, 0], comparisons[key][:, 1]
        finite = np.isfinite(values)
        if not np.any(finite):
            continue
        ax.errorbar(
            values, altitude_km, xerr=uncertainty, fmt=marker, color=color,
            markerfacecolor=color if filled else "none", markersize=4,
            elinewidth=line_width, capsize=2, linestyle="none", label=label,
        )
        errors = np.where(np.isfinite(uncertainty[finite]), np.abs(uncertainty[finite]), 0)
        upper_bounds.extend(values[finite] + errors)

    if rsp_value is not None and np.isfinite(rsp_value):
        upper = rsp_value
        if rsp_uncertainty is not None and np.isfinite(rsp_uncertainty) and rsp_uncertainty >= 0:
            ax.axvspan(rsp_value-rsp_uncertainty, rsp_value+rsp_uncertainty, alpha=0.3, color="xkcd:fuchsia")
            upper += rsp_uncertainty
        ax.axvline(rsp_value, color="xkcd:fuchsia", linestyle="--", linewidth=line_width, label="RSP fine")
        upper_bounds.append(upper)

    upper_limit = max(0.25, np.ceil((max(upper_bounds, default=0) + 0.01) / 0.05) * 0.05)
    ax.set_xlim(0, upper_limit)
    has_comparisons = comparisons is not None and any(key in comparisons for key, *_ in styles)
    ax.legend(fontsize=6 if has_comparisons else 7, loc="best")


def _fine_aod_quality_mask(total_aod, fine_aod):
    """Require qualifying 355-nm total AOD and at least 95% fine AOD at shared wavelengths."""
    total_aod = np.asarray(total_aod, dtype=float)
    fine_aod = np.asarray(fine_aod, dtype=float)
    if total_aod.ndim != 2 or fine_aod.shape != total_aod.shape:
        raise ValueError("Fine and total RSP AOD arrays must have matching 2D shapes.")
    if total_aod.shape[1] < 2:
        raise ValueError("RSP fine and total AOD must include the shared 355- and 532-nm channels.")

    shared_total = total_aod[:, :2]
    shared_fine = fine_aod[:, :2]
    return (
        np.isfinite(shared_total[:, 0])
        & (shared_total[:, 0] > MIN_TOTAL_AOD)
        & np.all(np.isfinite(shared_total) & np.isfinite(shared_fine), axis=1)
        & np.all(shared_total > 0, axis=1)
        & np.all(
            (shared_fine >= MIN_FINE_AOD_FRACTION * shared_total)
            & (shared_fine <= shared_total),
            axis=1,
        )
    )


def _select_aod_consistent_matches(
    matches_rsp,
    matches_hsrl,
    rsp_tree,
    hsrl_tree,
    is_tree,
    rsp_total_aod,
    rsp_fine_aod,
    hsrl_total_aod,
    rsp_costfunction,
    aod_agreement_tolerance,
):
    """Choose qualified per-in-situ RSP/HSRL pairs with agreeing shared AOD.

    Candidate lists are generated with the existing spatiotemporal search
    radius. RSP candidates must pass the fine-AOD fraction and total-AOD gates;
    HSRL candidates must pass the total-AOD gate. Since HSRL provides no
    fine/coarse AOT partition, its candidates inherit the fine-fraction gate
    from the corresponding RSP scene. For each in-situ point, the nearest pair
    is selected when shared total AOD agrees; otherwise the qualified candidate
    lists are retained as a fallback.
    """
    selected_rsp = []
    selected_hsrl = []
    n_shared_wavelengths = min(rsp_total_aod.shape[1], hsrl_total_aod.shape[1])
    rsp_quality = _fine_aod_quality_mask(rsp_total_aod, rsp_fine_aod)
    hsrl_quality = (
        np.isfinite(hsrl_total_aod[:, 0])
        & (hsrl_total_aod[:, 0] > MIN_TOTAL_AOD)
    )

    for is_index, (rsp_candidates, hsrl_candidates) in enumerate(zip(matches_rsp, matches_hsrl)):
        rsp_candidates = np.asarray(rsp_candidates, dtype=int)
        hsrl_candidates = np.asarray(hsrl_candidates, dtype=int)
        quality_rsp_candidates = np.array([], dtype=int)
        quality_hsrl_candidates = np.array([], dtype=int)
        pair_selected = False

        if rsp_candidates.size and hsrl_candidates.size and n_shared_wavelengths:
            quality_rsp_candidates = rsp_candidates[
                rsp_quality[rsp_candidates]
                & np.isfinite(rsp_costfunction[rsp_candidates])
                & (rsp_costfunction[rsp_candidates] < 0.15)
            ]
            quality_hsrl_candidates = hsrl_candidates[hsrl_quality[hsrl_candidates]]
            if not quality_rsp_candidates.size or not quality_hsrl_candidates.size:
                continue

            rsp_aod = rsp_total_aod[quality_rsp_candidates, :n_shared_wavelengths]
            hsrl_aod = hsrl_total_aod[quality_hsrl_candidates, :n_shared_wavelengths]
            aod_difference = np.abs(rsp_aod[:, None, :] - hsrl_aod[None, :, :])
            shared_finite = np.isfinite(rsp_aod[:, None, :]) & np.isfinite(hsrl_aod[None, :, :])
            agrees = (
                np.any(shared_finite, axis=2)
                & np.all(~shared_finite | (aod_difference <= aod_agreement_tolerance), axis=2)
            )
            agreeing_pairs = np.argwhere(agrees)

            if agreeing_pairs.size:
                rsp_distance = np.linalg.norm(
                    rsp_tree.data[quality_rsp_candidates] - is_tree.data[is_index],
                    axis=1,
                )
                hsrl_distance = np.linalg.norm(
                    hsrl_tree.data[quality_hsrl_candidates] - is_tree.data[is_index],
                    axis=1,
                )
                pair_distances = (
                    rsp_distance[agreeing_pairs[:, 0]]
                    + hsrl_distance[agreeing_pairs[:, 1]]
                )
                nearest_pair = agreeing_pairs[np.argmin(pair_distances)]
                selected_rsp.append(quality_rsp_candidates[nearest_pair[0]])
                selected_hsrl.append(quality_hsrl_candidates[nearest_pair[1]])
                pair_selected = True

        if not pair_selected:
            selected_rsp.extend(quality_rsp_candidates)
            selected_hsrl.extend(quality_hsrl_candidates)

    return np.unique(selected_rsp), np.unique(selected_hsrl)


def CaseStudy(
    camp_name,
    Insitu_Spherical_Retrieval_filename,
    Insitu_Nonspherical_Retrieval_filename,
    Insitu_Nonspherical_Retrieval_filename_2,
    RSP_Filename,
    HSRL2_Filename,
    ouput_filename_suffix,
    time_separation_constraint,
    spatial_separation_constraint,
    out_directory_name,
    source_key_vars,
    LegID_dictionary,
    aod_agreement_tolerance=0.04,
    output_directory_path=None,
):
    """
    Performs a external closure analysis on between data from in-situ, RSP, HSRL files taken on the same day with coincident measurements.   

    Where both remote-sensing instruments have nearby observations, the nearest
    RSP/HSRL pair is preferred when total AOD agrees within the configured
    tolerance at every shared finite wavelength (355 and/or 532 nm). The
    RSP total is summed from its fine, coarse, and dust modes; wavelengths with
    a missing component are not used to form a pair. The existing
    spatial/temporal candidate selection is retained for individual instruments
    when no agreeing pair is available.
    
    :Authors: Joseph Schlosser
    :Revised: 4 Aug 2026
    :Language Revision: Python 3.12.13 (Ubuntu 26.04 LTS)    

    Requirements
    ------------ 
    * ``numpy``
    * ``datetime``
    * ``itertools``
    * ``netCDF4``
    * ``matplotlib``
    * ``mpl_toolkits``
    * ``pylab``
    * ``statsmodels``
    * ``scipy``

    :param camp_name: campaign name assocaiated with data file directory.
    :type camp_name: str
    :param Insitu_Spherical_Retrieval_filename: in-situ data file where coarse-mode assumed spherical.
    :type Insitu_Spherical_Retrieval_filename: str
    :param Insitu_Nonspherical_Retrieval_filename: in-situ data file where coarse-mode assumed non-spherical type 1.
    :type Insitu_Nonspherical_Retrieval_filename: str    
    :param Insitu_Nonspherical_Retrieval_filename_2: in-situ data file where coarse-mode assumed non-spherical type 2.
    :type Insitu_Nonspherical_Retrieval_filename_2: str
    :param RSP_Filename: RSP data file.
    :type RSP_Filename: str    
    :param HSRL2_Filename: HSRL data file.
    :type HSRL2_Filename: str  
    :param ouput_filename_suffix: output filename suffix.
    :type ouput_filename_suffix: str  
    :param time_separation_constraint: maximum allowed time separation in minutes.
    :type time_separation_constraint: int
    :param spatial_separation_constraint: maximum allowed spatial separation in km.
    :type spatial_separation_constraint: int  
    :param out_directory_name: ouput directory filename.
    :type out_directory_name: str  
    :param source_key_vars: source variable names that are dependent on each mission/insturment suite.    
    :type source_key_vars: str     
    :param LegID_dictionary: filename correspoding to the file with datetimes of interest.
    :type LegID_dictionary: str                       
    :param aod_agreement_tolerance: Maximum absolute total-AOD difference between paired RSP and HSRL observations; defaults to 0.04.
    :type aod_agreement_tolerance: float
    :param output_directory_path: Optional output directory for figures and tables.
    :type output_directory_path: str or pathlib.Path
    :returns: output_dictionary
    :rtype: dictionary
    """ 
    if not np.isfinite(aod_agreement_tolerance) or aod_agreement_tolerance < 0:
        raise ValueError("aod_agreement_tolerance must be a finite, non-negative value")
    
    def flatten(l):
        """
        Flattens a list of lists into a single continuous list. 

        :param l: A list containing sublists to be flattened.
        :type l: list of lists
        :returns: A single flat list containing all items from the sublists.
        :rtype: list
        """
        return [item for sublist in l for item in sublist]  

    def Line(m,x,b):
        """
        Calculates the y-value of a linear equation (y = mx + b).   

        :param m: The slope of the line.
        :type m: float or int
        :param x: The independent variable (x-coordinate).
        :type x: float, int, or numpy.ndarray
        :param b: The y-intercept of the line.
        :type b: float or int
        :returns: The calculated y-value(s).
        :rtype: float, int, or numpy.ndarray
        """
        y = m*x + b
        return y

                           
    def getPercentileList(prctile,suffix):
        """
        Create a list of desired percentiles formatted with a specific suffix.  

        :param prctile: A sequence of percentile numbers to be formatted.
        :type prctile: list or numpy.ndarray
        :param suffix: A string to append to the end of each formatted percentile string.
        :type suffix: str
        :returns: An array of formatted percentile strings.
        :rtype: numpy.ndarray
        """
        prctile_lst = np.array([f"{x}_percentile_{suffix}" for x in prctile])
        return prctile_lst 

    def compute_weighted_stats(values, weights):
        """
        Computes weighted mean and weighted sample standard deviation along axis 0,
        ignoring np.nan values.

        :param values: Input array to compute the statistics over.
        :type values: np.ndarray of shape (M, N) or (M, N, P)
        :param weights: An array of weights associated with the values.
        :type weights: np.ndarray of shape (M,) or matching 'values' shape
        :returns: An array where the last dimension holds [weighted_mean, weighted_sample_std].
        :rtype: np.ndarray of shape (N, 2) or (N, P, 2)
        """
        nan_mask = np.isnan(values)# 1. Identify where NaNs live
        
        if weights.ndim == 1:# 2. Standardize weights to match values shape if they are 1D
            broadcast_shape = [values.shape[0]] + [1] * (values.ndim - 1)
            w_full = np.broadcast_to(weights.reshape(broadcast_shape), values.shape).copy()
        else:
            w_full = weights.copy()
        w_full[nan_mask] = 0.0# 3. Suppress NaN impact: set weight to 0.0 and replace NaN with 0.0
        v_clean = np.where(nan_mask, 0.0, values)
        sum_w = np.sum(w_full, axis=0)# 4. Total up valid weights and squared weights along axis 0
        sum_w2 = np.sum(w_full**2, axis=0)
        valid_counts = np.sum(~nan_mask, axis=0)# Count non-NaN data points per grid pixel to ensure we have at least 2 points
        sum_w_safe = np.where(sum_w == 0, np.nan, sum_w)# Catch any slices that have insufficient data to prevent a 0/0 or negative error
        weighted_mean = np.sum(v_clean * w_full, axis=0) / sum_w_safe# 5. Calculate Weighted Mean
        mean_expanded = np.expand_dims(weighted_mean, axis=0)# 6. Calculate Weighted Sample Standard Deviation (Unbiased). Expand mean back along axis 0 so it broadcasts cleanly against v_clean
        biased_variance = np.sum(w_full * (v_clean - mean_expanded)**2, axis=0) / sum_w_safe# Compute biased variance first
        denominator_correction = sum_w_safe**2 - sum_w2# Apply the unbiased sample correction factor for Reliability Weights:Correction = 1 / (1 - (sum(w^2) / sum(w)^2)), which simplifies to: sum(w)^2 / (sum(w)^2 - sum(w^2))
        safe_denom = np.where((denominator_correction <= 0) | (valid_counts < 2), np.nan, denominator_correction)# Guard against division by zero and force NaN if fewer than 2 valid elements exist
        unbiased_variance = biased_variance * (sum_w_safe**2 / safe_denom)
        weighted_sample_std = np.sqrt(unbiased_variance)
        output = np.stack([weighted_mean, weighted_sample_std], axis=-1)# 7. Stack metrics along a new trailing axis. Position 0: Mean | Position 1: Sample Std Dev
        
        return output

    def rebin_3d_by_altitude(altitudes, data, bin_edges):
        """
        Rebins an (M, N, P) array along its second axis (N) using altitude bins,
        collapsing both M and N dimensions to produce an (A, P, 2) output.      

        :param altitudes: 1D array matching the second dimension of 'data'.
        :type altitudes: np.ndarray of shape (N,)
        :param data: Input array. Can contain np.nan.
        :type data: np.ndarray of shape (M, N, P)
        :param bin_edges: 1D array defining the edges of the target altitude bins.
        :type bin_edges: np.ndarray of shape (A + 1,)
        :returns: Output array where the final dimension contains [mean, sample_std_dev].
        :rtype: np.ndarray of shape (A, P, 2)
        """
        M, N, P = data.shape
        A = len(bin_edges) 
        bin_indices = _altitude_bin_indices(altitudes, bin_edges)
        output = np.full((A, P, 2), np.nan)# 2. Allocate the output array tracking the target shape (A, P, 2)
        for bin_idx in range(A):# 3. Loop through each target bin
            # Find which indices of axis N fall into the current bin
            matching_indices = np.where(bin_indices == bin_idx)
            if len(matching_indices) == 0:
                continue  # Leave bin as np.nan if no data points match
            bin_data = data[:, matching_indices, :]# Extract relevant subset along axis 1 -> Shape: (M, matching_count, P)
            # Flatten the M and matching_count dimensions into a single sample dimension
            # Shape becomes: (M * matching_count, P)
            bin_data_flat = bin_data.reshape(-1, P)
            nan_mask = np.isnan(bin_data_flat)# 4. Handle NaNs by masking
            valid_counts = np.sum(~nan_mask, axis=0)# Calculate valid entry counts per grid point (P) along axis 0
            clean_data = np.where(nan_mask, 0.0, bin_data_flat)# Suppress NaNs by turning them to 0 for sum operations
            safe_counts_mean = np.where(valid_counts == 0, np.nan, valid_counts)# 5. Compute the Mean. Prevent divide by zero where a grid cell has 0 valid values
            bin_mean = np.sum(clean_data, axis=0) / safe_counts_mean
            mean_expanded = np.expand_dims(bin_mean, axis=0) # 6. Compute the Sample Standard Deviation (ddof=1). Expand the mean vector back along axis 0 to match clean_data shape for broadcasting
            sq_deviations = np.sum(np.where(nan_mask, 0.0, (clean_data - mean_expanded) ** 2), axis=0)# Sum of squared deviations along axis 0
            safe_counts_std = np.where(valid_counts <= 1, np.nan, valid_counts - 1)# Guard for sample size (ddof=1 requires at least 2 points)
            bin_std = np.sqrt(sq_deviations / safe_counts_std)
            bin_std[np.isnan(bin_std)]==0
            output[bin_idx, :, 0] = bin_mean# 7. Pack results into the output array along the bin axis (A)
            output[bin_idx, :, 1] = bin_std
            
        return output


    def rebin_sum_2d_by_altitude(altitudes, data, bin_edges):
        """
        Rebins an (N, M) array along its first axis (N) using altitude bins,
        calculating the sum of all rows that fall into each target bin.     

        :param altitudes: 1D array containing the original fine altitude coordinates.
        :type altitudes: np.ndarray of shape (N,)
        :param data: 2D array to be aggregated. Can contain np.nan.
        :type data: np.ndarray of shape (N, M)
        :param bin_edges: 1D array defining the edges of the coarser target altitude bins.
        :type bin_edges: np.ndarray of shape (A + 1,)
        :returns: Output array containing the sum of valid elements per bin.
        :rtype: np.ndarray of shape (A, M)
        """
        N, M = data.shape
        A = len(bin_edges) 
        bin_indices = _altitude_bin_indices(altitudes, bin_edges)
        output_sums = np.full((A, M),np.nan)# 2. Allocate the output array tracking the target shape (A, M). 
        for bin_idx in range(A):# 3. Loop through each target bin to aggregate rows
            matching_indices = np.where(bin_indices == bin_idx)[0]
            bin_data = data[matching_indices, :]
            output_sums[bin_idx, :] = np.nansum(bin_data, axis=0)
        return output_sums


    def bin_data(x_data, y_data, grid, bin_indices=None):
        """
        Computes binned means and standard deviations across one or more dimensions of Y.       

        :param x_data: 1D array of length N.
        :type x_data: np.ndarray
        :param y_data: Array to be binned along with x_data.
        :type y_data: np.ndarray of shape (N,), (N, M), or (N, M, P)
        :param grid: 1D array defining bin edges.
        :type grid: np.ndarray
        :returns: 
            Binned means and standard deviations.
            - If y_data is (N,): Array of shape (n_bins, 2) -> [mean, std]
            - If y_data is (N, M): Array of shape (n_bins, M, 2) -> [..., 0]=mean, [..., 1]=std
            - If y_data is (N, M, P): Array of shape (n_bins, M, P, 2) -> [..., 0]=mean, [..., 1]=std
        :rtype: array
        """
        #
        orig_ndim = y_data.ndim #1. Track original dimensions to format the output later
        if orig_ndim == 1:# 2. Normalize y_data to always be a 3D matrix: (N, M, P)
            y_3d = y_data[:, np.newaxis, np.newaxis]  # (N,) -> (N, 1, 1)
        elif orig_ndim == 2:
            y_3d = y_data[:, :, np.newaxis]           # (N, M) -> (N, M, 1)
        elif orig_ndim == 3:
            y_3d = y_data
        else:
            raise ValueError("y_data must be a 1D, 2D, or 3D array.")
        n_bins = len(grid) 
        _, M, P = y_3d.shape
        if bin_indices is None:
            bin_indices = _altitude_bin_indices(x_data, grid)
        valid_mask = (bin_indices >= 0) & (bin_indices < n_bins)
        v_indices = bin_indices[valid_mask]
        v_y = y_3d[valid_mask]                    # Shape: (n_valid, M, P)
        sum_y = np.zeros((n_bins, M, P))# 4. Multi-dimensional accumulation via advanced indexing
        sum_y2 = np.zeros((n_bins, M, P))
        valid_counts = np.zeros((n_bins, M, P), dtype=int)
        finite_mask = np.isfinite(v_y)
        v_y_clean = np.where(finite_mask, v_y, 0)
        idx_tuple = (v_indices, slice(None), slice(None))# Explicitly index axis 0 with v_indices, while taking all elements of axes 1 and 2
        np.add.at(sum_y, idx_tuple, v_y_clean)
        np.add.at(sum_y2, idx_tuple, v_y_clean**2)
        np.add.at(valid_counts, idx_tuple, finite_mask)
        bin_means = np.full((n_bins, M, P), np.nan)# 6. Calculate Vectorized Means
        has_data = valid_counts > 0
        bin_means[has_data] = sum_y[has_data] / valid_counts[has_data]
        bin_stdevs = np.full((n_bins, M, P), np.nan)# 7. Calculate Vectorized Sample Standard Deviations (ddof=1)
        has_enough_data = valid_counts > 1
        variance = (sum_y2[has_enough_data] - (sum_y[has_enough_data]**2 / valid_counts[has_enough_data])) / (valid_counts[has_enough_data] - 1)
        bin_stdevs[has_enough_data] = np.sqrt(np.clip(variance, 0, None))
        bin_stdevs[np.isnan(bin_stdevs)]=0
        out = np.stack([bin_means, bin_stdevs], axis=-1)# 8. Stack outputs along the final axis -> Shape: (n_bins, M, P, 2)
        if orig_ndim == 1:# 9. Dynamically reshape back to match input dimensionality expectations
            # (n_bins, 1, 1, 2) -> Squeeze out the extra M and P dimensions -> (n_bins, 2)
            return np.squeeze(out, axis=(1, 2))
        elif orig_ndim == 2:
            return np.squeeze(out, axis=2)# (n_bins, M, 1, 2) -> Squeeze out the extra P dimension -> (n_bins, M, 2)
        else:
            return out
    
    def sample_stats(data):
        """
        Compute mean and sample standard deviation along dimension M (axis=0),
        ignoring np.nan values. 

        :param data: The input array to compute statistics over.
        :type data: numpy.ndarray of shape (M, N, P)
        :returns: An array stacked with mean and sample standard deviation along the last dimension.
        :rtype: numpy.ndarray of shape (N, P, 2)
        """
        mean_data = np.nanmean(data, axis=0)
        sample_stdev = np.nanstd(data, axis=0, ddof=1)
        return np.stack([mean_data, sample_stdev], axis=-1)# Combine outputs into shape (N, P, 2); Axis -1 stacks them along a new trailing dimension
 
    def haversine_distance(lat1, lon1, lat2, lon2, earth_radius=6371.0):
        """
        Calculates the Great-Circle distance between two sets of lat/lon points in km. From https://www.movable-type.co.uk/scripts/latlong.html.
        a = sin²(Δφ/2) + cos φ1 ⋅ cos φ2 ⋅ sin²(Δλ/2)
        c = 2 ⋅ atan2( √a, √(1−a) )
        d = R ⋅ c
        where   φ is latitude, λ is longitude, R is earth’s radius
        (mean radius = 6,371km); note that angles need to be in radians
        to pass to trig functions.
        
        :param lat1: Latitude of the first point in degrees.
        :type lat1: float or numpy.ndarray
        :param lon1: Longitude of the first point in degrees.
        :type lon1: float or numpy.ndarray
        :param lat2: Latitude of the second point in degrees.
        :type lat2: float or numpy.ndarray
        :param lon2: Longitude of the second point in degrees.
        :type lon2: float or numpy.ndarray
        :param earth_radius: Radius of the earth in kilometers. Defaults to 6371.0.
        :type earth_radius: float, optional
        :returns: The Great-Circle distance between the points in kilometers.
        :rtype: float or numpy.ndarray
        """
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
        c = 2 * np.arcsin(np.sqrt(a))
        return earth_radius * c

    def gen_KDtree(points, time_scale_factor):
        """
        Convert [lat, lon, time] array (lat/lon in degrees) to 3D Cartesian 
        coordinates on a unit sphere, append scaled time, and construct a KDTree.   

        :param points: 2D array where columns correspond to latitude, longitude, and time.
        :type points: numpy.ndarray of shape (N, 3)
        :param time_scale_factor: Scaling factor applied to the time dimension.
        :type time_scale_factor: float
        :returns: A KDTree built from the (x, y, z, scaled_time) coordinates.
        :rtype: scipy.spatial.KDTree
        """
        lat = np.radians(points[:, 0])
        lon = np.radians(points[:, 1])
        tim = points[:, 2]
        x = np.cos(lat) * np.cos(lon)
        y = np.cos(lat) * np.sin(lon)
        z = np.sin(lat)
        t_scale = tim*time_scale_factor
        xyzt = np.column_stack((x, y, z, t_scale))
        tree_out = KDTree(xyzt)
        return tree_out

    earth_radius = 6371.0 #km
    theta = spatial_separation_constraint / earth_radius# Calculate Spatial Search Radius (3D chord length)
    r_spatial  = 2 * np.sin(theta / 2) # Calculate the Time Scaling Factor. We want MAX_TIME_HOURS to mathematically equal r_spatial in the tree
    
    time_scale_factor = r_spatial / (time_separation_constraint / 60)
    # Define the Total 4D Search Radius for the tree. Because Euclidean distance combines both: radius = sqrt(r_spatial^2 + r_time^2)
    # Since we scaled them to be equal at their thresholds, r_time equals r_spatial
    r_4d = np.sqrt(r_spatial**2 + r_spatial**2)

    bds1 = np.vstack((np.hstack((0,1,2,range(50,600,50))),np.hstack((0,1,2,range(10,120,10)))))
    bds2 = np.vstack((np.hstack((0,1,2,range(10,120,10))),np.hstack((0,1,2,range(5,60,5)))))
    bds3 = np.vstack((np.hstack((0,1,2,range(10,120,10))),np.hstack((0,1,2,range(5,60,5)))))
    N = len(bds1[0,:])-1
    Jet = plt.get_cmap('jet', N)
    newcolors = Jet(np.linspace(0, 1, N))
    wht = np.array([1, 1, 1, 1])
    gry = np.array([0.75, 0.75, 0.75, 1])
    blk = np.array([0, 0, 0, 1])
    newcolors[0, :] = wht
    newcolors[-1, :] = blk
    newcolors = np.vstack((gry,newcolors))
    cmap = ListedColormap(newcolors)    

    #cmap = 'jet'
    fs =14
    lw = 1.5
    rcParams['font.size'] = fs
    #rcParams['axes.formatter.useoffset'] = False    
    plt.rcParams.update({'font.size': fs})
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']   
    plt.rcParams.update({'font.size': fs})
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']   #
    plt.rcParams.update({'mathtext.fontset': 'stix',
     'mathtext.rm': 'Times New Roman',
     'mathtext.it': 'Times New Roman:italic',
     'mathtext.bf': 'Times New Roman:bold'})


    N1 = 10 # number of possible segments to be consistent with the collocation procedure
    rsp_scn_dur = 60/72 # seconds per rsp scan 
    tres = 60 # native hsrl-2 extinction temporal resolution in seconds
    ares = 225 # native hsrl-2 extinction vertical resolution in meters
    HSRLAerosolType = {}
    HSRLAerosolType["Ice"] = 1 
    HSRLAerosolType["Dusty_Mix"] = 2
    HSRLAerosolType["Marine"] = 3
    HSRLAerosolType["Urban_Pollution"] = 4
    HSRLAerosolType["Smoke"] = 5
    HSRLAerosolType["Fresh_Smoke"] = 6
    HSRLAerosolType["Pol_Marine"] = 7
    HSRLAerosolType["Dust"] = 8
    HSRLAerosolType["untyped_ambiguous_1"] = 9
    HSRLAerosolType["untyped_ambiguous_2"] = 10
    D_grd = {}
    D_grd["dpg"] = SIZE_PROFILE_DIAMETER_GRID

    IS_Dataset_spheres = Dataset(Insitu_Spherical_Retrieval_filename,'r')
    IS_Dataset_nonspheres = {}
    IS_Dataset_nonspheres[0] = Dataset(Insitu_Nonspherical_Retrieval_filename,'r')
    IS_Dataset_nonspheres[1] = Dataset(Insitu_Nonspherical_Retrieval_filename_2,'r')
    wvl = IS_Dataset_spheres.variables['wavelength'][:]
    wvl_ID = np.array([np.where(wvl==355)[0],np.where(wvl==532)[0],np.where(wvl==1064)[0]])

    source_dict = {}
    source_dict['timestart'] = IS_Dataset_spheres.groups['source'].variables['Time_Start'][:]
    source_dict['timestop'] = IS_Dataset_spheres.groups['source'].variables['Time_Stop'][:]
    source_dict['datetime_Start'] = IS_Dataset_spheres.groups['source'].variables['datetime_Start'][:] 
    source_dict['datetime_Stop'] = IS_Dataset_spheres.groups['source'].variables['datetime_Stop'][:]    
    for key in source_key_vars:
        if source_key_vars[key] in IS_Dataset_spheres.groups['source'].variables:
            source_dict[key] = IS_Dataset_spheres.groups['source'].variables[source_key_vars[key]][:]
        else:
            source_dict[key] = np.full(len(IS_Dataset_spheres.groups['source'].variables['Time_Start'][:]),np.nan)

    ssa_m = source_dict["ssa_m"]
    ssa_m = np.where(ssa_m == '--', np.nan, ssa_m)

    derived_dict_spheres = _read_ambient_derived(IS_Dataset_spheres, "sphere")
    derived_dict_nonspheres = {
        0: _read_ambient_derived(IS_Dataset_nonspheres[0], "sea_salt"),
        1: _read_ambient_derived(IS_Dataset_nonspheres[1], "dust"),
    }

    coarseflg = None    
    coarse_coordinate = (
        "coarse_diameter" if "coarse_diameter" in IS_Dataset_spheres.variables
        else "coarse-diameter"
    )
    if coarse_coordinate in IS_Dataset_spheres.variables:
        coarseflg = 1
        L_csd = len(IS_Dataset_spheres.variables[coarse_coordinate][:])
        coarse_diameter = IS_Dataset_spheres.variables[coarse_coordinate][:]
        crsidx_5um = np.where((coarse_diameter>5))[0]
        coarse_dndlogdp = derived_dict_spheres['coarse_dndlogdp'][:,:]
        N_5um = np.trapezoid(coarse_dndlogdp[:,crsidx_5um],x=np.log10(coarse_diameter[crsidx_5um]),axis=1)
        N_5um = np.where(N_5um == '--', np.nan, N_5um)

    HSRL2_Dictionary = Collect_netCDF.grabHSRL2(HSRL2_Filename)# convert hsrl data from their netcdf files to dictionaries using the Collect_netCDF procedures 
    HSRL_data = {}
    HSRL_data["time"] = np.array(HSRL2_Dictionary["hsrl2_time_array"])*3600
    L_hsrl2_time = len(HSRL_data["time"])    
    HSRL_data["frmttime"] = np.array(HSRL2_Dictionary["hsrl2_frmttimedata"],dtype="datetime64[s]") 
    hsrl_altgrd = np.array(HSRL2_Dictionary["DataProducts"]["Altitude"])[0]  
    L_hsrl2_alt = len(hsrl_altgrd)
    altgrid = np.arange(0,9000,150)
    HSRL_data["lat"] = np.squeeze(np.array(HSRL2_Dictionary["Nav_Data"]["gps_lat"]))  
    HSRL_data["lon"] = np.squeeze(np.array(HSRL2_Dictionary["Nav_Data"]["gps_lon"])) 
    ares = hsrl_altgrd[1]-hsrl_altgrd[0] #
    
    HSRL_wvl = np.array([355,532,1064]).astype(int)
    n_wvl = len(HSRL_wvl)
    HSRL_data["ext"] = np.full((L_hsrl2_time,L_hsrl2_alt,n_wvl),np.nan)
    HSRL_data["bsc"] = np.full((L_hsrl2_time,L_hsrl2_alt,n_wvl),np.nan)
    HSRL_data["ldr"] = np.full((L_hsrl2_time,L_hsrl2_alt,n_wvl),np.nan)
    HSRL_data["lr"] = np.full((L_hsrl2_time,L_hsrl2_alt,n_wvl-1),np.nan)
    HSRL_data["aod"] = np.full((L_hsrl2_time,n_wvl-1),np.nan)
    for iwvl in range(n_wvl):
        HSRL_data["ext"][:,:,iwvl] = np.array(HSRL2_Dictionary["DataProducts"][f"{HSRL_wvl[iwvl]}_ext"])*pow(10,3) # km-1-> Mm-1
        HSRL_data["bsc"][:,:,iwvl] = np.array(HSRL2_Dictionary["DataProducts"][f"{HSRL_wvl[iwvl]}_bsc_cloud_screened"])*pow(10,3) # km-1.sr-1 -> Mm-1.sr-1
        HSRL_data["ldr"][:,:,iwvl] = np.array(HSRL2_Dictionary["DataProducts"][f"{HSRL_wvl[iwvl]}_aer_dep_cloud_screened"])     
        if HSRL_wvl[iwvl] != 1064:
            HSRL_data["lr"][:,:,iwvl] = _nonnegative_lidar_ratio(
                HSRL2_Dictionary["DataProducts"][f"{HSRL_wvl[iwvl]}_Sa"]
            ) # sr
            HSRL_data["aod"][:,iwvl] = np.squeeze(HSRL2_Dictionary["DataProducts"][f"{HSRL_wvl[iwvl]}_AOT_hi"])
    aotflg = np.where(
        ~np.isfinite(HSRL_data["aod"][:, 0])
        | (HSRL_data["aod"][:, 0] <= MIN_TOTAL_AOD)
    )
    HSRL_data["aod"][aotflg,:] = np.nan
    HSRL_data["ext"][aotflg,:,:] = np.nan
    HSRL_data["bsc"][aotflg,:,:] = np.nan
    HSRL_data["ldr"][aotflg,:,:] = np.nan
    if "Aerosol_ID" in HSRL2_Dictionary["DataProducts"]:
        HSRL_data["aid"] = np.array(HSRL2_Dictionary["DataProducts"]["Aerosol_ID"])
        HSRL_data["aid"][aotflg,:] = np.nan
    else:
        HSRL_data["aid"] = np.full((L_hsrl2_time,L_hsrl2_alt),np.nan)#

    RSP_Dictionary = Collect_netCDF.grabRSP(RSP_Filename) # convert rsp data from their netcdf files to dictionaries using the Collect_netCDF procedures 
    RSP_data = {}
    RSP_data["time"] = np.array(RSP_Dictionary["rsp_time_array"])*3600 # convert decimal HAM to SAM
    flightindx = np.where(((RSP_data["time"] >= HSRL_data["time"][0])&(RSP_data["time"] <= HSRL_data["time"][-1])))[0]
    RSP_data["time"] = RSP_data["time"][flightindx]
    L_rsptime = len(RSP_data["time"])#
    RSP_data["costfunction"] = np.array(RSP_Dictionary["retrieval_normalized_cost_function_total"][flightindx])
    RSP_data["frmttime"] = np.array(RSP_Dictionary["rsp_frmttimedata"])[flightindx]# assign variables for the formatted time (YYYY:MM:DD hh:mm:ss UTC) and time array (decimal HAM UTC) from RSP
    rsp_dur = rsp_scn_dur*int(RSP_Dictionary["rsp_navg_scn"])/2 # calculate and store RSP scan time using scan duration and number of scans 
    RSP_data["lat"] = np.squeeze(np.array(RSP_Dictionary["lat"][flightindx]))
    RSP_data["lon"] = np.squeeze(np.array(RSP_Dictionary["lon"][flightindx]))
    RSP_data["iri_f"] = np.array(RSP_Dictionary["aerosol_imag_fine_556"][flightindx])
    RSP_data["rri_f"] = np.array(RSP_Dictionary["aerosol_real_fine_556"][flightindx])
    RSP_data["iri_f_unc"] = np.array(RSP_Dictionary["aerosol_imag_fine_556_unc"][flightindx])
    RSP_data["rri_f_unc"] = np.array(RSP_Dictionary["aerosol_real_fine_556_unc"][flightindx])
    modes = np.array(["fine","coarse","total"])
    n_modes = len(modes)
    rsp_modes = np.array(["fine","coarse","dust","total"])
    n_rsp_modes = len(rsp_modes)
    n_rsp_components = n_rsp_modes - 1
    rsp_mode_index = {mode: index for index, mode in enumerate(rsp_modes)}
    available_rsp_component_indices = _available_rsp_component_indices(
        RSP_Dictionary, rsp_modes
    )
    missing_rsp_modes = [
        rsp_modes[index] for index in range(n_rsp_components)
        if index not in available_rsp_component_indices
    ]
    if missing_rsp_modes:
        print(
            "RSP retrieval does not provide component modes "
            f"{', '.join(missing_rsp_modes)}; leaving those comparisons unavailable."
        )
    RSP_data["reff"] = np.full((L_rsptime,n_rsp_components),np.nan)
    RSP_data["reff_unc"] = np.full((L_rsptime,n_rsp_components),np.nan)
    RSP_data["veff"] = np.full((L_rsptime,n_rsp_components),np.nan)
    RSP_data["veff_unc"] = np.full((L_rsptime,n_rsp_components),np.nan)
    RSP_data["N"] = np.full((L_rsptime,n_rsp_modes),np.nan)
    RSP_data["N_unc"] = np.full((L_rsptime,n_rsp_modes),np.nan)
    RSP_data["crs"] = np.full((L_rsptime,n_rsp_components,n_wvl),np.nan)
    RSP_data["crs_unc"] = np.full((L_rsptime,n_rsp_components,n_wvl),np.nan)
    RSP_data["aod"] = np.full((L_rsptime,n_rsp_modes,n_wvl),np.nan)
    RSP_data["aod_unc"] = np.full((L_rsptime,n_rsp_modes,n_wvl),np.nan)
    RSP_data["ssa"] = np.full((L_rsptime,n_rsp_modes,n_wvl),np.nan)
    RSP_data["ssa_unc"] = np.full((L_rsptime,n_rsp_modes,n_wvl),np.nan)
    RSP_data["ext"] = np.full((L_rsptime,n_rsp_modes,n_wvl),np.nan)
    RSP_wvls = np.array(RSP_Dictionary[f"aerosol_optical_depth_wavelengths"])
    rspwvl_id_map = {}
    for iwvl in range(n_wvl):
        rspwvl_id_map[iwvl] = np.where((RSP_wvls==HSRL_wvl[iwvl]))
    for im in available_rsp_component_indices:
        mode = rsp_modes[im]
        RSP_data["reff"][:,im] = np.array(RSP_Dictionary[f"aerosol_reff_{mode}"][flightindx])
        RSP_data["veff"][:,im] = np.array(RSP_Dictionary[f"aerosol_veff_{mode}"][flightindx])
        RSP_data["reff_unc"][:,im] = np.array(RSP_Dictionary[f"aerosol_reff_{mode}_unc"][flightindx])
        RSP_data["veff_unc"][:,im] = np.array(RSP_Dictionary[f"aerosol_veff_{mode}_unc"][flightindx])
        RSP_data["N"][:,im] = np.array(RSP_Dictionary[f"aerosol_number_concentration_{mode}"][flightindx])
        RSP_data["N_unc"][:,im] = np.array(RSP_Dictionary[f"aerosol_number_concentration_{mode}_unc"][flightindx])
        for iwvl in range(n_wvl):
            RSP_data["aod"][:,im,iwvl] = np.array(RSP_Dictionary[f"aerosol_optical_depth_{mode}"])[rspwvl_id_map[iwvl],flightindx]
            RSP_data["aod_unc"][:,im,iwvl] = np.array(RSP_Dictionary[f"aerosol_optical_depth_{mode}_unc"])[rspwvl_id_map[iwvl],flightindx]
            RSP_data["ssa"][:,im,iwvl] = np.array(RSP_Dictionary[f"aerosol_ssa_{mode}"])[rspwvl_id_map[iwvl],flightindx]
            ssa_unc_key = f"aerosol_ssa_{mode}_unc"
            if ssa_unc_key in RSP_Dictionary:
                RSP_data["ssa_unc"][:,im,iwvl] = np.array(RSP_Dictionary[ssa_unc_key])[rspwvl_id_map[iwvl],flightindx]
            RSP_data["ext"][:,im,iwvl] = np.array(RSP_Dictionary[f"aerosol_extinction_coefficient_{mode}"])[rspwvl_id_map[iwvl],flightindx]
            RSP_data["crs"][:,im,iwvl] = np.array(RSP_Dictionary[f"aerosol_cross_section_{mode}"])[rspwvl_id_map[iwvl],flightindx]*pow(10,8)
            RSP_data["crs_unc"][:,im,iwvl] = np.array(RSP_Dictionary[f"aerosol_cross_section_{mode}_unc"])[rspwvl_id_map[iwvl],flightindx]*pow(10,8)

    RSP_data["N"][:,-1] = np.nansum(RSP_data["N"][:,:n_rsp_components],axis=1)
    RSP_data["N_unc"][:,-1] = np.sqrt(np.nansum(RSP_data["N_unc"][:,:n_rsp_components]**2,axis=1))
    RSP_data["ext"][:,-1,:] = np.nansum(RSP_data["ext"][:,:n_rsp_components,:],axis=1)
    component_aod = RSP_data["aod"][:,available_rsp_component_indices,:]
    has_component_aod = np.all(np.isfinite(component_aod),axis=1)
    RSP_data["aod"][:,-1,:] = np.where(
        has_component_aod,
        np.nansum(component_aod,axis=1),
        np.nan,
    )
    component_aod_unc = RSP_data["aod_unc"][:,available_rsp_component_indices,:]
    has_component_aod_unc = np.all(np.isfinite(component_aod_unc),axis=1)
    RSP_data["aod_unc"][:,-1,:] = np.where(
        has_component_aod_unc,
        np.sqrt(np.nansum(component_aod_unc**2,axis=1)),
        np.nan,
    )
    component_ssa = RSP_data["ssa"][:,available_rsp_component_indices,:]
    component_ext = RSP_data["ext"][:,available_rsp_component_indices,:]
    valid_ssa_ext = np.where(
        np.isfinite(component_ssa)
        & np.isfinite(component_ext),
        component_ext,
        np.nan,
    )
    RSP_data["ssa"][:,-1,:] = np.divide(
        np.nansum(valid_ssa_ext * component_ssa,axis=1),
        np.nansum(valid_ssa_ext,axis=1),
        out=np.full((L_rsptime,n_wvl),np.nan),
        where=np.nansum(valid_ssa_ext,axis=1) > 0,
    )


    LegID = LegID_dictionary['LegIndex_flag'].astype(int)  # retrieve the legIDs for this flight
    Leg_start_time = LegID_dictionary['Time_Start_Seconds']
    Leg_stop_time = LegID_dictionary['Time_Stop_Seconds']
    lgix = np.where((Leg_start_time>=source_dict['timestart'][0])&(Leg_stop_time<=source_dict['timestop'][-1]))[0]
    for key in LegID_dictionary:
        if np.logical_not(isinstance(LegID_dictionary[key],str))&np.logical_not(isinstance(LegID_dictionary[key],dict)):
            LegID_dictionary[key]=LegID_dictionary[key][lgix]#
    LegID = LegID_dictionary['LegIndex_flag'].astype(int)
    Leg_start_time = LegID_dictionary['Time_Start_Seconds']
    Leg_stop_time = LegID_dictionary['Time_Stop_Seconds']   
    L_ID = len(LegID)
    legfmtime = np.column_stack((LegID_dictionary['datetime_Start_UTC'],LegID_dictionary['datetime_Stop_UTC'])).astype('datetime64[s]')
    Collocated_data_final = {}
    for i1 in range(L_ID):
        valid_hsrl_matches = None
        valid_rsp_matches = None
        legstart = Leg_start_time[i1]
        legstop = Leg_stop_time[i1]
        legid = LegID[i1].astype(str)

        if ((legid.endswith('07'))|(legid.endswith('08'))|(legid.endswith('09'))):
            indx1 = np.where(((source_dict['timestop'] <=legstop)&(source_dict['timestart']>=legstart)))[0]
            indx1 = _cloud_screened_leg_indices(
                indx1, derived_dict_spheres, len(source_dict["timestart"])
            )
            leg_dur = len(indx1)
            if not leg_dur:
                continue
            Collocated_data = {}
            Collocated_data["IS_Data"] = {}
            Collocated_data["IS_Data"]["rh"] = source_dict['RH'][indx1]
            Collocated_data["IS_Data"]["kappa"] = derived_dict_spheres['kappa-550'][indx1]
            Collocated_data["IS_Data"]["ssa_m"] = ssa_m[indx1]
            Collocated_data["IS_Data"]["alt"] = source_dict['altitude'][indx1]
            Collocated_data["IS_Data"]["lat"] = source_dict['latitude'][indx1]
            Collocated_data["IS_Data"]["lon"] = source_dict['longitude'][indx1]          
            Collocated_data["IS_Data"]["datetime_start"] = source_dict['datetime_Start'][indx1].astype("datetime64[s]")
            Collocated_data["IS_Data"]["datetime_stop"] = source_dict['datetime_Stop'][indx1].astype("datetime64[s]")
            Collocated_data["IS_Data"]["timemid"]=(source_dict["timestop"][indx1]+source_dict["timestart"][indx1])/2
            Collocated_data["IS_Data"]["dndlogdp_fine"] = derived_dict_spheres['dndlogdp'][indx1,:]
            Collocated_data["IS_Data"]["dpgf"] = derived_dict_spheres['amb_geometric_mean_diameter'][indx1,:]
            Collocated_data["IS_Data"]["dpuf"] = derived_dict_spheres['amb_upper_cutoff_diameter'][indx1,:]
            Collocated_data["IS_Data"]["dplf"] = derived_dict_spheres['amb_lower_cutoff_diameter'][indx1,:]
            Collocated_data["IS_Data"]["dpgf_dry"] = derived_dict_spheres['dry_geometric_mean_diameter'][indx1,:]
            Collocated_data["IS_Data"]["dpuf_dry"] = derived_dict_spheres['dry_upper_cutoff_diameter'][indx1,:]
            Collocated_data["IS_Data"]["dplf_dry"] = derived_dict_spheres['dry_lower_cutoff_diameter'][indx1,:]
            Collocated_data["IS_Data"].update(_reff_comparison_series(derived_dict_spheres, indx1))
            if coarseflg is not None: 
                Collocated_data["IS_Data"]["dndlogdp_coarse"] = coarse_dndlogdp[indx1,:]
                Collocated_data["IS_Data"]["N5"] = N_5um[indx1]
            Collocated_data["IS_Data"]["N"] = np.full((leg_dur,n_modes),np.nan)
            Collocated_data["IS_Data"]["reff"] = np.full((leg_dur,n_modes),np.nan)
            Collocated_data["IS_Data"]["veff"] = np.full((leg_dur,n_modes),np.nan)
            Collocated_data["IS_Data"]["rri"] = np.full((leg_dur,n_modes,n_wvl),np.nan)
            Collocated_data["IS_Data"]["iri"] = np.full((leg_dur,n_modes,n_wvl),np.nan)
            Collocated_data["IS_Data"]["ext"] = np.full((leg_dur,n_modes,n_wvl),np.nan)
            Collocated_data["IS_Data"]["accumulation_ext"] = np.full((leg_dur,n_wvl),np.nan)
            Collocated_data["IS_Data"]["bsc"] = np.full((leg_dur,n_modes,n_wvl),np.nan)
            Collocated_data["IS_Data"]["accumulation_bsc"] = np.full((leg_dur,n_wvl),np.nan)
            Collocated_data["IS_Data"]["ldr"] = np.full((leg_dur,n_modes,n_wvl),np.nan)
            Collocated_data["IS_Data"]["ssa"] = np.full((leg_dur,n_modes,n_wvl),np.nan)
            Collocated_data["IS_Data"]["crs"] = np.full((leg_dur,n_modes+1,n_wvl),np.nan)
            Collocated_data["IS_Data"]["lr"] = np.full((leg_dur,n_modes,n_wvl-1),np.nan)
            for shptyp in derived_dict_nonspheres:
                Collocated_data["IS_Data"][f"ext_nonspheres_{shptyp}"] = np.full((leg_dur,n_modes,n_wvl),np.nan)
                Collocated_data["IS_Data"][f"bsc_nonspheres_{shptyp}"] = np.full((leg_dur,n_modes,n_wvl),np.nan)
                Collocated_data["IS_Data"][f"ssa_nonspheres_{shptyp}"] = np.full((leg_dur,n_modes,n_wvl),np.nan)
                Collocated_data["IS_Data"][f"ldr_nonspheres_{shptyp}"] = np.full((leg_dur,n_modes,n_wvl),np.nan) 
                Collocated_data["IS_Data"][f"crs_nonspheres_{shptyp}"] = np.full((leg_dur,n_modes,n_wvl),np.nan)    
                Collocated_data["IS_Data"][f"lr_nonspheres_{shptyp}"] = np.full((leg_dur,n_modes,n_wvl-1),np.nan)
            Collocated_data["IS_Data"]["N"][:,-1] = derived_dict_spheres[f"optical_amb_N"][indx1]
            Collocated_data["IS_Data"]["reff"][:,-1] = derived_dict_spheres[f"accumulation_amb_r_eff"][indx1]
            Collocated_data["IS_Data"]["veff"][:,-1] = derived_dict_spheres[f"accumulation_amb_v_eff"][indx1]
            for iwvl in range(n_wvl):
                Collocated_data["IS_Data"]["crs"][:,-1,iwvl] = _extinction_cross_section(
                    derived_dict_spheres["accumulation_amb_ext_coef"][indx1,wvl_ID[iwvl]],
                    derived_dict_spheres["accumulation_amb_N"][indx1],
                )
                Collocated_data["IS_Data"]["accumulation_ext"][:,iwvl] = derived_dict_spheres["accumulation_amb_ext_coef"][indx1,wvl_ID[iwvl]]
                Collocated_data["IS_Data"]["accumulation_bsc"][:,iwvl] = derived_dict_spheres["accumulation_amb_back_coef"][indx1,wvl_ID[iwvl]]
            for im in range(n_modes):
                if im < n_modes-1:
                    Collocated_data["IS_Data"]["N"][:,im] = derived_dict_spheres[f"{modes[im]}_amb_N"][indx1]
                    Collocated_data["IS_Data"]["reff"][:,im] = derived_dict_spheres[f"{modes[im]}_amb_r_eff"][indx1]
                    Collocated_data["IS_Data"]["veff"][:,im] = derived_dict_spheres[f"{modes[im]}_amb_v_eff"][indx1]
                for iwvl in range(n_wvl):
                    Collocated_data["IS_Data"]["rri"][:,im,iwvl] = derived_dict_spheres[f"{modes[im]}_amb_RRI"][indx1,wvl_ID[iwvl]]
                    Collocated_data["IS_Data"]["iri"][:,im,iwvl] = derived_dict_spheres[f"{modes[im]}_amb_IRI"][indx1,wvl_ID[iwvl]]                    
                    Collocated_data["IS_Data"]["ext"][:,im,iwvl] = derived_dict_spheres[f"{modes[im]}_amb_ext_coef"][indx1,wvl_ID[iwvl]]
                    Collocated_data["IS_Data"]["crs"][:,im,iwvl] = Collocated_data["IS_Data"]["ext"][:,im,iwvl]/Collocated_data["IS_Data"]["N"][:,im]
                    Collocated_data["IS_Data"]["bsc"][:,im,iwvl] = derived_dict_spheres[f"{modes[im]}_amb_back_coef"][indx1,wvl_ID[iwvl]]
                    Collocated_data["IS_Data"]["ldr"][:,im,iwvl] = derived_dict_spheres[f"{modes[im]}_amb_LDR"][indx1,wvl_ID[iwvl]] 
                    Collocated_data["IS_Data"]["ssa"][:,im,iwvl] = derived_dict_spheres[f"{modes[im]}_amb_ssa"][indx1,wvl_ID[iwvl]]
                    if HSRL_wvl[iwvl] != 1064:
                        Collocated_data["IS_Data"]["lr"][:,im,iwvl] = derived_dict_spheres[f"{modes[im]}_amb_lidar_ratio"][indx1,wvl_ID[iwvl]]
                    for shptyp in derived_dict_nonspheres:    
                        Collocated_data["IS_Data"][f"ext_nonspheres_{shptyp}"][:,im,iwvl] = derived_dict_nonspheres[shptyp][f"{modes[im]}_amb_ext_coef"][indx1,wvl_ID[iwvl]]
                        Collocated_data["IS_Data"][f"bsc_nonspheres_{shptyp}"][:,im,iwvl] = derived_dict_nonspheres[shptyp][f"{modes[im]}_amb_back_coef"][indx1,wvl_ID[iwvl]]
                        Collocated_data["IS_Data"][f"ldr_nonspheres_{shptyp}"][:,im,iwvl] = derived_dict_nonspheres[shptyp][f"{modes[im]}_amb_LDR"][indx1,wvl_ID[iwvl]] 
                        Collocated_data["IS_Data"][f"ssa_nonspheres_{shptyp}"][:,im,iwvl] = derived_dict_nonspheres[shptyp][f"{modes[im]}_amb_ssa"][indx1,wvl_ID[iwvl]]
                        if HSRL_wvl[iwvl] != 1064:
                            Collocated_data["IS_Data"][f"lr_nonspheres_{shptyp}"][:,im,iwvl] = derived_dict_nonspheres[shptyp][f"{modes[im]}_amb_lidar_ratio"][indx1,wvl_ID[iwvl]]

            pt_IS = np.array([Collocated_data["IS_Data"]["lat"],Collocated_data["IS_Data"]["lon"],Collocated_data["IS_Data"]["timemid"]/3600]).T   
            kdtree_IS = gen_KDtree(pt_IS,time_scale_factor)            
            #print("Lat shape :", getattr(RSP_data["lat"], "shape", None), type(RSP_data["lat"]))
            #print("Lon shape :", getattr(RSP_data["lon"], "shape", None), type(RSP_data["lon"]))
            #print("Time shape:", getattr(RSP_data["time"], "shape", None), type(RSP_data["time"]))
            pt_RSP = np.array([RSP_data["lat"],RSP_data["lon"],RSP_data["time"]/3600]).T
            kdtree_RSP = gen_KDtree(pt_RSP,time_scale_factor)  
            pt_HSRL = np.array([HSRL_data["lat"],HSRL_data["lon"],HSRL_data["time"]/3600]).T 
            kdtree_HSRL = gen_KDtree(pt_HSRL,time_scale_factor)   

            matches_RSP = kdtree_IS.query_ball_tree(kdtree_RSP,r=r_4d)
            matches_HSRL = kdtree_IS.query_ball_tree(kdtree_HSRL,r=r_4d)
            flat_indices = [idx for sublist in matches_RSP for idx in sublist]
            RSP_points = np.unique(flat_indices)
            flat_indices = [idx for sublist in matches_HSRL for idx in sublist]
            HSRL_points = np.unique(flat_indices)

            if RSP_points.size and HSRL_points.size:
                RSP_points, HSRL_points = _select_aod_consistent_matches(
                    matches_RSP,
                    matches_HSRL,
                    kdtree_RSP,
                    kdtree_HSRL,
                    kdtree_IS,
                    RSP_data["aod"][:,-1,:2],
                    RSP_data["aod"][:,rsp_mode_index["fine"],:2],
                    HSRL_data["aod"],
                    RSP_data["costfunction"],
                    aod_agreement_tolerance,
                )

            if len(RSP_points)>0:
                Collocated_data["RSP_Data"] = {}
                valid_rsp_matches = True
                for key in RSP_data:
                    Collocated_data["RSP_Data"][key] = RSP_data[key][RSP_points,...]    

            if len(HSRL_points)>0:
                Collocated_data["HSRL_Data"] = {}
                valid_hsrl_matches = True
                for key in HSRL_data:
                    Collocated_data["HSRL_Data"][key] = HSRL_data[key][HSRL_points,...] 

            if (valid_rsp_matches is True) | (valid_hsrl_matches is True):
                Collocated_data_final[legid] = Collocated_data
                Collocated_data_final[legid]["legstart"] = legstart
                Collocated_data_final[legid]["legstop"] = legstop
                Collocated_data_final[legid]["legstart_datetime"] = legfmtime[i1,0]
                Collocated_data_final[legid]["legstop_datetime"] = legfmtime[i1,1]

    L_ID2 = len(Collocated_data_final)   
    if output_directory_path is None:
        filename_prefix = f"../ISARA_data_files/{camp_name}/{out_directory_name}/{camp_name}"
    else:
        filename_prefix = str(Path(output_directory_path) / camp_name)
    prctile = [0,50,68,95,100]
    prctile_lst_b = getPercentileList(prctile,"B")
    prctile_lst_ab = getPercentileList(prctile,"AB")        
    prctile_lst_rb = getPercentileList(prctile,"RB")
    prctile_lst_arb = getPercentileList(prctile,"ARB")
    prctile_lst_x = getPercentileList(prctile,"x")
    prctile_lst_y = getPercentileList(prctile,"y")
    stats_dict = np.zeros((N1+1,55)) 

    # vertical profiles 
    #rcParams['font.size'] = 16
    fs2 = 12
    naltstats = np.full((L_ID2,57),np.nan)
    altstats = {}
    altstats['ext'] = {}
    altstats['bsc'] = {}
    altstats['ldr'] = {}
    altstats['lr'] = {}
    for iwvl in range(n_wvl):
        altstats['ext'][HSRL_wvl[iwvl]] = np.full((L_ID2,57),np.nan)
        altstats['bsc'][HSRL_wvl[iwvl]] = np.full((L_ID2,57),np.nan)
        altstats['ldr'][HSRL_wvl[iwvl]] = np.full((L_ID2,57),np.nan)
        if HSRL_wvl[iwvl] != 1064:
            altstats['lr'][HSRL_wvl[iwvl]] = np.full((L_ID2,57),np.nan)
    IS_alt_data = {}        
    IS_alt_data["alt"] = np.full((L_ID2,len(altgrid),2),np.nan) 
    IS_alt_data["lat"] = np.full((L_ID2,len(altgrid),2),np.nan)
    IS_alt_data["lon"] = np.full((L_ID2,len(altgrid),2),np.nan)
    IS_alt_data["N"] = np.full((L_ID2,len(altgrid),n_modes,2),np.nan) 
    IS_alt_data["rh"] = np.full((L_ID2,len(altgrid),2),np.nan) 
    IS_alt_data["kappa"] = np.full((L_ID2,len(altgrid),2),np.nan) 
    IS_alt_data["rri"] = np.full((L_ID2,len(altgrid),n_modes,n_wvl,2),np.nan) 
    IS_alt_data["iri"] = np.full((L_ID2,len(altgrid),n_modes,n_wvl,2),np.nan) 
    IS_alt_data["ssa"] = np.full((L_ID2,len(altgrid),n_modes,n_wvl,2),np.nan) 
    IS_alt_data["reff"] = np.full((L_ID2,len(altgrid),n_modes,2),np.nan) 
    IS_alt_data["veff"] = np.full((L_ID2,len(altgrid),n_modes,2),np.nan) 
    IS_alt_data["crs"] = np.full((L_ID2,len(altgrid),n_modes+1,n_wvl,2),np.nan) 
    IS_alt_data["N5"] = np.full((L_ID2,len(altgrid),2),np.nan) 
    IS_alt_data["ctotextratio"] = np.full((L_ID2,len(altgrid),2),np.nan) 
    IS_alt_data["ext"] = np.full((L_ID2,len(altgrid),n_modes,n_wvl,2),np.nan) 
    IS_alt_data["bsc"] = np.full((L_ID2,len(altgrid),n_modes,n_wvl,2),np.nan) 
    IS_alt_data["lr"] = np.full((L_ID2,len(altgrid),n_modes,n_wvl-1,2),np.nan) 
    IS_alt_data["ldr"] = np.full((L_ID2,len(altgrid),n_modes,n_wvl,2),np.nan) 

    HSRL_alt_data = {}        
    HSRL_alt_data["N"] = np.full((L_ID2,len(altgrid),2),np.nan) 
    HSRL_alt_data["ext"] = np.full((L_ID2,len(altgrid),n_wvl,2),np.nan) 
    HSRL_alt_data["bsc"] = np.full((L_ID2,len(altgrid),n_wvl,2),np.nan) 
    HSRL_alt_data["lr"] = np.full((L_ID2,len(altgrid),n_wvl-1,2),np.nan) 
    HSRL_alt_data["ldr"] = np.full((L_ID2,len(altgrid),n_wvl,2),np.nan) 
    HSRL_alt_data["aid"] = np.full((L_ID2,len(altgrid),len(HSRLAerosolType)),np.nan)
    
    IS_col_data = {}
    IS_col_data["frmttime"] = np.full((L_ID2,2),"NaT").astype("datetime64[s]") 
    IS_col_data["N_datacount"] = np.full((L_ID2),np.nan)
    IS_col_data["ext_datacount"] = np.full((L_ID2,3),np.nan)
    IS_col_data["bsc_datacount"] = np.full((L_ID2,3),np.nan)
    IS_col_data["ldr_datacount"] = np.full((L_ID2,3),np.nan)
    IS_col_data["lr_datacount"] = np.full((L_ID2,3),np.nan)    
    IS_col_data["sepatation"] = np.full((L_ID2),np.nan)
    IS_col_data["rri"] = np.full((L_ID2,n_modes,n_wvl,2),np.nan)
    IS_col_data["iri"] = np.full((L_ID2,n_modes,n_wvl,2),np.nan)
    IS_col_data["N"] = np.full((L_ID2,n_modes,2),np.nan)
    IS_col_data["reff"] = np.full((L_ID2,n_modes,2),np.nan)
    IS_col_data["veff"] = np.full((L_ID2,n_modes,2),np.nan)
    IS_col_data["crs"] = np.full((L_ID2,n_modes+1,n_wvl,2),np.nan)
    IS_col_data["ssa"] = np.full((L_ID2,n_modes,n_wvl,2),np.nan)
    IS_col_data["ssa_m"] = np.full((L_ID2,2),np.nan)

    HSRL_col_data = {}
    HSRL_col_data["frmttime"] = np.full((L_ID2,2),"NaT").astype("datetime64[s]") 
    HSRL_col_data["lat"] = np.full((L_ID2),np.nan)
    HSRL_col_data["lon"] = np.full((L_ID2),np.nan)
    HSRL_col_data["aod"] = np.full((L_ID2,n_wvl-1,2),np.nan) 
    HSRL_col_data["N"] = np.full((L_ID2,2),np.nan)
    HSRL_col_data["ldr_532"] = np.full(L_ID2, np.nan)

    RSP_col_data = {}
    RSP_col_data["frmttime"] = np.full((L_ID2,3),"NaT").astype("datetime64[s]") 
    RSP_col_data["lat"] = np.full((L_ID2,2),np.nan)
    RSP_col_data["lon"] = np.full((L_ID2,2),np.nan)
    RSP_col_data["aod"] = np.full((L_ID2,n_rsp_modes,n_wvl,2),np.nan)
    RSP_col_data["rri_f"] = np.full((L_ID2,2),np.nan)
    RSP_col_data["iri_f"] = np.full((L_ID2,2),np.nan)
    RSP_col_data["reff"] = np.full((L_ID2,n_rsp_components,2),np.nan)
    RSP_col_data["veff"] = np.full((L_ID2,n_rsp_components,2),np.nan)
    RSP_col_data["ssa"] = np.full((L_ID2,n_rsp_modes,n_wvl,2),np.nan)
    RSP_col_data["crs"] = np.full((L_ID2,n_rsp_components,n_wvl,2),np.nan)
    RSP_col_data["aod_unc"] = np.full((L_ID2,n_rsp_modes,n_wvl,2),np.nan)
    RSP_col_data["iri_f_unc"] = np.full((L_ID2,2),np.nan)
    RSP_col_data["rri_f_unc"] = np.full((L_ID2,2),np.nan)
    RSP_col_data["reff_unc"] = np.full((L_ID2,n_rsp_components,2),np.nan)
    RSP_col_data["veff_unc"] = np.full((L_ID2,n_rsp_components,2),np.nan)
    RSP_col_data["crs_unc"] = np.full((L_ID2,n_rsp_components,n_wvl,2),np.nan)
    RSP_col_data["ssa_unc"] = np.full((L_ID2,n_rsp_modes,n_wvl,2),np.nan)
    
    ytks = np.arange(0,6,1)
    ytklbls_int = ["%i"%ix for ix in ytks]
    ytklbls_int[0] = ""
    ytklbls_null = ["" for ix in ytks]  
    xtks = {}
    xtks['Na'] = range(0,2250,250)#range(0,4000,500)
    xtks['kext532'] = np.arange(0,0.1,0.01)
    xtks['ldr532'] = np.linspace(0,0.3,7)
    xtks['RH'] = np.arange(10,90,10)
    xtks['kappa'] = np.linspace(0,0.3,7)
    xtks['rri'] = np.linspace(1.44,1.56,7)
    xtks['iri'] = np.linspace(0,0.05,11)
    xtks['ssa'] = np.arange(0.7,1.05,0.05)
    xtks['ext355'] = range(0,200,20)
    xtks['ext532'] = range(0,100,10)
    xtks['ext1064'] = range(0,55,5)
    xtks['bsc355'] = np.arange(0,5,0.5)
    xtks['bsc532'] = np.arange(0,3,0.3)
    xtks['bsc1064'] = np.arange(0,2,0.2)
    xtks['lr355'] = range(0,110,10)
    xtks['lr532'] = range(0,110,10)
    xtks['CtoTExtRatio'] = np.linspace(0,1,11)
    wvlclrs_hsrl = np.array(['b','g','r'])
    wvlclrs_is = np.array(['c','y','xkcd:dark red'])
    xtks['reff_f'] = np.arange(0,0.26,0.05)
    xtks['veff_f'] = np.linspace(0,0.5,11)
    xtks['reff_c'] = np.arange(1,4,0.5)
    xtks['veff_c'] = np.arange(0,0.6,0.05)#
    xtks['count'] = np.arange(0,110,10)

    i1 = 0
    for legid in Collocated_data_final:
        rcParams['figure.figsize'] = 9, 9 # W, H
        fig0,ax0=plt.subplots(3, 4)
        ax0[0,0].set_xlabel(r"$N$ (cm$^{-3}$)", fontsize=fs) # set xaxis label 
        ax0[0,0].set_ylabel("Altitude (km)", fontsize=fs) # set yaxis label   
        ax0[0,0].set_ylim(0,6) # cut y-axis off at zero   
        ax0[0,0].set_yticks(ytks, ytklbls_int)
        ax0[0,0].set_xlim(xtks['Na'][0],xtks['Na'][-1])    
        xtklbls = ["%0.0f"%ix for ix in xtks['Na']]
        ax0[0,0].set_xticks(xtks['Na'][0:-1:3], xtklbls[0:-1:3])    
        for axis in ['top','bottom','left','right']:
            ax0[0,0].spines[axis].set_linewidth(2)     
        ax0[0,0].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax0[0,0].tick_params(axis='x', labelsize=fs, rotation=0)  
        for label in ax0[0,0].get_xticklabels():
            label.set_horizontalalignment('center')
        fig0_ata = AnchoredText(f"(a)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax0[0,0].set_axisbelow(False)
        ax0[0,1].set_xlabel(r"$\sigma_{\rm ext}$ ($\rm \mu m^2$)", fontsize=fs) # set xaxis label  
        ax0[0,1].set_ylim(0,6) # cut y-axis off at zero   
        ax0[0,1].set_yticks(ytks, ytklbls_null)
        ax0[0,1].set_xlim(xtks['kext532'][0],xtks['kext532'][-1])    
        xtklbls = ["%0.2f"%ix for ix in xtks['kext532']]
        xtklbls[0] = "0"
        ax0[0,1].set_xticks(xtks['kext532'][0:-1:3], xtklbls[0:-1:3])    
        for axis in ['top','bottom','left','right']:
            ax0[0,1].spines[axis].set_linewidth(2)     
        ax0[0,1].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax0[0,1].tick_params(axis='both', labelsize=fs, rotation=0)  
        for label in ax0[0,1].get_xticklabels():
            label.set_horizontalalignment('center')
        fig0_atb = AnchoredText(f"(b)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax0[0,1].set_axisbelow(False)    
        ax0[0,2].set_xlabel(r'LDR', fontsize=fs) # set xaxis label   
        ax0[0,2].set_ylim(0,6) # cut y-axis off at zero   
        ax0[0,2].set_yticks(ytks, ytklbls_null)
        ax0[0,2].set_xlim(xtks['ldr532'][0],xtks['ldr532'][-1])     
        xtklbls = ["%0.2f"%ix for ix in xtks['ldr532']]
        xtklbls[0] = "0"
        ax0[0,2].set_xticks(xtks['ldr532'][::2], xtklbls[::2])
        for axis in ['top','bottom','left','right']:
            ax0[0,2].spines[axis].set_linewidth(2)     
        ax0[0,2].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax0[0,2].tick_params(axis='both', labelsize=fs2, rotation=0)  
        for label in ax0[0,2].get_xticklabels():
            label.set_horizontalalignment('center')
        fig0_atc = AnchoredText(f"(c)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax0[0,2].set_axisbelow(False) 
        ax0[0,3].set_xlabel(r'RH ($\%$)', fontsize=fs) # set xaxis label   
        ax0[0,3].set_ylim(0,6) # cut y-axis off at zero   
        ax0[0,3].set_yticks(ytks, ytklbls_null)
        ax0[0,3].set_xlim(xtks['RH'][0],xtks['RH'][-1])     
        xtklbls = ["%0.0f"%ix for ix in xtks['RH']]
        ax0[0,3].set_xticks(xtks['RH'][0:-1:3], xtklbls[0:-1:3])
        for axis in ['top','bottom','left','right']:
            ax0[0,3].spines[axis].set_linewidth(2)     
        ax0[0,3].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax0[0,3].tick_params(axis='both', labelsize=fs, rotation=0)  
        for label in ax0[0,3].get_xticklabels():
            label.set_horizontalalignment('center')
        fig0_atd = AnchoredText(f"(d)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax0[0,3].set_axisbelow(False)
        ax0[1,0].set_xlabel(r'$\kappa$', fontsize=fs) # set xaxis label  
        ax0[1,0].set_ylabel("Altitude (km)", fontsize=fs) # set yaxis label    
        ax0[1,0].set_ylim(0,6) # cut y-axis off at zero   
        ax0[1,0].set_xlim(xtks['kappa'][0],xtks['kappa'][-1])     
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
            ax0[1,0].spines[axis].set_linewidth(2)     
        ax0[1,0].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax0[1,0].tick_params(axis='both', labelsize=fs, rotation=0)  
        for label in ax0[1,0].get_xticklabels():
            label.set_horizontalalignment('center')
        xtklbls = ["%0.2f"%ix for ix in xtks['kappa']]
        xtklbls[0] = "0"
        ax0[1,0].set_xticks(xtks['kappa'][::2], xtklbls[::2])
        ax0[1,0].set_yticks(ytks, ytklbls_int)
        fig0_ate = AnchoredText(f"(e)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax0[1,0].set_axisbelow(False)    
        ax0[1,1].set_xlabel(r'RRI', fontsize=fs) # set xaxis label   
        ax0[1,1].set_ylim(0,6) # cut y-axis off at zero   
        ax0[1,1].set_xlim(xtks['rri'][0],xtks['rri'][-1])     
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
            ax0[1,1].spines[axis].set_linewidth(2)     
        ax0[1,1].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax0[1,1].tick_params(axis='both', labelsize=fs, rotation=0)  
        for label in ax0[1,1].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_null
        ytklbls[0] = ""
        xtklbls = ["%0.2f"%ix for ix in xtks['rri']]
        ax0[1,1].set_xticks(xtks['rri'][::2], xtklbls[::2])
        ax0[1,1].set_yticks(ytks, ytklbls)
        fig0_atf = AnchoredText(f"(f)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax0[1,1].set_axisbelow(False)
        ax0[1,2].set_xlabel(r'IRI', fontsize=fs) # set xaxis label   
        ax0[1,2].set_ylim(0,6) # cut y-axis off at zero   
        ax0[1,2].set_xlim(xtks['iri'][0],xtks['iri'][-1])     
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
            ax0[1,2].spines[axis].set_linewidth(2)     
        ax0[1,2].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax0[1,2].tick_params(axis='both', labelsize=fs, rotation=0)  
        for label in ax0[1,2].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_null
        ax0[1,2].set_xticks([0, 0.025, 0.05], ["0", "0.025", "0.05"])
        ax0[1,2].set_yticks(ytks, ytklbls)
        fig0_atg = AnchoredText(f"(g)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax0[1,2].set_axisbelow(False)
        ax0[1,3].set_xlabel(r'SSA', fontsize=fs) # set xaxis label   
        ax0[1,3].set_ylim(0,6) # cut y-axis off at zero   
        ax0[1,3].set_xlim(xtks['ssa'][0],xtks['ssa'][-1])     
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
            ax0[1,3].spines[axis].set_linewidth(2)     
        ax0[1,3].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax0[1,3].tick_params(axis='both', labelsize=fs, rotation=0)  
        for label in ax0[1,3].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_null
        xtklbls = ["%.1f"%ix for ix in xtks['ssa']]                   
        ax0[1,3].set_xticks(xtks['ssa'][0:-1:3], xtklbls[0:-1:3])
        ax0[1,3].set_yticks(ytks, ytklbls)
        fig0_ath = AnchoredText(f"(h)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax0[1,3].set_axisbelow(False)
        ax0[2,0].set_ylabel("Altitude (km)", fontsize=fs) 
        ax0[2,0].set_xlabel(r'$r_{\rm eff}$ (${\rm \mu m}$)', fontsize=fs)
        ax0[2,0].set_ylim(0,6) # cut y-axis off at zero   
        ax0[2,0].set_xlim(xtks['reff_f'][0],xtks['reff_f'][-1])     
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
            ax0[2,0].spines[axis].set_linewidth(2)     
        ax0[2,0].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax0[2,0].tick_params(axis='x', labelsize=fs, rotation=0)  
        for label in ax0[2,0].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_int
        ytklbls[0] = ""
        xtklbls = ["%0.02f"%ix for ix in xtks['reff_f']]
        ax0[2,0].set_xticks(xtks['reff_f'][::2], xtklbls[::2])
        ax0[2,0].set_yticks(ytks, ytklbls)
        fig2_ati = AnchoredText(f"(i)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax0[2,0].set_axisbelow(False)
        ax0[2,1].set_xlabel(r'Coarse $r_{\rm eff}$ (${\rm \mu m}$)', fontsize=fs) # set xaxis label   
        ax0[2,1].set_ylim(0,6) # cut y-axis off at zero   
        ax0[2,1].set_xlim(xtks['reff_c'][0],xtks['reff_c'][-1])     
        for axis in ['top','bottom','left','right']:
            ax0[2,1].spines[axis].set_linewidth(2)     
        ax0[2,1].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax0[2,1].tick_params(axis='both', labelsize=fs, rotation=0)  
        for label in ax0[2,1].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_null
        xtklbls = ["%i"%ix for ix in xtks['reff_c']]
        ax0[2,1].set_xticks(xtks['reff_c'][0:-1:2], xtklbls[0:-1:2])
        ax0[2,1].set_yticks(ytks, ytklbls)
        fig2_atj = AnchoredText(f"(j)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax0[2,1].set_axisbelow(False)  
        ax0[2,2].set_xlabel(r'Accumulation $v_{\rm eff}$', fontsize=fs) # set xaxis label
        ax0[2,2].set_ylim(0,6) # cut y-axis off at zero   
        ax0[2,2].set_yticks(ytks, ytklbls)  
        ax0[2,2].set_xlim(xtks['veff_f'][0],xtks['veff_f'][-1])     
        for axis in ['top','bottom','left','right']:
            ax0[2,2].spines[axis].set_linewidth(2)     
        ax0[2,2].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax0[2,2].tick_params(axis='both', labelsize=fs, rotation=0)  
        for label in ax0[2,2].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_null
        ax0[2,2].set_xticks([0, 0.25, 0.5], ["0", "0.25", "0.50"])
        ax0[2,2].set_yticks(ytks, ytklbls)
        fig2_atk = AnchoredText(f"(k)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax0[2,2].set_axisbelow(False)
        ax0[2,3].set_xlabel(r'Coarse $v_{\rm eff}$', fontsize=fs) # set xaxis label   
        ax0[2,3].set_ylim(0,6) # cut y-axis off at zero   
        ax0[2,3].set_yticks(ytks, ytklbls)  
        ax0[2,3].set_xlim(xtks['veff_c'][0],xtks['veff_c'][-1])     
        for axis in ['top','bottom','left','right']:
            ax0[2,3].spines[axis].set_linewidth(2)     
        ax0[2,3].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax0[2,3].tick_params(axis='both', labelsize=fs2, rotation=0)  
        for label in ax0[2,3].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_null
        xtklbls = ["%0.02f"%ix for ix in xtks['veff_c']]
        xtklbls[0] = "0"
        ax0[2,3].set_xticks(xtks['veff_c'][0:-1:3], xtklbls[0:-1:3])
        ax0[2,3].set_yticks(ytks, ytklbls)
        fig2_atl = AnchoredText(f"(l)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax0[2,3].set_axisbelow(False)          
        plt.subplots_adjust(left=0.075, bottom=0.09, right=0.99, top=0.99)
        plt.tight_layout()# 

        rcParams['figure.figsize'] = 7, 9 # W, H
        fig1,ax1=plt.subplots(3, 3)   
        fig1_at1 = {}  
        fig1_at2 = {}  
        fig1_at3 = {}  
        #ax1[0,0].set_xlabel('355 nm Extinction (Mm$^{-1}$)', fontsize=fs) # set xaxis label 
        ax1[0,0].set_title("355 nm", fontsize=fs)
        ax1[0,0].set_ylabel("Altitude (km)", fontsize=fs) # set yaxis label   
        ax1[0,0].set_xlabel(r'$C_{\rm ext}$ (Mm$^{-1}$)', fontsize=fs) # set xaxis label   
        ax1[0,0].set_ylim(0,6) # cut y-axis off at zero   
        ax1[0,0].set_xlim(xtks['ext355'][0],xtks['ext355'][-1])    
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
            ax1[0,0].spines[axis].set_linewidth(2)     
        ax1[0,0].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax1[0,0].tick_params(axis='both', labelsize=fs2, rotation=0)  
        for label in ax1[0,0].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_int
        ytklbls[0] = ""
        xtklbls = ["%0.0f"%ix for ix in xtks['ext355']]
        ax1[0,0].set_xticks(xtks['ext355'][0:-1:3], xtklbls[0:-1:3])
        ax1[0,0].set_yticks(ytks, ytklbls)
        fig1_at1[0] = AnchoredText(f"(a)", prop=dict(size=fs), frameon=False, loc='upper right')              
        ax1[0,0].set_axisbelow(False)
        ax1[0,1].set_title("532 nm", fontsize=fs)
        ax1[0,1].set_xlabel(r'$C_{\rm ext}$ (Mm$^{-1}$)', fontsize=fs) # set xaxis label   
        ax1[0,1].set_ylim(0,6) # cut y-axis off at zero   
        ax1[0,1].set_xlim(xtks['ext532'][0],xtks['ext532'][-1])     
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
            ax1[0,1].spines[axis].set_linewidth(2)     
        ax1[0,1].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax1[0,1].tick_params(axis='both', labelsize=fs, rotation=0)  
        for label in ax1[0,1].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_null
        xtklbls = ["%0.0f"%ix for ix in xtks['ext532']]
        ax1[0,1].set_xticks(xtks['ext532'][0:-1:3], xtklbls[0:-1:3])
        ax1[0,1].set_yticks(ytks, ytklbls)
        fig1_at1[1] = AnchoredText(f"(b)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax1[0,1].set_axisbelow(False)
        #ax1[0,2].set_xlabel('1064 nm Extinction (Mm$^{-1}$)', fontsize=fs) # set xaxis label   
        ax1[0,2].set_title("1064 nm", fontsize=fs)
        ax1[0,2].set_xlabel(r'$C_{\rm ext}$ (Mm$^{-1}$)', fontsize=fs) # set xaxis label   
        ax1[0,2].set_ylim(0,6) # cut y-axis off at zero   
        ax1[0,2].set_xlim(xtks['ext1064'][0],xtks['ext1064'][-1])     
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
            ax1[0,2].spines[axis].set_linewidth(2)     
        ax1[0,2].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax1[0,2].tick_params(axis='both', labelsize=fs, rotation=0)  
        for label in ax1[0,2].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_null
        xtklbls = ["%0.0f"%ix for ix in xtks['ext1064']]
        ax1[0,2].set_xticks(xtks['ext1064'][0:-1:3], xtklbls[0:-1:3])
        ax1[0,2].set_yticks(ytks, ytklbls)
        fig1_at1[2] = AnchoredText(f"(c)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax1[0,2].set_axisbelow(False)
        ax1[1,0].set_ylabel("Altitude (km)", fontsize=fs) # set yaxis label  
        ax1[1,0].set_xlabel(r'$C_{\rm bsc}$ (Mm$^{-1}$s$r^{-1}$)', fontsize=fs) # set xaxis label    
        ax1[1,0].set_ylim(0,6) # cut y-axis off at zero   
        ax1[1,0].set_xlim(xtks['bsc355'][0],xtks['bsc355'][-1])    
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
            ax1[1,0].spines[axis].set_linewidth(2)     
        ax1[1,0].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax1[1,0].tick_params(axis='both', labelsize=fs2, rotation=0)  
        for label in ax1[1,0].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_int
        ytklbls[0] = ""
        xtklbls = ["%0.1f"%ix for ix in xtks['bsc355']]
        ax1[1,0].set_xticks(xtks['bsc355'][0:-1:3], xtklbls[0:-1:3])
        ax1[1,0].set_yticks(ytks, ytklbls)
        fig1_at2[0] = AnchoredText(f"(d)", prop=dict(size=fs), frameon=False, loc='upper right')              
        ax1[1,0].set_axisbelow(False)
        ax1[1,1].set_xlabel(r'$C_{\rm bsc}$ (Mm$^{-1}$s$r^{-1}$)', fontsize=fs) # set xaxis label   
        ax1[1,1].set_ylim(0,6) # cut y-axis off at zero   
        ax1[1,1].set_xlim(xtks['bsc532'][0],xtks['bsc532'][-1])     
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
            ax1[1,1].spines[axis].set_linewidth(2)     
        ax1[1,1].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax1[1,1].tick_params(axis='both', labelsize=fs, rotation=0)  
        for label in ax1[1,1].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_null
        xtklbls = ["%0.1f"%ix for ix in xtks['bsc532']]
        ax1[1,1].set_xticks(xtks['bsc532'][0:-1:3], xtklbls[0:-1:3])
        ax1[1,1].set_yticks(ytks, ytklbls)
        fig1_at2[1] = AnchoredText(f"(e)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax1[1,1].set_axisbelow(False)
        #ax1[1,2].set_xlabel('1064 nm Extinction (Mm$^{-1}$)', fontsize=fs) # set xaxis label   
        ax1[1,2].set_xlabel(r'$C_{\rm bsc}$ (Mm$^{-1}$s$r^{-1}$)', fontsize=fs) # set xaxis label   
        ax1[1,2].set_ylim(0,6) # cut y-axis off at zero   
        ax1[1,2].set_xlim(xtks['bsc1064'][0],xtks['bsc1064'][-1])     
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
            ax1[1,2].spines[axis].set_linewidth(2)     
        ax1[1,2].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax1[1,2].tick_params(axis='both', labelsize=fs, rotation=0)  
        for label in ax1[1,2].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_null
        xtklbls = ["%0.1f"%ix for ix in xtks['bsc1064']]
        ax1[1,2].set_xticks(xtks['bsc1064'][0:-1:3], xtklbls[0:-1:3])
        ax1[1,2].set_yticks(ytks, ytklbls)
        fig1_at2[2] = AnchoredText(f"(f)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax1[1,2].set_axisbelow(False)
        ax1[2,0].set_ylabel("Altitude (km)", fontsize=fs) # set yaxis label   
        ax1[2,0].set_xlabel(r'LR (sr)', fontsize=fs) # set xaxis label   
        ax1[2,0].set_ylim(0,6) # cut y-axis off at zero   
        ax1[2,0].set_xlim(xtks['lr355'][0],xtks['lr355'][-1])    
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
            ax1[2,0].spines[axis].set_linewidth(2)     
        ax1[2,0].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax1[2,0].tick_params(axis='both', labelsize=fs2, rotation=0)  
        for label in ax1[2,0].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_int
        ytklbls[0] = ""
        xtklbls = ["%0.0f"%ix for ix in xtks['lr355']]
        ax1[2,0].set_xticks(xtks['lr355'][0:-1:3], xtklbls[0:-1:3])
        ax1[2,0].set_yticks(ytks, ytklbls)
        fig1_at3[0] = AnchoredText(f"(g)", prop=dict(size=fs), frameon=False, loc='upper right')              
        ax1[2,0].set_axisbelow(False)
        ax1[2,1].set_xlabel(r'LR (sr)', fontsize=fs) # set xaxis label   
        ax1[2,1].set_ylim(0,6) # cut y-axis off at zero   
        ax1[2,1].set_xlim(xtks['lr532'][0],xtks['lr532'][-1])     
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
            ax1[2,1].spines[axis].set_linewidth(2)     
        ax1[2,1].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax1[2,1].tick_params(axis='both', labelsize=fs, rotation=0)  
        for label in ax1[2,1].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_null
        xtklbls = ["%0.0f"%ix for ix in xtks['lr532']]
        ax1[2,1].set_xticks(xtks['lr532'][0:-1:3], xtklbls[0:-1:3])
        ax1[2,1].set_yticks(ytks, ytklbls)
        fig1_at3[1] = AnchoredText(f"(h)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax1[2,1].set_axisbelow(False)
        ax1[2,2].set_xlabel(r'$\frac{{\rm coarse} \ C_{\rm ext}}{{\rm bulk} \ C_{\rm ext}}$ (532 nm)', fontsize=fs) # set xaxis label
        ax1[2,2].set_ylim(0,6) # cut y-axis off at zero   
        ax1[2,2].set_xlim(xtks['CtoTExtRatio'][0],xtks['CtoTExtRatio'][-1])     
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
            ax1[2,2].spines[axis].set_linewidth(2)     
        ax1[2,2].tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax1[2,2].tick_params(axis='both', labelsize=fs, rotation=0)  
        for label in ax1[2,2].get_xticklabels():
            label.set_horizontalalignment('center')
        ytklbls = ytklbls_null
        xtklbls = ["%0.2f"%ix for ix in xtks['CtoTExtRatio']]
        ax1[2,2].set_xticks(xtks['CtoTExtRatio'][0:-1:3], xtklbls[0:-1:3])
        ax1[2,2].set_yticks(ytks, ytklbls)
        fig1_at4 = AnchoredText(f"(i)", prop=dict(size=fs), frameon=False, loc='upper right')
        ax1[2,2].set_axisbelow(False)   

        plt.tight_layout()
        plt.subplots_adjust(left=0.1, bottom=0.09, right=0.99, top=0.95)
        bounds3 = np.hstack((-1,0,1,10,100,200,400,800,1000,2000,4000,8000,10000,12000))
        lenbnds = len(bounds3)
        boundsLbs3 = bounds3.astype(str)
        boundsLbs3[0] = f""
        boundsLbs3[lenbnds-2] = f">{boundsLbs3[lenbnds-2]}"
        boundsLbs3[lenbnds-1] = ""     
        N3 = len(bounds3)-1
        Jet = plt.get_cmap('jet', N3)
        newcolors = Jet(np.linspace(0, 1, N3))
        wht = np.array([1, 1, 1, 1])
        gry = np.array([0.75, 0.75, 0.75, 1])
        blk = np.array([0, 0, 0, 1])
        newcolors[0, :] = wht
        newcolors[-1, :] = blk
        newcolors = np.vstack((gry,newcolors))
        cmap3 = ListedColormap(newcolors)
        norm3 = mpl.colors.BoundaryNorm(bounds3, cmap3.N)
        rcParams['figure.figsize'] = 7, 4 
        fig3,ax3=plt.subplots(2, 1) # create figure and subplot    
        ax3[0].set_facecolor(gry)
        ax3[0].set_ylabel("Altitude (km)") #,,fontsize=40font='serif',fontname="Times New Roman"
        #ax3[0].set_xlabel(r"Dry D (nm)") 
        ax3[0].set_xlim(D_grd["dpg"][0]*1000,D_grd["dpg"][-1]*1000)
        ax3[0].set_xscale("log")     
        xtklbls = ["" for ix in np.array([0,1,2,3,4])]
        ax3[0].set_xticks(np.array([1,10,100,1000,10000]), xtklbls)
        ax3[0].set_ylim(0,6) # cut y-axis off at zero   
        ax3[0].set_yticks(ytks, ytklbls_int)  
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
           ax3[0].spines[axis].set_linewidth(1.5)     
        ax3[0].tick_params(direction='inout', length=16, width=1.5) # set inside facing ticks, ticklength, and tick line width
        ax3[0].tick_params(axis='both', labelsize=fs, rotation=0)  
        ax3[0].tick_params(axis='both',which="minor",direction='inout', length=8, width=1.5) # set inside facing ticks, ticklength, and tick line width
        for label in ax3[0].get_xticklabels():
           label.set_horizontalalignment('center')
        fig3_ata = AnchoredText('(a) Dry fine', prop=dict(size=fs), frameon=False, loc='upper left')
        ax3[1].set_facecolor(gry)
        ax3[1].set_ylabel("Altitude (km)") #,,fontsize=40font='serif',fontname="Times New Roman"
        ax3[1].set_xlabel(r"$D$ (nm)") 
        ax3[1].set_xscale("log")      
        ax3[1].set_ylim(0,6) # cut y-axis off at zero   
        ax3[1].set_xlim(D_grd["dpg"][0]*1000,D_grd["dpg"][-1]*1000)
        xtklbls = [r"10$^{%i}$"%ix for ix in np.array([0,1,2,3,4])]
        ax3[1].set_xticks(np.array([1,10,100,1000,10000]), xtklbls)
        ax3[1].set_yticks(ytks, ytklbls_int) 
        for axis in ['top','bottom','left','right']:
           ax3[1].spines[axis].set_linewidth(1.5)     
        ax3[1].tick_params(direction='inout', length=16, width=1.5) # set inside facing ticks, ticklength, and tick line width
        ax3[1].tick_params(axis='both', labelsize=fs, rotation=0)  
        ax3[1].tick_params(axis='both', which="minor", direction='inout', length=8, width=1.5) # set inside facing ticks, ticklength, and tick line width
        for label in ax3[1].get_xticklabels():
           label.set_horizontalalignment('center')
        fig3_atb = AnchoredText('(b) Ambient', prop=dict(size=fs), frameon=False, loc='upper left')
        cax3 = plt.axes([0.765, 0.1, 0.055, 0.85])
        #plt.tight_layout()            
        plt.subplots_adjust(left=0.10, bottom=0.16, right=0.74, top=0.95)#
        bounds4 = np.array([-1,0,0.1,1,5,10,50,100,150,200,400,800,1000])
        lenbnds = len(bounds4)
        boundsLbs4 = ["-1","0","0.1","1","5","10","50","100","150","200","400","800","1000"]
        boundsLbs4[0] = f""
        boundsLbs4[lenbnds-2] = f">{boundsLbs4[lenbnds-2]}"
        boundsLbs4[lenbnds-1] = ""     
        N4 = len(bounds4)-1
        Jet = plt.get_cmap('jet', N4)
        newcolors = Jet(np.linspace(0, 1, N4))
        newcolors[0, :] = wht
        newcolors[-1, :] = blk
        newcolors = np.vstack((gry,newcolors))
        cmap4 = ListedColormap(newcolors)
        norm4 = mpl.colors.BoundaryNorm(bounds4, cmap4.N)
        rcParams['figure.figsize'] = 7, 4
        fig4,ax4=plt.subplots(2, 1) # create figure and subplot    
        ax4[0].set_facecolor(gry)
        ax4[0].set_ylabel("Altitude (km)") #,,fontsize=40font='serif',fontname="Times New Roman"
        #ax4[0].set_xlabel(r"Dry D (nm)") 
        ax4[0].set_xlim(D_grd["dpg"][0]*1000,D_grd["dpg"][-1]*1000)
        ax4[0].set_xscale("log")     
        xtklbls = ["" for ix in np.array([0,1,2,3,4])]
        ax4[0].set_xticks(np.array([1,10,100,1000,10000]), xtklbls)
        ax4[0].set_ylim(0,6) # cut y-axis off at zero   
        ax4[0].set_yticks(ytks, ytklbls_int)  
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
           ax4[0].spines[axis].set_linewidth(1.5)     
        ax4[0].tick_params(direction='inout', length=16, width=1.5) # set inside facing ticks, ticklength, and tick line width
        ax4[0].tick_params(axis='both', labelsize=fs, rotation=0)  
        ax4[0].tick_params(axis='both',which="minor",direction='inout', length=8, width=1.5) # set inside facing ticks, ticklength, and tick line width
        for label in ax4[0].get_xticklabels():
           label.set_horizontalalignment('center')
        fig4_ata = AnchoredText('(a) Dry fine', prop=dict(size=fs), frameon=False, loc='upper left')
        ax4[1].set_facecolor(gry)
        ax4[1].set_ylabel("Altitude (km)") #,,fontsize=40font='serif',fontname="Times New Roman"
        ax4[1].set_xlabel(r"$D$ (nm)") 
        ax4[1].set_xscale("log")      
        ax4[1].set_ylim(0,6) # cut y-axis off at zero   
        ax4[1].set_xlim(D_grd["dpg"][0]*1000,D_grd["dpg"][-1]*1000)
        xtklbls = [r"10$^{%i}$"%ix for ix in np.array([0,1,2,3,4])]
        ax4[1].set_xticks(np.array([1,10,100,1000,10000]), xtklbls)
        ax4[1].set_yticks(ytks, ytklbls_int) 
        for axis in ['top','bottom','left','right']:
           ax4[1].spines[axis].set_linewidth(1.5)     
        ax4[1].tick_params(direction='inout', length=16, width=1.5) # set inside facing ticks, ticklength, and tick line width
        ax4[1].tick_params(axis='both', labelsize=fs, rotation=0)  
        ax4[1].tick_params(axis='both', which="minor", direction='inout', length=8, width=1.5) # set inside facing ticks, ticklength, and tick line width
        for label in ax4[1].get_xticklabels():
           label.set_horizontalalignment('center')
        fig4_atb = AnchoredText('(b) Ambient', prop=dict(size=fs), frameon=False, loc='upper left')
        cax4 = plt.axes([0.765, 0.1, 0.055, 0.85])
        #plt.tight_layout()            
        plt.subplots_adjust(left=0.10, bottom=0.16, right=0.74, top=0.95)#
        bounds5 = np.array([-1,0,0.0001,0.001,0.01,0.1,1,5,10,50,100])
        lenbnds = len(bounds5)
        boundsLbs5 = ["-1","0",r"$10^{-4}$",r"$10^{-3}$",r"$10^{-2}$",r"$10^{-1}$","1","5","10","50","100"]
        boundsLbs5[0] = f""
        boundsLbs5[lenbnds-2] = f">{boundsLbs5[lenbnds-2]}"
        boundsLbs5[lenbnds-1] = ""     
        N5 = len(bounds5)-1
        Jet = plt.get_cmap('jet', N5)
        newcolors = Jet(np.linspace(0, 1, N5))
        newcolors[0, :] = wht
        newcolors[-1, :] = blk
        newcolors = np.vstack((gry,newcolors))
        cmap5 = ListedColormap(newcolors)
        norm5 = mpl.colors.BoundaryNorm(bounds5, cmap5.N)
        rcParams['figure.figsize'] = 7, 4 
        fig5,ax5=plt.subplots(2, 1) # create figure and subplot    
        ax5[0].set_facecolor(gry)
        ax5[0].set_ylabel("Altitude (km)") #,,fontsize=40font='serif',fontname="Times New Roman"
        #ax5[0].set_xlabel(r"Dry D (nm)") 
        ax5[0].set_xlim(D_grd["dpg"][0]*1000,D_grd["dpg"][-1]*1000)
        ax5[0].set_xscale("log")     
        xtklbls = ["" for ix in np.array([0,1,2,3,4])]
        ax5[0].set_xticks(np.array([1,10,100,1000,10000]), xtklbls)
        ax5[0].set_ylim(0,6) # cut y-axis off at zero   
        ax5[0].set_yticks(ytks, ytklbls_int)  
        for axis in ['top','bottom','left','right']:    # set the line widths of the axes
           ax5[0].spines[axis].set_linewidth(1.5)     
        ax5[0].tick_params(direction='inout', length=16, width=1.5) # set inside facing ticks, ticklength, and tick line width
        ax5[0].tick_params(axis='both', labelsize=fs, rotation=0)  
        ax5[0].tick_params(axis='both',which="minor",direction='inout', length=8, width=1.5) # set inside facing ticks, ticklength, and tick line width
        for label in ax5[0].get_xticklabels():
           label.set_horizontalalignment('center')
        fig5_ata = AnchoredText('(a) Dry fine', prop=dict(size=fs), frameon=False, loc='upper left')
        ax5[1].set_facecolor(gry)
        ax5[1].set_ylabel("Altitude (km)") #,,fontsize=40font='serif',fontname="Times New Roman"
        ax5[1].set_xlabel(r"$D$ (nm)") 
        ax5[1].set_xscale("log")      
        ax5[1].set_ylim(0,6) # cut y-axis off at zero   
        ax5[1].set_xlim(D_grd["dpg"][0]*1000,D_grd["dpg"][-1]*1000)
        xtklbls = [r"10$^{%i}$"%ix for ix in np.array([0,1,2,3,4])]
        ax5[1].set_xticks(np.array([1,10,100,1000,10000]), xtklbls)
        ax5[1].set_yticks(ytks, ytklbls_int) 
        for axis in ['top','bottom','left','right']:
           ax5[1].spines[axis].set_linewidth(1.5)     
        ax5[1].tick_params(direction='inout', length=16, width=1.5) # set inside facing ticks, ticklength, and tick line width
        ax5[1].tick_params(axis='both', labelsize=fs, rotation=0)  
        ax5[1].tick_params(axis='both', which="minor", direction='inout', length=8, width=1.5) # set inside facing ticks, ticklength, and tick line width
        for label in ax5[1].get_xticklabels():
           label.set_horizontalalignment('center')
        fig5_atb = AnchoredText('(b) Ambient', prop=dict(size=fs), frameon=False, loc='upper left')
        cax5 = plt.axes([0.765, 0.1, 0.055, 0.85])
        #plt.tight_layout()            
        plt.subplots_adjust(left=0.10, bottom=0.16, right=0.74, top=0.95)
        rcParams['figure.figsize'] = 4.5, 3.25 # W, H
        fig10,ax10=plt.subplots()
        ax10.set_xlabel(r"count", fontsize=fs) # set xaxis label 
        ax10.set_ylabel("Altitude (km)", fontsize=fs) # set yaxis label   
        ax10.set_ylim(0,6) # cut y-axis off at zero   
        ax10.set_yticks(ytks, ytklbls_int)
        ax10.set_xlim(xtks['count'][0],xtks['count'][-1])    
        xtklbls = ["%0.0f"%ix for ix in xtks['count']]
        ax10.set_xticks(xtks['count'][0:-1:3], xtklbls[0:-1:3])    
        for axis in ['top','bottom','left','right']:
            ax10.spines[axis].set_linewidth(2)     
        ax10.tick_params(direction='in', length=8, width=2) # set inside facing ticks, ticklength, and tick line width
        ax10.tick_params(axis='both', labelsize=fs2, rotation=0)  
        for label in ax10.get_xticklabels():
            label.set_horizontalalignment('center')
        ax10.set_axisbelow(False)
        #plt.tight_layout()    
        cax10 = plt.axes([0.5, 0.1, 0.055, 0.85])       
        plt.subplots_adjust(left=0.11, bottom=0.16, right=0.475, top=0.95)  

        aid_categories = ["Ice","Dusty Mix","Maritime","Urban","Smoke","Fresh Smoke","Polluted Maritime","Pure Dust","Untyped"]
        aid_colors = ["xkcd:royal blue","xkcd:fuchsia","xkcd:deep sky blue","xkcd:green","xkcd:red","xkcd:orange","xkcd:sienna","xkcd:dark violet","xkcd:black"]
        aid_shapes = ["d","o","^","s","d","o","^","s","h"] 
        aid_lines = ["-","-","-","-","--","--","--","--","-"]  
        category_to_color = dict(zip(aid_categories, aid_colors))# 1. Define Categories and Colors
        aid_cmap = mcolors.ListedColormap(aid_colors)# 2. Create a Colormap and Normalization
        aid_bounds = np.arange(len(aid_categories) + 1) - 0.5 # Boundaries for each category
        aid_norm = mcolors.BoundaryNorm(aid_bounds, aid_cmap.N)
        sm = plt.cm.ScalarMappable(cmap=aid_cmap, norm=aid_norm)# 3. Create a ScalarMappable
        sm.set_array([]) # Important for ScalarMappable without data

        legstart = Collocated_data_final[legid]["legstart"]
        legstop = Collocated_data_final[legid]["legstop"]
        IS_col_data["frmttime"][i1,:] = np.column_stack((Collocated_data_final[legid]["legstart_datetime"],Collocated_data_final[legid]["legstop_datetime"]))
        Alt_Binned_IS_data = {}
        is_alt = Collocated_data_final[legid]["IS_Data"]["alt"]
        is_bin_indices = _altitude_bin_indices(is_alt, altgrid)
        leg_dur = len(is_alt)
        ext_weights = Collocated_data_final[legid]["IS_Data"]["ext"][:,-1,1]
        for key in Collocated_data_final[legid]["IS_Data"]:
            if (np.logical_not(key.__contains__("datetime"))):
                ydata = Collocated_data_final[legid]["IS_Data"][key]
                Alt_Binned_IS_data[key] = bin_data(is_alt,ydata,altgrid,is_bin_indices)
                if key in IS_col_data:
                    IS_col_data[key][i1,...] = compute_weighted_stats(ydata, ext_weights)
        Y_alt = {}
        Y_alt["ldr"], ldr_weights = _rebin_extinction_weighted_ldr(
            hsrl_altgrd,
            Collocated_data_final[legid]["HSRL_Data"]["ldr"],
            Collocated_data_final[legid]["HSRL_Data"]["ext"],
            altgrid,
        )
        total_ldr_weight = np.sum(ldr_weights[:, 1])
        if total_ldr_weight > 0:
            HSRL_col_data["ldr_532"][i1] = np.nansum(
                Y_alt["ldr"][:, 1, 0] * ldr_weights[:, 1]
            ) / total_ldr_weight
        Y_alt["lr"] = rebin_3d_by_altitude(hsrl_altgrd,Collocated_data_final[legid]["HSRL_Data"]["lr"],altgrid)
        Y_alt["ext"] = rebin_3d_by_altitude(hsrl_altgrd,Collocated_data_final[legid]["HSRL_Data"]["ext"],altgrid)
        Y_alt["bsc"] = rebin_3d_by_altitude(hsrl_altgrd,Collocated_data_final[legid]["HSRL_Data"]["bsc"],altgrid)
        HSRL_col_data["lat"][i1] = np.nanmean(Collocated_data_final[legid]["HSRL_Data"]["lat"])
        HSRL_col_data["lon"][i1] = np.nanmean(Collocated_data_final[legid]["HSRL_Data"]["lon"])
        is_lat = np.nanmean(Collocated_data_final[legid]["IS_Data"]["lat"])
        is_lon = np.nanmean(Collocated_data_final[legid]["IS_Data"]["lon"])
        IS_col_data["sepatation"][i1] = haversine_distance(HSRL_col_data["lat"][i1],HSRL_col_data["lon"][i1],is_lat,is_lon)*1000
        HSRL_col_data["aod"][i1,...] = sample_stats(Collocated_data_final[legid]["HSRL_Data"]["aod"])
        hrsl_aid = Collocated_data_final[legid]["HSRL_Data"]["aid"].astype(int)
        aid_counts = (hrsl_aid[:, :, None] == np.arange(len(HSRLAerosolType))).sum(axis=0)
        aid_counts_rebin = rebin_sum_2d_by_altitude(hsrl_altgrd,aid_counts,altgrid)
        HSRL_alt_data["aid"][i1,...] = aid_counts_rebin
        sphrs = np.where((Y_alt["ldr"][:,1,0]<=0.08))[0]
        nonsphrs = {}
        nonsphrs[0] = np.where((Y_alt["ldr"][:,1,0]>0.08)&(Y_alt["lr"][:,1,0]<35))[0]#(YLDR[532]>0.08)&(Y3[532]<35)
        nonsphrs[1] = np.where((Y_alt["ldr"][:,1,0]>0.08)&(Y_alt["lr"][:,1,0]>35))[0]#(YLDR[532]>0.08)&(Y3[532]<35)    
        X_alt = {}
        for key in Y_alt:
            X_alt[key] = Alt_Binned_IS_data[key]
            for shptyp in derived_dict_nonspheres:
                X_alt[key][nonsphrs[shptyp],...] = Alt_Binned_IS_data[f"{key}_nonspheres_{shptyp}"][nonsphrs[shptyp],...]
            IS_alt_data[key][i1,...] = X_alt[key]  
            HSRL_alt_data[key][i1,...] = Y_alt[key]                
        plot_profile = _plot_profile_has_enough_pairs(
            X_alt["ext"][:, -1, 1, 0], Y_alt["ext"][:, 1, 0]
        )
        if Y_alt is not None:
            Alt_Binned_IS_data["ctotextratio"] = _coarse_extinction_fraction(X_alt["ext"])
            for key in Alt_Binned_IS_data:
                if np.logical_not(key.__contains__("_nonspheres_"))&(key not in Y_alt):
                    if key in IS_alt_data:
                        IS_alt_data[key][i1,...] = Alt_Binned_IS_data[key]
            IS_alt_data["alt"][i1,...] = Alt_Binned_IS_data["alt"]            
            if "RSP_Data" in Collocated_data_final[legid]:
                costfunc_flag = np.where((Collocated_data_final[legid]["RSP_Data"]["costfunction"]<0.15))[0]
                if len(costfunc_flag)>0:
                    rsp_dat = {}
                    for key in Collocated_data_final[legid]["RSP_Data"]:
                        if key in RSP_col_data:
                            dat = Collocated_data_final[legid]["RSP_Data"][key][costfunc_flag,...]
                            if (key.__contains__("frmttime")):
                                timestamps = [dt.timestamp() for dt in dat]
                                mean_timestamp = sum(timestamps) / len(timestamps)
                                mean_date = datetime.datetime.fromtimestamp(mean_timestamp)
                                RSP_col_data[key][i1,:] = np.stack((np.nanmin(dat),mean_date,np.nanmax(dat)))
                                rsp_dat[key] = RSP_col_data[key] 
                            else:
                                RSP_col_data[key][i1,:] = sample_stats(dat)
                                rsp_dat[key] = RSP_col_data[key][i1,...,0]
                else:
                    rsp_dat = None
            else:
                rsp_dat = None
            remote_profiles = [
                (
                    "HSRL-2",
                    HSRL_col_data["lat"][i1],
                    HSRL_col_data["lon"][i1],
                    "xkcd:royal blue",
                    "s",
                )
            ]
            if rsp_dat is not None:
                remote_profiles.append(
                    (
                        "RSP",
                        RSP_col_data["lat"][i1, 0],
                        RSP_col_data["lon"][i1, 0],
                        "xkcd:dark orange",
                        "^",
                    )
                )
            valid_remote_profiles = [
                profile for profile in remote_profiles
                if np.all(np.isfinite(profile[1:3]))
            ]
            if plot_profile and np.all(np.isfinite([is_lat, is_lon])) and valid_remote_profiles:
                fig_location, ax_location = plt.subplots(figsize=(8, 6), dpi=200)
                ax_location.scatter(
                    is_lon,
                    is_lat,
                    color="xkcd:dark green",
                    marker="D",
                    s=85,
                    edgecolor="black",
                    zorder=3,
                    label="In-situ profile mean",
                )
                map_lons = [is_lon]
                map_lats = [is_lat]
                for profile_name, remote_lat, remote_lon, profile_color, marker in valid_remote_profiles:
                    distance_km = haversine_distance(
                        is_lat, is_lon, remote_lat, remote_lon
                    )
                    ax_location.plot(
                        [is_lon, remote_lon],
                        [is_lat, remote_lat],
                        color=profile_color,
                        linewidth=1.5,
                        alpha=0.8,
                        zorder=1,
                    )
                    ax_location.scatter(
                        remote_lon,
                        remote_lat,
                        color=profile_color,
                        marker=marker,
                        s=75,
                        edgecolor="black",
                        zorder=3,
                        label=f"{profile_name} profile ({distance_km:.2f} km)",
                    )
                    ax_location.annotate(
                        f"{distance_km:.2f} km",
                        ((is_lon + remote_lon) / 2, (is_lat + remote_lat) / 2),
                        xytext=(4, 4),
                        textcoords="offset points",
                        fontsize=9,
                        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
                    )
                    map_lons.append(remote_lon)
                    map_lats.append(remote_lat)
                mean_latitude = np.nanmean(map_lats)
                longitude_padding = max((max(map_lons) - min(map_lons)) * 0.15, 0.01)
                latitude_padding = max((max(map_lats) - min(map_lats)) * 0.15, 0.01)
                ax_location.set_xlim(min(map_lons) - longitude_padding, max(map_lons) + longitude_padding)
                ax_location.set_ylim(min(map_lats) - latitude_padding, max(map_lats) + latitude_padding)
                ax_location.set_aspect(
                    1 / max(abs(np.cos(np.radians(mean_latitude))), 1e-6)
                )
                ax_location.set_xlabel("Longitude (degrees)")
                ax_location.set_ylabel("Latitude (degrees)")
                ax_location.set_title(f"External-closure profile locations: {legid}")
                ax_location.grid(True, linestyle=":", alpha=0.6)
                ax_location.legend(loc="best")
                fig_location.tight_layout()
                fig_location.savefig(
                    f"{filename_prefix}-External_Closure_Profile_Locations_{legid}_{ouput_filename_suffix}.png",
                    dpi=300,
                )
                plt.close(fig_location)
            fine_sd_adj_time = np.full((leg_dur,len(D_grd["dpg"]),3),np.nan)
            coarse_sd_time = np.full((leg_dur,len(D_grd["dpg"]),3),np.nan)
            ambient_sd_time = np.full((leg_dur,len(D_grd["dpg"]),3),np.nan)
            fine_sd_time = np.full((leg_dur,len(D_grd["dpg"]),3),np.nan)
            sd_f = Collocated_data_final[legid]["IS_Data"]["dndlogdp_fine"]
            dpg_f_dry = Collocated_data_final[legid]["IS_Data"]["dpgf_dry"]
            dpg_f_ambient = Collocated_data_final[legid]["IS_Data"]["dpgf"]
            for i_time in range(leg_dur):
                fine_sd_time[i_time], fine_sd_adj_time[i_time] = _fine_size_distributions(
                    dpg_f_dry[i_time], dpg_f_ambient[i_time], sd_f[i_time], D_grd["dpg"]
                )
                      
                if coarseflg is not None:
                    sdnc_i = Collocated_data_final[legid]["IS_Data"]["dndlogdp_coarse"][i_time,:]
                    coarse_sd_time[i_time] = _coarse_size_distribution(
                        coarse_diameter, sdnc_i, D_grd["dpg"]
                    )
                    ambient_sd_time[i_time] = _merge_ambient_size_distributions(
                        D_grd["dpg"], dpg_f_ambient[i_time], sd_f[i_time],
                        fine_sd_adj_time[i_time], coarse_sd_time[i_time],
                    )
            if coarseflg is not None:            
                ambient_sd = bin_data(is_alt,ambient_sd_time,altgrid,is_bin_indices)
            
            fine_sd_adj = bin_data(is_alt,fine_sd_adj_time,altgrid,is_bin_indices)
            fine_sd = bin_data(is_alt,fine_sd_time,altgrid,is_bin_indices)
            X_alt["N"] = Alt_Binned_IS_data["N"]
            IS_alt_data["N"][i1,...] = X_alt["N"] 
            if rsp_dat is not None:
                Nopt = np.squeeze(Y_alt["ext"][:,1,0])/rsp_dat["crs"][0,1]
                Nopt_sigma = Y_alt["ext"][:,1,1]/rsp_dat["crs"][0,1] 
                Y_alt["N"] = np.column_stack((Nopt,Nopt_sigma))
                HSRL_col_data["N"][i1,:] = compute_weighted_stats(Nopt,Y_alt["ext"][:,1,1])
            else:
                Y_alt["N"] = np.full((len(altgrid),2),np.nan)
                HSRL_col_data["N"][i1,:] = np.full((2),np.nan)
            HSRL_alt_data["N"][i1,...] = Y_alt["N"]    

            fine_sd_2d = np.nanmean(fine_sd,axis=0)         
            fine_sd_adj_2d = np.nanmean(fine_sd_adj,axis=0)                 
            flx = np.where((X_alt["N"][:,-1,0]>0)&(Y_alt["N"][:,0]>0))[0]
            x0 = X_alt["N"][flx,-1,0]
            y0 = Y_alt["N"][flx,0]
            x1 = {}
            y1 = {}
            x2 = {}
            y2 = {} 
            x3 = {}
            y3 = {}        
            xLDR = {}
            yLDR = {}   
            datacount = len(np.where(np.logical_not(np.isnan(x0))&(np.logical_not(np.isnan(y0))))[0])
            IS_col_data["N_datacount"][i1] = datacount
            if np.nansum(datacount)>0:
                if len(x0)==1:  
                    naltstats[i1,:] = np.zeros(57)  
                    naltstats[i1,0] = legid 
                    naltstats[i1,1] = np.nan 
                    naltstats[i1,41] = x0   
                    naltstats[i1,48] = y0   
                    naltstats[i1,-1] = 1    
                else:   
                    naltstats[i1,:] = np.hstack((legid,np.nan,np.squeeze(Stats_Code.Comparison(x0,y0,prctile))))   
            aotinsitu = {}        
            for iwvl in range(n_wvl):
                flx1 = np.flatnonzero(_paired_extinction_mask(
                    X_alt["ext"][:, -1, iwvl, 0], Y_alt["ext"][:, iwvl, 0]
                ))
                x1[iwvl] = X_alt["ext"][flx1,-1,iwvl,0]
                y1[iwvl] = Y_alt["ext"][flx1,iwvl,0]
                flx2 = np.where(np.logical_not(np.isnan(X_alt["bsc"][:,-1,iwvl,0]))&(np.logical_not(np.isnan(Y_alt["bsc"][:,iwvl,0]))))[0]
                x2[iwvl] = X_alt["bsc"][flx2,-1,iwvl,0]
                y2[iwvl] = Y_alt["bsc"][flx2,iwvl,0] 
                flxLDR = np.where(np.logical_not(np.isnan(X_alt["ldr"][:,-1,iwvl,0]))&(np.logical_not(np.isnan(Y_alt["ldr"][:,iwvl,0]))))[0]
                xLDR[iwvl] = X_alt["ldr"][flxLDR,-1,iwvl,0]
                yLDR[iwvl] = Y_alt["ldr"][flxLDR,iwvl,0]
                if HSRL_wvl[iwvl] != 1064:
                    flx3 = np.where(np.logical_not(np.isnan(X_alt["lr"][:,-1,iwvl,0]))&(np.logical_not(np.isnan(Y_alt["lr"][:,iwvl,0]))))[0]
                    x3[iwvl] = X_alt["lr"][flx3,-1,iwvl,0]
                    y3[iwvl] = Y_alt["lr"][flx3,iwvl,0]

                IS_col_data["ext_datacount"][i1,iwvl] = len(flx1)
                IS_col_data["bsc_datacount"][i1,iwvl] = len(flx2)
                IS_col_data["ldr_datacount"][i1,iwvl] = len(flxLDR)
                IS_col_data["lr_datacount"][i1,iwvl] = len(flx3)
                if len(flx1)>0:
                    if len(flx1)>2:
                        aotinsitu[iwvl] = np.trapezoid(x1[iwvl]*10**(-6), x=altgrid[flx1], axis=-1)   
                    else:
                        aotinsitu[iwvl]= np.nan
                    if len(flx1)==1:
                        altstats['ext'][HSRL_wvl[iwvl]][i1,:] = np.zeros(57)
                        altstats['ext'][HSRL_wvl[iwvl]][i1,0] = legid
                        altstats['ext'][HSRL_wvl[iwvl]][i1,1] = aotinsitu[iwvl]
                        altstats['ext'][HSRL_wvl[iwvl]][i1,41] = x1[iwvl]
                        altstats['ext'][HSRL_wvl[iwvl]][i1,48] = y1[iwvl]
                        altstats['ext'][HSRL_wvl[iwvl]][i1,-1] = 1
                    else:
                        altstats['ext'][HSRL_wvl[iwvl]][i1,:] = np.hstack((legid,aotinsitu[iwvl],np.squeeze(Stats_Code.Comparison(x1[iwvl],y1[iwvl],prctile)))) 
                if len(flx2)>0:       
                    if len(x2[iwvl])== 1:
                        altstats['bsc'][HSRL_wvl[iwvl]][i1,:] = np.zeros(57)
                        altstats['bsc'][HSRL_wvl[iwvl]][i1,0] = legid
                        altstats['bsc'][HSRL_wvl[iwvl]][i1,1] = np.nan
                        altstats['bsc'][HSRL_wvl[iwvl]][i1,41] = x2[iwvl]
                        altstats['bsc'][HSRL_wvl[iwvl]][i1,48] = y2[iwvl]
                        altstats['bsc'][HSRL_wvl[iwvl]][i1,-1] = 1
                    else:
                        altstats['bsc'][HSRL_wvl[iwvl]][i1,:] = np.hstack((legid,np.nan,np.squeeze(Stats_Code.Comparison(x2[iwvl],y2[iwvl],prctile)))) 
                if len(flxLDR)>0:
                    if len(xLDR[iwvl])==1: 
                        altstats['ldr'][HSRL_wvl[iwvl]][i1,:] = np.zeros(57)    
                        altstats['ldr'][HSRL_wvl[iwvl]][i1,0] = legid
                        altstats['ldr'][HSRL_wvl[iwvl]][i1,1] = np.nan
                        altstats['ldr'][HSRL_wvl[iwvl]][i1,41] = xLDR[iwvl]
                        altstats['ldr'][HSRL_wvl[iwvl]][i1,48] = yLDR[iwvl]
                        altstats['ldr'][HSRL_wvl[iwvl]][i1,-1] = 1   
                    else:
                        altstats['ldr'][HSRL_wvl[iwvl]][i1,:] = np.hstack((legid,np.nan,np.squeeze(Stats_Code.Comparison(xLDR[iwvl],yLDR[iwvl],prctile)))) 
                if len(flx3)>0:       
                    if HSRL_wvl[iwvl] != 1064:
                        if len(x3[iwvl])== 1:
                            altstats['lr'][HSRL_wvl[iwvl]][i1,:] = np.zeros(57)
                            altstats['lr'][HSRL_wvl[iwvl]][i1,0] = legid
                            altstats['lr'][HSRL_wvl[iwvl]][i1,1] = np.nan
                            altstats['lr'][HSRL_wvl[iwvl]][i1,41] = x3[iwvl]
                            altstats['lr'][HSRL_wvl[iwvl]][i1,48] = y3[iwvl]
                            altstats['lr'][HSRL_wvl[iwvl]][i1,-1] = 1       
                        else:
                            altstats['lr'][HSRL_wvl[iwvl]][i1,:] = np.hstack((legid,np.nan,np.squeeze(Stats_Code.Comparison(x3[iwvl],y3[iwvl],prctile))))                                                                                    

            if not plot_profile:
                for figure in (fig0, fig1, fig3, fig4, fig5, fig10):
                    plt.close(figure)
                i1 += 1
                continue

            fig_components = _plot_extinction_components(
                X_alt["ext"], Alt_Binned_IS_data["accumulation_ext"],
                X_alt["bsc"], Alt_Binned_IS_data["accumulation_bsc"],
                nonsphrs[0], nonsphrs[1], altgrid / 1000, HSRL_wvl,
            )
            fig_components.savefig(
                f"{filename_prefix}-External_Closure_ext_components_alt_{legid}_{ouput_filename_suffix}.png",
                dpi=300,
            )
            plt.close(fig_components)

            if rsp_dat is not None:       
                ax0[0,0].errorbar(Y_alt["N"][:,0], altgrid/1000, xerr=Y_alt["N"][:,1], linestyle='none', elinewidth=lw, ecolor='r', capsize=3)
                ax0[0,0].plot(Y_alt["N"][:,0], altgrid/1000, 'or', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
                ax0[0,0].errorbar(X_alt["N"][:,-1,0], altgrid/1000, xerr=X_alt["N"][:,-1,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3)          #
                ax0[0,0].plot(X_alt["N"][:,-1,0], altgrid/1000, 'dk', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')       
                ax0[0,0].add_artist(fig0_ata)             
                _plot_cross_section_profiles(
                    ax0[0,1], Alt_Binned_IS_data["crs"], altgrid/1000, lw,
                    rsp_dat["crs"][0,1], rsp_dat["crs_unc"][0,1],
                )
                ax0[0,1].add_artist(fig0_atb)
                _plot_ldr_profiles(
                    ax0[0,2], Y_alt["ldr"], X_alt["ldr"][:,-1,:,:],
                    altgrid/1000, lw, HSRL_wvl, wvlclrs_hsrl, wvlclrs_is,
                )
                ax0[0,2].add_artist(fig0_atc)                                      
                ax0[0,3].errorbar(Alt_Binned_IS_data["rh"][:,0], altgrid/1000, xerr=Alt_Binned_IS_data["rh"][:,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3)     #
                ax0[0,3].plot(Alt_Binned_IS_data["rh"][:,0], altgrid/1000, 'ok', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
                ax0[0,3].add_artist(fig0_atd)
                ax0[1,0].errorbar(Alt_Binned_IS_data["kappa"][:,0], altgrid/1000, xerr=Alt_Binned_IS_data["kappa"][:,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3)     #
                ax0[1,0].errorbar(Alt_Binned_IS_data["kappa"][:,0], altgrid/1000, xerr=Alt_Binned_IS_data["kappa"][:,0]*0.2, linestyle='none', elinewidth=lw, ecolor='b', capsize=3)     #
                ax0[1,0].plot(Alt_Binned_IS_data["kappa"][:,0], altgrid/1000, 'ok', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
                ax0[1,0].add_artist(fig0_ate)
                ax0[1,1].axvspan(rsp_dat["rri_f"]-rsp_dat["rri_f_unc"], rsp_dat["rri_f"]+rsp_dat["rri_f_unc"], alpha=0.3, color='xkcd:fuchsia')
                ax0[1,1].vlines(rsp_dat["rri_f"],0,10, colors='xkcd:fuchsia', linestyles='dashed',linewidth=lw) 
                ax0[1,1].errorbar(Alt_Binned_IS_data["rri"][:,0,1,0], altgrid/1000, xerr=Alt_Binned_IS_data["rri"][:,0,1,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3)     #
                ax0[1,1].plot(Alt_Binned_IS_data["rri"][:,0,1,0], altgrid/1000, 'ok', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
                ax0[1,1].add_artist(fig0_atf)
                ax0[1,2].axvspan(rsp_dat["iri_f"]-rsp_dat["iri_f_unc"], rsp_dat["iri_f"]+rsp_dat["iri_f_unc"], alpha=0.3, color='xkcd:fuchsia')
                ax0[1,2].vlines(rsp_dat["iri_f"],0,10, colors='xkcd:fuchsia', linestyles='dashed',linewidth=lw)     
                ax0[1,2].errorbar(Alt_Binned_IS_data["iri"][:,0,1,0], altgrid/1000, xerr=Alt_Binned_IS_data["iri"][:,0,1,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3)     #  
                ax0[1,2].errorbar(Alt_Binned_IS_data["iri"][:,0,1,0], altgrid/1000, xerr=Alt_Binned_IS_data["iri"][:,0,1,0]*0.2, linestyle='none', elinewidth=lw, ecolor='b', capsize=3)     #          
                ax0[1,2].plot(Alt_Binned_IS_data["iri"][:,0,1,0], altgrid/1000, 'ok', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
                ax0[1,2].add_artist(fig0_atg)
                rsp_ssa_styles = [
                    (0, "RSP fine", "g", "dashed"),
                    (2, "RSP dust", "xkcd:orange", "dashdot"),
                    (1, "RSP sea salt/coarse", "xkcd:blue", "dotted"),
                    (3, "RSP total", "xkcd:fuchsia", "solid"),
                ]
                for rsp_im, label, color, linestyle in rsp_ssa_styles:
                    ssa_value = rsp_dat["ssa"][rsp_im,1]
                    ssa_uncertainty = rsp_dat["ssa_unc"][rsp_im,1]
                    if np.isfinite(ssa_value):
                        if np.isfinite(ssa_uncertainty) and ssa_uncertainty >= 0:
                            ax0[1,3].axvspan(
                                ssa_value-ssa_uncertainty,
                                ssa_value+ssa_uncertainty,
                                alpha=0.2,
                                color=color,
                            )
                        ax0[1,3].axvline(
                            ssa_value,
                            color=color,
                            linestyle=linestyle,
                            linewidth=lw,
                            label=label,
                        )
                ax0[1,3].errorbar(Alt_Binned_IS_data["ssa"][:,-1,1,0], altgrid/1000, xerr=Alt_Binned_IS_data["ssa"][:,-1,1,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3)     #
                ax0[1,3].plot(Alt_Binned_IS_data["ssa"][:,-1,1,0], altgrid/1000, 'ok', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
                ax0[1,3].errorbar(Alt_Binned_IS_data["ssa"][:,0,1,0], altgrid/1000, xerr=Alt_Binned_IS_data["ssa"][:,0,1,1], linestyle='none', elinewidth=lw, ecolor='g', capsize=3)     #
                ax0[1,3].plot(Alt_Binned_IS_data["ssa"][:,0,1,0], altgrid/1000, 'dg', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
                ax0[1,3].legend(fontsize=8, loc='best')
                ax0[1,3].add_artist(fig0_ath)
                _plot_fine_accumulation_reff(
                    ax0[2,0], Alt_Binned_IS_data["reff"], altgrid/1000, lw,
                    rsp_dat["reff"][0], rsp_dat["reff_unc"][0],
                    comparisons=Alt_Binned_IS_data,
                )
                ax0[2,0].add_artist(fig2_ati)
                rsp_coarse_styles = [
                    (1, "RSP sea salt/coarse", "xkcd:blue", "dashed"),
                    (2, "RSP dust", "xkcd:orange", "dashdot"),
                ]
                for rsp_im, label, color, linestyle in rsp_coarse_styles:
                    reff_value = rsp_dat["reff"][rsp_im]
                    reff_uncertainty = rsp_dat["reff_unc"][rsp_im]
                    if np.isfinite(reff_value):
                        if np.isfinite(reff_uncertainty) and reff_uncertainty >= 0:
                            ax0[2,1].axvspan(
                                reff_value-reff_uncertainty,
                                reff_value+reff_uncertainty,
                                alpha=0.2,
                                color=color,
                            )
                        ax0[2,1].axvline(
                            reff_value,
                            color=color,
                            linestyle=linestyle,
                            linewidth=lw,
                            label=label,
                        )
                ax0[2,1].errorbar(Alt_Binned_IS_data["reff"][:,1,0], altgrid/1000, xerr=Alt_Binned_IS_data["reff"][:,1,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3) 
                ax0[2,1].plot(Alt_Binned_IS_data["reff"][:,1,0], altgrid/1000, 'ok', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')     #
                ax0[2,1].legend(fontsize=8, loc='best')
                ax0[2,1].add_artist(fig2_atj)
                _plot_accumulation_veff(
                    ax0[2,2], Alt_Binned_IS_data["veff"], altgrid/1000, lw,
                    rsp_dat["veff"][0], rsp_dat["veff_unc"][0],
                )
                ax0[2,2].add_artist(fig2_atk)
                for rsp_im, label, color, linestyle in rsp_coarse_styles:
                    veff_value = rsp_dat["veff"][rsp_im]
                    veff_uncertainty = rsp_dat["veff_unc"][rsp_im]
                    if np.isfinite(veff_value):
                        if np.isfinite(veff_uncertainty) and veff_uncertainty >= 0:
                            ax0[2,3].axvspan(
                                veff_value-veff_uncertainty,
                                veff_value+veff_uncertainty,
                                alpha=0.2,
                                color=color,
                            )
                        ax0[2,3].axvline(
                            veff_value,
                            color=color,
                            linestyle=linestyle,
                            linewidth=lw,
                            label=label,
                        )
                ax0[2,3].errorbar(Alt_Binned_IS_data["veff"][:,1,0], altgrid/1000, xerr=Alt_Binned_IS_data["veff"][:,1,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3)  #         
                ax0[2,3].plot(Alt_Binned_IS_data["veff"][:,1,0], altgrid/1000, 'ok', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')    
                ax0[2,3].legend(fontsize=8, loc='best')
                ax0[2,3].add_artist(fig2_atl)                
                fig0.savefig(f"{filename_prefix}-External_Closure_opt_mphys_alt_{legid}_{ouput_filename_suffix}.png", dpi=300)
                for panls in range(len(ax0[:,0])):
                    for panls2 in range(len(ax0[0,:])):
                        ax0[panls,panls2].cla()
                        for artist in ax0[panls,panls2].lines + ax0[panls,panls2].collections:
                            artist.remove()
            else:
                ax0[0,0].errorbar(X_alt["N"][:,-1,0], altgrid/1000, xerr=X_alt["N"][:,-1,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3)          #
                ax0[0,0].plot(X_alt["N"][:,-1,0], altgrid/1000, 'dk', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')       
                ax0[0,0].add_artist(fig0_ata)             
                _plot_cross_section_profiles(
                    ax0[0,1], Alt_Binned_IS_data["crs"], altgrid/1000, lw,
                )
                ax0[0,1].add_artist(fig0_atb)
                _plot_ldr_profiles(
                    ax0[0,2], Y_alt["ldr"], X_alt["ldr"][:,-1,:,:],
                    altgrid/1000, lw, HSRL_wvl, wvlclrs_hsrl, wvlclrs_is,
                )
                ax0[0,2].add_artist(fig0_atc)                                      
                ax0[0,3].errorbar(Alt_Binned_IS_data["rh"][:,0], altgrid/1000, xerr=Alt_Binned_IS_data["rh"][:,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3)     #
                ax0[0,3].plot(Alt_Binned_IS_data["rh"][:,0], altgrid/1000, 'ok', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
                ax0[0,3].add_artist(fig0_atd)
                ax0[1,0].errorbar(Alt_Binned_IS_data["kappa"][:,0], altgrid/1000, xerr=Alt_Binned_IS_data["kappa"][:,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3)     #
                ax0[1,0].errorbar(Alt_Binned_IS_data["kappa"][:,0], altgrid/1000, xerr=Alt_Binned_IS_data["kappa"][:,0]*0.2, linestyle='none', elinewidth=lw, ecolor='b', capsize=3)     #
                ax0[1,0].plot(Alt_Binned_IS_data["kappa"][:,0], altgrid/1000, 'ok', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
                ax0[1,0].add_artist(fig0_ate)
                ax0[1,1].errorbar(Alt_Binned_IS_data["rri"][:,0,1,0], altgrid/1000, xerr=Alt_Binned_IS_data["rri"][:,0,1,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3)     #
                ax0[1,1].plot(Alt_Binned_IS_data["rri"][:,0,1,0], altgrid/1000, 'ok', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
                ax0[1,1].add_artist(fig0_atf)  
                ax0[1,2].errorbar(Alt_Binned_IS_data["iri"][:,0,1,0], altgrid/1000, xerr=Alt_Binned_IS_data["iri"][:,0,1,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3)     #  
                ax0[1,2].errorbar(Alt_Binned_IS_data["iri"][:,0,1,0], altgrid/1000, xerr=Alt_Binned_IS_data["iri"][:,0,1,0]*0.2, linestyle='none', elinewidth=lw, ecolor='b', capsize=3)     #          
                ax0[1,2].plot(Alt_Binned_IS_data["iri"][:,0,1,0], altgrid/1000, 'ok', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
                ax0[1,2].add_artist(fig0_atg)              
                ax0[1,3].errorbar(Alt_Binned_IS_data["ssa"][:,-1,1,0], altgrid/1000, xerr=Alt_Binned_IS_data["ssa"][:,-1,1,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3)     #
                ax0[1,3].plot(Alt_Binned_IS_data["ssa"][:,-1,1,0], altgrid/1000, 'ok', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
                ax0[1,3].errorbar(Alt_Binned_IS_data["ssa"][:,0,1,0], altgrid/1000, xerr=Alt_Binned_IS_data["ssa"][:,0,1,1], linestyle='none', elinewidth=lw, ecolor='g', capsize=3)     #
                ax0[1,3].plot(Alt_Binned_IS_data["ssa"][:,0,1,0], altgrid/1000, 'dg', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
                ax0[1,3].add_artist(fig0_ath)      
                _plot_fine_accumulation_reff(
                    ax0[2,0], Alt_Binned_IS_data["reff"], altgrid/1000, lw,
                    comparisons=Alt_Binned_IS_data,
                )
                ax0[2,0].add_artist(fig2_ati)
                ax0[2,1].errorbar(Alt_Binned_IS_data["reff"][:,1,0], altgrid/1000, xerr=Alt_Binned_IS_data["reff"][:,1,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3) 
                ax0[2,1].plot(Alt_Binned_IS_data["reff"][:,1,0], altgrid/1000, 'ok', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')     #
                ax0[2,1].add_artist(fig2_atj)        
                _plot_accumulation_veff(
                    ax0[2,2], Alt_Binned_IS_data["veff"], altgrid/1000, lw,
                )
                ax0[2,2].add_artist(fig2_atk)       
                ax0[2,3].errorbar(Alt_Binned_IS_data["veff"][:,1,0], altgrid/1000, xerr=Alt_Binned_IS_data["veff"][:,1,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3)  #         
                ax0[2,3].plot(Alt_Binned_IS_data["veff"][:,1,0], altgrid/1000, 'ok', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')    
                ax0[2,3].add_artist(fig2_atl)                
                fig0.savefig(f"{filename_prefix}-External_Closure_opt_mphys_alt_{legid}_{ouput_filename_suffix}.png", dpi=300)
                for panls in range(len(ax0[:,0])):
                    for panls2 in range(len(ax0[0,:])):
                        ax0[panls,panls2].cla()
                        for artist in ax0[panls,panls2].lines + ax0[panls,panls2].collections:
                            artist.remove()
            plt.close(fig0)
            if "fitted_fine_high" in Alt_Binned_IS_data:
                fig_reff, ax_reff = plt.subplots(figsize=(7, 6))
                _plot_fine_accumulation_reff(
                    ax_reff, Alt_Binned_IS_data["reff"], altgrid / 1000, lw,
                    None if rsp_dat is None else rsp_dat["reff"][0],
                    None if rsp_dat is None else rsp_dat["reff_unc"][0],
                    comparisons=Alt_Binned_IS_data,
                )
                ax_reff.set_xlabel("Effective radius (um)")
                ax_reff.set_ylabel("Altitude (km)")
                ax_reff.set_ylim(0, 6)
                ax_reff.grid(True, linestyle=":", alpha=0.6)
                for text in ax_reff.get_legend().get_texts():
                    text.set_fontsize(9)
                fig_reff.tight_layout()
                fig_reff.savefig(
                    f"{filename_prefix}-External_Closure_reff_comparison_alt_{legid}_{ouput_filename_suffix}.png",
                    dpi=300,
                )
                plt.close(fig_reff)
            accumulation_veff = Alt_Binned_IS_data["veff"][:, -1, :]
            accumulation_veff_values = accumulation_veff[:, 0]
            accumulation_veff_uncertainties = accumulation_veff[:, 1]
            fig_accumulation, ax_accumulation = plt.subplots(figsize=(7, 6))
            ax_accumulation.errorbar(
                accumulation_veff_values,
                altgrid / 1000,
                xerr=accumulation_veff_uncertainties,
                linestyle="none",
                elinewidth=lw,
                ecolor="k",
                capsize=3,
            )
            ax_accumulation.plot(
                accumulation_veff_values,
                altgrid / 1000,
                "ok",
                markeredgewidth=1.5,
                markersize=7.5,
                markeredgecolor="k",
            )
            ax_accumulation.set_xlabel(
                r"Accumulation-mode $v_{\rm eff}$ (ISARA)", fontsize=fs
            )
            ax_accumulation.set_ylabel("Altitude (km)", fontsize=fs)
            ax_accumulation.set_xlim(0, 0.5)
            ax_accumulation.set_ylim(0, 6)
            ax_accumulation.grid(True, linestyle=":", alpha=0.6)
            ax_accumulation.tick_params(direction="in", length=8, width=2)
            ax_accumulation.tick_params(axis="both", labelsize=fs)
            fig_accumulation.tight_layout()
            fig_accumulation.savefig(
                f"{filename_prefix}-External_Closure_accumulation_veff_alt_{legid}_{ouput_filename_suffix}.png",
                dpi=300,
            )
            plt.close(fig_accumulation)
              #  
            iw = 0
            for iwvl in range(n_wvl):
                ax1[0,iw].errorbar(Y_alt["ext"][:,iwvl,0], altgrid/1000, xerr=Y_alt["ext"][:,iwvl,1], linestyle='none', elinewidth=lw, ecolor=wvlclrs_hsrl[iw], capsize=3)
                ax1[0,iw].plot(Y_alt["ext"][:,iwvl,0], altgrid/1000, 'o', color=wvlclrs_hsrl[iw], markeredgewidth=1.5, markersize=7.5, markeredgecolor='k') 
                ax1[0,iw].errorbar(X_alt["ext"][:,-1,iwvl,0], altgrid/1000, xerr=X_alt["ext"][:,-1,iwvl,1][iwvl], linestyle='none', elinewidth=lw, ecolor=wvlclrs_is[iw], capsize=3)        #
                ax1[0,iw].plot(X_alt["ext"][:,-1,iwvl,0], altgrid/1000, '^', color=wvlclrs_is[iw], markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')   
                ax1[0,iw].add_artist(fig1_at1[iwvl])      
                ax1[1,iw].errorbar(Y_alt["bsc"][:,iwvl,0], altgrid/1000, xerr=Y_alt["bsc"][:,iwvl,1], linestyle='none', elinewidth=lw, ecolor=wvlclrs_hsrl[iw], capsize=3)
                ax1[1,iw].plot(Y_alt["bsc"][:,iwvl,0], altgrid/1000, 'o', color=wvlclrs_hsrl[iw], markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')   
                ax1[1,iw].errorbar(X_alt["bsc"][:,-1,iwvl,0], altgrid/1000, xerr=X_alt["bsc"][:,-1,iwvl,1], linestyle='none', elinewidth=lw, ecolor=wvlclrs_is[iw], capsize=3)  #
                ax1[1,iw].plot(X_alt["bsc"][:,-1,iwvl,0], altgrid/1000, '^', color=wvlclrs_is[iw], markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')   
                ax1[1,iw].add_artist(fig1_at2[iwvl])
                if HSRL_wvl[iwvl] != 1064:
                    ax1[2,iw].errorbar(Y_alt["lr"][:,iwvl,0], altgrid/1000, xerr=Y_alt["lr"][:,iwvl,1], linestyle='none', elinewidth=lw, ecolor=wvlclrs_hsrl[iw], capsize=3)
                    ax1[2,iw].plot(Y_alt["lr"][:,iwvl,0], altgrid/1000, 'o', color=wvlclrs_hsrl[iw], markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
                    ax1[2,iw].errorbar(X_alt["lr"][:,-1,iwvl,0], altgrid/1000, xerr=X_alt["lr"][:,-1,iwvl,1], linestyle='none', elinewidth=lw, ecolor=wvlclrs_is[iw], capsize=3)        #
                    ax1[2,iw].plot(X_alt["lr"][:,-1,iwvl,0], altgrid/1000, '^', color=wvlclrs_is[iw], markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
                    ax1[2,iw].add_artist(fig1_at3[iwvl])      
                iw += 1   
            fractions = Alt_Binned_IS_data["ctotextratio"][:, 0]
            finite_fractions = fractions[np.isfinite(fractions)]
            if finite_fractions.size and finite_fractions.max() > 1:
                ax1[2,2].set_xlim(0, np.ceil(finite_fractions.max() * 10) / 10)
            ax1[2,2].errorbar(fractions, altgrid/1000, xerr=Alt_Binned_IS_data["ctotextratio"][:,1], linestyle='none', elinewidth=lw, ecolor='k', capsize=3)
            ax1[2,2].plot(fractions, altgrid/1000, '^', color='k', markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')
            ax1[2,2].add_artist(fig1_at4)
            fig1.savefig(f"{filename_prefix}-External_Closure_extwvl_alt_{legid}_{ouput_filename_suffix}.png", dpi=300)
            for panls in range(len(ax1[:,0])):
                for panls2 in range(len(ax1[0,:])):
                    ax1[panls,panls2].cla()
                    for artist in ax1[panls,panls2].lines + ax1[panls,panls2].collections:
                        artist.remove()
            plt.close(fig1)
           #    
          #
            im3 = ax3[0].pcolor(D_grd["dpg"]*1000,altgrid/1000, fine_sd[:,:,0,0], cmap=cmap3, norm=norm3)    
            ax3[0].add_artist(fig3_ata)   
            im3 = ax3[1].pcolor(D_grd["dpg"]*1000,altgrid/1000, fine_sd_adj[:,:,0,0], cmap=cmap3, norm=norm3)
            ax3[1].add_artist(fig3_atb)
            cbar =  plt.colorbar(im3,cax=cax3,cmap=cmap3, norm=norm3,boundaries=bounds3,ticks=bounds3)
            cbar.set_ticklabels(boundsLbs3)    
            cbar.outline.set_linewidth(1.5)
            cbar.ax.tick_params(length=8, width=1.5, which="major")
            cbar.set_label(r"$\dfrac{{\rm d}N}{{\rm d} \log D} \ (\rm cm^{-3})$",labelpad=-40)
            if coarseflg is None:
                fig3.savefig(f"{filename_prefix}-External_Closure_SD_alt_{legid}_{ouput_filename_suffix}", dpi=300)
            for panls in range(len(ax3)):
                for artist in ax3[panls].lines + ax3[panls].collections:
                    artist.remove()
            #plt.close(fig3)
            #
            im4 = ax4[0].pcolor(D_grd["dpg"]*1000,altgrid/1000, fine_sd[:,:,1,0], cmap=cmap4, norm=norm4)    
            ax4[0].add_artist(fig4_ata)   
            im4 = ax4[1].pcolor(D_grd["dpg"]*1000,altgrid/1000, fine_sd_adj[:,:,1,0], cmap=cmap4, norm=norm4)
            ax4[1].add_artist(fig4_atb)
            cbar =  plt.colorbar(im4,cax=cax4,cmap=cmap4, norm=norm4,boundaries=bounds4,ticks=bounds4)
            cbar.set_ticklabels(boundsLbs4)    
            cbar.outline.set_linewidth(1.5)
            cbar.ax.tick_params(length=8, width=1.5, which="major")
            cbar.set_label(r"$\dfrac{{\rm d}S}{{\rm d} \log D} \ (\rm \mu m^2 \ cm^{-3})$",labelpad=-35)
            if coarseflg is None:
                fig4.savefig(f"{filename_prefix}-External_Closure_SDA_alt_{legid}_{ouput_filename_suffix}", dpi=300)
            for panls in range(len(ax4)):
                for artist in ax4[panls].lines + ax4[panls].collections:
                    artist.remove()
            #plt.close(fig4)
           #
            im5 = ax5[0].pcolor(D_grd["dpg"]*1000,altgrid/1000, fine_sd[:,:,2,0], cmap=cmap5, norm=norm5)    
            ax5[0].add_artist(fig5_ata)   
            im5 = ax5[1].pcolor(D_grd["dpg"]*1000,altgrid/1000, fine_sd_adj[:,:,2,0], cmap=cmap5, norm=norm5)
            ax5[1].add_artist(fig5_atb)
            cbar =  plt.colorbar(im5,cax=cax5,cmap=cmap5, norm=norm5,boundaries=bounds5,ticks=bounds5)
            cbar.set_ticklabels(boundsLbs5)    
            cbar.outline.set_linewidth(1.5)
            cbar.ax.tick_params(length=8, width=1.5, which="major")
            cbar.set_label(r"$\dfrac{{\rm d}V}{{\rm d} \log D} \ (\rm \mu m^3 \ cm^{-3})$",labelpad=-5)
            if coarseflg is None:
                fig5.savefig(f"{filename_prefix}-External_Closure_SDV_alt_{legid}_{ouput_filename_suffix}", dpi=300)
            for panls in range(len(ax5)):
                for artist in ax5[panls].lines + ax5[panls].collections:
                    artist.remove()
            #plt.close(fig5)
            if coarseflg is not None:
               #
                bounds3c = COARSE_NUMBER_SD_BOUNDS
                bounds4c = np.array([-1, 0, .1, .3, 1, 2, 5, 10, 20, 50, 100, 400, 1000])
                bounds5c = np.array([-1, 0, .01, .05, .1, .25, .5, 1, 2, 5, 10, 20, 50, 100])
                cmap3c, norm3c, labels3c = _size_distribution_color_scale(bounds3c)
                cmap4c, norm4c, labels4c = _size_distribution_color_scale(bounds4c)
                cmap5c, norm5c, labels5c = _size_distribution_color_scale(bounds5c)
                im3 = ax3[0].pcolor(D_grd["dpg"]*1000,altgrid/1000, fine_sd[:,:,0,0], cmap=cmap3c, norm=norm3c)
                ax3[0].vlines(1000,0,10, colors='xkcd:fuchsia', linestyles='dashed',linewidth=lw)
                ax3[0].add_artist(fig3_ata)   
                im3 = ax3[1].pcolor(D_grd["dpg"]*1000,altgrid/1000, ambient_sd[:,:,0,0], cmap=cmap3c, norm=norm3c)
                ax3[1].vlines(1000,0,10, colors='xkcd:fuchsia', linestyles='dashed',linewidth=lw)
                ax3[1].add_artist(fig3_atb)
                cbar =  plt.colorbar(im3,cax=cax3,cmap=cmap3c, norm=norm3c,boundaries=bounds3c,ticks=bounds3c)
                cbar.set_ticklabels(labels3c)
                cbar.outline.set_linewidth(1.5)
                cbar.ax.tick_params(length=8, width=1.5, which="major")
                cbar.set_label(r"$\dfrac{{\rm d}N}{{\rm d} \log D} \ (\rm cm^{-3})$",labelpad=2)
                fig3.savefig(f"{filename_prefix}-External_Closure_SD_coarse_alt_{legid}_{ouput_filename_suffix}", dpi=300, bbox_inches="tight")
                for panls in range(len(ax3)):
                    for artist in ax3[panls].lines + ax3[panls].collections:
                        artist.remove()
                
               #
                im4 = ax4[0].pcolor(D_grd["dpg"]*1000,altgrid/1000, fine_sd[:,:,1,0], cmap=cmap4c, norm=norm4c)
                ax4[0].vlines(1000,0,10, colors='xkcd:fuchsia', linestyles='dashed',linewidth=lw)    
                ax4[0].add_artist(fig4_ata)  
                im4 = ax4[1].pcolor(D_grd["dpg"]*1000,altgrid/1000, ambient_sd[:,:,1,0], cmap=cmap4c, norm=norm4c)
                ax4[1].vlines(1000,0,10, colors='xkcd:fuchsia', linestyles='dashed',linewidth=lw)
                ax4[1].add_artist(fig4_atb)
                cbar =  plt.colorbar(im4,cax=cax4,cmap=cmap4c, norm=norm4c,boundaries=bounds4c,ticks=bounds4c)
                cbar.set_ticklabels(labels4c)
                cbar.outline.set_linewidth(1.5)
                cbar.ax.tick_params(length=8, width=1.5, which="major")
                cbar.set_label(r"$\dfrac{{\rm d}S}{{\rm d} \log D} \ (\rm \mu m^2 \ cm^{-3})$",labelpad=2)
                fig4.savefig(f"{filename_prefix}-External_Closure_SDA_coarse_alt_{legid}_{ouput_filename_suffix}", dpi=300, bbox_inches="tight")
                for panls in range(len(ax4)):
                    for artist in ax4[panls].lines + ax4[panls].collections:
                        artist.remove()
               #
                im5 = ax5[0].pcolor(D_grd["dpg"]*1000,altgrid/1000, fine_sd[:,:,2,0], cmap=cmap5c, norm=norm5c)
                ax5[0].vlines(1000,0,10, colors='xkcd:fuchsia', linestyles='dashed',linewidth=lw)    
                ax5[0].add_artist(fig5_ata)   
                im5 = ax5[1].pcolor(D_grd["dpg"]*1000,altgrid/1000, ambient_sd[:,:,2,0], cmap=cmap5c, norm=norm5c)
                ax5[1].vlines(1000,0,10, colors='xkcd:fuchsia', linestyles='dashed',linewidth=lw)
                ax5[1].add_artist(fig5_atb)
                cbar =  plt.colorbar(im5,cax=cax5,cmap=cmap5c, norm=norm5c,boundaries=bounds5c,ticks=bounds5c)
                cbar.set_ticklabels(labels5c)
                cbar.outline.set_linewidth(1.5)
                cbar.ax.tick_params(length=8, width=1.5, which="major")
                cbar.set_label(r"$\dfrac{{\rm d}V}{{\rm d} \log D} \ (\rm \mu m^3 \ cm^{-3})$",labelpad=2)
                fig5.savefig(f"{filename_prefix}-External_Closure_SDV_coarse_alt_{legid}_{ouput_filename_suffix}", dpi=300, bbox_inches="tight")
                for panls in range(len(ax5)):
                    for artist in ax5[panls].lines + ax5[panls].collections:
                        artist.remove()
            plt.close(fig3)
            plt.close(fig4)
            plt.close(fig5)            
            iaid = 0
            for aid_key in HSRLAerosolType:
                if HSRLAerosolType[aid_key] == 10:
                    cnum = np.full(len(aid_counts_rebin[:,iaid]),HSRLAerosolType[aid_key]-1)
                    sp = ax10.scatter(aid_counts_rebin[:,iaid], altgrid/1000, c=cnum, cmap=aid_cmap, norm=aid_norm)
                    ax10.plot(aid_counts_rebin[:,iaid], altgrid/1000, linestyle=aid_lines[iaid-1], marker=aid_shapes[iaid-1], color=aid_colors[iaid-1], markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')  
                else:
                    cnum = np.full(len(aid_counts_rebin[:,iaid]),HSRLAerosolType[aid_key])
                    sp = ax10.scatter(aid_counts_rebin[:,iaid], altgrid/1000, c=cnum, cmap=aid_cmap, norm=aid_norm)
                    ax10.plot(aid_counts_rebin[:,iaid], altgrid/1000, linestyle=aid_lines[iaid], marker=aid_shapes[iaid], color=aid_colors[iaid], markeredgewidth=1.5, markersize=7.5, markeredgecolor='k')   
                iaid += 1 
            cbar = plt.colorbar(sp, cax=cax10, cmap=aid_cmap, ticks=np.arange(len(aid_categories)), norm=aid_norm, boundaries=aid_bounds, label='Aerosol Type')# 5. Add the Colorbar, cmap=aid_cmap, ax=ax10, ticks=np.arange(len(aid_categories)), norm=aid_norm,boundaries=aid_bounds, 
            cbar.ax.set_yticklabels(aid_categories) # Set custom tick labels for categories  
            cbar.outline.set_linewidth(1.5)
            cbar.ax.tick_params(length=8, width=1.5, which="major")               
            fig10.savefig(f"{filename_prefix}-External_Closure_AIDcount_alt_{legid}_{ouput_filename_suffix}.png", dpi=300)
            ax10.cla()
            for artist in ax10.lines + ax10.collections:
                artist.remove()
            plt.close(fig10)
        i1 += 1            
#leg meta data    
    if len(IS_col_data["frmttime"])>0:
        output_dictionary = {}
        output_dictionary['data'] = {}
        output_dictionary['data']['column'] = {}
        output_dictionary['data']['vertical'] = {}
        output_dictionary['sigma'] = {}
        output_dictionary['sigma']['column'] = {}
        output_dictionary['sigma']['vertical'] = {}  
        output_dictionary['data']['column']['legstart_date_time'] = np.squeeze(IS_col_data["frmttime"][:,0])
        output_dictionary['data']['column']['legend_date_time']= np.squeeze(IS_col_data["frmttime"][:,-1])
        output_dictionary['data']['column']['RSP_date_time'] = np.squeeze(RSP_col_data['frmttime'][:,1])
        output_dictionary['data']['column']['Min_insitu_altitude_m'] = np.squeeze(np.nanmin(IS_alt_data['alt'][...,0],axis=1))
        output_dictionary['data']['column']['Max_insitu_altitude_m'] = np.squeeze(np.nanmax(IS_alt_data['alt'][...,0],axis=1))
        output_dictionary['data']['column']['LegID'] = np.array(list(Collocated_data_final))
        output_dictionary['data']['column']['aircraft_horizontal_separation_m'] = np.squeeze(IS_col_data["sepatation"]) 
        output_dictionary['data']['column']['count'] = np.squeeze(IS_col_data["ext_datacount"][:,1]) 
        output_dictionary['data']['column']['min_lat_IS'] = np.squeeze(np.nanmin(IS_alt_data["lat"][...,0],axis=1))
        output_dictionary['data']['column']['max_lat_IS'] = np.squeeze(np.nanmax(IS_alt_data["lat"][...,0],axis=1))
        output_dictionary['data']['column']['lat_RSP'] = RSP_col_data["lat"][:,0]
        output_dictionary['data']['column']['min_lon_IS'] = np.squeeze(np.nanmin(IS_alt_data["lon"][...,0],axis=1))
        output_dictionary['data']['column']['max_lon_IS'] = np.squeeze(np.nanmax(IS_alt_data["lon"][...,0],axis=1))
        output_dictionary['data']['column']['lon_RSP'] = RSP_col_data["lon"][:,0]
        output_dictionary['data']['column']['min_LDR_532_HSRL'] = np.squeeze(np.nanmin(HSRL_alt_data["ldr"][...,1,0],axis=1)) 
        output_dictionary['data']['column']['mean_LDR_532_HSRL'] = np.squeeze(HSRL_col_data["ldr_532"])
        output_dictionary['data']['column']['max_LDR_532_HSRL'] =  np.squeeze(np.nanmax(HSRL_alt_data["ldr"][...,1,0],axis=1)) 
        output_dictionary['data']['column']['min_N5um_IS_cm-3'] = np.squeeze(np.nanmin(IS_alt_data['N5'][...,0],axis=1)) 
        output_dictionary['data']['column']['max_N5um_IS_cm-3'] = np.squeeze(np.nanmax(IS_alt_data['N5'][...,0],axis=1)) 
        smoke_counts = np.nansum(HSRL_alt_data["aid"][:,:,4:5],axis=2)
        elev_Smoke_counts = np.nansum(smoke_counts[:,altgrid>2500],axis=1)
        output_dictionary['data']['column']['smoke_counts_above_2.5km'] = np.squeeze(elev_Smoke_counts)
        output_dictionary['data']['column']['min_CtoT_ext'] = np.squeeze(np.nanmin(IS_alt_data["ctotextratio"][...,0],axis=1))
        output_dictionary['data']['column']['max_CtoT_ext'] = np.squeeze(np.nanmax(IS_alt_data["ctotextratio"][...,0],axis=1))
        output_dictionary['data']['column']['mean_CtoT_ext'] =  np.squeeze(np.nanmean(IS_alt_data["ctotextratio"][...,0],axis=1))
        iaid = 0
        for aid_key in HSRLAerosolType:
            aid_cnt = np.squeeze(np.nansum(HSRL_alt_data["aid"][:,:,iaid],axis=1))
            output_dictionary['data']['column'][f'{aid_key}_count']  = np.squeeze(aid_cnt) 
            iaid += 1
        for i_mode in range(n_modes):
            rsp_im = rsp_mode_index[modes[i_mode]]
            if i_mode<n_modes-1:
                output_dictionary['data']['column'][f'Collocated_{modes[i_mode]}_reff_IS_um'] = np.squeeze(IS_col_data["reff"][:,i_mode,0])
                output_dictionary['sigma']['column'][f'Collocated_{modes[i_mode]}_reff_IS_um'] = np.squeeze(IS_col_data["reff"][:,i_mode,1])
                output_dictionary['data']['column'][f'Collocated_{modes[i_mode]}_reff_RSP_um'] = np.squeeze(RSP_col_data["reff"][:,rsp_im,0])
                output_dictionary['sigma']['column'][f'Collocated_{modes[i_mode]}_reff_RSP_um'] = np.squeeze(RSP_col_data["reff_unc"][:,rsp_im,0])
                output_dictionary['data']['column'][f'Collocated_{modes[i_mode]}_veff_IS'] = np.squeeze(IS_col_data["veff"][:,i_mode,0])
                output_dictionary['sigma']['column'][f'Collocated_{modes[i_mode]}_veff_IS'] = np.squeeze(IS_col_data["veff"][:,i_mode,1])
                output_dictionary['data']['column'][f'Collocated_{modes[i_mode]}_veff_RSP'] = np.squeeze(RSP_col_data["veff"][:,rsp_im,0])
                output_dictionary['sigma']['column'][f'Collocated_{modes[i_mode]}_veff_RSP'] = np.squeeze(RSP_col_data["veff_unc"][:,rsp_im,0])
            for iwvl in range(n_wvl):
                if iwvl<n_wvl-1:
                    output_dictionary['data']['column'][f'{modes[i_mode]}_AOT_{HSRL_wvl[iwvl]}_RSP'] = np.squeeze(RSP_col_data["aod"][:,rsp_im,iwvl,0])
                output_dictionary['data']['column'][f'Collocated_{modes[i_mode]}_ssa_{HSRL_wvl[iwvl]}_IS'] = np.squeeze(IS_col_data["ssa"][:,i_mode,iwvl,0])
                output_dictionary['sigma']['column'][f'Collocated_{modes[i_mode]}_ssa_{HSRL_wvl[iwvl]}_IS'] = np.squeeze(IS_col_data["ssa"][:,i_mode,iwvl,1])
                output_dictionary['data']['column'][f'Collocated_{modes[i_mode]}_ssa_{HSRL_wvl[iwvl]}_RSP'] = np.squeeze(RSP_col_data["ssa"][:,rsp_im,iwvl,0])
                output_dictionary['sigma']['column'][f'Collocated_{modes[i_mode]}_ssa_{HSRL_wvl[iwvl]}_RSP'] = np.squeeze(RSP_col_data["ssa_unc"][:,rsp_im,iwvl,0])
        for rsp_im, rsp_mode in enumerate(rsp_modes):
            if rsp_mode in modes:
                continue
            for iwvl in range(n_wvl):
                output_dictionary['data']['column'][f'Collocated_{rsp_mode}_ssa_{HSRL_wvl[iwvl]}_RSP'] = np.squeeze(RSP_col_data["ssa"][:,rsp_im,iwvl,0])
                output_dictionary['sigma']['column'][f'Collocated_{rsp_mode}_ssa_{HSRL_wvl[iwvl]}_RSP'] = np.squeeze(RSP_col_data["ssa_unc"][:,rsp_im,iwvl,0])
        for iwvl in range(n_wvl-1):       
            output_dictionary['data']['column'][f'{modes[-1]}_AOT_{HSRL_wvl[iwvl]}_HSRL'] = np.squeeze(HSRL_col_data["aod"][:,iwvl,0])    
            output_dictionary['sigma']['column'][f'{modes[-1]}_AOT_{HSRL_wvl[iwvl]}_HSRL'] = np.squeeze(HSRL_col_data["aod"][:,iwvl,1])
        output_dictionary['data']['column']['Collocated_fine_ssa_LARGE'] = np.squeeze(IS_col_data["ssa_m"][:,0])
        output_dictionary['sigma']['column']['Collocated_fine_ssa_LARGE'] = np.squeeze(IS_col_data["ssa_m"][:,1])
        output_dictionary['data']['column']['Collocated_fine_rri_IS'] = np.squeeze(IS_col_data["rri"][:,0,1,0])
        output_dictionary['sigma']['column']['Collocated_fine_rri_IS'] = np.squeeze(IS_col_data["rri"][:,0,1,1])
        output_dictionary['data']['column']['Collocated_fine_rri_RSP'] = np.squeeze(RSP_col_data["rri_f"][:,0])
        output_dictionary['sigma']['column']['Collocated_fine_rri_RSP'] = np.squeeze(RSP_col_data["rri_f_unc"][:,0])    
        output_dictionary['data']['column']['Collocated_fine_iri_IS'] = np.squeeze(IS_col_data["iri"][:,0,1,0])
        output_dictionary['sigma']['column']['Collocated_fine_iri_IS']= np.squeeze(IS_col_data["iri"][:,0,1,1])
        output_dictionary['data']['column']['Collocated_fine_iri_RSP']  = np.squeeze(RSP_col_data["iri_f"][:,0])
        output_dictionary['sigma']['column']['Collocated_fine_iri_RSP'] = np.squeeze(RSP_col_data["iri_f_unc"][:,0])   
        output_dictionary['data']['column']['Collocated_optical_N_IS_cm-3'] = np.squeeze(IS_col_data["N"][:,-1,0])
        output_dictionary['sigma']['column']['Collocated_optical_N_IS_cm-3'] = np.squeeze(IS_col_data["N"][:,-1,1])
        output_dictionary['data']['column']['Collocated_optical_N_RSP_cm-3'] = np.squeeze(HSRL_col_data["N"][:,0])
        output_dictionary['sigma']['column']['Collocated_optical_N_RSP_cm-3'] = np.squeeze(HSRL_col_data["N"][:,1])   
        output_dictionary['data']['column']['Collocated_accumulation_kext_IS_um2'] = np.squeeze(IS_col_data["crs"][:,-1,1,0])
        output_dictionary['sigma']['column']['Collocated_accumulation_kext_IS_um2'] = np.squeeze(IS_col_data["crs"][:,-1,1,1])
        output_dictionary['data']['column']['Collocated_accumulation_kext_RSP_um2'] = np.squeeze(RSP_col_data["crs"][:,0,1,0])
        output_dictionary['sigma']['column']['Collocated_accumulation_kext_RSP_um2'] = np.squeeze(RSP_col_data["crs_unc"][:,0,1,0])
        output_dictionary['data']['column'][f'Collocated_accumulation_reff_IS_um'] = np.squeeze(IS_col_data["reff"][:,-1,0])
        output_dictionary['sigma']['column'][f'Collocated_accumulation_reff_IS_um'] = np.squeeze(IS_col_data["reff"][:,-1,1])
        output_dictionary['data']['column'][f'Collocated_accumulation_veff_IS'] = np.squeeze(IS_col_data["veff"][:,-1,0])
        output_dictionary['sigma']['column'][f'Collocated_accumulation_veff_IS'] = np.squeeze(IS_col_data["veff"][:,-1,1])
        output_dictionary['data']['column']['Collocated_fine_reff_IS_um'] = np.squeeze(IS_col_data["reff"][:,0,0])
        output_dictionary['sigma']['column']['Collocated_fine_reff_IS_um'] = np.squeeze(IS_col_data["reff"][:,0,1])
        output_dictionary['data']['column']['Collocated_fine_veff_IS'] = np.squeeze(IS_col_data["veff"][:,0,0])
        output_dictionary['sigma']['column']['Collocated_fine_veff_IS'] = np.squeeze(IS_col_data["veff"][:,0,1])
        output_dictionary['data']['vertical']['Collocated_optical_N_legstats'] = naltstats
        output_dictionary['data']['vertical']['Collocated_optical_N_IS'] = IS_alt_data["N"][:,:,-1,0]
        output_dictionary['sigma']['vertical']['Collocated_optical_N_IS'] = IS_alt_data["N"][:,:,-1,1]
        output_dictionary['data']['vertical']['Collocated_optical_N_HSRL+RSP'] = HSRL_alt_data["N"][:,:,0]
        output_dictionary['sigma']['vertical']['Collocated_optical_N_HSRL+RSP'] = HSRL_alt_data["N"][:,:,1]
        finalkys = ["ext_coef","bsc_coef","ldr","lr"]
        finalkys2 = ["ext","bsc","ldr","lr"]
        for key in finalkys:
            output_dictionary['data']['vertical'][f'Collocated_total_{key}_legstats'] = {}
            output_dictionary['data']['vertical'][f'Collocated_total_{key}_IS'] = {}
            output_dictionary['sigma']['vertical'][f'Collocated_total_{key}_IS'] = {}
            output_dictionary['data']['vertical'][f'Collocated_total_{key}_HSRL'] = {}
            output_dictionary['sigma']['vertical'][f'Collocated_total_{key}_HSRL'] = {}
        for key in range(n_wvl):
            for idata in range(len(finalkys)-1): 
                output_dictionary['data']['vertical'][f'Collocated_total_{finalkys[idata]}_legstats'][HSRL_wvl[key]] = altstats[finalkys2[idata]][HSRL_wvl[key]]
                output_dictionary['data']['vertical'][f'Collocated_total_{finalkys[idata]}_IS'][HSRL_wvl[key]] = IS_alt_data[finalkys2[idata]][:,:,-1,key,0]
                output_dictionary['sigma']['vertical'][f'Collocated_total_{finalkys[idata]}_IS'][HSRL_wvl[key]] = IS_alt_data[finalkys2[idata]][:,:,-1,key,1]
                output_dictionary['data']['vertical'][f'Collocated_total_{finalkys[idata]}_HSRL'][HSRL_wvl[key]] = HSRL_alt_data[finalkys2[idata]][:,:,key,0]
                output_dictionary['sigma']['vertical'][f'Collocated_total_{finalkys[idata]}_HSRL'][HSRL_wvl[key]] = HSRL_alt_data[finalkys2[idata]][:,:,key,1]
            if HSRL_wvl[key] != 1064:
                output_dictionary['data']['vertical']['Collocated_total_lr_legstats'][HSRL_wvl[key]]=altstats['lr'][HSRL_wvl[key]]
                output_dictionary['data']['vertical']['Collocated_total_lr_IS'][HSRL_wvl[key]] = IS_alt_data["lr"][:,:,-1,key,0]
                output_dictionary['sigma']['vertical']['Collocated_total_lr_IS'][HSRL_wvl[key]] = IS_alt_data["lr"][:,:,-1,key,1]
                output_dictionary['data']['vertical']['Collocated_total_lr_HSRL'][HSRL_wvl[key]] = HSRL_alt_data["lr"][:,:,key,0]
                output_dictionary['sigma']['vertical']['Collocated_total_lr_HSRL'][HSRL_wvl[key]] = HSRL_alt_data["lr"][:,:,key,1]
        output_dictionary['data']['vertical']['smoke_counts'] = smoke_counts
        output_dictionary['data']['vertical']['aircraft_altitude_m'] = IS_alt_data["alt"][:,:,0]
        #output_dictionary['data']['vertical']['aircraft_horizontal_separation_m'] = Collocated_horizontal_separation_alt
        return output_dictionary
