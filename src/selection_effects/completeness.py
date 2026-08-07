"""
Completeness map utilities for the CLAGN selection-effects paper.

Functions
---------
filter_line_windows(lines, filters, threshold_frac)
    For each (line, narrow-band filter) pair, return the redshift interval
    where the line falls inside the filter passband.

build_completeness_table(result_grid, redshifts, delta_mags, ew_scales)
    Convert a simulate_grid() result array into a labelled DataFrame.

bias_correction(obs_fractions, completeness_table)
    Correct observed turn-on/off fractions for the detection efficiency.

plot_detection_efficiency(...)
    The key paper figure: P(detected) as a 2-D colour map in (z, Δmag) space
    with filter-line redshift windows over-plotted.

plot_filter_line_coverage(...)
    Summary plot of which filter captures which line at which redshift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from pathlib import Path

from src.selection_effects.sed_model import BROAD_LINES
from src.selection_effects.simulator import NARROW_BANDS, BROAD_BANDS

__all__ = [
    "filter_line_windows",
    "build_completeness_table",
    "bias_correction",
    "plot_filter_line_coverage",
    "plot_detection_efficiency",
    "plot_completeness_slices",
    "plot_chi2_noiseless_profile",
]

# ── Redshift windows where a line falls in a filter ───────────────────────────

def filter_line_windows(
    lines: dict | None = None,
    filters: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    threshold_frac: float = 0.10,
    narrow_only: bool = True,
) -> pd.DataFrame:
    """
    Return a DataFrame of redshift intervals [z_min, z_max] where each
    (line, filter) pair is active (i.e., the redshifted line falls within
    the filter passband at >= threshold_frac * peak_transmission).

    Parameters
    ----------
    lines        : dict  Line definitions (default: BROAD_LINES).
    filters      : dict  From simulator.load_splus_filters(). If None, loaded.
    threshold_frac : float  Fraction of peak transmission to define band edges.
    narrow_only  : bool  If True, only include narrow J-filters.

    Returns
    -------
    pd.DataFrame with columns:
        filter, line, lambda_rest, z_min, z_max, lambda_min_A, lambda_max_A
    """
    from src.selection_effects.simulator import load_splus_filters

    if lines is None:
        lines = BROAD_LINES
    if filters is None:
        filters = load_splus_filters()

    records = []
    for band, (fw, ft) in filters.items():
        if narrow_only and band not in NARROW_BANDS:
            continue

        peak = ft.max()
        thresh = threshold_frac * peak
        mask = ft >= thresh
        if not np.any(mask):
            continue
        lam_min = fw[mask].min()
        lam_max = fw[mask].max()

        for lname, lp in lines.items():
            lr = lp["lambda_rest"]
            z_min = max(0.0, lam_min / lr - 1.0)
            z_max = max(0.0, lam_max / lr - 1.0)
            if z_max <= z_min:
                continue
            records.append(
                {
                    "filter": band,
                    "line": lname,
                    "lambda_rest": lr,
                    "z_min": z_min,
                    "z_max": z_max,
                    "lambda_min_A": lam_min,
                    "lambda_max_A": lam_max,
                }
            )

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(["line", "z_min"]).reset_index(drop=True)
    return df


# ── Completeness table ─────────────────────────────────────────────────────────

def build_completeness_table(
    result_grid: np.ndarray,
    redshifts: np.ndarray,
    delta_mags: np.ndarray,
    ew_scales: np.ndarray,
) -> pd.DataFrame:
    """
    Flatten a (Nz, Nd, New) detection-fraction grid into a tidy DataFrame.

    Columns: z, delta_mag, ew_scale, detection_fraction.
    """
    rows = []
    for iz, z in enumerate(redshifts):
        for id_, dm in enumerate(delta_mags):
            for iew, ew_sc in enumerate(ew_scales):
                rows.append(
                    {
                        "z": float(z),
                        "delta_mag": float(dm),
                        "ew_scale": float(ew_sc),
                        "detection_fraction": float(result_grid[iz, id_, iew]),
                    }
                )
    return pd.DataFrame(rows)


# ── Bias correction ────────────────────────────────────────────────────────────

def bias_correction(
    obs_fractions: dict[str, float],
    completeness: pd.DataFrame,
    z_bins: np.ndarray,
    delta_mag_typical: float = 0.3,
    ew_scale_typical: float = 2.0,
    n_obs: dict[str, int] | None = None,
) -> pd.DataFrame:
    """
    Estimate detection-efficiency-corrected counts and fractions.

    For each redshift bin, the mean detection efficiency is looked up in the
    completeness grid at (delta_mag_typical, ew_scale_typical).

    Important: because the same efficiency is applied to all state labels,
    dividing each observed *fraction* by the same scalar does not change the
    relative composition of the three states — renormalising the corrected
    fractions exactly recovers the observed fractions.  The ``corrected_fraction``
    column is therefore kept only for backward compatibility; the more
    meaningful output is ``n_corr`` (= n_obs / efficiency), which estimates the
    intrinsic event count had the detection efficiency been unity.

    Parameters
    ----------
    obs_fractions : dict  {state: fraction} e.g. {'turn_on': 0.45, ...}
        Observed fractions over the full sample.
    completeness  : pd.DataFrame  Output of build_completeness_table().
    z_bins        : (Nbin+1,) array  Redshift bin edges.
    delta_mag_typical : float  Representative Δmag for the efficiency lookup.
    ew_scale_typical  : float  Representative EW scale for the lookup.
    n_obs : dict or None  {state: count}  Observed counts per state.
        If provided, ``n_corr = n_obs[state] / efficiency`` is added as a column.

    Returns
    -------
    pd.DataFrame with columns: z_lo, z_hi, z_mid, state, obs_fraction,
        efficiency, corrected_fraction, n_corr (if n_obs provided).
    """
    rows = []
    for i in range(len(z_bins) - 1):
        zlo, zhi = z_bins[i], z_bins[i + 1]
        zmid = 0.5 * (zlo + zhi)

        # Nearest point in completeness grid
        sub = completeness[
            (np.abs(completeness["z"] - zmid) < 0.15)
            & (np.abs(completeness["delta_mag"] - delta_mag_typical) < 0.1)
            & (np.abs(completeness["ew_scale"] - ew_scale_typical) < 0.3)
        ]
        eff = sub["detection_fraction"].mean() if len(sub) > 0 else np.nan

        for state, frac in obs_fractions.items():
            row: dict = {
                "z_lo": zlo,
                "z_hi": zhi,
                "z_mid": zmid,
                "state": state,
                "obs_fraction": frac,
                "efficiency": eff,
                "corrected_fraction": frac / eff if (eff and eff > 0) else np.nan,
            }
            if n_obs is not None:
                n = n_obs.get(state, np.nan)
                row["n_corr"] = n / eff if (eff and eff > 0 and np.isfinite(n)) else np.nan
            rows.append(row)

    return pd.DataFrame(rows)


# ── Colours / styles ───────────────────────────────────────────────────────────

# Each narrow-band filter gets a distinct colour
_FILTER_COLORS: dict[str, str] = {
    "J0378": "#8B1A8B",   # violet
    "J0395": "#4B0082",   # indigo
    "J0410": "#0000FF",   # blue
    "J0430": "#007FFF",   # azure
    "J0515": "#00AA44",   # green
    "J0660": "#FF6600",   # orange
    "J0861": "#CC0000",   # red
}

# Each emission line gets a distinct marker/hatch
_LINE_HATCHES: dict[str, str] = {
    "CIV":    "//",
    "CIII]":  "\\\\",
    "MgII":   "xx",
    "Hbeta":  "..",
    "Halpha": "++",
}

_LINE_LABELS: dict[str, str] = {
    "CIV":    r"C\,{\sc iv} $\lambda$1549",
    "CIII]":  r"C\,{\sc iii}] $\lambda$1909",
    "MgII":   r"Mg\,{\sc ii} $\lambda$2799",
    "Hbeta":  r"H$\beta$ $\lambda$4863",
    "Halpha": r"H$\alpha$ $\lambda$6565",
}

# ── Figure 1: filter–line coverage ────────────────────────────────────────────

def plot_filter_line_coverage(
    windows: pd.DataFrame | None = None,
    filters: dict | None = None,
    ax: plt.Axes | None = None,
    z_max: float = 4.5,
    bar_height: float = 0.6,
    figsize: tuple = (12, 4),
) -> plt.Figure:
    """
    Horizontal-bar chart showing which S-PLUS narrow-band filter captures
    which emission line at which redshift interval.

    Each row is an emission line; each bar is a filter passband window.
    """
    if windows is None:
        windows = filter_line_windows()

    fig, ax_ = (plt.subplots(figsize=figsize) if ax is None else (ax.figure, ax))
    ax = ax_

    line_order = ["CIV", "CIII]", "MgII", "Hbeta", "Halpha"]
    y_positions = {ln: i for i, ln in enumerate(line_order)}

    legend_patches = {}

    for _, row in windows.iterrows():
        ln = row["line"]
        band = row["filter"]
        if ln not in y_positions:
            continue

        y = y_positions[ln]
        z0, z1 = row["z_min"], row["z_max"]
        color = _FILTER_COLORS.get(band, "gray")

        ax.barh(
            y,
            z1 - z0,
            left=z0,
            height=bar_height,
            color=color,
            alpha=0.75,
            edgecolor="white",
            linewidth=0.5,
        )
        # Annotate with filter name inside bar if wide enough
        if (z1 - z0) > 0.05:
            ax.text(
                0.5 * (z0 + z1),
                y,
                band,
                ha="center",
                va="center",
                fontsize=6.5,
                color="white",
                fontweight="bold",
            )
        legend_patches[band] = mpatches.Patch(
            color=color, label=band, alpha=0.85
        )

    ax.set_yticks(list(y_positions.values()))
    ax.set_yticklabels(
        [_LINE_LABELS.get(ln, ln) for ln in line_order], fontsize=9
    )
    ax.set_xlabel("Redshift $z$", fontsize=11)
    ax.set_xlim(0, z_max)
    ax.set_title(
        "S-PLUS narrow-band coverage of broad emission lines vs. redshift",
        fontsize=11,
    )
    ax.legend(
        handles=list(legend_patches.values()),
        ncol=len(legend_patches),
        fontsize=8,
        loc="upper right",
        framealpha=0.8,
    )
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


# ── Figure 2: detection efficiency (key paper figure) ─────────────────────────

def plot_detection_efficiency(
    result_grid: np.ndarray,
    redshifts: np.ndarray,
    delta_mags: np.ndarray,
    ew_scales: np.ndarray,
    ew_scale_index: int | None = None,
    ew_scale_value: float | None = None,
    windows: pd.DataFrame | None = None,
    chi2_threshold: float = 15.0,
    figsize: tuple = (12, 6),
    cmap: str = "viridis",
    z_max: float = 4.5,
    show_windows: bool = True,
) -> plt.Figure:
    """
    **The key paper figure.**

    A 2-D colour map of detection efficiency P(detected | z, Δmag) with
    S-PLUS filter–line redshift windows overplotted as coloured bands.

    Parameters
    ----------
    result_grid : (Nz, Nd, New) array   Output of simulate_grid().
    redshifts   : (Nz,) array
    delta_mags  : (Nd,) array   in magnitudes
    ew_scales   : (New,) array
    ew_scale_index : int or None
        Which ew_scale slice to show.  If None, uses the slice closest to
        ``ew_scale_value`` (default 2.0 = doubled EW).
    ew_scale_value : float or None
    windows     : pd.DataFrame or None   From filter_line_windows().
    chi2_threshold : float
    figsize, cmap, z_max : aesthetics
    show_windows : bool   Overlay filter–line windows on the map.

    Returns
    -------
    fig : plt.Figure
    """
    if windows is None:
        windows = filter_line_windows()

    # Select EW slice
    if ew_scale_index is None:
        target = ew_scale_value if ew_scale_value is not None else 2.0
        ew_scale_index = int(np.argmin(np.abs(ew_scales - target)))
    eff_2d = result_grid[:, :, ew_scale_index]  # (Nz, Nd)

    fig, axes = plt.subplots(
        1, 2,
        figsize=figsize,
        gridspec_kw={"width_ratios": [3, 1], "wspace": 0.05},
    )
    ax_main, ax_side = axes

    # ── Colour map ─────────────────────────────────────────────────────────
    levels = np.linspace(0, 1, 21)
    Z_grid, D_grid = np.meshgrid(redshifts, delta_mags, indexing="ij")
    cf = ax_main.contourf(
        Z_grid,
        D_grid,
        eff_2d,
        levels=levels,
        cmap=cmap,
        extend="neither",
    )
    cs = ax_main.contour(
        Z_grid,
        D_grid,
        eff_2d,
        levels=[0.25, 0.50, 0.75, 0.90],
        colors="white",
        linewidths=0.8,
        alpha=0.8,
    )
    ax_main.clabel(cs, fmt="%g", fontsize=8, inline=True, colors="white")

    cbar = fig.colorbar(cf, ax=ax_main, pad=0.01)
    cbar.set_label(r"Detection efficiency $P(\mathrm{detected})$", fontsize=10)

    # ── Filter–line windows ────────────────────────────────────────────────
    if show_windows:
        line_y_offsets: dict[str, float] = {}  # for vertical text stagger
        for _, row in windows.iterrows():
            band = row["filter"]
            ln = row["line"]
            z0, z1 = row["z_min"], row["z_max"]
            color = _FILTER_COLORS.get(band, "gray")
            # Shade entire Δmag axis at this redshift window
            ax_main.axvspan(
                z0, z1, alpha=0.15, color=color, linewidth=0
            )
            ax_main.axvline(z0, color=color, lw=0.6, alpha=0.5, ls="--")
            ax_main.axvline(z1, color=color, lw=0.6, alpha=0.5, ls="--")

    ax_main.set_xlabel("Redshift $z$", fontsize=12)
    ax_main.set_ylabel(r"$\Delta m_{\rm cont}$ (mag)", fontsize=12)
    ax_main.set_xlim(0, min(z_max, redshifts.max()))
    ax_main.set_ylim(delta_mags.min(), delta_mags.max())
    ax_main.set_title(
        f"Detection efficiency (CLAS+, $\\chi^2_{{\\rm narrow}} > {chi2_threshold}$,\n"
        f"EW scale = {ew_scales[ew_scale_index]:.1f})",
        fontsize=10,
    )

    # Legend for filter colours
    patches = [
        mpatches.Patch(color=c, alpha=0.6, label=b)
        for b, c in _FILTER_COLORS.items()
    ]
    ax_main.legend(
        handles=patches,
        title="Narrow band",
        fontsize=7,
        title_fontsize=7,
        loc="upper left",
        ncol=2,
        framealpha=0.8,
    )

    # ── Side panel: efficiency vs Δmag at fixed redshifts ─────────────────
    z_sample = np.percentile(redshifts, [20, 40, 60, 80])
    cmap_side = cm.get_cmap("plasma", len(z_sample))
    for k, zs in enumerate(z_sample):
        iz = int(np.argmin(np.abs(redshifts - zs)))
        ax_side.plot(
            result_grid[iz, :, ew_scale_index],
            delta_mags,
            color=cmap_side(k),
            lw=1.5,
            label=f"$z={redshifts[iz]:.2f}$",
        )

    ax_side.axvline(0.5, color="gray", ls="--", lw=0.8)
    ax_side.set_xlabel(r"$P(\mathrm{det})$", fontsize=10)
    ax_side.set_xlim(0, 1)
    ax_side.set_ylim(delta_mags.min(), delta_mags.max())
    ax_side.set_yticklabels([])
    ax_side.legend(fontsize=7, loc="lower right")
    ax_side.set_title("Slices", fontsize=9)

    fig.suptitle(
        "S-PLUS CLAGN detectability: continuum + BLR variability",
        fontsize=12,
        y=1.01,
    )
    return fig


# ── Figure 3: completeness slices ─────────────────────────────────────────────

def plot_completeness_slices(
    result_grid: np.ndarray,
    redshifts: np.ndarray,
    delta_mags: np.ndarray,
    ew_scales: np.ndarray,
    figsize: tuple = (14, 5),
) -> plt.Figure:
    """
    Three panels showing P(detected) sliced along each axis.
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize, sharey=False)

    # Panel 1: P(det) vs z for several Δmag, marginalised over EW
    ax = axes[0]
    eff_z_dm = result_grid.mean(axis=2)   # average over ew_scale
    dm_idx = np.round(np.linspace(0, len(delta_mags) - 1, 5)).astype(int)
    cmap_ = cm.get_cmap("viridis", len(dm_idx))
    for k, id_ in enumerate(dm_idx):
        ax.plot(
            redshifts,
            eff_z_dm[:, id_],
            color=cmap_(k),
            lw=1.5,
            label=f"$\\Delta m={delta_mags[id_]:.2f}$",
        )
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"$P(\mathrm{detected})$")
    ax.set_title("vs. redshift (EW-averaged)")
    ax.legend(fontsize=7)
    ax.set_ylim(0, 1)

    # Panel 2: P(det) vs Δmag for several z, marginalised over EW
    ax = axes[1]
    eff_dm = result_grid.mean(axis=2)   # (Nz, Nd)
    z_idx = np.round(np.linspace(0, len(redshifts) - 1, 5)).astype(int)
    cmap_ = cm.get_cmap("plasma", len(z_idx))
    for k, iz in enumerate(z_idx):
        ax.plot(
            delta_mags,
            eff_dm[iz, :],
            color=cmap_(k),
            lw=1.5,
            label=f"$z={redshifts[iz]:.2f}$",
        )
    ax.set_xlabel(r"$\Delta m_{\rm cont}$ (mag)")
    ax.set_title("vs. amplitude (EW-averaged)")
    ax.legend(fontsize=7)
    ax.set_ylim(0, 1)

    # Panel 3: P(det) vs EW scale for several z, marginalised over Δmag
    ax = axes[2]
    eff_ew = result_grid.mean(axis=1)   # (Nz, New)
    cmap_ = cm.get_cmap("cool", len(z_idx))
    for k, iz in enumerate(z_idx):
        ax.plot(
            ew_scales,
            eff_ew[iz, :],
            color=cmap_(k),
            lw=1.5,
            label=f"$z={redshifts[iz]:.2f}$",
        )
    ax.set_xlabel("EW scale factor")
    ax.set_title("vs. EW change ($\\Delta m$-averaged)")
    ax.legend(fontsize=7)
    ax.set_ylim(0, 1)

    fig.tight_layout()
    return fig


# ── Figure 4: noiseless chi² profile across redshift ──────────────────────────

def plot_chi2_noiseless_profile(
    redshifts: np.ndarray,
    chi2_narrow_arr: np.ndarray,
    chi2_broad_arr: np.ndarray,
    windows: pd.DataFrame | None = None,
    chi2_threshold: float = 15.0,
    figsize: tuple = (12, 4),
) -> plt.Figure:
    """
    Show how chi²_red_narrow and chi²_red_broad vary with redshift for a fixed
    injection, with filter-line windows shaded behind the curves.

    Parameters
    ----------
    redshifts        : (Nz,)
    chi2_narrow_arr  : (Nz,)
    chi2_broad_arr   : (Nz,)
    windows          : from filter_line_windows()
    chi2_threshold   : detection threshold
    """
    if windows is None:
        windows = filter_line_windows()

    fig, ax = plt.subplots(figsize=figsize)

    # Shade filter windows
    for _, row in windows.iterrows():
        color = _FILTER_COLORS.get(row["filter"], "gray")
        ax.axvspan(row["z_min"], row["z_max"], alpha=0.12, color=color)

    ax.plot(redshifts, chi2_narrow_arr, "b-", lw=2, label=r"$\chi^2_{\rm red,\,narrow}$")
    ax.plot(redshifts, chi2_broad_arr, "r--", lw=1.5, label=r"$\chi^2_{\rm red,\,broad}$")
    ax.axhline(chi2_threshold, color="k", ls=":", lw=1, label=f"threshold = {chi2_threshold}")

    ax.set_xlabel("Redshift $z$", fontsize=12)
    ax.set_ylabel(r"$\chi^2_{\rm red}$", fontsize=12)
    ax.set_yscale("log")
    ax.legend(fontsize=10)
    ax.set_title(
        r"Noiseless $\chi^2$ profile vs. redshift for a fixed injection "
        r"($\Delta m_{\rm cont}$, EW scale)",
        fontsize=10,
    )

    # Add filter–line legend
    patches = [
        mpatches.Patch(color=c, alpha=0.5, label=b)
        for b, c in _FILTER_COLORS.items()
    ]
    ax.legend(
        handles=[
            plt.Line2D([0], [0], color="b", lw=2, label=r"$\chi^2_{\rm narrow}$"),
            plt.Line2D([0], [0], color="r", lw=1.5, ls="--", label=r"$\chi^2_{\rm broad}$"),
            plt.Line2D([0], [0], color="k", lw=1, ls=":", label=f"thr={chi2_threshold}"),
        ]
        + patches,
        fontsize=7,
        ncol=2,
        loc="upper right",
    )

    fig.tight_layout()
    return fig


# ── Redshift-binned state fractions from CLAS output ──────────────────────────

def load_observed_state_fractions(
    clas_csv: str | Path,
    z_bins: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Load the CLAS.csv output and compute per-bin state fractions.

    Parameters
    ----------
    clas_csv : path to CLAS.csv
    z_bins   : bin edges; default 10 equal-count bins

    Returns
    -------
    pd.DataFrame with columns: z_bin, z_lo, z_hi, turn_on, turn_off,
        intermediate, n_objects.
    """
    df = pd.read_csv(clas_csv)
    # De-duplicate: one row per unique (ra, dec, state)
    df = df.drop_duplicates(subset=["ra", "dec", "state_consolidated"])

    if z_bins is None:
        # 10 equal-count bins
        z_bins = np.percentile(df["redshift"], np.linspace(0, 100, 11))

    df["z_bin"] = pd.cut(df["redshift"], bins=z_bins, include_lowest=True)
    grp = df.groupby(["z_bin", "state_consolidated"]).size().unstack(fill_value=0)

    fracs = grp.div(grp.sum(axis=1), axis=0).rename(
        columns={
            "turn_on": "turn_on_frac",
            "turn_off": "turn_off_frac",
            "intermediate": "intermediate_frac",
        }
    )
    fracs["n_objects"] = grp.sum(axis=1)
    fracs = fracs.reset_index()
    fracs["z_lo"] = np.array([float(x.left)  for x in fracs["z_bin"]], dtype=float)
    fracs["z_hi"] = np.array([float(x.right) for x in fracs["z_bin"]], dtype=float)
    fracs["z_mid"] = 0.5 * (fracs["z_lo"] + fracs["z_hi"])
    return fracs
