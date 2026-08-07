"""
Injection/recovery simulator for CLAGN in S-PLUS photometry.

The simulator:
  1. Builds a "quiescent" quasar SED (represents the S-PLUS photometric epoch).
  2. Injects a turn-on (or turn-off) event to create a "changed" SED
     (represents the spectroscopic epoch).
  3. Convolves both SEDs through the 12 S-PLUS filter curves.
  4. Adds realistic photometric noise to the S-PLUS (observed) magnitudes and
     estimates spectroscopic convolution uncertainties.
  5. Computes chi²_red_narrow and chi²_red_broad exactly as in the real pipeline.
  6. Classifies the event as "detected" if chi²_red_narrow > threshold.

Key function
------------
simulate_single(...)   : One injection/recovery trial.
simulate_grid(...)     : Vectorised grid over (z, Δmag, ΔEW, σ_phot).
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
from typing import Sequence

from src.selection_effects.sed_model import QuasarSED, TemplateQuasarSED, BROAD_LINES

__all__ = [
    "SPLUS_FILTER_CONFIG",
    "NARROW_BANDS",
    "BROAD_BANDS",
    "load_splus_filters",
    "convolve_sed_filter",
    "simulate_single",
    "simulate_grid",
]

# ── S-PLUS filter configuration ───────────────────────────────────────────────

SPLUS_FILTER_CONFIG: dict[str, str] = {
    "u":     "uJAVA.csv",
    "J0378": "J0378.csv",
    "J0395": "J0395.csv",
    "J0410": "J0410.csv",
    "J0430": "J0430.csv",
    "g":     "gSDSS.csv",
    "J0515": "J0515.csv",
    "r":     "rSDSS.csv",
    "J0660": "J0660.csv",
    "i":     "iSDSS.csv",
    "J0861": "J0861.csv",
    "z":     "zSDSS.csv",
}

NARROW_BANDS: frozenset[str] = frozenset(
    ["J0378", "J0395", "J0410", "J0430", "J0515", "J0660", "J0861"]
)
BROAD_BANDS: frozenset[str] = frozenset(["u", "g", "r", "i", "z"])

# ── Default chi²-detection thresholds ─────────────────────────────────────────

CHI2_THRESHOLD_NARROW: float = 15.0  # CLAS+ criterion

# ── Filter loading ─────────────────────────────────────────────────────────────

def load_splus_filters(
    filters_dir: str | Path | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Load all 12 S-PLUS filter transmission curves.

    Returns
    -------
    filters : dict  {band_name: (wavelength_Å, transmission)}
    """
    import pandas as pd

    if filters_dir is None:
        # Walk up to find the repo root
        here = Path(__file__).resolve()
        for p in [here, *here.parents]:
            candidate = p / "data" / "filters"
            if candidate.exists():
                filters_dir = candidate
                break
        if filters_dir is None:
            raise FileNotFoundError("Cannot locate data/filters directory.")

    filters_dir = Path(filters_dir)
    filters: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for band, fname in SPLUS_FILTER_CONFIG.items():
        fpath = filters_dir / fname
        df = pd.read_csv(fpath)
        df.columns = [c.strip().lower() for c in df.columns]
        df = df.rename(columns={"transmittance": "transmission"})
        wave = df["wavelength"].values.astype(float)
        trans = df["transmission"].values.astype(float)
        # Convert nm → Å if needed
        if wave.max() < 2000:
            wave = wave * 10.0
        filters[band] = (wave, trans)

    return filters


# ── SED convolution through a single filter ───────────────────────────────────

def convolve_sed_filter(
    wave_sed: np.ndarray,
    flux_sed: np.ndarray,
    filt_wave: np.ndarray,
    filt_trans: np.ndarray,
) -> float:
    """
    Compute the mean flux-weighted transmission (synthetic photometry) for
    one filter.

    Returns the band-averaged flux:
        F_band = ∫ F_λ T(λ) dλ / ∫ T(λ) dλ

    Parameters
    ----------
    wave_sed    : (N,) Observer-frame wavelengths (Å).
    flux_sed    : (N,) F_λ values.
    filt_wave   : (M,) Filter wavelengths (Å).
    filt_trans  : (M,) Filter transmission (0–1).

    Returns
    -------
    float  (NaN if the filter has no overlap with the SED)
    """
    # Interpolate transmission onto SED grid
    T = np.interp(wave_sed, filt_wave, filt_trans, left=0.0, right=0.0)
    dl = np.gradient(wave_sed)
    w = T * dl

    valid = np.isfinite(flux_sed) & np.isfinite(w) & (w > 0)
    if not np.any(valid):
        return np.nan

    denom = np.sum(w[valid])
    if denom <= 0:
        return np.nan

    return float(np.sum(w[valid] * flux_sed[valid]) / denom)


# ── Single injection/recovery trial ──────────────────────────────────────────

def simulate_single(
    redshift: float,
    sed_quiescent: QuasarSED,
    sed_changed: QuasarSED,
    filters: dict[str, tuple[np.ndarray, np.ndarray]],
    sigma_phot: float = 0.05,
    sigma_spec_frac: float = 0.05,
    rng: np.random.Generator | None = None,
    n_realizations: int = 200,
    chi2_threshold: float = CHI2_THRESHOLD_NARROW,
    wave_obs: np.ndarray | None = None,
) -> dict:
    """
    Inject one CLAGN event and attempt recovery with the CLAS+ criterion.

    The "S-PLUS photometric epoch" is the quiescent SED convolved through
    each filter, then perturbed by Gaussian noise with amplitude ``sigma_phot``
    (in units of the band flux).

    The "spectroscopic epoch" is the changed SED convolved through each filter,
    then perturbed by fractional uncertainty ``sigma_spec_frac`` (mimicking the
    propagated uncertainty from spectral convolution).

    Detection criterion: chi²_red_narrow > chi2_threshold.

    Parameters
    ----------
    redshift : float
    sed_quiescent : QuasarSED   State at photometric epoch (S-PLUS).
    sed_changed   : QuasarSED   State at spectroscopic epoch.
    filters : dict  Output of ``load_splus_filters()``.
    sigma_phot : float
        Fractional uncertainty on the S-PLUS observed photometry (per band).
        Typical values: 0.02 (bright) – 0.30 (faint).
    sigma_spec_frac : float
        Fractional uncertainty on the convolved spectral photometry.
        Corresponds to spectrophotometric calibration + filter-calib errors.
    rng : np.random.Generator or None
    n_realizations : int
        Number of Monte Carlo noise realisations.
    chi2_threshold : float
        Threshold for chi²_red_narrow detection.
    wave_obs : (N,) array or None
        Observer-frame wavelength grid for SED evaluation.  Defaults to
        3500–9500 Å at 1 Å spacing.

    Returns
    -------
    dict with keys:
        redshift, sigma_phot, sigma_spec_frac, n_realizations,
        chi2_narrow_noiseless,   # noiseless chi²_red_narrow
        chi2_broad_noiseless,
        detection_fraction,      # P(detected) = fraction of realisations with chi² > thr
        delta_chi2_narrow,       # noiseless chi²_narrow per band
        filter_chi2              # {band: chi2_contribution} (noiseless)
    """
    if rng is None:
        rng = np.random.default_rng()

    if wave_obs is None:
        wave_obs = np.arange(3000.0, 10001.0, 1.0)

    z = float(redshift)
    flux_q = sed_quiescent.flux_observed(wave_obs, z)   # quiescent (phot epoch)
    flux_c = sed_changed.flux_observed(wave_obs, z)     # changed   (spec epoch)

    # ── Noiseless band fluxes ──────────────────────────────────────────────
    F_phot: dict[str, float] = {}
    F_spec: dict[str, float] = {}

    for band, (fw, ft) in filters.items():
        F_phot[band] = convolve_sed_filter(wave_obs, flux_q, fw, ft)
        F_spec[band] = convolve_sed_filter(wave_obs, flux_c, fw, ft)

    # ── Noiseless chi² ─────────────────────────────────────────────────────
    def _chi2_noiseless(sigma_p: float, sigma_s: float) -> tuple[float, float, dict]:
        chi2_n = 0.0
        dof_n = 0
        chi2_b = 0.0
        dof_b = 0
        per_band: dict[str, float] = {}

        for band in filters:
            fp = F_phot[band]
            fs = F_spec[band]
            if not (np.isfinite(fp) and np.isfinite(fs)):
                continue
            ep = sigma_p * np.abs(fp)
            es = sigma_s * np.abs(fs)
            var = ep**2 + es**2
            if var <= 0:
                continue
            term = (fs - fp) ** 2 / var
            per_band[band] = float(term)
            if band in NARROW_BANDS:
                chi2_n += term
                dof_n += 1
            elif band in BROAD_BANDS:
                chi2_b += term
                dof_b += 1

        return (
            chi2_n / dof_n if dof_n > 0 else np.nan,
            chi2_b / dof_b if dof_b > 0 else np.nan,
            per_band,
        )

    chi2_noiseless_narrow, chi2_noiseless_broad, per_band = _chi2_noiseless(
        sigma_phot, sigma_spec_frac
    )

    # ── Monte-Carlo detection fraction ────────────────────────────────────
    detected = 0
    for _ in range(n_realizations):
        chi2_n = 0.0
        dof_n = 0
        for band in NARROW_BANDS:
            fp_true = F_phot.get(band, np.nan)
            fs_true = F_spec.get(band, np.nan)
            if not (np.isfinite(fp_true) and np.isfinite(fs_true)):
                continue
            ep = sigma_phot * np.abs(fp_true)
            es = sigma_spec_frac * np.abs(fs_true)
            if ep <= 0 or es <= 0:
                continue

            # Add noise
            fp_obs = fp_true + rng.normal(0.0, ep)
            fs_obs = fs_true + rng.normal(0.0, es)

            var_tot = ep**2 + es**2
            chi2_n += (fs_obs - fp_obs) ** 2 / var_tot
            dof_n += 1

        if dof_n > 0 and (chi2_n / dof_n) > chi2_threshold:
            detected += 1

    return {
        "redshift": z,
        "sigma_phot": sigma_phot,
        "sigma_spec_frac": sigma_spec_frac,
        "n_realizations": n_realizations,
        "chi2_narrow_noiseless": float(chi2_noiseless_narrow),
        "chi2_broad_noiseless": float(chi2_noiseless_broad),
        "detection_fraction": (detected / n_realizations) if n_realizations > 0 else np.nan,
        "filter_chi2": per_band,
    }


# ── Vectorised grid simulation ────────────────────────────────────────────────

def simulate_grid(
    redshifts: Sequence[float],
    delta_mags: Sequence[float],
    ew_scales: Sequence[float],
    filters: dict[str, tuple[np.ndarray, np.ndarray]],
    sigma_phot: float | Sequence[float] = 0.05,
    sigma_spec_frac: float = 0.05,
    n_realizations: int = 200,
    chi2_threshold: float = CHI2_THRESHOLD_NARROW,
    host_fraction: float = 0.0,
    line_names: Sequence[str] | None = None,
    seed: int = 42,
    verbose: bool = True,
    use_template: bool = True,
) -> "np.ndarray":
    """
    Compute the detection fraction P(detected) on a grid.

    Each simulation varies the *continuum* amplitude (delta_mag) AND the
    emission-line EW for all lines together (ew_scale).  Setting
    ew_scale = 1 + ΔEW/EW yields a fractional EW increase.

    Parameters
    ----------
    redshifts    : (Nz,)    Redshift grid.
    delta_mags   : (Nd,)    Continuum amplitude change in magnitudes.
    ew_scales    : (New,)   EW scale factor (1 = no change, 2 = doubled EW).
    filters      : dict     From ``load_splus_filters()``.
    sigma_phot   : float or (Nz,) array
        Photometric fractional uncertainty.  If array, must match len(redshifts).
    sigma_spec_frac : float
    n_realizations : int
    chi2_threshold : float
    host_fraction  : float
    line_names    : list or None
        Subset of BROAD_LINES to include.  None = all five lines.
    seed : int

    Returns
    -------
    result : np.ndarray  shape (Nz, Nd, New)
        Detection fraction P(detected | z, delta_mag, ew_scale).
    """
    import itertools

    rng = np.random.default_rng(seed)

    redshifts = np.asarray(redshifts, dtype=float)
    delta_mags = np.asarray(delta_mags, dtype=float)
    ew_scales = np.asarray(ew_scales, dtype=float)

    Nz, Nd, New = len(redshifts), len(delta_mags), len(ew_scales)
    result = np.zeros((Nz, Nd, New), dtype=float)

    # Sigma_phot may vary with redshift (brighter = lower error)
    if np.isscalar(sigma_phot):
        sigma_phot_arr = np.full(Nz, sigma_phot)
    else:
        sigma_phot_arr = np.asarray(sigma_phot, dtype=float)
        assert len(sigma_phot_arr) == Nz

    # Filter lines if requested
    if line_names is None:
        lines_to_use = BROAD_LINES
    else:
        lines_to_use = {k: BROAD_LINES[k] for k in line_names if k in BROAD_LINES}

    wave_obs = np.arange(3000.0, 10001.0, 2.0)   # 2 Å steps for speed

    total = Nz * Nd * New
    done = 0

    if use_template:
        sed_q_base: QuasarSED | TemplateQuasarSED = TemplateQuasarSED()
    else:
        sed_q_base = QuasarSED(lines=lines_to_use, host_fraction=host_fraction)

    for iz, z in enumerate(redshifts):
        sp = float(sigma_phot_arr[iz])
        sed_q = sed_q_base

        for id_, dm in enumerate(delta_mags):
            for iew, ew_sc in enumerate(ew_scales):
                ew_map = {name: ew_sc for name in lines_to_use}
                sed_c = sed_q.perturbed(delta_cont=dm, line_ew_scales=ew_map)

                res = simulate_single(
                    redshift=z,
                    sed_quiescent=sed_q,
                    sed_changed=sed_c,
                    filters=filters,
                    sigma_phot=sp,
                    sigma_spec_frac=sigma_spec_frac,
                    rng=rng,
                    n_realizations=n_realizations,
                    chi2_threshold=chi2_threshold,
                    wave_obs=wave_obs,
                )
                result[iz, id_, iew] = res["detection_fraction"]
                done += 1

        if verbose and (iz + 1) % max(1, Nz // 10) == 0:
            print(
                f"  simulate_grid: {done}/{total} trials done "
                f"(z={z:.2f}, {100*done/total:.0f}%)"
            )

    return result
