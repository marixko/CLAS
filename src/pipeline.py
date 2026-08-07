import os
import tempfile
import getpass
import ast

import numpy as np
import pandas as pd
from astropy.time import Time
from matplotlib import pyplot as plt

from src.convolve_spectra_splus import (
    SPLUS_FILTERS,
    convolve_spectrum_with_filter,
    extract_observed_splus_sed,
    load_filter_transmission,
)
from src.utils.query import query_desi_spectrum_by_coords

from src.utils.sigma_clipping import smooth_with_sigma_clip

# Default systematic uncertainty parameters for convolved photometry
# These handle the fact that spectral errors alone underestimate true uncertainties
CONVOLUTION_ERROR_CONFIG = {
    'sdss_inflate': 1.2,           # SDSS/BOSS diagonal covariance inflation
    'filt_calib_unc': 0.03,        # Filter transmission calibration (3%)
    'specphot_calib_unc': 0.05,    # Spectrophotometric calibration (5%)
    'min_frac_error': 0.05,        # Minimum error floor (5% of flux)
}


def synthetic_flux_and_error(
    wave,
    flux,
    ivar,
    filt_wave,
    filt_trans,
    R=None,
    sdss_inflate=1.2,
    filt_calib_unc=0.03,
    specphot_calib_unc=0.05,
    min_frac_error=0.05,
):
    """
    Compute synthetic photometry and propagated error for one band.

    Parameters
    ----------
    wave : (N,) array
        Wavelength grid of spectrum [Angstrom]
    flux : (N,) array
        Flux density f_lambda
    ivar : (N,) array
        Inverse variance per pixel
    filt_wave : (M,) array
        Wavelength grid of filter curve
    filt_trans : (M,) array
        Transmission curve (0-1)
    R : (N, N) array or None
        DESI resolution matrix. If None, SDSS-style diagonal noise assumed.
    sdss_inflate : float
        Optional error inflation factor for SDSS covariance neglect.
    filt_calib_unc : float
        Filter transmission calibration uncertainty (fractional, default 3%)
    specphot_calib_unc : float
        Spectrophotometric calibration uncertainty (fractional, default 5%)
    min_frac_error : float
        Minimum fractional error floor (default 5%)

    Returns
    -------
    F_band : float
        Synthetic band flux
    sigma_band : float
        Uncertainty including covariance (DESI) or inflated diagonal (SDSS),
        plus systematic uncertainties added in quadrature
    """

    # Interpolate filter onto spectral grid
    T = np.interp(wave, filt_wave, filt_trans, left=0.0, right=0.0)

    # Wavelength bin widths
    dl = np.gradient(wave)

    # Weights for band integration
    w = T * dl

    # Keep only pixels that can contribute safely to both flux and variance.
    valid = (
        np.isfinite(w)
        & np.isfinite(flux)
        & np.isfinite(ivar)
        & (ivar > 0)
        & (w > 0)
    )
    if not np.any(valid):
        return np.nan, np.nan

    w_eff = np.where(valid, w, 0.0)
    denom = np.sum(w_eff)
    if denom <= 0:
        return np.nan, np.nan
    w_norm = w_eff / denom

    # Synthetic flux
    F_band = np.sum(w_norm * flux)

    # Variance
    var_pix = np.zeros_like(ivar, dtype=float)
    var_pix[valid] = 1.0 / ivar[valid]

    if R is not None:
        # DESI: include covariance via resolution matrix
        wt = R.T @ w_norm
        var_band = np.sum((wt ** 2) * var_pix)
    else:
        # SDSS: diagonal approximation
        var_band = np.sum((w_norm ** 2) * var_pix)
        var_band *= sdss_inflate ** 2

    # Add systematic uncertainties in quadrature
    if not np.isfinite(var_band) or var_band < 0:
        return np.nan, np.nan

    sigma_stat = np.sqrt(var_band)
    sigma_filt = filt_calib_unc * np.abs(F_band)
    sigma_specphot = specphot_calib_unc * np.abs(F_band)
    sigma_floor = min_frac_error * np.abs(F_band)
    
    # Total uncertainty: sqrt(sigma_stat^2 + sigma_filt^2 + sigma_specphot^2)
    # with a minimum floor
    sigma_sys = np.sqrt(sigma_filt**2 + sigma_specphot**2)
    sigma_total = np.sqrt(sigma_stat**2 + sigma_sys**2)
    sigma_total = np.maximum(sigma_total, sigma_floor)

    return F_band, sigma_total


def compare_to_splus(
    wave,
    flux,
    ivar,
    splus_filters,
    splus_fluxes,
    splus_errors,
    R=None,
    sdss_inflate=1.2,
    filt_calib_unc=0.03,
    specphot_calib_unc=0.05,
    min_frac_error=0.05,
 ):
    """
    Compare synthetic photometry to S-PLUS measurements.

    splus_filters: dict
        {band_name: (filt_wave, filt_trans)}
    splus_fluxes: dict
        {band_name: observed_flux}
    splus_errors: dict
        {band_name: observed_error}
    """

    results = {}

    chi2 = 0.0
    dof = 0

    for band, (fw, ft) in splus_filters.items():
        F_spec, err_spec = synthetic_flux_and_error(
            wave,
            flux,
            ivar,
            fw,
            ft,
            R=R,
            sdss_inflate=sdss_inflate,
            filt_calib_unc=filt_calib_unc,
            specphot_calib_unc=specphot_calib_unc,
            min_frac_error=min_frac_error,
        )

        F_obs = splus_fluxes[band]
        err_obs = splus_errors[band]

        var_tot = err_spec ** 2 + err_obs ** 2
        if not np.isfinite(var_tot) or var_tot <= 0:
            chi2_band = np.nan
        else:
            chi2_band = (F_spec - F_obs) ** 2 / var_tot

        results[band] = {
            "F_spec": F_spec,
            "err_spec": err_spec,
            "F_obs": F_obs,
            "err_obs": err_obs,
            "chi2": chi2_band,
        }

        if np.isfinite(chi2_band):
            chi2 += chi2_band
            dof += 1

    return results, chi2, dof


def _match_dataset(record, dataset_name):
    dataset_lower = str(dataset_name).strip().lower()
    allowed_datasets = {"boss-dr17", "sdss-dr17", "desi-dr1"}
    if dataset_lower not in allowed_datasets:
        return False

    survey = str(record.get("survey", "")).lower()
    dataset_group = str(record.get("datasetgroup", "")).lower()
    data_release = str(record.get("data_release", "")).lower()
    dataset_key = dataset_lower.split("-")[0]
    dataset_release = dataset_lower.split("-")[-1]

    if dataset_key not in {"sdss", "boss", "desi"}:
        return False

    survey_match = dataset_key in survey
    group_match = dataset_key in dataset_group
    if dataset_key == "boss":
        boss_survey_match = ("boss" in survey) or ("sdss" in survey)
        if not (group_match or boss_survey_match):
            return False
    elif dataset_key == "sdss":
        if not (survey_match or group_match):
            return False
    else:
        if not (survey_match or group_match):
            return False

    expected_full_release = dataset_lower
    if "-" in data_release:
        return (
            data_release == expected_full_release
            or data_release.endswith(f"-{dataset_release}")
        )
    return data_release == dataset_release


def find_sparcl_spectrum_by_coords(
    client,
    ra,
    dec,
    dataset_name,
    radius=1.0,
    limit=200,
):
    delta = radius / 3600.0
    dataset_lower = str(dataset_name).strip().lower()
    allowed_datasets = {"boss-dr17", "sdss-dr17", "desi-dr1"}
    if dataset_lower not in allowed_datasets:
        raise ValueError(
            "dataset_name must be one of: BOSS-DR17, SDSS-DR17, DESI-DR1"
        )

    constraints = {
        "ra": [ra - delta, ra + delta],
        "dec": [dec - delta, dec + delta],
    }

    outfields = [
        "sparcl_id",
        "ra",
        "dec",
        "survey",
        "datasetgroup",
        "data_release",
        "specid",
    ]
    found = client.find(outfields=outfields, constraints=constraints, limit=limit)
    if not found or not getattr(found, "records", None):
        return None

    records = [rec for rec in found.records if _match_dataset(rec, dataset_name)]
    if not records:
        print(f"  No {dataset_name} match after filtering; showing up to 5 SPARCL candidates:")
        for rec in found.records[:5]:
            print(
                "    "
                f"survey={rec.get('survey', '')}, "
                f"datasetgroup={rec.get('datasetgroup', '')}, "
                f"data_release={rec.get('data_release', '')}, "
                f"specid={rec.get('specid', '')}, "
                f"sparcl_id={rec.get('sparcl_id', '')}"
            )
        return None

    dec0 = np.deg2rad(dec)
    cos_dec = np.cos(dec0)
    best = None
    best_dist = None
    for rec in records:
        if "ra" not in rec or "dec" not in rec:
            continue
        dra = (rec["ra"] - ra) * cos_dec
        ddec = rec["dec"] - dec
        dist_arcsec = np.sqrt(dra * dra + ddec * ddec) * 3600.0
        if dist_arcsec <= radius and (best_dist is None or dist_arcsec < best_dist):
            best = rec
            best_dist = dist_arcsec

    if best is None:
        return None

    return {
        "sparcl_id": best.get("sparcl_id"),
        "specid": best.get("specid"),
        "ra": best.get("ra"),
        "dec": best.get("dec"),
        "dist_arcsec": best_dist,
    }


def retrieve_and_plot_spectra(
    df_subset,
    client,
    list_field_base=None,
    figsize=(18, 8),
    temp_dir=None,
    figure_dir=None,
    save_figures=True,
    show=False,
    splus_filters=None,
    compare_splus=True,
    sdss_inflate=None,
    filt_calib_unc=None,
    specphot_calib_unc=None,
    min_frac_error=None,
    sparcl_email=None,
    sparcl_password=None,
    login_if_needed=True,
    prompt_for_login=False,
    store_spectra_arrays=False,
    max_splus_flux_error=30,
    splus_aperture='psf',
    verbose=True,
    sparcl_find_limit=200,
 ):
    """
    For each row in dataframe, query and retrieve spectra from SDSS/DESI, apply mask,
    convolve through S-PLUS filters, and plot.

    Parameters:
    -----------
    df_subset : pd.DataFrame
        DataFrame with 'ra' and 'dec' columns (from S-PLUS cross-matched sample)
    client : SparclClient
        SPARCL client instance
    list_field_base : list, optional
        Base fields to retrieve. Default: ['flux', 'ivar', 'wavelength', 'wave_sigma', 'model', 'mask']
    figsize : tuple
        Figure size for plots
    temp_dir : str, optional
        Folder for cached spectra. Defaults to a shared temp cache directory.
    figure_dir : str, optional
        Output folder for saved figures.
    save_figures : bool
        Save figures to disk to avoid keeping many open figures.
    show : bool
        Show figures interactively (not recommended for large loops).
    splus_filters : dict, optional
        Preloaded filter transmission curves.
    compare_splus : bool
        Compute synthetic photometry and compare to S-PLUS fluxes.
    sdss_inflate : float, optional
        Error inflation factor for SDSS-style diagonal covariance.
        If None, uses CONVOLUTION_ERROR_CONFIG['sdss_inflate'].
    filt_calib_unc : float, optional
        Filter transmission calibration uncertainty (fractional).
        If None, uses CONVOLUTION_ERROR_CONFIG['filt_calib_unc'].
    specphot_calib_unc : float, optional
        Spectrophotometric calibration uncertainty (fractional).
        If None, uses CONVOLUTION_ERROR_CONFIG['specphot_calib_unc'].
    min_frac_error : float, optional
        Minimum fractional error floor for convolved photometry.
        If None, uses CONVOLUTION_ERROR_CONFIG['min_frac_error'].
    sparcl_email : str, optional
        SPARCL login email. If None, uses SPARCL_EMAIL env var if set.
    sparcl_password : str, optional
        SPARCL password. If None, uses SPARCL_PASSWORD env var if set.
    login_if_needed : bool
        Attempt SPARCL login when credentials are available.
    prompt_for_login : bool
        Prompt for SPARCL credentials if none are provided.
    store_spectra_arrays : bool
        If True, store full spectral arrays (wavelength/flux/mask/ivar) in the
        returned results. Set to False to significantly reduce RAM usage.
    max_splus_flux_error : float or None
        If provided, S-PLUS observed points with error above this threshold
        (in flux units after conversion) are masked out.
    splus_aperture : str
        Aperture used to read S-PLUS photometry columns, e.g. 'pstotal' or 'psf'.
    verbose : bool
        If True, print progress logs. Set False to reduce notebook/script output.
    sparcl_find_limit : int
        Maximum number of candidates returned by SPARCL find() per object/dataset.

    Returns:
    --------
    list : Results with retrieved spectra, convolved photometry, and metadata
    """
    if isinstance(df_subset, pd.Series):
        df_subset = df_subset.to_frame().T
    elif not isinstance(df_subset, pd.DataFrame):
        raise TypeError("df_subset must be a pandas DataFrame or Series")

    # Apply default error configuration if not specified
    if sdss_inflate is None:
        sdss_inflate = CONVOLUTION_ERROR_CONFIG['sdss_inflate']
    if filt_calib_unc is None:
        filt_calib_unc = CONVOLUTION_ERROR_CONFIG['filt_calib_unc']
    if specphot_calib_unc is None:
        specphot_calib_unc = CONVOLUTION_ERROR_CONFIG['specphot_calib_unc']
    if min_frac_error is None:
        min_frac_error = CONVOLUTION_ERROR_CONFIG['min_frac_error']

    if login_if_needed:
        email = sparcl_email or os.environ.get("SPARCL_EMAIL")
        password = sparcl_password or os.environ.get("SPARCL_PASSWORD")
        if not email and prompt_for_login:
            email = input("SPARCL email: ").strip()
            if email:
                password = getpass.getpass("SPARCL password: ")

        if email:
            try:
                client.login(email, password)
            except Exception as exc:
                print(f"  Warning: SPARCL login failed: {exc}")
        else:
            auth_info = getattr(client, "authorized", {}) or {}
            if isinstance(auth_info, dict) and auth_info.get("Loggedin_As") == "Anonymous":
                print("  Warning: SPARCL client is anonymous; SDSS-DR17 access may be denied.")

    if list_field_base is None:
        list_field_base = ['flux', 'ivar', 'wavelength', 'wave_sigma', 'model', 'mask']

    def vlog(*args, **kwargs):
        if verbose:
            print(*args, **kwargs)

    list_fields_boss = list_field_base + ['mjd']
    list_fields_desi = list_field_base + ['mean_mjd']
    list_fields_sdss = list_field_base + ['mjd']

    results_all = []
    if temp_dir is None:
        temp_dir = os.path.join(tempfile.gettempdir(), "spectra_cache")
    os.makedirs(temp_dir, exist_ok=True)
    vlog(f"Saving spectra to: {temp_dir}")

    if figure_dir is None:
        figure_dir = os.path.join("..", "results", "figures", "retrieve_Guo_2025")
    figure_dir = os.path.abspath(figure_dir)
    os.makedirs(figure_dir, exist_ok=True)
    vlog(f"Saving figures to: {figure_dir}")

    if splus_filters is None:
        splus_filters = {band: load_filter_transmission(band) for band in SPLUS_FILTERS.keys()}

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    central_path = os.path.join(project_root, "data", "filters", "central_wavelengths.csv")
    central_df = pd.read_csv(central_path)
    central_map = {
        str(row["filter"]).strip().lower(): row["central_wave"]
        for _, row in central_df.iterrows()
    }

    splus_field_obsdate_map = {}
    idr6_info_path = os.path.join(project_root, "data", "idr6_individuals_info.csv")
    if os.path.exists(idr6_info_path):
        try:
            idr6_info = pd.read_csv(idr6_info_path, usecols=["field", "obsdate"])
            idr6_info["field"] = idr6_info["field"].astype(str).str.strip()
            idr6_info["obsdate"] = pd.to_datetime(idr6_info["obsdate"], errors="coerce")
            idr6_info = idr6_info.dropna(subset=["field", "obsdate"])
            if not idr6_info.empty:
                earliest_dates = idr6_info.groupby("field")["obsdate"].min()
                for field_name, obs_date in earliest_dates.items():
                    if pd.isna(obs_date):
                        continue
                    splus_field_obsdate_map[str(field_name).strip().lower()] = obs_date.strftime("%Y-%m-%d")
        except Exception as exc:
            print(f"  Warning: Could not load S-PLUS observation dates: {exc}")

    def _normalize_field_label(value):
        if value is None or pd.isna(value):
            return None
        cleaned = str(value).strip()
        if not cleaned:
            return None
        if cleaned.startswith(("b'", 'b"')):
            try:
                parsed = ast.literal_eval(cleaned)
                if isinstance(parsed, bytes):
                    cleaned = parsed.decode("utf-8", errors="ignore")
                else:
                    cleaned = str(parsed)
            except Exception:
                pass
        return cleaned.strip().lower() if cleaned else None

    band_order = [band for band in SPLUS_FILTERS.keys() if band in splus_filters]
    central_wavelengths = np.array([
        central_map.get(band.lower(), np.nan) for band in band_order
    ])

    plt.rcParams["font.size"] = 22

    for idx, row in df_subset.iterrows():
        ra = row['ra_splus']
        dec = row['dec_splus']
        if isinstance(ra, pd.Series):
            ra = ra.iloc[0]
        if isinstance(dec, pd.Series):
            dec = dec.iloc[0]

        obj_key = f"ra{ra:.3f}_dec{dec:.3f}"
        vlog(f"\n{'='*80}")
        vlog(f"Object {idx}: RA={ra:.4f}, DEC={dec:.4f}")
        vlog(f"{'='*80}")

        fig = None
        ax = None
        colors = {'BOSS-DR17': 'blue', 'DESI-DR1': 'red', 'SDSS-DR17': 'green'}
        markers = {'BOSS-DR17': 'o', 'SDSS-DR17': 's', 'DESI-DR1': '^'}
        obs_dates = {}

        splus_field_value = None
        for field_col in ['splus_field', 'field', 'FIELD']:
            if field_col in row and pd.notna(row[field_col]):
                splus_field_value = row[field_col]
                break
        normalized_splus_field = _normalize_field_label(splus_field_value)
        if normalized_splus_field and normalized_splus_field in splus_field_obsdate_map:
            obs_dates['S-PLUS'] = splus_field_obsdate_map[normalized_splus_field]

        object_results = {
            'ra': ra,
            'dec': dec,
            'idx': idx,
            'redshift': np.nan,
            'spectra': {},
            'convolved_photometry': {},
            'convolved_photometry_errors': {},
            'splus_observed': {},
            'splus_comparison': {},
            'temp_dir': temp_dir,
        }

        redshift_keys = [
            'redshift',
            'z',
            'zspec',
            'specz',
            'z_sdss',
            'z_desi',
            'guo_z',
        ]
        for z_key in redshift_keys:
            if z_key in row and pd.notna(row[z_key]):
                try:
                    object_results['redshift'] = float(row[z_key])
                    break
                except Exception:
                    pass

        splus_fluxes = None
        splus_errors = None
        vlog("\nChecking for SPLUS photometry columns...")
        try:
            splus_fluxes, splus_errors = extract_observed_splus_sed(
                row,
                output='flambda',
                aperture=splus_aperture,
            )
        except Exception:
            pass

        def _normalize_splus_band(band):
            band = str(band).strip()
            band_lower = band.lower()
            if band_lower.startswith(('j', 'f')) and len(band_lower) > 1:
                return 'J' + band_lower[1:]
            return band_lower

        if splus_fluxes and splus_errors:
            splus_fluxes = {
                _normalize_splus_band(k): v for k, v in splus_fluxes.items()
            }
            splus_errors = {
                _normalize_splus_band(k): v for k, v in splus_errors.items()
            }

            if max_splus_flux_error is not None:
                filtered_fluxes = {}
                filtered_errors = {}
                threshold = float(max_splus_flux_error)
                for band_name, flux_value in splus_fluxes.items():
                    err_value = splus_errors.get(band_name, np.nan)
                    if np.isfinite(err_value) and err_value > threshold:
                        filtered_fluxes[band_name] = np.nan
                        filtered_errors[band_name] = np.nan
                    else:
                        filtered_fluxes[band_name] = flux_value
                        filtered_errors[band_name] = err_value
                splus_fluxes = filtered_fluxes
                splus_errors = filtered_errors

            object_results['splus_observed'] = {
                'flux': dict(splus_fluxes),
                'error': dict(splus_errors),
            }

        def _read_cached_obs_date(data):
            if 'obs_date' not in data.files:
                return None
            cached = data['obs_date']
            if hasattr(cached, 'item'):
                cached = cached.item()
            if isinstance(cached, bytes):
                cached = cached.decode()
            if cached == "":
                return None
            return cached

        def _ensure_plot_axes():
            nonlocal fig, ax
            if fig is None or ax is None:
                fig, ax = plt.subplots(1, 1, figsize=figsize)

        
        
        def _extract_spectrum_record(spec_response):
            if spec_response is None:
                return None
            if isinstance(spec_response, dict):
                if "wavelength" in spec_response:
                    return spec_response
                return None
            try:
                for item in spec_response:
                    if isinstance(item, dict) and "wavelength" in item:
                        return item
            except Exception:
                return None
            return None

        def process_spectrum(
            dataset_name,
            wavelength,
            flux,
            mask,
            ivar=None,
            obs_date=None,
            file_path=None,
            save=False,
            compare_splus=True
        ):
            _ensure_plot_axes()
            good_mask = mask == 0
            label = f"{dataset_name} ({np.sum(good_mask)}/{len(mask)} pixels)"
            obs_dates[dataset_name] = obs_date

            vlog(
                f"  {dataset_name}: wavelength={wavelength.min():.1f}-{wavelength.max():.1f} A, "
                f"good={np.sum(good_mask)}/{len(mask)}"
            )



            ax.plot(
                wavelength[good_mask],
                flux[good_mask],
                color=colors[dataset_name],
                linewidth=1.0,
                label=label,
                alpha=0.2,
            )

            spec_smoothed, sdss_outliers = smooth_with_sigma_clip(flux[good_mask])
            ax.plot(wavelength[good_mask],
                    spec_smoothed,
                    color=colors[dataset_name],
                    linewidth=1.0,
                    alpha=0.8)

            try:
                convolved = {}
                conv_errors = None
                if ivar is not None:
                    ivar_good = ivar[good_mask]
                    var_pix = np.full_like(ivar_good, np.nan, dtype=float)
                    ivar_pos = ivar_good > 0
                    var_pix[ivar_pos] = 1.0 / ivar_good[ivar_pos]
                    conv_errors = []
                
                vlog(f"    Convolving {len(band_order)} bands...")
                vlog(f"    Spectrum wavelength range: {wavelength[good_mask].min():.1f}-{wavelength[good_mask].max():.1f} Å")
                
                for filt_name in band_order:
                    flux_conv = convolve_spectrum_with_filter(
                        wavelength[good_mask],
                        flux[good_mask],
                        filt_name,
                    )
                    convolved[filt_name] = flux_conv
                    if not np.isfinite(flux_conv):
                        vlog(f"    WARNING: {filt_name} convolution returned NaN/inf")
                    if conv_errors is not None:
                        filt_wave, filt_trans = splus_filters[filt_name]
                        T = np.interp(wavelength[good_mask], filt_wave, filt_trans, left=0.0, right=0.0)
                        dl = np.gradient(wavelength[good_mask])
                        w = T * dl
                        valid_ivar = np.isfinite(var_pix)
                        valid_weight = (w > 0) & valid_ivar
                        denom = np.sum(w[valid_weight])
                        if denom > 0 and np.any(valid_weight):
                            w_norm = w[valid_weight] / denom
                            # Statistical uncertainty (with SDSS inflation)
                            var_band_stat = np.sum((w_norm ** 2) * var_pix[valid_weight]) * sdss_inflate**2
                            sigma_stat = np.sqrt(var_band_stat)
                            
                            # Systematic uncertainties
                            sigma_filt = filt_calib_unc * np.abs(flux_conv)
                            sigma_specphot = specphot_calib_unc * np.abs(flux_conv)
                            sigma_floor = min_frac_error * np.abs(flux_conv)
                            
                            # Total uncertainty
                            sigma_sys = np.sqrt(sigma_filt**2 + sigma_specphot**2)
                            sigma_total = np.sqrt(sigma_stat**2 + sigma_sys**2)
                            sigma_total = np.maximum(sigma_total, sigma_floor)
                            
                            conv_errors.append(sigma_total)
                        else:
                            conv_errors.append(np.nan)
                object_results['convolved_photometry'][dataset_name] = convolved
                if conv_errors is not None:
                    object_results['convolved_photometry_errors'][dataset_name] = {
                        band: float(err) if np.isfinite(err) else np.nan
                        for band, err in zip(band_order, conv_errors)
                    }
                else:
                    object_results['convolved_photometry_errors'][dataset_name] = {
                        band: np.nan for band in band_order
                    }
                convolved_values = np.array([convolved.get(band, np.nan) for band in band_order])
                synthetic_label = f"{dataset_name} synthetic"
                
                vlog(f"    Plotting convolved photometry:")
                vlog(f"      Total bands: {len(band_order)}")
                vlog(f"      Finite central_wavelengths: {np.sum(np.isfinite(central_wavelengths))}")
                vlog(f"      Finite convolved_values: {np.sum(np.isfinite(convolved_values))}")
                for i, band in enumerate(band_order):
                    if not np.isfinite(convolved_values[i]):
                        vlog(f"        {band}: NaN/inf")
                
                if conv_errors is not None:
                    conv_errors = np.array(conv_errors)
                    vlog(f"      Finite conv_errors: {np.sum(np.isfinite(conv_errors))}")
                    valid_flux = np.isfinite(central_wavelengths) & np.isfinite(convolved_values)
                    valid_err = valid_flux & np.isfinite(conv_errors)
                    valid_noerr = valid_flux & ~np.isfinite(conv_errors)
                    vlog(f"      Valid points to plot (with error): {np.sum(valid_err)}/{len(valid_err)}")
                    vlog(f"      Valid points to plot (no error): {np.sum(valid_noerr)}/{len(valid_noerr)}")
                    if np.any(valid_err):
                        ax.errorbar(
                            central_wavelengths[valid_err],
                            convolved_values[valid_err],
                            yerr=conv_errors[valid_err],
                            fmt=markers[dataset_name],
                            color=colors[dataset_name],
                            ecolor=colors[dataset_name],
                            elinewidth=1.0,
                            capsize=2,
                            alpha=0.6,
                            zorder=1000,
                            label=synthetic_label,
                        )
                    if np.any(valid_noerr):
                        ax.scatter(
                            central_wavelengths[valid_noerr],
                            convolved_values[valid_noerr],
                            s=90,
                            color=colors[dataset_name],
                            alpha=0.6,
                            marker=markers[dataset_name],
                            zorder=1000,
                            label=synthetic_label if not np.any(valid_err) else "_nolegend_",
                        )
                else:
                    valid = np.isfinite(central_wavelengths) & np.isfinite(convolved_values)
                    ax.scatter(
                        central_wavelengths[valid],
                        convolved_values[valid],
                        s=100,
                        color=colors[dataset_name],
                        alpha=1,
                        marker=markers[dataset_name],
                        zorder=1000,
                        label=synthetic_label,
                    )
                n_convolved = sum(1 for v in convolved.values() if np.isfinite(v) and v > 0)
                vlog(f"  {dataset_name}: {np.sum(good_mask)}/{len(mask)} good pixels, convolved to {n_convolved} filters")
            except Exception as e:
                print(f"  Warning: Could not convolve {dataset_name}: {e}")

            if compare_splus and ivar is not None and splus_fluxes and splus_errors:
                wave_good = wavelength[good_mask]
                flux_good = flux[good_mask]
                ivar_good = ivar[good_mask]
                valid_bands = {}
                for band in band_order:
                    if (
                        band in splus_fluxes
                        and band in splus_errors
                        and np.isfinite(splus_fluxes[band])
                        and np.isfinite(splus_errors[band])
                    ):
                        valid_bands[band] = splus_filters[band]
                if valid_bands:
                    filtered_fluxes = {band: splus_fluxes[band] for band in valid_bands}
                    filtered_errors = {band: splus_errors[band] for band in valid_bands}
                    comp_results, chi2, dof = compare_to_splus(
                        wave_good,
                        flux_good,
                        ivar_good,
                        valid_bands,
                        filtered_fluxes,
                        filtered_errors,
                        R=None,
                        sdss_inflate=sdss_inflate,
                        filt_calib_unc=filt_calib_unc,
                        specphot_calib_unc=specphot_calib_unc,
                        min_frac_error=min_frac_error,
                    )
                    narrow_band_names = {
                        band for band in comp_results.keys() if str(band).startswith('J')
                    }
                    broad_band_names = {
                        band
                        for band in comp_results.keys()
                        if str(band).lower() in {'u', 'g', 'r', 'i', 'z'}
                    }
                    chi2_narrow = 0.0
                    dof_narrow = 0
                    chi2_broad = 0.0
                    dof_broad = 0
                    for band_name, band_result in comp_results.items():
                        band_chi2 = band_result.get('chi2', np.nan)
                        if not np.isfinite(band_chi2):
                            continue
                        if band_name in narrow_band_names:
                            chi2_narrow += band_chi2
                            dof_narrow += 1
                        if band_name in broad_band_names:
                            chi2_broad += band_chi2
                            dof_broad += 1
                    object_results['splus_comparison'][dataset_name] = {
                        'bands': comp_results,
                        'chi2': chi2,
                        'dof': dof,
                        'chi2_red': (chi2 / dof) if dof > 0 else np.nan,
                        'chi2_narrow': chi2_narrow,
                        'dof_narrow': dof_narrow,
                        'chi2_red_narrow': (chi2_narrow / dof_narrow) if dof_narrow > 0 else np.nan,
                        'chi2_broad': chi2_broad,
                        'dof_broad': dof_broad,
                        'chi2_red_broad': (chi2_broad / dof_broad) if dof_broad > 0 else np.nan,
                    }
                    vlog(f"  {dataset_name}: SPLUS comparison chi2={chi2:.3f} (dof={dof})")

            if save and file_path:
                obs_date_to_save = obs_date if obs_date is not None else ""
                if ivar is None:
                    np.savez(
                        file_path,
                        wavelength=wavelength,
                        flux=flux,
                        mask=mask,
                        obs_date=obs_date_to_save,
                    )
                else:
                    np.savez(
                        file_path,
                        wavelength=wavelength,
                        flux=flux,
                        mask=mask,
                        ivar=ivar,
                        obs_date=obs_date_to_save,
                    )
            object_results['spectra'][dataset_name] = {
                'n_good': np.sum(good_mask),
                'file': file_path,
                'obs_date': obs_date,
            }
            if store_spectra_arrays:
                object_results['spectra'][dataset_name].update({
                    'wavelength': wavelength,
                    'flux': flux,
                    'mask': mask,
                    'ivar': ivar,
                })

        boss_file = os.path.join(temp_dir, f"{obj_key}_BOSS-DR17.npz")
        sdss_file = os.path.join(temp_dir, f"{obj_key}_SDSS-DR17.npz")
        desi_file = os.path.join(temp_dir, f"{obj_key}_DESI-DR1.npz")

        boss_cached = os.path.exists(boss_file)
        sdss_cached = os.path.exists(sdss_file)
        desi_cached = os.path.exists(desi_file)

        if boss_cached:
            try:
                with np.load(boss_file) as data:
                    cached_obs_date = _read_cached_obs_date(data)
                    ivar = data['ivar'] if 'ivar' in data else None
                    if compare_splus and ivar is None:
                        print("  Warning: Cached BOSS-DR17 missing ivar; refetching for SPLUS comparison")
                        boss_cached = False
                    else:
                        process_spectrum(
                            'BOSS-DR17',
                            data['wavelength'],
                            data['flux'],
                            data['mask'],
                            ivar=ivar,
                            obs_date=cached_obs_date,
                            file_path=boss_file,
                            save=False,
                            compare_splus=compare_splus,
                        )
            except Exception as e:
                print(f"  Warning: Could not load cached BOSS-DR17: {e}")
                boss_cached = False

        if sdss_cached:
            try:
                with np.load(sdss_file) as data:
                    cached_obs_date = _read_cached_obs_date(data)
                    ivar = data['ivar'] if 'ivar' in data else None
                    if compare_splus and ivar is None:
                        print("  Warning: Cached SDSS-DR17 missing ivar; refetching for SPLUS comparison")
                        sdss_cached = False
                    else:
                        process_spectrum(
                            'SDSS-DR17',
                            data['wavelength'],
                            data['flux'],
                            data['mask'],
                            ivar=ivar,
                            obs_date=cached_obs_date,
                            file_path=sdss_file,
                            save=False,
                            compare_splus=compare_splus,
                        )
            except Exception as e:
                print(f"  Warning: Could not load cached SDSS-DR17: {e}")
                sdss_cached = False

        if not boss_cached:
            try:
                results_boss = find_sparcl_spectrum_by_coords(
                    client,
                    ra,
                    dec,
                    "BOSS-DR17",
                    limit=sparcl_find_limit,
                )
                if results_boss and results_boss.get("sparcl_id"):
                    vlog(f"\n✓ Found BOSS spectrum: {results_boss['sparcl_id']}")
                    spec_boss = client.retrieve(
                        uuid_list=[results_boss["sparcl_id"]],
                        dataset_list=["BOSS-DR17"],
                        include=list_fields_boss,
                    )
                    boss_rec = _extract_spectrum_record(spec_boss)
                    if boss_rec is not None:
                        wavelength = np.array(boss_rec["wavelength"])
                        flux = np.array(boss_rec["flux"])
                        mask = np.array(boss_rec["mask"])
                        ivar = np.array(boss_rec["ivar"]) if "ivar" in boss_rec else None
                        mjd = boss_rec["mjd"]
                        obs_date = Time(mjd, format="mjd").iso.split()[0]
                        process_spectrum(
                            "BOSS-DR17",
                            wavelength,
                            flux,
                            mask,
                            ivar=ivar,
                            obs_date=obs_date,
                            file_path=boss_file,
                            save=True,
                            compare_splus=compare_splus,
                        )
                else:
                    vlog("✗ No BOSS spectrum found")
            except KeyboardInterrupt:
                print("  Skipping BOSS retrieval (interrupted)")
            except Exception as e:
                print(f"✗ Error retrieving BOSS: {e}")

        if not sdss_cached:
            try:
                results_sdss = find_sparcl_spectrum_by_coords(
                    client,
                    ra,
                    dec,
                    "SDSS-DR17",
                    limit=sparcl_find_limit,
                )
                if results_sdss and results_sdss.get("sparcl_id"):
                    vlog(f"\n✓ Found SDSS spectrum: {results_sdss['sparcl_id']}")
                    spec_sdss = client.retrieve(
                        uuid_list=[results_sdss["sparcl_id"]],
                        dataset_list=["SDSS-DR17"],
                        include=list_fields_sdss,
                    )
                    sdss_rec = _extract_spectrum_record(spec_sdss)
                    if sdss_rec is not None:
                        wavelength = np.array(sdss_rec["wavelength"])
                        flux = np.array(sdss_rec["flux"])
                        mask = np.array(sdss_rec["mask"])
                        ivar = np.array(sdss_rec["ivar"]) if "ivar" in sdss_rec else None
                        mjd = sdss_rec["mjd"]
                        obs_date = Time(mjd, format="mjd").iso.split()[0]
                        process_spectrum(
                            "SDSS-DR17",
                            wavelength,
                            flux,
                            mask,
                            ivar=ivar,
                            obs_date=obs_date,
                            file_path=sdss_file,
                            save=True,
                            compare_splus=compare_splus,
                        )
                else:
                    vlog("✗ No SDSS spectrum found")
            except KeyboardInterrupt:
                print("  Skipping SDSS retrieval (interrupted)")
            except Exception as e:
                print(f"✗ Error retrieving SDSS: {e}")

        if desi_cached:
            try:
                with np.load(desi_file) as data:
                    cached_obs_date = _read_cached_obs_date(data)
                    ivar = data['ivar'] if 'ivar' in data else None
                    if compare_splus and ivar is None:
                        print("  Warning: Cached DESI-DR1 missing ivar; refetching for SPLUS comparison")
                        desi_cached = False
                    else:
                        process_spectrum(
                            'DESI-DR1',
                            data['wavelength'],
                            data['flux'],
                            data['mask'],
                            ivar=ivar,
                            obs_date=cached_obs_date,
                            file_path=desi_file,
                            save=False,
                            compare_splus=compare_splus,
                        )
            except Exception as e:
                print(f"  Warning: Could not load cached DESI-DR1: {e}")
                desi_cached = False

        # Query DESI only if not cached
        if not desi_cached:
            try:
                results_desi = query_desi_spectrum_by_coords(ra, dec)
                if results_desi:
                    vlog(f"\n✓ Found DESI spectrum: {results_desi['targetid']}")

                    # Retrieve DESI-DR1
                    spec_desi = client.retrieve_by_specid(
                        specid_list=[int(results_desi['targetid'])],
                        dataset_list=["DESI-DR1"],
                        include=list_fields_desi
                    )

                    desi_rec = _extract_spectrum_record(spec_desi)
                    if desi_rec is not None:
                        wavelength = np.array(desi_rec['wavelength'])
                        flux = np.array(desi_rec['flux'])
                        mask = np.array(desi_rec['mask'])
                        ivar = np.array(desi_rec['ivar']) if 'ivar' in desi_rec else None
                        mjd = desi_rec['mean_mjd']
                        obs_date = Time(mjd, format='mjd').iso.split()[0]
                        process_spectrum(
                            'DESI-DR1',
                            wavelength,
                            flux,
                            mask,
                            ivar=ivar,
                            obs_date=obs_date,
                            file_path=desi_file,
                            save=True,
                            compare_splus=compare_splus,
                        )
                else:
                    vlog("✗ No DESI spectrum found")
            except KeyboardInterrupt:
                print("  Skipping DESI retrieval (interrupted)")
            except Exception as e:
                print(f"✗ Error retrieving DESI: {e}")

        # Skip plotting entirely if no spectra were found for this object
        if not object_results['spectra']:
            if fig is not None:
                plt.close(fig)
            results_all.append(object_results)
            vlog("  No spectra found; skipping plot.")
            vlog(f"\nTotal surveys retrieved: {len(object_results['spectra'])}")
            vlog(f"Total surveys convolved: {len(object_results['convolved_photometry'])}")
            continue

        # Plot S-PLUS observed flux only if at least one spectrum was found
        if object_results['spectra'] and splus_fluxes and splus_errors:
            try:
                _ensure_plot_axes()
                flux_values = np.array([splus_fluxes.get(band, np.nan) for band in band_order])
                error_values = np.array([splus_errors.get(band, np.nan) for band in band_order])
                valid = (
                    np.isfinite(central_wavelengths)
                    & np.isfinite(flux_values)
                    & np.isfinite(error_values)
                )
                broad_bands = {'u', 'g', 'r', 'i', 'z'}
                is_broad = np.array([str(band).lower() in broad_bands for band in band_order])
                valid_broad = valid & is_broad
                valid_narrow = valid & ~is_broad

                if np.any(valid_broad):
                    ax.errorbar(
                        central_wavelengths[valid_broad],
                        flux_values[valid_broad],
                        yerr=error_values[valid_broad],
                        fmt='o',
                        color='black',
                        ecolor='black',
                        elinewidth=1.0,
                        capsize=3,
                        alpha=0.8,
                        label='S-PLUS observed',
                        markersize=8,
                    )
                if np.any(valid_narrow):
                    ax.errorbar(
                        central_wavelengths[valid_narrow],
                        flux_values[valid_narrow],
                        yerr=error_values[valid_narrow],
                        fmt='*',
                        color='black',
                        ecolor='black',
                        elinewidth=1.0,
                        capsize=3,
                        alpha=0.8,
                        label='_nolegend_',
                        markersize=12,
                    )
                vlog(f"  Plotted S-PLUS observed flux for {np.sum(valid)} bands")
            except Exception as e:
                print(f"  Warning: Could not plot S-PLUS flux: {e}")

        if obs_dates:
            obs_text_lines = [f"{name}: {date}" for name, date in obs_dates.items()]
            if np.isfinite(object_results['redshift']):
                obs_text_lines.append(f"z: {object_results['redshift']:.4f}")
            splus_comp = object_results.get('splus_comparison', {}) or {}
            for dataset_name in ['BOSS-DR17', 'SDSS-DR17', 'DESI-DR1']:
                if dataset_name in splus_comp:
                    chi2_red = splus_comp[dataset_name].get('chi2_red', np.nan)
                    if np.isfinite(chi2_red):
                        obs_text_lines.append(rf"$\chi_{{\mathrm{{red}}}}^2$ ({dataset_name}): {chi2_red:.3f}")
                    chi2_red_narrow = splus_comp[dataset_name].get('chi2_red_narrow', np.nan)
                    if np.isfinite(chi2_red_narrow):
                        obs_text_lines.append(rf"$\chi_{{\mathrm{{red}}}}^{{2,\mathrm{{narrow}}}}$ ({dataset_name}): {chi2_red_narrow:.3f}")
                    chi2_red_broad = splus_comp[dataset_name].get('chi2_red_broad', np.nan)
                    if np.isfinite(chi2_red_broad):
                        obs_text_lines.append(rf"$\chi_{{\mathrm{{red}}}}^{{2,\mathrm{{broad}}}}$ ({dataset_name}): {chi2_red_broad:.3f}")
            obs_text = "\n".join(obs_text_lines)
            ax.text(
                0.02,
                0.98,
                obs_text,
                transform=ax.transAxes,
                va='top',
                ha='left',
                fontsize=16,
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'),
            )
        elif np.isfinite(object_results['redshift']):
            obs_text_lines = [f"z: {object_results['redshift']:.4f}"]
            splus_comp = object_results.get('splus_comparison', {}) or {}
            for dataset_name in ['BOSS-DR17', 'SDSS-DR17', 'DESI-DR1']:
                if dataset_name in splus_comp:
                    chi2_red = splus_comp[dataset_name].get('chi2_red', np.nan)
                    if np.isfinite(chi2_red):
                        obs_text_lines.append(rf"$\chi_{{\mathrm{{red}}}}^2$ ({dataset_name}): {chi2_red:.3f}")
                    chi2_red_narrow = splus_comp[dataset_name].get('chi2_red_narrow', np.nan)
                    if np.isfinite(chi2_red_narrow):
                        obs_text_lines.append(rf"$\chi_{{\mathrm{{red}}}}^{{2,\mathrm{{narrow}}}}$ ({dataset_name}): {chi2_red_narrow:.3f}")
                    chi2_red_broad = splus_comp[dataset_name].get('chi2_red_broad', np.nan)
                    if np.isfinite(chi2_red_broad):
                        obs_text_lines.append(rf"$\chi_{{\mathrm{{red}}}}^{{2,\mathrm{{broad}}}}$ ({dataset_name}): {chi2_red_broad:.3f}")
            ax.text(
                0.02,
                0.98,
                "\n".join(obs_text_lines),
                transform=ax.transAxes,
                va='top',
                ha='left',
                fontsize=16,
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'),
            )

        ax.set_ylabel(r'Flux (10$^{-17}$ erg/s/cm$^2$/$\AA{}$)', fontsize=20)
        ax.legend(fontsize=18, loc='upper right')
        ax.set_xlabel(r"Wavelength ($\AA{}$)", fontsize=20)
        plt.tight_layout()
        if save_figures:
            fig_path = os.path.join(figure_dir, f"{obj_key}_spectra.png")
            fig.savefig(fig_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        
        results_all.append(object_results)
        vlog(f"\nTotal surveys retrieved: {len(object_results['spectra'])}")
        vlog(f"Total surveys convolved: {len(object_results['convolved_photometry'])}")

    return results_all


def plot_spectra_from_dataframe(
    df_coords,
    client=None,
    figsize=(18, 8),
    temp_dir=None,
    figure_dir=None,
    save_figures=True,
    show=False,
    compare_splus=True,
    sdss_inflate=None,
    filt_calib_unc=None,
    specphot_calib_unc=None,
    min_frac_error=None,
    sparcl_email=None,
    sparcl_password=None,
    login_if_needed=True,
    prompt_for_login=False,
    store_spectra_arrays=False,
    max_mag_error=30,
    max_splus_flux_error=30,
    splus_aperture='psf',
    verbose=True,
    sparcl_find_limit=200,
):
    """
    Convenience wrapper for plotting spectra from a dataframe of coordinates.

    Parameters
    ----------
    df_coords : pd.DataFrame
        DataFrame containing at least `ra_splus` and `dec_splus`.
        If only `ra`/`dec` are present, they are used as fallback and renamed.
    client : SparclClient, optional
        Existing SPARCL client. If None, a new one is created.
    max_mag_error : float or None, optional
        If provided, any `mag_pstotal_*` value whose corresponding
        `err_mag_pstotal_*` is greater than this threshold is set to NaN
        before calling the plotting pipeline.
    max_splus_flux_error : float or None, optional
        If provided, masks S-PLUS observed points whose extracted flux errors
        exceed this threshold.
    splus_aperture : str, optional
        Aperture used to read S-PLUS photometry columns, e.g. 'pstotal' or 'psf'.

    Returns
    -------
    list
        Same output as `retrieve_and_plot_spectra`.
    """
    if not isinstance(df_coords, pd.DataFrame):
        raise TypeError("df_coords must be a pandas DataFrame")

    df_input = df_coords.copy()
    if "ra_splus" not in df_input.columns and "ra" in df_input.columns:
        df_input = df_input.rename(columns={"ra": "ra_splus"})
    if "dec_splus" not in df_input.columns and "dec" in df_input.columns:
        df_input = df_input.rename(columns={"dec": "dec_splus"})

    required = ["ra_splus", "dec_splus"]
    missing = [col for col in required if col not in df_input.columns]
    if missing:
        raise KeyError(
            f"Missing required coordinate columns: {missing}. "
            "Expected `ra_splus` and `dec_splus` (or fallback `ra`/`dec`)."
        )

    if client is None:
        try:
            from sparcl.client import SparclClient
        except Exception as exc:
            raise ImportError(
                "Could not import SparclClient. Install/activate environment with sparclclient."
            ) from exc
        client = SparclClient(announcement=False, connect_timeout=30, read_timeout=60)

    if max_mag_error is not None:
        aperture_name = str(splus_aperture).strip().lower()
        err_prefix = f"err_mag_{aperture_name}_"
        mag_prefix = f"mag_{aperture_name}_"
        for err_col in [c for c in df_input.columns if c.startswith(err_prefix)]:
            suffix = err_col[len(err_prefix):]
            mag_col = f"{mag_prefix}{suffix}"
            if mag_col not in df_input.columns:
                continue

            err_values = pd.to_numeric(df_input[err_col], errors="coerce")
            mask_bad = err_values > float(max_mag_error)
            if mask_bad.any():
                df_input.loc[mask_bad, mag_col] = np.nan
                df_input.loc[mask_bad, err_col] = np.nan

    return retrieve_and_plot_spectra(
        df_subset=df_input,
        client=client,
        figsize=figsize,
        temp_dir=temp_dir,
        figure_dir=figure_dir,
        save_figures=save_figures,
        show=show,
        compare_splus=compare_splus,
        sdss_inflate=sdss_inflate,
        filt_calib_unc=filt_calib_unc,
        specphot_calib_unc=specphot_calib_unc,
        min_frac_error=min_frac_error,
        sparcl_email=sparcl_email,
        sparcl_password=sparcl_password,
        login_if_needed=login_if_needed,
        prompt_for_login=prompt_for_login,
        store_spectra_arrays=store_spectra_arrays,
        max_splus_flux_error=max_splus_flux_error,
        splus_aperture=splus_aperture,
        verbose=verbose,
        sparcl_find_limit=sparcl_find_limit,
    )


