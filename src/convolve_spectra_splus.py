"""
Script to convolve SDSS spectra with SPLUS filters, calculate distances to observed SED,
and create visualizations
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') # or 'Qt5Agg', 'TkAgg', etc.
import matplotlib.pyplot as plt
from astroquery.sdss import SDSS
from astropy import coordinates as coords
from astropy import units as u
from scipy.interpolate import interp1d
from scipy.integrate import trapezoid
import os
import warnings
from astropy import config as _config
warnings.filterwarnings('ignore')


# SPLUS filter definitions - mapping to file names
SPLUS_FILTERS = {
    'u': 'uJAVA.csv',
    'J0378': 'J0378.csv',
    'J0395': 'J0395.csv',
    'J0410': 'J0410.csv',
    'J0430': 'J0430.csv',
    'g': 'gSDSS.csv',
    'J0515': 'J0515.csv',
    'r': 'rSDSS.csv',
    'J0660': 'J0660.csv',
    'i': 'iSDSS.csv',
    'J0861': 'J0861.csv',
    'z': 'zSDSS.csv'
}

# Global variable to store loaded filters
LOADED_FILTERS = {}


def load_filter_transmission(filter_name, filters_dir='data/filters'):
    """
    Load filter transmission curve from CSV file
    
    Parameters:
    -----------
    filter_name : str
        Name of the filter (e.g., 'uJAVA', 'F0378')
    filters_dir : str
        Directory containing filter files
        
    Returns:
    --------
    wavelength : np.array
        Wavelength in Angstroms
    transmission : np.array
        Filter transmission curve
    """
    if filter_name in LOADED_FILTERS:
        return LOADED_FILTERS[filter_name]
    
    # Get the script directory and construct path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    filter_file = os.path.join(project_root, filters_dir, SPLUS_FILTERS[filter_name])
    if not os.path.exists(filter_file):
        # Try alternative path
        filter_file = os.path.join(filters_dir, SPLUS_FILTERS[filter_name])
    
    if not os.path.exists(filter_file):
        raise FileNotFoundError(f"Filter file not found: {filter_file}")
    
    # Load filter data
    filter_data = pd.read_csv(filter_file)
    wavelength = filter_data['wavelength'].values * 10.0  # Convert from nm to Angstroms
    transmission = filter_data['transmittance'].values
    
    # Cache the loaded filter
    LOADED_FILTERS[filter_name] = (wavelength, transmission)
    
    return wavelength, transmission


def interpolate_filter(filter_wavelength, filter_transmission, spectrum_wavelength):
    """
    Interpolate filter transmission to spectrum wavelength grid
    
    Parameters:
    -----------
    filter_wavelength : np.array
        Filter wavelength array
    filter_transmission : np.array
        Filter transmission array
    spectrum_wavelength : np.array
        Spectrum wavelength array
        
    Returns:
    --------
    interpolated_transmission : np.array
        Filter transmission interpolated to spectrum wavelength grid
    """
    # Create interpolation function
    interp_func = interp1d(filter_wavelength, filter_transmission, 
                          bounds_error=False, fill_value=0.0, kind='linear')
    
    # Interpolate to spectrum wavelength
    interpolated_transmission = interp_func(spectrum_wavelength)
    
    return interpolated_transmission


def convolve_spectrum_with_filter(wavelength, flux, filter_name):
    """
    Convolve spectrum with a filter using actual transmission curve
    
    Parameters:
    -----------
    wavelength : np.array
        Wavelength array in Angstroms
    flux : np.array
        Flux array
    filter_name : str
        Name of the filter (e.g., 'uJAVA', 'F0378')
        
    Returns:
    --------
    convolved_flux : float
        Flux convolved through the filter
    """
    # Load filter transmission
    try:
        filter_wave, filter_trans = load_filter_transmission(filter_name)
    except FileNotFoundError as e:
        print(f"Warning: {e}")
        return np.nan
    
    # Interpolate filter to spectrum wavelength grid
    transmission = interpolate_filter(filter_wave, filter_trans, wavelength)
    
    # Convolve: integrate flux * transmission
    numerator = trapezoid(flux * transmission, wavelength)
    denominator = trapezoid(transmission, wavelength)
    
    if denominator > 0:
        return numerator / denominator
    else:
        return np.nan


def convolve_spectrum_splus(spectrum):
    """
    Convolve SDSS spectrum through all SPLUS filters using actual transmission curves
    
    Parameters:
    -----------
    spectrum : astropy FITS HDUList
        SDSS spectrum
        
    Returns:
    --------
    convolved_sed : dict
        Dictionary with filter names as keys and convolved fluxes in F_nu (erg/s/cm^2/Hz)
    """
    spec_data = spectrum[1].data
    wavelength = 10**spec_data['loglam']  # Angstroms
    flux_flambda = spec_data['flux']  # 10^-17 erg/s/cm^2/Angstrom
    
    # Convert F_lambda to F_nu for convolution
    # F_nu = F_lambda * lambda^2 / c
    c_angstrom = 2.998e18  # Speed of light in Angstrom/s
    flux_fnu = flux_flambda * 1e-17 * (wavelength**2) / c_angstrom  # erg/s/cm^2/Hz
    
    # Remove invalid data
    mask = np.isfinite(flux_fnu)
    wavelength = wavelength[mask]
    flux = flux_fnu[mask]
    
    convolved_sed = {}
    
    for filt_name in SPLUS_FILTERS.keys():
        # Load filter to check wavelength range
        try:
            filter_wave, filter_trans = load_filter_transmission(filt_name)
            
            # Check if filter overlaps with spectrum
            filter_min = filter_wave[filter_trans > 0.01 * filter_trans.max()].min()
            filter_max = filter_wave[filter_trans > 0.01 * filter_trans.max()].max()
            
            # Require that spectrum covers at least the central 80% of the filter range
            # to ensure reliable convolution
            filter_range = filter_max - filter_min
            required_min = filter_min + 0.1 * filter_range
            required_max = filter_max - 0.1 * filter_range
            
            if wavelength.min() <= required_min and wavelength.max() >= required_max:
                conv_flux = convolve_spectrum_with_filter(wavelength, flux, filt_name)
                convolved_sed[filt_name] = conv_flux
            else:
                convolved_sed[filt_name] = np.nan
        except Exception as e:
            print(f"Error processing filter {filt_name}: {e}")
            convolved_sed[filt_name] = np.nan
    
    return convolved_sed


def get_filter_central_wavelength(filter_name):
    """
    Get central wavelength of a filter from its transmission curve
    
    Parameters:
    -----------
    filter_name : str
        Name of the filter
        
    Returns:
    --------
    central_wave : float
        Central wavelength in Angstroms
    """
    filter_wave, filter_trans = load_filter_transmission(filter_name)
    # Calculate weighted central wavelength
    central_wave = np.sum(filter_wave * filter_trans) / np.sum(filter_trans)
    return central_wave


def extract_observed_splus_sed(row, output='AB', aperture='psf'):
    """
    Extract observed SPLUS SED from dataframe row
    
    Parameters:
    -----------
    row : pd.Series
        Row from dataframe
    aperture : str
        Photometric aperture suffix used in column names, e.g. 'pstotal' or 'psf'.
        
    Returns:
    --------
    observed_sed : dict
        Dictionary with filter names as keys and observed fluxes as values
    errors : dict
        Dictionary with filter names as keys and flux errors as values
    """

    band_aliases = {
        "ujava": ["ujava", "u"],
        "j0378": ["j0378"],
        "j0395": ["j0395"],
        "j0410": ["j0410"],
        "j0430": ["j0430"],
        "gsdss": ["gsdss", "g"],
        "j0515": ["j0515"],
        "rsdss": ["rsdss", "r"],
        "j0660": ["j0660"],
        "isdss": ["isdss", "i"],
        "j0861": ["j0861"],
        "zsdss": ["zsdss", "z"],
    }

    observed_sed = {}
    errors = {}
    row_keys = set(row.index)
    aperture = str(aperture).strip().lower()

    for band_key in [str(k).lower() for k in SPLUS_FILTERS.keys()]:
        aliases = band_aliases.get(band_key, [band_key])

        mag_value = np.nan
        err_value = np.nan

        for alias in aliases:
            mag_col = f"mag_{aperture}_{alias}"
            err_col = f"err_mag_{aperture}_{alias}"

            if mag_col in row_keys and pd.notna(row[mag_col]):
                mag_value = row[mag_col]
            if err_col in row_keys and pd.notna(row[err_col]):
                err_value = row[err_col]

            if np.isfinite(mag_value) and np.isfinite(err_value):
                break

        observed_sed[band_key] = mag_value
        errors[band_key] = err_value
    if output == 'AB':
        return observed_sed, errors
    
    elif output == 'fnu':
        # AB mag to F_nu conversion
        # F_nu = 10^(-(mag + 48.6) / 2.5)
        flux_nu = {}
        err_nu = {}
        
        for filt, mag in observed_sed.items():
            if np.isfinite(mag):
                f_nu = 10**(-(mag + 48.6) / 2.5)
                flux_nu[filt] = f_nu
                
                # Error propagation: d(F_nu)/d(mag) = F_nu * ln(10) / 2.5
                if np.isfinite(errors[filt]):
                    err_nu[filt] = f_nu * (np.log(10) / 2.5) * errors[filt]
                else:
                    err_nu[filt] = np.nan
            else:
                flux_nu[filt] = np.nan
                err_nu[filt] = np.nan
        
        return flux_nu, err_nu
    
    elif output == 'flambda':
        # Load central wavelengths
        central_wavelengths_df = pd.read_csv("../data/filters/central_wavelengths.csv")
        central_wavelengths = central_wavelengths_df.set_index('filter')['central_wave'].to_dict()
        
        # First convert AB mag to F_nu
        flux_nu = {}
        err_nu = {}
        
        for filt, mag in observed_sed.items():
            if np.isfinite(mag):
                f_nu = 10**(-(mag + 48.6) / 2.5)
                flux_nu[filt] = f_nu
                
                # Error in F_nu: d(F_nu)/d(mag) = F_nu * ln(10) / 2.5
                if np.isfinite(errors[filt]):
                    err_nu[filt] = f_nu * (np.log(10) / 2.5) * errors[filt]
                else:
                    err_nu[filt] = np.nan
            else:
                flux_nu[filt] = np.nan
                err_nu[filt] = np.nan
        
        # Convert F_nu to F_lambda
        # F_lambda = F_nu * c / lambda^2
        # Error propagation: d(F_lambda)/d(F_nu) = c / lambda^2
        c_angstrom = 2.998e18  # Speed of light in Angstrom/s
        flux_lambda = {}
        err_lambda = {}
        
        for filt, f_nu in flux_nu.items():
            if np.isfinite(f_nu) and filt in central_wavelengths:
                wave = central_wavelengths[filt]
                f_lambda = f_nu * c_angstrom / (wave**2)
                flux_lambda[filt] = f_lambda / 1e-17
                # Error in F_lambda: err_lambda = (c / lambda^2) * err_nu
                if np.isfinite(err_nu[filt]):
                    err_lambda[filt] = ((c_angstrom / (wave**2)) * err_nu[filt]) / 1e-17
                else:
                    err_lambda[filt] = np.nan
            else:
                flux_lambda[filt] = np.nan
                err_lambda[filt] = np.nan
        
        return flux_lambda, err_lambda
    
    else:
        raise ValueError(f"Unknown output format: {output}")


def calculate_sed_distance(convolved_sed, observed_sed, errors, method='chi2'):
    """
    Calculate distance between convolved and observed SED
    
    Parameters:
    -----------
    convolved_sed : dict
        Convolved SED from spectrum
    observed_sed : dict
        Observed SPLUS SED
    errors : dict
        Observational errors
    method : str
        Distance metric: 'chi2', 'euclidean', or 'fractional'
        
    Returns:
    --------
    distance : float
        Distance measure
    scale_factor : float
        Best-fit scale factor to match observed SED
    """
    # Get matching filters
    common_filters = []
    conv_values = []
    obs_values = []
    err_values = []
    
    for filt in SPLUS_FILTERS.keys():
        if (filt in convolved_sed and filt in observed_sed and 
            np.isfinite(convolved_sed[filt]) and np.isfinite(observed_sed[filt]) and
            convolved_sed[filt] > 0 and observed_sed[filt] > 0):
            common_filters.append(filt)
            conv_values.append(convolved_sed[filt])
            obs_values.append(observed_sed[filt])
            err_values.append(errors[filt] if np.isfinite(errors[filt]) else observed_sed[filt] * 0.1)
    
    if len(common_filters) < 3:
        return np.nan, np.nan
    
    conv_values = np.array(conv_values)
    obs_values = np.array(obs_values)
    err_values = np.array(err_values)
    
    # No scaling - compare directly
    scale_factor = 1.0
    
    # Calculate distance
    if method == 'chi2':
        chi2 = np.sum(((obs_values - conv_values) / err_values)**2)
        distance = chi2 / len(common_filters)  # Reduced chi-square
    elif method == 'euclidean':
        distance = np.sqrt(np.sum((obs_values - conv_values)**2))
    elif method == 'fractional':
        distance = np.mean(np.abs(obs_values - conv_values) / obs_values)
    else:
        distance = np.nan
    
    return distance, scale_factor


def load_quasar_data(filepath):
    """Load quasar data from parquet file or directory"""
    try:
        # Try loading as a single file first
        df = pd.read_parquet(filepath)
    except Exception:
        # If it fails, it might be a partitioned parquet directory
        print("Note: Loading from partitioned parquet directory...")
        df = pd.read_parquet(filepath, engine='pyarrow')
    
    print(f"Loaded {len(df)} quasars")
    print(f"Columns available: {len(df.columns)} columns")
    return df


def query_sdss_spectrum(ra, dec, radius=3.0):
    """Query SDSS for spectrum at given coordinates"""
    print(f"Querying SDSS for spectrum at RA={ra}, DEC={dec}...")
    try:
        pos = coords.SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame='icrs')
        xid = SDSS.query_region(pos, radius=radius*u.arcsec, spectro=True, timeout=2)
        
        if xid is None or len(xid) == 0:
            return None
        
        spec = SDSS.get_spectra(matches=xid[:1])[0]
        return spec
    
    except Exception as e:
        print(f"Error querying SDSS: {e}")
        return None


def plot_spectrum_with_seds(spectrum, convolved_sed, observed_sed, errors, 
                            scale_factor, distance, ra, dec, redshift=None, 
                            save_path=None):
    """
    Plot spectrum with both convolved and observed SEDs
    
    Parameters:
    -----------
    spectrum : astropy FITS HDUList
        SDSS spectrum
    convolved_sed : dict
        Convolved SED from spectrum
    observed_sed : dict
        Observed SPLUS SED
    errors : dict
        Observational errors
    scale_factor : float
        Scale factor applied to convolved SED
    distance : float
        Distance metric between SEDs
    ra, dec : float
        Coordinates
    redshift : float, optional
        Redshift
    save_path : str, optional
        Path to save figure
    """
    print(f"Plotting spectrum and SEDs for RA={ra}, DEC={dec}...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), 
                                     gridspec_kw={'height_ratios': [2, 1]})
    
    print(f"2Plotting spectrum and SEDs for RA={ra}, DEC={dec}...")
    # Plot spectrum
    spec_data = spectrum[1].data
    wavelength = 10**spec_data['loglam']  # Angstroms
    flux_flambda = spec_data['flux']  # 10^-17 erg/s/cm^2/Angstrom
    
    # Convert F_lambda to F_nu
    # F_nu = F_lambda * lambda^2 / c
    # where c = 2.998e18 Angstrom/s
    c_angstrom = 2.998e18  # Speed of light in Angstrom/s
    flux_fnu = flux_flambda * 1e-17 * (wavelength**2) / c_angstrom  # Convert to erg/s/cm^2/Hz
    
    # Filter out very low flux values (likely noise or bad data)
    # Set minimum flux threshold at 1e-32 erg/s/cm^2/Hz
    min_flux_threshold = 1e-32
    valid_mask = flux_fnu > min_flux_threshold
    wavelength_filtered = wavelength[valid_mask]
    flux_fnu_filtered = flux_fnu[valid_mask]
    
    ax1.plot(wavelength_filtered, flux_fnu_filtered, 'k-', alpha=0.5, linewidth=0.5, label='SDSS Spectrum')
    
    # Extract wavelengths and values for plotting
    conv_waves = []
    conv_fluxes = []
    obs_waves = []
    obs_fluxes = []
    obs_errors = []
    
    print(f"3Plotting spectrum and SEDs for RA={ra}, DEC={dec}...")
    for filt in SPLUS_FILTERS.keys():
        wave = get_filter_central_wavelength(filt)
        
        if filt in convolved_sed and np.isfinite(convolved_sed[filt]):
            conv_waves.append(wave)
            conv_fluxes.append(convolved_sed[filt])  # No scaling
        
        if filt in observed_sed and np.isfinite(observed_sed[filt]):
            obs_waves.append(wave)
            obs_fluxes.append(observed_sed[filt] * scale_factor)
            obs_errors.append((errors[filt] * scale_factor) if np.isfinite(errors[filt]) else (observed_sed[filt] * scale_factor * 0.1))
    
    # Plot SEDs
    if len(conv_waves) > 0:
        ax1.scatter(conv_waves, conv_fluxes, s=150, marker='s', 
                   color='blue', edgecolor='darkblue', linewidth=2,
                   label='Convolved SED', zorder=10)
        ax1.plot(conv_waves, conv_fluxes, 'b--', alpha=0.5, linewidth=1.5)
    
    if len(obs_waves) > 0:
        ax1.errorbar(obs_waves, obs_fluxes, yerr=obs_errors,
                    fmt='o', color='red', markersize=10, capsize=5,
                    markeredgecolor='darkred', markeredgewidth=1.5,
                    label='Observed SPLUS SED', zorder=11)
        ax1.plot(obs_waves, obs_fluxes, 'r--', alpha=0.5, linewidth=1.5)
    
    ax1.set_xlabel('Wavelength (Å)', fontsize=12)
    ax1.set_ylabel('F_ν (erg s⁻¹ cm⁻² Hz⁻¹)', fontsize=12)
    ax1.set_yscale('log')  # Use log scale for better visualization
    
    title = f'RA={ra:.4f}°, DEC={dec:.4f}°'
    if redshift is not None:
        title += f', z={redshift:.3f}'
    
    if np.isfinite(distance):
        title += f'\nχ²_red={distance:.2f}'
    else:
        title += '\nχ²_red=N/A'
    
    ax1.set_title(title, fontsize=14)
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3, which='both')
    
    # Residuals plot
    residual_waves = []
    residuals = []
    residual_errors = []
    
    for filt in SPLUS_FILTERS.keys():
        if (filt in convolved_sed and filt in observed_sed and
            np.isfinite(convolved_sed[filt]) and np.isfinite(observed_sed[filt])):
            wave = get_filter_central_wavelength(filt)
            conv_flux = convolved_sed[filt]  # No scaling
            obs_flux = observed_sed[filt]
            err = errors[filt] if np.isfinite(errors[filt]) else obs_flux * 0.1
            
            residual_waves.append(wave)
            residuals.append((obs_flux - conv_flux) / err)  # Normalized residuals
            residual_errors.append(1.0)  # Normalized to 1 sigma
    
    if len(residual_waves) > 0:
        ax2.errorbar(residual_waves, residuals, yerr=residual_errors,
                    fmt='o', color='purple', markersize=8, capsize=5,
                    markeredgecolor='indigo', markeredgewidth=1.5)
        ax2.axhline(y=0, color='k', linestyle='-', linewidth=1)
        ax2.axhline(y=1, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        ax2.axhline(y=-1, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        ax2.axhline(y=2, color='gray', linestyle=':', linewidth=1, alpha=0.3)
        ax2.axhline(y=-2, color='gray', linestyle=':', linewidth=1, alpha=0.3)
    
    ax2.set_xlabel('Wavelength (Å)', fontsize=12)
    ax2.set_ylabel('Normalized Residuals (σ)', fontsize=12)
    ax2.set_title('Residuals: (Observed - Convolved) / σ', fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
        plt.close()
    else:
        plt.show()


def plot_distance_histogram(distances, method='chi2', save_path=None):
    """
    Plot histogram of SED distances
    
    Parameters:
    -----------
    distances : list
        List of distance values
    method : str
        Distance metric used
    save_path : str, optional
        Path to save figure
    """
    distances = np.array([d for d in distances if np.isfinite(d)])
    
    if len(distances) == 0:
        print("No valid distances to plot")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot histogram
    n, bins, patches = ax.hist(distances, bins=30, alpha=0.7, color='steelblue',
                               edgecolor='black', linewidth=1.2)
    
    # Add statistics
    mean_dist = np.mean(distances)
    median_dist = np.median(distances)
    std_dist = np.std(distances)
    
    ax.axvline(mean_dist, color='red', linestyle='--', linewidth=2, 
               label=f'Mean = {mean_dist:.2f}')
    ax.axvline(median_dist, color='green', linestyle='--', linewidth=2,
               label=f'Median = {median_dist:.2f}')
    
    # Labels
    if method == 'chi2':
        xlabel = 'Reduced χ² Distance'
        title = 'Distribution of Reduced χ² between Convolved and Observed SEDs'
    elif method == 'euclidean':
        xlabel = 'Euclidean Distance'
        title = 'Distribution of Euclidean Distance between Convolved and Observed SEDs'
    elif method == 'fractional':
        xlabel = 'Mean Fractional Difference'
        title = 'Distribution of Fractional Difference between Convolved and Observed SEDs'
    else:
        xlabel = 'Distance'
        title = 'Distribution of Distance between Convolved and Observed SEDs'
    
    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_ylabel('Number of Objects', fontsize=13)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Add text box with statistics
    textstr = f'N = {len(distances)}\n'
    textstr += f'Mean = {mean_dist:.2f}\n'
    textstr += f'Median = {median_dist:.2f}\n'
    textstr += f'Std = {std_dist:.2f}\n'
    textstr += f'Min = {distances.min():.2f}\n'
    textstr += f'Max = {distances.max():.2f}'
    
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.97, 0.97, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', horizontalalignment='right', bbox=props)
    
    ax.legend(loc='upper left', fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Histogram saved to {save_path}")
        plt.close()
    else:
        plt.show()


def save_object_results(obj, output_dir):
    """
    Save object results to disk as CSV to avoid memory accumulation
    
    Parameters:
    -----------
    obj : dict
        Object data to save
    output_dir : str
        Directory to save results
    """
    results_csv = os.path.join(output_dir, 'results.csv')
    
    # Prepare row data
    row_data = {
        'idx': obj['idx'],
        'ra': obj['ra'],
        'dec': obj['dec'],
        'z': obj['z'] if obj['z'] is not None else np.nan,
        'distance': obj['distance'],
        'scale_factor': obj['scale_factor']
    }
    
    # Add filter data
    for filt in SPLUS_FILTERS.keys():
        row_data[f'convolved_{filt}'] = obj['convolved_sed'].get(filt, np.nan)
        row_data[f'observed_{filt}'] = obj['observed_sed'].get(filt, np.nan)
        row_data[f'error_{filt}'] = obj['errors'].get(filt, np.nan)
    
    # Append to CSV
    df_row = pd.DataFrame([row_data])
    if os.path.exists(results_csv):
        df_row.to_csv(results_csv, mode='a', header=False, index=False)
    else:
        df_row.to_csv(results_csv, mode='w', header=True, index=False)


def main():
    """Main function"""
    # Configuration
    data_path = '../crossmatch_splus_concatenated_quasars.parquet-20251202T121207Z-1-001/crossmatch_splus_concatenated_quasars.parquet'
    distance_method = 'chi2'  # Options: 'chi2', 'euclidean', 'fractional'
    n_objects = None  # Process all objects (set to None for all)
    chi2_threshold = 5.0  # Only plot objects with chi2_red > this value
    max_plots = 5  # Maximum number of plots to create
    save_plots = True  # Save plots to files instead of displaying
    output_dir = 'results/plots'  # Directory to save plots
    
    # Create output directory if saving plots
    if save_plots:
        os.makedirs(output_dir, exist_ok=True)
        print(f"Plots will be saved to: {output_dir}/")
    
    # Load data
    print("="*70)
    print("SPLUS Spectrum Convolution Analysis")
    print("Using actual filter transmission curves from data/filters/")
    print("="*70)
    print("\nLoading data...")
    df = load_quasar_data(data_path)
    
    # Identify coordinate columns
    ra_col = None
    dec_col = None
    z_col = None
    
    for col in df.columns:
        col_lower = col.lower()
        if 'ra' in col_lower and ra_col is None:
            ra_col = col
        if 'dec' in col_lower and dec_col is None:
            dec_col = col
        if col_lower in ['z', 'redshift', 'z_spec', 'z_phot'] and z_col is None:
            z_col = col
    
    if ra_col is None or dec_col is None:
        print("Error: Could not identify RA/DEC columns")
        return
    
    print(f"Using columns: RA={ra_col}, DEC={dec_col}, Z={z_col}")
    
    # Debug: Show what SPLUS columns we found
    print("\nChecking for SPLUS photometry columns...")
    test_row = df.iloc[0]
    test_sed, test_err = extract_observed_splus_sed(test_row)
    found_filters = [f for f, v in test_sed.items() if np.isfinite(v)]
    print(f"Found {len(found_filters)} SPLUS filters with data: {found_filters}")
    
    # Debug J0660 specifically
    if 'F0660' in test_sed and np.isfinite(test_sed['F0660']):
        j0660_wave = get_filter_central_wavelength('F0660')
        print(f"F0660 central wavelength: {j0660_wave:.1f} Å")
        print(f"F0660 flux: {test_sed['F0660']:.3e} erg/s/cm²/Hz")
    
    # Process objects
    if n_objects is None:
        n_objects = len(df)
        print(f"\nProcessing ALL {len(df)} objects to find those with spectra...")
    else:
        print(f"\nSearching for {n_objects} objects with spectra (may need to check more)...")
    
    distances = []
    scale_factors = []
    objects_checked = 0
    successful_count = 0
    idx = 0
    
    # while successful_count < n_objects and idx < len(df):
    #     row = df.iloc[idx]
    #     ra = row[ra_col]
    #     dec = row[dec_col]

    #     redshift = row[z_col] if z_col is not None else None
        
    #     objects_checked += 1
    #     print(f"\n[Checked: {objects_checked}, Found: {successful_count}/{n_objects}] RA={ra:.4f}, DEC={dec:.4f}", end=" ")
        
    #     # Query spectrum
    #     spectrum = query_sdss_spectrum(ra, dec)
        
    #     if spectrum is None:
    #         print("- No spectrum, skipping...")
    #         idx += 1
    #         continue
        
    #     # Convolve spectrum and extract SED
    #     try:
    #         observed_sed, errors = extract_observed_splus_sed(row)
    #         convolved_sed = convolve_spectrum_splus(spectrum)
            
    #         # Calculate distance
    #         distance, scale_factor = calculate_sed_distance(
    #             convolved_sed, observed_sed, errors, method=distance_method
    #         )
            
    #         # Prepare object data
    #         obj = {
    #             'idx': idx,
    #             'ra': ra,
    #             'dec': dec,
    #             'z': redshift,
    #             'spectrum': spectrum,
    #             'convolved_sed': convolved_sed,
    #             'observed_sed': observed_sed,
    #             'errors': errors,
    #             'distance': distance,
    #             'scale_factor': scale_factor
    #         }
            
    #         # Save object to disk instead of keeping in memory
    #         save_object_results(obj, output_dir)
    #         successful_count += 1
            
    #         if np.isfinite(distance):
    #             distances.append(distance)
    #             scale_factors.append(scale_factor)
    #             print(f"- χ²_red={distance:.2f}")
    #         else:
    #             print("- Invalid distance (saved to disk)")
        
    #     except Exception as e:
    #         print(f"- Error: {e}")
        
    #     idx += 1
    
    # print(f"\n{'='*60}")
    # print(f"Checked {objects_checked} objects, successfully processed {successful_count} with valid spectra and SEDs")
    
    # # Plot histogram
    # if len(distances) > 0:
    #     print("\nPlotting histogram of distances...")
    #     hist_path = os.path.join(output_dir, 'distance_histogram.png') if save_plots else None
    #     plot_distance_histogram(distances, method=distance_method, save_path=hist_path)
    # else:
    #     print("\nNo valid distances to plot histogram")
    
    # Load high chi2 objects from disk for plotting
    results_csv = os.path.join(output_dir, 'results.csv')
    if os.path.exists(results_csv):
        results_df = pd.read_csv(results_csv)
        # Filter by chi2 threshold
        high_chi2_df = results_df[results_df['distance'] > chi2_threshold].copy()
        # Sort by distance (descending)
        high_chi2_df = high_chi2_df.sort_values('distance', ascending=False)
        
        n_to_plot = min(max_plots, len(high_chi2_df))
        
        if n_to_plot == 0:
            print(f"\nNo objects with χ²_red > {chi2_threshold:.1f} to plot")
        else:
            print(f"\nFound {len(high_chi2_df)} objects with χ²_red > {chi2_threshold:.1f}")
            print(f"Plotting top {n_to_plot} objects with highest χ²_red...")
            
            for i in range(n_to_plot):
                row = high_chi2_df.iloc[i]
                obj_idx = int(row['idx'])
                distance = row['distance']
                print(f"\nPlot {i+1}/{n_to_plot}: χ²_red={distance:.2f} (obj {obj_idx})")
                
                # Query SDSS spectrum for this object
                quasar_row = df.iloc[obj_idx]
                ra = quasar_row[ra_col]
                dec = quasar_row[dec_col]
                redshift = quasar_row[z_col] if z_col is not None else None
                
                spectrum = query_sdss_spectrum(ra, dec)
                if spectrum is None:
                    print(f"Could not retrieve spectrum for object {obj_idx}")
                    continue
                
                # Reconstruct SED data from saved results
                observed_sed = {}
                convolved_sed = {}
                errors = {}
                
                for filt, file_name in SPLUS_FILTERS.items():
                    filter_key = file_name.replace('.csv', '')
                    convolved_sed[filt] = row.get(f'convolved_{filter_key}', np.nan)
                    observed_sed[filt] = row.get(f'observed_{filter_key}', np.nan)
                    errors[filt] = row.get(f'error_{filter_key}', np.nan)
                
                example_path = os.path.join(output_dir, f'high_chi2_{i+1}_obj{obj_idx}_chi2_{distance:.2f}.png') if save_plots else None
                plot_spectrum_with_seds(
                    spectrum, convolved_sed, observed_sed,
                    errors, row['scale_factor'], distance,
                    ra, dec, redshift,
                    save_path=example_path
                )
    else:
        print(f"\nResults file not found at {results_csv}. No plots to generate.")
    
    # Summary statistics
    distances = np.array(distances)
    print(f"\n{'='*60}")
    print("SUMMARY STATISTICS")
    print(f"{'='*60}")
    print(f"Distance method: {distance_method}")
    print(f"Total objects processed: {successful_count}")
    print(f"Objects with valid distances: {len(distances)}")
    
    if len(distances) > 0:
        print(f"Mean distance: {np.mean(distances):.3f}")
        print(f"Median distance: {np.median(distances):.3f}")
        print(f"Std distance: {np.std(distances):.3f}")
        print(f"Min distance: {np.min(distances):.3f}")
        print(f"Max distance: {np.max(distances):.3f}")
    else:
        print("No valid distances calculated (objects may lack both spectrum and sufficient SED coverage)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
