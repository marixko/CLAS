"""
Script to read quasar data, query spectra using astroquery, and plot spectra with SPLUS SED
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from astroquery.sdss import SDSS
from astropy import coordinates as coords
from astropy import units as u
from astropy.coordinates import SkyCoord
import warnings
warnings.filterwarnings('ignore')


def load_quasar_data(filepath):
    """
    Load quasar data from parquet file or directory
    
    Parameters:
    -----------
    filepath : str
        Path to the parquet file or directory
        
    Returns:
    --------
    pd.DataFrame
        DataFrame containing quasar data
    """
    try:
        # Try loading as a single file first
        df = pd.read_parquet(filepath)
    except Exception as e:
        # If it fails, it might be a partitioned parquet directory
        print(f"Note: Loading from partitioned parquet directory...")
        df = pd.read_parquet(filepath, engine='pyarrow')
    
    print(f"Loaded {len(df)} quasars")
    print(f"Columns: {df.columns.tolist()}")
    return df


def query_sdss_spectrum(ra, dec, radius=3.0):
    """
    Query SDSS for spectrum at given coordinates
    
    Parameters:
    -----------
    ra : float
        Right Ascension in degrees
    dec : float
        Declination in degrees
    radius : float
        Search radius in arcseconds
        
    Returns:
    --------
    spectrum : astropy.table.Table or None
        Spectrum data if found, None otherwise
    """
    try:
        pos = coords.SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame='icrs')
        
        # Query SDSS for spectra
        xid = SDSS.query_region(pos, radius=radius*u.arcsec, spectro=True)
        
        if xid is None or len(xid) == 0:
            print(f"No SDSS spectrum found for RA={ra:.4f}, DEC={dec:.4f}")
            return None
        
        # Get the spectrum for the first match
        spec = SDSS.get_spectra(matches=xid[:1])[0]
        
        return spec
    
    except Exception as e:
        print(f"Error querying SDSS for RA={ra:.4f}, DEC={dec:.4f}: {e}")
        return None


def extract_splus_photometry(row):
    """
    Extract SPLUS photometry from a row
    
    Parameters:
    -----------
    row : pd.Series
        Row from the dataframe
        
    Returns:
    --------
    wavelengths : np.array
        Central wavelengths of SPLUS filters in Angstroms
    fluxes : np.array
        Flux values
    flux_errors : np.array
        Flux errors
    """
    # SPLUS filter names and central wavelengths (in Angstroms)
    splus_filters = {
        'uJAVA': 3485,
        'F0378': 3770,
        'F0395': 3940,
        'F0410': 4094,
        'F0430': 4292,
        'gSDSS': 4751,
        'F0515': 5133,
        'rSDSS': 6258,
        'F0660': 6614,
        'iSDSS': 7690,
        'F0861': 8611,
        'zSDSS': 8831
    }
    
    wavelengths = []
    fluxes = []
    flux_errors = []
    
    for filt, wave in splus_filters.items():
        # Try different column naming conventions
        flux_col = None
        err_col = None
        
        # Check for different possible column names
        for col in row.index:
            if filt.lower() in col.lower():
                if 'err' in col.lower() or 'error' in col.lower():
                    err_col = col
                elif 'flux' in col.lower() or col.endswith(filt) or col.endswith(filt.upper()):
                    flux_col = col
        
        # If columns not found, try direct filter names
        if flux_col is None and filt in row.index:
            flux_col = filt
        if err_col is None and f'{filt}_err' in row.index:
            err_col = f'{filt}_err'
        
        if flux_col is not None and flux_col in row.index:
            flux = row[flux_col]
            err = row[err_col] if err_col is not None and err_col in row.index else flux * 0.1
            
            # Only include valid measurements
            if pd.notna(flux) and flux > 0:
                wavelengths.append(wave)
                fluxes.append(flux)
                flux_errors.append(err)
    
    return np.array(wavelengths), np.array(fluxes), np.array(flux_errors)


def plot_spectrum_and_sed(spectrum, splus_wave, splus_flux, splus_err, 
                          ra, dec, redshift=None, save_path=None):
    """
    Plot SDSS spectrum and SPLUS SED together
    
    Parameters:
    -----------
    spectrum : astropy FITS HDUList
        SDSS spectrum
    splus_wave : np.array
        SPLUS wavelengths
    splus_flux : np.array
        SPLUS fluxes
    splus_err : np.array
        SPLUS flux errors
    ra : float
        Right Ascension
    dec : float
        Declination
    redshift : float, optional
        Redshift value
    save_path : str, optional
        Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot SDSS spectrum
    if spectrum is not None:
        spec_data = spectrum[1].data
        wavelength = 10**spec_data['loglam']  # Convert to Angstroms
        flux = spec_data['flux']
        
        # Normalize and plot
        ax.plot(wavelength, flux, 'k-', alpha=0.7, linewidth=0.5, label='SDSS Spectrum')
    
    # Plot SPLUS SED
    if len(splus_wave) > 0:
        # Scale SPLUS photometry to match spectrum if both exist
        if spectrum is not None and len(splus_wave) > 0:
            # Find overlapping wavelength range
            spec_data = spectrum[1].data
            spec_wave = 10**spec_data['loglam']
            spec_flux = spec_data['flux']
            
            # Get median spectrum flux in the range of SPLUS observations
            mask = (spec_wave >= splus_wave.min()) & (spec_wave <= splus_wave.max())
            if mask.sum() > 0:
                scale_factor = np.median(spec_flux[mask]) / np.median(splus_flux)
                splus_flux_scaled = splus_flux * scale_factor
                splus_err_scaled = splus_err * scale_factor
            else:
                splus_flux_scaled = splus_flux
                splus_err_scaled = splus_err
        else:
            splus_flux_scaled = splus_flux
            splus_err_scaled = splus_err
        
        # Plot SPLUS photometry
        ax.errorbar(splus_wave, splus_flux_scaled, yerr=splus_err_scaled,
                   fmt='o', color='red', markersize=8, capsize=5,
                   label='SPLUS Photometry', zorder=5)
    
    # Labels and formatting
    ax.set_xlabel('Wavelength (Å)', fontsize=12)
    ax.set_ylabel('Flux (arbitrary units)', fontsize=12)
    
    title = f'RA={ra:.4f}°, DEC={dec:.4f}°'
    if redshift is not None:
        title += f', z={redshift:.3f}'
    ax.set_title(title, fontsize=14)
    
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()


def main():
    """
    Main function to process quasar data and create plots
    """
    # Path to the parquet file
    data_path = '/media/mariko/ExtraStorage/Research/Projects/sqg_dr6/data/spec/sample_model/crossmatch_splus_concatenated_quasars.parquet'
    
    # Load data
    df = load_quasar_data(data_path)
    
    # Display first few rows to understand structure
    print("\nFirst row:")
    print(df.iloc[0])
    print("\nColumn names:")
    print(df.columns.tolist())
    
    # Identify coordinate columns (try common names)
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
        print("Warning: Could not automatically identify RA/DEC columns.")
        print("Please specify them manually.")
        return
    
    print(f"\nUsing columns: RA={ra_col}, DEC={dec_col}, Z={z_col}")
    
    # Process a few examples (first 5 objects)
    n_objects = min(5, len(df))
    print(f"\nProcessing {n_objects} objects...")
    
    for idx in range(n_objects):
        row = df.iloc[idx]
        ra = row[ra_col]
        dec = row[dec_col]
        redshift = row[z_col] if z_col is not None else None
        
        print(f"\n{'='*60}")
        print(f"Object {idx+1}/{n_objects}: RA={ra:.4f}, DEC={dec:.4f}")
        
        # Query SDSS spectrum
        spectrum = query_sdss_spectrum(ra, dec)
        
        # Extract SPLUS photometry
        splus_wave, splus_flux, splus_err = extract_splus_photometry(row)
        
        if len(splus_wave) > 0:
            print(f"Found {len(splus_wave)} SPLUS photometric points")
        else:
            print("No SPLUS photometry found")
        
        # Plot if we have either spectrum or photometry
        if spectrum is not None or len(splus_wave) > 0:
            plot_spectrum_and_sed(spectrum, splus_wave, splus_flux, splus_err,
                                ra, dec, redshift)
        else:
            print("No data available to plot")


if __name__ == "__main__":
    main()
