import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.convolution import convolve, Gaussian1DKernel
from sparcl.client import SparclClient
from dl import queryClient as qc, storeClient as sc, authClient as ac
from dl.helpers.utils import convert
from getpass import getpass



def query_sdss_spectrum_by_coords(ra, dec, radius=1.0):
    """
    Query SDSS spectrum by coordinates, with option to retrieve spectrum data
    
    Parameters:
    -----------
    ra : float
        Right Ascension in degrees
    dec : float
        Declination in degrees
    radius : float
        Search radius in arcseconds (default: 1.0)
    return_spectrum : bool
        If True, retrieve full spectrum using SPARCL UUID
        
    Returns:
    --------
    dict : Contains metadata and optionally spectrum data
        Keys: 'sparcl_id', 'plate', 'mjd', 'fiberid', 'z', 'wavelength', 'flux', 'ivar'
        Returns None if not found
    """
    try:
        # Query metadata from SDSS
        query = f"""
        SELECT 
            specobjid, ra, dec, mjd, fiberid, plate, z, zwarning,
            q3c_dist({ra}::DOUBLE PRECISION, {dec}::DOUBLE PRECISION, 
                     ra, dec) * 3600.0 as dist_arcsec
        FROM sdss_dr17.specobj
        WHERE q3c_radial_query(ra, dec, 
                               {ra}::DOUBLE PRECISION, {dec}::DOUBLE PRECISION, 
                               {radius/3600.0}::DOUBLE PRECISION)
        AND zwarning = 0
        ORDER BY dist_arcsec
        LIMIT 3
        """
        
        result = qc.query(sql=query)
        df_result = convert(result)
        
        if df_result is None or len(df_result) == 0:
            return None
        
        row = df_result.iloc[0]
        spec_info = {
            'specid': str(int(row['specobjid'])),
            'plate': int(row['plate']),
            'mjd': int(row['mjd']),
            'fiberid': int(row['fiberid']),
            'z': float(row['z']),
            'dist_arcsec': float(row['dist_arcsec'])
        }
        
      
    except Exception as e:
        print(f"  Error querying SDSS spectrum: {e}")
        return None
    return spec_info


def query_desi_spectrum_by_coords(ra, dec, radius=1.0):
    """
    Query DESI spectrum by coordinates
    
    Parameters:
    -----------
    ra : float
        Right Ascension in degrees
    dec : float
        Declination in degrees
    radius : float
        Search radius in arcseconds (default: 1.0)
        
    Returns:
    --------
    dict : Contains metadata for DESI spectrum
        Keys: 'specid', 'targetid', 'z', 'spectype', 'dist_arcsec'
        Returns None if not found
    """
    try:
        # Query metadata from DESI DR1
        # DESI uses mean_fiber_ra/dec for positions
        query = f"""
        SELECT 
            targetid, mean_fiber_ra, mean_fiber_dec, z, zerr, zwarn,
            spectype, survey, program,
            q3c_dist({ra}::DOUBLE PRECISION, {dec}::DOUBLE PRECISION, 
                     mean_fiber_ra, mean_fiber_dec) * 3600.0 as dist_arcsec
        FROM desi_dr1.zpix
        WHERE q3c_radial_query(mean_fiber_ra, mean_fiber_dec, 
                               {ra}::DOUBLE PRECISION, {dec}::DOUBLE PRECISION, 
                               {radius/3600.0}::DOUBLE PRECISION)
        AND zwarn = 0
        ORDER BY dist_arcsec
        LIMIT 3
        """
        
        result = qc.query(sql=query)
        df_result = convert(result)
        
        if df_result is None or len(df_result) == 0:
            return None
        
        row = df_result.iloc[0]
        spec_info = {
            'targetid': str(int(row['targetid'])),
            'ra': float(row['mean_fiber_ra']),
            'dec': float(row['mean_fiber_dec']),
            'z': float(row['z']),
            'z_err': float(row['zerr']) if 'zerr' in row and row['zerr'] is not None else np.nan,
            'spectype': str(row['spectype']),
            'survey': str(row['survey']) if 'survey' in row else 'DESI',
            'program': str(row['program']) if 'program' in row else 'unknown',
            'dist_arcsec': float(row['dist_arcsec'])
        }
        
    except Exception as e:
        print(f"  Error querying DESI spectrum: {e}")
        return None
    return spec_info