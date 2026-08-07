#!/usr/bin/env python3
"""
Check what flux values are actually being plotted
"""

import sys
sys.path.append('/home/mariko/Research/Projects/cl_agn_splus/src')

import numpy as np
import pandas as pd
from convolve_spectra_splus import extract_observed_splus_sed, SPLUS_FILTERS, get_filter_central_wavelength

data_filepath = '/media/mariko/ExtraStorage/Research/Projects/sqg_dr6/data/spec/sample_model/crossmatch_splus_concatenated_quasars.parquet'

print("Loading data...")
df = pd.read_parquet(data_filepath, engine='pyarrow')
print(f"Loaded {len(df)} objects\n")

# Check first few objects
print("Checking first 10 objects:")
print("="*80)

for idx in range(10):
    row = df.iloc[idx]
    sed, errors = extract_observed_splus_sed(row)
    
    print(f"\nObject {idx+1}:")
    print(f"  RA={row['ra']:.4f}, DEC={row['dec']:.4f}")
    
    # Show all SPLUS fluxes
    for filt in SPLUS_FILTERS.keys():
        if filt in sed and np.isfinite(sed[filt]):
            wave = get_filter_central_wavelength(filt)
            print(f"  {filt:6s} ({wave:7.1f} Å): flux = {sed[filt]:.3e} erg/s/cm²/Hz")
    
    # Show raw magnitude columns for comparison
    j0660_cols = [col for col in row.index if 'mag_pstotal_j0660' in col.lower()]
    if j0660_cols:
        print(f"  Raw mag_pstotal_j0660 = {row[j0660_cols[0]]:.3f}")
        flux_check = 10**(-(row[j0660_cols[0]] + 48.6) / 2.5)
        print(f"  Converted flux check = {flux_check:.3e} erg/s/cm²/Hz")
