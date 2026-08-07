#!/usr/bin/env python3
"""
Plot survey footprints for S-PLUS iDR6, SDSS/BOSS DR17, and DESI Iron
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.io import fits
import os

# Plot settings
plt.rcParams['figure.figsize'] = (18, 10)
plt.rcParams['font.size'] = 12

# File paths
DATA_DIR = 'data'
SPLUS_FILE = os.path.join(DATA_DIR, 'idr6_list.csv')
SDSS_FILE = os.path.join(DATA_DIR, 'plates-dr17.fits')
DESI_FILE = os.path.join(DATA_DIR, 'tiles-iron.csv')

def load_data():
    """Load survey footprint data"""
    print("Loading survey data...")
    
    # S-PLUS iDR6 fields
    print("\n  Loading S-PLUS iDR6...")
    splus_fields = pd.read_csv(SPLUS_FILE)
    print(f"    {len(splus_fields)} fields")
    
    # SDSS DR17 plates
    print("  Loading SDSS DR17...")
    with fits.open(SDSS_FILE) as hdu:
        sdss_data = hdu[1].data
        sdss_plates = pd.DataFrame({
            'PLATEID': sdss_data['PLATEID'],
            'RA': sdss_data['RACEN'],
            'DEC': sdss_data['DECCEN']
        })
    print(f"    {len(sdss_plates)} plates")
    
    # DESI Iron tiles
    print("  Loading DESI Iron...")
    desi_tiles = pd.read_csv(DESI_FILE)
    desi_main = desi_tiles[desi_tiles['SURVEY'].isin(['main', 'sv3', 'sv2', 'sv1'])].copy()
    print(f"    {len(desi_main)} main survey tiles")
    
    print("\nData loaded successfully!\n")
    return splus_fields, sdss_plates, desi_main


def plot_mollweide(splus_fields, sdss_plates, desi_main, save_path=None):
    """Create Mollweide all-sky projection"""
    fig = plt.figure(figsize=(20, 10))
    ax = fig.add_subplot(111, projection='mollweide')
    
    # Convert to radians
    splus_ra = np.radians(splus_fields['RA_d']) - np.pi
    splus_dec = np.radians(splus_fields['DEC_d'])
    
    sdss_ra = np.radians(sdss_plates['RA']) - np.pi
    sdss_dec = np.radians(sdss_plates['DEC'])
    
    desi_ra = np.radians(desi_main['TILERA']) - np.pi
    desi_dec = np.radians(desi_main['TILEDEC'])
    
    # Plot
    ax.scatter(sdss_ra, sdss_dec, s=3, alpha=0.3, c='blue', 
               label=f'SDSS/BOSS DR17 ({len(sdss_plates)})', 
               rasterized=True, edgecolors='none')
    
    ax.scatter(desi_ra, desi_dec, s=3, alpha=0.4, c='green', 
               label=f'DESI Iron ({len(desi_main)})',
               rasterized=True, edgecolors='none')
    
    ax.scatter(splus_ra, splus_dec, s=5, alpha=0.6, c='red', 
               label=f'S-PLUS iDR6 ({len(splus_fields)})', 
               rasterized=True, edgecolors='none')
    
    ax.set_xlabel('Right Ascension', fontsize=16)
    ax.set_ylabel('Declination', fontsize=16)
    ax.set_title('Survey Footprints: S-PLUS iDR6, SDSS DR17, and DESI Iron', 
                 fontsize=18, pad=20)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=14, framealpha=0.9, markerscale=3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved figure to: {save_path}")
    
    return fig


def plot_comparison(splus_fields, sdss_plates, desi_main, save_path=None):
    """Create side-by-side comparison"""
    # Convert to radians
    splus_ra = np.radians(splus_fields['RA_d']) - np.pi
    splus_dec = np.radians(splus_fields['DEC_d'])
    
    sdss_ra = np.radians(sdss_plates['RA']) - np.pi
    sdss_dec = np.radians(sdss_plates['DEC'])
    
    desi_ra = np.radians(desi_main['TILERA']) - np.pi
    desi_dec = np.radians(desi_main['TILEDEC'])
    
    fig, axes = plt.subplots(1, 3, figsize=(24, 7), 
                             subplot_kw={'projection': 'mollweide'})
    
    # S-PLUS
    axes[0].scatter(splus_ra, splus_dec, s=8, alpha=0.6, c='red', 
                    rasterized=True, edgecolors='none')
    axes[0].set_title(f'S-PLUS iDR6\n{len(splus_fields)} fields', fontsize=16, pad=15)
    axes[0].grid(True, alpha=0.3)
    
    # SDSS/BOSS
    axes[1].scatter(sdss_ra, sdss_dec, s=5, alpha=0.5, c='blue', 
                    rasterized=True, edgecolors='none')
    axes[1].set_title(f'SDSS/BOSS DR17\n{len(sdss_plates)} plates', fontsize=16, pad=15)
    axes[1].grid(True, alpha=0.3)
    
    # DESI
    axes[2].scatter(desi_ra, desi_dec, s=5, alpha=0.5, c='green', 
                    rasterized=True, edgecolors='none')
    axes[2].set_title(f'DESI Iron\n{len(desi_main)} tiles', fontsize=16, pad=15)
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved comparison to: {save_path}")
    
    return fig


def main():
    """Main execution"""
    # Load data
    splus_fields, sdss_plates, desi_main = load_data()
    
    # Create output directory
    output_dir = 'results/figures'
    os.makedirs(output_dir, exist_ok=True)
    
    # Create plots
    print("Creating footprint plots...\n")
    
    print("1. All-sky Mollweide projection...")
    fig1 = plot_mollweide(splus_fields, sdss_plates, desi_main,
                          save_path=os.path.join(output_dir, 'survey_footprints_mollweide.png'))
    
    print("2. Side-by-side comparison...")
    fig2 = plot_comparison(splus_fields, sdss_plates, desi_main,
                           save_path=os.path.join(output_dir, 'survey_footprints_comparison.png'))
    
    print("\nDone! Saved figures to:", output_dir)
    plt.show()


if __name__ == '__main__':
    main()
