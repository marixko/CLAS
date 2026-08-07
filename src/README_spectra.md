# Spectra and SED Plotting Script

This script reads quasar data from a parquet file, queries SDSS spectra using astroquery, and plots them together with SPLUS photometric SED.

## Requirements

Install the required packages:

```bash
pip install pandas numpy matplotlib astropy astroquery pyarrow
```

Or use the requirements.txt file:

```bash
pip install -r requirements.txt
```

## Usage

Run the script:

```bash
python src/plot_spectra_sed.py
```

## Features

- **Load quasar data** from parquet file
- **Query SDSS spectra** using astroquery based on coordinates
- **Extract SPLUS photometry** from all 12 filters
- **Plot spectra and SED together** with automatic scaling
- **Process multiple objects** (default: first 5 objects)

## What the script does

1. Reads the parquet file containing quasar data
2. For each object:
   - Extracts RA, DEC, and redshift (if available)
   - Queries SDSS for spectroscopic data within 3 arcseconds
   - Extracts SPLUS photometry from 12 filters
   - Plots the SDSS spectrum and SPLUS photometric points together
   - Automatically scales the photometry to match the spectrum

## Customization

### Change number of objects to process

Edit line 267 in `plot_spectra_sed.py`:

```python
n_objects = min(5, len(df))  # Change 5 to desired number
```

### Change search radius

Edit line 40 in `plot_spectra_sed.py`:

```python
def query_sdss_spectrum(ra, dec, radius=3.0):  # Change radius in arcseconds
```

### Save figures instead of displaying

Uncomment and modify the save_path parameter in the `plot_spectrum_and_sed` call (around line 286):

```python
save_path = f'plots/object_{idx+1}.png'
plot_spectrum_and_sed(spectrum, splus_wave, splus_flux, splus_err,
                      ra, dec, redshift, save_path=save_path)
```

## Expected Output

For each object, the script will:
- Print progress information
- Query SDSS for spectra
- Extract SPLUS photometry
- Display a plot showing:
  - SDSS spectrum (black line)
  - SPLUS photometric points (red circles with error bars)
  - Object coordinates and redshift in the title

## SPLUS Filters

The script uses all 12 SPLUS filters with their central wavelengths:

| Filter | Wavelength (Å) |
|--------|----------------|
| uJAVA  | 3485          |
| F0378  | 3770          |
| F0395  | 3940          |
| F0410  | 4094          |
| F0430  | 4292          |
| gSDSS  | 4751          |
| F0515  | 5133          |
| rSDSS  | 6258          |
| F0660  | 6614          |
| iSDSS  | 7690          |
| F0861  | 8611          |
| zSDSS  | 8831          |
