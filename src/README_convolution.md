# Spectrum Convolution and SED Distance Analysis

This script convolves SDSS spectra through SPLUS filters, calculates distances between the convolved synthetic SED and observed SPLUS photometry, and creates comprehensive visualizations.

## Features

- **Convolve spectra through SPLUS filters**: Uses actual filter transmission curves from `data/filters/` to synthesize photometry
- **Calculate distances**: Computes reduced χ² between synthetic and observed SEDs
- **Automatic scaling**: Finds best-fit scale factor to match observed photometry
- **Residual analysis**: Shows normalized residuals for each filter
- **Statistical summary**: Histogram of distances across all objects
- **Multiple distance metrics**: Chi-square, Euclidean, or fractional difference

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

Required packages: pandas, numpy, matplotlib, astropy, astroquery, scipy, pyarrow

## Usage

Run the script:

```bash
python src/convolve_spectra_splus.py
```

## Configuration

Edit the main() function (around line 475) to customize:

```python
distance_method = 'chi2'  # Options: 'chi2', 'euclidean', 'fractional'
n_objects = 50           # Number of objects to process
n_plot_examples = 5       # Number of example plots to show
```

## What the Script Does

### 1. Spectrum Convolution

For each SDSS spectrum:
- Loads actual filter transmission curves from CSV files in `data/filters/`
- Interpolates transmission curves to match spectrum wavelength grid
- Convolves the spectrum through each filter using the actual transmission profile
- Computes synthetic photometry

### 2. Distance Calculation

Compares synthetic and observed photometry:
- **Chi-square**: `χ²_red = Σ[(obs - scale*conv)² / σ²] / N`
- **Euclidean**: `d = √[Σ(obs - scale*conv)²]`
- **Fractional**: `d = mean(|obs - scale*conv| / obs)`

Finds optimal scale factor: `scale = Σ(obs*conv/σ²) / Σ(conv²/σ²)`

### 3. Visualizations

Creates two types of plots:

#### A. Individual Object Plots
- **Top panel**: Spectrum with both convolved SED (blue squares) and observed SED (red circles)
- **Bottom panel**: Normalized residuals showing (Observed - Convolved) / σ
- Shows χ²_red and scale factor in title

#### B. Distance Histogram
- Distribution of distances across all objects
- Mean and median lines
- Summary statistics box

## Output

### Console Output
```
Loading data...
Loaded N quasars from [path]
Using columns: RA=..., DEC=..., Z=...

Processing 50 objects...
[1/50] RA=123.4567, DEC=45.6789 - χ²_red=1.23
[2/50] RA=234.5678, DEC=56.7890 - No spectrum
...

Successfully processed 45 objects

SUMMARY STATISTICS
Distance method: chi2
Number of objects: 45
Mean distance: 2.456
Median distance: 1.823
Std distance: 1.234
Min distance: 0.567
Max distance: 8.901
```

### Plots
1. **Histogram**: Distribution of χ² values showing overall SED matching quality
2. **Example plots** (5 by default): Detailed comparison for individual objects

## Filter Transmission Curves

The script uses actual SPLUS filter transmission curves loaded from CSV files in `data/filters/`:

| Filter | File         | Description         |
|--------|--------------|---------------------|
| uJAVA  | uJAVA.csv    | u-band (JAVA)       |
| F0378  | J0378.csv    | Narrow-band 378 nm  |
| F0395  | J0395.csv    | Narrow-band 395 nm  |
| F0410  | J0410.csv    | Narrow-band 410 nm  |
| F0430  | J0430.csv    | Narrow-band 430 nm  |
| gSDSS  | gSDSS.csv    | g-band (SDSS)       |
| F0515  | J0515.csv    | Narrow-band 515 nm  |
| rSDSS  | rSDSS.csv    | r-band (SDSS)       |
| F0660  | J0660.csv    | Narrow-band 660 nm  |
| iSDSS  | iSDSS.csv    | i-band (SDSS)       |
| F0861  | J0861.csv    | Narrow-band 861 nm  |
| zSDSS  | zSDSS.csv    | z-band (SDSS)       |

Each CSV file contains three columns:
- `wavelength`: Wavelength in Angstroms
- `transmittance`: Filter transmission (0-1)
- `std`: Standard deviation of transmission

## Interpretation

### Good Matches (χ²_red ≈ 1)
- Synthetic photometry matches observations within errors
- Spectrum and photometry are consistent
- Reliable spectrophotometric calibration

### Poor Matches (χ²_red >> 1)
- Systematic differences between spectrum and photometry
- Possible causes:
  - Calibration issues
  - Variability between spectroscopic and photometric epochs
  - Different apertures (fiber vs image)
  - Host galaxy contamination in photometry

## Saving Figures

To save plots instead of displaying, modify the plotting calls:

```python
# In main(), around line 540:
plot_distance_histogram(distances, method=distance_method, 
                       save_path='results/distance_histogram.png')

# Around line 550:
plot_spectrum_with_seds(..., save_path=f'results/example_{i+1}.png')
```

## Advanced Usage

### Custom Filter Profiles

To add custom filters:
1. Create a CSV file with columns: `wavelength`, `transmittance`, `std`
2. Place it in `data/filters/`
3. Add entry to SPLUS_FILTERS dictionary (line 20):

```python
SPLUS_FILTERS = {
    'custom_filter': 'custom_filter.csv',
    ...
}
```

### Different Distance Metrics

Try different metrics to understand SED matching:
- `chi2`: Statistical goodness-of-fit (recommended)
- `euclidean`: Total flux difference
- `fractional`: Average relative difference

## Troubleshooting

**No spectra found**: Increase search radius in `query_sdss_spectrum()` (line 239)

**Too few filters matched**: Check column names in parquet file with first script

**Large χ² values**: Expected for some objects due to calibration or variability issues

**Memory issues**: Reduce `n_objects` parameter
