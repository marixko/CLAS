import numpy as np
from astropy.stats import sigma_clip
from astropy.convolution import Gaussian1DKernel, convolve
from scipy.signal import medfilt

# Smoothing parameters
WINDOW_SIZE = 50   # Size of the sliding window in pixels
SIGMA       = 3    # Sigma threshold: pixels deviating more than 3σ are clipped


def smooth_with_sigma_clip(flux, window_size=50, sigma=3):
    """
    Smooth a spectrum by applying sigma clipping on the residuals.

    The algorithm works in these steps:

    1.  Pre-fill NaN pixels  — pixels flagged as bad would otherwise
        propagate into the median filter, so we first interpolate over them.

    2.  Initial smooth estimate (median filter)  — a median filter scans
        a window of 'window_size' pixels and replaces each pixel with the
        *median* of its neighbours. This gives a robust smooth continuum
        that is insensitive to sharp spikes.

    3.  Residuals = flux - smooth_estimate
        These residuals capture the high-frequency noise around the trend.

    4.  Sigma clipping on the residuals — astropy's sigma_clip identifies
        pixels whose residual deviates from the median by more than
        'sigma' standard deviations and marks them as outliers. In a
        spectrum these outliers are typically cosmic-ray hits or very
        noisy pixels.

    5.  Mask & interpolate — outlier pixels are replaced by linearly
        interpolated values from their (clean) neighbours.

    6.  Gaussian smoothing — a Gaussian kernel is convolved with the
        cleaned flux to produce the final smooth spectrum. The Gaussian
        acts as a low-pass filter: it retains broad spectral features
        (continuum, broad emission lines) while suppressing pixel-to-pixel
        noise.

    Parameters
    ----------
    flux        : 1-D numpy array — the raw flux values
    window_size : int — width of the median filter window in pixels
    sigma       : float — outlier rejection threshold in units of σ

    Returns
    -------
    smoothed     : 1-D numpy array — the smoothed flux
    outlier_mask : 1-D boolean array — True where a pixel was clipped
    """

    flux = np.array(flux, dtype=float)
    n    = len(flux)
    x    = np.arange(n)

    # ---- Step 1: interpolate over pre-existing NaN values ----
    nans = np.isnan(flux)
    if np.any(~nans):
        flux_filled = flux.copy()
        flux_filled[nans] = np.interp(x[nans], x[~nans], flux[~nans])
    else:
        # Edge case: if the entire spectrum is NaN, return zeros
        return np.zeros(n), np.ones(n, dtype=bool)

    # ---- Step 2: median filter as initial smooth estimate ----
    # medfilt requires an odd kernel size
    ks             = window_size if window_size % 2 == 1 else window_size + 1
    smooth_init    = medfilt(flux_filled, kernel_size=ks)

    # ---- Step 3: compute residuals ----
    residuals = flux_filled - smooth_init

    # ---- Step 4: sigma clip the residuals ----
    # maxiters=5 means the algorithm repeats up to 5 times, each time
    # recomputing the mean and std with the previously clipped pixels removed.
    clipped_residuals = sigma_clip(residuals, sigma=sigma, maxiters=5)
    outlier_mask      = np.asarray(clipped_residuals.mask, dtype=bool)

    # ---- Step 5: replace outliers with interpolated values ----
    valid = ~outlier_mask
    if valid.sum() > 1:
        flux_fixed = np.interp(x, x[valid], flux_filled[valid])
    else:
        flux_fixed = flux_filled.copy()

    # ---- Step 6: Gaussian convolution ----
    # stddev = window_size / 4 is a reasonable rule-of-thumb:
    # the Gaussian σ is one quarter of the median filter window.
    gauss_kernel = Gaussian1DKernel(stddev=window_size / 4)
    smoothed     = convolve(flux_fixed, gauss_kernel, boundary="extend")

    return smoothed, outlier_mask