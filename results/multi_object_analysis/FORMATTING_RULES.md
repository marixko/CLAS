# Data table formatting rules

`CLAS_formatted.csv` and `CLAS_full_formatted.csv` are precision-corrected
versions of `CLAS.csv` and `CLAS_full.csv`, produced by
[`notebooks/format_file.ipynb`](../../notebooks/format_file.ipynb) in
response to a referee comment on the submitted data table:

> The significance of the measurements reported in the submitted data table
> far exceeds the uncertainties given for those values. Please round all
> newly reported values to an appropriate number of significant digits.
>
> Some examples: the MJDs are given to one part in 10^-12, but the actual
> observation dates, as listed in the ISO 8601 formats, are valid to only
> 10^-3 seconds or 10^-7 days. Further magnitudes are given to one part in
> 10^-13, which I would guess is about 10 orders of magnitude too precise.
>
> Separately, if you are reporting data published elsewhere, please
> *truncate* the replicated values to an appropriate significance. Repeating
> already published data at excess precision only makes the final data file
> larger while rounding published data might suggest the values have been
> changed in some way from the original ones.

## Two rules, applied by provenance

Every numeric column falls into one of two buckets, and is fixed up
differently depending on which:

| Provenance | Rule | Why |
|---|---|---|
| Copied verbatim from an external, already-published catalog (DESI-DR1 astrometry/redshift, S-PLUS PSF photometry) | **Truncate** — chop digits off, never round up/down | Rounding a published number could make it look like the value itself changed |
| Computed by this pipeline (chi-squared statistics, delta/consistency metrics, MJD conversions, etc.) | **Round** — standard rounding to a precision that matches actual significance | These are our own numbers; there's no "original" to preserve |

Both operations are implemented in the notebook as pure decimal-place (or
significant-figure) operations, applied per column with `pandas.Series.apply`
— no value is ever modified for any reason other than dropping excess
precision (see `truncate_to_decimals`, `round_to_decimals`,
`round_to_sigfigs`, `truncate_value_to_error` in the notebook).

### Deriving precision from a paired uncertainty

Where a value has an accompanying uncertainty column (photometry + its
error), the number of decimal places is derived **from the uncertainty**
itself, rounded to 2 significant figures, rather than a single fixed decimal
count for the whole column. This matters because e.g. `err_mag_psf_*` spans
~0.004–6.7 mag across bands/objects — a fixed "3 decimals for every
magnitude" rule would be needlessly precise for the faint/uncertain end and
still too coarse for nothing in particular. Both the value and its
uncertainty are then truncated to that same decimal place (since both come
straight from the S-PLUS catalog).

A `MAX_DECIMALS = 10` ceiling guards this against a handful of rows in
`CLAS_full.csv` that carry sentinel-like ~1e-29 "uncertainties" from failed
fits, which would otherwise imply 30+ decimal places of precision.

### Significant-figure rounding for computed statistics

Chi-squared and delta/consistency statistics have no natural "decimal
places" — their values range from ~1e-9 to ~1e57 (the latter are
failed-fit sentinels in `CLAS_full.csv`). These are rounded to a fixed
number of *significant figures* instead, by operating directly on the
value's decimal exponent, so the rule scales correctly regardless of
magnitude without needing arbitrary-precision arithmetic.

### MJD precision matches its paired ISO 8601 string

Rather than a blanket MJD precision, each MJD column is rounded to match
whatever precision its paired ISO 8601 date-time string actually encodes:
a date-only string (`YYYY-MM-DD`, no time-of-day) implies whole-day
precision; a string with millisecond time-of-day implies ~1e-7 day
precision (the referee's own estimate, and consistent with the ~1e-8 day
value of 1 ms).

## `CLAS.csv` → `CLAS_formatted.csv`

| Column(s) | Rule | Precision |
|---|---|---|
| `ra`, `dec` | truncate | 6 decimal degrees |
| `redshift` | truncate | 4 decimal places |
| `mag_psf_*` (12 bands) | truncate | matched to paired `err_mag_psf_*` (2 sig figs on the error) |
| `err_mag_psf_*` (12 bands) | truncate | same decimal place as its paired `mag_psf_*` |
| `chi2_red`, `chi2_red_broad`, `chi2_red_broad.1`\*, `chi2_red_narrow` | round | 3 significant figures |
| `fwhm_n_det` | round | 3 significant figures |
| `spectrum_obsdate_mjd` | round | 0 decimals (whole days — `spectrum_obsdate` is date-only) |
| `splus_obsdate_mjd` | round | 7 decimals (`splus_obsdate` has millisecond time-of-day) |

\* `chi2_red_broad` is duplicated verbatim in the source CSV header
(pandas reads the second copy as `chi2_red_broad.1`). Both copies are
rounded identically here; the duplicate itself is flagged but not removed,
since dropping a column is a structural change outside the scope of this
precision fix.

Untouched: `dataset`, `dof`, `dof_broad`, `dof_narrow`, `splus_id`,
`flags_det`, `temporal_distance_days`, `state_consolidated`,
`n_unique_spectra`, `spectrum_obsdate`, `splus_obsdate` (identifiers,
integer counts/flags, categorical strings, and ISO date strings — nothing to
round).

**Result: 3.18 MB → 1.64 MB (48.5% smaller).**

## `CLAS_full.csv` → `CLAS_full_formatted.csv`

This is the pre-consolidation working table (209k candidate-match rows vs.
5.5k in `CLAS.csv`, produced by merging the S-PLUS crossmatch twice — hence
the `_x`/`_y`-suffixed columns). Same rules, applied to both suffixed copies:

| Column(s) | Rule | Precision |
|---|---|---|
| `ra`, `ra_x`, `ra_y`, `dec`, `dec_x`, `dec_y` | truncate | 6 decimal degrees |
| `z_x`, `z_y` | truncate | 4 decimal places |
| `mag_psf_*_x`, `mag_psf_*_y` (12 bands each) | truncate | matched to paired `err_mag_psf_*_x`/`_y` |
| `err_mag_psf_*_x`, `err_mag_psf_*_y` (12 bands each) | truncate | same decimal place as its paired magnitude |
| `chi2`, `chi2_red`, `chi2_broad`, `chi2_red_broad`, `chi2_narrow`, `chi2_red_narrow` | round | 3 significant figures |
| `delta_sum`, `delta_mean`, `delta_sum_broad`, `delta_mean_broad`, `delta_sum_narrow`, `delta_mean_narrow`, `delta_norm_sum`, `delta_norm_mean` | round | 3 significant figures |
| `delta_sign`, `delta_sign_narrow` | round | 0 decimals (already exactly ±1; guards against float noise) |
| `fwhm_n_det_x`, `fwhm_n_det_y` | round | 3 significant figures |
| `splus_obs_mjd` | round | 0 decimals (whole days — `splus_obsdate` in this file is date-only, unlike `CLAS.csv`) |

Untouched / not applicable:
- `obs_date`, `spectrum_obsdate`, `spectrum_mjd`, `delta_t_days` are **100%
  empty** in this file (0/209,062 non-null) — nothing to round.
- `idx`, `targetid`, `id_u`, `id_x`, `id_y`, `splus_obsdate`, `state_hint`,
  `temporal_order`, `state_temporal`, `status` (identifiers, ISO date
  string, categorical strings).
- `flags_r_x`, `flags_det_x`, `flags_r_x.1`, `flags_r_y`, `flags_det_y`,
  `flags_r_y.1` (integer flags).
- `ra_x`/`ra_y`/`ra` and `flags_r_x`/`flags_r_x.1` are duplicated columns
  from the merge — flagged here, not removed, same reasoning as
  `chi2_red_broad` above.

**Result: 219.83 MB → 104.25 MB (52.6% smaller).**

## Regenerating

Re-run [`notebooks/format_file.ipynb`](../../notebooks/format_file.ipynb)
top to bottom against the source `CLAS.csv` / `CLAS_full.csv` to regenerate
both `*_formatted.csv` files.
