# CLAS+ — Changing-Look AGN candidates from S-PLUS narrow-band photometry

Code and data tables for **CLAS+**, a catalog of changing-look AGN (CLAGN)
candidates built by comparing synthetic photometry from archival spectra with
the 12-band optical imaging of the [Southern Photometric Local Universe Survey
(S-PLUS)](https://www.splus.iag.usp.br/).

Nakazono et al., *CLAS+: A large catalog of Changing-Look AGN candidates
selected through S-PLUS narrow-band photometry*, ApJ (accepted),
[arXiv:2609.03232](https://arxiv.org/abs/2609.03232). See
[Citation](#citation).

## Idea

An archival optical spectrum (SDSS DR17, including BOSS/eBOSS, or DESI DR1) and
the S-PLUS photometry of the same quasar are taken at different epochs. If the
source changed look between those epochs, the spectrum convolved through the
S-PLUS filter curves ("synthetic photometry") disagrees with the photometry
actually measured by S-PLUS.

The pipeline quantifies that disagreement with a reduced χ², split into a
**narrow-band** term (the 7 S-PLUS narrow filters, sensitive to broad
emission-line changes) and a **broad-band** term (`u,g,r,i,z`, sensitive to
continuum changes). Candidates are selected above a reduced-χ² threshold of
**χ²_r > 15**; the sign of the flux change gives a photometric temporal
classification (`turn_on`, `intermediate`, `turn_off`).

Applied to a parent sample of **98,139 quasars**, the pipeline yields **3,554
strong CLAGN candidates** (3.6% of the parent sample, a fraction conditional on
the χ²_r > 15 criterion and *not* an intrinsic occurrence rate), of which 3,481
are not in existing CLAGN compilations. Among comparisons with a reliable
temporal classification, 40% are photometric turn-on, 41% intermediate, and
19% turn-off, with turn-on candidates becoming more common at higher redshift
within the selected sample.

A separate injection/recovery simulation estimates the detection efficiency —
`P(detected | z, Δmag, line-EW change, photometric noise)` — as a function of
redshift and event strength.

## Repository layout

| Path | Contents |
|---|---|
| `src/pipeline.py` | Main pipeline: retrieve spectra via SPARCL, convolve through S-PLUS filters, propagate errors, compute narrow/broad χ² against S-PLUS photometry, plot per-object SEDs. |
| `src/convolve_spectra_splus.py` | S-PLUS filter definitions, transmission-curve loading, spectrum→filter convolution, extraction of observed S-PLUS SEDs. |
| `src/utils/` | SPARCL/DESI/SDSS queries (`query.py`), Galactic extinction correction (`correct_extinction.py`, `sfdmap.py`), emission-line masking (`line_emission_mask.py`), sigma clipping, config loading. |
| `src/selection_effects/` | CLAGN detectability simulation: quasar SED models (`sed_model.py`), injection/recovery simulator (`simulator.py`), completeness maps and bias correction (`completeness.py`). |
| `src/plot_footprints.py` | S-PLUS iDR6 / SDSS-BOSS DR17 / DESI Iron survey-footprint figure. |
| `scripts/` | Batch drivers: chunked SPARCL retrieval (`run_chunked_splus.py`), PSF-photometry χ² matching (`run_match_psf_chi2.py`), signed/amplitude metric aggregation. |
| `notebooks/` | Analysis and paper figures — `final_analyses_clas.ipynb`, `paper_plots.ipynb`, `selection_effects.ipynb`, cross-match and literature-comparison notebooks, `format_file.ipynb` (data-table precision fix). |
| `config/` | `paths.json` written by `setup.py`; `config.json`. |

## Data tables

Released via Zenodo (DOI in the paper):

| File | Description |
|---|---|
| `CLAS.csv` | Consolidated candidate table (one row per spectrum–photometry match): coordinates, redshift, spectroscopic dataset and epoch, S-PLUS PSF photometry, χ² statistics (total / broad / narrow), consolidated photometric state (`turn_on` / `intermediate` / `turn_off`), temporal separation. |
| `CLAS_full.csv` | Pre-consolidation working table (~209k candidate-match rows) with signed delta/consistency metrics and per-merge `_x`/`_y` columns. |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r .venv/requirements.txt
python setup.py          # writes config/paths.json with absolute paths
```

Core dependencies: `numpy`, `pandas`, `scipy`, `matplotlib`, `astropy`,
`astroquery`, `pyarrow`, `scikit-learn`, plus the NOIRLab Data Lab
`sparclclient` / `datalab` clients for spectrum retrieval. SPARCL access to
SDSS-DR17 needs a (free) Data Lab login; set `SPARCL_EMAIL` /
`SPARCL_PASSWORD` or pass credentials to the pipeline functions.

Some paths in the scripts/notebooks still point at local data locations
(`/media/...`, `cl_agn_splus/`) and need adjusting for another machine.

## Usage

Per-object retrieval, convolution, χ² and plots from a dataframe with
`ra_splus` / `dec_splus` (and S-PLUS photometry columns):

```python
from src.pipeline import plot_spectra_from_dataframe

results = plot_spectra_from_dataframe(
    df_coords,
    figure_dir="results/figures",
    splus_aperture="psf",
    compare_splus=True,
)
```

Batch run over a parquet catalog:

```bash
python scripts/run_chunked_splus.py --help
python scripts/run_match_psf_chi2.py --help
```

Selection-effects simulation: see `notebooks/selection_effects.ipynb`, which
drives `src/selection_effects/`.

## Citation

If you use this code or the CLAS catalogs, please cite:

> Nakazono, L., Oliveira, L. L., Valença, R. R., Sánchez-Sáez, P.,
> Oliveira-Schwarz, G., Cardoso, N. M., O'Mill, A. L., Panda, S., Telles, E.,
> Demarco, R., Schoenell, W., Ribeiro, T., Kanaan, A., & Mendes de Oliveira, C.
> *CLAS+: A large catalog of Changing-Look AGN candidates selected through
> S-PLUS narrow-band photometry*, ApJ (accepted).
> [arXiv:2609.03232](https://arxiv.org/abs/2609.03232)

```bibtex
@article{Nakazono2026_CLAS,
  author        = {Nakazono, L. and Oliveira, L. L. and Valen\c{c}a, R. R. and
                   S\'anchez-S\'aez, P. and Oliveira-Schwarz, G. and Cardoso, N. M. and
                   O'Mill, A. L. and Panda, S. and Telles, E. and Demarco, R. and
                   Schoenell, W. and Ribeiro, T. and Kanaan, A. and Mendes de Oliveira, C.},
  title         = {{CLAS+: A large catalog of Changing-Look AGN candidates selected
                   through S-PLUS narrow-band photometry}},
  journal       = {The Astrophysical Journal (accepted)},
  year          = {2026},
  eprint        = {2609.03232},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.GA},
  doi           = {10.48550/arXiv.2609.03232},
  url           = {https://arxiv.org/abs/2609.03232}
}
```

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Lilianne Nakazono.
