"""
Quasar SED models for CLAGN selection-effects simulations.

Two implementations are provided:

QuasarSED (analytic)
    Power-law continuum (F_ν ∝ ν^α_ν) plus Gaussian broad emission lines.
    Fast, fully parametric.

TemplateQuasarSED (template-based)  ← default
    Hybrid template based on the SDSS quasar composite (Vanden Berk et al. 2001,
    AJ 122 549).  The optical segment (3500-9200 Å) uses the real SDSS spDR2-023
    QSO template; the UV segment (<3500 Å) is extended with a broken power-law
    continuum (αλ = -1.56 blueward of 5000 Å, αλ = +0.45 redward) plus the UV
    broad emission lines from Vanden Berk 2001 Table 2 (Lyα, NV, SiIV+OIV],
    CIV, HeII, CIII], MgII) as Gaussians.  The template pre-stores a smooth
    continuum fit (through line-free windows), giving explicit continuum and
    line-emission components needed for the perturbed() method.

Canonical emission lines used in the CLAGN paper
-------------------------------------------------
The five broad lines that are key to detecting state changes in S-PLUS narrow bands:

    Line     λ_rest (Å)   Typical BLR FWHM (km/s)   Typical EW (Å)
    -------- -----------  -----------------------   ---------------
    C IV     1549.06       5000                       30
    C III]   1908.73       4000                       25
    Mg II    2798.75       4000                       35
    Hβ       4862.68       5000                       50
    Hα       6564.61       5000                      200

References: Vanden Berk et al. 2001, AJ 122 549; Francis et al. 1991.
"""

from __future__ import annotations

import pathlib
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from typing import Sequence

# Template file path (generated on first use if missing)
_TEMPLATE_PATH = (
    pathlib.Path(__file__).parent.parent.parent
    / "data" / "templates" / "vandenberk2001_composite.csv"
)

__all__ = [
    "BROAD_LINES",
    "QuasarSED",
    "TemplateQuasarSED",
    "make_quasar_sed",
]

# ── Canonical broad emission lines ────────────────────────────────────────────

BROAD_LINES: dict[str, dict] = {
    "Halpha": {
        "lambda_rest": 6564.61,
        "ew_rest": 200.0,       # rest-frame EW in Angstroms
        "fwhm_kms": 5000.0,
    },
    "Hbeta": {
        "lambda_rest": 4862.68,
        "ew_rest": 50.0,
        "fwhm_kms": 5000.0,
    },
    "MgII": {
        "lambda_rest": 2798.75,
        "ew_rest": 35.0,
        "fwhm_kms": 4000.0,
    },
    "CIII]": {
        "lambda_rest": 1908.73,
        "ew_rest": 25.0,
        "fwhm_kms": 4000.0,
    },
    "CIV": {
        "lambda_rest": 1549.06,
        "ew_rest": 30.0,
        "fwhm_kms": 5000.0,
    },
}

# ── SED builder ───────────────────────────────────────────────────────────────

class QuasarSED:
    """
    Analytic quasar SED: power-law continuum + Gaussian broad emission lines.

    The SED is evaluated on a wavelength grid and stored as F_λ in arbitrary
    units.  It is anchored so that F_λ = 1.0 at `lambda_pivot` (rest frame).

    Parameters
    ----------
    alpha_lambda : float
        Power-law slope in F_λ ∝ λ^α_λ.  For F_ν ∝ ν^{-0.5} (standard
        quasar), α_λ = -1.5.  Default: -1.5.
    lambda_pivot : float
        Pivot wavelength for normalisation (Å, rest frame).  Default: 4000 Å.
    lines : dict or None
        Emission-line parameters, keyed by line name.  Each entry must have
        keys ``lambda_rest`` (Å), ``ew_rest`` (Å), ``fwhm_kms`` (km/s).
        Pass ``lines={}`` to suppress all lines.
        Default: the five canonical broad lines in ``BROAD_LINES``.
    host_fraction : float
        Fraction of the total flux contributed by a de-Vaucouleurs host galaxy
        with a flat (grey) SED.  Set 0 to suppress.  Default: 0.
    """

    def __init__(
        self,
        alpha_lambda: float = -1.5,
        lambda_pivot: float = 4000.0,
        lines: dict | None = None,
        host_fraction: float = 0.0,
    ) -> None:
        self.alpha_lambda = alpha_lambda
        self.lambda_pivot = lambda_pivot
        self.lines = BROAD_LINES.copy() if lines is None else dict(lines)
        self.host_fraction = float(host_fraction)

    # ── continuum ─────────────────────────────────────────────────────────────

    def continuum(self, wave_rest: np.ndarray) -> np.ndarray:
        """
        Power-law continuum F_λ normalised to 1 at ``lambda_pivot``.
        Host contamination is added as a flat component.

        Parameters
        ----------
        wave_rest : (N,) array
            Rest-frame wavelengths in Angstroms.

        Returns
        -------
        F_cont : (N,) array
        """
        lam = np.asarray(wave_rest, dtype=float)
        agn = (lam / self.lambda_pivot) ** self.alpha_lambda
        # Host: flat grey SED normalised at lambda_pivot
        total = (1.0 - self.host_fraction) * agn + self.host_fraction
        return total

    # ── emission lines ────────────────────────────────────────────────────────

    def emission_lines(self, wave_rest: np.ndarray) -> np.ndarray:
        """
        Sum of all emission lines as F_λ (units same as ``continuum``).

        Each line is a Gaussian with an amplitude chosen so that the
        equivalent width equals ``ew_rest`` relative to the local continuum.
        """
        lam = np.asarray(wave_rest, dtype=float)
        flux_lines = np.zeros_like(lam)

        for _name, lp in self.lines.items():
            lc = lp["lambda_rest"]
            ew = lp["ew_rest"]
            fwhm_kms = lp["fwhm_kms"]

            # Convert FWHM from km/s → Å at line centre
            c_kms = 2.997924e5  # km/s
            sigma_lambda = (fwhm_kms / c_kms) * lc / (2.0 * np.sqrt(2.0 * np.log(2.0)))

            # Amplitude from EW: EW = A * sqrt(2π) * σ / F_cont(lc)
            f_cont_at_line = self.continuum(np.array([lc]))[0]
            amplitude = (ew * f_cont_at_line) / (sigma_lambda * np.sqrt(2.0 * np.pi))

            flux_lines += amplitude * np.exp(-0.5 * ((lam - lc) / sigma_lambda) ** 2)

        return flux_lines

    # ── full SED ──────────────────────────────────────────────────────────────

    def flux(self, wave_rest: np.ndarray) -> np.ndarray:
        """Total rest-frame F_λ (continuum + emission lines)."""
        return self.continuum(wave_rest) + self.emission_lines(wave_rest)

    def flux_observed(self, wave_obs: np.ndarray, redshift: float) -> np.ndarray:
        """
        SED in the observer frame (F_λ_obs).

        F_λ_obs = F_λ_rest(λ_rest) / (1 + z)
        where λ_rest = λ_obs / (1 + z).

        The (1+z) factor converts the flux density from rest to observer frame
        (surface-brightness dimming + wavelength stretch).

        Parameters
        ----------
        wave_obs : (N,) array   Observer-frame wavelengths in Å.
        redshift : float

        Returns
        -------
        F_obs : (N,) array
        """
        z = float(redshift)
        wave_rest = np.asarray(wave_obs, dtype=float) / (1.0 + z)
        return self.flux(wave_rest) / (1.0 + z)

    # ── perturbation helpers ──────────────────────────────────────────────────

    def perturbed(
        self,
        delta_cont: float = 0.0,
        line_ew_scales: dict[str, float] | None = None,
    ) -> "QuasarSED":
        """
        Return a new QuasarSED with a rescaled continuum and/or emission lines.

        Parameters
        ----------
        delta_cont : float
            Change in continuum level in magnitudes (positive = brighter).
            The continuum amplitude is multiplied by 10^(delta_cont / 2.5).
        line_ew_scales : dict or None
            Mapping ``{line_name: scale_factor}`` for emission-line EW.
            Missing lines keep their original EW.

        Returns
        -------
        QuasarSED
        """
        cont_factor = 10.0 ** (delta_cont / 2.5)

        new_lines: dict[str, dict] = {}
        for name, lp in self.lines.items():
            scale = 1.0
            if line_ew_scales and name in line_ew_scales:
                scale = float(line_ew_scales[name])
            new_lines[name] = {**lp, "ew_rest": lp["ew_rest"] * scale * cont_factor}

        # Wrap in a new SED whose alpha still produces the same shape,
        # but with a different normalisation at the pivot.
        sed = QuasarSED(
            alpha_lambda=self.alpha_lambda,
            lambda_pivot=self.lambda_pivot,
            lines=new_lines,
            host_fraction=self.host_fraction,
        )
        # Override continuum to include the amplitude factor
        sed._cont_factor = cont_factor
        return sed

    def continuum(self, wave_rest: np.ndarray) -> np.ndarray:  # noqa: F811
        lam = np.asarray(wave_rest, dtype=float)
        factor = getattr(self, "_cont_factor", 1.0)
        agn = factor * (lam / self.lambda_pivot) ** self.alpha_lambda
        total = (1.0 - self.host_fraction) * agn + self.host_fraction
        return total




# ── Template-based SED ────────────────────────────────────────────────────────

def _generate_template(path: pathlib.Path) -> None:
    """Generate the Vanden Berk 2001 hybrid composite and save to *path*."""
    from astropy.io import fits
    import urllib.request

    C_KMS = 2.997924e5
    SDSS_URL = "https://classic.sdss.org/dr3/algorithms/spectemplates/spDR2-023.fit"
    SDSS_CACHE = pathlib.Path("/tmp/vdb_sdss.fits")

    if not SDSS_CACHE.exists():
        req = urllib.request.Request(SDSS_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            SDSS_CACHE.write_bytes(r.read())

    with fits.open(str(SDSS_CACHE)) as hdul:
        h = hdul[0].header
        coeff0, coeff1 = h["COEFF0"], h["COEFF1"]
        npix = h["NAXIS1"]
        w_sdss = 10.0 ** (coeff0 + coeff1 * np.arange(npix))
        f_sdss = hdul[0].data[0].astype(float)

    norm_idx = int(np.argmin(np.abs(w_sdss - 4200.0)))
    f_sdss_norm = f_sdss / f_sdss[norm_idx]

    ALPHA_LAM_UV, ALPHA_LAM_OPT = -1.56, 0.45
    LAM_BREAK, LAM_PIVOT = 5000.0, 4200.0

    def _pl(wave):
        lam = np.asarray(wave, dtype=float)
        return np.where(
            lam < LAM_BREAK,
            (lam / LAM_PIVOT) ** ALPHA_LAM_UV,
            (LAM_BREAK / LAM_PIVOT) ** ALPHA_LAM_UV * (lam / LAM_BREAK) ** ALPHA_LAM_OPT,
        )

    def _gauss(wave, lam_c, ew, fwhm_kms, fc):
        sig = (fwhm_kms / C_KMS) * lam_c / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        amp = ew * fc / (sig * np.sqrt(2.0 * np.pi))
        return amp * np.exp(-0.5 * ((wave - lam_c) / sig) ** 2)

    VDB_UV = [
        ("OVI+Lyb",    1033.0,  5.8, 4500.0),
        ("Lya",        1216.0, 83.4, 4855.0),
        ("NV",         1240.1,  6.2, 4775.0),
        ("SiIV+OIV]",  1396.7, 10.7, 5048.0),
        ("CIV",        1549.1, 26.6, 4820.0),
        ("HeII",       1640.0,  2.2, 4180.0),
        ("CIII]",      1908.7, 22.4, 3960.0),
        ("MgII",       2798.8, 29.3, 3690.0),
    ]

    w_uv = np.arange(600.0, 3501.0, 2.0)
    f_cont_uv = _pl(w_uv)
    f_lines_uv = np.zeros_like(w_uv)
    for _nm, lam_c, ew, fwhm in VDB_UV:
        if lam_c <= w_uv[-1]:
            f_lines_uv += _gauss(
                w_uv, lam_c, ew, fwhm,
                float(np.interp(lam_c, w_uv, f_cont_uv))
            )
    for lam_c, sig, ew_approx in [(2500.0, 300.0, 18.0), (3050.0, 200.0, 10.0)]:
        fc_val = float(np.interp(lam_c, w_uv, f_cont_uv))
        amp = ew_approx * fc_val / (sig * np.sqrt(2.0 * np.pi))
        f_lines_uv += amp * np.exp(-0.5 * ((w_uv - lam_c) / sig) ** 2)
    f_uv_total = f_cont_uv + f_lines_uv

    STITCH, BLEND = 3500.0, 100.0
    rescale = float(np.interp(STITCH, w_uv, f_uv_total)) / float(
        np.interp(STITCH, w_sdss, f_sdss_norm)
    )
    f_opt = f_sdss_norm * rescale

    w_grid = np.arange(620.0, 9201.0, 2.0)
    alpha = np.clip((w_grid - (STITCH - BLEND / 2.0)) / BLEND, 0.0, 1.0)
    f_total = (
        (1.0 - alpha) * np.interp(w_grid, w_uv,  f_uv_total, left=0.0, right=0.0)
        + alpha       * np.interp(w_grid, w_sdss, f_opt,      left=0.0, right=0.0)
    )

    valid = (w_grid >= 620.0) & (w_grid <= 9200.0) & (f_total > 0.0)
    w_all, f_tot = w_grid[valid], f_total[valid]

    CONT_WINDOWS = [
        (1280, 1295), (1440, 1465), (1695, 1715), (2190, 2220),
        (2665, 2695), (3020, 3080), (3250, 3300), (3800, 3850),
        (4200, 4230), (5080, 5100), (6000, 6040), (6800, 6900),
        (7100, 7200), (8050, 8150),
    ]
    mask = np.zeros(len(w_all), dtype=bool)
    for lo, hi in CONT_WINDOWS:
        mask |= (w_all >= lo) & (w_all <= hi)
    w_a, f_a = w_all[mask], f_tot[mask]
    bins = np.arange(w_a.min(), w_a.max() + 51, 50)
    w_bin, f_bin = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (w_a >= lo) & (w_a < hi)
        if m.sum() > 0:
            w_bin.append(float(np.median(w_a[m])))
            f_bin.append(float(np.median(f_a[m])))
    spl = UnivariateSpline(np.array(w_bin), np.array(f_bin), k=3, s=0.0, ext=3)
    f_cont_fit = np.clip(spl(w_all), 1e-10, None)

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "wave_ang":       w_all,
        "flux_total":     f_tot,
        "flux_continuum": f_cont_fit,
    }).to_csv(path, index=False)


_TEMPLATE_CACHE: dict[str, tuple] = {}


class TemplateQuasarSED:
    """
    Template-based quasar SED (Vanden Berk 2001 composite + UV extension).

    Covers 620-9200 AA rest-frame.  The stored continuum component allows
    ``perturbed()`` to scale continuum and emission lines independently.

    Parameters
    ----------
    template_path : str or Path or None
        CSV with columns ``wave_ang``, ``flux_total``, ``flux_continuum``.
        If *None*, uses the bundled template (generated automatically on first
        use if the file does not exist).
    """

    def __init__(
        self,
        template_path: "str | pathlib.Path | None" = None,
        *,
        _cont_factor: float = 1.0,
        _line_scale: float = 1.0,
        _wave: "np.ndarray | None" = None,
        _flux_cont: "np.ndarray | None" = None,
        _flux_lines: "np.ndarray | None" = None,
    ) -> None:
        if _wave is not None:
            self._wave       = _wave
            self._flux_cont  = _flux_cont
            self._flux_lines = _flux_lines
        else:
            path = pathlib.Path(template_path) if template_path else _TEMPLATE_PATH
            key  = str(path)
            if key not in _TEMPLATE_CACHE:
                if not path.exists():
                    _generate_template(path)
                df = pd.read_csv(path)
                wave       = df["wave_ang"].values.astype(float)
                flux_cont  = df["flux_continuum"].values.astype(float)
                flux_lines = np.maximum(
                    df["flux_total"].values.astype(float) - flux_cont, 0.0
                )
                _TEMPLATE_CACHE[key] = (wave, flux_cont, flux_lines)
            self._wave, self._flux_cont, self._flux_lines = _TEMPLATE_CACHE[key]
        self._cont_factor = float(_cont_factor)
        self._line_scale  = float(_line_scale)

    def continuum(self, wave_rest: np.ndarray) -> np.ndarray:
        """Interpolated continuum component."""
        lam = np.asarray(wave_rest, dtype=float)
        return self._cont_factor * np.interp(
            lam, self._wave, self._flux_cont, left=0.0, right=0.0
        )

    def flux(self, wave_rest: np.ndarray) -> np.ndarray:
        """Total rest-frame F_lambda (continuum + scaled emission lines)."""
        lam = np.asarray(wave_rest, dtype=float)
        f_c = self._cont_factor * np.interp(
            lam, self._wave, self._flux_cont, left=0.0, right=0.0
        )
        f_l = (self._line_scale * self._cont_factor) * np.interp(
            lam, self._wave, self._flux_lines, left=0.0, right=0.0
        )
        return f_c + f_l

    def flux_observed(self, wave_obs: np.ndarray, redshift: float) -> np.ndarray:
        """Observer-frame F_lambda_obs = F_lambda_rest(lambda_obs/(1+z)) / (1+z)."""
        z = float(redshift)
        return self.flux(np.asarray(wave_obs, dtype=float) / (1.0 + z)) / (1.0 + z)

    def perturbed(
        self,
        delta_cont: float = 0.0,
        line_ew_scales: "dict[str, float] | None" = None,
    ) -> "TemplateQuasarSED":
        """
        Return a new TemplateQuasarSED with rescaled continuum/lines.

        Parameters
        ----------
        delta_cont : float
            Continuum change in magnitudes (positive = brighter).
        line_ew_scales : dict or None
            Mean of values used as uniform line scale factor.
        """
        cont_factor = 10.0 ** (delta_cont / 2.5)
        line_scale = (
            float(np.mean(list(line_ew_scales.values()))) if line_ew_scales else 1.0
        )
        return TemplateQuasarSED(
            _cont_factor=self._cont_factor * cont_factor,
            _line_scale =self._line_scale  * line_scale,
            _wave       =self._wave,
            _flux_cont  =self._flux_cont,
            _flux_lines =self._flux_lines,
        )


# ── Convenience factory ────────────────────────────────────────────────────────

def make_quasar_sed(
    alpha_lambda: float = -1.5,
    lambda_pivot: float = 4000.0,
    lines: "dict | None" = None,
    host_fraction: float = 0.0,
    wave_rest: "np.ndarray | None" = None,
    use_template: bool = True,
) -> "tuple[QuasarSED | TemplateQuasarSED, np.ndarray | None, np.ndarray | None]":
    """
    Build a quasar SED and optionally evaluate it on a wavelength grid.

    Parameters
    ----------
    use_template : bool
        If *True* (default), return a :class:`TemplateQuasarSED`.
        ``alpha_lambda``, ``lambda_pivot``, ``lines``, ``host_fraction`` are
        ignored when *use_template=True*.
        If *False*, return the analytic :class:`QuasarSED`.

    Returns
    -------
    sed : QuasarSED or TemplateQuasarSED
    wave : (N,) array or None
    flux : (N,) array or None
    """
    if use_template:
        sed: "QuasarSED | TemplateQuasarSED" = TemplateQuasarSED()
    else:
        sed = QuasarSED(
            alpha_lambda=alpha_lambda,
            lambda_pivot=lambda_pivot,
            lines=lines,
            host_fraction=host_fraction,
        )
    if wave_rest is not None:
        w = np.asarray(wave_rest, dtype=float)
        return sed, w, sed.flux(w)
    return sed, None, None
