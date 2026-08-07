#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.convolve_spectra_splus import SPLUS_FILTERS, load_filter_transmission
from src.pipeline import compare_to_splus, extract_observed_splus_sed


TRUNCATED_ARRAY_WARNING_EMITTED = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute chi-squared between DESI spectra in match_splus_desi_all_rows.csv "
            "and S-PLUS PSF photometry from a crossmatch table."
        )
    )
    parser.add_argument(
        "--match-path",
        default=str("/media/mariko/5c297089-59a3-4482-afa7-b22ac78723b3/data/SPLUS/DR6/crossmatch_qso_desi/query_chunks/match_splus_desi_all_rows_merged.parquet"),
        help="Path to match_splus_desi_all_rows.csv",
    )
    parser.add_argument(
        "--psf-path",
        default=str(PROJECT_ROOT / "data/processed/crossmatch_splus_concatenated_quasars_corrected.csv"),
        help="Path to S-PLUS table with PSF columns (CSV or Parquet)",
    )
    parser.add_argument(
        "--match-id-col",
        default="id_u",
        help="ID column in match file to join with PSF table",
    )
    parser.add_argument(
        "--psf-id-col",
        default="id",
        help="ID column in PSF file",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "results/multi_object_analysis/chi2_match_psf.csv"),
        help="Output CSV path",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of rows from match file for quick runs",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers for chi-squared computation",
    )
    return parser.parse_args()


def _read_table(
    path: Path,
    usecols: list[str] | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, usecols=usecols, nrows=nrows)
    if suffix in {".parquet", ".pq"}:
        try:
            table = pd.read_parquet(path, columns=usecols)
            if nrows is not None:
                table = table.head(nrows)
            return table
        except Exception as exc:
            print(
                f"Warning: Failed to read {path.name} as Parquet ({exc}). "
                "Falling back to CSV reader."
            )
            return pd.read_csv(path, usecols=usecols, nrows=nrows)
    raise ValueError(f"Unsupported file format: {path}")


def _get_columns(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return list(pd.read_csv(path, nrows=0).columns)
    if suffix in {".parquet", ".pq"}:
        try:
            pf = pq.ParquetFile(path)

            # Prefer logical pandas column names from parquet metadata.
            # For list-like columns, physical schema names can be generic
            # (e.g. repeated "element") even though pandas columns are
            # correctly named (e.g. flux_b, ivar_b, wave_b).
            meta = pf.metadata.metadata if pf.metadata is not None else None
            if meta and b"pandas" in meta:
                try:
                    pandas_meta = json.loads(meta[b"pandas"].decode("utf-8"))
                    cols = []
                    for c in pandas_meta.get("columns", []):
                        name = c.get("name")
                        if name is not None:
                            cols.append(name)
                    if cols:
                        return cols
                except Exception:
                    pass

            return pf.schema.names
        except Exception as exc:
            print(
                f"Warning: Failed to inspect {path.name} as Parquet ({exc}). "
                "Trying CSV header parsing instead."
            )
            return list(pd.read_csv(path, nrows=0).columns)
    raise ValueError(f"Unsupported file format: {path}")


def _parse_array(value) -> np.ndarray:
    global TRUNCATED_ARRAY_WARNING_EMITTED

    if isinstance(value, np.ndarray):
        return value.astype(float, copy=False)
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=float)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.array([], dtype=float)

    text = str(value).strip()
    if not text:
        return np.array([], dtype=float)

    if "..." in text:
        if not TRUNCATED_ARRAY_WARNING_EMITTED:
            print(
                "Warning: Found truncated spectrum array strings containing '...'. "
                "These rows are treated as missing_spectrum. "
                "Use a non-truncated source table for reliable narrow-band chi2."
            )
            TRUNCATED_ARRAY_WARNING_EMITTED = True
        return np.array([], dtype=float)

    numbers = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if not numbers:
        return np.array([], dtype=float)
    return np.asarray([float(token) for token in numbers], dtype=float)


def _combine_spectrum(row: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    waves: list[np.ndarray] = []
    fluxes: list[np.ndarray] = []
    ivars: list[np.ndarray] = []

    for arm in ("b", "r", "z"):
        wave = _parse_array(row.get(f"wave_{arm}"))
        flux = _parse_array(row.get(f"flux_{arm}"))
        ivar = _parse_array(row.get(f"ivar_{arm}"))

        if wave.size == 0 or flux.size == 0 or ivar.size == 0:
            continue

        n = min(wave.size, flux.size, ivar.size)
        if n == 0:
            continue
        wave = wave[:n]
        flux = flux[:n]
        ivar = ivar[:n]

        finite = np.isfinite(wave) & np.isfinite(flux) & np.isfinite(ivar)
        if not np.any(finite):
            continue

        waves.append(wave[finite])
        fluxes.append(flux[finite])
        ivars.append(ivar[finite])

    if not waves:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
        )

    wave_all = np.concatenate(waves)
    flux_all = np.concatenate(fluxes)
    ivar_all = np.concatenate(ivars)

    order = np.argsort(wave_all)
    wave_all = wave_all[order]
    flux_all = flux_all[order]
    ivar_all = ivar_all[order]

    _, unique_idx = np.unique(wave_all, return_index=True)
    unique_idx = np.sort(unique_idx)

    return wave_all[unique_idx], flux_all[unique_idx], ivar_all[unique_idx]


def _find_psf_columns(columns: list[str]) -> list[str]:
    cols = []
    for col in columns:
        c = str(col).lower()
        if c.startswith("mag_psf_") or c.startswith("err_mag_psf_"):
            cols.append(col)
    return cols


def _normalize_join_key(series: pd.Series) -> pd.Series:
    normalized = series.astype("string").str.strip()
    normalized = normalized.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    return normalized


def _normalize_band_name(band: str) -> str:
    band = str(band).strip()
    lower = band.lower()
    if lower.startswith("j") and len(lower) > 1:
        return "J" + lower[1:]
    return lower


def _abmag_to_flambda(mag: float, mag_err: float, lambda_angstrom: float) -> tuple[float, float]:
    f_nu = 10 ** (-(mag + 48.6) / 2.5)
    err_nu = f_nu * (np.log(10) / 2.5) * mag_err
    c_angstrom = 2.998e18
    f_lambda = (f_nu * c_angstrom / (lambda_angstrom ** 2)) / 1e-17
    err_lambda = (err_nu * c_angstrom / (lambda_angstrom ** 2)) / 1e-17
    return f_lambda, err_lambda


def _extract_numeric(value) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)

    text = str(value).strip()
    if not text:
        return np.nan
    numbers = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if not numbers:
        return np.nan
    try:
        return float(numbers[0])
    except Exception:
        return np.nan


def _extract_spectrum_mjd(row: pd.Series) -> float:
    for key in ("mean_mjd", "mjd", "spec_mjd"):
        if key in row.index:
            mjd_val = _extract_numeric(row.get(key))
            if np.isfinite(mjd_val):
                return mjd_val
    return np.nan


def _mjd_to_datestr(mjd: float) -> str | None:
    if not np.isfinite(mjd):
        return None
    try:
        dt = pd.to_datetime(float(mjd) + 2400000.5, unit="D", origin="julian")
    except Exception:
        return None
    if pd.isna(dt):
        return None
    return dt.strftime("%Y-%m-%d")


def _extract_splus_field(row: pd.Series, id_col: str) -> str | None:
    """
    Extract S-PLUS field from various sources.
    Primary source: explicit field columns
    Fallback: Extract from id_u identifier:
      - SPLUS pattern: "i06n07s10000F1" -> n07s10
      - STRIPE82 pattern: "i06S82000900005" -> STRIPE82-0009
    Returns None if field cannot be extracted. Missing fields are skipped later.
    """
    for key in ("splus_field", "field", "FIELD"):
        if key in row.index:
            val = row.get(key)
            if pd.notna(val):
                field = str(val).strip().lower()
                if field:
                    return field

    obj_id = row.get(id_col, None)
    if pd.notna(obj_id):
        obj_id_str = str(obj_id).strip()
        
        # Check for STRIPE82 pattern: i06S82XXXXXXXXX
        # Extract field number: i06S82[XXXX]... -> stripe82-XXXX
        if "S82" in obj_id_str.upper():
            idx = obj_id_str.upper().index("S82")
            # After S82, take 4 digits for the field number
            after_s82 = obj_id_str[idx+3:]  # Skip "S82"
            if len(after_s82) >= 4 and after_s82[:4].isdigit():
                field_num = after_s82[:4]
                field = f"stripe82-{field_num}".lower()
                return field

        # Check for SPLUS pattern: i06n##s####... -> n##s##
        if obj_id_str.lower().startswith("i06n") and len(obj_id_str) >= 9:
            field = obj_id_str[3:9].lower()
            if re.fullmatch(r"n\d{2}s\d{2}", field):
                return field

    return None


def _base_result(idx: int, row: pd.Series, id_col: str, status: str) -> dict:
    return {
        "idx": idx,
        "targetid": row.get("targetid", np.nan),
        "id_u": row.get(id_col, np.nan),
        "ra": row.get("ra", np.nan),
        "dec": row.get("dec", np.nan),
        "obs_date": row.get("obs_date", np.nan),
        "spectrum_obsdate": np.nan,
        "splus_obsdate": np.nan,
        "chi2": np.nan,
        "dof": 0,
        "chi2_red": np.nan,
        "chi2_broad": np.nan,
        "dof_broad": 0,
        "chi2_red_broad": np.nan,
        "chi2_narrow": np.nan,
        "dof_narrow": 0,
        "chi2_red_narrow": np.nan,
        "delta_sum": np.nan,
        "delta_mean": np.nan,
        "delta_sum_broad": np.nan,
        "delta_mean_broad": np.nan,
        "delta_sum_narrow": np.nan,
        "delta_mean_narrow": np.nan,
        "delta_norm_sum": np.nan,
        "delta_norm_mean": np.nan,
        "delta_sign": np.nan,
        "delta_sign_narrow": np.nan,
        "state_hint": "unknown",
        "spectrum_mjd": np.nan,
        "splus_obs_mjd": np.nan,
        "delta_t_days": np.nan,
        "temporal_order": "unknown",
        "state_temporal": "unknown",
        "status": status,
    }


def _compute_row_result(
    idx: int,
    row_dict: dict,
    match_id_col: str,
    splus_filters: dict,
    central_map: dict,
    narrow_band_names: set,
    broad_band_names: set,
    splus_field_to_mjd: dict,
) -> dict:
    row = pd.Series(row_dict)
    wave, flux, ivar = _combine_spectrum(row)
    if wave.size == 0:
        return _base_result(idx, row, match_id_col, "missing_spectrum")

    try:
        mag_values, mag_errors = extract_observed_splus_sed(
            row,
            output="AB",
            aperture="psf",
        )
    except Exception:
        mag_values, mag_errors = {}, {}

    splus_fluxes = {}
    splus_errors = {}
    for band_raw, mag in mag_values.items():
        band = _normalize_band_name(band_raw)
        err_mag = mag_errors.get(band_raw, np.nan)
        lambda_angstrom = central_map.get(band, np.nan)
        if not (np.isfinite(mag) and np.isfinite(err_mag) and np.isfinite(lambda_angstrom)):
            continue
        flux_lambda, err_lambda = _abmag_to_flambda(float(mag), float(err_mag), float(lambda_angstrom))
        splus_fluxes[band] = flux_lambda
        splus_errors[band] = err_lambda

    valid_bands = {
        band: splus_filters[band]
        for band in splus_filters
        if (
            band in splus_fluxes
            and band in splus_errors
            and np.isfinite(splus_fluxes[band])
            and np.isfinite(splus_errors[band])
        )
    }

    if not valid_bands:
        return _base_result(idx, row, match_id_col, "missing_psf")

    filtered_fluxes = {band: splus_fluxes[band] for band in valid_bands}
    filtered_errors = {band: splus_errors[band] for band in valid_bands}
    comp_results, chi2, dof = compare_to_splus(
        wave,
        flux,
        ivar,
        valid_bands,
        filtered_fluxes,
        filtered_errors,
        R=None,
    )

    chi2_narrow = 0.0
    dof_narrow = 0
    chi2_broad = 0.0
    dof_broad = 0

    delta_sum = 0.0
    delta_sum_broad = 0.0
    delta_sum_narrow = 0.0
    delta_norm_sum = 0.0
    n_delta = 0
    n_delta_broad = 0
    n_delta_narrow = 0
    n_delta_norm = 0

    for band_name, band_result in comp_results.items():
        f_spec = band_result.get("F_spec", np.nan)
        f_obs = band_result.get("F_obs", np.nan)
        err_spec = band_result.get("err_spec", np.nan)
        err_obs = band_result.get("err_obs", np.nan)

        if np.isfinite(f_spec) and np.isfinite(f_obs):
            delta = f_spec - f_obs
            delta_sum += delta
            n_delta += 1

            if band_name in narrow_band_names:
                delta_sum_narrow += delta
                n_delta_narrow += 1
            if band_name in broad_band_names:
                delta_sum_broad += delta
                n_delta_broad += 1

            var_tot = err_spec**2 + err_obs**2
            if np.isfinite(var_tot) and var_tot > 0:
                delta_norm_sum += delta / np.sqrt(var_tot)
                n_delta_norm += 1

        band_chi2 = band_result.get("chi2", np.nan)
        if not np.isfinite(band_chi2):
            continue
        if band_name in narrow_band_names:
            chi2_narrow += band_chi2
            dof_narrow += 1
        if band_name in broad_band_names:
            chi2_broad += band_chi2
            dof_broad += 1

    result = _base_result(idx, row, match_id_col, "ok" if dof > 0 else "no_valid_bands")

    if n_delta > 0:
        delta_sign = float(np.sign(delta_sum))
    else:
        delta_sign = np.nan

    delta_sign_narrow = float(np.sign(delta_sum_narrow)) if n_delta_narrow > 0 else np.nan

    spectrum_mjd = _extract_spectrum_mjd(row)
    splus_field = _extract_splus_field(row, match_id_col)
    splus_obs_mjd = splus_field_to_mjd.get(splus_field, np.nan) if splus_field else np.nan
    spectrum_obsdate = _mjd_to_datestr(spectrum_mjd)
    splus_obsdate = _mjd_to_datestr(splus_obs_mjd)

    delta_t_days = np.nan
    temporal_order = "unknown"
    state_hint = "unknown"
    state_temporal = "unknown"
    
    if np.isfinite(spectrum_mjd) and np.isfinite(splus_obs_mjd):
        delta_t_days = float(spectrum_mjd - splus_obs_mjd)
        if delta_t_days > 0:
            temporal_order = "spectrum_after_splus"
        elif delta_t_days < 0:
            temporal_order = "spectrum_before_splus"
        else:
            temporal_order = "same_epoch"

        if n_delta > 0 and np.isfinite(delta_sum):
            # Spectrum observed AFTER S-PLUS: positive delta_sum means turn-on (got brighter)
            if delta_t_days > 0:
                state_hint = "turn-on" if delta_sum > 0 else ("turn-off" if delta_sum < 0 else "neutral")
                state_temporal = state_hint
            # Spectrum observed BEFORE S-PLUS: positive delta_sum means turn-off (got dimmer after)
            elif delta_t_days < 0:
                state_hint = "turn-off" if delta_sum > 0 else ("turn-on" if delta_sum < 0 else "neutral")
                state_temporal = state_hint
            else:
                state_hint = "neutral"
                state_temporal = "neutral"
    elif n_delta > 0 and np.isfinite(delta_sum):
        # Fallback: if we don't have temporal info, at least set state_hint based on sign
        state_hint = "turn-on" if delta_sum > 0 else ("turn-off" if delta_sum < 0 else "neutral")

    result.update(
        {
            "chi2": float(chi2) if np.isfinite(chi2) else np.nan,
            "dof": int(dof),
            "chi2_red": (float(chi2) / int(dof)) if dof > 0 else np.nan,
            "chi2_broad": chi2_broad,
            "dof_broad": dof_broad,
            "chi2_red_broad": (chi2_broad / dof_broad) if dof_broad > 0 else np.nan,
            "chi2_narrow": chi2_narrow,
            "dof_narrow": dof_narrow,
            "chi2_red_narrow": (chi2_narrow / dof_narrow) if dof_narrow > 0 else np.nan,
            "delta_sum": delta_sum if n_delta > 0 else np.nan,
            "delta_mean": (delta_sum / n_delta) if n_delta > 0 else np.nan,
            "delta_sum_broad": delta_sum_broad if n_delta_broad > 0 else np.nan,
            "delta_mean_broad": (delta_sum_broad / n_delta_broad) if n_delta_broad > 0 else np.nan,
            "delta_sum_narrow": delta_sum_narrow if n_delta_narrow > 0 else np.nan,
            "delta_mean_narrow": (delta_sum_narrow / n_delta_narrow) if n_delta_narrow > 0 else np.nan,
            "delta_norm_sum": delta_norm_sum if n_delta_norm > 0 else np.nan,
            "delta_norm_mean": (delta_norm_sum / n_delta_norm) if n_delta_norm > 0 else np.nan,
            "delta_sign": delta_sign,
            "delta_sign_narrow": delta_sign_narrow,
            "state_hint": state_hint,
            "spectrum_mjd": spectrum_mjd,
            "splus_obs_mjd": splus_obs_mjd,
            "spectrum_obsdate": spectrum_obsdate,
            "splus_obsdate": splus_obsdate,
            "delta_t_days": delta_t_days,
            "temporal_order": temporal_order,
            "state_temporal": state_temporal,
        }
    )
    return result


def main() -> None:
    args = parse_args()
    workers = max(1, int(args.workers))

    match_path = Path(args.match_path)
    psf_path = Path(args.psf_path)
    output_path = Path(args.output)

    if not match_path.exists():
        raise FileNotFoundError(f"Match file not found: {match_path}")
    if not psf_path.exists():
        raise FileNotFoundError(f"PSF file not found: {psf_path}")

    print(f"Reading match file: {match_path}")
    required_match_cols = {
        args.match_id_col,
        "targetid",
        "ra",
        "dec",
        "obs_date",
        "mean_mjd",
        "mjd",
        "spec_mjd",
        "splus_field",
        "field",
        "FIELD",
        "wave_b",
        "wave_r",
        "wave_z",
        "flux_b",
        "flux_r",
        "flux_z",
        "ivar_b",
        "ivar_r",
        "ivar_z",
    }

    try:
        match_columns = _get_columns(match_path)
        match_usecols = [c for c in match_columns if c in required_match_cols]
        if args.match_id_col not in match_usecols:
            match_usecols.append(args.match_id_col)
        match_df = _read_table(match_path, usecols=match_usecols, nrows=args.limit)
    except Exception as exc:
        # Some merged parquet files may be corrupted/incomplete; fallback to chunk parquet files.
        if match_path.suffix.lower() in {".parquet", ".pq"} and "_merged" in match_path.stem:
            chunk_paths = sorted(match_path.parent.glob("match_splus_desi_query_*.parquet"))
            if not chunk_paths:
                raise RuntimeError(
                    f"Failed to load match file {match_path} and no chunk parquet files were found in {match_path.parent}"
                ) from exc

            print(
                f"Warning: Failed to load merged match file ({exc}). "
                f"Falling back to {len(chunk_paths)} chunk parquet files."
            )

            chunk_columns = _get_columns(chunk_paths[0])
            match_usecols = [c for c in chunk_columns if c in required_match_cols]
            if args.match_id_col not in match_usecols:
                match_usecols.append(args.match_id_col)

            frames = []
            remaining = args.limit
            for chunk_path in chunk_paths:
                nrows = remaining if remaining is not None else None
                chunk_df = _read_table(chunk_path, usecols=match_usecols, nrows=nrows)
                frames.append(chunk_df)
                if remaining is not None:
                    remaining -= len(chunk_df)
                    if remaining <= 0:
                        break

            if not frames:
                raise RuntimeError("Chunk fallback produced no rows for match table.")
            match_df = pd.concat(frames, ignore_index=True)
        else:
            raise
    if args.match_id_col not in match_df.columns:
        raise KeyError(
            f"Match ID column '{args.match_id_col}' not found in {match_path.name}"
        )

    expected_triplets = [
        ("wave_b", "flux_b", "ivar_b"),
        ("wave_r", "flux_r", "ivar_r"),
        ("wave_z", "flux_z", "ivar_z"),
        ("wavelength", "flux", "ivar"),
    ]
    has_spectrum_triplet = any(
        all(col in match_df.columns for col in triplet)
        for triplet in expected_triplets
    )
    if not has_spectrum_triplet:
        candidate_cols = [
            c
            for c in match_df.columns
            if any(tok in str(c).lower() for tok in ("wave", "flux", "ivar", "mjd", "obs"))
        ]
        raise ValueError(
            "No spectrum array columns found in match input. "
            "Expected at least one of: "
            "(wave_b, flux_b, ivar_b), (wave_r, flux_r, ivar_r), "
            "(wave_z, flux_z, ivar_z), or (wavelength, flux, ivar). "
            f"Columns found that look related: {candidate_cols}"
        )

    print(f"Inspecting PSF file schema: {psf_path}")
    psf_columns = _get_columns(psf_path)

    if args.psf_id_col not in psf_columns:
        raise KeyError(f"PSF ID column '{args.psf_id_col}' not found in {psf_path.name}")

    psf_mag_cols = _find_psf_columns(psf_columns)
    if not psf_mag_cols:
        raise ValueError(
            "No PSF magnitude columns found in PSF file. Expected columns like "
            "mag_psf_u / mag_psf_ujava and err_mag_psf_u / err_mag_psf_ujava."
        )

    psf_usecols = [args.psf_id_col] + psf_mag_cols
    print(f"Reading PSF file with {len(psf_usecols)} columns")
    psf_df = _read_table(psf_path, usecols=psf_usecols)

    match_df[args.match_id_col] = _normalize_join_key(match_df[args.match_id_col])
    psf_df[args.psf_id_col] = _normalize_join_key(psf_df[args.psf_id_col])

    merged = match_df.merge(
        psf_df,
        how="left",
        left_on=args.match_id_col,
        right_on=args.psf_id_col,
    )
    print(f"Merged rows: {len(merged)}")
    print(f"Workers: {workers}")

    splus_filters = {band: load_filter_transmission(band) for band in SPLUS_FILTERS.keys()}
    narrow_band_names = {band for band in splus_filters if str(band).startswith("J")}
    broad_band_names = {band for band in splus_filters if str(band).lower() in {"u", "g", "r", "i", "z"}}
    central_df = pd.read_csv(PROJECT_ROOT / "data/filters/central_wavelengths.csv")
    central_map = {
        _normalize_band_name(row["filter"]): float(row["central_wave"])
        for _, row in central_df.iterrows()
    }
    central_map.setdefault("u", central_map.get("ujava", np.nan))

    splus_field_to_mjd = {}
    idr6_info_path = PROJECT_ROOT / "data/idr6_individuals_info.csv"
    if idr6_info_path.exists():
        idr6_info = pd.read_csv(idr6_info_path, usecols=["field", "obsdate"])
        idr6_info["field"] = idr6_info["field"].astype(str).str.strip().str.lower()
        idr6_info["obsdate"] = pd.to_datetime(idr6_info["obsdate"], errors="coerce")
        idr6_info = idr6_info.dropna(subset=["field", "obsdate"])
        if not idr6_info.empty:
            earliest_dates = idr6_info.groupby("field")["obsdate"].min()
            for field_name, obs_date in earliest_dates.items():
                mjd = obs_date.to_julian_date() - 2400000.5
                if np.isfinite(mjd):
                    splus_field_to_mjd[str(field_name).strip().lower()] = float(mjd)

    rows = []
    records = merged.to_dict(orient="records")
    if workers == 1:
        for idx, record in enumerate(records):
            rows.append(
                _compute_row_result(
                    idx,
                    record,
                    args.match_id_col,
                    splus_filters,
                    central_map,
                    narrow_band_names,
                    broad_band_names,
                    splus_field_to_mjd,
                )
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _compute_row_result,
                    idx,
                    record,
                    args.match_id_col,
                    splus_filters,
                    central_map,
                    narrow_band_names,
                    broad_band_names,
                    splus_field_to_mjd,
                ): idx
                for idx, record in enumerate(records)
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                rows.append(future.result())
                if completed % 1000 == 0:
                    print(f"Processed {completed}/{len(records)} rows")

    rows.sort(key=lambda item: item["idx"])

    out_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)

    print(f"Saved chi-squared results: {output_path}")
    print(out_df["status"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
