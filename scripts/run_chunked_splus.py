#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from sparcl.client import SparclClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import retrieve_and_plot_spectra


def _normalize_obs_date(value) -> str | None:
    """Return a clean YYYY-MM-DD string or None."""
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, float) and np.isnan(value):
        return None
    s = str(value).strip()
    if not s or s.lower() in ("nan", "none", ""):
        return None
    # Keep only the date portion (drop time if present)
    return s[:10]


def compute_chi2_from_results_local(results):
    broad_bands = {"ujava", "u", "gsdss", "g", "rsdss", "r", "isdss", "i", "zsdss", "z"}
    narrow_bands = {"j0378", "j0395", "j0410", "j0430", "j0515", "j0660", "j0861"}
    rows = []

    for obj in results:
        idx = obj.get("idx")
        ra = obj.get("ra", np.nan)
        dec = obj.get("dec", np.nan)
        redshift = obj.get("redshift", np.nan)
        observed = obj.get("splus_observed", {}) or {}
        obs_flux = observed.get("flux", {}) or {}
        obs_err = observed.get("error", {}) or {}
        conv_all = obj.get("convolved_photometry", {}) or {}
        conv_err_all = obj.get("convolved_photometry_errors", {}) or {}
        spectra_meta = obj.get("spectra", {}) or {}

        for dataset, conv_flux in conv_all.items():
            spec_info = spectra_meta.get(dataset, {}) or {}
            obs_date = _normalize_obs_date(
                spec_info.get("obs_date", None) if isinstance(spec_info, dict) else None
            )
            conv_err = conv_err_all.get(dataset, {}) or {}
            chi2 = 0.0
            dof = 0
            chi2_broad = 0.0
            dof_broad = 0
            chi2_narrow = 0.0
            dof_narrow = 0

            for band, f_obs in obs_flux.items():
                f_spec = conv_flux.get(band, np.nan)
                e_obs = obs_err.get(band, np.nan)
                e_spec = conv_err.get(band, np.nan)
                if not (np.isfinite(f_obs) and np.isfinite(f_spec)):
                    continue
                if not (np.isfinite(e_obs) and np.isfinite(e_spec)):
                    continue

                var_tot = e_obs**2 + e_spec**2
                if not np.isfinite(var_tot) or var_tot <= 0:
                    continue

                chi2_term = (f_spec - f_obs) ** 2 / var_tot
                chi2 += chi2_term
                dof += 1

                band_norm = str(band).strip().lower()
                if band_norm in broad_bands:
                    chi2_broad += chi2_term
                    dof_broad += 1
                elif band_norm in narrow_bands:
                    chi2_narrow += chi2_term
                    dof_narrow += 1

            rows.append(
                {
                    "idx": idx,
                    "ra": ra,
                    "dec": dec,
                    "dataset": dataset,
                    "redshift": redshift,
                    "obs_date": obs_date,
                    "chi2": chi2,
                    "dof": dof,
                    "chi2_red": chi2 / dof if dof > 0 else np.nan,
                    "chi2_broad": chi2_broad,
                    "dof_broad": dof_broad,
                    "chi2_red_broad": chi2_broad / dof_broad if dof_broad > 0 else np.nan,
                    "chi2_narrow": chi2_narrow,
                    "dof_narrow": dof_narrow,
                    "chi2_red_narrow": chi2_narrow / dof_narrow if dof_narrow > 0 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def has_splus_observed_data(results):
    for obj in results:
        observed = obj.get("splus_observed", {}) or {}
        obs_flux = observed.get("flux", {}) or {}
        if any(np.isfinite(v) for v in obs_flux.values()):
            return True
    return False


def build_use_columns(data_path: str):
    bands = ["uJAVA", "J0378", "J0395", "J0410", "J0430", "gSDSS", "J0515", "rSDSS", "J0660", "iSDSS", "J0861", "zSDSS"]
    bands_lower = [b.lower() for b in bands]

    band_aliases = {
        "ujava": ["ujava", "u"],
        "j0378": ["j0378"],
        "j0395": ["j0395"],
        "j0410": ["j0410"],
        "j0430": ["j0430"],
        "gsdss": ["gsdss", "g"],
        "j0515": ["j0515"],
        "rsdss": ["rsdss", "r"],
        "j0660": ["j0660"],
        "isdss": ["isdss", "i"],
        "j0861": ["j0861"],
        "zsdss": ["zsdss", "z"],
    }

    mag_cols = sorted({f"mag_psf_{alias}" for b in bands_lower for alias in band_aliases.get(b, [b])})
    err_cols = sorted({f"err_mag_psf_{alias}" for b in bands_lower for alias in band_aliases.get(b, [b])})
    coord_cols = ["ra", "dec", "ra_splus", "dec_splus"]
    redshift_cols = ["redshift", "z", "zspec", "specz", "z_sdss", "z_desi", "guo_z"]

    schema_cols = set(pq.ParquetFile(data_path).schema.names)

    flag_cols = []
    flag_prefixes = ["flag_psf_", "flags_psf_", "flag_", "flags_"]
    for band in bands_lower:
        aliases = band_aliases.get(band, [band])
        for alias in aliases:
            for pref in flag_prefixes:
                candidate = f"{pref}{alias}"
                if candidate in schema_cols:
                    flag_cols.append(candidate)
                    break

    global_flag_candidates = ["flags_det", "flags_r"]
    global_flag_cols = [c for c in global_flag_candidates if c in schema_cols]

    requested_cols = coord_cols + redshift_cols + mag_cols + err_cols + flag_cols + global_flag_cols
    use_cols = [col for col in requested_cols if col in schema_cols]
    return use_cols


def parse_args():
    parser = argparse.ArgumentParser(description="Run chunked S-PLUS spectral processing outside Jupyter.")
    parser.add_argument(
        "--data-path",
        required=True,
        help="Parquet dataset path for cross-matched quasars.",
    )
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel worker threads per chunk.")
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument("--verbose", action="store_true", help="Enable detailed pipeline logs.")
    parser.add_argument("--no-save-figures", action="store_true", help="Disable PNG figure saving for faster runs.")
    parser.add_argument(
        "--chunk-out-dir",
        default=str(PROJECT_ROOT / "results/chunks/splus_quasars"),
    )
    parser.add_argument(
        "--chunk-fig-dir",
        default=str(PROJECT_ROOT / "results/figures/splus_quasars_chunked"),
    )
    parser.add_argument(
        "--temp-dir",
        default=None,
        help="Directory for cached spectra (.npz). Default: auto-detect /media/mariko/5*/spectra_cache.",
    )
    return parser.parse_args()


def resolve_default_temp_dir(cli_temp_dir: str | None) -> Path:
    if cli_temp_dir:
        return Path(cli_temp_dir)

    media_root = Path("/media/mariko")
    if media_root.exists():
        mounts = sorted([p for p in media_root.iterdir() if p.is_dir() and p.name.startswith("5")])
        if mounts:
            return mounts[0] / "spectra_cache"

    return PROJECT_ROOT / "tmp" / "spectra_cache"


def process_subchunk(
    df_subchunk: pd.DataFrame,
    temp_dir: str,
    figure_dir: str,
    verbose: bool,
    save_figures: bool,
):
    client = SparclClient(announcement=False, connect_timeout=30, read_timeout=60)
    client.login("marixko", 327240344)
    return retrieve_and_plot_spectra(
        df_subset=df_subchunk,
        client=client,
        temp_dir=temp_dir,
        save_figures=save_figures,
        figure_dir=figure_dir,
        show=False,
        prompt_for_login=False,
        store_spectra_arrays=False,
        verbose=verbose,
    )


def main():
    args = parse_args()

    data_path = args.data_path
    chunk_size = int(args.chunk_size)
    workers = max(1, int(args.workers))
    force_recompute = bool(args.force_recompute)
    verbose = bool(args.verbose)
    save_figures = not bool(args.no_save_figures)
    temp_dir = resolve_default_temp_dir(args.temp_dir)

    chunk_out_dir = Path(args.chunk_out_dir)
    chunk_fig_dir = Path(args.chunk_fig_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    chunk_out_dir.mkdir(parents=True, exist_ok=True)
    chunk_fig_dir.mkdir(parents=True, exist_ok=True)
    print(f"Spectra cache dir: {temp_dir}")
    print(f"Workers: {workers}")
    print(f"Save figures: {save_figures}")

    use_cols = build_use_columns(data_path)
    print(f"Using {len(use_cols)} columns from parquet schema")

    dataset = ds.dataset(data_path, format="parquet")
    scanner = dataset.scanner(columns=use_cols, batch_size=chunk_size)

    client = None
    if workers == 1:
        client = SparclClient(announcement=False, connect_timeout=30, read_timeout=60)

    start = 0
    processed_chunks = 0
    for batch in scanner.to_batches():
        df_chunk = batch.to_pandas()
        if df_chunk.empty:
            continue

        end = start + len(df_chunk)
        chunk_tag = f"{start:07d}_{end-1:07d}"
        result_file = chunk_out_dir / f"results_{chunk_tag}.pkl"
        chi2_file = chunk_out_dir / f"chi2_{chunk_tag}.csv"
        fig_dir_chunk = chunk_fig_dir / f"chunk_{chunk_tag}"

        if (not force_recompute) and result_file.exists():
            print(f"Skipping {chunk_tag}: existing results file found ({result_file.name})")
            start = end
            continue

        if (not force_recompute) and chi2_file.exists() and chi2_file.stat().st_size > 0:
            print(f"Using existing chi2 for {chunk_tag}")
            start = end
            continue

        rename_map = {}
        if "ra" in df_chunk.columns and "ra_splus" not in df_chunk.columns:
            rename_map["ra"] = "ra_splus"
        if "dec" in df_chunk.columns and "dec_splus" not in df_chunk.columns:
            rename_map["dec"] = "dec_splus"
        if rename_map:
            df_chunk = df_chunk.rename(columns=rename_map)

        print(f"Processing chunk {chunk_tag} ({len(df_chunk)} rows)")
        if workers == 1 or len(df_chunk) == 1:
            chunk_results = retrieve_and_plot_spectra(
                df_subset=df_chunk,
                client=client,
                temp_dir=str(temp_dir),
                save_figures=save_figures,
                figure_dir=str(fig_dir_chunk),
                show=False,
                prompt_for_login=False,
                store_spectra_arrays=False,
                verbose=verbose,
            )
        else:
            subframes = [sub for sub in np.array_split(df_chunk, workers) if not sub.empty]
            chunk_results = []
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = []
                for sub_idx, df_sub in enumerate(subframes):
                    sub_fig_dir = fig_dir_chunk / f"sub_{sub_idx:02d}"
                    sub_fig_dir.mkdir(parents=True, exist_ok=True)
                    futures.append(
                        executor.submit(
                            process_subchunk,
                            df_sub,
                            str(temp_dir),
                            str(sub_fig_dir),
                            verbose,
                            save_figures,
                        )
                    )
                for future in as_completed(futures):
                    chunk_results.extend(future.result())
        with open(result_file, "wb") as f:
            pickle.dump(chunk_results, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved: {result_file}")

        chi2_chunk = compute_chi2_from_results_local(chunk_results)
        chi2_chunk.to_csv(chi2_file, index=False)
        print(f"Saved: {chi2_file}")

        del df_chunk, chunk_results, chi2_chunk
        gc.collect()

        processed_chunks += 1
        start = end

    print(f"Done processing all chunks. Processed chunks this run: {processed_chunks}")


if __name__ == "__main__":
    main()
