#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_BAND_ORDER = [
    "u",
    "J0378",
    "J0395",
    "J0410",
    "J0430",
    "g",
    "J0515",
    "r",
    "J0660",
    "i",
    "J0861",
    "z",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute amplitude and color metrics from chunk result pickle files."
    )
    parser.add_argument(
        "--pickle-glob",
        default="results/chunks/splus_quasars/results_*.pkl",
        help="Glob pattern for input pickle files.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/multi_object_analysis",
        help="Directory where output CSV files will be saved.",
    )
    parser.add_argument(
        "--prefix",
        default="splus_quasars",
        help="Prefix for output filenames.",
    )
    return parser.parse_args()


def is_valid_flux(value: float) -> bool:
    return np.isfinite(value) and value > 0


def flux_to_mag(flux: float) -> float:
    return -2.5 * np.log10(flux)


def safe_color(mag1: float, mag2: float) -> float:
    if np.isfinite(mag1) and np.isfinite(mag2):
        return mag1 - mag2
    return np.nan


def main() -> None:
    args = parse_args()

    pickle_files = sorted(Path().glob(args.pickle_glob))
    if not pickle_files:
        raise FileNotFoundError(f"No pickle files found for pattern: {args.pickle_glob}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    amp_rows: list[dict] = []
    color_rows: list[dict] = []
    summary_rows: list[dict] = []

    total_objects = 0

    for file_idx, pkl_path in enumerate(pickle_files, start=1):
        print(f"[{file_idx}/{len(pickle_files)}] Reading {pkl_path}")
        with pkl_path.open("rb") as f:
            objects = pickle.load(f)

        for obj in objects:
            total_objects += 1
            idx = obj.get("idx", np.nan)
            ra = obj.get("ra", np.nan)
            dec = obj.get("dec", np.nan)
            redshift = obj.get("redshift", np.nan)

            observed = (obj.get("splus_observed") or {}).get("flux") or {}
            convolved_all = obj.get("convolved_photometry") or {}

            for dataset, convolved in convolved_all.items():
                mag_obs_by_band: dict[str, float] = {}
                mag_spec_by_band: dict[str, float] = {}
                delta_mag_by_band: dict[str, float] = {}

                for band in DEFAULT_BAND_ORDER:
                    f_obs = observed.get(band, np.nan)
                    f_spec = convolved.get(band, np.nan)
                    if not (is_valid_flux(f_obs) and is_valid_flux(f_spec)):
                        continue

                    mag_obs = flux_to_mag(float(f_obs))
                    mag_spec = flux_to_mag(float(f_spec))
                    delta_mag = mag_spec - mag_obs

                    mag_obs_by_band[band] = mag_obs
                    mag_spec_by_band[band] = mag_spec
                    delta_mag_by_band[band] = delta_mag

                    amp_rows.append(
                        {
                            "idx": idx,
                            "ra": ra,
                            "dec": dec,
                            "redshift": redshift,
                            "dataset": dataset,
                            "band": band,
                            "mag_obs": mag_obs,
                            "mag_spec": mag_spec,
                            "delta_mag": delta_mag,
                            "amplitude_abs": abs(delta_mag),
                            "flux_ratio_spec_over_obs": float(f_spec) / float(f_obs),
                        }
                    )

                valid_delta = np.array(list(delta_mag_by_band.values()), dtype=float)
                if valid_delta.size > 0:
                    abs_delta = np.abs(valid_delta)
                    max_idx = int(np.nanargmax(abs_delta))
                    max_band = list(delta_mag_by_band.keys())[max_idx]
                    summary_rows.append(
                        {
                            "idx": idx,
                            "ra": ra,
                            "dec": dec,
                            "redshift": redshift,
                            "dataset": dataset,
                            "n_bands": int(valid_delta.size),
                            "amplitude_mean": float(np.nanmean(valid_delta)),
                            "amplitude_median": float(np.nanmedian(valid_delta)),
                            "amplitude_abs_mean": float(np.nanmean(abs_delta)),
                            "amplitude_abs_max": float(np.nanmax(abs_delta)),
                            "amplitude_max_band": max_band,
                        }
                    )

                for i in range(len(DEFAULT_BAND_ORDER) - 1):
                    b1 = DEFAULT_BAND_ORDER[i]
                    b2 = DEFAULT_BAND_ORDER[i + 1]
                    if b1 not in mag_obs_by_band or b2 not in mag_obs_by_band:
                        continue

                    color_obs = safe_color(mag_obs_by_band[b1], mag_obs_by_band[b2])
                    color_spec = safe_color(mag_spec_by_band[b1], mag_spec_by_band[b2])
                    delta_color = color_spec - color_obs if np.isfinite(color_spec) and np.isfinite(color_obs) else np.nan

                    color_rows.append(
                        {
                            "idx": idx,
                            "ra": ra,
                            "dec": dec,
                            "redshift": redshift,
                            "dataset": dataset,
                            "color_name": f"{b1}-{b2}",
                            "band_1": b1,
                            "band_2": b2,
                            "color_obs": color_obs,
                            "color_spec": color_spec,
                            "delta_color": delta_color,
                        }
                    )

    amp_df = pd.DataFrame(amp_rows)
    color_df = pd.DataFrame(color_rows)
    summary_df = pd.DataFrame(summary_rows)

    amp_path = output_dir / f"{args.prefix}_amplitude_by_band.csv"
    color_path = output_dir / f"{args.prefix}_colors.csv"
    summary_path = output_dir / f"{args.prefix}_amplitude_summary.csv"

    amp_df.to_csv(amp_path, index=False)
    color_df.to_csv(color_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\nDone.")
    print(f"Objects processed: {total_objects}")
    print(f"Amplitude rows: {len(amp_df)} -> {amp_path}")
    print(f"Color rows: {len(color_df)} -> {color_path}")
    print(f"Summary rows: {len(summary_df)} -> {summary_path}")


if __name__ == "__main__":
    main()
