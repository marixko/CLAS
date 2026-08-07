#!/usr/bin/env python3
"""
Compute signed metrics (delta_sum, delta_norm, etc.) for all objects in query_chunk_chi2.
This script combines and summarizes the chi2 results from the query_chunk_chi2 directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute signed metrics for all objects in query_chunk_chi2"
    )
    parser.add_argument(
        "--chunk-dir",
        default=str(Path(__file__).resolve().parents[1] / "results/multi_object_analysis/query_chunk_chi2_signed"),
        help="Directory containing chi2_signed chunk CSV files",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path for combined metrics (default: combined_signed_metrics_all.csv in chunk-dir)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    chunk_dir = Path(args.chunk_dir)

    if not chunk_dir.exists():
        raise FileNotFoundError(f"Chunk directory not found: {chunk_dir}")

    # Find all chi2 CSV files in the chunk directory
    chunk_files = sorted(chunk_dir.glob("match_splus_desi_query_*_chi2_signed.csv"))
    if not chunk_files:
        raise FileNotFoundError(f"No chunk files found in {chunk_dir}")

    print(f"Found {len(chunk_files)} chunk files in {chunk_dir}")

    # Load and combine all chunk files
    all_dfs = []
    total_rows = 0

    for i, chunk_file in enumerate(chunk_files, 1):
        print(f"[{i}/{len(chunk_files)}] Loading {chunk_file.name}...")
        try:
            df = pd.read_csv(chunk_file)
            print(f"  {len(df)} rows")
            all_dfs.append(df)
            total_rows += len(df)
        except Exception as e:
            print(f"  Error loading {chunk_file.name}: {e}")
            continue

    if not all_dfs:
        print("No data loaded!")
        return

    # Combine all DataFrames
    print(f"\nCombining {len(all_dfs)} chunk files ({total_rows} total rows)...")
    combined_df = pd.concat(all_dfs, ignore_index=True)

    # Set output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = chunk_dir / "combined_signed_metrics_all.csv"

    # Save combined results
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(output_path, index=False)

    print(f"\nSaved combined metrics: {output_path}")
    print(f"Total rows: {len(combined_df)}")
    print(f"\nColumns: {list(combined_df.columns)}")
    
    # Print summary statistics if signed columns exist
    if "delta_sign" in combined_df.columns:
        print(f"\n{'='*60}")
        print("Signed Metrics Summary:")
        print(f"{'='*60}")
        print(f"delta_sign value counts:")
        print(combined_df["delta_sign"].value_counts(dropna=False))
        if "state_hint" in combined_df.columns:
            print(f"\nstate_hint value counts:")
            print(combined_df["state_hint"].value_counts(dropna=False))
        if "status" in combined_df.columns:
            print(f"\nstatus value counts:")
            print(combined_df["status"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
