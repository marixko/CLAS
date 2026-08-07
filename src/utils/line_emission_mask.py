from pathlib import Path
import glob
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.style.use("seaborn-v0_8-whitegrid")
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 20)

def find_repo_root(start: Path | None = None) -> Path:
    candidate = (start or Path.cwd()).resolve()
    for path in [candidate, *candidate.parents]:
        if (path / "data" / "filters").exists():
            return path
    raise FileNotFoundError("Could not locate repository root from the current working directory.")


REPO_ROOT = find_repo_root()
FILTER_DIR = REPO_ROOT / "data" / "filters"
THRESHOLD_FRACTION = 0.10


def load_filter_curve(file_path: Path) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df.columns = [column.strip().lower() for column in df.columns]
    df = df.rename(columns={"transmittance": "transmission"})

    required_columns = {"wavelength", "transmission"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"{file_path.name} is missing columns: {missing}")

    wavelength = df["wavelength"].to_numpy(dtype=float)
    if np.nanmax(wavelength) < 1000:
        df["wavelength_angstrom"] = wavelength * 10.0
        df["wavelength_unit_inferred"] = "nm"
    else:
        df["wavelength_angstrom"] = wavelength
        df["wavelength_unit_inferred"] = "angstrom"

    return df


filter_paths = sorted(Path(path) for path in glob.glob(str(FILTER_DIR / "*.csv")))
all_filters = {
    path.stem.upper(): load_filter_curve(path)
    for path in filter_paths
    if path.stem.lower() != "central_wavelengths"
}





filter_overview = pd.DataFrame(
    {
        "filter": name,
        "n_samples": len(df),
        "lambda_min_A": df["wavelength_angstrom"].min(),
        "lambda_max_A": df["wavelength_angstrom"].max(),
        "peak_transmission": df["transmission"].max(),
        "unit_inferred": df["wavelength_unit_inferred"].iloc[0],
    }
    for name, df in all_filters.items()
).sort_values("lambda_min_A")

emission_lines = {
    "Ly_alpha": 1215.67,
    "CIV_1549": 1549.06,
    "CIII]_1909": 1908.73,
    "MgII_2798": 2798.75,
    "NeV_3426": 3426.84,
    "[OII]_3727": 3727.09,
    "NeIII_3869": 3869.86,
    "Hdelta": 4102.89,
    "Hgamma": 4341.68,
    "Hbeta": 4862.68,
    "[OIII]_4959": 4958.91,
    "[OIII]_5007": 5006.84,
    "HeI_5876": 5875.62,
    "Halpha": 6564.61,
}

emission_lines_df = pd.DataFrame(
    {
        "line": list(emission_lines.keys()),
        "rest_wavelength_A": list(emission_lines.values()),
    }
).sort_values("rest_wavelength_A")

j_filters = {name: df for name, df in all_filters.items() if name.startswith("J")}

if not j_filters:
    raise RuntimeError("No J**** filters were found in data/filters.")

def effective_filter_interval(
    df: pd.DataFrame,
    threshold_fraction: float = 0.10,
    transmission_column: str = "transmission",
    wavelength_column: str = "wavelength_angstrom",
) -> tuple[float, float, float]:
    transmission = df[transmission_column].to_numpy(dtype=float)
    wavelength = df[wavelength_column].to_numpy(dtype=float)

    peak = np.nanmax(transmission)
    threshold = threshold_fraction * peak
    mask = transmission >= threshold

    if not np.any(mask):
        raise ValueError("No transmission samples above threshold. Lower threshold_fraction.")

    lambda_min = wavelength[mask].min()
    lambda_max = wavelength[mask].max()
    return lambda_min, lambda_max, threshold


records = []
for filter_name, fdf in sorted(j_filters.items()):
    lambda_min, lambda_max, threshold = effective_filter_interval(
        fdf,
        threshold_fraction=THRESHOLD_FRACTION,
    )

    for line_name, lambda_rest in emission_lines.items():
        z_min_raw = (lambda_min / lambda_rest) - 1.0
        z_max_raw = (lambda_max / lambda_rest) - 1.0

        z_min = max(0.0, float(z_min_raw))
        z_max = max(0.0, float(z_max_raw))

        valid_interval = bool(z_max >= z_min)

        records.append(
            {
                "filter": filter_name,
                "line": line_name,
                "rest_wavelength_A": lambda_rest,
                "lambda_min_A": lambda_min,
                "lambda_max_A": lambda_max,
                "threshold_fraction": THRESHOLD_FRACTION,
                "threshold_abs": threshold,
                "z_min": z_min,
                "z_max": z_max,
                "valid_interval": valid_interval,
                "interval_label": f"[{z_min:.4f}, {z_max:.4f}]",
            }
        )

intervals_df = pd.DataFrame(records).sort_values(["filter", "rest_wavelength_A"])
per_filter_summary = (
    intervals_df.groupby("filter", as_index=False)
    .agg(
        lambda_min_A=("lambda_min_A", "first"),
        lambda_max_A=("lambda_max_A", "first"),
        z_min_union=("z_min", "min"),
        z_max_union=("z_max", "max"),
        n_lines=("line", "count"),
    )
    .sort_values("lambda_min_A")
)

per_filter_summary = (
    intervals_df.groupby("filter", as_index=False)
    .agg(
        lambda_min_A=("lambda_min_A", "first"),
        lambda_max_A=("lambda_max_A", "first"),
        z_min_union=("z_min", "min"),
        z_max_union=("z_max", "max"),
        n_lines=("line", "count"),
    )
    .sort_values("lambda_min_A")
)

# A coarse global union range across all line/filter combinations.
# Note: this can include internal gaps. For exact filtering, use interval-wise masks.
global_union = pd.DataFrame(
    {
        "z_min_union_all": [intervals_df["z_min"].min()],
        "z_max_union_all": [intervals_df["z_max"].max()],
    }
)


def build_interval_mask(redshift: pd.Series | np.ndarray, intervals: pd.DataFrame) -> np.ndarray:
    z = np.asarray(redshift, dtype=float)
    mask = np.zeros_like(z, dtype=bool)

    for _, row in intervals.iterrows():
        if row["valid_interval"]:
            mask |= (z >= row["z_min"]) & (z <= row["z_max"])

    return mask


def build_global_union_mask(redshift: pd.Series | np.ndarray, intervals: pd.DataFrame) -> np.ndarray:
    z = np.asarray(redshift, dtype=float)
    zmin = intervals["z_min"].min()
    zmax = intervals["z_max"].max()
    return (z >= zmin) & (z <= zmax)


# Optional: merge overlapping intervals to inspect true disconnected union segments.
def merge_intervals(intervals: pd.DataFrame) -> list[tuple[float, float]]:
    valid = intervals.loc[intervals["valid_interval"], ["z_min", "z_max"]].sort_values("z_min")
    merged: list[list[float]] = []

    for z_min, z_max in valid.to_numpy():
        if not merged or z_min > merged[-1][1]:
            merged.append([float(z_min), float(z_max)])
        else:
            merged[-1][1] = max(merged[-1][1], float(z_max))

    return [(start, end) for start, end in merged]


merged_union_segments = merge_intervals(intervals_df)

def masking(df_data, redshift_column = None):
    preferred_redshift_columns = [
        "guo_Redshift",
        "redshift",
        "z",
        "z_spec",
        "zspec",
        "specz"
    ]

    redshift_column = next((c for c in preferred_redshift_columns if c in df_data.columns), None)

    if redshift_column is None:
        lower_map = {c.lower(): c for c in df_data.columns}
        for key in preferred_redshift_columns:
            if key.lower() in lower_map:
                redshift_column = lower_map[key.lower()]
                break

    if redshift_column is None:
        pattern_candidates = [
            c
            for c in df_data.columns
            if ("redshift" in c.lower()) or c.lower().startswith("z")
        ]
        if pattern_candidates:
            redshift_column = pattern_candidates[0]
            print(
                "No preferred redshift column found; using first pattern match: "
                f"{redshift_column}"
            )
        else:
            raise KeyError(
                "No redshift-like column found. Set `redshift_column` manually. "
                f"Columns starting with z / containing redshift: {pattern_candidates}"
            )

    df_data = df_data.copy()
    df_data = df_data[np.isfinite(df_data[redshift_column])]

    z = df_data[redshift_column].astype(float)
    mask_exact = build_interval_mask(z, intervals_df)

    df_exact = df_data.loc[mask_exact].copy()

    print(f"Using redshift column: {redshift_column}")
    print(f"Total rows: {len(df_data):,}")
    print(f"Selected by exact interval OR-mask: {len(df_exact):,}")

    selection_summary = pd.DataFrame(
        {
            "selection": ["all", "exact_or"],
            "count": [len(df_data), len(df_exact)],
        }
    )
    print(selection_summary)

    return df_exact