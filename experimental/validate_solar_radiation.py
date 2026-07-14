"""
validate_solar_radiation.py
===========================
Validates CR300 field-measured GHI (SlrFD_W_Avg, W/m²) against
NSRDB PSM3 satellite-derived GHI for Ames, Iowa.

Validation approach
-------------------
1. Load CR300 1-minute data → resample to hourly means.
2. Fetch NSRDB PSM3 hourly GHI for the same year and location via API.
3. Align on (month, day, hour) and compute paired metrics.
4. Apply a clear-sky filter (NSRDB clearsky_ghi) to isolate the most
   physically meaningful comparison window.
5. Report: bias, MAE, RMSE, Pearson r, MBE (%).
6. Save diagnostic CSV and four publication-ready plots.

Dependencies
------------
    pip install pandas numpy requests matplotlib scipy loguru

Usage
-----
    python validate_solar_radiation.py

Configure all paths and credentials in the CONFIG block below.
"""

from __future__ import annotations

import io
import urllib.parse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
from loguru import logger

# =============================================================================
# CONFIG — edit these before running
# =============================================================================

CR300_FILE       = Path("/path/to/CR300_3_Table1.dat")   # your .dat file
OUTPUT_DIR       = Path("./solar_validation_output")      # all outputs go here
VALIDATION_YEAR  = 2024                                    # best coverage year

# NSRDB API (free key: https://developer.nrel.gov/signup/)
NSRDB_API_KEY    = "YOUR_NREL_API_KEY_HERE"
NSRDB_EMAIL      = "your.email@example.com"
NSRDB_FULL_NAME  = "Research+User"
NSRDB_AFFIL      = "Iowa+State+University"
NSRDB_REASON     = "Building+Energy+Research"

# Ames, Iowa coordinates
LAT, LON = 42.02, -93.65

# Clear-sky filter threshold: only compare hours where
# NSRDB clearsky_ghi > CLEARSKY_MIN_WH (removes night + heavy overcast)
CLEARSKY_MIN_WH  = 50.0    # W/m²

# Sensor physical bounds for quality-control
CR300_MIN_WH     = 0.0     # night zeros included
CR300_MAX_WH     = 1400.0  # above extraterrestrial solar constant → bad

# =============================================================================
# Helpers
# =============================================================================

def setup_logging(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "validation.log"
    logger.remove()
    logger.add(str(log_path), rotation="5 MB", backtrace=True, diagnose=True)
    logger.add(lambda msg: print(msg, end=""), colorize=False)
    logger.info("=== Solar Radiation Validation started {} ===",
                datetime.now().isoformat(timespec="seconds"))


# =============================================================================
# Step 1 – Load and resample CR300 data
# =============================================================================

def load_cr300(dat_file: Path, year: int) -> pd.Series:
    """
    Read Campbell TOA5 .dat file, extract SlrFD_W_Avg, apply QC bounds,
    and resample to hourly means for the requested year.

    Returns
    -------
    pd.Series  hourly mean GHI (W/m²), index = UTC-aware DatetimeIndex
               with tz = America/Chicago (local time, matching NSRDB local)
    """
    logger.info("Loading CR300 data from: {}", dat_file)

    df = pd.read_csv(
        dat_file,
        skiprows=4,
        header=None,
        na_values=["NAN", '"NAN"'],
        parse_dates=[0],
        low_memory=False,
    )
    df.columns = [
        "TIMESTAMP", "RECORD", "BattV_Avg", "PTemp_C_Avg", "SlrFD_W_Avg",
        "Rain_mm_Tot", "Strikes_Tot", "Dist_km_Avg", "WS_ms_Avg",
        "WS_ms_S_WVT", "WindDir_D1_WVT", "WindDir_SD1_WVT", "WindDir",
        "MaxWS_ms_Avg", "AirT_C_Avg", "VP_mbar_Avg", "BP_mbar_Avg",
        "RH_Max", "RH_TMx", "RHT_C_Max", "RHT_C_TMx", "TiltNS_deg_Max",
        "TiltNS_deg_TMx", "SlrTF_MJ_Tot", "CVMeta", "Invalid_Wind_Avg",
    ]
    df = df.set_index("TIMESTAMP")
    df.index = pd.to_datetime(df.index)

    solar = df["SlrFD_W_Avg"].astype(float)

    # Quality-control: physical bounds
    n_before = solar.notna().sum()
    solar = solar.where((solar >= CR300_MIN_WH) & (solar <= CR300_MAX_WH))
    n_after = solar.notna().sum()
    logger.info("QC removed {} out-of-range 1-min records ({:.2f}%)",
                n_before - n_after, 100 * (n_before - n_after) / max(n_before, 1))

    # Filter to requested year and resample to hourly
    solar_yr = solar[solar.index.year == year]
    hourly = solar_yr.resample("1h").mean()
    valid_count = hourly.notna().sum()
    logger.info("CR300 hourly means for {}: {} valid out of {} possible",
                year, valid_count, len(hourly))
    return hourly


# =============================================================================
# Step 2 – Fetch NSRDB PSM3 GHI + clearsky GHI
# =============================================================================

def fetch_nsrdb(year: int, timeout_s: int = 90) -> pd.DataFrame:
    """
    Download NSRDB PSM3 hourly CSV for GHI, DNI, DHI, and clearsky_ghi.

    Returns
    -------
    pd.DataFrame  columns: GHI, DNI, DHI, Clearsky GHI
                  index = DatetimeIndex (local time, same convention as CR300)
    """
    attributes = "ghi,dni,dhi,clearsky_ghi"
    base = "https://developer.nrel.gov/api/nsrdb/v2/solar/psm3-2-2-download.csv"
    params = {
        "wkt": f"POINT({LON} {LAT})",
        "names": str(year),
        "leap_day": "false",
        "interval": "60",
        "utc": "false",
        "full_name": NSRDB_FULL_NAME,
        "email": NSRDB_EMAIL,
        "affiliation": NSRDB_AFFIL,
        "mailing_list": "false",
        "reason": NSRDB_REASON,
        "api_key": NSRDB_API_KEY,
        "attributes": attributes,
    }
    url = f"{base}?{urllib.parse.urlencode(params)}"
    logger.info("Fetching NSRDB data for {} (lat={}, lon={})…", year, LAT, LON)
    logger.info("NSRDB URL (key redacted): {}",
                url.replace(NSRDB_API_KEY, "***"))

    resp = requests.get(url, timeout=timeout_s)
    if resp.status_code != 200:
        raise RuntimeError(
            f"NSRDB fetch failed ({resp.status_code}): {resp.text[:300]}"
        )

    # Row 0: metadata, Row 1: units, Row 2+: data
    df = pd.read_csv(io.StringIO(resp.content.decode("utf-8")), skiprows=2)
    logger.info("NSRDB columns: {}", list(df.columns))

    # Build a proper DatetimeIndex (NSRDB hour is 0-based)
    df["datetime"] = pd.to_datetime(
        df[["Year", "Month", "Day", "Hour", "Minute"]].rename(
            columns={"Hour": "hour", "Minute": "minute",
                     "Year": "year", "Month": "month", "Day": "day"}
        )
    )
    df = df.set_index("datetime")

    keep = [c for c in ["GHI", "DNI", "DHI", "Clearsky GHI"] if c in df.columns]
    if "Clearsky GHI" not in keep:
        logger.warning("'Clearsky GHI' not found in NSRDB response — "
                       "clear-sky filter will be skipped.")
    logger.success("NSRDB loaded: {} hourly rows", len(df))
    return df[keep].apply(pd.to_numeric, errors="coerce")


# =============================================================================
# Step 3 – Align and compute metrics
# =============================================================================

def align(cr300_hourly: pd.Series, nsrdb: pd.DataFrame) -> pd.DataFrame:
    """
    Inner-join CR300 and NSRDB on (Month, Day, Hour).
    Both datasets use local time so alignment is direct.
    """
    cr300_df = cr300_hourly.rename("CR300_GHI").to_frame()
    cr300_df["Month"] = cr300_df.index.month
    cr300_df["Day"]   = cr300_df.index.day
    cr300_df["Hour"]  = cr300_df.index.hour

    nsrdb_df = nsrdb.copy()
    nsrdb_df["Month"] = nsrdb_df.index.month
    nsrdb_df["Day"]   = nsrdb_df.index.day
    nsrdb_df["Hour"]  = nsrdb_df.index.hour

    merged = pd.merge(
        cr300_df.reset_index(),
        nsrdb_df.reset_index(),
        on=["Month", "Day", "Hour"],
        how="inner",
        suffixes=("_cr300", "_nsrdb"),
    )
    merged = merged.set_index("datetime_cr300").sort_index()
    merged = merged.dropna(subset=["CR300_GHI", "GHI"])
    logger.info("Aligned pairs (all hours): {}", len(merged))
    return merged


def compute_metrics(obs: np.ndarray, pred: np.ndarray, label: str = "") -> dict:
    """Compute bias, MAE, RMSE, MBE%, Pearson r for obs vs pred."""
    diff = pred - obs
    n = len(obs)
    bias   = float(np.mean(diff))
    mae    = float(np.mean(np.abs(diff)))
    rmse   = float(np.sqrt(np.mean(diff ** 2)))
    mbe_pct = float(100.0 * bias / np.mean(obs)) if np.mean(obs) > 0 else np.nan
    r, p   = stats.pearsonr(obs, pred)
    metrics = {
        "label": label,
        "n": n,
        "mean_obs": float(np.mean(obs)),
        "mean_pred": float(np.mean(pred)),
        "bias_Wm2": bias,
        "MAE_Wm2": mae,
        "RMSE_Wm2": rmse,
        "MBE_pct": mbe_pct,
        "Pearson_r": float(r),
        "p_value": float(p),
    }
    logger.info("[{}] n={} | Bias={:.1f} W/m² | MAE={:.1f} | RMSE={:.1f} | "
                "MBE={:.1f}% | r={:.4f}",
                label, n, bias, mae, rmse, mbe_pct, r)
    return metrics


# =============================================================================
# Step 4 – Plots
# =============================================================================

STYLE = {
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
}

def plot_scatter(merged_all: pd.DataFrame, merged_cs: pd.DataFrame,
                 metrics_all: dict, metrics_cs: dict, out_dir: Path) -> None:
    """1:1 scatter plot for all hours and clear-sky hours."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, df, m, title in zip(
        axes,
        [merged_all, merged_cs],
        [metrics_all, metrics_cs],
        ["All daytime hours", f"Clear-sky hours (NSRDB cs_GHI > {CLEARSKY_MIN_WH:.0f} W/m²)"],
    ):
        obs  = df["CR300_GHI"].values
        pred = df["GHI"].values
        lim  = max(obs.max(), pred.max()) * 1.05

        ax.scatter(obs, pred, alpha=0.3, s=6, color="#1f77b4", rasterized=True)
        ax.plot([0, lim], [0, lim], "k--", lw=1, label="1:1")

        # Linear fit
        slope, intercept, *_ = stats.linregress(obs, pred)
        x_fit = np.array([0, lim])
        ax.plot(x_fit, slope * x_fit + intercept, "r-", lw=1.5,
                label=f"OLS: y={slope:.3f}x+{intercept:.1f}")

        stats_text = (
            f"n = {m['n']}\n"
            f"r = {m['Pearson_r']:.4f}\n"
            f"RMSE = {m['RMSE_Wm2']:.1f} W/m²\n"
            f"MAE = {m['MAE_Wm2']:.1f} W/m²\n"
            f"Bias = {m['bias_Wm2']:.1f} W/m²\n"
            f"MBE = {m['MBE_pct']:.1f}%"
        )
        ax.text(0.04, 0.96, stats_text, transform=ax.transAxes,
                va="top", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", alpha=0.8))
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel("CR300 GHI (W/m²)")
        ax.set_ylabel("NSRDB GHI (W/m²)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)

    fig.suptitle(f"CR300 vs NSRDB GHI — Ames, IA {VALIDATION_YEAR}", fontsize=11)
    fig.tight_layout()
    p = out_dir / "scatter_cr300_vs_nsrdb.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    logger.success("Saved: {}", p)


def plot_timeseries(merged: pd.DataFrame, out_dir: Path, year: int) -> None:
    """Daily-mean time series comparison for a selected month window."""
    daily = merged[["CR300_GHI", "GHI"]].resample("1D").mean().dropna()

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(daily.index, daily["CR300_GHI"], lw=1.2, label="CR300 (measured)", color="#1f77b4")
    ax.plot(daily.index, daily["GHI"],       lw=1.2, label="NSRDB PSM3",       color="#d62728",
            linestyle="--", alpha=0.85)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily mean GHI (W/m²)")
    ax.set_title(f"Daily Mean GHI: CR300 vs NSRDB — Ames, IA {year}")
    ax.legend()
    fig.tight_layout()
    p = out_dir / "timeseries_daily_mean.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    logger.success("Saved: {}", p)


def plot_monthly_bias(merged: pd.DataFrame, out_dir: Path, year: int) -> None:
    """Bar chart of monthly mean bias (NSRDB − CR300)."""
    merged["bias"] = merged["GHI"] - merged["CR300_GHI"]
    monthly_bias = merged.groupby(merged.index.month)["bias"].mean()
    month_labels = [datetime(year, m, 1).strftime("%b") for m in monthly_bias.index]

    fig, ax = plt.subplots(figsize=(9, 4))
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in monthly_bias.values]
    ax.bar(month_labels, monthly_bias.values, color=colors, edgecolor="white")
    ax.axhline(0, color="k", lw=0.8, linestyle="--")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean Bias NSRDB − CR300 (W/m²)")
    ax.set_title(f"Monthly Mean Bias — Ames, IA {year}")
    fig.tight_layout()
    p = out_dir / "monthly_bias.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    logger.success("Saved: {}", p)


def plot_diurnal(merged: pd.DataFrame, out_dir: Path, year: int) -> None:
    """Mean diurnal profile (hour of day) comparison."""
    merged["hour"] = merged.index.hour
    diurnal = merged.groupby("hour")[["CR300_GHI", "GHI"]].mean()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(diurnal.index, diurnal["CR300_GHI"], "o-", lw=1.5,
            label="CR300 (measured)", color="#1f77b4")
    ax.plot(diurnal.index, diurnal["GHI"], "s--", lw=1.5,
            label="NSRDB PSM3", color="#d62728", alpha=0.85)
    ax.set_xlabel("Hour of day (local)")
    ax.set_ylabel("Mean GHI (W/m²)")
    ax.set_title(f"Mean Diurnal GHI Profile — Ames, IA {year}")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
    fig.tight_layout()
    p = out_dir / "diurnal_profile.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    logger.success("Saved: {}", p)


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    plt.rcParams.update(STYLE)
    out_dir = OUTPUT_DIR
    setup_logging(out_dir)

    # 1. CR300
    cr300_hourly = load_cr300(CR300_FILE, VALIDATION_YEAR)

    # 2. NSRDB
    nsrdb = fetch_nsrdb(VALIDATION_YEAR)

    # 3. Align
    merged = align(cr300_hourly, nsrdb)

    # Filter to daytime only (both CR300 and NSRDB > 0 W/m²)
    daytime = merged[(merged["CR300_GHI"] > 0) & (merged["GHI"] > 0)].copy()

    # Clear-sky subset
    if "Clearsky GHI" in daytime.columns:
        clear_sky = daytime[daytime["Clearsky GHI"] >= CLEARSKY_MIN_WH].copy()
        logger.info("Clear-sky subset: {} hours ({:.1f}% of daytime)",
                    len(clear_sky), 100 * len(clear_sky) / max(len(daytime), 1))
    else:
        clear_sky = daytime.copy()
        logger.warning("No clearsky_ghi column; using all daytime hours for clear-sky metrics.")

    # 4. Metrics
    metrics_all = compute_metrics(
        daytime["CR300_GHI"].values,
        daytime["GHI"].values,
        label="All daytime"
    )
    metrics_cs = compute_metrics(
        clear_sky["CR300_GHI"].values,
        clear_sky["GHI"].values,
        label="Clear-sky"
    )

    # 5. Save metrics CSV
    metrics_df = pd.DataFrame([metrics_all, metrics_cs])
    metrics_path = out_dir / "validation_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    logger.success("Metrics saved: {}", metrics_path)

    # 6. Save aligned data CSV
    paired_path = out_dir / "paired_hourly_data.csv"
    daytime.to_csv(paired_path)
    logger.success("Paired hourly data saved: {}", paired_path)

    # 7. Plots
    plot_scatter(daytime, clear_sky, metrics_all, metrics_cs, out_dir)
    plot_timeseries(daytime, out_dir, VALIDATION_YEAR)
    plot_monthly_bias(daytime, out_dir, VALIDATION_YEAR)
    plot_diurnal(daytime, out_dir, VALIDATION_YEAR)

    logger.info("=== Validation complete ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
