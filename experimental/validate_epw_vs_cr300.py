"""
validate_epw_vs_cr300.py
========================
Validates an updated EPW file against CR300 field-station measurements.

Compares on three variable groups:
  Solar radiation  : EPW GlobHorizRad  (parts[13]) vs CR300 SlrFD_W_Avg
  Dry-bulb temp    : EPW DryBulb_C     (parts[6])  vs CR300 AirT_C_Avg
  Relative humidity: EPW RelHum_pct    (parts[8])  vs CR300 RH_Max

Alignment strategy
------------------
EPW hours are 1-24; CR300 uses 0-23 calendar hours.
  EPW Hour - 1  =  CR300 hour  ->  matched on (Month, Day, Hour0) key.
EPW Year is the TMY base year (e.g. 2001) and is ignored — only
Month/Day/Hour matter, so any single-year EPW aligns correctly.

Usage
-----
    python validate_epw_vs_cr300.py

Set file paths in the CONFIG block below.
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats

# =============================================================================
# CONFIG
# =============================================================================

# Path to the UPDATED EPW (output from mesonet_to_epw.py)
EPW_FILE = Path("/home/mechai/EP23_SCCCommHEAT/mesonet_to_EPW/EPW/Ames_mesonet_2025.epw")

# Path to the CR300 .dat file
CR300_FILE = Path("/home/mechai/EP23_SCCCommHEAT/mesonet_to_EPW/exp_data/CR300_3_Table1.dat")

# Year of CR300 data to compare (2024 has best coverage)
CR300_YEAR = 2025

# Output directory for plots and CSVs
OUTPUT_DIR = Path("./epw_validation_output")

# Minimum GHI for daytime-only solar comparison (W/m2)
DAYTIME_MIN_WM2 = 10.0

# CR300 sensor QC bounds (W/m2)
CR300_GHI_MIN = 0.0
CR300_GHI_MAX = 1400.0

# =============================================================================
# EPW column layout (0-indexed, 34-35 fields)
# =============================================================================

EPW_COLS = [
    "Year", "Month", "Day", "Hour", "Minute", "DataSourceFlags",
    "DryBulb_C",           # parts[6]
    "DewPoint_C",          # parts[7]
    "RelHum_pct",          # parts[8]
    "AtmPres_Pa",          # parts[9]
    "ExtHorizRad_Whm2",    # parts[10]
    "ExtDirNormRad_Whm2",  # parts[11]
    "HorizIR_Whm2",        # parts[12]
    "GlobHorizRad_Whm2",   # parts[13]  <- GHI
    "DirNormRad_Whm2",     # parts[14]  <- DNI
    "DiffHorizRad_Whm2",   # parts[15]  <- DHI
    "GlobHorizIllum_lux", "DirNormIllum_lux", "DiffHorizIllum_lux",
    "ZenithLum_Cdm2",
    "WindDir_deg",         # parts[20]
    "WindSpd_ms",          # parts[21]
    "TotSkyCover", "OpaSkyCover", "Visibility_km", "CeilHgt_m",
    "PresentWeather", "PrecipWater_mm", "AerosolOptDepth", "SnowDepth_cm",
    "DaysSinceLastSnow", "Albedo", "LiqPrecipDepth_mm", "LiqPrecipRate_hr",
    "LiqPrecipQuantity",   # parts[34] — present in some EPW variants
]

CR300_COLS = [
    "TIMESTAMP", "RECORD", "BattV_Avg", "PTemp_C_Avg", "SlrFD_W_Avg",
    "Rain_mm_Tot", "Strikes_Tot", "Dist_km_Avg", "WS_ms_Avg", "WS_ms_S_WVT",
    "WindDir_D1_WVT", "WindDir_SD1_WVT", "WindDir", "MaxWS_ms_Avg",
    "AirT_C_Avg", "VP_mbar_Avg", "BP_mbar_Avg", "RH_Max", "RH_TMx",
    "RHT_C_Max", "RHT_C_TMx", "TiltNS_deg_Max", "TiltNS_deg_TMx",
    "SlrTF_MJ_Tot", "CVMeta", "Invalid_Wind_Avg",
]

NUMERIC_EPW = [
    "Month", "Day", "Hour", "DryBulb_C", "DewPoint_C", "RelHum_pct",
    "HorizIR_Whm2", "GlobHorizRad_Whm2", "DirNormRad_Whm2", "DiffHorizRad_Whm2",
    "WindDir_deg", "WindSpd_ms",
]

COLORS = {"cr300": "#1f77b4", "epw": "#d62728"}

# =============================================================================
# Helpers
# =============================================================================

def _key(month, day, hour0):
    m = month.astype(str).str.zfill(2)
    d = day.astype(str).str.zfill(2)
    h = hour0.astype(str).str.zfill(2)
    return m + "-" + d + "-" + h


def metrics(obs: np.ndarray, pred: np.ndarray) -> dict:
    diff = pred - obs
    bias = float(np.mean(diff))
    mae  = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    mbe_pct = float(100.0 * bias / np.mean(obs)) if np.mean(obs) != 0 else np.nan
    r, p = stats.pearsonr(obs, pred)
    slope, intercept, *_ = stats.linregress(obs, pred)
    return dict(n=len(obs), mean_obs=float(np.mean(obs)), mean_epw=float(np.mean(pred)),
                bias=bias, MAE=mae, RMSE=rmse, MBE_pct=mbe_pct,
                r=float(r), p=float(p), slope=slope, intercept=intercept)


def print_metrics(label: str, m: dict) -> None:
    print(f"\n{'─'*55}")
    print(f"  {label}")
    print(f"{'─'*55}")
    print(f"  n              = {m['n']}")
    print(f"  mean CR300     = {m['mean_obs']:.2f}")
    print(f"  mean EPW       = {m['mean_epw']:.2f}")
    print(f"  Bias (EPW-CR300) = {m['bias']:+.2f}")
    print(f"  MAE            = {m['MAE']:.2f}")
    print(f"  RMSE           = {m['RMSE']:.2f}")
    print(f"  MBE            = {m['MBE_pct']:+.1f}%")
    print(f"  Pearson r      = {m['r']:.4f}  (p={m['p']:.2e})")
    print(f"  OLS slope      = {m['slope']:.4f},  intercept = {m['intercept']:.3f}")


# =============================================================================
# Load EPW
# =============================================================================

def load_epw(epw_path: Path) -> pd.DataFrame:
    print(f"\nLoading EPW: {epw_path.name}")
    df = pd.read_csv(epw_path, skiprows=8, header=None)
    # Pad column list if EPW has more fields than EPW_COLS defines
    n_cols = df.shape[1]
    col_names = EPW_COLS[:n_cols] if n_cols <= len(EPW_COLS) else \
        EPW_COLS + [f"Extra_{i}" for i in range(n_cols - len(EPW_COLS))]
    df.columns = col_names
    for c in NUMERIC_EPW:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Hour0"] = df["Hour"] - 1   # convert EPW 1-24 -> 0-23
    df["key"] = _key(df["Month"], df["Day"], df["Hour0"])
    print(f"  Rows: {len(df)}  |  Months: {sorted(df['Month'].unique())}")
    return df


# =============================================================================
# Load CR300
# =============================================================================

def load_cr300(dat_path: Path, year: int) -> pd.DataFrame:
    print(f"\nLoading CR300: {dat_path.name}  (year={year})")
    df = pd.read_csv(dat_path, skiprows=4, header=None,
                     na_values=["NAN", '"NAN"'], parse_dates=[0],
                     low_memory=False)
    df.columns = CR300_COLS
    df = df.set_index("TIMESTAMP")
    df.index = pd.to_datetime(df.index)
    df = df[df.index.year == year]

    solar   = df["SlrFD_W_Avg"].astype(float)
    solar   = solar.where((solar >= CR300_GHI_MIN) & (solar <= CR300_GHI_MAX))
    airtemp = df["AirT_C_Avg"].astype(float)
    rh      = df["RH_Max"].astype(float)

    hourly = pd.DataFrame({
        "CR300_GHI_Wm2": solar.resample("1h").mean(),
        "CR300_AirT_C":  airtemp.resample("1h").mean(),
        "CR300_RH_pct":  rh.resample("1h").mean(),
    })
    hourly["key"] = _key(
        pd.Series(hourly.index.month, index=hourly.index),
        pd.Series(hourly.index.day,   index=hourly.index),
        pd.Series(hourly.index.hour,  index=hourly.index),
    )
    print(f"  Hourly rows: {len(hourly)}  |  "
          f"Valid GHI: {hourly['CR300_GHI_Wm2'].notna().sum()}")
    return hourly


# =============================================================================
# Merge
# =============================================================================

def merge_datasets(cr300: pd.DataFrame, epw: pd.DataFrame) -> pd.DataFrame:
    keep = [c for c in ["key","Month","Day","Hour",
                         "GlobHorizRad_Whm2","DirNormRad_Whm2","DiffHorizRad_Whm2",
                         "HorizIR_Whm2","DryBulb_C","RelHum_pct",
                         "WindDir_deg","WindSpd_ms"] if c in epw.columns]
    merged = pd.merge(
        cr300.reset_index().rename(columns={"TIMESTAMP": "datetime"}),
        epw[keep], on="key", how="inner",
    ).set_index("datetime").sort_index()
    print(f"\nMerged pairs (all hours): {len(merged)}")
    return merged


# =============================================================================
# Validation metrics
# =============================================================================

def run_validation(merged: pd.DataFrame) -> dict:
    results = {}

    # GHI
    ghi     = merged.dropna(subset=["CR300_GHI_Wm2","GlobHorizRad_Whm2"])
    ghi_day = ghi[ghi["CR300_GHI_Wm2"] > DAYTIME_MIN_WM2]
    results["GHI_all"]     = metrics(ghi["CR300_GHI_Wm2"].values,
                                      ghi["GlobHorizRad_Whm2"].values)
    results["GHI_daytime"] = metrics(ghi_day["CR300_GHI_Wm2"].values,
                                      ghi_day["GlobHorizRad_Whm2"].values)
    print_metrics("GHI — all hours  (CR300 SlrFD vs EPW GlobHorizRad)", results["GHI_all"])
    print_metrics("GHI — daytime only (CR300 > 10 W/m2)",               results["GHI_daytime"])

    # Air temperature
    if "CR300_AirT_C" in merged and "DryBulb_C" in merged:
        t = merged.dropna(subset=["CR300_AirT_C","DryBulb_C"])
        results["AirTemp"] = metrics(t["CR300_AirT_C"].values, t["DryBulb_C"].values)
        print_metrics("Air Temperature  (CR300 AirT_C_Avg vs EPW DryBulb_C)", results["AirTemp"])

    # Relative humidity
    if "CR300_RH_pct" in merged and "RelHum_pct" in merged:
        r = merged.dropna(subset=["CR300_RH_pct","RelHum_pct"])
        results["RelHum"] = metrics(r["CR300_RH_pct"].values, r["RelHum_pct"].values)
        print_metrics("Relative Humidity  (CR300 RH_Max vs EPW RelHum_pct)", results["RelHum"])

    return results


# =============================================================================
# Plots
# =============================================================================

def _stats_box(ax, m, units):
    txt = (f"n = {m['n']}\nr = {m['r']:.4f}\n"
           f"RMSE = {m['RMSE']:.1f} {units}\n"
           f"Bias = {m['bias']:+.1f} {units}\n"
           f"MBE = {m['MBE_pct']:+.1f}%")
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", alpha=0.85))


def plot_scatter_ghi(merged, m_all, m_day, out_dir):
    ghi     = merged.dropna(subset=["CR300_GHI_Wm2","GlobHorizRad_Whm2"])
    ghi_day = ghi[ghi["CR300_GHI_Wm2"] > DAYTIME_MIN_WM2]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, df, m, title in zip(axes, [ghi, ghi_day], [m_all, m_day],
        ["GHI — all hours", f"GHI — daytime only (>{DAYTIME_MIN_WM2:.0f} W/m2)"]):
        obs  = df["CR300_GHI_Wm2"].values
        pred = df["GlobHorizRad_Whm2"].values
        lim  = max(obs.max(), pred.max()) * 1.05
        ax.scatter(obs, pred, alpha=0.25, s=5, color=COLORS["cr300"], rasterized=True)
        ax.plot([0,lim],[0,lim],"k--",lw=1,label="1:1")
        x = np.array([0, lim])
        ax.plot(x, m["slope"]*x + m["intercept"], color=COLORS["epw"], lw=1.5,
                label=f"OLS y={m['slope']:.3f}x+{m['intercept']:.1f}")
        _stats_box(ax, m, "W/m2")
        ax.set_xlim(0,lim); ax.set_ylim(0,lim)
        ax.set_xlabel("CR300 SlrFD_W_Avg (W/m2)")
        ax.set_ylabel("EPW GlobHorizRad (W/m2)")
        ax.set_title(title, fontsize=10); ax.legend(fontsize=8)
    fig.suptitle(f"GHI: Updated EPW vs CR300 — Ames IA {CR300_YEAR}", fontsize=11)
    fig.tight_layout()
    p = out_dir / "scatter_ghi.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print(f"Saved: {p}")


def plot_scatter_met(merged, results, out_dir):
    pairs = []
    if "AirTemp" in results:
        pairs.append(("CR300_AirT_C","DryBulb_C","AirTemp",
                      "CR300 AirT_C_Avg (°C)","EPW DryBulb_C (°C)","Air Temperature","°C"))
    if "RelHum" in results:
        pairs.append(("CR300_RH_pct","RelHum_pct","RelHum",
                      "CR300 RH_Max (%)","EPW RelHum_pct (%)","Relative Humidity","%"))
    if not pairs:
        return
    fig, axes = plt.subplots(1, len(pairs), figsize=(6*len(pairs), 5))
    if len(pairs) == 1:
        axes = [axes]
    for ax, (cr_col,epw_col,key,xlabel,ylabel,title,units) in zip(axes, pairs):
        df   = merged.dropna(subset=[cr_col,epw_col])
        obs  = df[cr_col].values; pred = df[epw_col].values
        m    = results[key]
        lo   = min(obs.min(), pred.min()) - 2
        hi   = max(obs.max(), pred.max()) + 2
        ax.scatter(obs, pred, alpha=0.25, s=5, color=COLORS["cr300"], rasterized=True)
        ax.plot([lo,hi],[lo,hi],"k--",lw=1,label="1:1")
        x = np.array([lo, hi])
        ax.plot(x, m["slope"]*x+m["intercept"], color=COLORS["epw"], lw=1.5,
                label=f"OLS y={m['slope']:.3f}x+{m['intercept']:.2f}")
        _stats_box(ax, m, units)
        ax.set_xlim(lo,hi); ax.set_ylim(lo,hi)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10); ax.legend(fontsize=8)
    fig.suptitle(f"Met Variables: Updated EPW vs CR300 — Ames IA {CR300_YEAR}", fontsize=11)
    fig.tight_layout()
    p = out_dir / "scatter_met.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print(f"Saved: {p}")


def plot_timeseries(merged, out_dir):
    daily = merged[["CR300_GHI_Wm2","GlobHorizRad_Whm2",
                    "CR300_AirT_C","DryBulb_C"]].resample("1D").mean()
    fig, axes = plt.subplots(2, 1, figsize=(13,7), sharex=True)
    for ax, cr_col, epw_col, ylabel, title in zip(
        axes,
        ["CR300_GHI_Wm2","CR300_AirT_C"],
        ["GlobHorizRad_Whm2","DryBulb_C"],
        ["Daily mean GHI (W/m2)","Daily mean Temp (°C)"],
        [f"GHI — Ames IA {CR300_YEAR}", f"Air Temperature — Ames IA {CR300_YEAR}"],
    ):
        ax.plot(daily.index, daily[cr_col], lw=1.2,
                color=COLORS["cr300"], label="CR300 (measured)")
        ax.plot(daily.index, daily[epw_col], lw=1.2, ls="--", alpha=0.85,
                color=COLORS["epw"], label="EPW (updated)")
        ax.set_ylabel(ylabel); ax.set_title(title)
        ax.legend(fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
    axes[1].set_xlabel("Date")
    fig.tight_layout()
    p = out_dir / "timeseries_daily.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print(f"Saved: {p}")


def plot_monthly_bias(merged, out_dir):
    m2 = merged.copy()
    m2["GHI_bias"]  = m2["GlobHorizRad_Whm2"] - m2["CR300_GHI_Wm2"]
    m2["Temp_bias"] = m2["DryBulb_C"] - m2["CR300_AirT_C"]
    m2["mo"] = m2.index.month
    fig, axes = plt.subplots(1, 2, figsize=(12,4))
    for ax, col, ylabel, title in zip(
        axes,
        ["GHI_bias","Temp_bias"],
        ["EPW - CR300 (W/m2)","EPW - CR300 (°C)"],
        ["Monthly GHI Bias","Monthly Air Temperature Bias"],
    ):
        mb = m2.groupby("mo")[col].mean().dropna()
        labels = [datetime(CR300_YEAR,int(mo),1).strftime("%b") for mo in mb.index]
        colors = [COLORS["epw"] if v>0 else COLORS["cr300"] for v in mb.values]
        ax.bar(labels, mb.values, color=colors, edgecolor="white")
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_xlabel("Month"); ax.set_ylabel(ylabel); ax.set_title(title)
    fig.suptitle(f"Monthly Mean Bias: Updated EPW vs CR300 — Ames IA {CR300_YEAR}", fontsize=11)
    fig.tight_layout()
    p = out_dir / "monthly_bias.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print(f"Saved: {p}")


def plot_diurnal(merged, out_dir):
    m2 = merged.copy()
    m2["hour"] = m2.index.hour
    fig, axes = plt.subplots(1, 2, figsize=(12,4))
    for ax, cr_col, epw_col, ylabel, title in zip(
        axes,
        ["CR300_GHI_Wm2","CR300_AirT_C"],
        ["GlobHorizRad_Whm2","DryBulb_C"],
        ["Mean GHI (W/m2)","Mean Air Temp (°C)"],
        ["Mean Diurnal GHI","Mean Diurnal Air Temperature"],
    ):
        d = m2.groupby("hour")[[cr_col, epw_col]].mean()
        ax.plot(d.index, d[cr_col], "o-", lw=1.5, ms=4,
                color=COLORS["cr300"], label="CR300 (measured)")
        ax.plot(d.index, d[epw_col], "s--", lw=1.5, ms=4, alpha=0.85,
                color=COLORS["epw"], label="EPW (updated)")
        ax.set_xlabel("Hour of day (local)"); ax.set_ylabel(ylabel)
        ax.set_title(title); ax.set_xticks(range(0,24,2)); ax.legend(fontsize=8)
    fig.suptitle(f"Mean Diurnal Profile: Updated EPW vs CR300 — Ames IA {CR300_YEAR}", fontsize=11)
    fig.tight_layout()
    p = out_dir / "diurnal_profile.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print(f"Saved: {p}")


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                          "figure.dpi": 150, "font.size": 10})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for path, label in [(EPW_FILE, "EPW"), (CR300_FILE, "CR300")]:
        if not path.exists():
            print(f"ERROR: {label} file not found: {path}"); return 2

    print(f"\n{'='*55}")
    print(f"  EPW vs CR300 Validation — Ames, IA {CR300_YEAR}")
    print(f"  EPW  : {EPW_FILE.name}")
    print(f"  CR300: {CR300_FILE.name}")
    print(f"{'='*55}")

    epw    = load_epw(EPW_FILE)
    cr300  = load_cr300(CR300_FILE, CR300_YEAR)
    merged = merge_datasets(cr300, epw)

    results = run_validation(merged)

    # Save metrics CSV
    rows = [{"variable": k, **v} for k, v in results.items()]
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "validation_metrics.csv", index=False)
    print(f"\nMetrics saved: {OUTPUT_DIR / 'validation_metrics.csv'}")

    # Save paired hourly CSV
    merged.to_csv(OUTPUT_DIR / "paired_hourly.csv")
    print(f"Paired data saved: {OUTPUT_DIR / 'paired_hourly.csv'}")

    # Plots
    plot_scatter_ghi(merged, results["GHI_all"], results["GHI_daytime"], OUTPUT_DIR)
    plot_scatter_met(merged, results, OUTPUT_DIR)
    plot_timeseries(merged, OUTPUT_DIR)
    plot_monthly_bias(merged, OUTPUT_DIR)
    plot_diurnal(merged, OUTPUT_DIR)

    print(f"\nAll outputs written to: {OUTPUT_DIR.resolve()}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
