"""
patch_epw_wind_cr300.py
=======================
Patches wind speed and wind direction in an EPW file using high-resolution
CR300 field-station measurements (1-minute data at ~11 ft / 3.353 m AGL).

Physics
-------
EnergyPlus uses the ASHRAE log-law wind profile to adjust EPW wind speeds
from the meteorological reference height to the building height of interest:

    Vz = Vmet * (δmet / zmet)^αmet * (z / δ)^α

where the EPW stores the **meteorological reference wind speed** at zmet=10 m
above a flat/open-country station (αmet=0.14, δmet=270 m).  To make the EPW
"see" our measured wind, we must back-calculate what **Vmet** (at 10 m, open
country) would produce the same profile-adjusted speed at height z as our
CR300 measurement at z_cr300 = 3.353 m above the *site* terrain.

Rearranging:
    Vmet = V_cr300 * (zmet / δmet)^αmet / (z_cr300 / δ_site)^α_site
         = V_cr300 * (10 / 270)^0.14   / (3.353 / δ_site)^α_site

Set α_site and δ_site to match the terrain surrounding your building
(see TERRAIN_PARAMS dict in CONFIG).  EnergyPlus will then apply the same
formula internally to arrive at the correct speed at any building height.

Date ranges
-----------
Only rows whose EPW month/day/hour fall inside the CR300 observation windows
are patched.  Outside those windows the original EPW values are preserved.

Workflow
--------
1. Load and parse the original EPW (header + 8760 data rows).
2. Load CR300 .dat file; filter to the two date ranges; resample to hourly
   mean wind speed and vector-mean wind direction.
3. For each matched EPW hour, convert V_cr300 → Vmet via the log-law inverse
   and overwrite EPW columns 21 (WindDir_deg) and 22 (WindSpd_ms).
4. Write the patched EPW to disk.
5. Optionally plot wind speed and direction comparison across old EPW,
   new EPW, and CR300 (at original 1-min resolution) for both date ranges.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# =============================================================================
# CONFIG  ← edit these paths and settings
# =============================================================================

# Path to the ORIGINAL (unmodified) EPW file
EPW_ORIGINAL = Path("/home/mechai/EP23_SCCCommHEAT/mesonet_to_EPW/EPW/Ames_mesonet_2025.epw")

# Path to the CR300 .dat file
CR300_FILE = Path("/home/mechai/EP23_SCCCommHEAT/mesonet_to_EPW/exp_data/CR300_3_Table1.dat")

# Where to write the patched EPW
EPW_PATCHED = Path("./Ames_mesonet_2025_wind_patched.epw")

# Where to save validation plots
OUTPUT_DIR = Path("./wind_patch_validation")

# Height of the CR300 anemometer above ground (feet → metres)
CR300_HEIGHT_FT = 11.0
CR300_HEIGHT_M  = CR300_HEIGHT_FT * 0.3048   # 3.3528 m

# EPW / ASHRAE meteorological reference conditions
# (EnergyPlus defaults; do not change unless you use Site:WeatherStation)
ZMET_M    = 10.0    # m  – met station sensor height
ALPHA_MET = 0.14    # –  – met station exponent  (flat/open country)
DELTA_MET = 270.0   # m  – met station BL thickness

# Terrain at the *building site* – pick one key from TERRAIN_PARAMS
# or set SITE_TERRAIN = "custom" and supply ALPHA_SITE / DELTA_SITE directly.
SITE_TERRAIN = "towns_and_cities"   # <-- change to match your site

TERRAIN_PARAMS = {
    "flat_open_country":   dict(alpha=0.14, delta=270.0),
    "rough_wooded_country":dict(alpha=0.22, delta=370.0),
    "towns_and_cities":    dict(alpha=0.33, delta=460.0),
    "ocean":               dict(alpha=0.10, delta=210.0),
    "urban_industrial_forest": dict(alpha=0.22, delta=370.0),
    # add "custom" here if needed:
    # "custom": dict(alpha=0.28, delta=400.0),
}

# Site terrain coefficients (auto-filled from TERRAIN_PARAMS or override here)
_site = TERRAIN_PARAMS[SITE_TERRAIN]
ALPHA_SITE = _site["alpha"]
DELTA_SITE = _site["delta"]

# Minimum wind speed [m/s] – replace CR300 values below this with EPW original
# (avoids patching calm/stalled-sensor readings into non-physical values)
MIN_WIND_MS = 0.0

# ---- Observation date ranges (inclusive on both ends) ---- #
# Format: "YYYY-MM-DD HH:MM"   (24-h clock)
DATE_RANGES = [
    ("2025-06-18 00:00", "2025-06-24 13:15"),
    ("2025-07-08 00:00", "2025-08-12 13:45"),
]

# =============================================================================
# CR300 column layout (header row 2 in .dat file)
# =============================================================================

CR300_COLS = [
    "TIMESTAMP", "RECORD", "BattV_Avg", "PTemp_C_Avg", "SlrFD_W_Avg",
    "Rain_mm_Tot", "Strikes_Tot", "Dist_km_Avg", "WS_ms_Avg", "WS_ms_S_WVT",
    "WindDir_D1_WVT", "WindDir_SD1_WVT", "WindDir", "MaxWS_ms_Avg",
    "AirT_C_Avg", "VP_mbar_Avg", "BP_mbar_Avg", "RH_Max", "RH_TMx",
    "RHT_C_Max", "RHT_C_TMx", "TiltNS_deg_Max", "TiltNS_deg_TMx",
    "SlrTF_MJ_Tot", "CVMeta", "Invalid_Wind_Avg",
]

# =============================================================================
# Helpers
# =============================================================================

def _parse_ranges(ranges: list[tuple[str, str]]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    return [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in ranges]


def _in_any_range(ts: pd.Timestamp,
                  parsed: list[tuple[pd.Timestamp, pd.Timestamp]]) -> bool:
    return any(s <= ts <= e for s, e in parsed)


def _vector_mean_dir(dirs_deg: pd.Series) -> float:
    """Circular mean of wind directions (degrees)."""
    rad = np.deg2rad(dirs_deg.dropna())
    if len(rad) == 0:
        return np.nan
    return float(np.rad2deg(np.arctan2(np.nanmean(np.sin(rad)),
                                        np.nanmean(np.cos(rad)))) % 360)


def log_law_cr300_to_vmet(v_cr300: float) -> float:
    """
    Convert CR300 wind speed at CR300_HEIGHT_M (site terrain) to the
    equivalent Vmet at ZMET_M (flat/open-country met station reference).

    Derived from:
        Vsite(z) = Vmet * (δmet/zmet)^αmet * (z/δsite)^αsite

    Solving for Vmet:
        Vmet = Vsite(z) * (zmet/δmet)^αmet / (z/δsite)^αsite
             = Vsite(z) * (zmet/δmet)^αmet * (δsite/z)^αsite
    """
    if np.isnan(v_cr300) or v_cr300 < MIN_WIND_MS:
        return np.nan
    factor_met  = (ZMET_M    / DELTA_MET) ** ALPHA_MET
    factor_site = (CR300_HEIGHT_M / DELTA_SITE) ** ALPHA_SITE
    return v_cr300 * factor_met / factor_site


# =============================================================================
# Load CR300
# =============================================================================

def load_cr300(dat_path: Path,
               parsed_ranges: list[tuple[pd.Timestamp, pd.Timestamp]]) -> pd.DataFrame:
    """
    Load the CR300 .dat file and return a DataFrame of hourly mean wind
    speed (WS_ms_Avg) and vector-mean wind direction (WindDir_D1_WVT)
    restricted to the specified date ranges.

    The returned index is a DatetimeIndex at the START of each hour
    (e.g. 2025-06-18 14:00 covers the 14:00–14:59 period).
    """
    print(f"\nLoading CR300: {dat_path.name}")
    df = pd.read_csv(
        dat_path, skiprows=4, header=None,
        na_values=["NAN", '"NAN"'], parse_dates=[0],
        low_memory=False,
    )
    df.columns = CR300_COLS
    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"])
    df = df.set_index("TIMESTAMP").sort_index()

    # Filter to rows inside any date range
    mask = pd.Series(False, index=df.index)
    for s, e in parsed_ranges:
        mask |= (df.index >= s) & (df.index <= e)
    df = df[mask].copy()
    print(f"  Rows in date ranges: {len(df)}")

    ws  = df["WS_ms_Avg"].astype(float)
    wd  = df["WindDir_D1_WVT"].astype(float)

    # Hourly mean wind speed and vector-mean wind direction
    ws_h = ws.resample("1h").mean()
    wd_h = wd.resample("1h").apply(_vector_mean_dir)

    hourly = pd.DataFrame({
        "WS_cr300_ms":  ws_h,
        "WD_cr300_deg": wd_h,
    })

    # Apply log-law conversion: CR300 → equivalent Vmet
    hourly["WS_vmet_ms"] = hourly["WS_cr300_ms"].apply(log_law_cr300_to_vmet)

    print(f"  Hourly bins: {len(hourly)}  |  "
          f"Valid WS: {hourly['WS_cr300_ms'].notna().sum()}")
    return hourly


# =============================================================================
# Load EPW
# =============================================================================

def load_epw(epw_path: Path) -> tuple[list[str], list[str]]:
    """
    Return (header_lines, data_lines) where header_lines are the first 8
    lines and data_lines are the remaining 8760 rows (as raw strings).
    """
    print(f"\nLoading EPW: {epw_path.name}")
    with epw_path.open("r", encoding="latin-1") as fh:
        all_lines = fh.readlines()
    header = all_lines[:8]
    data   = all_lines[8:]
    print(f"  Header lines: {len(header)}  |  Data lines: {len(data)}")
    return header, data


def epw_line_to_datetime(parts: list[str]) -> pd.Timestamp:
    """
    Convert EPW row parts to a Timestamp.
    EPW Year is the TMY base year – we replace it with the CR300 year
    only for matching; we keep original year in the written EPW.
    The EPW Hour field is 1-24; hour=24 wraps to next day hour 0.
    """
    year  = int(parts[0])
    month = int(parts[1])
    day   = int(parts[2])
    hour  = int(parts[3])  # 1-24
    if hour == 24:
        ts = pd.Timestamp(year=year, month=month, day=day, hour=0) + timedelta(days=1)
    else:
        ts = pd.Timestamp(year=year, month=month, day=day, hour=hour - 1)
    return ts


# =============================================================================
# Patch EPW
# =============================================================================

def patch_epw(header: list[str],
              data: list[str],
              cr300_hourly: pd.DataFrame,
              parsed_ranges: list[tuple[pd.Timestamp, pd.Timestamp]]) -> list[str]:
    """
    Iterate over EPW data rows; for rows whose (month, day, hour) fall inside
    a date range AND have a valid CR300 observation, overwrite:
        parts[20] = WindDir_deg  (degrees, 0–360)
        parts[21] = WindSpd_ms   (m/s, Vmet equivalent)

    Returns the modified data lines.
    """
    # Build a lookup: (month, day, hour0) → (vmet, wd)
    # We use the EPW TMY year as stored, but match on month/day/hour
    lookup: dict[tuple[int, int, int], tuple[float, float]] = {}
    for ts, row in cr300_hourly.iterrows():
        if not np.isnan(row["WS_vmet_ms"]):
            lookup[(ts.month, ts.day, ts.hour)] = (
                float(row["WS_vmet_ms"]),
                float(row["WD_cr300_deg"]) if not np.isnan(row["WD_cr300_deg"]) else np.nan,
            )

    patched_lines = []
    n_patched = 0

    for line in data:
        stripped = line.rstrip("\r\n")
        parts = stripped.split(",")
        if len(parts) < 22:
            patched_lines.append(line)
            continue

        try:
            month = int(parts[1])
            day   = int(parts[2])
            epw_h = int(parts[3])   # 1-24
        except ValueError:
            patched_lines.append(line)
            continue

        # Convert EPW 1-24 to 0-23 calendar hour
        hour0 = (epw_h - 1) % 24

        key = (month, day, hour0)
        if key in lookup:
            vmet, wd = lookup[key]
            # Round to EPW convention (1 decimal place)
            parts[21] = f"{vmet:.1f}"
            if not np.isnan(wd):
                parts[20] = f"{int(round(wd))}"
            n_patched += 1

        patched_lines.append(",".join(parts) + "\n")

    print(f"\n  EPW rows patched: {n_patched} / {len(data)}")
    return patched_lines


# =============================================================================
# Write EPW
# =============================================================================

def write_epw(header: list[str], data: list[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="latin-1") as fh:
        fh.writelines(header)
        fh.writelines(data)
    print(f"\n  Patched EPW written: {out_path.resolve()}")


# =============================================================================
# Parse EPW into DataFrame (for plotting)
# =============================================================================

EPW_COLS_ALL = [
    "Year", "Month", "Day", "Hour", "Minute", "DataSourceFlags",
    "DryBulb_C", "DewPoint_C", "RelHum_pct", "AtmPres_Pa",
    "ExtHorizRad", "ExtDirNormRad", "HorizIR",
    "GlobHorizRad", "DirNormRad", "DiffHorizRad",
    "GlobHorizIllum", "DirNormIllum", "DiffHorizIllum", "ZenithLum",
    "WindDir_deg", "WindSpd_ms",
    "TotSkyCover", "OpaSkyCover", "Visibility_km", "CeilHgt_m",
    "PresentWeather", "PrecipWater_mm", "AerosolOptDepth",
    "SnowDepth_cm", "DaysSinceLastSnow", "Albedo",
    "LiqPrecipDepth_mm", "LiqPrecipRate_hr",
]

def parse_epw_to_df(data_lines: list[str], base_year: int = 2025) -> pd.DataFrame:
    """
    Parse EPW data lines into a DataFrame with a DatetimeIndex.
    EPW year field is TMY base year; we replace it with base_year for plotting.
    """
    rows = []
    for line in data_lines:
        parts = line.rstrip("\r\n").split(",")
        if len(parts) < 22:
            continue
        try:
            month = int(parts[1])
            day   = int(parts[2])
            epw_h = int(parts[3])
        except ValueError:
            continue
        hour0 = (epw_h - 1) % 24
        extra_day = 1 if (epw_h == 24) else 0
        try:
            ts = pd.Timestamp(year=base_year, month=month, day=day, hour=0) \
                 + timedelta(hours=hour0) + timedelta(days=extra_day)
        except Exception:
            continue
        try:
            ws  = float(parts[21])
            wd  = float(parts[20])
        except (ValueError, IndexError):
            ws, wd = np.nan, np.nan
        rows.append({"datetime": ts, "WindSpd_ms": ws, "WindDir_deg": wd})

    df = pd.DataFrame(rows).set_index("datetime").sort_index()
    return df


# =============================================================================
# Validation / comparison plots
# =============================================================================

COLORS = {"cr300": "#1f77b4", "epw_old": "#aec7e8", "epw_new": "#d62728"}


def _format_range_label(start: pd.Timestamp, end: pd.Timestamp) -> str:
    return f"{start.strftime('%b %-d')}–{end.strftime('%b %-d, %Y')}"


def _subset(df: pd.DataFrame,
            start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df[(df.index >= start) & (df.index <= end)]


def plot_wind_validation(
        cr300_raw_path: Path,
        epw_old_lines: list[str],
        epw_new_lines: list[str],
        parsed_ranges: list[tuple[pd.Timestamp, pd.Timestamp]],
        out_dir: Path,
        base_year: int = 2025,
) -> None:
    """
    Two sets of plots (one per date range), each containing:
      Plot set A – Wind Speed  : time-series + scatter (old EPW vs CR300, new EPW vs CR300)
      Plot set B – Wind Direction : time-series + scatter
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load raw 1-min CR300 data
    print("\nLoading raw CR300 for validation plots …")
    df_raw = pd.read_csv(
        cr300_raw_path, skiprows=4, header=None,
        na_values=["NAN", '"NAN"'], parse_dates=[0], low_memory=False,
    )
    df_raw.columns = CR300_COLS
    df_raw["TIMESTAMP"] = pd.to_datetime(df_raw["TIMESTAMP"])
    df_raw = df_raw.set_index("TIMESTAMP").sort_index()
    cr300_ws_1min = df_raw["WS_ms_Avg"].astype(float)
    cr300_wd_1min = df_raw["WindDir_D1_WVT"].astype(float)

    # Parse both EPW versions
    epw_old_df = parse_epw_to_df(epw_old_lines, base_year)
    epw_new_df = parse_epw_to_df(epw_new_lines, base_year)

    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "font.size": 10,
    })

    for rng_idx, (rng_start, rng_end) in enumerate(parsed_ranges, start=1):
        label = _format_range_label(rng_start, rng_end)
        print(f"\n  Building validation plots for Range {rng_idx}: {label}")

        # Slice raw CR300 to range
        cr_ws_r = _subset(cr300_ws_1min.to_frame("WS_ms_Avg"), rng_start, rng_end)
        cr_wd_r = _subset(cr300_wd_1min.to_frame("WindDir_deg"), rng_start, rng_end)

        # Hourly CR300 for scatter alignment
        cr_ws_h = cr_ws_r.resample("1h").mean()
        cr_wd_h = cr_wd_r["WindDir_deg"].resample("1h").apply(_vector_mean_dir)

        # Slice EPW
        epw_old_r = _subset(epw_old_df, rng_start, rng_end)
        epw_new_r = _subset(epw_new_df, rng_start, rng_end)

        # -------------------------------------------------------
        # Plot Set A: WIND SPEED
        # -------------------------------------------------------
        fig_ws, axes_ws = plt.subplots(1, 2, figsize=(15, 5))
        fig_ws.suptitle(
            f"Wind Speed — Range {rng_idx}: {label}\n"
            f"CR300 @ {CR300_HEIGHT_FT:.0f} ft  |  "
            f"EPW Vmet @ {ZMET_M:.0f} m  |  "
            f"Site: {SITE_TERRAIN.replace('_',' ').title()}  "
            f"(α={ALPHA_SITE}, δ={DELTA_SITE} m)",
            fontsize=10,
        )

        # --- Time-series panel ---
        ax = axes_ws[0]
        # ax.plot(cr_ws_r.index, cr_ws_r["WS_ms_Avg"], lw=0.6, alpha=0.5,
        #         color=COLORS["cr300"], label=f"CR300 raw 1-min ({CR300_HEIGHT_FT:.0f} ft)")
        # ax.plot(cr_ws_h.index, cr_ws_h["WS_ms_Avg"], lw=1.2, alpha=0.9,
        #         color=COLORS["cr300"], label="CR300 hourly mean")
        ax.plot(epw_old_r.index, epw_old_r["WindSpd_ms"], lw=1.2, ls="--", alpha=0.75,
                color=COLORS["epw_old"], label="EPW original")
        ax.plot(epw_new_r.index, epw_new_r["WindSpd_ms"], lw=1.2, ls="-",
                color=COLORS["epw_new"], label="EPW patched (Vmet)")
        ax.set_xlabel("Date/Time")
        ax.set_ylabel("Wind Speed (m/s)")
        ax.set_title("Time Series")
        ax.legend(fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-m/%-d"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        fig_ws.autofmt_xdate(rotation=30)

        # --- Scatter panel: new EPW vs CR300 hourly ---
        ax2 = axes_ws[1]
        merged_ws = pd.concat([
            cr_ws_h.rename(columns={"WS_ms_Avg": "cr300"}),
            epw_old_r[["WindSpd_ms"]].rename(columns={"WindSpd_ms": "epw_old"}),
            epw_new_r[["WindSpd_ms"]].rename(columns={"WindSpd_ms": "epw_new"}),
        ], axis=1).dropna()

        if len(merged_ws) > 0:
            lim = max(merged_ws["cr300"].max(),
                      merged_ws["epw_new"].max()) * 1.1
            ax2.scatter(merged_ws["cr300"], merged_ws["epw_old"],
                        alpha=0.4, s=12, color=COLORS["epw_old"],
                        label="Original EPW", zorder=2)
            ax2.scatter(merged_ws["cr300"], merged_ws["epw_new"],
                        alpha=0.6, s=12, color=COLORS["epw_new"],
                        label="Patched EPW (Vmet)", zorder=3)
            ax2.plot([0, lim], [0, lim], "k--", lw=1, label="1:1", zorder=1)
            ax2.set_xlim(0, lim); ax2.set_ylim(0, lim)

            # Annotate RMSE
            for col, clr, lbl in [
                ("epw_old", COLORS["epw_old"], "Original"),
                ("epw_new", COLORS["epw_new"], "Patched"),
            ]:
                rmse = np.sqrt(np.mean((merged_ws[col] - merged_ws["cr300"])**2))
                bias = np.mean(merged_ws[col] - merged_ws["cr300"])
                print(f"    WS {lbl}: RMSE={rmse:.3f} m/s  Bias={bias:+.3f} m/s")

        ax2.set_xlabel(f"CR300 WS hourly mean (m/s) @ {CR300_HEIGHT_FT:.0f} ft")
        ax2.set_ylabel("EPW WindSpd_ms (m/s)")
        ax2.set_title("Scatter vs CR300 (hourly)")
        ax2.legend(fontsize=8)

        fig_ws.tight_layout()
        p_ws = out_dir / f"range{rng_idx}_wind_speed.png"
        fig_ws.savefig(p_ws, bbox_inches="tight")
        plt.close(fig_ws)
        print(f"    Saved: {p_ws}")

        # -------------------------------------------------------
        # Plot Set B: WIND DIRECTION
        # -------------------------------------------------------
        fig_wd, axes_wd = plt.subplots(1, 2, figsize=(15, 5))
        fig_wd.suptitle(
            f"Wind Direction — Range {rng_idx}: {label}",
            fontsize=10,
        )

        ax = axes_wd[0]
        # ax.plot(cr_wd_r.index, cr_wd_r["WindDir_deg"], lw=0.6, alpha=0.4,
        #         color=COLORS["cr300"], label="CR300 raw 1-min")
        # ax.plot(cr_wd_h.index, cr_wd_h.values, lw=1.2, alpha=0.9,
        #         color=COLORS["cr300"], label="CR300 vector-mean hourly")
        ax.plot(epw_old_r.index, epw_old_r["WindDir_deg"], lw=1.2, ls="--", alpha=0.75,
                color=COLORS["epw_old"], label="EPW original")
        ax.plot(epw_new_r.index, epw_new_r["WindDir_deg"], lw=1.2, ls="-",
                color=COLORS["epw_new"], label="EPW patched")
        ax.set_ylim(-5, 365)
        ax.set_yticks([0, 90, 180, 270, 360])
        ax.set_yticklabels(["N 0°", "E 90°", "S 180°", "W 270°", "N 360°"])
        ax.set_xlabel("Date/Time")
        ax.set_ylabel("Wind Direction (°)")
        ax.set_title("Time Series")
        ax.legend(fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-m/%-d"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        fig_wd.autofmt_xdate(rotation=30)

        ax2 = axes_wd[1]
        merged_wd = pd.concat([
            cr_wd_h.to_frame("cr300"),
            epw_old_r[["WindDir_deg"]].rename(columns={"WindDir_deg": "epw_old"}),
            epw_new_r[["WindDir_deg"]].rename(columns={"WindDir_deg": "epw_new"}),
        ], axis=1).dropna()

        if len(merged_wd) > 0:
            ax2.scatter(merged_wd["cr300"], merged_wd["epw_old"],
                        alpha=0.4, s=12, color=COLORS["epw_old"],
                        label="Original EPW", zorder=2)
            ax2.scatter(merged_wd["cr300"], merged_wd["epw_new"],
                        alpha=0.6, s=12, color=COLORS["epw_new"],
                        label="Patched EPW", zorder=3)
            ax2.plot([0, 360], [0, 360], "k--", lw=1, label="1:1")
            ax2.set_xlim(-5, 365); ax2.set_ylim(-5, 365)
            ax2.set_xticks([0, 90, 180, 270, 360])
            ax2.set_yticks([0, 90, 180, 270, 360])

        ax2.set_xlabel("CR300 Wind Direction (°)")
        ax2.set_ylabel("EPW Wind Direction (°)")
        ax2.set_title("Scatter vs CR300 (hourly)")
        ax2.legend(fontsize=8)

        fig_wd.tight_layout()
        p_wd = out_dir / f"range{rng_idx}_wind_direction.png"
        fig_wd.savefig(p_wd, bbox_inches="tight")
        plt.close(fig_wd)
        print(f"    Saved: {p_wd}")


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    print("\n" + "="*60)
    print("  patch_epw_wind_cr300.py")
    print(f"  CR300 anemometer height : {CR300_HEIGHT_M:.4f} m  ({CR300_HEIGHT_FT} ft)")
    print(f"  Site terrain            : {SITE_TERRAIN}  "
          f"(α={ALPHA_SITE}, δ={DELTA_SITE} m)")
    print(f"  Met reference           : zmet={ZMET_M} m  "
          f"αmet={ALPHA_MET}  δmet={DELTA_MET} m")
    print("="*60)

    # Validate file paths
    for path, label in [(EPW_ORIGINAL, "Original EPW"), (CR300_FILE, "CR300 .dat")]:
        if not path.exists():
            print(f"\nERROR: {label} not found at: {path}")
            return 2

    parsed_ranges = _parse_ranges(DATE_RANGES)
    print("\nDate ranges to patch:")
    for i, (s, e) in enumerate(parsed_ranges, 1):
        print(f"  Range {i}: {s}  →  {e}")

    # -------------------------------------------------------------------
    # Load data
    # -------------------------------------------------------------------
    header, data_old = load_epw(EPW_ORIGINAL)
    cr300_hourly     = load_cr300(CR300_FILE, parsed_ranges)

    # -------------------------------------------------------------------
    # Patch EPW
    # -------------------------------------------------------------------
    data_new = patch_epw(header, data_old, cr300_hourly, parsed_ranges)
    write_epw(header, data_new, EPW_PATCHED)

    # -------------------------------------------------------------------
    # Validation plots (optional – set to False to skip)
    # -------------------------------------------------------------------
    MAKE_PLOTS = True
    if MAKE_PLOTS:
        # Infer a sensible base year from the date ranges
        base_year = parsed_ranges[0][0].year
        plot_wind_validation(
            cr300_raw_path=CR300_FILE,
            epw_old_lines=data_old,
            epw_new_lines=data_new,
            parsed_ranges=parsed_ranges,
            out_dir=OUTPUT_DIR,
            base_year=base_year,
        )
        print(f"\nAll validation plots saved to: {OUTPUT_DIR.resolve()}")

    print("\nDone.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
