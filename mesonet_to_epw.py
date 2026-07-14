from __future__ import annotations

import io
import sys
import urllib.parse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import requests
from loguru import logger

# Prefer the new config module; fall back to legacy weather_vars.py if needed.
try:
    import weather_vars_config as cfg  # type: ignore
except Exception:  # pragma: no cover
    import weather_vars as cfg  # type: ignore


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KeyMDH:
    """Month-Day-Hour key for EPW data replacement."""
    month: int
    day: int
    hour: int  # EPW hour convention: 1..24


@dataclass
class MesonetObs:
    year: int
    month: int
    day: int
    hour: int  # EPW hour (already offset)
    dry_bulb_c: float
    dewpoint_c: float
    rel_humid_pct: float
    wind_dir_deg: float
    wind_speed_mps: float


@dataclass
class RadiationObs:
    """Hourly solar / IR radiation values from NSRDB."""
    horiz_ir_wh_m2: float       # EPW field parts[12]: Horizontal Infrared Radiation from Sky
    direct_normal_wh_m2: float  # EPW field parts[14]: Direct Normal Radiation
    diffuse_horiz_wh_m2: float  # EPW field parts[15]: Diffuse Horizontal Radiation


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _configure_logging(output_epw_path: Path) -> None:
    if getattr(cfg, "log_file_path", ""):
        log_path = Path(cfg.log_file_path).expanduser().resolve()
    else:
        log_path = output_epw_path.with_suffix(".log")

    _ensure_parent_dir(log_path)

    logger.remove()
    logger.add(
        str(log_path),
        rotation=getattr(cfg, "log_rotation", "10 MB"),
        retention=getattr(cfg, "log_retention", "7 days"),
        backtrace=True,
        diagnose=True,
    )
    logger.info(
        "----- Begin logging process on: {} -----",
        datetime.now().isoformat(timespec="seconds"),
    )
    logger.info("Using config module: {}", cfg.__name__)
    logger.info("Log file: {}", str(log_path))


# ---------------------------------------------------------------------------
# Mesonet (ASOS) fetching + parsing
# ---------------------------------------------------------------------------

def build_mesonet_url() -> str:
    """Build the Mesonet ASOS request URL using cfg values."""
    base_url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
    params = {
        "station": cfg.wstation_name,
        "year1": cfg.start_year,
        "month1": cfg.start_month,
        "day1": cfg.start_day,
        "year2": cfg.end_year,
        "month2": cfg.end_month,
        "day2": cfg.end_day,
        "format": "onlycomma",
        "latlon": "yes",
        "elev": "yes",
        "missing": "M",
        "trace": "T",
        "direct": "no",
        "report_type": 3,
    }
    url = f"{base_url}?{urllib.parse.urlencode(params)}"
    tz_enc = urllib.parse.quote(getattr(cfg, "timezone", "America/Chicago"), safe="")
    url += f"&tz={tz_enc}&data=tmpc&data=dwpc&data=relh&data=drct&data=sped&report_type=4"
    return url


def fetch_mesonet_csv(url: str, timeout_s: int = 30) -> pd.DataFrame:
    logger.info("Requesting Mesonet data...")
    logger.info("Mesonet URL: {}", url)

    resp = requests.get(url, timeout=timeout_s)
    if resp.status_code != 200:
        raise RuntimeError(
            f"Mesonet request failed with status {resp.status_code}: {resp.text[:200]}"
        )

    df = pd.read_csv(io.StringIO(resp.content.decode("utf-8")))
    logger.success("Mesonet data successfully queried (rows={})", len(df))
    return df


def parse_mesonet(df: pd.DataFrame) -> Dict[KeyMDH, MesonetObs]:
    required_cols = {"station", "valid", "tmpc", "dwpc", "relh", "drct", "sped"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Mesonet CSV missing required columns: {sorted(missing)}")

    out: Dict[KeyMDH, MesonetObs] = {}
    skipped_feb29 = 0
    total = 0

    hour_offset = int(getattr(cfg, "hour_offset_for_epw", 1))
    skip_feb29 = bool(getattr(cfg, "skip_feb29", True))

    for _, row in df.iterrows():
        total += 1
        date_string = str(row["valid"])
        try:
            dt = datetime.strptime(date_string, "%Y-%m-%d %H:%M")
        except ValueError:
            try:
                dt = datetime.strptime(date_string, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                logger.error("Could not parse 'valid' timestamp: {}", date_string)
                raise

        if skip_feb29 and dt.month == 2 and dt.day == 29:
            skipped_feb29 += 1
            continue

        epw_hour = dt.hour + hour_offset  # Mesonet 0..23 -> EPW 1..24

        try:
            dry_bulb_c = round(float(row["tmpc"]), 2)
            dewpoint_c = round(float(row["dwpc"]), 2)
            rel_humid = round(float(row["relh"]), 2)
            wind_speed_mps = round(float(row["sped"]) * 0.44704, 2)  # mph -> m/s
            wind_dir = round(float(row["drct"]), 2)
        except Exception:
            dry_bulb_c = 99.9
            dewpoint_c = 99.9
            rel_humid = 999.0
            wind_speed_mps = 999.0
            wind_dir = 999.0

        key = KeyMDH(month=dt.month, day=dt.day, hour=epw_hour)
        out[key] = MesonetObs(
            year=dt.year,
            month=dt.month,
            day=dt.day,
            hour=epw_hour,
            dry_bulb_c=dry_bulb_c,
            dewpoint_c=dewpoint_c,
            rel_humid_pct=rel_humid,
            wind_dir_deg=wind_dir,
            wind_speed_mps=wind_speed_mps,
        )

    logger.success("Parsed Mesonet observations: {} (from {} rows)", len(out), total)
    if skip_feb29:
        if skipped_feb29:
            logger.warning(
                "Leap-year handling enabled: skipped {} Feb 29 records to fit a 365-day EPW.",
                skipped_feb29,
            )
        else:
            logger.info("Leap-year handling enabled: no Feb 29 records found in this query range.")
    return out


# ---------------------------------------------------------------------------
# NSRDB radiation fetching + parsing
# ---------------------------------------------------------------------------

def build_nsrdb_url() -> str:
    """
    Build the NSRDB PSM3 CSV download URL for GHI, DNI, DHI, and
    Horizontal Infrared Radiation (surface_thermal_infrared_broadband_downwelling).

    Notes
    -----
    * The NSRDB PSM3 v3.2.2 endpoint returns local-time hourly rows with columns:
          Year, Month, Day, Hour, Minute, GHI, DNI, DHI, ...
      (0-based: cols 5=GHI, 6=DNI, 7=DHI after skiprows=2)
    * NSRDB hours are 0-based (0..23); EPW hours are 1-based (1..24).
      The +1 offset applied during parsing aligns them correctly.
    * The infrared_heat_flux attribute name varies slightly by API version.
      We request the standard thermal_infrared attribute; if absent the script
      will fall back gracefully and leave the EPW field unchanged (see parse_nsrdb).
    * Free API key available at: https://developer.nrel.gov/signup/
    """
    api_key = getattr(cfg, "nsrdb_api_key", "DEMO_KEY")
    email = getattr(cfg, "nsrdb_email", "user@example.com")
    full_name = getattr(cfg, "nsrdb_full_name", "Research+User")
    affiliation = getattr(cfg, "nsrdb_affiliation", "Iowa+State+University")
    reason = getattr(cfg, "nsrdb_reason", "Building+Energy+Research")

    lat = getattr(cfg, "nsrdb_lat", 42.02)   # Ames, IA default
    lon = getattr(cfg, "nsrdb_lon", -93.65)

    # Use nsrdb_year if explicitly set (e.g. Mesonet=2025 but NSRDB only has 2024).
    # Falls back to start_year if nsrdb_year is not in config.
    year = getattr(cfg, "nsrdb_year", getattr(cfg, "start_year", 2019))

    # Hard stop before hitting the API with an unavailable year.
    # Update NSRDB_MAX_YEAR when NLR publishes new data (typically ~1 year lag).
    NSRDB_MAX_YEAR = 2025
    if int(year) > NSRDB_MAX_YEAR:
        raise ValueError(
            f"NSRDB GOES Aggregated v4 only covers up to {NSRDB_MAX_YEAR}. "
            f"Requested year {year} is not yet available. "
            f"Set nsrdb_year = {NSRDB_MAX_YEAR} in config to use the most recent "
            f"available data, or set use_nsrdb_radiation = False to skip the "
            f"radiation update entirely."
        )

    interval = int(getattr(cfg, "nsrdb_interval_min", 60))
    utc = "false"  # we want local time to align with Mesonet and EPW
    leap_day = "false"  # keep consistent with 365-day EPW

    # Attributes: GHI, DNI, DHI plus downwelling longwave (infrared)
    # The longwave attribute in PSM3 is "surface_thermal_infrared_broadband_downwelling"
    # but NSRDB also accepts "thermal_ir_down" / "thermal_infrared" in some versions.
    # We request all sensible aliases; unused ones are silently ignored by the API.
    # NEW — IR downwelling not available in GOES Aggregated v4
    attributes = "ghi,dni,dhi,clearsky_ghi"

    # NEW — GOES Aggregated v4.0.0 on new domain
    base = "https://developer.nlr.gov/api/nsrdb/v2/solar/nsrdb-GOES-aggregated-v4-0-0-download.csv"
    params = {
        "wkt": f"POINT({lon} {lat})",
        "names": str(year),
        "leap_day": leap_day,
        "interval": str(interval),
        "utc": utc,
        "full_name": full_name,
        "email": email,
        "affiliation": affiliation,
        "mailing_list": "false",
        "reason": reason,
        "api_key": api_key,
        "attributes": attributes,
    }
    return f"{base}?{urllib.parse.urlencode(params)}"


def fetch_nsrdb_csv(url: str, timeout_s: int = 60) -> pd.DataFrame:
    """
    Fetch the NSRDB PSM3 CSV. The file has 2 header rows:
      Row 0: metadata (Source, Location ID, …)
      Row 1: column units
      Row 2+: data
    We skip both header rows and parse the data starting at row 2.
    """
    logger.info("Requesting NSRDB radiation data...")
    logger.info("NSRDB URL (api_key redacted): {}",
                url.replace(url.split("api_key=")[-1].split("&")[0], "***"))

    resp = requests.get(url, timeout=timeout_s)
    if resp.status_code != 200:
        raise RuntimeError(
            f"NSRDB request failed with status {resp.status_code}: {resp.text[:300]}"
        )

    df = pd.read_csv(io.StringIO(resp.content.decode("utf-8")), skiprows=2)
    logger.success("NSRDB data received (rows={})", len(df))
    logger.info("NSRDB columns: {}", list(df.columns))
    return df


def parse_nsrdb(df: pd.DataFrame) -> Dict[KeyMDH, RadiationObs]:
    """
    Parse NSRDB PSM3 hourly rows into a KeyMDH → RadiationObs mapping.

    Expected columns (after skiprows=2):
        Year, Month, Day, Hour, Minute, GHI, DNI, DHI,
        [surface_thermal_infrared_broadband_downwelling]   ← optional

    EPW field mapping:
        parts[12] ← Horizontal Infrared Radiation from Sky  (Wh/m²) ← IR downwelling
        parts[14] ← Direct Normal Radiation                 (Wh/m²) ← DNI
        parts[15] ← Diffuse Horizontal Radiation            (Wh/m²) ← DHI

    Note: NSRDB hours are 0-based (0..23); we apply +1 to match EPW 1-based hours.
    """
    required = {"Year", "Month", "Day", "Hour", "GHI", "DNI", "DHI"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"NSRDB CSV missing expected columns: {sorted(missing)}")

    # Detect which IR column is present (API version differences)
    ir_col: Optional[str] = None
    for candidate in (
        "surface_thermal_infrared_broadband_downwelling",
        "Downwelling IR",
        "Thermal Infrared (Pyrgeometer)",
    ):
        if candidate in df.columns:
            ir_col = candidate
            break

    if ir_col is None:
        logger.warning(
            "No downwelling infrared column found in NSRDB response. "
            "EPW parts[12] (Horizontal IR) will NOT be updated. "
            "Available columns: {}", list(df.columns)
        )
    else:
        logger.info("Using NSRDB infrared column: '{}'", ir_col)

    out: Dict[KeyMDH, RadiationObs] = {}
    skip_feb29 = bool(getattr(cfg, "skip_feb29", True))
    skipped_feb29 = 0

    for _, row in df.iterrows():
        month = int(row["Month"])
        day = int(row["Day"])

        if skip_feb29 and month == 2 and day == 29:
            skipped_feb29 += 1
            continue

        # NSRDB hour is 0-based; EPW is 1-based
        epw_hour = int(row["Hour"]) + 1

        ghi = max(0.0, round(float(row["GHI"]), 1))
        dni = max(0.0, round(float(row["DNI"]), 1))
        dhi = max(0.0, round(float(row["DHI"]), 1))

        if ir_col is not None:
            horiz_ir = max(0.0, round(float(row[ir_col]), 1))
        else:
            horiz_ir = -999.0  # sentinel → will be skipped in update_epw

        # NSRDB PSM3 returns GHI but EPW parts[13] is Global Horizontal Radiation.
        # We store DNI and DHI only; GHI is available as .ghi for diagnostics if needed.
        key = KeyMDH(month=month, day=day, hour=epw_hour)
        out[key] = RadiationObs(
            horiz_ir_wh_m2=horiz_ir,
            direct_normal_wh_m2=dni,
            diffuse_horiz_wh_m2=dhi,
        )

    logger.success("Parsed NSRDB radiation records: {}", len(out))
    if skip_feb29 and skipped_feb29:
        logger.warning("Skipped {} NSRDB Feb 29 records.", skipped_feb29)
    return out


# ---------------------------------------------------------------------------
# EPW read / update / write
# ---------------------------------------------------------------------------

def split_epw_sections(lines: list[str]) -> tuple[list[str], list[str]]:
    data_start_index: Optional[int] = None
    for i, val in enumerate(lines):
        if val.startswith("DATA PERIODS"):
            data_start_index = i + 1
            break
    if data_start_index is None:
        raise ValueError("Could not locate 'DATA PERIODS' line in base EPW file.")
    return lines[:data_start_index], lines[data_start_index:]


def update_epw(
    base_epw_path: Path,
    output_epw_path: Path,
    obs: Dict[KeyMDH, MesonetObs],
    rad: Optional[Dict[KeyMDH, RadiationObs]] = None,
) -> None:
    """
    Overwrite EPW hourly rows with Mesonet meteorological observations and,
    optionally, NSRDB radiation data.

    EPW field index reference (0-based):
        0  Year
        1  Month
        2  Day
        3  Hour (1..24)
        6  Dry-bulb temperature (°C)
        7  Dew-point temperature (°C)
        8  Relative humidity (%)
        12 Horizontal Infrared Radiation from Sky (Wh/m²)   ← NSRDB IR
        13 Global Horizontal Radiation (Wh/m²)              ← not updated here
        14 Direct Normal Radiation (Wh/m²)                  ← NSRDB DNI
        15 Diffuse Horizontal Radiation (Wh/m²)             ← NSRDB DHI
        20 Wind direction (°)
        21 Wind speed (m/s)
    """
    logger.info("Reading base EPW: {}", str(base_epw_path))
    with base_epw_path.open("r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    header_lines, data_lines = split_epw_sections(lines)
    logger.success("EPW header identified; data lines: {}", len(data_lines))

    min_fields = int(getattr(cfg, "epw_min_fields", 35))
    replaced_met = 0
    replaced_rad = 0
    skipped_short = 0

    use_radiation = rad is not None and len(rad) > 0

    for i, line in enumerate(data_lines):
        parts = line.rstrip("\n").split(",")
        if len(parts) < min_fields:
            skipped_short += 1
            continue

        try:
            omonth = int(parts[1])
            oday = int(parts[2])
            ohour = int(parts[3])
        except Exception:
            logger.error("Malformed EPW data line at index {}: {}", i, line[:140])
            continue

        key = KeyMDH(month=omonth, day=oday, hour=ohour)

        # --- Mesonet meteorological update ---
        if key in obs:
            o = obs[key]
            parts[0] = str(o.year)
            parts[1] = str(o.month)
            parts[2] = str(o.day)
            parts[3] = str(o.hour)
            parts[6] = str(o.dry_bulb_c)
            parts[7] = str(o.dewpoint_c)
            parts[8] = str(o.rel_humid_pct)
            parts[20] = str(o.wind_dir_deg)
            parts[21] = str(o.wind_speed_mps)
            replaced_met += 1

        # --- NSRDB radiation update ---
        if use_radiation and key in rad:
            r = rad[key]

            # Horizontal IR: only write if NSRDB returned a real value
            if r.horiz_ir_wh_m2 >= 0:
                parts[12] = str(r.horiz_ir_wh_m2)

            # Direct Normal and Diffuse Horizontal always available
            parts[14] = str(r.direct_normal_wh_m2)
            parts[15] = str(r.diffuse_horiz_wh_m2)
            replaced_rad += 1

        data_lines[i] = ",".join(parts) + "\n"

    logger.info("Replaced {} EPW rows with Mesonet met data", replaced_met)
    if use_radiation:
        logger.info("Replaced {} EPW rows with NSRDB radiation data", replaced_rad)
    if skipped_short:
        logger.warning(
            "Skipped {} EPW rows due to insufficient fields (< {}).",
            skipped_short,
            min_fields,
        )

    logger.info("Writing output EPW: {}", str(output_epw_path))
    _ensure_parent_dir(output_epw_path)
    with output_epw_path.open("w", encoding="utf-8", errors="replace") as f:
        f.writelines(header_lines)
        f.writelines(data_lines)

    logger.success("Output EPW written successfully.")


# ---------------------------------------------------------------------------
# Output path resolution
# ---------------------------------------------------------------------------

def resolve_output_path(base_epw_path: Path) -> Path:
    outp = getattr(cfg, "output_epw_path", "")
    if outp:
        return Path(outp).expanduser().resolve()

    tag = (
        f"{cfg.wstation_name}_mesonet_"
        f"{cfg.start_year:04d}{cfg.start_month:02d}{cfg.start_day:02d}"
        f"_to_{cfg.end_year:04d}{cfg.end_month:02d}{cfg.end_day:02d}"
    )

    # Append an NSRDB tag (with year) if radiation sourcing is enabled
    if getattr(cfg, "use_nsrdb_radiation", False):
        nsrdb_yr = getattr(cfg, "nsrdb_year", cfg.start_year)
        tag += f"_nsrdb{nsrdb_yr}_rad"

    return base_epw_path.with_name(f"{base_epw_path.stem}_{tag}.epw")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> int:
    base_epw = Path(getattr(cfg, "base_epw_path", "")).expanduser().resolve()
    if not base_epw.exists():
        print(f"ERROR: base EPW file does not exist: {base_epw}", file=sys.stderr)
        return 2

    output_epw = resolve_output_path(base_epw)
    _configure_logging(output_epw)

    try:
        # --- Mesonet meteorological data ---
        url = build_mesonet_url()
        mes_df = fetch_mesonet_csv(url)
        obs = parse_mesonet(mes_df)

        # --- NSRDB radiation data (optional) ---
        rad: Optional[Dict[KeyMDH, RadiationObs]] = None
        if getattr(cfg, "use_nsrdb_radiation", False):
            nsrdb_url = build_nsrdb_url()
            nsrdb_df = fetch_nsrdb_csv(nsrdb_url)
            rad = parse_nsrdb(nsrdb_df)
        else:
            logger.info("NSRDB radiation update disabled (use_nsrdb_radiation=False in config).")

        # --- Write EPW ---
        update_epw(base_epw, output_epw, obs, rad)

        logger.info(
            "----- Completed successfully on: {} -----",
            datetime.now().isoformat(timespec="seconds"),
        )
        return 0

    except Exception as e:
        logger.exception("Fatal error: {}", e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
