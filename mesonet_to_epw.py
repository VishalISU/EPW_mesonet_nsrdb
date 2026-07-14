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
    logger.info("----- Begin logging process on: {} -----", datetime.now().isoformat(timespec="seconds"))
    logger.info("Using config module: {}", cfg.__name__)
    logger.info("Log file: {}", str(log_path))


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
    # Append tz + requested variables (matching your legacy URL structure)
    url += f"&tz={tz_enc}&data=tmpc&data=dwpc&data=relh&data=drct&data=sped&report_type=4"
    return url


def fetch_mesonet_csv(url: str, timeout_s: int = 30) -> pd.DataFrame:
    logger.info("Requesting Mesonet data...")
    logger.info("Mesonet URL: {}", url)

    resp = requests.get(url, timeout=timeout_s)
    if resp.status_code != 200:
        raise RuntimeError(f"Mesonet request failed with status {resp.status_code}: {resp.text[:200]}")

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

        # Convert / sanitize numeric fields (legacy fallbacks)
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


def split_epw_sections(lines: list[str]) -> tuple[list[str], list[str]]:
    data_start_index: Optional[int] = None
    for i, val in enumerate(lines):
        if val.startswith("DATA PERIODS"):
            data_start_index = i + 1
            break
    if data_start_index is None:
        raise ValueError("Could not locate 'DATA PERIODS' line in base EPW file.")
    return lines[:data_start_index], lines[data_start_index:]


def update_epw(base_epw_path: Path, output_epw_path: Path, obs: Dict[KeyMDH, MesonetObs]) -> None:
    logger.info("Reading base EPW: {}", str(base_epw_path))
    with base_epw_path.open("r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    header_lines, data_lines = split_epw_sections(lines)
    logger.success("EPW header identified; data lines: {}", len(data_lines))

    min_fields = int(getattr(cfg, "epw_min_fields", 35))
    replaced = 0
    skipped_short = 0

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
        if key not in obs:
            continue

        o = obs[key]

        # Overwrite only the intended fields; preserve everything else.
        parts[0] = str(o.year)
        parts[1] = str(o.month)
        parts[2] = str(o.day)
        parts[3] = str(o.hour)

        parts[6] = str(o.dry_bulb_c)
        parts[7] = str(o.dewpoint_c)
        parts[8] = str(o.rel_humid_pct)
        parts[20] = str(o.wind_dir_deg)
        parts[21] = str(o.wind_speed_mps)

        data_lines[i] = ",".join(parts) + "\n"
        replaced += 1

    logger.info("Replaced {} EPW hourly rows", replaced)
    if skipped_short:
        logger.warning("Skipped {} EPW rows due to insufficient fields (< {}).", skipped_short, min_fields)

    logger.info("Writing output EPW: {}", str(output_epw_path))
    _ensure_parent_dir(output_epw_path)
    with output_epw_path.open("w", encoding="utf-8", errors="replace") as f:
        f.writelines(header_lines)
        f.writelines(data_lines)

    logger.success("Output EPW written successfully.")


def resolve_output_path(base_epw_path: Path) -> Path:
    outp = getattr(cfg, "output_epw_path", "")
    if outp:
        return Path(outp).expanduser().resolve()

    tag = (
        f"{cfg.wstation_name}_mesonet_"
        f"{cfg.start_year:04d}{cfg.start_month:02d}{cfg.start_day:02d}"
        f"_to_{cfg.end_year:04d}{cfg.end_month:02d}{cfg.end_day:02d}"
    )
    return base_epw_path.with_name(f"{base_epw_path.stem}_{tag}.epw")


def main() -> int:
    base_epw = Path(getattr(cfg, "base_epw_path", "")).expanduser().resolve()
    if not base_epw.exists():
        print(f"ERROR: base EPW file does not exist: {base_epw}", file=sys.stderr)
        return 2

    output_epw = resolve_output_path(base_epw)
    _configure_logging(output_epw)

    try:
        url = build_mesonet_url()
        mes_df = fetch_mesonet_csv(url)
        obs = parse_mesonet(mes_df)
        update_epw(base_epw, output_epw, obs)
        logger.info("----- Completed successfully on: {} -----", datetime.now().isoformat(timespec="seconds"))
        return 0
    except Exception as e:
        logger.exception("Fatal error: {}", e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
