"""Configuration for mesonet_to_epw.py

Edit values below to control:
  - Mesonet station & query date range
  - Base EPW input file and output EPW path
  - Logging location

Notes
-----
* Mesonet ASOS request uses America/Chicago timezone by default.
* For leap-year source data written into a TMY EPW (non-leap year),
  Feb 29th observations are skipped (24 hourly records).
* Paths are relative to the repo root; run scripts from there.
"""

from __future__ import annotations

# -------------------------
# Mesonet station settings
# -------------------------
wstation_name: str = "DSM"          # Des Moines International Airport
wstation_lat: float = 41.534
wstation_long: float = -93.6531
timezone: str = "America/Chicago"

# -------------------------
# Mesonet query date range
# -------------------------
# These map directly to the Mesonet ASOS request parameters:
#   year1/month1/day1 -> start (inclusive)
#   year2/month2/day2 -> end   (often set to the day AFTER your desired end date)
#
# Example below: the entire year of 2024.
start_year: int = 2024
start_month: int = 1
start_day: int = 1

end_year: int = 2025
end_month: int = 1
end_day: int = 2

# -------------------------
# EPW paths
# -------------------------
base_epw_path: str = "base_EPW_file.epw"

# If empty, mesonet_to_epw.py will auto-generate an output filename
# next to the base EPW file.
output_epw_path: str = ""  # e.g., "DSM_mesonet_2024.epw"

# -------------------------
# Logging
# -------------------------
# If empty, mesonet_to_epw.py will write a log file next to the output EPW.
log_file_path: str = ""
log_rotation: str = "10 MB"
log_retention: str = "7 days"

# -------------------------
# EPW overwrite behavior
# -------------------------
epw_min_fields: int = 35

# Mapping behavior: Mesonet 'valid' hour (0-23) maps to EPW hour (1-24) by adding +1.
hour_offset_for_epw: int = 1

# Leap-year handling:
# If True, skip all Mesonet records on Feb 29 to fit a 365-day (8760-hour) EPW.
skip_feb29: bool = True
