# Mesonet → EPW (Des Moines, IA)

Builds an EnergyPlus Weather (EPW) file for Des Moines by overlaying real
Iowa Environmental Mesonet (ASOS) observations — dry-bulb temperature,
dewpoint, relative humidity, wind direction/speed — onto a base TMY EPW
template.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

1. Edit `weather_vars_config.py`:
   - `start_year`/`start_month`/`start_day` and `end_year`/`end_month`/`end_day`
     set the Mesonet query window. `end_*` is exclusive — use the day
     *after* your desired last day (e.g. for all of 2024, end on
     2025-01-02).
   - `base_epw_path` / `output_epw_path` control the input template and
     output location. Leave `output_epw_path` empty to auto-generate a
     name next to the base file.
2. Run from the repo root:

   ```bash
   python mesonet_to_epw.py
   ```

Each run writes a log file next to the output EPW summarizing the request
and how many hourly rows were replaced.

## Station

Default station is `DSM` (Des Moines International Airport),
lat 41.534, lon -93.6531.

## Solar radiation (NSRDB)

Set `use_nsrdb_radiation = True` in `weather_vars_config.py` (on by default)
to also pull GHI/DNI/DHI radiation from NREL's NSRDB and write it into the
EPW. This requires a free NSRDB API key:

```bash
cp secrets/nsrdb_api_key.example.txt secrets/nsrdb_api_key.txt
# edit secrets/nsrdb_api_key.txt and paste your key (one line, no quotes)
```

Get a free key at https://developer.nlr.gov/signup/. The `secrets/`
directory (except the `.example.txt` placeholder) is gitignored, so the key
never gets committed.

`nsrdb_year` is independent of the Mesonet date range — set it to whatever
year NSRDB has actually published if it lags behind your Mesonet period.
The script hard-stops with a clear error if `nsrdb_year` is past the
`NSRDB_MAX_YEAR` safety cap in `mesonet_to_epw.py` (bump that constant once
NREL/NLR publishes a newer year).

NREL was renamed the National Laboratory of the Rockies (NLR) and its API
domain moved from `nrel.gov` to `nlr.gov` (old domain retired 2026-05-29).
The script already targets `developer.nlr.gov` / the GOES Aggregated v4
endpoint — existing NSRDB API keys keep working, only the domain changed.
Note the v4 endpoint doesn't expose a downwelling-IR attribute, so EPW field
12 (Horizontal Infrared Radiation) is left at the base template's value.

## Generating multiple years

The pipeline is config-driven and handles one date range per run. To build
both a 2024 and 2025 DSM EPW, run once, edit the four fields below in
`weather_vars_config.py`, then run again:

| | Run 1 | Run 2 |
|---|---|---|
| `start_year` / `end_year` | 2024 / 2025 | 2025 / 2026 |
| `end_month`/`end_day` | 1 / 2 | 1 / 2 |
| `nsrdb_year` | 2024 | 2025 |

Each run's output filename is auto-tagged with the date range and NSRDB
year, e.g. `base_EPW_file_DSM_mesonet_20240101_to_20250102_nsrdb2024_rad.epw`.

## Leap years

Mesonet source years that are leap years (e.g. 2024) have their Feb 29
records skipped by default (`skip_feb29 = True`) so the output stays a
standard 365-day / 8760-hour EPW.

## Other scripts

Field-station (CR300) validation and wind-speed patching scripts — not
required to generate a DSM EPW — live on the `experimental` branch.
