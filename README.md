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

## Leap years

Mesonet source years that are leap years (e.g. 2024) have their Feb 29
records skipped by default (`skip_feb29 = True`) so the output stays a
standard 365-day / 8760-hour EPW.
