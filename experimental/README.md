# Experimental scripts

Exploratory validation and patching scripts built around the CR300
field-station logger at Ames, IA. None of these are required to generate
the Des Moines EPW (see `main` branch) — they were used to sanity-check the
mesonet+NSRDB pipeline against ground-truth station data.

These are one-off/example scripts, not a polished pipeline: several have
hardcoded paths and placeholder credentials in a `CONFIG` block at the top
that you'll need to edit before running.

## Scripts

- **`validate_epw_vs_cr300.py`** — Compares an updated EPW (GHI, dry-bulb,
  RH) against CR300 field measurements for the same period. Aligns on
  (Month, Day, Hour); reports bias/MAE/RMSE/Pearson r and saves plots to
  `epw_validation_output/`.
- **`validate_solar_radiation.py`** — Validates CR300 field-measured GHI
  directly against NSRDB satellite-derived GHI (independent of any EPW),
  with a clear-sky filter. Has its own placeholder NSRDB credentials in its
  `CONFIG` block — fill those in (see main branch README for how to get a
  key) before running.
- **`patch_epw_wind_cr300.py`** — Overwrites EPW wind speed/direction using
  CR300 high-resolution measurements, back-calculated through the ASHRAE
  log-law wind profile to the EPW's 10 m/open-country reference height.

## Data

`data/CR300_3_Table1.dat` — raw Campbell TOA5 datalogger export used by all
three scripts above.

## Known caveats

- `validate_solar_radiation.py`'s docstring still references the retired
  `developer.nrel.gov` domain (NREL renamed to National Laboratory of the
  Rockies / NLR, API moved to `developer.nlr.gov`) — update the URL before
  running.
- Paths under each script's `CONFIG` block point at specific Ames EPW/output
  locations from when they were written; repoint them to your own files.
