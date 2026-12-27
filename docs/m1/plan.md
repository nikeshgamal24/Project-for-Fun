# Milestone 1: Setup, load, clean, explore

## 1. Plan

### What and why

Set up the project, then turn the six EIA files, the weather and the holidays into one clean hourly table for Duke Energy's Carolinas area. Every later milestone uses this table, so we first need to know where its gaps are.

### Data problems found in the CSV files (checked 2026-12-27)

| Problem | What I found | Planned handling |
| --- | --- | --- |
| Different columns | The 2024 Jan–Jun file has 44 columns. The others have 65 | Read only the columns we need. All files have them |
| Nov 2, 2025 (training day) | Real demand and forecast missing for all 25 hours. Adjusted demand is missing for hour 25 only | No target that day. Adjusted values can still feed the past-demand features |
| Nov 1, 2026 | The same problem | No target that day |
| Dec 26, 2026 | No demand yet. The forecast is there | No target that day |
| Jan 17–Feb 11, 2026 | Official forecast is **0** for 1,104 hours (CPLE 480, CPLW 600, DUK 24) | Treat as missing. Score the official forecast without those hours |
| Jul 25, 2026, CPLE | Forecast far too low in **hours 1 to 13**, not only 2 to 8 (−74% at hour 2, −12% at hour 13) | Keep it. Report the official error with and without this day |
| Weather gap (found while building) | Open-Meteo has no `_previous_day2` values before 2024-01-20 12:00 UTC, in any of 4 models. No other gaps up to Dec 26, 2026 | **Approved:** training days start **Jan 21, 2024**, not Jan 9. Demand from Jan 1–20 still feeds past-demand features |
| Other checks | No duplicate hours. No commas in numbers. No hour-to-hour jumps above 15% in the 2024–2025 total. Nov 3, 2024 is complete | Nothing to fix |

2026 is only loaded and counted, never charted.

### What you will get

- Folders from section 9, `.venv`, `requirements.txt` and `.gitignore` (this excludes `data/raw/` and `data/processed/`).
- The six CSV files **moved** to `data/raw/`, unchanged. I will compare checksums before and after the move.
- `src/load.py`, which builds `data/processed/hourly.csv`. Each row is one UTC hour, with:
  - date, hour and weekday in Eastern time
  - real, adjusted and official-forecast totals
  - weighted temperature and humidity
  - a holiday flag
- Weather: one small test request first, then `_previous_day2` temperature and humidity for the six cities, Jan 1, 2024 to Dec 26, 2026.
  - Each area's temperature is the mean of its cities.
  - The three area values are then averaged, weighted by each area's share of 2024–2025 demand. Its share is about 62% DUK, 35% CPLE and 3% CPLW (I will check this in the code).
- Holidays: US with North Carolina, 2024 to 2026.
- Three charts in `reports/m1/charts/`, from 2024–2025 only: demand by hour, demand by month, and daily demand against temperature. **Added later at your request:** a fourth chart, holiday effect.
- `reports/m1/report.md`: date range, missing hours, duplicates and each cleaning choice. (Later expanded at your request: data sources, the three areas, before-and-after tables, step-by-step chart explanations.)
- `tests/test_load.py`.

### New ML ideas

- **Hour ending and UTC:** a row covers the hour that ends at its time. We join on UTC because the Eastern clock repeats one hour in November.
- **Real vs adjusted demand:** EIA fills some gaps in the adjusted column, sometimes with the forecast itself. So we train and score only on real demand.
- **Weighted average:** a city's weather counts more if its area uses more power.

### Checks (yes/no)

1. Are the six files in `data/raw/` with the same checksums?
2. Is a total missing whenever any of the three areas is missing? (tested)
3. Does a 25-hour day give 25 different UTC hours, and a 23-hour day 23? (tested)
4. Are the 2026 forecast zeros stored as missing? (tested)
5. Does the weather cover every hour from 2024-01-20 12:00 UTC to Dec 26, 2026, with no `_previous_day1` data?
6. Do the charts use only 2024–2025? (four charts after the holiday chart was added)
7. Do all tests pass?
8. **Done when:** does the report show date range, missing hours and duplicates, with each cleaning choice written down?

### Decisions (approved)

1. July 25, 2026: the "without" version leaves out the whole day.
2. A forecast of 0 counts as missing.
3. `git init` done.
4. Weather starts 2024-01-20 12:00 UTC, so training days start Jan 21, 2024.
