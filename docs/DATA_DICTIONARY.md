# Data dictionary

The files in `data/processed/`, written by `src/load.py`. All numbers below were read from the files on 2026-12-27.
The examples are from **Wednesday, July 16, 2025, 4 to 5 PM Eastern** (hour ending 17 = 21:00 UTC).

## The three files

| File | What it contains | One row means | Rows | Made from | Used later by |
| --- | --- | --- | --- | --- | --- |
| `hourly.csv` | The main table: Duke's total demand, the official forecast, weather and calendar | One hour for Duke's whole Carolinas area | 26,184 (2024-01-01 to 2026-12-26) | The three-area rows (below), `weather_cities.csv` and the `holidays` library | Milestone 1 charts and report; milestone 2 features, folds and baseline; milestones 3 and 4 training and testing; milestone 5 app |
| `area_hourly.csv` | The same hours, but one row per grid area, before adding up | One hour for one area (DUK, CPLE or CPLW) | 78,552 (3 × 26,184) | The six EIA-930 CSV files in `data/raw/` | Milestone 1 report (before and after tables); milestone 4 check of the July 25, 2026 CPLE forecast |
| `weather_cities.csv` | The saved weather download, so reruns give the same weather | One hour for one city | 157,248 (6 cities × 26,208 hours, 2024-01-01 00:00 to 2026-12-27 23:00 UTC) | Open-Meteo Previous Runs API | `src/load.py` (read on reruns instead of downloading again); milestone 1 report |

`area_hourly.csv` is saved **after** cleaning, so its 0 MW forecasts are already empty.

## Every column

| File | Column | Simple meaning | Unit | Example (Jul 16, 2025, 4-5 PM) | When it can be empty |
| --- | --- | --- | --- | --- | --- |
| hourly, area_hourly | `utc_end` | When the hour ends, in world time (UTC). Used to match tables | date and time, UTC | `2025-07-16 21:00:00` | Never |
| hourly, area_hourly | `date` | The day in Eastern time | date | `2025-07-16` | Never |
| hourly, area_hourly | `hour_number` | EIA's hour count for that day: 1 to 24, or 1 to 23 (March clock change), or 1 to 25 (November clock change) | count | `17` | Never |
| hourly, area_hourly | `local_end` | When the hour ends on the Eastern clock. Midnight is the next date's 00:00 | date and time, Eastern | `2025-07-16 17:00:00` | Never |
| hourly | `demand` | Real power used in the hour, all three areas added up. **The value we predict** | MW (average over the hour, so also MWh) | `32293` | 74 hours: all of Nov 2, 2025 and Nov 1, 2026 (25 hours each) and Dec 26, 2026 (24 hours) |
| hourly | `demand_adjusted` | Real demand with some gaps filled by EIA. Only for past-demand inputs | MW | `32293` | 26 hours: hour 25 of Nov 2, 2025 and Nov 1, 2026, and all of Dec 26, 2026 |
| hourly | `forecast` | The official day-ahead forecast, three areas added up. **The forecast to beat** | MW | `32873` | 674 hours: Nov 2, 2025 and Nov 1, 2026 (all day), and every hour of Jan 17 to Feb 11, 2026 (a 0 MW forecast in at least one area) |
| hourly, weather_cities | `temp_c` | Forecast temperature, predicted about 2 days earlier. In `hourly`, the weighted average of the six cities | °C | hourly: `33.50` (92.3 °F); Charlotte: `35.0` | hourly: 462 hours before 2024-01-20 12:00 UTC. weather_cities: 2,808 rows (6 × 468), same reason |
| hourly, weather_cities | `humidity` | Forecast relative humidity, predicted about 2 days earlier, combined the same way | % | hourly: `43.15`; Charlotte: `36.0` | Same as `temp_c` |
| hourly | `weekday` | Day of the week from the Eastern date. 0 = Monday ... 6 = Sunday | number 0-6 | `2` (Wednesday) | Never |
| hourly | `month` | Month from the Eastern date | number 1-12 | `7` | Never |
| hourly | `is_holiday` | 1 if the date is a US or North Carolina holiday, else 0 | 0 or 1 | `0` (July 4, 2025 is `1`) | Never. 1,032 hours (43 days) are `1` |
| area_hourly | `area` | The grid area: `DUK` (around Charlotte), `CPLE` (around Raleigh), `CPLW` (around Asheville) | code | `DUK` | Never |
| area_hourly | `demand` | Real demand of this area | MW | DUK `20351`, CPLE `11138`, CPLW `804` | 222 rows (the same 74 hours × 3 areas) |
| area_hourly | `demand_adjusted` | Adjusted demand of this area | MW | DUK `20351` | 78 rows (26 hours × 3 areas) |
| area_hourly | `forecast` | Official forecast of this area. A 0 MW forecast is stored as empty | MW | DUK `20324`, CPLE `11800`, CPLW `749` | 1,254 rows: 1,104 that were 0 MW (Jan-Feb 2026) and 150 on the two November clock-change days |
| area_hourly | `source_file` | Which raw EIA file the row came from | file name | `EIA930_BALANCE_2025_Jul_Dec.csv` | Never |
| weather_cities | `utc` | The moment the forecast is for, in UTC. Matched to `utc_end` in `hourly` | date and time, UTC | `2025-07-16 21:00:00` | Never |
| weather_cities | `city` | One of Charlotte, Greensboro, Greenville SC, Raleigh, Wilmington, Asheville | name | `Charlotte` | Never |
| weather_cities | `area` | The grid area the city belongs to | code | `DUK` | Never |

**Ranges in `hourly.csv`:** `temp_c` from −11.1 to 38.7 °C, and `humidity` from 17.0 to 99.6%.

## From raw files to processed files

```
data/raw/
  6 × EIA930_BALANCE_*.csv ──(keep 3 areas, 8 columns; 0 MW forecast → empty)──► area_hourly.csv  (78,552 rows)
                                                                                     │
                                                                          (add the 3 areas per hour)
                                                                                     ▼
Open-Meteo API ──(6 cities, 2-day-old forecast)──► weather_cities.csv ──(average, weight)──► hourly.csv  (26,184 rows)
                                                                                     ▲
holidays library (US + North Carolina) ──────────────────────────────(holiday mark)──┘
```
