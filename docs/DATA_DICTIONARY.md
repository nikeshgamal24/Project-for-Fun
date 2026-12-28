# Data dictionary

The files in `data/processed/`: the first three are written by `src/load.py` (milestone 1), the two feature files by `src/features.py` (milestone 2). All numbers below were read from the files on 2026-12-27.
The examples are from **Wednesday, July 16, 2025, 4 to 5 PM Eastern** (hour ending 17 = 21:00 UTC).

## The files

| File | What it contains | One row means | Rows | Made from | Used later by |
| --- | --- | --- | --- | --- | --- |
| `hourly.csv` | The main table: Duke's total demand, the official forecast, weather and calendar | One hour for Duke's whole Carolinas area | 26,184 (2024-01-01 to 2026-12-26) | The three-area rows (below), `weather_cities.csv` and the `holidays` library | Milestone 1 charts and report; milestone 2 features, folds and baseline; milestones 3 and 4 training and testing; milestone 5 app |
| `area_hourly.csv` | The same hours, but one row per grid area, before adding up | One hour for one area (DUK, CPLE or CPLW) | 78,552 (3 × 26,184) | The six EIA-930 CSV files in `data/raw/` | Milestone 1 report (before and after tables); milestone 4 check of the July 25, 2026 CPLE forecast |
| `weather_cities.csv` | The saved weather download, so reruns give the same weather | One hour for one city | 157,248 (6 cities × 26,208 hours, 2024-01-01 00:00 to 2026-12-27 23:00 UTC) | Open-Meteo Previous Runs API | `src/load.py` (read on reruns instead of downloading again); milestone 1 report |

| `features_hourly.csv` | The inputs for the hourly model, the baseline, the target and the official forecast | One hour of day D | 26,184 (same hours as `hourly.csv`) | `hourly.csv` | Milestone 2 baseline scores; milestones 3 and 4 hourly models |
| `features_daily.csv` | The inputs for the high-demand model, plus the real and official peaks | One day D | 1,091 (2024-01-01 to 2026-12-26) | `hourly.csv` | Milestone 2 official warning scores; milestones 3 and 4 high-demand models |

`area_hourly.csv` is saved **after** cleaning, so its 0 MW forecasts are already empty.

The high-demand **label** is not stored in `features_daily.csv`, because its limit is learned again inside each fold (see `reports/m2/details.md`).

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

## Columns of the feature files (milestone 2)

D is the day predicted. Examples are Wednesday, July 16, 2025; hourly ones are for hour ending 17. `utc_end`, `date`, `hour_number`, `local_end`, `weekday`, `month`, `is_holiday`, `humidity`, `demand` and `forecast` are copied from `hourly.csv` and mean the same as above.

| File | Column | Simple meaning | Unit | Example | When it can be empty |
| --- | --- | --- | --- | --- | --- |
| features_hourly | `hour` | Hour ending on the Eastern clock (midnight = 24). Differs from `hour_number` on clock-change days | 1-24 | `17` | Never |
| features_hourly | `temp_f` | The 2-day-old forecast temperature in °F | °F | `92.31` | 462 hours before 2024-01-20 12:00 UTC |
| features_hourly | `heating_deg` | max(0, 65 − `temp_f`): how much heating is needed | °F | `0.0` | Same as `temp_f` |
| features_hourly | `cooling_deg` | max(0, `temp_f` − 65): how much cooling is needed | °F | `27.31` | Same as `temp_f` |
| features_hourly | `same_hour_d2` | Adjusted demand at the same clock hour on D-2 | MW | `33660` (Jul 14) | 48 hours: Jan 1-2, 2024 (no D-2 in the data) |
| features_hourly | `same_hour_d7` | Adjusted demand at the same clock hour on D-7 | MW | `33759` (Jul 9) | 168 hours: Jan 1-7, 2024 |
| features_hourly | `avg_d8_d2` | Average adjusted demand over all hours of D-8 to D-2 | MW | `24962.4` (Jul 8-14) | 192 hours: Jan 1-8, 2024 |
| features_hourly | `baseline` | The baseline guess: same as `same_hour_d7` | MW | `33759` | Same as `same_hour_d7` |
| features_daily | `temp_max`, `temp_min`, `temp_avg` | Highest, lowest and average forecast temperature of D | °F | `92.88`, `72.80`, `81.76` | 20 days (Jan 1-20, 2024: weather missing or incomplete) |
| features_daily | `weather_ok` | True if every hour of D has weather | True/False | `True` | Never |
| features_daily | `peak` | Highest real demand of D. Used only for the label | MW | `32293` | 3 days: Nov 2, 2025, Nov 1, 2026, Dec 26, 2026 |
| features_daily | `demand_ok` | True if every hour of D has real demand. Only such days get a label | True/False | `True` | Never |
| features_daily | `official_peak` | Highest hour of the official forecast for D. Used for the official warning, never as an input | MW | `32873` | 28 days: Nov 2, 2025, Nov 1, 2026 and Jan 17-Feb 11, 2026 |
| features_daily | `forecast_ok` | True if every hour of D has an official forecast | True/False | `True` | Never |
| features_daily | `peak_d2`, `peak_d7` | Highest adjusted demand on D-2 and D-7 | MW | `33660`, `33759` | 2 and 7 days at the start of January 2024 |

**Ranges in `hourly.csv`:** `temp_c` from −11.1 to 38.7 °C, and `humidity` from 17.0 to 99.6%.

## Files of milestone 3

Written by `src/train.py`, from 2024 and 2025 only. These are the results of the fine search. The same three files with `_wide` in the name hold the wide search that came before it (112 hourly and 37 warning combinations, 745 trainings). `m3_training.log` is the progress log of the last training.

| File | One row is | Columns |
| --- | --- | --- |
| `m3_hourly_predictions.csv` (8,735 rows) | One check hour of 2025 | `utc_end`, `date`, `hour`, `fold`, real `demand`, official `forecast`, `baseline`, and one forecast column (MW) for each of the 173 hourly combinations |
| `m3_daily_predictions.csv` (364 rows) | One check day of 2025 | `date`, `fold`, real `peak`, the fold's `limit`, `high` (1 = high-demand), `official_warn`, and one score column for each of the 32 warning combinations. SVM scores are distances, not probabilities |
| `m3_training_scores.csv` (1,025 rows) | One training | `question`, `model`, `label` (model and settings), `fold`, `rows` (training rows), `train_score` (MAE for hourly, PR-AUC for daily) |

### Settings files in `reports/m3/`

Written by `src/compare.py`.

| File | What is in it |
| --- | --- |
| `best_params.json` | For every model: the settings we use, training score, fold score, and the score in each fold (empty for the warning models in fold 2, which has no high days) |
| `choices.json` | The final choice for the 2026 test: the hourly model, its settings, and the warning rule |
| `all_params.csv` (205 rows) | Every combination of the fine search: `question`, `model`, `rank` within its model (1 = best), `settings`, `training_score`, `fold_score`, `used` (yes = the settings we use) |
| `*_wide.*` | The same three files from the wide search (149 combinations, without the `used` column) |
| `my_tries.csv` | Your own tries with `src/try_params.py`. It appears after the first try |

## Files of milestone 4

Written once by `src/final_test.py`, in `reports/m4/` and in git, so the app can use them. `src/final_report.py` only reads them. The same files for the 2025 rehearsal are in `data/processed/m4_rehearsal/`.

| File | One row is | Columns |
| --- | --- | --- |
| `predictions_2026.csv` (8,591 rows) | One hour of a complete day | `utc_end`, `date`, `hour` (hour ending), `real_demand`, `our_forecast`, `official_forecast` (empty on 26 days), `baseline`, all in MW |
| `days_2026.csv` (358 rows) | One complete day | `date`, `real_peak`, `our_peak`, `official_peak`, `limit`, `above_limit` (our highest hour minus the limit), `high` (1 = high-demand), `our_warning`, `official_warning` (empty on 26 days) |
| `importance_2026.csv` (45 rows) | One input mixed up once | `input`, `repeat` (1 to 5), `mae_grows_by` (MW) |
| `run_2026.json` | – | When the test ran, the commit, the settings, the training days and the limit |
| `comparison_hours_2026.csv` (8,591 rows) | One hour of a complete day | Extra comparison, by `src/extra_compare.py`: the columns of `predictions_2026.csv`, but one forecast column (MW) per model, plus `Average of 3` and `Stack` |
| `comparison_days_2026.csv` (358 rows) | One complete day | Extra comparison: `real_peak`, `limit`, `high`, and the warning (1 = yes) of each model. The `score` columns are what the cutoffs are compared with |
| `comparison_run_2026.json` | – | Extra comparison: when it ran, the commit, training errors, stack weights and cutoffs |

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
                                                                                     │
                                                       (src/features.py, milestone 2)│
                                                                   ┌─────────────────┴─────────────────┐
                                                                   ▼                                   ▼
                                                     features_hourly.csv (26,184)          features_daily.csv (1,091)
```
