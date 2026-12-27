# Milestone 1 details: setup, load, clean, explore

Made by `src/explore.py`. Every number below comes from that run. Charts use 2024 and 2025 only. The short version is [report.md](report.md).

## 1. Where the data comes from

| Source | What we take | Link |
| --- | --- | --- |
| EIA-930 (U.S. Energy Information Administration) | Hourly real demand and the official day-ahead forecast for each grid area, in six half-year CSV files | https://www.eia.gov/electricity/930-content/about.html |
| Open-Meteo Previous Runs API | Forecast temperature and humidity, as predicted 2 days earlier (`_previous_day2`), for six cities | https://open-meteo.com/en/docs/previous-runs-api |
| Python `holidays` library | US public holidays plus North Carolina state holidays | https://pypi.org/project/holidays/ |

## 2. What the three Duke areas are

A **balancing authority** is the grid operator that keeps electricity supply and demand equal in its area at every moment. EIA reports demand for each one. Duke Energy runs three in the Carolinas:

| Code | Name | Around | Share of 2024-2025 demand |
| --- | --- | --- | --- |
| `DUK` | Duke Energy Carolinas | Charlotte | 61.9% |
| `CPLE` | Duke Energy Progress East | Raleigh | 35.4% |
| `CPLW` | Duke Energy Progress West | Asheville | 2.7% |

Our target is the sum of the three: **Duke Energy's Carolinas area**, not all of North or South Carolina.

## 3. What we did, with before and after

The example day is **Wednesday, July 16, 2025**, hour ending 17 (4-5 PM Eastern), unless a step names another day. *empty* means the value is missing.

### Step 1: raw CSV rows → only the three areas and the columns we need

**Before** (5 of the 61 grid areas in `EIA930_BALANCE_2025_Jul_Dec.csv`; 6 of its 65 columns shown):

| Balancing Authority | Data Date | Hour Number | Demand (MW) | Net Generation (MW) | Total Interchange (MW) |
| --- | --- | --- | --- | --- | --- |
| CPLE | 07/16/2025 | 17 | 11138 | 11329 | 191 |
| CPLW | 07/16/2025 | 17 | 804 | 832 | 28 |
| DUK | 07/16/2025 | 17 | 20351 | 18999 | -1352 |
| SC | 07/16/2025 | 17 | 4426 | 3412 | -1014 |
| SCEG | 07/16/2025 | 17 | 4540 | 4394 | -146 |

**After** (only `DUK`, `CPLE`, `CPLW`; 8 columns, renamed):

| area | date | hour_number | utc_end | demand | demand_adjusted | forecast |
| --- | --- | --- | --- | --- | --- | --- |
| CPLE | 2025-07-16 | 17 | 2025-07-16 21:00 | 11,138 | 11,138 | 11,800 |
| CPLW | 2025-07-16 | 17 | 2025-07-16 21:00 | 804 | 804 | 749 |
| DUK | 2025-07-16 | 17 | 2025-07-16 21:00 | 20,351 | 20,351 | 20,324 |

- **What:** this file goes from 267,218 rows × 65 columns to 13,251 rows × 8 columns. All six files together give 78,552 area rows.
- **Why:** we only predict Duke's area, and only need demand, the official forecast and the times.
- **Why it matters:** the kept part is small enough to check by eye and fast to work with.
- **Where:** `src/load.py`, `read_eia_file`.

### Step 2: three area rows → one total per hour

**Before** (hours ending 17 and 18):

| area | hour_number | demand | demand_adjusted | forecast |
| --- | --- | --- | --- | --- |
| CPLE | 17 | 11,138 | 11,138 | 11,800 |
| CPLE | 18 | 11,064 | 11,064 | 11,761 |
| CPLW | 17 | 804 | 804 | 749 |
| CPLW | 18 | 818 | 818 | 755 |
| DUK | 17 | 20,351 | 20,351 | 20,324 |
| DUK | 18 | 20,356 | 20,356 | 20,246 |

**After:**

| hour_number | utc_end | demand | demand_adjusted | forecast |
| --- | --- | --- | --- | --- |
| 17 | 2025-07-16 21:00 | 32,293 | 32,293 | 32,873 |
| 18 | 2025-07-16 22:00 | 32,238 | 32,238 | 32,762 |

- **What:** for hour 17, 20,351 + 11,138 + 804 = 32,293 MW. The same is done for adjusted demand and the forecast. 78,552 area rows become 26,184 hourly rows.
- **Why:** the target is Duke's whole Carolinas area.
- **Why it matters:** every later step works on this one total.
- **Where:** `src/load.py`, `add_areas`.

### Step 3: a missing area → total left empty (Sunday, November 2, 2025, clock change)

**Before** (hours 1 and 25 of this 25-hour day):

| area | hour_number | demand | demand_adjusted | forecast |
| --- | --- | --- | --- | --- |
| CPLE | 1 | *empty* | 5,812 | *empty* |
| CPLE | 25 | *empty* | *empty* | *empty* |
| CPLW | 1 | *empty* | 479 | *empty* |
| CPLW | 25 | *empty* | *empty* | *empty* |
| DUK | 1 | *empty* | 10,140 | *empty* |
| DUK | 25 | *empty* | *empty* | *empty* |

**After:**

| hour_number | demand | demand_adjusted | forecast |
| --- | --- | --- | --- |
| 1 | *empty* | 16,431 | *empty* |
| 25 | *empty* | *empty* | *empty* |

- **What:** if any of the three areas is empty in an hour, the total for that column is left empty. On this day real demand and the forecast are empty for all 25 hours, so the day has no target. Adjusted demand exists for hours 1 to 24, so it can still feed past-demand features later.
- **Why:** adding only two areas would look like a sudden drop in demand, and a model would learn a fake drop.
- **Why it matters:** in our files, hours where only some of the areas are missing: **0**. The areas are always missing together. The rule is still tested with made-up rows.
- **Where:** `src/load.py`, `add_areas`.

### Step 4: official forecast of 0 MW → missing (Thursday, January 22, 2026)

**Before** (as published):

| area | date | hour_number | demand | forecast |
| --- | --- | --- | --- | --- |
| CPLE | 2026-01-22 | 17 | 6,620 | 0 |
| CPLW | 2026-01-22 | 17 | 632 | 0 |
| DUK | 2026-01-22 | 17 | 12,946 | 12,572 |

**After**, per area and as a total:

| area | date | hour_number | demand | forecast |
| --- | --- | --- | --- | --- |
| CPLE | 2026-01-22 | 17 | 6,620 | *empty* |
| CPLW | 2026-01-22 | 17 | 632 | *empty* |
| DUK | 2026-01-22 | 17 | 12,946 | 12,572 |

| date | hour_number | demand | forecast |
| --- | --- | --- | --- |
| 2026-01-22 | 17 | 20,198 | *empty* |

- **What:** a forecast of exactly 0 MW is stored as empty. This happens in 1,104 area-hours, all between Jan 17 and Feb 11, 2026. Real demand was not changed.
- **Why:** no grid area expects to use 0 MW. It means the forecast was not sent.
- **Why it matters:** if we kept the zeros, the total would be only the other areas, and the official forecast would look far worse than it is when we score it in milestone 4.
- **Where:** `src/load.py`, `clean_area_rows`. 2026 is only shown here to explain this rule.

### Step 5: six cities' weather → one temperature and humidity

**Before** (forecast made 2 days earlier, for 2025-07-16 21:00:00 UTC = hour ending 17 Eastern):

| city | area | temp_c | humidity |
| --- | --- | --- | --- |
| Charlotte | DUK | 35.00 | 36.00 |
| Greensboro | DUK | 33.70 | 41.00 |
| Greenville SC | DUK | 34.80 | 37.00 |
| Raleigh | CPLE | 32.80 | 46.00 |
| Wilmington | CPLE | 31.90 | 53.00 |
| Asheville | CPLW | 25.80 | 78.00 |

**After**, first the mean of each area's cities, then weighted by area share:

| area | temp_c | humidity | weight |
| --- | --- | --- | --- |
| DUK | 34.50 | 38.00 | 0.619 |
| CPLE | 32.35 | 49.50 | 0.354 |
| CPLW | 25.80 | 78.00 | 0.027 |

Temperature = 0.619 × 34.50 + 0.354 × 32.35 + 0.027 × 25.80 = **33.50 °C (92.3 °F)**. Humidity, the same way: **43.2%**.

- **What:** one temperature and one humidity per hour for the whole area.
- **Why:** demand depends on the weather where people live. An area that uses more power gets more weight.
- **Why it matters:** a single Charlotte reading would miss the coast (Wilmington) and the mountains (Asheville).
- **Where:** `src/load.py`, `area_shares` and `combine_weather`.

### Step 6: total → total with weather and holiday

**Before:**

| hour_number | utc_end | demand | forecast |
| --- | --- | --- | --- |
| 15 | 2025-07-16 19:00 | 31,432 | 32,150 |
| 16 | 2025-07-16 20:00 | 32,002 | 32,669 |
| 17 | 2025-07-16 21:00 | 32,293 | 32,873 |
| 18 | 2025-07-16 22:00 | 32,238 | 32,762 |
| 19 | 2025-07-16 23:00 | 31,541 | 32,151 |

**After** (`temp_f` and `weekday_name` are shown only to help reading):

| hour_number | demand | temp_c | temp_f | humidity | weekday | weekday_name | month | is_holiday |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 15 | 31,432 | 33.82 | 92.88 | 42.77 | 2 | Wednesday | 7 | 0 |
| 16 | 32,002 | 33.58 | 92.44 | 42.80 | 2 | Wednesday | 7 | 0 |
| 17 | 32,293 | 33.50 | 92.31 | 43.15 | 2 | Wednesday | 7 | 0 |
| 18 | 32,238 | 31.45 | 88.61 | 51.10 | 2 | Wednesday | 7 | 0 |
| 19 | 31,541 | 30.56 | 87.02 | 55.09 | 2 | Wednesday | 7 | 0 |

- **What:** each hour gets the weather for the same UTC hour, the weekday (0 = Monday) and month from the Eastern date, and a holiday flag. July 16 is not a holiday (0). For comparison, July 4, 2025 has `is_holiday` = 1.
- **Why:** weather, weekday and holidays are the main things that change demand.
- **Why it matters:** we join on UTC because the Eastern clock repeats an hour in November and UTC never does.
- **Where:** `src/load.py`, `build` and `holiday_dates`.

## 4. Why 710 of 731 days can be used

| | Days |
| --- | --- |
| All days in 2024 and 2025 | 731 |
| − Jan 1 to Jan 20, 2024: no 2-day-old weather forecast before 2024-01-20 12:00 UTC | − 20 |
| − days with missing real demand: 2025-11-02 | − 1 |
| − other days with missing weather | − 0 |
| **Usable training days** | **710** |

731 − 20 − 1 − 0 = **710**. Demand from Jan 1 to 20, 2024 is still kept, because milestone 2 uses it for past-demand features.

## 5. The charts (2024 and 2025 only)

### Chart 1: demand by hour of day

![By hour](charts/by_hour.png)

1. **What it shows:** how much power is used at each hour of a typical day, one line per season.
2. **How one point is made** (made-up numbers): three summer days at hour 17 used 28.0, 29.5 and 30.1 GW. The point is (28.0 + 29.5 + 30.1) / 3 = **29.2 GW**.
3. **In the real data:** the summer point at hour 17 averages **184** hours (every hour ending 17 in Jun, Jul and Aug of 2024 and 2025). Result: **29.1 GW**. Our example day, July 16, 2025, is one of them, at 32.3 GW.
4. **The full chart:** 4 seasons × 24 hours = **96 averages**. Seasons: Winter = Dec, Jan, Feb (181 days); Spring = Mar, Apr, May (184 days); Summer = Jun, Jul, Aug (184 days); Fall = Sep, Oct, Nov (181 days). Days with missing real demand are left out. The hour is read from the Eastern clock, so the clock-change days line up.
5. **Code:** `d.groupby(["season", "hour"])["demand"].mean()`
6. **What it tells us:** summer peaks at hour ending 17 (4-5 PM, 29.1 GW), from air conditioning. Winter peaks at hour ending 8 (7-8 AM, 24.9 GW), from heating on cold mornings, with a second peak in the evening. So the hours to avoid change with the season. **What it hides:** an average day is not an extreme day. In a heat wave the peak is much higher, and a very cold morning can beat any summer afternoon.

### Chart 2: demand by month

![By month](charts/by_month.png)

1. **What it shows:** the average amount of power used per hour in each month.
2. **How one bar is made** (made-up numbers): three July hours used 20, 25 and 30 GW. The bar is (20 + 25 + 30) / 3 = **25 GW**.
3. **In the real data:** the July bar averages all **1,488** July hours with real demand in 2024 and 2025 (31 days × 24 hours × 2 years). Result: **24.6 GW**.
4. **The full chart:** 12 months, each from both years together. Smallest month: 1,368 hours; largest: 1,488.
5. **Code:** `train.groupby("month")["demand"].mean()`
6. **What it tells us:** the highest months are Jul (24.6 GW) and Jan (23.4 GW), one summer and one winter. The lowest are Oct (17.0 GW) and Apr (17.1 GW). So high-demand days will bunch in summer and winter. **What it hides:** night and day are mixed into one number, and with only two years, one unusual month (a very cold January) moves its bar a lot.

### Chart 3: daily demand against forecast temperature

![Against temperature](charts/vs_temperature.png)

1. **What it shows:** each dot is one day: how warm the forecast said it would be, and how much power was used.
2. **How one dot is made** (made-up numbers, 3 hours instead of 24): forecast temperatures 70, 80 and 90 °F give (70 + 80 + 90) / 3 = 80 °F. Demand 20, 25 and 30 GW gives 25 GW. The dot sits at (80 °F, 25 GW).
3. **In the real data:** July 16, 2025 has 24 hours. Their average forecast temperature is **81.8 °F** and their average demand is **25.8 GW**: that is one dot.
4. **The full chart:** one dot for each of the **710** usable days.
5. **Code:** `train.groupby("date").agg(demand=("demand", "mean"), temp=("temp_c", "mean"))`
6. **What it tells us:** the shape is a **U**. Demand is lowest at about 60-65 °F (16.4 GW on average, over days in 5 °F bands with at least 10 days) and rises when it gets colder or hotter. A straight line cannot follow a U, so milestone 2 adds heating and cooling degrees. **What it hides:** humidity, weekday and holidays also move demand, and one daily average hides the hourly peak.

**Words used in this chart:**

- **2-day-ahead forecast:** the temperature a weather model predicted for that hour, from a run made about 48 hours earlier. On the morning before day D, this forecast already exists. We never use the real measured temperature, because the model will not have it when it predicts.
- **Heating degrees:** how far the temperature is *below* a mild level, usually 65 °F: max(0, 65 − temperature). They measure how much heating is needed. The coldest usable day, 2025-01-22, averaged 24.4 °F, so 65 − 24.4 = **40.6 heating degrees**. July 16, 2025 has 0.
- **Cooling degrees:** how far the temperature is *above* that level: max(0, temperature − 65). July 16, 2025: 81.8 − 65 = **16.8 cooling degrees**, and 0 heating degrees. This turns each side of the U into a straight line. Milestone 2 builds them and picks the mild level.

### Chart 4: holiday effect

![Holiday effect](charts/holiday_effect.png)

1. **What it shows:** how much more or less power is used on each holiday than on a normal day with the same weekday.
2. **How one bar is made** (made-up numbers): a holiday used 18 GW on average. The same weekday one week before used 20 GW and one week after 22 GW. Normal = (20 + 22) / 2 = 21 GW. Difference = (18 − 21) / 21 × 100 = **−14.3%**.
3. **In the real data:** Independence Day, Friday, July 4, 2025, averaged 22.7 GW. Compared with 2025-06-27, 2025-07-11 (normal 24.6 GW): **-7.4%**. In 2024 it was -0.5%, so the bar is the average of the two: **-4.0%**.
4. **The full chart:** 28 holiday dates in 2024 and 2025 → 28 could be compared → **14 bars**, one per holiday name. A comparison day is skipped if it is a holiday, has missing hours, or falls outside 2024-2025; then only the other one is used. No holiday had to be left out completely. 
5. **Code:** `(holiday_mw - normal_mw) / normal_mw * 100`, then `groupby("name")["diff_pct"].mean()`
6. **What it tells us:** only **4 of 14** holidays were lower than normal in both years: Good Friday, Independence Day, New Year's Day, Thanksgiving Day. 1 was higher in both years: Washington's Birthday. The other 9 changed direction: lower in one year, higher in the other (Christmas Day, Christmas Eve, Day After Christmas, Day After Thanksgiving, Juneteenth National Independence Day, Labor Day, Martin Luther King Jr. Day, Memorial Day, Veterans Day). The averaged bars (from -24.6% to +15.3%) hide this. On the 6 dates where demand rose by more than 10%, the holiday was colder than its comparison days 6 times, by 12.5 °F on average, so cold weather is a likely reason for the rise (dates in appendix F). So holidays may lower demand, but weather hides the effect. We keep the holiday flag and let the model decide whether it helps. **What it hides:** the weather in the weeks compared can differ a lot, so part of each bar is weather, not the holiday. Each bar is only one or two days, and the days around Christmas are unusual too, so their comparison weeks are not fully normal. Every date is listed in appendix F.

## 6. Summary

- We built one clean hourly table for Duke Energy's Carolinas area: 26,184 hours, 2024-01-01 to 2026-12-26, with real demand, the official forecast, 2-day-old weather and holidays. No real demand value was changed.
- **710 of 731 days in 2024-2025 can be used for training.**
- The main data problems are in the official 2026 forecast (zeros in Jan-Feb, far too low on Jul 25), not in real demand.
- Demand follows temperature in a U shape, and the daily peak moves from morning in winter to late afternoon in summer.
- Only 4 of 14 holidays were lower in both years (Good Friday, Independence Day, New Year's Day, Thanksgiving Day); 9 changed direction, and weather is a likely reason. Holidays may lower demand, but weather hides the effect, so we keep the flag and let the model decide.
- Next (milestone 2): features, time-based folds and the baseline scores to beat.

## Appendix

### A. Rows per file

| File | All rows | Rows for the three areas | First day | Last day | Days | 23-hour day | 25-hour day |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EIA930_BALANCE_2024_Jan_Jun.csv | 266,398 | 13,101 | 2024-01-01 | 2024-06-30 | 182 | 2024-03-10 | - |
| EIA930_BALANCE_2024_Jul_Dec.csv | 269,426 | 13,251 | 2024-07-01 | 2024-12-31 | 184 | - | 2024-11-03 |
| EIA930_BALANCE_2025_Jan_Jun.csv | 264,934 | 13,029 | 2025-01-01 | 2025-06-30 | 181 | 2025-03-09 | - |
| EIA930_BALANCE_2025_Jul_Dec.csv | 267,218 | 13,251 | 2025-07-01 | 2025-12-31 | 184 | - | 2025-11-02 |
| EIA930_BALANCE_2026_Jan_Jun.csv | 260,590 | 13,029 | 2026-01-01 | 2026-06-30 | 181 | 2026-03-08 | - |
| EIA930_BALANCE_2026_Jul_Dec.csv | 257,643 | 12,891 | 2026-07-01 | 2026-12-26 | 179 | - | 2026-11-01 |

### B. Duplicates and clock changes

- Same area and UTC hour twice: **0**. Same UTC hour twice in the total: **0**.
- Clock-change days (rows / distinct UTC hours): 2024-03-10 23/23, 2024-11-03 25/25, 2025-03-09 23/23, 2025-11-02 25/25, 2026-03-08 23/23, 2026-11-01 25/25

### C. Missing hours in the total

All 26,184 hours, 2024-01-01 06:00:00 to 2026-12-27 05:00:00 UTC.

| Column | Missing hours | Dates |
| --- | --- | --- |
| demand | 74 | 2025-11-02 (25 h), 2026-11-01 (25 h), 2026-12-26 (24 h) |
| demand_adjusted | 26 | 2025-11-02 (1 h), 2026-11-01 (1 h), 2026-12-26 (24 h) |
| forecast | 674 | 2025-11-02 (25 h), 2026-01-17 (24 h), 2026-01-18 (24 h), 2026-01-19 (24 h), 2026-01-20 (24 h), 2026-01-21 (24 h), 2026-01-22 (24 h), 2026-01-23 (24 h), 2026-01-24 (24 h), 2026-01-25 (24 h), 2026-01-26 (24 h), 2026-01-27 (24 h), 2026-01-28 (24 h), 2026-01-29 (24 h), 2026-01-30 (24 h), 2026-01-31 (24 h), 2026-02-01 (24 h), 2026-02-02 (24 h), 2026-02-03 (24 h), 2026-02-04 (24 h), 2026-02-05 (24 h), 2026-02-06 (24 h), 2026-02-07 (24 h), 2026-02-08 (24 h), 2026-02-09 (24 h), 2026-02-10 (24 h), 2026-02-11 (24 h), 2026-11-01 (25 h) |
| temp_c | 462 | all hours before 2024-01-20 12:00:00 UTC; after that: 0 |
| humidity | 462 | all hours before 2024-01-20 12:00:00 UTC; after that: 0 |

### D. Official forecast of 0 MW (stored as missing)

| Area | Hours | First day | Last day |
| --- | --- | --- | --- |
| CPLE | 480 | 2026-01-22 | 2026-02-10 |
| CPLW | 600 | 2026-01-17 | 2026-02-10 |
| DUK | 24 | 2026-02-11 | 2026-02-11 |

### E. Holidays

- 43 holiday days in 2024-2026 (US with North Carolina).
- NC only: 2024-03-29 Good Friday, 2024-11-29 Day After Thanksgiving, 2024-12-24 Christmas Eve, 2024-12-26 Day After Christmas, 2025-04-18 Good Friday, 2025-11-28 Day After Thanksgiving, 2025-12-24 Christmas Eve, 2025-12-26 Day After Christmas, 2026-04-03 Good Friday, 2026-11-27 Day After Thanksgiving, 2026-12-24 Christmas Eve, 2026-12-26 Day After Christmas, 2026-12-28 Day After Christmas (observed).
- SC only: 2024-04-22 Confederate Memorial Day, 2025-04-28 Confederate Memorial Day, 2026-04-27 Confederate Memorial Day.

### F. Holiday effect, every date

Temperatures are the daily average 2-day-ahead forecast; *empty* before 2024-01-21 (no weather).

| Date | Holiday | Weekday | Holiday (MW) | Compared with | Normal (MW) | Difference | Holiday °F | Compared days °F | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2024-01-01 | New Year's Day | Monday | 20,144 | 2024-01-08 | 23,114 | -12.9% | *empty* | *empty* | week before (2023-12-25) is outside 2024-2025 |
| 2024-01-15 | Martin Luther King Jr. Day | Monday | 21,037 | 2024-01-08, 2024-01-22 | 25,100 | -16.2% | *empty* | 34.9 |  |
| 2024-02-19 | Washington's Birthday | Monday | 21,584 | 2024-02-12, 2024-02-26 | 18,079 | +19.4% | 43.9 | 54.3 |  |
| 2024-03-29 | Good Friday | Friday | 16,961 | 2024-03-22, 2024-04-05 | 17,150 | -1.1% | 53.2 | 49.6 |  |
| 2024-05-27 | Memorial Day | Monday | 19,928 | 2024-05-20, 2024-06-03 | 19,655 | +1.4% | 76.4 | 71.0 |  |
| 2024-06-19 | Juneteenth National Independence Day | Wednesday | 22,679 | 2024-06-12, 2024-06-26 | 24,117 | -6.0% | 76.5 | 80.3 |  |
| 2024-07-04 | Independence Day | Thursday | 24,235 | 2024-06-27, 2024-07-11 | 24,346 | -0.5% | 82.6 | 81.1 |  |
| 2024-09-02 | Labor Day | Monday | 21,183 | 2024-08-26, 2024-09-09 | 20,102 | +5.4% | 75.8 | 73.9 |  |
| 2024-11-11 | Veterans Day | Monday | 16,783 | 2024-11-04, 2024-11-18 | 16,948 | -1.0% | 64.0 | 58.8 |  |
| 2024-11-28 | Thanksgiving Day | Thursday | 16,107 | 2024-11-21, 2024-12-05 | 20,121 | -20.0% | 57.1 | 44.9 |  |
| 2024-11-29 | Day After Thanksgiving | Friday | 18,723 | 2024-11-22, 2024-12-06 | 23,496 | -20.3% | 44.2 | 38.2 |  |
| 2024-12-24 | Christmas Eve | Tuesday | 21,599 | 2024-12-17, 2024-12-31 | 18,199 | +18.7% | 42.4 | 55.4 |  |
| 2024-12-25 | Christmas Day | Wednesday | 19,502 | 2024-12-18 | 17,632 | +10.6% | 43.2 | 60.5 | week after (2025-01-01) is a holiday |
| 2024-12-26 | Day After Christmas | Thursday | 20,828 | 2024-12-19, 2025-01-02 | 20,574 | +1.2% | 43.1 | 45.7 |  |
| 2025-01-01 | New Year's Day | Wednesday | 17,949 | 2025-01-08 | 28,230 | -36.4% | 45.7 | 33.0 | week before (2024-12-25) is a holiday |
| 2025-01-20 | Martin Luther King Jr. Day | Monday | 27,051 | 2025-01-13, 2025-01-27 | 23,768 | +13.8% | 27.2 | 38.2 |  |
| 2025-02-17 | Washington's Birthday | Monday | 22,496 | 2025-02-10, 2025-02-24 | 20,243 | +11.1% | 39.0 | 45.2 |  |
| 2025-04-18 | Good Friday | Friday | 16,102 | 2025-04-11, 2025-04-25 | 17,149 | -6.1% | 64.3 | 61.1 |  |
| 2025-05-26 | Memorial Day | Monday | 15,722 | 2025-05-19, 2025-06-02 | 19,068 | -17.5% | 62.7 | 69.9 |  |
| 2025-06-19 | Juneteenth National Independence Day | Thursday | 24,776 | 2025-06-12, 2025-06-26 | 24,161 | +2.5% | 81.1 | 79.4 |  |
| 2025-07-04 | Independence Day | Friday | 22,734 | 2025-06-27, 2025-07-11 | 24,563 | -7.4% | 81.7 | 81.0 |  |
| 2025-09-01 | Labor Day | Monday | 17,057 | 2025-08-25, 2025-09-08 | 20,116 | -15.2% | 69.8 | 73.1 |  |
| 2025-11-11 | Veterans Day | Tuesday | 23,002 | 2025-11-04, 2025-11-18 | 18,540 | +24.1% | 37.9 | 55.2 |  |
| 2025-11-27 | Thanksgiving Day | Thursday | 17,646 | 2025-11-20, 2025-12-04 | 20,425 | -13.6% | 45.0 | 52.1 |  |
| 2025-11-28 | Day After Thanksgiving | Friday | 21,111 | 2025-11-21, 2025-12-05 | 19,878 | +6.2% | 37.7 | 50.5 |  |
| 2025-12-24 | Christmas Eve | Wednesday | 16,308 | 2025-12-17, 2025-12-31 | 23,624 | -31.0% | 57.4 | 41.7 |  |
| 2025-12-25 | Christmas Day | Thursday | 15,228 | 2025-12-18 | 20,801 | -26.8% | 59.7 | 50.0 | week after (2026-01-01) is outside 2024-2025 |
| 2025-12-26 | Day After Christmas | Friday | 16,307 | 2025-12-19 | 18,107 | -9.9% | 54.7 | 52.7 | week after (2026-01-02) is outside 2024-2025 |

### G. Every cleaning choice

| What | Where | Why |
| --- | --- | --- |
| Read only the needed columns | `load.py`, `read_eia_file` | The 2024 Jan-Jun file has 44 columns and the others 65. All have the ones we need |
| Numbers with commas are read safely | `load.py`, `to_number` | Protection only: no commas were found |
| Total left empty if any area is missing | `load.py`, `add_areas` | Adding only two areas would look like a sudden drop in demand |
| Official forecast of 0 MW set to missing | `load.py`, `clean_area_rows` | 0 MW is not a real forecast |
| No target on Nov 2, 2025, Nov 1, 2026 and Dec 26, 2026 | `hourly.csv` (demand left empty) | Real demand is missing. Adjusted demand is kept for past-demand features |
| Training days start 2024-01-21 | `explore.py`, `FIRST_TRAINING_DAY` | No 2-day-old forecast before 2024-01-20 12:00:00 UTC |
| Weather download ends Dec 27 UTC | `load.py`, `load_city_weather` | The last 6 hours of Dec 26 Eastern are Dec 27 in UTC |
| Weather joined on the UTC end of each hour | `load.py`, `build` | Eastern time repeats one hour in November, UTC never does |
| Charts use the Eastern clock hour, not `Hour Number` | `explore.py`, `clock_hour` | On the March clock-change day, `Hour Number` 2 ends at 3:00 AM |
| Hour 25 of the November clock-change day kept as its own hour | `hourly.csv` | Milestone 2 decides how to match it for past-demand features |
| July 25, 2026 kept as published | nothing changed | The CPLE forecast is far too low in hours 1-13. Milestone 4 scores the official forecast with and without that day |
| No demand value changed | - | No hour-to-hour jump above 15% in the 2024-2025 total, so nothing looked wrong |
