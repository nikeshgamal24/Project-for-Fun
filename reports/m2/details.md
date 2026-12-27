# Milestone 2 details: features, folds and baseline

Made by `src/evaluate.py` (features from `src/features.py`). Every number below comes from that run. Nothing in 2026 is used. The short version is [report.md](report.md).

## 1. What we did, with before and after

The example is Wednesday, July 16, 2025. *empty* means missing.

### Step 1: clock hour and weather degrees

**Before** (`hourly.csv`):

| date | hour_number | local_end | temp_c | humidity |
| --- | --- | --- | --- | --- |
| 2025-07-16 | 15 | 2025-07-16 15:00 | 33.82 | 42.77 |
| 2025-07-16 | 16 | 2025-07-16 16:00 | 33.58 | 42.80 |
| 2025-07-16 | 17 | 2025-07-16 17:00 | 33.50 | 43.15 |

**After** (`features_hourly.csv`):

| date | hour | temp_f | humidity | heating_deg | cooling_deg |
| --- | --- | --- | --- | --- | --- |
| 2025-07-16 | 15 | 92.88 | 42.77 | 0.00 | 27.88 |
| 2025-07-16 | 16 | 92.44 | 42.80 | 0.00 | 27.44 |
| 2025-07-16 | 17 | 92.31 | 43.15 | 0.00 | 27.31 |

- **What:** `hour` is read from the Eastern clock; °C becomes °F (33.50 × 9/5 + 32 = 92.3); cooling degrees = 92.3 − 65 = 27.3, heating degrees = 0.
- **Why:** demand rises both below and above a mild temperature; two straight inputs follow the U shape.
- **Where:** `src/features.py`, `build_hourly` and `clock_hour`.

### Step 2: past demand at the same clock hour

**Before** (adjusted demand on July 9 and July 14):

| date | hour_number | demand_adjusted |
| --- | --- | --- |
| 2025-07-09 | 15 | 33,032 |
| 2025-07-09 | 16 | 33,720 |
| 2025-07-09 | 17 | 33,759 |
| 2025-07-14 | 15 | 32,785 |
| 2025-07-14 | 16 | 33,351 |
| 2025-07-14 | 17 | 33,660 |

**After** (inputs for July 16):

| date | hour | same_hour_d2 | same_hour_d7 | baseline |
| --- | --- | --- | --- | --- |
| 2025-07-16 | 15 | 32,785 | 33,032 | 33,032 |
| 2025-07-16 | 16 | 33,351 | 33,720 | 33,720 |
| 2025-07-16 | 17 | 33,660 | 33,759 | 33,759 |

- **What:** each hour of D gets the adjusted demand at the same clock hour on D-2 (July 14) and D-7 (July 9). The baseline is the D-7 value.
- **Why:** recent demand at the same time of day is a strong hint. D-1 is never used: on the morning we predict, most of it has not happened yet.
- **Where:** `src/features.py`, `past_table` and `lookup`.

### Step 3: the average of the week that ends on D-2

**Before** (one row per day, July 8 to 14):

| date | hours | total_mw |
| --- | --- | --- |
| 2025-07-08 | 24 | 648,820 |
| 2025-07-09 | 24 | 626,127 |
| 2025-07-10 | 24 | 572,014 |
| 2025-07-11 | 24 | 570,178 |
| 2025-07-12 | 24 | 576,707 |
| 2025-07-13 | 24 | 576,098 |
| 2025-07-14 | 24 | 623,747 |

**After:** `avg_d8_d2` for every hour of July 16 = 4,193,691 / 168 = **24,962.4 MW**.

- **What:** the average of all hours of the 7 days from D-8 to D-2.
- **Why:** it tells the model the general level of demand lately (for example, a hot week).
- **Where:** `src/features.py`, `week_average`.

### Step 4: clock-change days

**Before** (March 9, 2025 has no clock hour 2; Nov 2, 2025 has clock hour 1 twice and no value for its last hour):

| date | hour_number | local_end | demand_adjusted |
| --- | --- | --- | --- |
| 2025-03-09 | 1 | 2025-03-09 01:00 | 15,648 |
| 2025-03-09 | 2 | 2025-03-09 03:00 | 15,612 |

| date | hour_number | local_end | demand_adjusted |
| --- | --- | --- | --- |
| 2025-11-02 | 1 | 2025-11-02 01:00 | 16,431 |
| 2025-11-02 | 2 | 2025-11-02 01:00 | 16,259 |
| 2025-11-02 | 24 | 2025-11-02 23:00 | 16,431 |
| 2025-11-02 | 25 | 2025-11-03 | *empty* |

**After** (inputs two days later):

| date | hour | input | value |
| --- | --- | --- | --- |
| 2025-03-11 | 2 | same_hour_d2 | 15,630 |
| 2025-11-04 | 1 | same_hour_d2 | 16,345 |
| 2025-11-04 | 24 | same_hour_d2 | 16,431 |

- **What:** hour 2 of Mar 11 = (15,648 + 15,612) / 2 = 15,630; hour 1 of Nov 4 = (16,431 + 16,259) / 2 = 16,345; hour 24 of Nov 4 uses hour 23 of Nov 2 = 16,431.
- **Why:** we match by the clock, and the clock skips or repeats an hour on these days.
- **Note:** on Nov 2, 2025 the adjusted value for clock hour 23 (16,431 MW) is exactly the same as for clock hour 1. EIA may have filled it in. It only feeds a few November inputs, so it is kept.
- **Where:** `src/features.py`, `past_table`.

### Step 5: one row per day

**Before** (5 of the 24 hours of July 16):

| hour | temp_f | demand |
| --- | --- | --- |
| 5 | 72.87 | 18,935 |
| 6 | 72.80 | 19,491 |
| 15 | 92.88 | 31,432 |
| 16 | 92.44 | 32,002 |
| 17 | 92.31 | 32,293 |

**After** (`features_daily.csv`):

| date | temp_max | temp_min | temp_avg | peak_d2 | peak_d7 | weekday | month | is_holiday | peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2025-07-16 | 92.88 | 72.80 | 81.76 | 33,660 | 33,759 | 2 | 7 | 0 | 32,293 |

- **What:** the 24 hours become one row: highest, lowest and average forecast temperature, the highest adjusted demand on D-2 and D-7, the calendar, and the real peak (only used for the label).
- **Why:** the warning is about the whole day.
- **Where:** `src/features.py`, `build_daily`.

### Step 6: the high-demand label

**Before:** a day's real peak. **After:** yes (1) or no (0):

| date | fold | peak | limit | high |
| --- | --- | --- | --- | --- |
| 2025-05-30 | 3 | 21,311 | 30,892 | 0 |
| 2025-07-16 | 3 | 32,293 | 30,892 | 1 |
| 2025-07-17 | 3 | 32,716 | 30,892 | 1 |

- **What:** a day is high-demand if its peak is at or above the fold's limit: the top 10% of daily peaks among that fold's **training** days.
- **Why:** the limit must be learned only from the past, or the test would peek at the answer.
- **Where:** `src/features.py`, `high_limit`; `src/evaluate.py`, `labelled_days`.

### Step 7: the five folds

| Fold | Train on | Gap day | Check on | Labelled check days | Limit (MW) | High-demand check days |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2024-01-21 to 2024-12-30 (345 days) | 2024-12-31 | 2025-01-01 to 2025-03-14 | 73 | 30,883 | 15 |
| 2 | 2024-01-21 to 2025-03-13 (418 days) | 2025-03-14 | 2025-03-15 to 2025-05-26 | 73 | 31,079 | 0 |
| 3 | 2024-01-21 to 2025-05-25 (491 days) | 2025-05-26 | 2025-05-27 to 2025-08-07 | 73 | 30,892 | 36 |
| 4 | 2024-01-21 to 2025-08-06 (564 days) | 2025-08-07 | 2025-08-08 to 2025-10-19 | 73 | 31,854 | 1 |
| 5 | 2024-01-21 to 2025-10-18 (637 days) | 2025-10-19 | 2025-10-20 to 2025-12-31 | 72 | 31,545 | 2 |

- **What:** 2025 is cut into five blocks of 73 days. Each fold learns from Jan 21, 2024 up to its check block, minus one gap day.
- **Why:** on the morning we predict the first check day, the day before it is not complete, so it cannot be learned from.
- **Where:** `src/features.py`, `make_folds`.

## 2. Every measure, step by step

### MAE (mean absolute error)

1. **What it shows:** how far off a forecast is in a typical hour, in MW.
2. **Tiny example** (real, July 16, 2025 hours 15–17, baseline): errors 1,600, 1,718, 1,466. MAE = (1,600 + 1,718 + 1,466) / 3 = **1,595 MW**. Official: (718 + 667 + 580) / 3 = **655 MW**.
3. **Real data, one fold:** fold 3 has 1,752 check hours. Baseline MAE **2,526 MW**, official **567 MW**.
4. **Full table:** 5 folds + all folds together × 2 forecasts = 12 MAE values. All folds: 8,735 hours.
5. **Code:** `np.mean(np.abs(pred - real))`
6. **Tells us:** the size of a normal miss. **Hides:** whether misses are at the peak hours we care about most.

### RMSE (root mean squared error)

1. **What it shows:** like MAE, but big misses count much more.
2. **Tiny example** (same 3 baseline errors): √((2,560,000 + 2,951,524 + 2,149,156) / 3) = **1,598 MW**.
3. **Real data, fold 3:** baseline 3,534 MW, official 810 MW.
4. **Full table:** the same 12 cells as MAE.
5. **Code:** `np.sqrt(np.mean((pred - real) ** 2))`
6. **Tells us:** RMSE well above MAE means some very large misses. **Hides:** when they happen.

### MAPE (mean absolute percentage error)

1. **What it shows:** the typical miss as a percent of real demand.
2. **Tiny example:** 1,600 / 31,432, 1,718 / 32,002, 1,466 / 32,293 → 5.1%, 5.4%, 4.5%; average **5.0%**.
3. **Real data, all folds:** baseline 13.5%, official 2.6%.
4. **Full table:** the same 12 cells.
5. **Code:** `np.mean(np.abs(pred - real) / real) * 100`
6. **Tells us:** easy to compare across seasons. **Hides:** a 5% miss at night is far fewer MW than at the peak.

### Precision and recall (high-demand warning)

1. **What they show:** precision = of the days we warned about, how many were really high. Recall = of the really high days, how many we warned about.
2. **Tiny example** (made-up numbers): 3 warnings, 2 of them really high, and 4 high days in total. Precision = 2 / 3 = 67%, recall = 2 / 4 = 50%.
3. **Real data:** the official warning on 364 pooled check days: 53 correct warnings, 6 false alarms, 1 missed. Precision = 53 / 59 = **90%**, recall = 53 / 54 = **98%**.
4. **Full table:** one confusion matrix (below) for all folds together.
5. **Code:** `precision_score(high, warn)`, `recall_score(high, warn)`
6. **Tells us:** missing a high day is the worse mistake, so recall matters most. **Hides:** how close each day was to the limit.

| | Warned | Not warned |
| --- | --- | --- |
| Really high | 53 | 1 |
| Not high | 6 | 304 |

### PR-AUC

1. **What it shows:** one number for how well a score ranks the high days above the others, over every cutoff.
2. **Tiny example** (made-up numbers): 3 days with scores 0.9, 0.6, 0.2 and real answers yes, no, yes. Going down the list: at 0.9 precision 1/1, recall 1/2; at 0.2 precision 2/3, recall 2/2. PR-AUC = 0.5 × 1 + 0.5 × 0.67 = **0.83**.
3. **Real data:** the base-rate guess gives every day the same score (10%), so nothing is ranked. PR-AUC = the share of high days = 54 / 364 = **0.15**.
4. **Full table:** one number, from all five folds pooled (fold 2 has no high days, so per-fold PR-AUC would not work).
5. **Code:** `average_precision_score(high, scores)`
6. **Tells us:** any model that ranks days at all should score above 0.15. **Hides:** which cutoff to use. The official forecast gives only yes or no, so it is compared on precision and recall, not PR-AUC.

## 3. The charts, step by step

### Chart 1: the five folds

![Folds](charts/folds.png)

1. **What it shows:** which days each fold learns from, skips and checks.
2. **How one row is made** (made-up numbers): learn on days 1–10, skip day 11, check days 12–15.
3. **Real data:** fold 3 learns from 2024-01-21 to 2025-05-25, skips 2025-05-26, and checks 2025-05-27 to 2025-08-07: 73 check days, 36 of them high-demand (the triangles).
4. **Full chart:** 5 rows, one per fold.
5. **Code:** `ax.barh(fold, length, left=start)` for each part
6. **Tells us:** every fold learns only from the past. **Hides:** fold 1 has learned from only one winter.

### Chart 2: MAE by fold

![MAE by fold](charts/baseline_by_fold.png)

1. **What it shows:** the average error per hour for the baseline and the official forecast in each fold.
2. **How one bar is made** (made-up numbers): errors 100, 200, 300 → bar at 200.
3. **Real data:** fold 3 baseline bar = the average of 1,752 errors = 2,526 MW.
4. **Full chart:** (5 folds + all) × 2 forecasts = 12 bars.
5. **Code:** `hourly_scores.pivot(index="fold", columns="who", values="MAE")`
6. **Tells us:** the official forecast is far ahead in every fold. **Hides:** errors by hour of day.

## 4. How the tests prove no input uses the future

| Test | What it does |
| --- | --- |
| Poison test (hourly and daily) | For every day of 2025 and the days around each clock change, every demand and forecast value from D-1 onward is set to 999,999. D's inputs must not change |
| Poison test catches leaks | Checked by hand: making `same_hour_d2` use D-1, or the weekly average end on D-1, makes the test fail |
| Source dates | Every past value comes from D-2 or earlier |
| Weather and forecast | Only 2-day-old weather; the official forecast is never an input |
| Folds | No overlap, one gap day, every 2025 day checked once |
| Limit | Changing demand after the training days does not change the limit |
| Baseline and clock rules | Made-up rows give the expected values; real rows give 15,630, 16,345 and 16,431 MW |

## Appendix

### A. Hourly scores by fold

| Fold | Who | Hours | MAE (MW) | RMSE (MW) | MAPE |
| --- | --- | --- | --- | --- | --- |
| 1 | Baseline (same hour last week) | 1,751 | 4,544 | 5,758 | 21.1% |
| 1 | Official forecast | 1,751 | 743 | 952 | 3.4% |
| 2 | Baseline (same hour last week) | 1,752 | 1,838 | 2,510 | 10.3% |
| 2 | Official forecast | 1,752 | 417 | 567 | 2.4% |
| 3 | Baseline (same hour last week) | 1,752 | 2,526 | 3,534 | 11.3% |
| 3 | Official forecast | 1,752 | 567 | 810 | 2.4% |
| 4 | Baseline (same hour last week) | 1,752 | 2,202 | 2,886 | 11.0% |
| 4 | Official forecast | 1,752 | 428 | 586 | 2.1% |
| 5 | Baseline (same hour last week) | 1,728 | 2,742 | 3,702 | 13.7% |
| 5 | Official forecast | 1,728 | 582 | 791 | 2.9% |
| All | Baseline (same hour last week) | 8,735 | 2,770 | 3,847 | 13.5% |
| All | Official forecast | 8,735 | 547 | 755 | 2.6% |

### B. High-demand check days by fold

| Fold | Check days | High-demand | Official warnings | Correct warnings |
| --- | --- | --- | --- | --- |
| 1 | 73 | 15 | 17 | 14 |
| 2 | 73 | 0 | 0 | 0 |
| 3 | 73 | 36 | 39 | 36 |
| 4 | 73 | 1 | 1 | 1 |
| 5 | 72 | 2 | 2 | 2 |

### C. Official warning mistakes

| Date | Fold | Real peak | Official peak | Limit | Mistake |
| --- | --- | --- | --- | --- | --- |
| 2025-01-13 | 1 | 29,549 | 30,950 | 30,883 | false alarm |
| 2025-01-15 | 1 | 30,499 | 32,307 | 30,883 | false alarm |
| 2025-01-20 | 1 | 30,609 | 32,815 | 30,883 | false alarm |
| 2025-02-20 | 1 | 31,626 | 30,765 | 30,883 | missed |
| 2025-06-28 | 3 | 30,122 | 31,033 | 30,892 | false alarm |
| 2025-06-29 | 3 | 30,545 | 31,048 | 30,892 | false alarm |
| 2025-08-01 | 3 | 30,536 | 32,131 | 30,892 | false alarm |

### D. Rows

- `features_hourly.csv`: 26,184 rows; `features_daily.csv`: 1,091 rows (2024-01-01 to 2026-12-26).
- Scored check hours: 8,735 (the 2025 hours with real demand, the official forecast and every input).
- Training hours with every input, 2024-01-21 to 2025-12-31: 17,039.
