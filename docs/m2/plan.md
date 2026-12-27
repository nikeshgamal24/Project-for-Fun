# Milestone 2 plan: features, folds and baseline

## What and why

We turn the clean hourly table into the **inputs a model learns from** (features), using only what is known on the morning before the day we predict. Then we split 2024–2025 into **five time-ordered tests** (folds). On each fold we score two things that need no learning: the simple baseline and the official forecast. Those are the scores our models must beat in milestone 3.

All numbers below were read from `data/processed/hourly.csv`. Nothing in 2026 is scored.

## The features

**D** is the day we predict. Today is D-1. D-2 is the last complete day. Example: **D = Wednesday, July 16, 2025, hour ending 17 (4–5 PM)**, so D-2 = Monday, July 14 and D-7 = Wednesday, July 9.

### Hourly model (one row per hour of D)

| Feature | Simple meaning | Example (Jul 16, 2025, hour 17) |
| --- | --- | --- |
| `hour` | Hour ending on the Eastern clock, 1–24 | 17 |
| `weekday` | Day of the week, 0 = Monday | 2 (Wednesday) |
| `month` | Month | 7 |
| `is_holiday` | 1 if D is a holiday | 0 |
| `temp_f` | Forecast temperature for this hour, made about 2 days earlier | 92.3 °F |
| `humidity` | Forecast humidity for this hour, made the same way | 43.2% |
| `heating_deg` | How far below 65 °F: max(0, 65 − temp_f) | 0 |
| `cooling_deg` | How far above 65 °F: max(0, temp_f − 65) | 27.3 |
| `same_hour_d2` | Demand at the same clock hour on D-2 | 33,660 MW (Jul 14, 4–5 PM) |
| `same_hour_d7` | Demand at the same clock hour on D-7 | 33,759 MW (Jul 9, 4–5 PM) |
| `avg_d8_d2` | Average demand over all hours of D-8 to D-2 (7 days, 168 hours) | 24,962 MW (Jul 8–14) |
| **target** `demand` | Real demand in this hour, what we predict | 32,293 MW |

- **Past demand comes from adjusted demand**, which has fewer gaps. The target and all scores use real demand.
- **For Ridge**, `hour`, `weekday` and `month` are one-hot encoded in milestone 3. This means one yes/no column per value, so the model does not think hour 20 is "twice" hour 10.
- **We use 65 °F as the mild level.** It is the usual US base. In milestone 1, demand was lowest at 60–65 °F.

### High-demand model (one row per day D)

| Feature | Example (Jul 16, 2025) |
| --- | --- |
| Highest forecast temperature of D | 92.9 °F |
| Lowest forecast temperature of D | 72.8 °F |
| Average forecast temperature of D | 81.8 °F |
| Highest demand on D-2 | 33,660 MW |
| Highest demand on D-7 | 33,759 MW |
| `weekday`, `month`, `is_holiday` | 2, 7, 0 |
| **label**: is D a high-demand day? | Its highest hour was 32,293 MW. July 16 is in fold 3, whose limit is 30,892 MW, so the label is **yes** |

A day gets a label only if all its hours have real demand.

## The five folds

2025 is cut into five parts of 73 whole days. Each fold trains on everything before its check part, starting Jan 21, 2024, and checks on the next part. **One day is left out between them (the gap day):** on the morning we predict the first check day, the day before it is not complete yet, so it may not be used for training. The limit for "high-demand" is the top 10% of daily peaks among the **training** days of that fold, so it changes a little from fold to fold.

| Fold | Train on | Gap day (not used) | Check on | Labelled check days | Limit (MW) | High-demand days in check |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2024-01-21 to 2024-12-30 (345 days) | 2024-12-31 | 2025-01-01 to 2025-03-14 | 73 | 30,883 | **15** (Jan, Feb) |
| 2 | 2024-01-21 to 2025-03-13 (418 days) | 2025-03-14 | 2025-03-15 to 2025-05-26 | 73 | 31,079 | **0** |
| 3 | 2024-01-21 to 2025-05-25 (491 days) | 2025-05-26 | 2025-05-27 to 2025-08-07 | 73 | 30,892 | **36** (Jun, Jul) |
| 4 | 2024-01-21 to 2025-08-06 (564 days) | 2025-08-07 | 2025-08-08 to 2025-10-19 | 73 | 31,854 | **1** (Aug) |
| 5 | 2024-01-21 to 2025-10-18 (637 days) | 2025-10-19 | 2025-10-20 to 2025-12-31 | 72 (Nov 2 has no demand) | 31,545 | **2** (Dec) |

**What this means:** the high-demand days bunch in summer and winter. Fold 2 has none and fold 3 has 36 of the 54. So PR-AUC is computed on **all five folds pooled together**, never per fold. 54 of 364 check days (15%) are high-demand. That is more than 10%: the limits come from earlier days, and 2025 simply had more days above them.

## How the baseline works

The baseline guesses that **each hour will use the same power as the same hour one week earlier**. It needs no learning. Real numbers for Wednesday, July 16, 2025:

| Hour ending | July 9 demand (= baseline guess) | Real demand | Baseline error | Official forecast | Official error |
| --- | --- | --- | --- | --- | --- |
| 15 (2–3 PM) | 33,032 | 31,432 | 1,600 | 32,150 | 718 |
| 16 (3–4 PM) | 33,720 | 32,002 | 1,718 | 32,669 | 667 |
| 17 (4–5 PM) | 33,759 | 32,293 | 1,466 | 32,873 | 580 |

An error is the gap between the guess and the real value, without its sign: |33,032 − 31,432| = 1,600.

**MAE** (mean absolute error) is the average of these errors:
- Baseline: (1,600 + 1,718 + 1,466) / 3 = **1,595 MW**
- Official: (718 + 667 + 580) / 3 = **655 MW**

In the folds, the same is done over every check hour, not just three.

**The baseline is expected to be wrong.** It knows nothing about the weather, so a hotter or cooler week fools it. Here, July 9 was busier than July 16. **We still need it** because it is the cheapest possible guess. A model that cannot beat it has learned nothing useful. The official forecast shows how good a real forecast can be. Our models should land between the two, or beat both.

## Matching past hours on clock-change days

We always match by **clock hour** (for example "4–5 PM"), not by EIA's `Hour Number`, because the two differ on clock-change days.

| Case | What happens | Our rule | Real example |
| --- | --- | --- | --- |
| A past day has **no** clock hour 2 (March) | No value to copy | Use the average of hours 1 and 3 on that day | Mar 9, 2025: (15,648 + 15,612) / 2 = **15,630 MW**, used for hour 2 of Mar 11 (D-2) and Mar 16 (D-7) |
| A past day has clock hour 1 **twice** (November) | Two values | Use their average | Nov 2, 2025: (16,431 + 16,259) / 2 = **16,345 MW**, used for hour 1 of Nov 4 and Nov 9 |
| **Nov 2, 2025**: adjusted demand is missing for hour 24 (EIA's hour 25) | No value to copy | Use hour 23 of the same day | **16,431 MW**, used for hour 24 of Nov 4 (D-2) and Nov 9 (D-7) |
| `avg_d8_d2` window contains Nov 2, 2025 | 167 of 168 hours | Average the hours that exist | D = Nov 4 to Nov 10, 2025 |
| D itself is a November day (25 hours) | Two target hours at clock hour 1 | Keep both. Both get the same past features | Nov 3, 2024 |
| D itself is a March day (23 hours) | There is no hour 2 to predict | Nothing to do | Mar 10, 2024 and Mar 9, 2025 |

Nov 2, 2025 is never a target, because it has no real demand. It is only used as a past day.

## How the tests will prove no feature uses the future

1. **The poison test.** For many days D (every day of 2025, plus all clock-change days), we change every demand and forecast value from **D-1 onward** to an absurd number (999,999). Then we rebuild D's features. If any feature changes, it used the future, and the test fails.
2. **The source-date test.** Each past-demand value remembers the date it came from. Every source date must be **D-2 or earlier**.
3. **The weather test.** The only weather columns are the 2-day-old forecasts. There is no `_previous_day1` and no measured weather. The official forecast is never a feature.
4. **The fold tests.** No day is in both the training part and the check part. Every training day comes at least 2 days before the first check day (the one-day gap). Each day of 2025 is checked exactly once.
5. **The limit test.** If we change the demand on check days, each fold's limit must stay the same, which proves it is learned from training days only.
6. **The baseline test.** "Same hour last week" must equal the D-7 value, on made-up rows.

## Scores we will compute (on the check days of all five folds)

| Question | Compared | Measures |
| --- | --- | --- |
| Demand each hour | Baseline (same hour on D-7) vs the official forecast, on exactly the same hours | MAE, RMSE, MAPE, per fold and all folds together |
| High-demand day | Always saying the base rate vs the official forecast's warning (its highest hour is above the fold's limit) | PR-AUC for the base rate; precision, recall and confusion matrix for the official warning (it gives only yes or no) |

## What you will get

- `src/features.py`: builds both feature tables and the five folds.
- `src/evaluate.py`: scores the baseline and the official forecast, makes the charts and writes the reports.
- `data/processed/features_hourly.csv` and `features_daily.csv`, built for 2024–2026. 2026 is built but not looked at.
- `tests/test_features.py`: the six tests above.
- `reports/m2/report.md` (short story) and `details.md` (before and after tables, every metric step by step).
- `reports/m2/charts/`: `folds.png` (the five folds on a timeline, with high-demand days marked) and `baseline_by_fold.png` (MAE of baseline and official forecast per fold).
- `docs/DATA_DICTIONARY.md` updated with the two new files.
- `docs/m2/review.md`.

**Not included:** training any model, tuning, and anything scored on 2026.

## New ML ideas

- **Feature:** one input column the model learns from, such as yesterday's demand at the same hour.
- **Data leakage:** using information the model would not really have when it predicts. Scores look great, but real use fails. The poison test catches it.
- **Time-based folds:** we always train on the past and check on the future, as in real life. Shuffling would let the model peek at days after the ones it is tested on.
- **Baseline:** the simplest sensible guess. If a model cannot beat it, the model is not useful.
- **MAE:** the average size of the error, in MW. **RMSE** is similar but punishes big misses more. **MAPE** is the average error as a percent of real demand.
- **Precision:** of the days we warned about, how many were really high. **Recall:** of the really high days, how many we warned about. **PR-AUC** sums up precision and recall over every possible cutoff, from 0 to 1. Always guessing the base rate scores about the share of high days.

## Checks (yes/no)

1. Do both feature tables exist, with one row per hour (or day) and the columns above?
2. Do the July 16, 2025 hour 17 values in the table match this plan?
3. Do the clock-change rules give the values in the table above? Does the baseline give the July 16 numbers above?
4. Does the poison test pass for every day of 2025 and all clock-change days?
5. Are all past-demand source dates D-2 or earlier?
6. Do the folds match the dates above, with no overlap, a one-day gap before each check part, and is each 2025 day checked once?
7. Is each fold's limit learned from its training days only?
8. Are the baseline and the official forecast scored on exactly the same hours?
9. Do all tests pass?
10. **Done when:** tests prove no feature uses future data, and the baseline and official scores on the folds are in the report.

## Decisions (approved)

1. `avg_d8_d2` averages all 168 hours of D-8 to D-2.
2. The mild level is fixed at 65 °F.
3. Nov 2, 2025: the adjusted value for hour 23 (16,431 MW, the same as hour 1) is kept, and the report says so.
4. A one-day gap is left out before each check part (also added to CLAUDE.md section 6, rule 2).
