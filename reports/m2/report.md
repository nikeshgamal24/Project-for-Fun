# Milestone 2: features, folds and baseline, in short

## What we wanted

We wanted to turn the clean data into the inputs a model learns from, using only what is known on the morning before the day we predict. Then we wanted to know the scores to beat, before training any model.

## What we did

1. **Built the inputs for every hour:** the hour, weekday, month and holiday; the 2-day-old temperature and humidity forecast; how far it is below or above 65 °F; and past demand (the same hour 2 days and 7 days before, and the average of the week that ends 2 days before).
2. **Built one row per day** for the high-demand question: the highest, lowest and average forecast temperature, and the highest demand 2 and 7 days before.
3. **Handled clock-change days:** past hours are matched by the clock. A doubled hour is averaged, and a missing hour is filled from the hours next to it.
4. **Cut 2025 into five tests (folds).** Each one trains on the days before it, leaves out one gap day, and checks on the next 73 days.
5. **Scored two simple forecasts on the check days:** the baseline ("same as last week") and the official forecast.

**Proof that nothing comes from the future:** in one test, every demand value from the day before D onward is replaced by an absurd number. The inputs for D must not change, and they do not, for 365 days of 2025 and all clock-change days. When we broke the code on purpose to use the day before, this test failed, as it should.

## The five folds

![Folds](charts/folds.png)

- **What you see:** each row is one test. Blue is learning, black is the gap day, orange is checking.
- **How one row is made:** fold 3 learns from Jan 21, 2024 to May 25, 2025, skips May 26, and checks May 27 to Aug 7, 2025.
- **What it means:** the high-demand days bunch in summer and winter. Fold 3 has 36 and fold 2 has 0. So the high-demand scores are always computed on all folds together.

| Fold | Train on | Gap day | Check on | Labelled check days | Limit (MW) | High-demand check days |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2024-01-21 to 2024-12-30 (345 days) | 2024-12-31 | 2025-01-01 to 2025-03-14 | 73 | 30,883 | 15 |
| 2 | 2024-01-21 to 2025-03-13 (418 days) | 2025-03-14 | 2025-03-15 to 2025-05-26 | 73 | 31,079 | 0 |
| 3 | 2024-01-21 to 2025-05-25 (491 days) | 2025-05-26 | 2025-05-27 to 2025-08-07 | 73 | 30,892 | 36 |
| 4 | 2024-01-21 to 2025-08-06 (564 days) | 2025-08-07 | 2025-08-08 to 2025-10-19 | 73 | 31,854 | 1 |
| 5 | 2024-01-21 to 2025-10-18 (637 days) | 2025-10-19 | 2025-10-20 to 2025-12-31 | 72 | 31,545 | 2 |

## How the baseline works

The baseline says: **each hour will use the same power as the same hour one week earlier.** For Wednesday, July 16, 2025:

| Hour | July 9 (baseline) | Real | Baseline error | Official | Official error |
| --- | --- | --- | --- | --- | --- |
| 15 | 33,032 | 31,432 | 1,600 | 32,150 | 718 |
| 16 | 33,720 | 32,002 | 1,718 | 32,669 | 667 |
| 17 | 33,759 | 32,293 | 1,466 | 32,873 | 580 |

Average error (MAE) for these 3 hours: baseline **1,595 MW**, official **655 MW**. The baseline is expected to be wrong, because it ignores the weather. We still need it: a model that cannot beat it has learned nothing.

## The scores to beat

![MAE by fold](charts/baseline_by_fold.png)

- **What you see:** the average error per hour in each fold, for the baseline and the official forecast.
- **How one bar is made:** all check hours of that fold, the error of each one, then the average.
- **What it means:** the official forecast's error is about 5 times smaller than the baseline's. The baseline is worst in fold 1 (4,544 MW, winter). That fold also has the biggest change in daily temperature from one week to the next (10.2 °F on average, against 4.2 to 8.3 °F in the other folds), which is a likely reason.

| Who | Hours | MAE (MW) | RMSE (MW) | MAPE |
| --- | --- | --- | --- | --- |
| Baseline (same hour last week) | 8,735 | 2,770 | 3,847 | 13.5% |
| Official forecast | 8,735 | 547 | 755 | 2.6% |

**High-demand days** (54 of 364 check days): always saying "10% chance" gives a PR-AUC of **0.15**, which is simply the share of high days. A warning from the official forecast (its highest hour above the limit) caught **53 of 54** high days (recall 98%), with 6 false alarms (precision 90%). That is a very high bar for our models.

## Problems we found

- The official forecast is very good (547 MW), so it will be hard to beat. Our models are useful if they clearly beat the baseline (2,770 MW), because our forecast is ready the morning before, while EIA usually publishes the official one only on the day itself. Getting close to 547 would be excellent.
- Fold 2 (spring) has no high-demand days at all, so it cannot test the warning.
- On Nov 2, 2025, EIA's adjusted value for 10–11 PM is exactly the same as for 12–1 AM (16,431 MW). It may be filled in by EIA. It only feeds a few November inputs, so we kept it.

## What is next

Milestone 3 trains Ridge, Random Forest and LightGBM for each hour, and Logistic Regression and Random Forest for high-demand days, on the same folds and the same hours, and compares them with these scores.

---

All tables, before-and-after rows and step-by-step explanations: [details.md](details.md). Column meanings: [data dictionary](../../docs/DATA_DICTIONARY.md).
