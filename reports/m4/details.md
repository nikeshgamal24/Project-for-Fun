# Milestone 4 details: the one test on 2026

The forecasts were made once by `src/final_test.py` on 2026-12-27 19:07, with the code of commit `d8e738b`. This file is made by `src/final_report.py`, which only reads the saved forecasts. The short version is [report.md](report.md).

**The most important result:** the warning caught 54 of 69 high days (78%), against 85% in 2025. The hourly error is 890 MW on all complete days, against 838 MW in 2025.

## 1. What we did, with before and after

### Step 1: choose the training days

**Before** (5 days around the end of 2025, hour 17):

| date | hour | temp_f | same_hour_d2 | demand |
| --- | --- | --- | --- | --- |
| 2025-12-29 | 17 | 47.77 | 16,051 | 18,840 |
| 2025-12-30 | 17 | 40.82 | 19,177 | 22,507 |
| 2025-12-31 | 17 | 45.65 | 18,840 | 20,692 |
| 2026-01-01 | 17 | 48.92 | 22,507 | 17,629 |
| 2026-01-02 | 17 | 52.08 | 20,692 | 18,708 |

**After** (what each day is used for):

| date | used_for |
| --- | --- |
| 2025-12-29 | training |
| 2025-12-30 | training |
| 2025-12-31 | nothing (gap day) |
| 2026-01-01 | test |
| 2026-01-02 | test |

- **What:** training ends on 2025-12-30. It has 709 days and 17,015 hours.
- **Why:** on the morning of December 31 we predict January 1, and the demand of December 31 is not complete yet.
- **Where:** `src/final_test.py`, `training_rows`.

### Step 2: choose the test days

**Before** (hour 17 of 5 days):

| date | demand | forecast |
| --- | --- | --- |
| 2026-01-16 | 22,496 | 22,853 |
| 2026-01-17 | 19,530 | *empty* |
| 2026-07-15 | 33,063 | 32,662 |
| 2026-07-25 | 21,577 | 24,253 |
| 2026-11-01 | *empty* | *empty* |

**After:**

| date | set_A | set_B | set_B_without_July_25 |
| --- | --- | --- | --- |
| 2026-01-16 | yes | yes | yes |
| 2026-01-17 | yes | no | no |
| 2026-07-15 | yes | yes | yes |
| 2026-07-25 | yes | yes | no |
| 2026-11-01 | no | no | no |

- **What:** set A has 358 days (8,591 hours), set B has 332 days (7,967 hours), and B without July 25 has 331 days (7,943 hours).
- **Why:** everyone in one table must be scored on the same hours.
- **Where:** `src/final_test.py`, `test_rows`; `src/final_report.py`, `analyse`.

### Step 3: from inputs to a forecast

**Before** (July 15, 2026):

| hour | temp_f | humidity | same_hour_d2 | same_hour_d7 | avg_d8_d2 |
| --- | --- | --- | --- | --- | --- |
| 15 | 94.40 | 34.02 | 24,780 | 33,495 | 24,753 |
| 16 | 93.63 | 35.05 | 25,338 | 34,129 | 24,753 |
| 17 | 91.94 | 38.20 | 25,730 | 34,435 | 24,753 |
| 18 | 91.33 | 39.53 | 25,709 | 34,400 | 24,753 |
| 19 | 89.64 | 44.87 | 25,216 | 33,702 | 24,753 |

**After:**

| hour | our_forecast | real_demand | error |
| --- | --- | --- | --- |
| 15 | 30,767 | 31,257 | 490 |
| 16 | 31,313 | 32,244 | 931 |
| 17 | 30,861 | 33,063 | 2,202 |
| 18 | 31,510 | 33,448 | 1,938 |
| 19 | 31,891 | 33,170 | 1,279 |

- **What:** the trained model turns the inputs of one hour into MW.
- **Why:** this is the forecast we score.
- **Where:** `src/final_test.py`, `forecast_year`.

### Step 4: from 24 hours to one warning

**Before** (5 of the 24 hours of July 15, 2026):

| date | hour | our_forecast |
| --- | --- | --- |
| 2026-07-15 | 15 | 30,767 |
| 2026-07-15 | 16 | 31,313 |
| 2026-07-15 | 17 | 30,861 |
| 2026-07-15 | 18 | 31,510 |
| 2026-07-15 | 19 | 31,891 |

**After** (one row per day):

| date | our_highest_hour | limit | above_limit | warning | real_highest_hour | really_high |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-07-14 | 29,994 | 31,276 | -1,282 | 0 | 29,475 | 0 |
| 2026-07-15 | 31,891 | 31,276 | 615 | 1 | 33,448 | 1 |
| 2026-07-16 | 33,802 | 31,276 | 2,525 | 1 | 34,995 | 1 |
| 2026-07-17 | 33,984 | 31,276 | 2,708 | 1 | 35,313 | 1 |
| 2026-07-18 | 31,029 | 31,276 | -247 | 0 | 33,218 | 1 |

- **What:** we keep the highest of the 24 forecasts and warn if it is at or above the limit.
- **Why:** the limit (31,276.2 MW) is the top 10% of the daily peaks of the training days.
- **Where:** `src/final_test.py`, `days_table`.

### Step 5: mix up one input (for feature importance)

**Before and after** (temperature, first of the 5 times):

| date | hour | temp_f_before | temp_f_after |
| --- | --- | --- | --- |
| 2026-07-15 | 15 | 94.40 | 44.30 |
| 2026-07-15 | 16 | 93.63 | 29.89 |
| 2026-07-15 | 17 | 91.94 | 57.51 |
| 2026-07-15 | 18 | 91.33 | 54.46 |
| 2026-07-15 | 19 | 89.64 | 84.14 |

- **What:** each hour gets the temperature of another hour of 2026, picked at random. Its heating and cooling degrees move with it.
- **Why:** if the error grows a lot, the model needs this input.
- **Where:** `src/final_test.py`, `importance`. The saved forecasts are not changed.

## 2. All results

### Each hour, set A

| Who | MAE (MW) | RMSE (MW) | MAPE |
| --- | --- | --- | --- |
| Baseline (same hour last week) | 2,803 | 3,755 | 13.4% |
| CatBoost | 890 | 1,235 | 4.2% |

### Each hour, set B

| Who | MAE, 332 days | RMSE | MAPE | MAE without July 25 | RMSE | MAPE |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (same hour last week) | 2,671 | 3,605 | 13.0% | 2,656 | 3,582 | 13.0% |
| Official forecast | 529 | 752 | 2.6% | 524 | 741 | 2.6% |
| CatBoost | 830 | 1,132 | 4.0% | 830 | 1,133 | 4.0% |

On July 25 the official forecast had an error of 2,201 MW, because one part of it was far too low for 13 hours. Leaving that day out changes little.

On 79 of the 332 days of set B, our average error was smaller than the official one.

### The warning

| Days | Who | High days | Caught | Missed | False alarms | Recall | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A: 358 days | CatBoost | 69 | 54 | 15 | 4 | 78% | 93% |
| B: 332 days | Official forecast | 55 | 52 | 3 | 2 | 95% | 96% |
| B: 332 days | CatBoost | 55 | 43 | 12 | 2 | 78% | 96% |
| B without July 25: 331 days | Official forecast | 55 | 52 | 3 | 2 | 95% | 96% |
| B without July 25: 331 days | CatBoost | 55 | 43 | 12 | 2 | 78% | 96% |

**Confusion matrix, CatBoost, set A:**

|  | We warned | We did not warn |
| --- | --- | --- |
| Really high | 54 (caught) | 15 (missed) |
| Not high | 4 (false alarms) | 285 |

**PR-AUC, CatBoost, set A: 0.95** (0.90 on the 2025 folds; always saying the same would give 0.19). So our highest hour still puts the days in a good order. The limit is what cuts off too many high days, because our highest hours are too low.

### The high days we missed

| Day | Real highest hour (MW) | Our highest hour (MW) | Below the limit by (MW) | Official warning |
| --- | --- | --- | --- | --- |
| Jan 31 | 36,215 | 30,267 | 1,010 | missing |
| Feb 6 | 33,944 | 28,026 | 3,251 | missing |
| Feb 9 | 32,384 | 29,712 | 1,564 | missing |
| Feb 24 | 31,748 | 28,818 | 2,458 | yes |
| Jun 13 | 32,141 | 31,055 | 221 | yes |
| Jun 18 | 32,154 | 27,655 | 3,621 | **no** |
| Jul 18 | 33,218 | 31,029 | 247 | yes |
| Jul 27 | 31,658 | 30,345 | 931 | yes |
| Aug 6 | 31,706 | 30,161 | 1,115 | yes |
| Aug 7 | 31,555 | 31,116 | 160 | yes |
| Aug 9 | 31,979 | 30,625 | 652 | yes |
| Sep 10 | 32,326 | 30,651 | 625 | **no** |
| Sep 14 | 32,761 | 29,615 | 1,661 | yes |
| Sep 18 | 31,525 | 30,886 | 391 | yes |
| Sep 21 | 32,124 | 30,557 | 719 | **no** |

**False alarms:** Jan 15 (real highest hour 29,961 MW), Jan 24 (real highest hour 31,027 MW), Jan 26 (real highest hour 30,595 MW), Jun 10 (real highest hour 30,811 MW).

## 3. Where the errors are

### By month

| Month | Days in A | CatBoost MAE | Too high or low, on average | Days in B | CatBoost MAE | Official MAE |
| --- | --- | --- | --- | --- | --- | --- |
| Jan | 31 | 1,315 | +70 | 16 | 1,002 | 680 |
| Feb | 28 | 1,277 | −697 | 17 | 1,021 | 512 |
| Mar | 31 | 787 | +211 | 31 | 787 | 472 |
| Apr | 30 | 531 | +13 | 30 | 531 | 318 |
| May | 31 | 867 | −264 | 31 | 867 | 511 |
| Jun | 30 | 965 | −49 | 30 | 965 | 706 |
| Jul | 31 | 981 | −31 | 31 | 981 | 677 |
| Aug | 31 | 831 | −230 | 31 | 831 | 627 |
| Sep | 30 | 838 | −302 | 30 | 838 | 507 |
| Oct | 31 | 562 | −125 | 31 | 562 | 403 |
| Nov | 29 | 737 | −381 | 29 | 737 | 423 |
| Dec | 25 | 1,041 | −308 | 25 | 1,041 | 583 |

### By hour

| Hour ending | CatBoost MAE (A) | CatBoost MAE (B) | Official MAE (B) |
| --- | --- | --- | --- |
| 1 | 787 | 723 | 443 |
| 2 | 769 | 705 | 429 |
| 3 | 753 | 694 | 410 |
| 4 | 743 | 675 | 414 |
| 5 | 778 | 704 | 423 |
| 6 | 820 | 746 | 459 |
| 7 | 919 | 845 | 447 |
| 8 | 953 | 858 | 468 |
| 9 | 924 | 831 | 441 |
| 10 | 870 | 776 | 435 |
| 11 | 849 | 753 | 440 |
| 12 | 865 | 783 | 486 |
| 13 | 874 | 808 | 542 |
| 14 | 915 | 869 | 603 |
| 15 | 917 | 874 | 639 |
| 16 | 974 | 932 | 677 |
| 17 | 1,016 | 971 | 694 |
| 18 | 1,026 | 981 | 704 |
| 19 | 1,080 | 1,047 | 693 |
| 20 | 1,046 | 1,021 | 658 |
| 21 | 964 | 938 | 606 |
| 22 | 876 | 832 | 566 |
| 23 | 838 | 795 | 527 |
| 24 | 813 | 765 | 502 |

### The 10 worst days

| Day | CatBoost MAE | Too high or too low? | Official MAE | Forecast temperature (average against two days before) | Likely reason |
| --- | --- | --- | --- | --- | --- |
| Sat, Jan 31 | 3,523 | too low by 3,452 | missing | 18 to 29°F (−7°F) | unknown |
| Mon, Jan 26 | 2,983 | too high by 2,083 | missing | 17 to 38°F (+1°F) | unknown |
| Sun, Feb 1 | 2,722 | too low by 2,562 | missing | 14 to 29°F (−14°F) | 14°F colder than two days before |
| Mon, Feb 2 | 2,711 | too high by 188 | missing | 12 to 35°F (−1°F) | unknown |
| Fri, Jul 24 | 2,686 | too high by 2,686 | 1,495 | 70 to 77°F (−9°F) | hard for the official forecast too |
| Thu, Jan 15 | 2,595 | too high by 2,539 | 489 | 27 to 41°F (−11°F) | 11°F colder than two days before |
| Sat, Jan 24 | 2,568 | too high by 707 | missing | 25 to 36°F (−18°F) | 18°F colder than two days before |
| Fri, Feb 6 | 2,551 | too low by 2,551 | missing | 29 to 50°F (0°F) | unknown |
| Fri, Dec 25 | 2,420 | too high by 2,416 | 530 | 33 to 44°F (−21°F) | holiday; 21°F colder than two days before |
| Fri, Jan 30 | 2,407 | too low by 2,407 | missing | 27 to 43°F (+2°F) | unknown |

The rules for the reasons were written before the test: a holiday, a forecast temperature at least 10°F different from two days before, or an official error at least 2 times its usual one. They give **likely** reasons, not proof. If no rule fits, we write "unknown". We have no real measured weather, so we cannot say if the weather forecast was wrong.

**Seen only after the test:** the lowest forecast temperature in training was 19°F. In 2026 it went down to 12°F, and 5 days had hours colder than any training hour. A tree model cannot guess what happens beyond what it has seen. This may explain some of the winter errors, but we did not plan this check.

## 4. 2025 against 2026

|  | 2025 folds | 2025 rehearsal | 2025 folds, same dates as set B | 2026, set B | 2026, set A |
| --- | --- | --- | --- | --- | --- |
| CatBoost MAE (MW) | 838 | 852 | 804 | 830 | 890 |
| Official forecast MAE (MW) | 547 | – | 532 | 529 | – |
| Baseline MAE (MW) | 2,770 | 2,770 | 2,570 | 2,671 | 2,803 |
| Warning recall | 85% | 89% | – | 78% | 78% |
| Warning precision | 88% | 89% | – | 96% | 93% |

"Same dates as set B" means the 2025 folds without January 17 to February 11. **This column was added after the test,** because set B has fewer winter days and looked better than it is. Against it, our error grew by 3%, and the baseline's by 4%.

The reasons from the plan, one by one:

| Possible reason | What we see | Likely? |
| --- | --- | --- |
| 2026 was a harder year | On the same dates, the baseline got worse (2,570 → 2,671 MW), but the official forecast did not (532 → 529 MW) | Not clear |
| Demand moved to a new level | We are 167 MW too low on average, against 43 MW on the folds: 87 MW in January to April and 276 MW in September to December. The average demand is 20,684 MW, against 20,313 MW in 2025. Weather can also cause this | Likely, not proven |
| We trained only once | In the rehearsal, training once gave 852 MW, and the folds, which trained five times, gave 838 MW. The recall in the rehearsal was even higher (89%) | Only a small part |
| More training days than the folds had | Could make the error lower. We cannot separate it | Unknown |
| Luck in choosing the settings | 838 MW was the best of many tries, so a little of it was luck | Likely a small part |
| A different number of high days | 69 of 358 days were high (19%), against 54 of 364 in 2025 (15%). One day changes the recall by about 1.4 points | Luck may explain part of the lower recall |

**Why more missed days, but a similar hourly error?** The warning looks only at the highest hour of the day. On high days that hour was 838 MW too low on average, against 298 MW in 2025. The average error over all hours hides this.

## 5. Which inputs matter most

| Input | Error grows by (MW) | Lowest and highest of 5 times |
| --- | --- | --- |
| Temperature (with heating and cooling degrees) | 3,235 | 3,221 to 3,249 |
| Hour | 1,074 | 1,049 to 1,099 |
| Same hour, 2 days before | 421 | 417 to 425 |
| Humidity | 321 | 317 to 327 |
| Weekday | 280 | 268 to 292 |
| Month | 175 | 171 to 185 |
| Same hour, 7 days before | 149 | 146 to 151 |
| Average of the last complete week | 48 | 43 to 55 |
| Holiday | 29 | 27 to 31 |

## 6. Every measure and chart, step by step

### MAE: the average error

1. **What it shows:** how many MW we are wrong in a normal hour.
2. **Tiny example:** made-up numbers: the errors are 100, 300 and 200 MW. (100 + 300 + 200) / 3 = 200 MW.
3. **Real data:** hours 15 to 17 of July 15, 2026 have errors of 490, 931 and 2,202 MW, so on average 1,208 MW. Over all 8,591 hours of set A it is 890 MW.
4. **Full table or chart:** 2 forecasts on set A, and 3 forecasts on B and on B without July 25: 8 averages.
5. **Code:** `np.mean(np.abs(pred - real))`
6. **Tells us / hides:** the normal size of our error. It hides extreme days, and if we are too high or too low.

### RMSE: big misses count more

1. **What it shows:** an average error in which a big miss counts much more.
2. **Tiny example:** made-up numbers: errors 100, 300 and 200. Squares: 10,000 + 90,000 + 40,000 = 140,000. Divided by 3 = 46,667. The square root is 216 MW, more than the MAE of 200.
3. **Real data:** over the 8,591 hours of set A: 1,235 MW, against an MAE of 890 MW.
4. **Full table or chart:** the same 8 cases as for the MAE.
5. **Code:** `np.sqrt(np.mean((pred - real) ** 2))`
6. **Tells us / hides:** a big gap between RMSE and MAE means some very bad hours. It does not say which ones.

### MAPE: the error in percent

1. **What it shows:** how many percent we are wrong.
2. **Tiny example:** made-up numbers: errors 100, 300 and 200 MW, real demand 10,000, 10,000 and 20,000 MW. That is 1%, 3% and 1%, so on average 1.7%.
3. **Real data:** over the 8,591 hours of set A: 4.2%.
4. **Full table or chart:** the same 8 cases as for the MAE.
5. **Code:** `np.mean(np.abs(pred - real) / real) * 100`
6. **Tells us / hides:** easy to compare with other areas. An error of the same size counts more when demand is low.

### The warning: recall and precision

![The warning: recall and precision](charts/warning_days.png)

1. **What it shows:** how many high days we catch, and how many of our warnings are right. One dot in the chart is one day.
2. **Tiny example:** made-up numbers: 3 high days, and we warn on 2 of them and on 1 normal day. Recall = 2 / 3 = 67%. Precision = 2 / 3 = 67%.
3. **Real data:** 69 high days in set A. Recall = 54 / 69 = 78%. Precision = 54 / 58 = 93%.
4. **Full table or chart:** 54 + 15 + 4 + 285 = 358 dots.
5. **Code:** `d["our_warning"] = (d["our_peak"] >= limit).astype(int)`
6. **Tells us / hides:** the mistakes that matter for an energy manager. It hides how close a missed day was; the chart shows that.

### PR-AUC

1. **What it shows:** one number for how well our highest hour puts high days before normal days, for every possible cutoff.
2. **Tiny example:** made-up numbers: three days in order of our highest hour are high, not high, high. At the first high day 1 of 1 is right (100%), at the second 2 of 3 (67%). The average is 83%.
3. **Real data:** the 358 days of set A, with 69 high days: 0.95.
4. **Full table or chart:** one number for set A. The official forecast is compared only by its yes or no.
5. **Code:** `average_precision_score(days["high"], days["our_peak"])`
6. **Tells us / hides:** the order of the days is good. It does not say if the limit we use is a good cutoff.

### Error by month

![Error by month](charts/by_month.png)

1. **What it shows:** in which months we are more wrong.
2. **Tiny example:** made-up numbers: three July hours with errors 500, 900 and 700 MW give one point: 700 MW.
3. **Real data:** July 2026 has 31 days x 24 = 744 hours. Our average error is 981 MW, the official one 677 MW.
4. **Full table or chart:** 12 months x 2 lines = 24 averages. In January and February the two lines cover different days; the table in section 3 has both on the same days.
5. **Code:** `(t[c] - t["real_demand"]).abs().groupby(month).mean()`
6. **Tells us / hides:** winter is the hardest. An average hides single very bad days, such as January 31.

### Error by hour

![Error by hour](charts/by_hour.png)

1. **What it shows:** at which time of the day we are more wrong.
2. **Tiny example:** made-up numbers: hour 17 on three days has errors 800, 1,000 and 1,200 MW, so its point is 1,000 MW.
3. **Real data:** hour 17 has 358 days in set A, with an average error of 1,016 MW. The chart uses set B: 971 MW for us and 694 MW for the official forecast.
4. **Full table or chart:** 24 hours x 2 lines = 48 averages, on the same days for both.
5. **Code:** `(t[c] - t["real_demand"]).abs().groupby(t["hour"]).mean()`
6. **Tells us / hides:** the evening is the hardest (hour 19 on set A: 1,080 MW). It mixes winter and summer, which have their peaks at different hours.

### The 10 worst days

1. **What it shows:** the days with our biggest average error.
2. **Tiny example:** made-up numbers: day 1 has 900 MW, day 2 has 2,500 MW, day 3 has 700 MW. The worst day is day 2.
3. **Real data:** each of the 358 days of set A gets one average of its hours. The 10 highest are in section 3.
4. **Full table or chart:** 10 rows from 358 daily averages.
5. **Code:** `errors.nlargest(10, "ours")`
6. **Tells us / hides:** where the model fails. The likely reasons are simple rules, not proof.

### The two example days

![The two example days](charts/example_days.png)

1. **What it shows:** real demand and the two forecasts, hour by hour.
2. **Tiny example:** made-up numbers: at hour 17 real demand is 32,000 and our forecast 31,500, so the two lines are 500 MW apart.
3. **Real data:** July 15, 2026: our average error is 1,046 MW, the official one 454 MW. July 16, 2025 (from fold 3): 670 and 362 MW.
4. **Full table or chart:** 2 days x 3 lines x 24 hours = 144 points.
5. **Code:** `ax.plot(e["hour"], e[c])`
6. **Tells us / hides:** how an error looks on a real day. Two days say nothing about the whole year. 2026 was chosen by a rule before the test: the third Wednesday of July.

### Which inputs matter most

![Which inputs matter most](charts/importance.png)

1. **What it shows:** how much worse the forecast gets without a useful value of one input.
2. **Tiny example:** made-up numbers: the error is 900 MW. With mixed-up humidity it is 1,000 MW three times, so humidity gets 1,000 − 900 = 100 MW.
3. **Real data:** temperature mixed up 5 times over 8,591 hours: the MAE grows by 3,221 to 3,249 MW, 3,235 MW on average.
4. **Full table or chart:** 9 inputs x 5 times = 45 new errors, averaged to 9 bars.
5. **Code:** `E.mae(model.predict(mixed), y) - start`
6. **Tells us / hides:** what the model relies on. It does not show causes. The past-demand inputs are alike and can replace each other, so each looks less important than it is. Holidays are few, so their average effect looks small.

## 7. The files for the app

- `predictions_2026.csv`: one row per hour. `days_2026.csv`: one row per day. The official columns are empty on the 26 days without an official forecast.
- `run_2026.json`: when the test ran, with which code, settings and limit. `importance_2026.csv`: the 45 importance values.
