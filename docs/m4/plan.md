# Milestone 4 plan: the one test on 2026

## What and why

We train the chosen model one last time and test it **once** on 2026, a year it has never seen. It is like the real exam after five practice exams.

Everything is already locked in `reports/m3/choices.json`:

- **Hourly model:** CatBoost, with depth 4, 2,000 trees, learning rate 0.05, `l2_leaf_reg` 3, `rsm` 1.0.
- **Warning:** warn if our highest predicted hour is **at or above the limit**.

We save the result, win or lose. No tuning after it.

**What was looked at for this plan:** for 2026, only which hours are missing. No 2026 demand, forecast or error was printed, charted or scored.

## 1. Training

| | |
| --- | --- |
| Training days | 2024-01-21 to 2025-12-30: **709 usable days**, 17,015 hours (Nov 2, 2025 has no real demand) |
| Gap day | 2025-12-31, not used for training. On the morning we predict January 1, its demand is not complete yet |
| The limit | **31,276 MW**: the top 10% of the daily peaks of these 709 days. 71 of them are high days |

The limit stays the same for all of 2026.

## 2. The test days

- **Every complete day from January 1 to December 25, 2026: 358 days, 8,591 hours.** Only November 1 is left out: it has no real demand.
- **Train once.** The model does not learn from any 2026 day.
- **The inputs do move on.** To predict July 15, the model sees the demand of July 13, as it would in real life. That is not training.

We use two sets of days, because the official forecast is missing from January 17 to February 11:

| Set | Days | Hours | Who is compared |
| --- | --- | --- | --- |
| **A.** All complete days | 358 | 8,591 | Baseline, CatBoost |
| **B.** Days with an official forecast | 332 | 7,967 | Baseline, official forecast, CatBoost |
| **B without July 25** | 331 | 7,943 | The same three |

- On July 25, one part of the official forecast is far too low for 13 hours. We show both versions, so that one bad day does not decide the result.
- **Be careful:** the 26 days missing from B are all in winter, our hardest season in 2025. So A and B are not equally hard. We compare with the official forecast only inside B.

## 3. Before the test: a rehearsal on 2025

We run the same code with the dates moved back one year: train up to 2024-12-30, test on 2025.

1. **Is the code right?** Fold 1 of milestone 3 used the same training days. So our forecasts for January 1 to March 14, 2025 must be **the same** as the ones we saved then.
2. **What does "train once" cost?** The folds trained again five times during 2025. The rehearsal trains once for the whole year, like the real test. It has only one year of training days, so it is not a perfect comparison either.

The rehearsal score is only for comparing. It changes no choice.

**Order of work:**

1. Write the code and its tests.
2. Run the rehearsal on 2025.
3. Run all tests, old and new.
4. Commit to git.
5. Run the 2026 test once.
6. Make the report.

**The test script refuses to run if:**

- 2026 results already exist, or
- the code has changes that are not committed.

It saves the forecasts before it computes any score. The report is made by a second script, which only reads the saved forecasts. So we can fix a sentence or a chart without testing again.

**If we find a mistake after the test,** I stop and tell you. If you decide to run again, the report shows both results and says why.

## 4. What we measure

**Each hour:** MAE (average error), RMSE (punishes big misses more) and MAPE (error in percent), as before.

**The warning:**

| Word | Meaning |
| --- | --- |
| Caught | A high day, and we warned |
| Missed | A high day, and we did not warn. **The worse mistake** |
| False alarm | We warned, but the day was not high |
| Recall | Caught ÷ all high days |
| Precision | Caught ÷ all warnings |

Example with made-up numbers: 40 high days, 34 caught, 6 missed, 4 false alarms. Recall = 34 ÷ 40 = 85%. Precision = 34 ÷ 38 = 89%.

- A high day in 2026 has a real peak at or above 31,276 MW. There may be more or fewer than 10% of them.
- The baseline is not in the warning tables. For this question, our baseline is the official forecast.
- `details.md` also shows PR-AUC and the confusion matrix.

## 5. Where the errors are

- **By month:** one chart with the MAE of CatBoost, and the official forecast on the days of set B. January and February have only 16 and 17 days in B, so there the two lines cover different days. A table with both on the same days goes in `details.md`.
- **By hour:** one chart with the MAE for each of the 24 hours.
- **The 10 worst days:** the 10 days of set A with the highest average CatBoost error. For each one we look at:
  - the forecast temperature, and how much it changed from two days before
  - holiday or weekend
  - whether we were too high or too low
  - whether the official forecast was also bad that day (then the day was probably hard for everyone)

  These are **likely** reasons, not proof. If nothing stands out, we write "unknown". We have no real measured weather, so we cannot prove that a weather forecast was wrong.

**Example day, fixed now: Wednesday, July 15, 2026.** The rule: the third Wednesday of July, the same as July 16, 2025. All its data exists. We keep it even if our forecast is bad that day. July 16, 2025 is also shown, from the milestone 3 folds.

## 6. Which inputs matter most?

**New idea, permutation importance:** mix up one input, so that each hour gets the value of another hour, and see how much the error grows. If it grows a lot, the model needs that input. It is like hiding one ingredient from a cook and tasting how much worse the dish gets.

- We do this with the trained model on the hours of set A, 5 times per input, and take the average. Nothing is trained again.
- Temperature, heating degrees and cooling degrees are mixed **together**, because they all come from the same temperature.
- **What it hides:** the three past-demand inputs are alike. If one is mixed up, the others can partly replace it, so each may look less important than it is. It also does not show causes.

## 7. Comparing with 2025

The 2025 fold results were 838 MW, recall 85% and precision 88%. They were on days with an official forecast, so **set B is the closest match**. We show A too.

Possible reasons for a difference, written down before we see the result, and how we will check each one:

| Possible reason | What we will look at |
| --- | --- |
| 2026 was a harder or easier year | Did the errors of the baseline and the official forecast change in the same direction? |
| Demand moved to a new level | Are we too low or too high on average, and does it grow during the year? |
| We trained only once | Does the error grow in later months? What did the rehearsal show? |
| More training days than the folds had | Could make the error lower. We cannot separate this from the other reasons |
| Luck in choosing the settings | The 838 MW was the best of many tries, so it may look too good |
| A different number of high days | How many there are. With few high days, one day changes recall a lot |

We say "likely" when we cannot prove it. If 2026 is worse, we write that first, not at the end.

## 8. The empty results tables

`report.md` has four small tables: 1, 2, 3 and 4. The others go in `details.md`.

### Table 1: each hour, all complete days (set A: 358 days, 8,591 hours)

| Who | MAE (MW) | RMSE (MW) | MAPE |
| --- | --- | --- | --- |
| Baseline (same hour last week) | | | |
| CatBoost | | | |

### Table 2: each hour, days with an official forecast (set B)

| Who | MAE, 332 days | RMSE | MAPE | MAE without July 25 | RMSE | MAPE |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (same hour last week) | | | | | | |
| Official forecast | | | | | | |
| CatBoost | | | | | | |

### Table 3: the high-demand warning

| Days | Who | High days | Caught | Missed | False alarms | Recall | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A: 358 days | CatBoost | | | | | | |
| B: 332 days | Official forecast | | | | | | |
| B: 332 days | CatBoost | | | | | | |
| B without July 25: 331 days | Official forecast | | | | | | |
| B without July 25: 331 days | CatBoost | | | | | | |

### Table 4: 2025 against 2026

| | 2025 folds | 2026, set B | 2026, set A |
| --- | --- | --- | --- |
| CatBoost MAE (MW) | 838 | | |
| Official forecast MAE (MW) | 547 | | – |
| Baseline MAE (MW) | 2,770 | | |
| Warning recall | 85% | | |
| Warning precision | 88% | | |

`details.md` adds the rehearsal as one more column.

### Table 5: error by month

| Month | Days in A | CatBoost MAE | Days in B | CatBoost MAE | Official MAE |
| --- | --- | --- | --- | --- | --- |
| January | 31 | | 16 | | |
| February | 28 | | 17 | | |
| March | 31 | | 31 | | |
| April | 30 | | 30 | | |
| May | 31 | | 31 | | |
| June | 30 | | 30 | | |
| July | 31 | | 31 | | |
| August | 31 | | 31 | | |
| September | 30 | | 30 | | |
| October | 31 | | 31 | | |
| November | 29 | | 29 | | |
| December | 25 | | 25 | | |

The error by hour has the same layout, with 24 rows.

### Table 6: the 10 worst days

| Day | CatBoost MAE | Too high or too low? | Official MAE | Forecast temperature | Likely reason |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

### Table 7: which inputs matter most

| Input | Error grows by (MW) |
| --- | --- |
| Temperature (with heating and cooling degrees) | |
| Humidity | |
| Hour | |
| Weekday | |
| Month | |
| Holiday | |
| Same hour, 2 days before | |
| Same hour, 7 days before | |
| Average of the last complete week | |

## 9. What you will get

| File | What it is |
| --- | --- |
| `src/final_test.py` | Trains once, saves the forecasts, and refuses to run a second time. Also does the rehearsal |
| `src/final_report.py` | Reads the saved forecasts and makes the tables, charts and reports |
| `tests/test_final.py` | The new tests |
| `reports/m4/predictions_2026.csv` | **For the app.** One row per hour: real demand, our forecast, official forecast, baseline |
| `reports/m4/days_2026.csv` | **For the app.** One row per day: real peak, our highest hour, the limit, MW above or below it, both warnings |
| `reports/m4/report.md`, `details.md`, `charts/` | The simple story, everything else, and the charts |
| `docs/m4/review.md` | The review |

The two files for the app are small and go into git, so a new person can run the app without training. The official forecast is empty on the 26 days where it is missing.

## 10. Yes/no checks

**Before the test**

- [ ] Training ends on 2025-12-30, and changing any 2026 demand value does not change the model or the limit.
- [ ] The model settings and the warning rule are read from `choices.json`.
- [ ] The rehearsal gives the same forecasts as fold 1 of milestone 3.
- [ ] No input uses demand from the day before (D-1) or later.
- [ ] The script refuses to run if results exist, or if the code is not committed.
- [ ] All tests pass, and everything is committed.

**After the test**

- [ ] Set A has 358 days, and set B has 332. Everyone in a table is scored on the same hours.
- [ ] The test ran once, and the report shows which commit was used.
- [ ] The numbers are the same in the charts, tables, reports and app files.
- [ ] `choices.json` has not changed.

**Not included:** new models, new settings, a new cutoff, training again during 2026, and the app itself.

**Approved on 2026-12-27.**
