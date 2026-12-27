# Milestone 3: train and compare the models, in short

## What we wanted

We wanted to train our models, compare them fairly with the baseline and the official forecast, and pick one for each question. Nothing from 2026 was used.

## What we did

1. **Wide search:** five hourly models and three warning models, with 149 combinations of settings, far apart.
2. **Fine search, the last one:** 205 combinations close to the best ones of the wide search. That is 205 x 5 folds = **1,025 trainings**.
3. **Same test for everyone:** the five folds of milestone 2, on the same hours and days.

**How it works:** it is like finding a radio station. First turn the button in big steps, then in small steps around the best sound. We fixed one rule before running: we change a model's settings only if the new score is **at least 1% better**.

## Demand each hour

![Error by model](charts/error_by_model.png)

- **What you see:** the average error per hour for each model. Shorter is better.
- **How one point is made:** one bar is the average of 8,735 hourly errors.
- **What it means:** **CatBoost is the best, at 838 MW.** The fine search found nothing better for it. Our error is about 3.3 times smaller than the baseline's. The official forecast (547 MW) is still clearly better.

| Who | MAE (MW) | RMSE (MW) | MAPE | Beats the baseline? |
| --- | --- | --- | --- | --- |
| Baseline (same hour last week) | 2,770 | 3,847 | 13.5% | – |
| Official forecast | 547 | 755 | 2.6% | Yes |
| Ridge | 1,388 | 1,823 | 6.8% | Yes |
| Random Forest | 1,003 | 1,390 | 4.8% | Yes |
| LightGBM | 857 | 1,194 | 4.1% | Yes |
| XGBoost | 858 | 1,197 | 4.1% | Yes |
| CatBoost | 838 | 1,190 | 4.0% | Yes |

**Our pick: CatBoost.** LightGBM is next, 2.3% worse, so no simpler model is within 2%.

## Is a team of models better?

We tried the plain average of the three boosting models, and a stack, which learns how much to trust each model. The stack learns from earlier folds, so this comparison uses folds 2 to 5 only.

| Who | MAE (MW) | Against the best single model |
| --- | --- | --- |
| Official forecast | 498 | – |
| CatBoost | 730 | best single model |
| Average of 3 | 731 | +0.1% |
| Stack | 763 | +4.5% |

**No.** Neither is more than 2% better than CatBoost alone, so we keep the single model.

## Did the fine search help?

| Model | Training error, wide → fine | Fold error, wide → fine | Improvement | We use |
| --- | --- | --- | --- | --- |
| Ridge | 1,255 → 1,255 | 1,388 → 1,388 | 0.0% | wide |
| Random Forest | 232 → 232 | 1,003 → 1,003 | 0.0% | wide |
| LightGBM | 468 → 543 | 868 → 857 | 1.4% | **fine** |
| XGBoost | 442 → 417 | 869 → 858 | 1.3% | **fine** |
| CatBoost | 460 → 460 | 838 → 838 | 0.0% | wide |

**Hourly models with new settings:** LightGBM, XGBoost. **Warning models with new settings:** Logistic Regression. The others improved by less than 1%, so they keep their old settings. No new combination of CatBoost was at least 1% better, so it keeps: depth = 4, iterations = 2000, learning_rate = 0.05, l2_leaf_reg = 3, rsm = 1.0.

![Training and fold error](charts/training_vs_fold.png)

- **What you see:** the error on days a model has already seen (gray) and on new days (blue).
- **How one point is made:** a gray bar is the average training error of the five folds.
- **What it means:** tree models remember part of the days they have seen. We choose only by the error on new days.

**Best settings still at the edge of our list:** LightGBM: num_leaves = 4 (lowest); XGBoost: max_depth = 5 (lowest), n_estimators = 2000 (highest), subsample = 0.8 (highest), colsample_bytree = 0.4 (lowest), reg_lambda = 5 (lowest). Values further out might be a little better.

## High-demand warning

![Precision and recall](charts/precision_recall.png)

- **What you see:** each line shows how many warnings are right as we try to catch more high days.
- **How one point is made:** pick one cutoff, warn for every day above it, and count the right and wrong warnings.
- **What it means:** the best hourly model, SVM and Random Forest are close. The official forecast catches more.

| Who | PR-AUC | Cutoff | Caught (of 54) | False alarms | Recall | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (always 10%) | 0.15 | – | – | – | – | – |
| Official forecast above the limit | – | the limit | 53 | 6 | 98% | 90% |
| Logistic Regression | 0.75 | 0.578 | 48 | 29 | 89% | 62% |
| Random Forest | 0.90 | 0.798 | 44 | 6 | 81% | 88% |
| SVM | 0.92 | 0.970 | 44 | 6 | 81% | 88% |
| Best hourly model, above the limit | 0.90 | the limit | 46 | 6 | 85% | 88% |
| Best hourly model, cutoff moved | 0.90 | limit + 397 MW | 46 | 3 | 85% | 94% |

The SVM number is a **score, not a probability**.

**The warning we use: the best hourly model above the limit.** This was decided before seeing any 2026 result. The new numbers still support it: it catches 46 high days and SVM 44, with 6 false alarms against 6. In January to mid-March it caught 13 of 15 high days, SVM 11. Missing a high day is the worse mistake, and one model for both questions is simpler. But the two are close: the PR-AUC is 0.90 for the hourly model and 0.92 for SVM, and both catch the highest day of 2025 (January 23). A difference of 2 days can be luck.

## Our example day

![July 16, 2025](charts/example_day.png)

- **What you see:** Wednesday, July 16, 2025: real demand, our forecast and the official one.
- **How one point is made:** one forecast for one hour, made without any demand from the day before.
- **What it means:** our average error was 670 MW, the official one 362 MW. At the peak hour we were 397 MW too high. In the last five hours we were 1,139 MW too high on average.

## Problems we found

- We do not beat the official forecast. On high days, our highest hour is 298 MW too low on average.
- Winter is the hardest: our error in the first fold is 1,265 MW.
- The choice of CatBoost was close: LightGBM is 2.3% worse, and our rule needs 2%.
- **Trying many settings makes the best score look too good,** because a part of it is luck. We tried 149 and then 205 combinations on the same folds we report. The 2026 test is the fair answer.

## What is next

The choices are now locked. Milestone 4 trains CatBoost on all of 2024 and 2025, and tests it once on 2026.

---

Every setting we tried, and step-by-step explanations: [details.md](details.md).
