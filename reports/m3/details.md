# Milestone 3 details: train and compare the models

Models are trained by `src/train.py`; this file is made by `src/compare.py`. Every number comes from that run. Nothing from 2026 is used: the data is cut at 2025-12-31. The short version is [report.md](report.md).

## 1. What we did, with before and after

The example is Wednesday, July 16, 2025 (fold 3).

### Step 1: yes/no columns and scaling (Ridge, Logistic Regression and SVM only)

**Before:**

| hour | weekday | month | temp_f | same_hour_d2 |
| --- | --- | --- | --- | --- |
| 15 | 2 | 7 | 92.88 | 32,785 |
| 16 | 2 | 7 | 92.44 | 33,351 |
| 17 | 2 | 7 | 92.31 | 33,660 |

**After** (a few of the columns):

| hour_15 | hour_16 | hour_17 | weekday_2 | month_7 | temp_f | same_hour_d2 |
| --- | --- | --- | --- | --- | --- | --- |
| 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 2.13 | 2.96 |
| 0.00 | 1.00 | 0.00 | 1.00 | 1.00 | 2.10 | 3.09 |
| 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 2.09 | 3.16 |

- **What:** each hour, weekday and month gets its own 0/1 column. Numbers become "how far from the usual": (92.3 − 60.8) / 15.1 = 2.09 for the temperature at hour 17.
- **Why:** otherwise MW values in the thousands would drown the small numbers. The average and spread come from the 11,783 training hours of the fold only.
- **Where:** `src/train.py`, `scaled`.

### Step 2: from inputs to a forecast

**Before** (inputs):

| hour | temp_f | cooling_deg | same_hour_d2 | same_hour_d7 | avg_d8_d2 |
| --- | --- | --- | --- | --- | --- |
| 15 | 92.88 | 27.88 | 32,785 | 33,032 | 24,962 |
| 16 | 92.44 | 27.44 | 33,351 | 33,720 | 24,962 |
| 17 | 92.31 | 27.31 | 33,660 | 33,759 | 24,962 |

**After** (CatBoost):

| hour | our_forecast | real | error |
| --- | --- | --- | --- |
| 15 | 31,614 | 31,432 | 182 |
| 16 | 32,035 | 32,002 | 33.00 |
| 17 | 32,690 | 32,293 | 397 |

- **What:** the model, trained on 11,783 hours up to 2025-05-25, turns the inputs into MW.
- **Why:** this is the forecast we compare with the real demand.
- **Where:** `src/train.py`, `run_hourly`.

### Step 3: from 24 hours to one warning (best hourly model)

**Before** (3 of the 24 hours):

| date | hour | our_forecast |
| --- | --- | --- |
| 2025-07-16 | 15 | 31,614 |
| 2025-07-16 | 16 | 32,035 |
| 2025-07-16 | 17 | 32,690 |

**After** (one row per day):

| date | our_highest_hour | limit | above_limit | warn | really_high |
| --- | --- | --- | --- | --- | --- |
| 2025-07-13 | 29,902 | 30,892 | -990 | 0 | 1 |
| 2025-07-14 | 33,440 | 30,892 | 2,548 | 1 | 1 |
| 2025-07-15 | 32,020 | 30,892 | 1,128 | 1 | 1 |
| 2025-07-16 | 32,690 | 30,892 | 1,798 | 1 | 1 |
| 2025-07-17 | 31,562 | 30,892 | 670 | 1 | 1 |

- **What:** we keep the highest of the 24 forecasts and warn if it is above the fold's limit.
- **Why:** it is the same rule as for the official forecast.
- **Where:** `src/compare.py`, `compare`.

### Step 4: from score to warning (SVM)

**Before:** the score. **After:** warn, yes (1) or no (0):

| date | score | cutoff | warn | really_high |
| --- | --- | --- | --- | --- |
| 2025-07-13 | 1.90 | 0.97 | 1 | 1 |
| 2025-07-14 | 3.40 | 0.97 | 1 | 1 |
| 2025-07-15 | 1.83 | 0.97 | 1 | 1 |
| 2025-07-16 | 1.65 | 0.97 | 1 | 1 |
| 2025-07-17 | 2.69 | 0.97 | 1 | 1 |

- **What:** warn if the score is at or above the cutoff. The SVM score is a distance from the border, **not a probability**, so it can be below 0 or above 1.
- **Why:** the 80% rule needs a yes or no.
- **Where:** `src/compare.py`, `choose_cutoff`.

## 2. The newest models

- **CatBoost** adds trees one after another to fix the mistakes that are left, like LightGBM and XGBoost. The difference: every tree asks the same question at each level, like a doctor who asks every patient the same short list of questions.
- **Average of 3:** the plain mean of LightGBM, XGBoost and CatBoost, like asking three friends and taking the middle.
- **Stack:** a small model learns how much to trust each model, like a boss who listens more to the adviser who was right before.

The other models are explained in the [plan](../../docs/m3/plan.md). The ideas (folds, grid search, boosting and so on) are explained in "My questions" in the [review](../../docs/m3/review.md).

## 3. How tuning works

**Grid search** trains every combination of a few values. **Random search** trains a fixed number of random combinations, because all of them would be too many. For example, LightGBM alone has 20,000 possible combinations, and we tried 50.

**Coarse-to-fine search:** first a wide search with values far apart, then a fine search with values close around the best ones. It is like finding a radio station: first big steps, then small steps around the best sound.

This page is about the fine search. The 149 combinations of the wide search are in `all_params_wide.csv`.

| Question | Model | How | Combinations |
| --- | --- | --- | --- |
| hourly | Ridge | grid search | 4 |
| hourly | Random Forest | grid search | 9 |
| hourly | LightGBM | random search | 50 |
| hourly | XGBoost | random search | 50 |
| hourly | CatBoost | random search | 60 |
| daily | Logistic Regression | grid search | 5 |
| daily | Random Forest | grid search | 15 |
| daily | SVM | grid search | 12 |
| **Total** |  |  | **205** |

205 combinations x 5 folds = **1,025 trainings**.

**Training score:** on the days the model learned from, averaged over the five folds. **Fold score:** on all check rows together, never seen before. We choose by the fold score. All combinations are in appendix E and in `all_params.csv`; the best ones are in `best_params.json`.

### What every setting does

| Setting | Models | What it does | If I raise it | If I lower it |
| --- | --- | --- | --- | --- |
| `alpha` | Ridge | How strongly the weights are kept small | Simpler model; too high misses patterns | Freer weights; close to plain linear regression |
| `C` | Logistic Regression, SVM | How hard the model tries to get every training day right | Follows the training days more closely; may memorize | Smoother and simpler; may miss patterns |
| `gamma` | SVM | How far the influence of one training day reaches ("scale" = set from the data) | Only very similar days count; wavier border, may memorize | Far days count too; smoother border |
| `min_samples_leaf` | Random Forest | The fewest rows a final branch may hold | Simpler trees, less memorizing | More detailed trees, more memorizing |
| `max_features` | Random Forest | The share of inputs each split may look at | Each tree is stronger, but the trees are more alike | The trees differ more, but each one is weaker |
| `num_leaves` | LightGBM | The most final branches a tree may have | More detail; may memorize | Simpler trees; usually needs more trees |
| `max_depth`, `depth` | XGBoost, CatBoost | How many questions deep a tree may go | More detail; may memorize; slower | Simpler trees; usually needs more trees |
| `n_estimators`, `iterations` | LightGBM, XGBoost, CatBoost | How many trees are added, one after another | Fixes more mistakes; too many learn noise; slower | Faster; may stop before the pattern is learned |
| `learning_rate` | LightGBM, XGBoost, CatBoost | How big each correction is | Learns fast; may overshoot and memorize | Careful small steps; needs more trees |
| `min_child_samples` | LightGBM | The fewest hours a final branch may hold | Simpler trees, less memorizing | More detail, more memorizing |
| `min_child_weight` | XGBoost | Almost the same: the least data a final branch may hold | Simpler trees, less memorizing | More detail, more memorizing |
| `subsample` | XGBoost | The share of hours each tree sees | Each tree sees more data; trees are more alike | Trees differ more; less memorizing, but too low loses information |
| `rsm` | CatBoost | The share of inputs each split may use | Each split sees more inputs; trees are more alike | Trees differ more; less memorizing, but too low loses information |
| `colsample_bytree` | LightGBM, XGBoost | The share of inputs each tree may use | Each tree sees more inputs; trees are more alike | Trees differ more; less memorizing, but too low loses information |
| `reg_lambda`, `l2_leaf_reg` | LightGBM, XGBoost, CatBoost | Keeps the corrections of each tree small | More careful; too high learns too little | Freer; may memorize |

### Wide search against fine search

**The rule, fixed before running:** we change a model's settings only if the fold score is at least 1% better. A smaller difference is probably luck.

How the improvement is calculated: for MAE, 1 − fine / wide. For PR-AUC, fine / wide − 1. For example, made-up numbers: 1,000 → 980 MW is 1 − 980 / 1,000 = 2.0%.

**Hourly models (MAE in MW, lower is better)**

| Model | Wide-search best | Fine-search best | Training MAE, wide → fine | Fold MAE, wide → fine | Improvement | We use |
| --- | --- | --- | --- | --- | --- | --- |
| Ridge | alpha = 0.01 | alpha = 0.001 | 1,255 → 1,255 | 1,388 → 1,388 | 0.0% | wide |
| Random Forest | min_samples_leaf = 1, max_features = 0.5 | the same | 232 → 232 | 1,003 → 1,003 | 0.0% | wide |
| LightGBM | num_leaves = 7, n_estimators = 2000, learning_rate = 0.05, min_child_samples = 20, colsample_bytree = 0.6, reg_lambda = 10 | num_leaves = 4, n_estimators = 3000, learning_rate = 0.06, min_child_samples = 15, colsample_bytree = 0.5, reg_lambda = 15 | 468 → 543 | 868 → 857 | 1.4% | **fine** |
| XGBoost | max_depth = 6, n_estimators = 1000, learning_rate = 0.02, min_child_weight = 20, subsample = 0.7, colsample_bytree = 0.6, reg_lambda = 10 | max_depth = 5, n_estimators = 2000, learning_rate = 0.02, min_child_weight = 20, subsample = 0.8, colsample_bytree = 0.4, reg_lambda = 5 | 442 → 417 | 869 → 858 | 1.3% | **fine** |
| CatBoost | depth = 4, iterations = 2000, learning_rate = 0.05, l2_leaf_reg = 3, rsm = 1.0 | the same | 460 → 460 | 838 → 838 | 0.0% | wide |

**Warning models (PR-AUC, higher is better)**

| Model | Wide-search best | Fine-search best | Training PR-AUC, wide → fine | Fold PR-AUC, wide → fine | Improvement | We use |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | C = 1 | C = 0.5 | 0.617 → 0.592 | 0.747 → 0.755 | 1.1% | **fine** |
| Random Forest | min_samples_leaf = 5, max_features = 0.3 | min_samples_leaf = 7, max_features = 0.4 | 0.965 → 0.950 | 0.900 → 0.903 | 0.3% | wide |
| SVM | C = 1000, gamma = 0.01 | C = 1000, gamma = 0.005 | 0.965 → 0.957 | 0.922 → 0.927 | 0.6% | wide |

### Best settings still at the edge of the list

This is about the settings we use. "At the edge" means the value is the lowest or highest one of the fine search, so a value further out might be better. Values that cannot go further (such as a share of 1.0, or 1 row per branch) are not counted.

| Question | Model | At the edge |
| --- | --- | --- |
| hourly | Ridge | nothing |
| hourly | Random Forest | nothing |
| hourly | LightGBM | num_leaves = 4 (lowest) |
| hourly | XGBoost | max_depth = 5 (lowest), n_estimators = 2000 (highest), subsample = 0.8 (highest), colsample_bytree = 0.4 (lowest), reg_lambda = 5 (lowest) |
| hourly | CatBoost | nothing |
| daily | Logistic Regression | nothing |
| daily | Random Forest | nothing |
| daily | SVM | nothing |

### Does a lower training error mean a better model?

No. This table takes the combination with the **lowest training error** of each boosting model:

| Model | Lowest training MAE | Its fold MAE | Its rank | Training MAE of the best | Fold MAE of the best |
| --- | --- | --- | --- | --- | --- |
| LightGBM | 271 | 878 | 30 of 50 | 543 | 857 |
| XGBoost | 310 | 861 | 4 of 50 | 417 | 858 |
| CatBoost | 245 | 854 | 44 of 60 | 460 | 838 |

The combinations that remember the training days best are not the best on new days. That is overfitting.

## 4. Checking our loop with GridSearchCV (Ridge)

`GridSearchCV` is scikit-learn's ready-made grid search. We gave it our own five folds as a list of (training rows, check rows), with `scoring="neg_mean_absolute_error"`. No KFold and no shuffling.

| alpha | Who | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.001 | GridSearchCV | 1,901.4 | 1,345.3 | 1,222.7 | 1,080.7 | 1,392.0 |
|  | our loop | 1,901.4 | 1,345.3 | 1,222.7 | 1,080.7 | 1,392.0 |
| 0.01 | GridSearchCV | 1,901.5 | 1,345.3 | 1,222.7 | 1,080.7 | 1,392.0 |
|  | our loop | 1,901.5 | 1,345.3 | 1,222.7 | 1,080.7 | 1,392.0 |
| 0.1 | GridSearchCV | 1,901.6 | 1,345.2 | 1,222.6 | 1,080.7 | 1,392.0 |
|  | our loop | 1,901.6 | 1,345.2 | 1,222.6 | 1,080.7 | 1,392.0 |
| 1 | GridSearchCV | 1,902.9 | 1,344.5 | 1,221.9 | 1,080.6 | 1,392.3 |
|  | our loop | 1,902.9 | 1,344.5 | 1,221.9 | 1,080.6 | 1,392.3 |

The biggest difference is 0.0000 MW. Both pick **alpha = 0.001**. All four are almost equal, so the exact choice does not matter. By the 1% rule we use alpha = 0.01.

## 5. The average and the stack

Folds 2 to 5 only, on the same hours for everyone:

| Who | MAE (MW) | Against the best single model |
| --- | --- | --- |
| Official forecast | 498 | – |
| Ridge | 1,260 | +72.5% |
| Random Forest | 893 | +22.3% |
| LightGBM | 762 | +4.4% |
| XGBoost | 755 | +3.3% |
| CatBoost | 730 | best single model |
| Average of 3 | 731 | +0.1% |
| Stack | 763 | +4.5% |

**The stack's weights.** For fold k they are learned from the check days of earlier folds, without the gap day. A weight of 0 means the model is ignored.

| Weights for | Ridge | Random Forest | LightGBM | XGBoost | CatBoost |
| --- | --- | --- | --- | --- | --- |
| Fold 2 | 0.17 | 0.00 | 0.58 | 0.25 | 0.00 |
| Fold 3 | 0.07 | 0.00 | 0.40 | 0.39 | 0.14 |
| Fold 4 | 0.06 | 0.00 | 0.45 | 0.22 | 0.27 |
| Fold 5 | 0.05 | 0.00 | 0.46 | 0.18 | 0.31 |

**One real stacked forecast** (2025-10-20, hour 1): 0.05 × 15,444 + 0.46 × 13,711 + 0.18 × 13,631 + 0.31 × 13,815 ≈ **13,829 MW** (real: 14,015). The weights shown are rounded.

**Result:** neither is more than 2% better than CatBoost, so we use CatBoost alone.

## 6. Overfitting check

### Hourly models

| Model | Best settings | Training MAE | Fold MAE | Gap |
| --- | --- | --- | --- | --- |
| Ridge | alpha = 0.01 | 1,255 | 1,388 | 134 |
| Random Forest | min_samples_leaf = 1, max_features = 0.5 | 232 | 1,003 | 771 |
| LightGBM | num_leaves = 4, n_estimators = 3000, learning_rate = 0.06, min_child_samples = 15, colsample_bytree = 0.5, reg_lambda = 15 | 543 | 857 | 314 |
| XGBoost | max_depth = 5, n_estimators = 2000, learning_rate = 0.02, min_child_weight = 20, subsample = 0.8, colsample_bytree = 0.4, reg_lambda = 5 | 417 | 858 | 441 |
| CatBoost | depth = 4, iterations = 2000, learning_rate = 0.05, l2_leaf_reg = 3, rsm = 1.0 | 460 | 838 | 378 |

### Warning models

| Model | Best settings | Training PR-AUC | Fold PR-AUC | Gap |
| --- | --- | --- | --- | --- |
| Logistic Regression | C = 0.5 | 0.592 | 0.755 | 0.163 |
| Random Forest | min_samples_leaf = 5, max_features = 0.3 | 0.965 | 0.900 | 0.065 |
| SVM | C = 1000, gamma = 0.01 | 0.965 | 0.922 | 0.043 |

For the warnings, compare the two columns with care: about 10% of training days are high, but 15% of check days, and a higher share makes PR-AUC higher by itself. That may be why Logistic Regression looks better on the check days.

## 7. Every measure, step by step

### MAE (average error)

1. **What it shows:** how far off a forecast is in a typical hour, in MW.
2. **Tiny example:** real, July 16, 2025, hours 15–17, CatBoost: (182 + 33 + 397) / 3 = **204 MW**.
3. **Real data:** fold 3 has 1,752 check hours; CatBoost's MAE there is 785 MW. All 8,735 hours: **838 MW**.
4. **Full table or chart:** 7 forecasts x (5 folds + all) = 42 values (appendix A and the results table).
5. **Code:** `np.mean(np.abs(pred - real))`
6. **Tells us / hides:** the size of a normal miss. It hides whether we miss at the peak.

### Training MAE

1. **What it shows:** the same error, but on the days the model learned from.
2. **Tiny example:** made-up numbers: training errors of 300, 400 and 500 MW in three folds give (300 + 400 + 500) / 3 = 400 MW.
3. **Real data:** CatBoost, five folds: 398, 456, 464, 488, 493; average **460 MW**.
4. **Full table or chart:** 173 hourly combinations x 5 folds = 865 training errors, averaged to 173.
5. **Code:** `ts.groupby(["question", "model", "label"])["train_score"].mean()`
6. **Tells us / hides:** how much a model memorizes. It hides how good the model is on new days.

### RMSE

1. **What it shows:** like MAE, but big misses count much more.
2. **Tiny example:** same 3 errors: √((182² + 33² + 397²) / 3) = **253 MW**.
3. **Real data:** all 8,735 hours, CatBoost: **1,190 MW**, against 838 MW for MAE.
4. **Full table or chart:** 7 values, one per forecast.
5. **Code:** `np.sqrt(np.mean((pred - real) ** 2))`
6. **Tells us / hides:** RMSE well above MAE means some very big misses. It hides when they happen.

### MAPE

1. **What it shows:** the typical miss as a percent of real demand.
2. **Tiny example:** same 3 hours: 182 / 31,432 = 0.6%, 33 / 32,002 = 0.1%, 397 / 32,293 = 1.2%; average **0.6%**.
3. **Real data:** all 8,735 hours, CatBoost: **4.0%**.
4. **Full table or chart:** 7 values, one per forecast.
5. **Code:** `np.mean(np.abs(pred - real) / real) * 100`
6. **Tells us / hides:** easy to compare across seasons. It hides that 5% at the peak is more MW than 5% at night.

### Precision and recall

1. **What it shows:** precision: how many warnings were right. Recall: how many high days we caught.
2. **Tiny example:** made-up numbers: 3 warnings, 2 right, 4 high days: precision 2 / 3 = 67%, recall 2 / 4 = 50%.
3. **Real data:** SVM: 44 right and 6 wrong warnings, 54 high days. Precision 44 / 50 = **88%**, recall 44 / 54 = **81%**.
4. **Full table or chart:** 6 warnings x 2 = 12 values, and one confusion matrix each (below).
5. **Code:** `caught / (caught + false)` and `caught / high.sum()`
6. **Tells us / hides:** how useful the warnings are. It hides how close a day was to the cutoff.

### PR-AUC

1. **What it shows:** how well a score puts the high days at the top of the list, over every cutoff.
2. **Tiny example:** made-up numbers: scores 0.9 (high), 0.6 (not), 0.2 (high). Precision when each high day is reached: 1/1 and 2/3. Average: (1 + 0.67) / 2 = **0.83**.
3. **Real data:** SVM: sort 364 days by score. The first 16 are all really high, so precision is 100% for them. Then mistakes appear. The average over all 54 high days is **0.92**.
4. **Full table or chart:** 32 warning combinations, plus the best hourly model = 33 values.
5. **Code:** `average_precision_score(high, score)`
6. **Tells us / hides:** 0.15 is guessing, 1.00 is perfect. It hides which cutoff to use. The five folds are pooled, although each fold's model has its own scale, so the scores are not perfectly comparable between folds.

### The 80% rule

Real cutoffs for SVM around the chosen one (for each number of caught days, the cutoff that gives the fewest false alarms is the highest one):

| Cutoff | Caught | False alarms | Recall | Precision | Result |
| --- | --- | --- | --- | --- | --- |
| 1.098 | 42 | 6 | 77.8% | 87.5% | recall too low |
| 1.090 | 43 | 6 | 79.6% | 87.8% | recall too low |
| 0.970 | 44 | 6 | 81.5% | 88.0% | **chosen** |
| 0.691 | 45 | 8 | 83.3% | 84.9% | allowed |
| 0.577 | 46 | 8 | 85.2% | 85.2% | allowed |
| 0.498 | 47 | 8 | 87.0% | 85.5% | allowed |

All warnings have a precision above 50%, so the rule did not need to stop.

### Confusion matrices

| Warning | High, warned | High, missed | Not high, warned | Not high, no warning |
| --- | --- | --- | --- | --- |
| Official forecast above the limit | 53 | 1 | 6 | 304 |
| Logistic Regression | 48 | 6 | 29 | 281 |
| Random Forest | 44 | 10 | 6 | 304 |
| SVM | 44 | 10 | 6 | 304 |
| Best hourly model, above the limit | 46 | 8 | 6 | 304 |
| Best hourly model, cutoff moved | 46 | 8 | 3 | 307 |

## 8. The charts, step by step

### Error by model

![Error by model](charts/error_by_model.png)

1. **What it shows:** the average error per hour of each forecast.
2. **Tiny example:** made-up numbers: errors 100, 200, 300 give a bar at 200.
3. **Real data:** CatBoost's bar is the average of 8,735 errors = 838 MW.
4. **Full table or chart:** 7 forecasts = 7 bars.
5. **Code:** `ax.barh(t["who"], t["MAE"])`
6. **Tells us / hides:** our models sit between the baseline and the official forecast. It hides the seasons (appendix A).

### Training against fold error

![Training against fold error](charts/training_vs_fold.png)

1. **What it shows:** the error on seen days (gray) and new days (blue).
2. **Tiny example:** made-up numbers: 300 on seen days and 900 on new days is a gap of 600.
3. **Real data:** CatBoost: 460 against 838 MW, a gap of 378.
4. **Full table or chart:** 5 models x 2 = 10 bars.
5. **Code:** `ax.bar(xs, b["train_score"])` and `ax.bar(xs, b["fold_score"])`
6. **Tells us / hides:** how much each model memorizes. It hides that check seasons can be harder than the training average.

### Precision against recall

![Precision against recall](charts/precision_recall.png)

1. **What it shows:** the trade between catching more high days and giving more false alarms.
2. **Tiny example:** made-up numbers: one cutoff catches 4 of 5 high days with 1 false alarm, so its point is at recall 80%, precision 80%.
3. **Real data:** SVM's dot is at recall 81%, precision 88%.
4. **Full table or chart:** one point per possible cutoff (up to 364 per line), 4 lines, and one diamond for the official forecast.
5. **Code:** `precision_recall_curve(high, score)`
6. **Tells us / hides:** the official forecast is above all our lines. It hides that 54 high days are few, so the lines could move by luck.

### July 16, 2025, hour by hour

![July 16, 2025, hour by hour](charts/example_day.png)

1. **What it shows:** real demand and two forecasts for one day.
2. **Tiny example:** real, hour 17: ours 32,690, real 32,293, error 397 MW.
3. **Real data:** 24 hours: our average error is 670 MW, the official one 362 MW.
4. **Full table or chart:** 24 hours x 3 lines = 72 points.
5. **Code:** `ax.plot(e["hour"], e[col])`
6. **Tells us / hides:** how the forecasts follow one hot day. It is one day, not proof of a pattern.

## Appendix

### A. MAE by fold (MW)

| Who | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
| --- | --- | --- | --- | --- | --- |
| Baseline (same hour last week) | 4,544 | 1,838 | 2,526 | 2,202 | 2,742 |
| Official forecast | 743 | 417 | 567 | 428 | 582 |
| Ridge | 1,901 | 1,345 | 1,223 | 1,081 | 1,392 |
| Random Forest | 1,441 | 723 | 1,032 | 746 | 1,074 |
| LightGBM | 1,233 | 625 | 788 | 634 | 1,005 |
| XGBoost | 1,268 | 576 | 837 | 650 | 959 |
| CatBoost | 1,265 | 557 | 785 | 632 | 951 |

### B. High days caught, by fold

Fold 2 has no high days.

| Warning | Fold 1 (of 15) | Fold 3 (of 36) | Fold 4 (of 1) | Fold 5 (of 2) |
| --- | --- | --- | --- | --- |
| Official forecast above the limit | 14 | 36 | 1 | 2 |
| Logistic Regression | 10 | 36 | 1 | 1 |
| Random Forest | 8 | 35 | 1 | 0 |
| SVM | 11 | 31 | 1 | 1 |
| Best hourly model, above the limit | 13 | 31 | 0 | 2 |
| Best hourly model, cutoff moved | 13 | 31 | 0 | 2 |

### C. The 8 highest days of 2025: did we warn?

| Date | Real peak | SVM | Random Forest | Hourly model (plain limit) | Official |
| --- | --- | --- | --- | --- | --- |
| 2025-01-23 | 37,277 | yes | yes | yes | yes |
| 2025-12-15 | 36,437 | yes | **no** | yes | yes |
| 2025-06-24 | 35,269 | yes | yes | yes | yes |
| 2025-01-24 | 35,240 | yes | yes | yes | yes |
| 2025-01-22 | 35,143 | yes | **no** | yes | yes |
| 2025-01-21 | 34,972 | yes | **no** | yes | yes |
| 2025-06-25 | 34,718 | yes | yes | yes | yes |
| 2025-02-21 | 34,401 | yes | **no** | yes | yes |

### D. Days where SVM or the best hourly model (plain limit) was wrong

| Date | Real peak | Our highest hour | Limit | SVM | Hourly model |
| --- | --- | --- | --- | --- | --- |
| 2025-01-07 | 30,892 | 32,168 | 30,883 | missed | right |
| 2025-01-08 | 34,069 | 31,542 | 30,883 | missed | right |
| 2025-01-11 | 26,880 | 29,956 | 30,883 | false alarm | right |
| 2025-01-14 | 31,055 | 32,021 | 30,883 | missed | right |
| 2025-01-15 | 30,499 | 34,357 | 30,883 | false alarm | false alarm |
| 2025-01-16 | 34,385 | 32,941 | 30,883 | missed | right |
| 2025-01-20 | 30,609 | 34,918 | 30,883 | false alarm | false alarm |
| 2025-01-25 | 33,328 | 30,502 | 30,883 | right | missed |
| 2025-02-22 | 31,353 | 28,081 | 30,883 | right | missed |
| 2025-06-17 | 31,741 | 31,420 | 30,892 | missed | right |
| 2025-06-21 | 29,940 | 31,035 | 30,892 | right | false alarm |
| 2025-06-22 | 31,491 | 31,393 | 30,892 | missed | right |
| 2025-06-28 | 30,122 | 30,652 | 30,892 | false alarm | right |
| 2025-06-29 | 30,545 | 31,428 | 30,892 | false alarm | false alarm |
| 2025-07-01 | 32,242 | 30,785 | 30,892 | right | missed |
| 2025-07-03 | 31,096 | 30,792 | 30,892 | right | missed |
| 2025-07-10 | 29,878 | 31,237 | 30,892 | right | false alarm |
| 2025-07-12 | 30,958 | 30,868 | 30,892 | right | missed |
| 2025-07-13 | 30,973 | 29,902 | 30,892 | right | missed |
| 2025-07-22 | 31,462 | 30,506 | 30,892 | missed | missed |
| 2025-07-23 | 31,430 | 32,357 | 30,892 | missed | right |
| 2025-07-24 | 32,665 | 32,018 | 30,892 | missed | right |
| 2025-08-18 | 32,164 | 31,375 | 31,854 | right | missed |
| 2025-12-09 | 29,043 | 31,822 | 31,545 | right | false alarm |
| 2025-12-16 | 32,215 | 33,630 | 31,545 | missed | right |
| 2025-12-31 | 28,600 | 27,521 | 31,545 | false alarm | right |

### E. Every combination of the fine search, best first

#### Hourly models (MAE in MW, lower is better)

**Ridge** (4 combinations)

| Rank | Setting | Training MAE | Fold MAE |
| --- | --- | --- | --- |
| 1 | alpha = 0.001 | 1,255 | 1,388 |
| 2 | alpha = 0.01 | 1,255 | 1,388 |
| 3 | alpha = 0.1 | 1,255 | 1,388 |
| 4 | alpha = 1 | 1,254 | 1,388 |

**Random Forest** (9 combinations)

| Rank | Setting | Training MAE | Fold MAE |
| --- | --- | --- | --- |
| 1 | min_samples_leaf = 1, max_features = 0.5 | 232 | 1,003 |
| 2 | min_samples_leaf = 1, max_features = 0.4 | 232 | 1,005 |
| 3 | min_samples_leaf = 2, max_features = 0.5 | 308 | 1,007 |
| 4 | min_samples_leaf = 1, max_features = 0.6 | 232 | 1,009 |
| 5 | min_samples_leaf = 2, max_features = 0.4 | 319 | 1,011 |
| 6 | min_samples_leaf = 3, max_features = 0.6 | 377 | 1,014 |
| 7 | min_samples_leaf = 3, max_features = 0.5 | 387 | 1,015 |
| 8 | min_samples_leaf = 3, max_features = 0.4 | 400 | 1,015 |
| 9 | min_samples_leaf = 2, max_features = 0.6 | 301 | 1,017 |

**LightGBM** (50 combinations)

| Rank | Setting | Training MAE | Fold MAE |
| --- | --- | --- | --- |
| 1 | num_leaves = 4, n_estimators = 3000, learning_rate = 0.06, min_child_samples = 15, colsample_bytree = 0.5, reg_lambda = 15 | 543 | 857 |
| 2 | num_leaves = 10, n_estimators = 2500, learning_rate = 0.03, min_child_samples = 15, colsample_bytree = 0.5, reg_lambda = 10 | 438 | 860 |
| 3 | num_leaves = 10, n_estimators = 4000, learning_rate = 0.03, min_child_samples = 15, colsample_bytree = 0.5, reg_lambda = 5 | 351 | 862 |
| 4 | num_leaves = 4, n_estimators = 4000, learning_rate = 0.04, min_child_samples = 15, colsample_bytree = 0.6, reg_lambda = 20 | 559 | 863 |
| 5 | num_leaves = 10, n_estimators = 4000, learning_rate = 0.04, min_child_samples = 15, colsample_bytree = 0.6, reg_lambda = 30 | 342 | 865 |
| 6 | num_leaves = 9, n_estimators = 2000, learning_rate = 0.04, min_child_samples = 15, colsample_bytree = 0.5, reg_lambda = 5 | 441 | 865 |
| 7 | num_leaves = 9, n_estimators = 1500, learning_rate = 0.06, min_child_samples = 15, colsample_bytree = 0.5, reg_lambda = 10 | 433 | 865 |
| 8 | num_leaves = 4, n_estimators = 4000, learning_rate = 0.04, min_child_samples = 30, colsample_bytree = 0.6, reg_lambda = 30 | 569 | 868 |
| 9 | num_leaves = 10, n_estimators = 1500, learning_rate = 0.06, min_child_samples = 20, colsample_bytree = 0.5, reg_lambda = 20 | 426 | 868 |
| 10 | num_leaves = 8, n_estimators = 2500, learning_rate = 0.07, min_child_samples = 20, colsample_bytree = 0.6, reg_lambda = 15 | 357 | 868 |
| 11 | num_leaves = 7, n_estimators = 2000, learning_rate = 0.05, min_child_samples = 20, colsample_bytree = 0.6, reg_lambda = 10 | 468 | 868 |
| 12 | num_leaves = 5, n_estimators = 4000, learning_rate = 0.05, min_child_samples = 20, colsample_bytree = 0.7, reg_lambda = 20 | 458 | 869 |
| 13 | num_leaves = 10, n_estimators = 1500, learning_rate = 0.03, min_child_samples = 15, colsample_bytree = 0.6, reg_lambda = 20 | 532 | 870 |
| 14 | num_leaves = 5, n_estimators = 1500, learning_rate = 0.05, min_child_samples = 15, colsample_bytree = 0.6, reg_lambda = 10 | 597 | 871 |
| 15 | num_leaves = 9, n_estimators = 4000, learning_rate = 0.03, min_child_samples = 25, colsample_bytree = 0.7, reg_lambda = 15 | 390 | 871 |
| 16 | num_leaves = 9, n_estimators = 2000, learning_rate = 0.06, min_child_samples = 25, colsample_bytree = 0.5, reg_lambda = 10 | 392 | 872 |
| 17 | num_leaves = 12, n_estimators = 1500, learning_rate = 0.06, min_child_samples = 30, colsample_bytree = 0.5, reg_lambda = 20 | 393 | 872 |
| 18 | num_leaves = 12, n_estimators = 4000, learning_rate = 0.04, min_child_samples = 15, colsample_bytree = 0.5, reg_lambda = 10 | 279 | 873 |
| 19 | num_leaves = 12, n_estimators = 3000, learning_rate = 0.05, min_child_samples = 10, colsample_bytree = 0.7, reg_lambda = 30 | 312 | 874 |
| 20 | num_leaves = 7, n_estimators = 1500, learning_rate = 0.04, min_child_samples = 10, colsample_bytree = 0.6, reg_lambda = 10 | 550 | 875 |
| 21 | num_leaves = 5, n_estimators = 4000, learning_rate = 0.07, min_child_samples = 25, colsample_bytree = 0.7, reg_lambda = 30 | 422 | 876 |
| 22 | num_leaves = 4, n_estimators = 2500, learning_rate = 0.04, min_child_samples = 15, colsample_bytree = 0.6, reg_lambda = 30 | 632 | 876 |
| 23 | num_leaves = 12, n_estimators = 4000, learning_rate = 0.03, min_child_samples = 25, colsample_bytree = 0.7, reg_lambda = 5 | 309 | 876 |
| 24 | num_leaves = 6, n_estimators = 2000, learning_rate = 0.04, min_child_samples = 30, colsample_bytree = 0.7, reg_lambda = 5 | 535 | 877 |
| 25 | num_leaves = 8, n_estimators = 1500, learning_rate = 0.07, min_child_samples = 20, colsample_bytree = 0.6, reg_lambda = 20 | 446 | 877 |
| 26 | num_leaves = 10, n_estimators = 2500, learning_rate = 0.05, min_child_samples = 30, colsample_bytree = 0.7, reg_lambda = 15 | 365 | 877 |
| 27 | num_leaves = 12, n_estimators = 3000, learning_rate = 0.03, min_child_samples = 20, colsample_bytree = 0.6, reg_lambda = 5 | 355 | 877 |
| 28 | num_leaves = 8, n_estimators = 1500, learning_rate = 0.04, min_child_samples = 20, colsample_bytree = 0.5, reg_lambda = 5 | 519 | 878 |
| 29 | num_leaves = 8, n_estimators = 3000, learning_rate = 0.06, min_child_samples = 30, colsample_bytree = 0.7, reg_lambda = 15 | 356 | 878 |
| 30 | num_leaves = 10, n_estimators = 4000, learning_rate = 0.06, min_child_samples = 25, colsample_bytree = 0.5, reg_lambda = 15 | 271 | 878 |
| 31 | num_leaves = 10, n_estimators = 1500, learning_rate = 0.06, min_child_samples = 20, colsample_bytree = 0.7, reg_lambda = 10 | 403 | 880 |
| 32 | num_leaves = 9, n_estimators = 1500, learning_rate = 0.03, min_child_samples = 25, colsample_bytree = 0.6, reg_lambda = 15 | 548 | 881 |
| 33 | num_leaves = 6, n_estimators = 2000, learning_rate = 0.03, min_child_samples = 15, colsample_bytree = 0.6, reg_lambda = 20 | 597 | 883 |
| 34 | num_leaves = 6, n_estimators = 2000, learning_rate = 0.03, min_child_samples = 10, colsample_bytree = 0.5, reg_lambda = 10 | 594 | 884 |
| 35 | num_leaves = 12, n_estimators = 2500, learning_rate = 0.07, min_child_samples = 10, colsample_bytree = 0.7, reg_lambda = 20 | 274 | 885 |
| 36 | num_leaves = 8, n_estimators = 1500, learning_rate = 0.04, min_child_samples = 10, colsample_bytree = 0.7, reg_lambda = 20 | 532 | 886 |
| 37 | num_leaves = 8, n_estimators = 3000, learning_rate = 0.07, min_child_samples = 20, colsample_bytree = 0.6, reg_lambda = 10 | 319 | 887 |
| 38 | num_leaves = 9, n_estimators = 4000, learning_rate = 0.03, min_child_samples = 10, colsample_bytree = 0.4, reg_lambda = 30 | 453 | 895 |
| 39 | num_leaves = 7, n_estimators = 2500, learning_rate = 0.04, min_child_samples = 30, colsample_bytree = 0.4, reg_lambda = 30 | 538 | 903 |
| 40 | num_leaves = 5, n_estimators = 4000, learning_rate = 0.03, min_child_samples = 25, colsample_bytree = 0.4, reg_lambda = 30 | 594 | 912 |
| 41 | num_leaves = 9, n_estimators = 3000, learning_rate = 0.05, min_child_samples = 25, colsample_bytree = 0.4, reg_lambda = 15 | 408 | 913 |
| 42 | num_leaves = 9, n_estimators = 2000, learning_rate = 0.04, min_child_samples = 15, colsample_bytree = 0.4, reg_lambda = 15 | 500 | 915 |
| 43 | num_leaves = 10, n_estimators = 1500, learning_rate = 0.05, min_child_samples = 20, colsample_bytree = 0.4, reg_lambda = 20 | 498 | 916 |
| 44 | num_leaves = 12, n_estimators = 3000, learning_rate = 0.06, min_child_samples = 20, colsample_bytree = 0.4, reg_lambda = 10 | 311 | 920 |
| 45 | num_leaves = 9, n_estimators = 1500, learning_rate = 0.07, min_child_samples = 20, colsample_bytree = 0.4, reg_lambda = 10 | 454 | 922 |
| 46 | num_leaves = 8, n_estimators = 2000, learning_rate = 0.03, min_child_samples = 30, colsample_bytree = 0.4, reg_lambda = 5 | 562 | 924 |
| 47 | num_leaves = 6, n_estimators = 2500, learning_rate = 0.06, min_child_samples = 30, colsample_bytree = 0.4, reg_lambda = 5 | 491 | 931 |
| 48 | num_leaves = 5, n_estimators = 2500, learning_rate = 0.04, min_child_samples = 25, colsample_bytree = 0.4, reg_lambda = 5 | 598 | 933 |
| 49 | num_leaves = 6, n_estimators = 1500, learning_rate = 0.05, min_child_samples = 25, colsample_bytree = 0.4, reg_lambda = 15 | 603 | 941 |
| 50 | num_leaves = 5, n_estimators = 1500, learning_rate = 0.06, min_child_samples = 10, colsample_bytree = 0.4, reg_lambda = 5 | 620 | 962 |

**XGBoost** (50 combinations)

| Rank | Setting | Training MAE | Fold MAE |
| --- | --- | --- | --- |
| 1 | max_depth = 5, n_estimators = 2000, learning_rate = 0.02, min_child_weight = 20, subsample = 0.8, colsample_bytree = 0.4, reg_lambda = 5 | 417 | 858 |
| 2 | max_depth = 7, n_estimators = 1000, learning_rate = 0.03, min_child_weight = 15, subsample = 0.5, colsample_bytree = 0.5, reg_lambda = 15 | 353 | 859 |
| 3 | max_depth = 6, n_estimators = 1000, learning_rate = 0.03, min_child_weight = 10, subsample = 0.7, colsample_bytree = 0.5, reg_lambda = 15 | 378 | 859 |
| 4 | max_depth = 6, n_estimators = 2000, learning_rate = 0.03, min_child_weight = 20, subsample = 0.8, colsample_bytree = 0.5, reg_lambda = 30 | 310 | 861 |
| 5 | max_depth = 5, n_estimators = 1500, learning_rate = 0.025, min_child_weight = 10, subsample = 0.8, colsample_bytree = 0.6, reg_lambda = 5 | 383 | 862 |
| 6 | max_depth = 5, n_estimators = 2000, learning_rate = 0.025, min_child_weight = 10, subsample = 0.7, colsample_bytree = 0.5, reg_lambda = 5 | 349 | 863 |
| 7 | max_depth = 5, n_estimators = 1500, learning_rate = 0.03, min_child_weight = 30, subsample = 0.7, colsample_bytree = 0.6, reg_lambda = 30 | 438 | 863 |
| 8 | max_depth = 6, n_estimators = 2000, learning_rate = 0.015, min_child_weight = 20, subsample = 0.8, colsample_bytree = 0.4, reg_lambda = 10 | 393 | 864 |
| 9 | max_depth = 7, n_estimators = 1250, learning_rate = 0.025, min_child_weight = 15, subsample = 0.8, colsample_bytree = 0.5, reg_lambda = 20 | 317 | 865 |
| 10 | max_depth = 6, n_estimators = 2000, learning_rate = 0.01, min_child_weight = 20, subsample = 0.7, colsample_bytree = 0.6, reg_lambda = 5 | 422 | 866 |
| 11 | max_depth = 6, n_estimators = 2000, learning_rate = 0.02, min_child_weight = 20, subsample = 0.8, colsample_bytree = 0.7, reg_lambda = 15 | 329 | 867 |
| 12 | max_depth = 7, n_estimators = 700, learning_rate = 0.03, min_child_weight = 15, subsample = 0.8, colsample_bytree = 0.6, reg_lambda = 15 | 361 | 867 |
| 13 | max_depth = 7, n_estimators = 850, learning_rate = 0.03, min_child_weight = 10, subsample = 0.6, colsample_bytree = 0.4, reg_lambda = 20 | 384 | 868 |
| 14 | max_depth = 6, n_estimators = 1000, learning_rate = 0.02, min_child_weight = 20, subsample = 0.7, colsample_bytree = 0.6, reg_lambda = 10 | 442 | 869 |
| 15 | max_depth = 7, n_estimators = 1250, learning_rate = 0.025, min_child_weight = 30, subsample = 0.8, colsample_bytree = 0.5, reg_lambda = 5 | 321 | 871 |
| 16 | max_depth = 6, n_estimators = 1500, learning_rate = 0.015, min_child_weight = 15, subsample = 0.5, colsample_bytree = 0.4, reg_lambda = 20 | 486 | 872 |
| 17 | max_depth = 5, n_estimators = 1500, learning_rate = 0.015, min_child_weight = 15, subsample = 0.5, colsample_bytree = 0.5, reg_lambda = 30 | 554 | 874 |
| 18 | max_depth = 6, n_estimators = 850, learning_rate = 0.025, min_child_weight = 20, subsample = 0.6, colsample_bytree = 0.4, reg_lambda = 10 | 469 | 874 |
| 19 | max_depth = 5, n_estimators = 1000, learning_rate = 0.02, min_child_weight = 15, subsample = 0.6, colsample_bytree = 0.6, reg_lambda = 30 | 558 | 874 |
| 20 | max_depth = 5, n_estimators = 850, learning_rate = 0.025, min_child_weight = 15, subsample = 0.6, colsample_bytree = 0.5, reg_lambda = 5 | 505 | 875 |
| 21 | max_depth = 5, n_estimators = 2000, learning_rate = 0.015, min_child_weight = 40, subsample = 0.7, colsample_bytree = 0.5, reg_lambda = 20 | 502 | 875 |
| 22 | max_depth = 5, n_estimators = 1000, learning_rate = 0.025, min_child_weight = 40, subsample = 0.8, colsample_bytree = 0.6, reg_lambda = 30 | 532 | 876 |
| 23 | max_depth = 5, n_estimators = 1500, learning_rate = 0.015, min_child_weight = 10, subsample = 0.8, colsample_bytree = 0.4, reg_lambda = 30 | 540 | 877 |
| 24 | max_depth = 7, n_estimators = 700, learning_rate = 0.03, min_child_weight = 30, subsample = 0.6, colsample_bytree = 0.7, reg_lambda = 20 | 429 | 879 |
| 25 | max_depth = 7, n_estimators = 850, learning_rate = 0.03, min_child_weight = 30, subsample = 0.5, colsample_bytree = 0.4, reg_lambda = 20 | 449 | 881 |
| 26 | max_depth = 5, n_estimators = 1000, learning_rate = 0.02, min_child_weight = 20, subsample = 0.7, colsample_bytree = 0.4, reg_lambda = 15 | 550 | 882 |
| 27 | max_depth = 7, n_estimators = 1500, learning_rate = 0.01, min_child_weight = 40, subsample = 0.6, colsample_bytree = 0.6, reg_lambda = 15 | 492 | 883 |
| 28 | max_depth = 7, n_estimators = 1000, learning_rate = 0.03, min_child_weight = 40, subsample = 0.5, colsample_bytree = 0.7, reg_lambda = 5 | 392 | 885 |
| 29 | max_depth = 5, n_estimators = 850, learning_rate = 0.02, min_child_weight = 15, subsample = 0.5, colsample_bytree = 0.7, reg_lambda = 5 | 539 | 885 |
| 30 | max_depth = 6, n_estimators = 850, learning_rate = 0.025, min_child_weight = 30, subsample = 0.5, colsample_bytree = 0.4, reg_lambda = 30 | 538 | 885 |
| 31 | max_depth = 7, n_estimators = 1250, learning_rate = 0.01, min_child_weight = 30, subsample = 0.8, colsample_bytree = 0.5, reg_lambda = 10 | 471 | 889 |
| 32 | max_depth = 7, n_estimators = 850, learning_rate = 0.02, min_child_weight = 40, subsample = 0.8, colsample_bytree = 0.4, reg_lambda = 15 | 470 | 891 |
| 33 | max_depth = 5, n_estimators = 700, learning_rate = 0.025, min_child_weight = 40, subsample = 0.6, colsample_bytree = 0.6, reg_lambda = 30 | 602 | 893 |
| 34 | max_depth = 7, n_estimators = 1250, learning_rate = 0.015, min_child_weight = 40, subsample = 0.5, colsample_bytree = 0.4, reg_lambda = 30 | 527 | 898 |
| 35 | max_depth = 5, n_estimators = 700, learning_rate = 0.02, min_child_weight = 30, subsample = 0.7, colsample_bytree = 0.6, reg_lambda = 5 | 580 | 900 |
| 36 | max_depth = 7, n_estimators = 1250, learning_rate = 0.01, min_child_weight = 10, subsample = 0.8, colsample_bytree = 0.4, reg_lambda = 10 | 451 | 908 |
| 37 | max_depth = 6, n_estimators = 1250, learning_rate = 0.01, min_child_weight = 30, subsample = 0.6, colsample_bytree = 0.4, reg_lambda = 5 | 554 | 913 |
| 38 | max_depth = 6, n_estimators = 850, learning_rate = 0.015, min_child_weight = 10, subsample = 0.6, colsample_bytree = 0.4, reg_lambda = 20 | 566 | 915 |
| 39 | max_depth = 6, n_estimators = 700, learning_rate = 0.015, min_child_weight = 20, subsample = 0.6, colsample_bytree = 0.5, reg_lambda = 20 | 598 | 916 |
| 40 | max_depth = 5, n_estimators = 1250, learning_rate = 0.01, min_child_weight = 30, subsample = 0.8, colsample_bytree = 0.6, reg_lambda = 15 | 616 | 917 |
| 41 | max_depth = 5, n_estimators = 1250, learning_rate = 0.01, min_child_weight = 15, subsample = 0.6, colsample_bytree = 0.4, reg_lambda = 15 | 633 | 930 |
| 42 | max_depth = 6, n_estimators = 1000, learning_rate = 0.01, min_child_weight = 15, subsample = 0.6, colsample_bytree = 0.4, reg_lambda = 15 | 610 | 941 |
| 43 | max_depth = 5, n_estimators = 700, learning_rate = 0.015, min_child_weight = 40, subsample = 0.5, colsample_bytree = 0.5, reg_lambda = 10 | 671 | 944 |
| 44 | max_depth = 7, n_estimators = 700, learning_rate = 0.01, min_child_weight = 40, subsample = 0.6, colsample_bytree = 0.7, reg_lambda = 20 | 641 | 951 |
| 45 | max_depth = 6, n_estimators = 850, learning_rate = 0.01, min_child_weight = 40, subsample = 0.7, colsample_bytree = 0.6, reg_lambda = 30 | 662 | 953 |
| 46 | max_depth = 6, n_estimators = 850, learning_rate = 0.01, min_child_weight = 20, subsample = 0.5, colsample_bytree = 0.4, reg_lambda = 5 | 628 | 953 |
| 47 | max_depth = 7, n_estimators = 850, learning_rate = 0.01, min_child_weight = 30, subsample = 0.6, colsample_bytree = 0.4, reg_lambda = 10 | 596 | 954 |
| 48 | max_depth = 7, n_estimators = 700, learning_rate = 0.01, min_child_weight = 20, subsample = 0.6, colsample_bytree = 0.6, reg_lambda = 30 | 644 | 958 |
| 49 | max_depth = 7, n_estimators = 700, learning_rate = 0.01, min_child_weight = 40, subsample = 0.6, colsample_bytree = 0.4, reg_lambda = 10 | 656 | 990 |
| 50 | max_depth = 5, n_estimators = 700, learning_rate = 0.01, min_child_weight = 40, subsample = 0.5, colsample_bytree = 0.7, reg_lambda = 5 | 731 | 993 |

**CatBoost** (60 combinations)

| Rank | Setting | Training MAE | Fold MAE |
| --- | --- | --- | --- |
| 1 | depth = 4, iterations = 2000, learning_rate = 0.05, l2_leaf_reg = 3, rsm = 1.0 | 460 | 838 |
| 2 | depth = 4, iterations = 2000, learning_rate = 0.04, l2_leaf_reg = 7, rsm = 0.9 | 508 | 840 |
| 3 | depth = 5, iterations = 2500, learning_rate = 0.03, l2_leaf_reg = 7, rsm = 0.8 | 440 | 841 |
| 4 | depth = 4, iterations = 4000, learning_rate = 0.03, l2_leaf_reg = 4, rsm = 1.0 | 433 | 841 |
| 5 | depth = 4, iterations = 2500, learning_rate = 0.04, l2_leaf_reg = 1, rsm = 0.6 | 458 | 842 |
| 6 | depth = 4, iterations = 2500, learning_rate = 0.05, l2_leaf_reg = 7, rsm = 0.6 | 443 | 842 |
| 7 | depth = 4, iterations = 2000, learning_rate = 0.07, l2_leaf_reg = 1, rsm = 0.9 | 401 | 844 |
| 8 | depth = 5, iterations = 1500, learning_rate = 0.06, l2_leaf_reg = 2, rsm = 0.7 | 393 | 845 |
| 9 | depth = 4, iterations = 4000, learning_rate = 0.04, l2_leaf_reg = 2, rsm = 0.8 | 384 | 845 |
| 10 | depth = 4, iterations = 2000, learning_rate = 0.06, l2_leaf_reg = 1, rsm = 0.7 | 429 | 846 |
| 11 | depth = 5, iterations = 4000, learning_rate = 0.03, l2_leaf_reg = 2, rsm = 0.7 | 342 | 846 |
| 12 | depth = 4, iterations = 1500, learning_rate = 0.04, l2_leaf_reg = 5, rsm = 0.8 | 552 | 846 |
| 13 | depth = 5, iterations = 2000, learning_rate = 0.06, l2_leaf_reg = 3, rsm = 0.7 | 351 | 846 |
| 14 | depth = 4, iterations = 1500, learning_rate = 0.06, l2_leaf_reg = 4, rsm = 0.7 | 487 | 846 |
| 15 | depth = 5, iterations = 3000, learning_rate = 0.04, l2_leaf_reg = 4, rsm = 1.0 | 349 | 846 |
| 16 | depth = 3, iterations = 4000, learning_rate = 0.03, l2_leaf_reg = 5, rsm = 0.6 | 543 | 846 |
| 17 | depth = 5, iterations = 2000, learning_rate = 0.06, l2_leaf_reg = 2, rsm = 0.6 | 349 | 847 |
| 18 | depth = 5, iterations = 2500, learning_rate = 0.05, l2_leaf_reg = 7, rsm = 0.7 | 359 | 847 |
| 19 | depth = 4, iterations = 3000, learning_rate = 0.05, l2_leaf_reg = 4, rsm = 0.6 | 407 | 848 |
| 20 | depth = 5, iterations = 2000, learning_rate = 0.04, l2_leaf_reg = 1, rsm = 1.0 | 401 | 848 |
| 21 | depth = 5, iterations = 3000, learning_rate = 0.05, l2_leaf_reg = 5, rsm = 0.6 | 327 | 848 |
| 22 | depth = 4, iterations = 2000, learning_rate = 0.06, l2_leaf_reg = 2, rsm = 0.6 | 435 | 849 |
| 23 | depth = 3, iterations = 3000, learning_rate = 0.04, l2_leaf_reg = 2, rsm = 0.8 | 533 | 849 |
| 24 | depth = 5, iterations = 1500, learning_rate = 0.07, l2_leaf_reg = 4, rsm = 0.7 | 380 | 849 |
| 25 | depth = 4, iterations = 3000, learning_rate = 0.06, l2_leaf_reg = 7, rsm = 1.0 | 382 | 849 |
| 26 | depth = 5, iterations = 2000, learning_rate = 0.03, l2_leaf_reg = 5, rsm = 0.8 | 472 | 849 |
| 27 | depth = 3, iterations = 4000, learning_rate = 0.04, l2_leaf_reg = 5, rsm = 0.8 | 500 | 850 |
| 28 | depth = 5, iterations = 1500, learning_rate = 0.05, l2_leaf_reg = 3, rsm = 0.9 | 428 | 850 |
| 29 | depth = 3, iterations = 2500, learning_rate = 0.04, l2_leaf_reg = 2, rsm = 0.8 | 560 | 850 |
| 30 | depth = 4, iterations = 3000, learning_rate = 0.06, l2_leaf_reg = 3, rsm = 0.7 | 375 | 850 |
| 31 | depth = 5, iterations = 3000, learning_rate = 0.04, l2_leaf_reg = 2, rsm = 0.6 | 348 | 850 |
| 32 | depth = 3, iterations = 3000, learning_rate = 0.04, l2_leaf_reg = 7, rsm = 0.7 | 544 | 850 |
| 33 | depth = 3, iterations = 2500, learning_rate = 0.07, l2_leaf_reg = 7, rsm = 0.6 | 497 | 851 |
| 34 | depth = 3, iterations = 2000, learning_rate = 0.07, l2_leaf_reg = 4, rsm = 0.8 | 517 | 852 |
| 35 | depth = 4, iterations = 3000, learning_rate = 0.07, l2_leaf_reg = 4, rsm = 1.0 | 349 | 852 |
| 36 | depth = 5, iterations = 4000, learning_rate = 0.03, l2_leaf_reg = 2, rsm = 1.0 | 337 | 853 |
| 37 | depth = 3, iterations = 4000, learning_rate = 0.06, l2_leaf_reg = 4, rsm = 1.0 | 438 | 853 |
| 38 | depth = 3, iterations = 2500, learning_rate = 0.04, l2_leaf_reg = 1, rsm = 0.8 | 558 | 853 |
| 39 | depth = 5, iterations = 2500, learning_rate = 0.07, l2_leaf_reg = 5, rsm = 1.0 | 297 | 854 |
| 40 | depth = 5, iterations = 2000, learning_rate = 0.06, l2_leaf_reg = 1, rsm = 0.9 | 336 | 854 |
| 41 | depth = 5, iterations = 3000, learning_rate = 0.05, l2_leaf_reg = 3, rsm = 0.8 | 313 | 854 |
| 42 | depth = 3, iterations = 4000, learning_rate = 0.05, l2_leaf_reg = 4, rsm = 0.7 | 468 | 854 |
| 43 | depth = 3, iterations = 2500, learning_rate = 0.07, l2_leaf_reg = 1, rsm = 0.7 | 479 | 854 |
| 44 | depth = 5, iterations = 4000, learning_rate = 0.06, l2_leaf_reg = 3, rsm = 0.7 | 245 | 854 |
| 45 | depth = 3, iterations = 3000, learning_rate = 0.03, l2_leaf_reg = 4, rsm = 0.9 | 579 | 855 |
| 46 | depth = 4, iterations = 4000, learning_rate = 0.06, l2_leaf_reg = 5, rsm = 1.0 | 333 | 855 |
| 47 | depth = 4, iterations = 4000, learning_rate = 0.06, l2_leaf_reg = 4, rsm = 0.7 | 335 | 856 |
| 48 | depth = 3, iterations = 1500, learning_rate = 0.07, l2_leaf_reg = 4, rsm = 0.7 | 560 | 856 |
| 49 | depth = 5, iterations = 1500, learning_rate = 0.06, l2_leaf_reg = 4, rsm = 0.8 | 401 | 856 |
| 50 | depth = 5, iterations = 2500, learning_rate = 0.05, l2_leaf_reg = 7, rsm = 0.9 | 357 | 857 |
| 51 | depth = 3, iterations = 2500, learning_rate = 0.07, l2_leaf_reg = 1, rsm = 1.0 | 475 | 857 |
| 52 | depth = 4, iterations = 4000, learning_rate = 0.07, l2_leaf_reg = 5, rsm = 0.7 | 318 | 859 |
| 53 | depth = 5, iterations = 3000, learning_rate = 0.07, l2_leaf_reg = 7, rsm = 1.0 | 278 | 859 |
| 54 | depth = 5, iterations = 3000, learning_rate = 0.07, l2_leaf_reg = 4, rsm = 0.6 | 274 | 861 |
| 55 | depth = 3, iterations = 4000, learning_rate = 0.07, l2_leaf_reg = 1, rsm = 0.7 | 412 | 861 |
| 56 | depth = 3, iterations = 2500, learning_rate = 0.03, l2_leaf_reg = 1, rsm = 0.9 | 600 | 862 |
| 57 | depth = 5, iterations = 2500, learning_rate = 0.07, l2_leaf_reg = 2, rsm = 0.6 | 290 | 863 |
| 58 | depth = 5, iterations = 3000, learning_rate = 0.07, l2_leaf_reg = 3, rsm = 0.9 | 263 | 864 |
| 59 | depth = 3, iterations = 1500, learning_rate = 0.04, l2_leaf_reg = 7, rsm = 1.0 | 643 | 873 |
| 60 | depth = 3, iterations = 1500, learning_rate = 0.03, l2_leaf_reg = 5, rsm = 0.6 | 692 | 889 |

#### Warning models (PR-AUC, higher is better)

**Logistic Regression** (5 combinations)

| Rank | Setting | Training PR-AUC | Fold PR-AUC |
| --- | --- | --- | --- |
| 1 | C = 0.5 | 0.592 | 0.755 |
| 2 | C = 0.3 | 0.576 | 0.753 |
| 3 | C = 1 | 0.617 | 0.747 |
| 4 | C = 2 | 0.642 | 0.717 |
| 5 | C = 3 | 0.656 | 0.701 |

**Random Forest** (15 combinations)

| Rank | Setting | Training PR-AUC | Fold PR-AUC |
| --- | --- | --- | --- |
| 1 | min_samples_leaf = 7, max_features = 0.4 | 0.950 | 0.903 |
| 2 | min_samples_leaf = 6, max_features = 0.3 | 0.957 | 0.902 |
| 3 | min_samples_leaf = 6, max_features = 0.4 | 0.957 | 0.901 |
| 4 | min_samples_leaf = 5, max_features = 0.3 | 0.965 | 0.900 |
| 5 | min_samples_leaf = 5, max_features = 0.4 | 0.967 | 0.897 |
| 6 | min_samples_leaf = 7, max_features = 0.3 | 0.950 | 0.897 |
| 7 | min_samples_leaf = 4, max_features = 0.3 | 0.976 | 0.897 |
| 8 | min_samples_leaf = 4, max_features = 0.2 | 0.966 | 0.892 |
| 9 | min_samples_leaf = 3, max_features = 0.2 | 0.982 | 0.890 |
| 10 | min_samples_leaf = 5, max_features = 0.2 | 0.955 | 0.889 |
| 11 | min_samples_leaf = 4, max_features = 0.4 | 0.978 | 0.887 |
| 12 | min_samples_leaf = 3, max_features = 0.3 | 0.989 | 0.886 |
| 13 | min_samples_leaf = 6, max_features = 0.2 | 0.941 | 0.886 |
| 14 | min_samples_leaf = 3, max_features = 0.4 | 0.990 | 0.880 |
| 15 | min_samples_leaf = 7, max_features = 0.2 | 0.928 | 0.874 |

**SVM** (12 combinations)

| Rank | Setting | Training PR-AUC | Fold PR-AUC |
| --- | --- | --- | --- |
| 1 | C = 1000, gamma = 0.005 | 0.957 | 0.927 |
| 2 | C = 3000, gamma = 0.005 | 0.965 | 0.926 |
| 3 | C = 1000, gamma = 0.01 | 0.965 | 0.922 |
| 4 | C = 3000, gamma = 0.003 | 0.959 | 0.921 |
| 5 | C = 3000, gamma = 0.01 | 0.973 | 0.920 |
| 6 | C = 300, gamma = 0.02 | 0.965 | 0.918 |
| 7 | C = 300, gamma = 0.01 | 0.956 | 0.917 |
| 8 | C = 1000, gamma = 0.02 | 0.973 | 0.913 |
| 9 | C = 1000, gamma = 0.003 | 0.939 | 0.901 |
| 10 | C = 300, gamma = 0.005 | 0.931 | 0.901 |
| 11 | C = 3000, gamma = 0.02 | 0.987 | 0.891 |
| 12 | C = 300, gamma = 0.003 | 0.913 | 0.883 |
