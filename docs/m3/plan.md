# Milestone 3 plan: train and compare the models

## What and why

We train our first real models on the five folds from milestone 2, try a few settings for each, and pick one model per question:

1. **How much power each hour?** Ridge, Random Forest, LightGBM, XGBoost.
2. **Will tomorrow be a high-demand day?** Logistic Regression, Random Forest, SVM, and a warning made from our best hourly model.

Round 2, near the end of this file, adds CatBoost, an average and a stack.

Nothing in 2026 is used. That test happens once, in milestone 4.

## The six models

- **Ridge:** it gives each input a weight and adds everything up, while keeping the weights small so that no single input takes over. It is like estimating a taxi fare: a start price, plus so much per mile, plus a bit extra at night.
- **Random Forest:** it builds hundreds of decision trees, each on a slightly different sample of the data, and averages their answers. It is like asking 300 people to guess the price of a house, each having seen different houses, and taking the average guess.
- **LightGBM:** it also builds many trees, but one after another, and each new tree corrects the mistakes that are left. It is like adjusting a recipe: taste, add a little salt, taste again, and fix what is still wrong.
- **XGBoost:** it also adds trees one after another to fix the mistakes that are left, like a student who redoes only the exercises they got wrong. It differs from LightGBM in how a tree grows: XGBoost grows level by level up to a fixed depth, while LightGBM always splits the branch that helps most.
- **Logistic Regression:** it adds up weighted clues like Ridge, but turns the total into a score between 0 and 1 for "yes". It is like judging if it will rain: dark clouds add to the chance, a dry wind lowers it.
- **SVM:** it draws the border between "high" and "not high" days that leaves the widest empty space on both sides, and the border may be curved. It is like drawing a line on a playground between two teams, as far as possible from the nearest players of each.

## The settings we will try

Only a few, to keep it simple. Every combination is trained on all five folds.

| Model | Setting | Values | What it does |
| --- | --- | --- | --- |
| Ridge | `alpha` | 1, 10, 100 | How strongly the weights are kept small. Higher = simpler model |
| Random Forest (hourly) | `min_samples_leaf` | 2, 5, 20 | The fewest hours a final branch may hold. Higher = less memorizing |
| | `max_features` | 0.5, 1.0 | The share of inputs each split may look at. Lower = trees differ more |
| LightGBM | `num_leaves` | 15, 31 | How detailed each tree is. Higher = more detail |
| | `n_estimators` | 200, 500 | How many correcting trees. Too many = it learns noise |
| XGBoost | `max_depth` | 4, 6 | How many questions deep each tree may go. Higher = more detail |
| | `n_estimators` | 200, 500 | How many correcting trees |
| Logistic Regression | `C` | 0.1, 1, 10 | How freely the weights may grow. Lower = simpler model |
| Random Forest (daily) | `min_samples_leaf` | 2, 5, 10 | The fewest days a final branch may hold |
| SVM | `C` | 0.1, 1, 10 | How hard it tries to get every training day right. Lower = smoother border |

**Kept fixed:** 300 trees in each Random Forest, learning rate 0.05 for LightGBM and XGBoost, the RBF kernel (curved border) for SVM, one random seed (42).

- **Ridge, Logistic Regression and SVM** get one yes/no column per hour, weekday and month, and scaled number inputs. Scaling is learned from each fold's training part only.
- **Class weights:** high-demand days are rare, so all three warning models count a mistake on a high day more heavily.
- **SVM gives a score, not a probability:** how far a day is from the border, and on which side. We use that score for PR-AUC and the 80% rule.
- **LightGBM and XGBoost do not stop early** by looking at the check days. That would be peeking.

## How tuning works

**Tuning** means trying a few values for each setting and keeping the best. **Grid search** is the simplest way: write down the values, train every combination, and compare. It is like baking the same cake at 3 temperatures and 2 baking times: 3 x 2 = 6 cakes, then keep the best one.

| Question | Model | Combinations |
| --- | --- | --- |
| Hourly | Ridge | 3 |
| Hourly | Random Forest | 3 x 2 = 6 |
| Hourly | LightGBM | 2 x 2 = 4 |
| Hourly | XGBoost | 2 x 2 = 4 |
| Warning | Logistic Regression | 3 |
| Warning | Random Forest | 3 |
| Warning | SVM | 3 |
| **Total** | | **26** |

Each combination is trained once per fold: **26 x 5 folds = 130 trainings**. `details.md` will have one table per model with every setting tried, its training score and its fold score.

## The empty results tables

### Table 1: demand each hour

All on exactly the same **8,735 check hours** of 2025. The first two rows are the real results from milestone 2.

| Who | Best settings | MAE (MW) | RMSE (MW) | MAPE | Beats the baseline? |
| --- | --- | --- | --- | --- | --- |
| Baseline (same hour last week) | – | 2,770 | 3,847 | 13.5% | – |
| Official forecast | – | 547 | 755 | 2.6% | Yes |
| Ridge | | | | | |
| Random Forest | | | | | |
| LightGBM | | | | | |
| XGBoost | | | | | |

`details.md` will also show the MAE per fold, and every setting we tried.

### Table 2: high-demand warning

All on exactly the same **364 check days**, of which 54 are high-demand.

| Who | PR-AUC | Cutoff | Caught (of 54) | False alarms | Recall | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (always 10%) | 0.15 | – | – | – | – | – |
| Official forecast above the limit | – | the limit | 53 | 6 | 98% | 90% |
| Logistic Regression | | 80% rule | | | | |
| Random Forest | | 80% rule | | | | |
| SVM (a score, not a probability) | | 80% rule | | | | |
| Best hourly model, above the limit | | the limit | | | | |
| Best hourly model, cutoff moved | same as above | 80% rule | | | | |

`details.md` will also show the caught days per fold. Fold 3 (summer) has 36 of the 54 high days, so a good total could hide a model that misses winter days.

## The warning from our best hourly model

1. Take our 24 predicted hours for the day and find the highest one.
2. **Warn if it is above the fold's limit.** This is the same rule we use for the official forecast, so the comparison is fair.

Example with made-up numbers: the limit is 30,892 MW and our highest predicted hour is 31,200 MW, so we warn.

**A possible weakness:** models often predict peaks a little too low, so this rule may miss high days. That is why the table has a second row, where the cutoff is moved with the 80% rule. For example, warn when the highest hour is above the limit minus 500 MW (made-up number). It needs no extra training. The PR-AUC uses the distance between our highest hour and the limit.

## How the 80% recall rule works

1. Put the check-day scores of all five folds together: 364 days.
2. Try every possible cutoff.
3. Keep only the cutoffs that catch at least 80% of the high days. That means **at least 44 of 54** (43 would be 79.6%).
4. Of those, take the one with the **highest precision**. If two are equal, take the one with the higher recall.
5. **If that precision is below 50%, I stop,** show you the precision-recall chart, and you decide.

Tiny example (made-up numbers, 5 high days, so we must catch at least 4):

| Cutoff | Caught | False alarms | Recall | Precision | Result |
| --- | --- | --- | --- | --- | --- |
| 0.7 | 3 | 0 | 60% | 100% | Recall too low |
| 0.5 | 4 | 1 | 80% | 80% | **Chosen** |
| 0.3 | 5 | 5 | 100% | 50% | Allowed, but lower precision |

## How we check for overfitting

Overfitting means a model memorizes the training days instead of learning the pattern, like a student who learns the old exam answers by heart and fails the new exam.

For every model and setting, we show the training error next to the fold error:

| Model | Training MAE | Fold MAE | Gap |
| --- | --- | --- | --- |
| Ridge | | | |
| Random Forest | | | |
| LightGBM | | | |
| XGBoost | | | |

- **Training MAE:** the error on the days the model learned from, averaged over the five folds.
- **Fold MAE:** the error on the check days it has never seen. **This is the one we choose by.**
- **Warning sign:** a more detailed setting lowers the training error but raises the fold error. Then we take the simpler setting.
- **A gap alone is not proof.** Random Forest almost always has a very low training error. Each check part is also only one part of the year, which may be harder than average.
- For the warning models we do the same with PR-AUC. There, higher is better.

## How we pick the winners

- **Settings:** the lowest fold MAE (hourly) or the highest pooled PR-AUC (warning).
- **Hourly model:** the lowest fold MAE. If two are within 2%, take the simpler one (Ridge, then Random Forest, then LightGBM, then XGBoost).
- **Warning:** the highest PR-AUC among those that catch at least 80%, with precision and recall shown next to it.
- **A limit to remember:** we choose settings and cutoffs on the same folds we report, so these scores may look slightly too good. The fair final answer is the 2026 test.

## What you will get

- `src/train.py`: trains all models on the folds and saves their predictions.
- `src/compare.py`: scores them, makes the charts and writes both reports.
- `tests/test_train.py`: the tests behind checks 1 to 5 below.
- `reports/m3/report.md` and `details.md`, with July 16, 2025 as the example day.
- Four charts: error by model, training against fold error, the precision-recall curve, and July 16, 2025 hour by hour (ours, official, real).
- `reports/m3/choices.json`: the chosen models, settings and cutoff, so milestone 4 uses exactly these.
- `docs/m3/review.md`.

**Not included:** any 2026 score, feature importance (milestone 4), new inputs, or more models.

## New ML ideas

- **Setting (hyperparameter):** a knob we choose before training. The model does not learn it by itself.
- **Tuning:** trying a few values for each knob and keeping the one with the best fold score.
- **Class weights:** making mistakes on rare days cost more, so the model does not simply say "no" every day.
- **Cutoff:** the score above which we warn. A lower cutoff catches more high days but gives more false alarms.

## Checks (yes/no)

1. Does every model train only on days before the gap day of its fold?
2. Is scaling learned from the training part only?
3. Are all hourly rows scored on the same 8,735 hours, and all warnings on the same 364 days?
4. If the real demand of the check days is replaced by absurd numbers, do the predictions stay the same?
5. Does the 80% rule give the expected cutoff on a made-up example?
6. Does running it twice give the same results?
7. Is training error shown next to fold error for every model and setting?
8. Is nothing from 2026 trained on, scored or charted?
9. Do all tests pass, old and new?
10. **Done when:** one table per question compares all models on the folds, and we picked one with a reason.

## Round 2: the final tuning round

The sections above are the first round (26 combinations, 130 trainings). Then you asked for one last, bigger round. After it, no more models or techniques are added.

### What is new

- **CatBoost** (hourly only): it adds trees one after another like LightGBM and XGBoost, but every tree asks the same question at each level, which keeps the trees simple. It is like a doctor who asks every patient the same short list of questions in the same order.
- **Average of 3:** the plain mean of LightGBM, XGBoost and CatBoost.
- **Stack:** a small model learns how much to trust each hourly model. For each fold, it learns from earlier folds only, without the gap day.
- **Random search:** for the three boosting models there are too many combinations to try all, so we try a fixed number of random ones. The best settings of round 1 are always in the list for LightGBM and XGBoost.

### The settings

| Model | Settings tried | How | Combinations |
| --- | --- | --- | --- |
| Ridge | `alpha` 0.01, 0.1, 1, 10, 100 | all | 5 |
| Random Forest (hourly) | `min_samples_leaf` 1, 2, 5, 10; `max_features` 0.3, 0.5, 0.7 | all | 12 |
| LightGBM | `num_leaves` 7–63, `n_estimators` 400–2000, `learning_rate` 0.02–0.1, `min_child_samples` 10–100, `colsample_bytree` 0.6–1, `reg_lambda` 0–10 | random | 40 |
| XGBoost | `max_depth` 3–8, `n_estimators` 300–2000, `learning_rate` 0.02–0.1, `min_child_weight` 1–20, `subsample` 0.7–1, `colsample_bytree` 0.6–1, `reg_lambda` 1–10 | random | 40 |
| CatBoost | `depth` 4–8, `iterations` 500–2000, `learning_rate` 0.03–0.1, `l2_leaf_reg` 1–10 | random | 15 |
| Logistic Regression | `C` 0.01, 0.1, 1, 10, 100 | all | 5 |
| Random Forest (daily) | `min_samples_leaf` 1, 2, 5, 10; `max_features` 0.3, 0.5, 1.0 | all | 12 |
| SVM | `C` 0.1–1000; `gamma` scale, 0.01, 0.03, 0.1 | all | 20 |
| **Total** | | | **149** |

149 combinations x 5 folds = **745 trainings**.

### Rules

1. **Average and stack** are compared with the single models on folds 2 to 5 only. They are used only if they are more than 2% better than the best single model.
2. **The warning** is the best hourly model above the limit, not SVM. You decided this before seeing any 2026 result. If the new numbers no longer support it, I stop and tell you.
3. **Ridge is checked with GridSearchCV**, using our own five folds. It must agree with our own loop.
4. **2026 is not used for anything.**

### What you will get

- `reports/m3/best_params.json`: the best settings and scores of every model.
- `reports/m3/all_params.csv`: every combination, ranked within its model.
- `my_params.json` and `src/try_params.py`: a simple way to try your own settings. Your tries are kept in `reports/m3/my_tries.csv`.
- Updated reports, tests and `choices.json`.

### Extra checks (yes/no)

1. Do GridSearchCV and our own loop give the same MAE in each fold and the same alpha?
2. Are the old best LightGBM and XGBoost settings in the new list?
3. Do the stacking weights of a fold ignore that fold, its gap day and later days?
4. Does `try_params.py` repeat the best score, never load 2026, and leave `choices.json` and `best_params.json` unchanged?
5. Is `my_params.json` never overwritten?

## Round 3: the fine search

Round 2 was a wide search: values far apart. Round 3 searches close around its best values. This is the last tuning round.

| Model | Settings tried | Combinations |
| --- | --- | --- |
| Ridge | `alpha` 0.001, 0.01, 0.1, 1 | 4 |
| Random Forest (hourly) | `min_samples_leaf` 1–3; `max_features` 0.4–0.6 | 9 |
| LightGBM | `num_leaves` 4–12, `n_estimators` 1500–4000, `learning_rate` 0.03–0.07, `min_child_samples` 10–30, `colsample_bytree` 0.4–0.7, `reg_lambda` 5–30 | 50 |
| XGBoost | `max_depth` 5–7, `n_estimators` 700–2000, `learning_rate` 0.01–0.03, `min_child_weight` 10–40, `subsample` 0.5–0.8, `colsample_bytree` 0.4–0.7, `reg_lambda` 5–30 | 50 |
| CatBoost | `depth` 3–5, `iterations` 1500–4000, `learning_rate` 0.03–0.07, `l2_leaf_reg` 1–7, `rsm` 0.6–1 (new: the share of inputs each split may use) | 60 |
| Logistic Regression | `C` 0.3–3 | 5 |
| Random Forest (daily) | `min_samples_leaf` 3–7; `max_features` 0.2–0.4 | 15 |
| SVM | `C` 300–3000; `gamma` 0.003–0.02 | 12 |
| **Total** | | **205** |

205 combinations x 5 folds = **1,025 trainings**, on the same five folds.

**Rules, fixed before running:**

1. The best settings of the wide search are always in the new list.
2. A model's settings change only if the fold score is **at least 1% better**. Otherwise the old ones stay.
3. Then the usual rules: 2% for picking the model, and 2% for the average and the stack (folds 2 to 5).
4. If the reasons for using the hourly model as the warning no longer hold, I stop and tell you.
5. The wide-search results are kept in files with `_wide` in the name. 2026 is not used.

**Checks (yes/no):** Are all wide-search best settings in the new list, with the same scores as before? Does the 1% rule work on made-up numbers? Is `my_params.json` unchanged? Is every number the same in the charts, tables, reports and json files?

After this round, the choices are locked for the 2026 test, and milestone 4 waits until you say start.

## Decisions (approved)

1. The extra warning row (best hourly model with the cutoff moved by the 80% rule) is included.
2. The 2% rule is used, simplest first: Ridge, Random Forest, LightGBM, XGBoost.
3. `src/compare.py` is added, and listed in CLAUDE.md.
4. XGBoost is added for the hourly question, and SVM for the warning only. The list of models is final.
5. Round 2 uses the settings in your `src/train.py`.
6. Round 3 (above) was added after round 2, and is the last one. The 1% rule was fixed before running it.
