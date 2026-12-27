# Milestone 3: Review

## Checklist

Checked on 2026-12-27, after the fine search. `src/compare.py` was run again from the start, and all tests were run again.

| What we needed | Done? | Where to see it |
| --- | --- | --- |
| Wide-search results kept | ✅ 6 files with `_wide` in the name | `data/processed/`, `reports/m3/` |
| Fine search trained on the same five folds | ✅ 205 x 5 = 1,025 trainings, in 43 minutes | `reports/m3/all_params.csv` |
| Settings change only if at least 1% better | ✅ LightGBM, XGBoost and Logistic Regression changed | `report.md`, "Did the fine search help?" |
| Average and stack compared again on folds 2 to 5 | ✅ not more than 2% better, so not used | `report.md`, "Is a team of models better?" |
| My reasons for the warning still hold | ✅ 46 high days against 44 for SVM, 6 false alarms each | `report.md`, warning table |
| Every number is the same in charts, tables, reports and json files | ✅ tested | `test_every_number_is_the_same_everywhere` |
| `my_params.json` not changed | ✅ same file as before | main folder |
| Nothing from 2026 used | ✅ data cut at 2025-12-31 | `test_no_2026_data` |
| **Done when:** one table per question, and a pick with a reason | ✅ CatBoost (838 MW) for both questions | `report.md` |
| All tests pass, old and new | ✅ 58 passed | `.venv/bin/python -m pytest` |

## Result

**Ready for approval.** After approval, the choices are locked for the 2026 test. Milestone 4 is paused until you say start.

**Approved on 2026-12-27.**

## Problems and open points

- **The fine search did not change the final choice.** CatBoost keeps its old settings: none of the 59 new combinations beat them. LightGBM improved by 1.4% and XGBoost by 1.3%.
- **The choice of CatBoost was close.** LightGBM is now 2.3% worse. Under 2%, our rule would have picked LightGBM, because it is simpler.
- **The warning is also a close choice.** SVM has a higher PR-AUC (0.92 against 0.90), and a difference of 2 days can be luck.
- **We do not beat the official forecast.** Our error is 838 MW, theirs is 547 MW. The baseline has 2,770 MW.
- **The scores may look too good,** because we tried hundreds of combinations on the same folds we report. The 2026 test is the fair answer.
- **Some values are still at the edge of the list,** for LightGBM (`num_leaves` = 4) and XGBoost (five settings). CatBoost's are not. We stop here, as agreed.
- **`src/train.py` had to be repaired.** The new version held only the settings, pasted twice, and the training code was gone. I rebuilt the code, proved it identical to the version before, and put your settings in unchanged.
- **Small things:** scikit-learn warns that `C` in Logistic Regression will be renamed. It works in our fixed version (1.10.0).

## How to try your own settings

This is only for learning now. It never changes the locked choices.

1. Open `my_params.json` in the main folder and change a value, for example `"num_leaves": 15` for LightGBM.
2. Run `.venv/bin/python src/try_params.py LightGBM`. The other names are `Ridge`, `"Random Forest"` (with quotes), `XGBoost` and `CatBoost`.
3. Read the result line: "better by more than 2%", "about the same" or "worse".
4. Every try is added to `reports/m3/my_tries.csv`.

Your file still holds the wide-search settings. CatBoost has one new setting, `rsm`. It is not in your file, so 1.0 is used, the same as before. What each setting does is in `details.md`, section 3.

## Three questions to test your understanding

1. In the wide search, XGBoost had one combination with a training error of only 1 MW. Why did we not pick it?
2. SVM got 0.6% better in the fine search. Why did we keep its old settings?
3. We tried hundreds of combinations. Why should we expect the error on 2026 to be a little higher than 838 MW?

The answers are at the bottom of this file.

## My questions

| Date | Question | Answer |
| --- | --- | --- |
| 2026-12-27 | Why these models? | They go from simple to strong. Ridge and Logistic Regression are simple and easy to explain, so they show if more complex models are worth it. Random Forest, LightGBM and XGBoost can learn curves, such as demand rising when it is cold and when it is hot. SVM is a different way to separate high days from normal days. Here the complex ones were worth it: Ridge has an error of 1,388 MW, LightGBM 902 MW. |
| 2026-12-27 | What is hyperparameter tuning? | A hyperparameter is a setting we choose before training, like the temperature of an oven. Tuning means trying a few values and keeping the one that works best on days the model has not seen. We tried 26 combinations on 5 folds, so 130 trainings. |
| 2026-12-27 | How are LightGBM and XGBoost different? | Both build trees one after another, and each tree fixes mistakes that are left. XGBoost grows a tree level by level up to a fixed depth. LightGBM always splits the branch that helps most, so its trees can be uneven. Here they are close: 902 MW for LightGBM and 921 MW for XGBoost. |
| 2026-12-27 | What is SVM, and why only for the warning? | SVM draws a border between two groups and keeps it as far as possible from the nearest points of both. That fits a yes/no question such as "high day or not?". The hourly question asks for a number, not a group. There is a version of SVM for numbers, but it gets slow with many rows, and we have up to 15,287 training hours but only up to 637 training days. |
| 2026-12-27 | What is k-fold cross-validation? | We cut the check days into k parts and test the model k times, each time on another part. Then we look at all the results together. One test could be lucky or unlucky; five tests tell us more. Ours is a time-based version: each fold trains only on the days before its check part. |
| 2026-12-27 | Why k = 5? | It is a balance. We cut 2025 into 5 parts of 73 days. With fewer parts, each result depends more on one season. With more parts, each part is very short and we must train more often: every extra fold means one more training for every combination. |
| 2026-12-27 | Why is normal k-fold wrong for time data? | Normal k-fold may train on July and test on June. In real life we never know the future. Days next to each other are also very alike, so a shuffled test is too easy and the score looks too good. We always train on the past, leave one gap day, and test on the days after it. |
| 2026-12-27 | What are grid search and GridSearchCV? | Grid search means: write down a few values for each setting and train every combination. GridSearchCV is the ready-made tool in scikit-learn that does this with folds. We gave it our own five folds for Ridge. It gave the same errors as our own code and picked the same setting, so our code is right. |
| 2026-12-27 | What is random search? | Instead of all combinations, we train a fixed number of random ones. LightGBM has 2,160 possible combinations, so we tried only 40. It is like tasting 40 dishes from a very long menu: you will probably find a very good one, but maybe not the best. |
| 2026-12-27 | What is bagging? | Train many models side by side, each on a slightly different random sample of the data, and average their answers. Random Forest does this. It is like asking 300 people and taking the average guess: single mistakes cancel out. |
| 2026-12-27 | What is boosting? | Train small trees one after another, and each new tree corrects the mistakes that are left. LightGBM, XGBoost and CatBoost do this. It is like correcting a text again and again. Too many corrections, and the model starts to learn noise. |
| 2026-12-27 | What is stacking? | A small model learns how much to trust each of the other models. It is like a boss who listens more to the adviser who was right before. Here it did not help: on folds 2 to 5 the stack has an error of 763 MW, and CatBoost alone has 730 MW. |
| 2026-12-27 | Why can trying many settings make a score look too good? | If 149 people each toss a coin 10 times, the best one will look talented, but it is luck. In the same way, the best of many settings is partly good and partly lucky on these check days. That is why the 2026 test, done once, is the fair answer. It is also why too many tries with `try_params.py` can fool us. |
| 2026-12-27 | What is coarse-to-fine search? | First search with values far apart (coarse), then again with values close around the best ones (fine). It is like finding a radio station: first big steps, then small steps around the best sound. Our wide search had 149 combinations and the fine search 205. It made LightGBM and XGBoost about 1% better, but found nothing better for CatBoost. |
| 2026-12-27 | Why keep k = 5? | Each test has 73 days, which is long enough to be fair. Together the five tests cover all seasons of 2025. And all our scores use the same folds: if we changed them now, we could not compare new scores with old ones. |

---

## Details

### Files built

| File | What it does |
| --- | --- |
| `src/train.py` | Your fine-search settings. Trains all combinations and prints one progress line per training |
| `src/stack.py` | Written by you, not changed. Makes the average and the stack |
| `src/compare.py` | Scores everything, applies the 1%, 2% and 80% rules, checks Ridge with GridSearchCV, makes 4 charts, writes the reports and settings files. It stops if the reasons for the warning no longer hold |
| `src/try_params.py` | Trains one model with your settings and compares it with the best so far |
| `tests/test_train.py` | 29 tests: fair training, fair scoring, the rules, GridSearchCV, stacking, `try_params.py`, and the same numbers everywhere |
| `reports/m3/best_params.json`, `all_params.csv`, `choices.json` | Settings we use per model; every fine-search combination, ranked; the final choice for the 2026 test |
| `reports/m3/*_wide.*`, `data/processed/m3_*_wide.csv` | The results of the wide search |
| `docs/m3/plan.md`, `CLAUDE.md`, `docs/DATA_DICTIONARY.md`, `requirements.txt` | Updated |

### How to run

1. `.venv/bin/python src/train.py --time` (an upper limit for the time), then `.venv/bin/python src/train.py` (43 minutes here).
2. `.venv/bin/python src/compare.py` (a few seconds). It needs `best_params_wide.json` and `all_params_wide.csv`, so keep them.
3. `.venv/bin/python -m pytest`.

### Changes from the plan

- **None in the models, settings or folds.** All 205 combinations are the ones in your list.
- **`rsm` for old CatBoost settings:** the wide search did not have it. 1.0 is CatBoost's default, and it gives exactly the old score.
- **PR-AUC per fold** in `best_params.json` is empty for fold 2, because that fold has no high days. Folds 4 and 5 have only 1 and 2 high days, so do not read much into them.
- **"204 labels":** `train.py` prints this at the end. It is not an error: one Random Forest setting has the same name in the hourly and the daily list.
- **The fine search was trained once,** not twice. But its scores for the 8 wide-search bests are the same as in the wide search, and the wide search was run twice with the same results.

### Full checks with proof

| # | Check | Result | Proof |
| --- | --- | --- | --- |
| 1 | 205 different combinations, 1,025 trainings | Pass | `test_grid_has_205_combinations_and_1025_trainings` |
| 2 | Wide-search best settings are in the new list, with the same scores | Pass | `test_wide_search_best_settings_are_in_the_new_list`, `test_wide_search_best_gives_the_same_score_again` |
| 3 | The 1% rule works | Pass | `test_one_percent_rule` (made-up numbers) |
| 4 | Training ends before the gap day; scaling from training rows only | Pass | `test_training_rows_end_before_the_gap_day`, `test_scaling_uses_training_rows_only` |
| 5 | GridSearchCV gives the same MAE in each fold and the same alpha | Pass | `test_gridsearchcv_matches_our_own_loop` |
| 6 | The stacking weights ignore the fold, its gap day and later days | Pass | `test_stack_weights_never_use_the_fold_its_gap_day_or_later` |
| 7 | `try_params.py` repeats the best score, loads no 2026 days, changes no other file | Pass | `test_try_params_gives_the_best_score_and_changes_nothing_else` (Ridge and LightGBM) |
| 8 | Nothing from 2026 used | Pass | `test_no_2026_data` |
| 9 | Same numbers in charts, tables, reports and json files | Pass | `test_every_number_is_the_same_everywhere`; the numbers in this review were compared with the report by hand |
| 10 | `src/compare.py` run twice gives the same files | Pass | All reports, charts and settings files are identical |
| 11 | All tests pass | Pass | 58 passed (17 from milestone 1, 12 from milestone 2, 29 from milestone 3) |

### Section 6 rules

- **Rule 1:** nothing from 2026 is used. The data is cut right after loading, also in `try_params.py`.
- **Rules 2 and 3:** the five folds with the gap day, unchanged; scaling and the limit come from each fold's training part.
- **Rule 4:** high days are counted per fold, and PR-AUC uses all folds together.
- **Rule 5:** cutoffs come from the pooled fold predictions. All precisions are above 50%.
- **Rules 6 and 7:** the inputs are the same as in milestone 2 (poison tests).
- **Rule 8:** no demand value was changed.
- **Rule 9:** all forecasts are scored on the same hours, and the average and stack on the same hours of folds 2 to 5.

---

## Answers to the three questions

1. The training error is measured on days the model has already seen. That combination remembered them almost perfectly, but on new days its error was 914 MW, and it was only number 25 of 40.
2. We fixed the rule before running: change only if the score is at least 1% better. A smaller difference is probably luck, and changing for luck makes the scores look better than they are.
3. The best of many tries is partly lucky on these check days, and that luck will not repeat in 2026. But 2026 is also a different year with its own weather, so the error could move either way.
