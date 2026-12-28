# Milestone 4: Review

## Checklist

Checked on 2026-12-27. `src/final_report.py` and all tests were run again. The 2026 test itself was **not** run again, because it may run only once.

| What we needed | Done? | Where to see it |
| --- | --- | --- |
| Rehearsal on 2025 the same as fold 1 of milestone 3 | ✅ 1,751 hours, biggest difference 0.0 MW | `test_rehearsal_gives_the_same_forecasts_as_fold_1` |
| All checks passed and code committed before the test | ✅ 6 of 6 checks, commit `d8e738b` | "Full checks" below |
| Trained once on 2024 and 2025, tested once on 2026 | ✅ 709 training days, 358 test days | `reports/m4/run_2026.json` |
| The test cannot run a second time | ✅ tried again: "REFUSED" | `src/final_test.py` |
| Results saved, win or lose, most important one first | ✅ recall 78%, below our 80% goal | `reports/m4/report.md` |
| Same hours for everyone, with and without July 25 | ✅ 7,967 and 7,943 hours | `details.md`, section 2 |
| Error by month and hour, 10 worst days, important inputs | ✅ 5 charts | `details.md`, sections 3 and 5 |
| No change to the model, settings, inputs or warning rule | ✅ `choices.json` is unchanged | `git diff` is empty |
| Forecasts saved for the app | ✅ 8,591 hours and 358 days | `reports/m4/*.csv` |
| All tests pass, old and new | ✅ 83 passed | `.venv/bin/python -m pytest` |

## Result

The work is complete, but the result is mixed: the warning is worse than in 2025.

**Approved on 2026-12-27.**

## Problems and open points

- **The warning did not reach our goal.** It caught 54 of 69 high days (78%). In 2025 it caught 85%, and we wanted at least 80%.
- **The official forecast is a much better warning.** On the same days it missed 3 high days, and we missed 12.
- **Our highest hours are too low.** On high days they are 838 MW too low on average, against 298 MW in 2025. That is why we miss days.
- **We do not beat the official forecast each hour.** 830 MW against 529 MW on the same days. We had the smaller error on 79 of 332 days.
- **Set B can fool us.** Its 830 MW looks better than the 838 MW of 2025, but B has fewer winter days. On the same dates of 2025 the error was 804 MW. On all days of 2026 it is 890 MW.
- **The reasons are not proven.** Growing demand, very cold days and luck are likely. We have no measured weather, so we cannot check the weather forecast. 5 of the 10 worst days have the reason "unknown".
- **No fixes from 2026.** A lower cutoff would catch more days, but choosing it from 2026 would make this test unfair. It would need a new year to test on.
- **For the app (milestone 5):** the page should say that our warning missed 15 of 69 high days in 2026.

## Three questions to test your understanding

1. Our hourly error on set B (830 MW) is lower than in 2025 (838 MW). Why do we not say that the model got better?
2. The PR-AUC went up (0.90 to 0.95), but the recall went down (85% to 78%). How can both be true?
3. We now know that a lower cutoff would catch more high days. Why do we not change it and report the better result?

The answers are at the bottom of this file.

## My questions

| Date | Question | Answer |
| --- | --- | --- |
| 2026-12-27 | Why do we not switch if another model wins on 2026? | 2026 was our exam, and an exam is fair only if we choose before we see it. If we test 7 models and then take the winner, a part of its win is luck, and we have no new year left to check it. A real example: as a warning, Random Forest caught 56 of 69 high days in 2026 and ours caught 54. But in 2025 ours caught 46 of 54 and Random Forest 44. A difference of 2 days goes both ways. A good idea from 2026 can be tried in a next version, but it must be tested on days nobody has seen yet. |

## Extra comparison, after the final test

Added and approved on 2026-12-27, only for learning. **It changes no choice.** The full story is in `reports/m4/comparison.md`.

| What we needed | Done? | Where to see it |
| --- | --- | --- |
| All models trained once with the locked settings and cutoffs | ✅ 5 hourly models, average, stack, 3 warning models | `reports/m4/comparison_run_2026.json` |
| Tested on 2025 first, then committed | ✅ all 8 models equal to fold 1, difference 0.0; commit `41e6507` | `test_every_model_gives_the_same_forecasts_as_fold_1` |
| Stack weights only from 2025 folds, without December 31 | ✅ | `test_stack_weights_ignore_dec_31_but_use_dec_30` |
| 2026 run once; CatBoost not tested again | ✅ its forecasts are read from the final test | `test_same_hours_and_days_as_the_final_test` |
| Files of the final test not changed | ✅ no difference to commit `1ca5cc1` | `test_final_test_files_are_unchanged` |
| All tests pass, old and new | ✅ 94 passed | `.venv/bin/python -m pytest` |

- **Each hour:** CatBoost stays first (890 MW), then the average (895) and the stack (901). Every model got worse on all days of 2026.
- **Warning:** Random Forest caught 56 of 69 high days and ours 54. We do not switch.
- **Added by me:** a table from March 15 only, because the average and the stack have no 2025 score before that. This was decided before the 2026 run.
- **One problem on the way:** the first rehearsal failed for XGBoost by 0.0017 MW. The forecasts were the same; only the number format was different. It was fixed before the 2026 run.

---

## Details

### Files built

| File | What it does |
| --- | --- |
| `src/final_test.py` | Trains once and saves the forecasts. Refuses to run twice or with code that is not committed. `--rehearsal` does the same for 2025 |
| `src/final_report.py` | Reads the saved forecasts, makes 5 charts and both reports. Stops if a sentence no longer matches the numbers |
| `tests/test_final.py` | 25 tests: 19 before the test, 6 for the saved results |
| `reports/m4/` | `report.md`, `details.md`, `charts/`, and the 4 result files |
| `docs/m4/plan.md`, `CLAUDE.md`, `docs/DATA_DICTIONARY.md` | Updated |

### How to run

1. `.venv/bin/python src/final_test.py --rehearsal` (a few seconds).
2. `.venv/bin/python src/final_report.py` (a few seconds). It also needs the rehearsal and the milestone 3 predictions.
3. `.venv/bin/python -m pytest`.

Do not run `src/final_test.py` without `--rehearsal`. It refuses, because the 2026 results exist.

### Changes from the plan

- **Tables 1 and 2 are one table in `report.md`,** to keep it short. The full tables, with RMSE, are in `details.md`.
- **Two things were added after the test,** and `details.md` says so: the 2025 error on the same dates as set B, and the check for days colder than the training days. Both only explain the result.
- **The text of the reports was written after the test.** The calculations and the rules for "likely reason" were committed before it.

### Full checks with proof

**Before the test**

| # | Check | Result | Proof |
| --- | --- | --- | --- |
| 1 | Training ends on 2025-12-30; 2026 demand changes neither the model nor the limit | Pass | `test_training_period_and_limit`, `test_2026_demand_changes_neither_the_model_nor_the_limit` |
| 2 | Settings and warning rule are read from `choices.json` | Pass | `test_settings_come_from_choices_json`, `test_a_different_warning_rule_stops_the_script` |
| 3 | Rehearsal is the same as fold 1 | Pass | 0.0 MW difference in 1,751 hours |
| 4 | No input uses demand from D-1 or later | Pass | `test_no_input_of_a_2026_day_uses_demand_from_the_day_before_or_later`, and the poison tests of milestone 2 |
| 5 | Refuses if results exist or code is not committed | Pass | `test_refuses_if_any_2026_result_exists`, `test_refuses_if_the_code_is_not_committed` |
| 6 | All tests pass and everything is committed | Pass | 77 passed, commit `d8e738b` |

**After the test**

| # | Check | Result | Proof |
| --- | --- | --- | --- |
| 7 | Set A has 358 days, set B has 332 | Pass | `test_run_used_the_locked_choices_and_the_right_days` |
| 8 | The test ran once, and the report shows the commit | Pass | `run_2026.json`, first lines of `details.md` |
| 9 | Same numbers in tables, reports and app files | Pass | `test_reports_are_up_to_date_and_making_them_changes_no_forecast`, `test_scores_calculated_another_way`, `test_day_file_matches_the_hour_file`. Charts use the same tables and were checked by eye |
| 10 | Real demand in the app file is unchanged | Pass | `test_saved_real_values_are_the_ones_in_the_data` |
| 11 | `choices.json` is unchanged | Pass | `test_choices_json_is_the_committed_one` |

### Section 6 rules

- **Rule 1:** 2026 was tested once, after the commit.
- **Rules 2 and 3:** no shuffling in training or testing, one gap day, and the limit comes from the training days only. Feature importance mixes up inputs after the test, but trains nothing.
- **Rules 4 and 5:** the cutoff is still the limit. It was not changed with 2026.
- **Rules 6 and 7:** the inputs are the same as in milestones 2 and 3.
- **Rule 8:** no 2026 demand value was changed, and no cold or hot day was left out.
- **Rule 9:** the official forecast is compared only on set B, on the same hours for everyone.

---

## Answers to the three questions

1. Set B leaves out 26 winter days, and winter is our hardest season. On the same dates of 2025 the error was 804 MW, so 830 MW is a little worse. We must compare like with like.
2. PR-AUC only looks at the order: do high days get higher forecasts than normal days? They do. Recall depends on the fixed limit. Our highest hours were too low, so 15 high days stayed under the limit, even though the order was good.
3. Then we would choose the cutoff with the same days we test on. It is like changing your exam answers after seeing the solutions. The new result would look good, but would not tell us how the warning works on new days.
