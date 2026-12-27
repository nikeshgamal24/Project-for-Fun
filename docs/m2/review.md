# Milestone 2: Review

## Checklist

Everything below was run again on 2026-12-27: `src/features.py`, `src/evaluate.py`, `src/explore.py`, all tests and the checksums.

| What we needed | Done? | Where to see it |
| --- | --- | --- |
| Hourly and daily feature tables, with the planned columns | ✅ 26,184 hours, 1,091 days | `data/processed/features_*.csv`, `docs/DATA_DICTIONARY.md` |
| July 16, 2025 hour 17 values match the plan | ✅ 33,660 / 33,759 / 24,962 MW, 92.3 °F | `details.md` steps 1–3 |
| Clock-change rules give the planned values | ✅ 15,630 / 16,345 / 16,431 MW | `details.md` step 4 |
| No input uses the future (poison test, source dates, weather) | ✅ 0 days changed when D-1 onward is poisoned; a planted leak is caught | `tests/test_features.py`, `details.md` section 4 |
| Five folds, with a one-day gap, each 2025 day checked once | ✅ 5 folds, 365 days | `details.md` step 7, `charts/folds.png` |
| Each fold's limit learned from training days only | ✅ limit unchanged when later days change | `test_limit_ignores_check_days` |
| Baseline and official forecast scored on exactly the same hours | ✅ 8,735 hours each | `report.md` scores table |
| Short report and details file, each chart and measure explained | ✅ 1,015 words and 3 tables; 2 charts, 5 measures step by step | `reports/m2/` |
| **Done when:** tests prove no future data, and we know the baseline and official scores | ✅ baseline MAE 2,770 MW, official 547 MW; official warning recall 98%, precision 90% | `report.md` |
| All tests pass | ✅ 29 passed | `.venv/bin/python -m pytest` |

## Result

**Approved on 2026-12-27.**

## Problems and open points

- **The official forecast is a very high bar.**
  - Hourly: its error is about 5 times smaller than the baseline's (547 against 2,770 MW).
  - High-demand days: its warning catches 53 of 54, with 6 false alarms.
  - Our models may not beat it. CLAUDE.md says to report that either way.
- **Fold 2 (spring) has no high-demand days,** so it cannot test the warning. That is why we pool all folds before computing PR-AUC.
- **High-demand days are 54 of 364 check days (15%),** not 10%. Each limit comes from earlier days, and 2025 had more days above it.
- **Nov 2, 2025:** the adjusted value for clock hour 23 (16,431 MW) is exactly the same as for clock hour 1. It is kept, as agreed, and the report says so.
- **The first 8 days of 2024 have no full past week.** This doesn't matter, because training starts on Jan 21, 2024.

## Three questions to test your understanding

1. Why can the poison test prove that no input uses the future, while just reading the code cannot?
2. Why is the limit for a high-demand day different in each fold, and why must it not be learned from the check days?
3. Fold 1's baseline error (4,544 MW) is more than twice fold 2's (1,838 MW). What in the data is a likely reason?

The answers are at the bottom of this file.

## My questions

| Date | Question | Answer |
| --- | --- | --- |
| 2026-12-27 | What is a baseline? | The simplest sensible forecast, which needs no learning. Ours guesses that each hour uses the same power as the same hour one week earlier. For July 16, 2025 at 4–5 PM it guessed 33,759 MW (July 9); the real value was 32,293 MW. |
| 2026-12-27 | Why is it important? | It is the score a model must beat to be worth anything. If a trained model is not better than "same as last week", it has learned nothing useful. Together with the official forecast, it gives a range: the baseline is the floor (2,770 MW error) and the official forecast is the target (547 MW). |
| 2026-12-27 | Isn't the baseline always wrong? | Yes, almost every hour is a little wrong, and that is expected. It ignores the weather, so a hotter or colder week fools it. On July 16, 2025 it was off by 1,466 to 1,718 MW. We do not use it to forecast; we use it as a ruler to measure the models against. |

---

## Details

### Files built

| File | What it does |
| --- | --- |
| `src/features.py` | Builds the hourly inputs (calendar, weather, heating and cooling degrees, past demand by clock hour) and the daily inputs, with the clock-change rules. It also makes the five folds and learns each fold's high-demand limit. Writes `data/processed/features_hourly.csv` and `features_daily.csv` |
| `src/evaluate.py` | Scores the baseline and the official forecast on the folds (MAE, RMSE, MAPE; PR-AUC of the base rate; precision, recall and confusion matrix of the official warning). Makes `reports/m2/charts/folds.png` and `baseline_by_fold.png`, and writes `reports/m2/report.md` and `details.md` |
| `tests/test_features.py` | 12 tests: poison tests (hourly and daily), source dates, weather and forecast columns, folds and gap, limit, baseline, the clock-change rules (made-up and real), the example-day values |
| `docs/DATA_DICTIONARY.md` | Updated with both feature files and all their columns |
| `docs/m2/plan.md` | The plan, with the baseline section, the gap folds and the approved decisions |
| `CLAUDE.md` | Section 6 rule 2: the one-day gap |

### How to run

1. `.venv/bin/python src/features.py` (about 1 second).
2. `.venv/bin/python src/evaluate.py` (about 3 seconds).
3. `.venv/bin/python -m pytest` (about 40 seconds, mostly the poison tests).

### Results (from `reports/m2/details.md`)

| On the five folds pooled | Baseline | Official forecast |
| --- | --- | --- |
| Hours scored | 8,735 | 8,735 |
| MAE | 2,770 MW | 547 MW |
| RMSE | 3,847 MW | 755 MW |
| MAPE | 13.5% | 2.6% |

- **High-demand days:** 54 of 364 check days.
  - The base-rate guess (always 10%) has a PR-AUC of 0.15.
  - The official warning has 53 correct warnings, 1 miss (Feb 20, 2025) and 6 false alarms: recall 98%, precision 90%.
- **Fold 1 has the worst baseline** (4,544 MW). It also has the biggest change in daily temperature from one week to the next: 10.2 °F, against 4.2 to 8.3 °F in the other folds.
- **There are 17,039 training hours** with every input, from 2024-01-21 to 2025-12-31.

### Changes from the plan

- **Gap day (your request):** each fold leaves out the last day before its check part. Fold limits changed a little (30,883 / 31,079 / 30,892 / 31,854 / 31,545 MW). The high-demand counts did not change (15 / 0 / 36 / 1 / 2).
- **Baseline section added to the plan (your request),** with the July 16, 2025 numbers.
- **The "same hours" set:** an hour is scored only if real demand, the official forecast and every input exist. In 2025 that removes only Nov 2, which has no demand.
- **Base-rate PR-AUC:** it uses the same 10% score for every day, so it equals the share of high days (0.15).
- **First problem reworded (your request, at approval):** it now says our models are useful if they clearly beat the baseline, and that getting close to 547 MW would be excellent. Everything was run again: no number changed, 29 tests passed.
- **Extra in the report:** I measured the week-to-week temperature change per fold, to back up the "likely reason" for fold 1. CLAUDE.md asks us not to claim more than the data shows.

### Full checks with proof

| # | Check | Result | Proof |
| --- | --- | --- | --- |
| 1 | Both feature tables exist with the planned columns | Pass | 26,184 × 18 and 1,091 × 14; columns listed in the data dictionary |
| 2 | July 16, 2025 hour 17 values match the plan | Pass | `test_example_day_values`: 33,660, 33,759, 24,962, 92.3 °F, 27.3 cooling degrees |
| 3 | Clock-change rules and baseline give the planned values | Pass | `test_clock_change_values` (15,630, 16,345, 16,431); `test_baseline_is_same_hour_last_week`; three made-up tests |
| 4 | Poison test passes for every 2025 day and the clock-change days | Pass | `test_poison_hourly_features`, `test_poison_daily_features`. A planted leak (D-1 instead of D-2, or the week average ending on D-1) makes them fail |
| 5 | Past-demand source dates are D-2 or earlier | Pass | `test_source_dates_are_d2_or_earlier` |
| 6 | Folds match the dates, with no overlap, a one-day gap, each 2025 day checked once | Pass | `test_folds_have_gap_and_no_overlap`; fold table in `details.md` step 7 |
| 7 | Each fold's limit learned from training days only | Pass | `test_limit_ignores_check_days` |
| 8 | Baseline and official forecast scored on the same hours | Pass | Both 8,735 hours; `scored_hours` in `src/evaluate.py` |
| 9 | All tests pass | Pass | `29 passed` (17 from milestone 1, 12 new) |
| 10 | **Done when:** tests prove no future data, and baseline and official scores are known | Pass | Checks 4–7; scores in `report.md` |
| 11 | Short report at most 2 pages and 4 tables; details explain every chart and measure in 6 steps | Pass | 1,015 words, 3 tables; details sections 2 and 3 |

### Section 6 rules

- **Rule 1:** nothing in 2026 is scored or charted. The feature tables include 2026 rows, but they are not looked at.
- **Rule 2:** five time-based folds of whole days, no shuffling, with a one-day gap.
- **Rule 3:** each fold's limit comes from its training days only (tested). Scaling starts in milestone 3.
- **Rule 4:** high-demand days are counted per fold (15 / 0 / 36 / 1 / 2), and PR-AUC is computed on all folds pooled.
- **Rule 5:** no cutoff is chosen yet. That is milestone 3.
- **Rule 6:** demand from D-1 is never used (poison test).
- **Rule 7:** only `_previous_day2` weather is used (tested).
- **Rule 8:** no demand value was changed.
- **Rule 9:** the baseline and the official forecast are scored on the same 8,735 hours.

**Must fix:** none. **Can wait:** none.

---

## Answers to the three questions

1. Reading the code can miss a mistake, such as an off-by-one day. The poison test checks what the code actually does. If any input for D changed when only data from D-1 onward was changed, that input must have used D-1 or later. We also planted a leak on purpose, and the test caught it.
2. Each fold learns from a different set of past days, so its top 10% of daily peaks is a little different (30,883 to 31,854 MW). If the limit were learned from the check days, the test would already know which days are high, which is peeking at the answer.
3. The weather changed most from week to week in fold 1 (winter): the daily temperature moved 10.2 °F on average from one week to the next, the most of any fold. The baseline copies last week, so big weather changes make it miss more.
