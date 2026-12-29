# Milestone 5: Review

## Checklist

Checked on 2026-12-27.

| What we needed | Done? | Where to see it |
| --- | --- | --- |
| The app opens, and the 4 example buttons work | ✅ also opened in a real browser, in computer and phone size | `docs/m5/app.png`, `test_example_buttons` |
| All days work, and the 7 missing days show a message | ✅ 358 days with a chart, 7 with a message | `test_every_day_works`, `test_missing_days_show_a_message_and_no_chart` |
| A missing official forecast is mentioned | ✅ | `test_day_without_an_official_forecast_says_so` |
| The app only reads the saved files | ✅ no training code, no downloads, no writing | `test_app_only_reads` |
| A new person can run the app from the README | ✅ fresh folder, new environment, installed in 21 seconds | "Fresh folder" below |
| README says that we do not beat the official forecast and missed the 80% goal | ✅ right below the results table | `README.md` |
| Numbers in the app and README are the same as in `reports/m4/` | ✅ tested | `test_year_results_are_the_official_ones`, `test_readme_numbers_are_the_official_ones` |
| No result was changed | ✅ no difference in `reports/` and `src/` | `git diff` is empty |
| Ready for GitHub: no raw data, `.venv`, passwords or big files | ✅ 80 files, 3.7 MB, the biggest is 1.2 MB | "Files for GitHub" below |
| All tests pass, old and new | ✅ 115 passed, 21 of them new | `.venv/bin/python -m pytest` |

## Result

**Ready for approval.** Nothing was published or pushed.

## Problems and open points

- **Your email address is still in all commits.** You chose to replace it. I need your private GitHub address for that, and it must happen before the first upload.
- **The README has a gap:** `<address of this repository>`. I fill it in when the repository exists. The public link of the app comes after that.
- **Not tested:** the commands on Windows or Mac, and Streamlit Community Cloud itself.
- **The long training step was not repeated** in the fresh folder. I copied its saved predictions. All other steps were run there.
- **Some old tests failed without the data files.** A new file, `tests/conftest.py`, now skips a test if a file in `data/` is missing. Every other error still fails.
- **The warning looks weak on some days, and the app shows it.** On January 31 the page says "Normal day expected", and the real demand was the highest of all days we missed.

## Three questions to test your understanding

1. Why does the app read saved forecasts instead of training the model itself?
2. Hour 16 in our data is shown as "3 PM to 4 PM". Why?
3. Why must the email address be replaced before the first upload, and not later?

The answers are at the bottom of this file.

## My questions

| Date | Question | Answer |
| --- | --- | --- |

No questions yet. Tell me which ones to add.

---

## Details

### Files built

| File | What it does |
| --- | --- |
| `app.py`, `.streamlit/config.toml` | The page and its look |
| `README.md`, `LICENSE` | For new readers; MIT license |
| `requirements.txt`, `requirements-full.txt` | Packages for the app only, and for everything |
| `tests/test_app.py`, `tests/conftest.py` | 21 tests; the rule for missing data files |
| `docs/m5/` | Plan, review and screenshot |
| `tests/test_load.py`, `CLAUDE.md`, `docs/VERSION2_IDEAS.md` | Raw-file test is skipped without raw files; folder list; milestone 4.1 as future work |

### How to run

`.venv/bin/streamlit run app.py`, then open http://localhost:8501.

### Changes from the plan

- **Three extra files:** `LICENSE`, `.streamlit/config.toml` (always a light page, because the black line would disappear on a dark one) and `tests/conftest.py`.
- **`HOW_TO_RUN.md`:** you asked for a simple guide to run the app.
- **A light blue area in the chart** shows the hours to avoid.

### Fresh folder

A copy of only the files that would be on GitHub, in an empty folder with a new environment. The only difference from the README: I copied from this computer, because there is no GitHub address yet.

| Step | Result |
| --- | --- |
| Install the app packages | 21 seconds, 482 MB, no training packages |
| Open the app in a browser, click two example buttons | Works |
| Install all packages | 25 seconds here; slower if nothing was downloaded before |
| All tests without data files | 68 passed, 47 skipped, none failed |
| Rebuild the data, with a new weather download | 4 data files exactly the same as ours |
| Run the other steps, without the long training | No result file changed. The 2026 test refused to run again |

### Files for GitHub

80 files, 3.7 MB. I searched all files and all old commits for passwords, keys, email addresses and paths of this computer, and found none inside the files. The email is only in the author line of the commits.

| Folder | Files | Size |
| --- | --- | --- |
| main folder | `.gitignore`, `CLAUDE.md`, `HOW_TO_RUN.md`, `LICENSE`, `README.md`, `app.py`, `my_params.json`, `requirements-full.txt`, `requirements.txt` | 34 KB |
| `.streamlit/` | `config.toml` | 0 KB |
| `docs/` | `DATA_DICTIONARY.md`, `VERSION2_IDEAS.md` | 33 KB |
| `docs/m1/` | `plan.md`, `review.md` | 16 KB |
| `docs/m2/` | `plan.md`, `review.md` | 22 KB |
| `docs/m3/` | `plan.md`, `review.md` | 31 KB |
| `docs/m4/` | `plan.md`, `review.md` | 21 KB |
| `docs/m5/` | `app.png`, `plan.md`, `review.md` | 198 KB |
| `reports/m1/` | `details.md`, `raw_checksums.sha256`, `report.md` | 31 KB |
| `reports/m1/charts/` | `by_hour.png`, `by_month.png`, `holiday_effect.png`, `vs_temperature.png` | 289 KB |
| `reports/m2/` | `details.md`, `report.md` | 19 KB |
| `reports/m2/charts/` | `baseline_by_fold.png`, `folds.png` | 71 KB |
| `reports/m3/` | `all_params.csv`, `all_params_wide.csv`, `best_params.json`, `best_params_wide.json`, `choices.json`, `choices_wide.json`, `details.md`, `report.md` | 106 KB |
| `reports/m3/charts/` | `error_by_model.png`, `example_day.png`, `precision_recall.png`, `training_vs_fold.png` | 244 KB |
| `reports/m4/` | `comparison.md`, `comparison_days_2026.csv`, `comparison_hours_2026.csv`, `comparison_run_2026.json`, `days_2026.csv`, `details.md`, `importance_2026.csv`, `predictions_2026.csv`, `report.md`, `run_2026.json` | 1,883 KB |
| `reports/m4/charts/` | `by_hour.png`, `by_month.png`, `comparison.png`, `example_days.png`, `importance.png`, `warning_days.png` | 393 KB |
| `src/` | `compare.py`, `evaluate.py`, `explore.py`, `extra_compare.py`, `features.py`, `final_report.py`, `final_test.py`, `load.py`, `stack.py`, `train.py`, `try_params.py` | 242 KB |
| `tests/` | `conftest.py`, `test_app.py`, `test_extra.py`, `test_features.py`, `test_final.py`, `test_load.py`, `test_train.py` | 53 KB |

### Section 6 rules

Nothing was trained, chosen or tested on 2026 in this milestone, so no rule could be broken. The saved forecasts and `choices.json` are unchanged.

---

## Answers to the three questions

1. The forecasts are the result of a test that ran once. If the app trained again, the numbers could change. Reading files is also fast and needs only two packages.
2. The data uses "hour ending". Hour 16 is the power used in the hour that ends at 4 PM, so it starts at 3 PM.
3. A public repository can be copied by anyone at once. If we change the commits later, the old address stays in those copies.
