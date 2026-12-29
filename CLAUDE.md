# Predicting Tomorrow's Electricity Demand in the Carolinas

This is the project overview and working guide. Claude Code reads it at the start of every session. Bigger ideas for later are in `docs/VERSION2_IDEAS.md`. Do not read or build them unless I ask.

## 1. The project

Predict electricity demand in Duke Energy's Carolinas area for every hour of **tomorrow**, using only what is known **this morning**. Also warn if tomorrow will be a very high-demand day.

- **Main question:** can we come close to or beat the utility's own forecast?
- **Main user:** the energy manager of a large building, deciding whether to cut or shift power use tomorrow.
- **Worse mistake:** missing a high-demand day. So favor recall, but watch precision.

## 2. How to work with me

- One milestone at a time (section 8). Stop where it says STOP.
- Use plain, simple language. I am learning. Prefer a chart or small table over long text.
- Prefer the simplest code that works.
- Never invent numbers. Every result must come from code that ran.
- If the data does not match this file, tell me. Do not guess.
- **Two files per report.** `report.md` is the simple story: at most 2 pages, short everyday sentences, no file or function names, no code, at most 4 small tables. `details.md` has everything else and follows the two rules below in full.
- **Show before and after** (in `details.md`). For every step that changes the data, show a small table of real rows before, the same rows after, one sentence on what changed and why, and the file and function that did it. About 5 rows per table.
- **Explain every chart, average and metric step by step** (in `details.md`), in this order:
  1. One sentence: what it shows, in everyday words.
  2. How one dot, bar or number is made, with a tiny example of 3 rows and the calculation written out. Label it "made-up numbers" if it is not real data.
  3. The same thing in the real data: which rows, how many of them, and the real result.
  4. How that repeats to make the full chart or table (for example: 4 seasons x 24 hours = 96 averages).
  5. The one line of code that does it.
  6. What it tells us, and what it hides (for example: an average hides extreme days).
- In `report.md`, explain each chart in 3 short parts: **What you see**, **How one point is made** (one sentence), **What it means**.
- Do not claim more than the data shows. If something else, such as weather, could explain a result, say so.
- **Example day: Wednesday, July 16, 2025.** Use it in every milestone so I can follow the same day. From milestone 4, also show one 2026 day. If its data is not complete, tell me and suggest another day.
- Reports made by a script must be changed in the script, not by hand, or the change is lost on the next run.

**Not in this version:** deep learning, clustering, PCA, Isolation Forest, EIA API, live updates, FastAPI, Docker, GitHub Actions.

## 3. Data

### Demand: six EIA-930 CSV files

`EIA930_BALANCE_<year>_Jan_Jun.csv` and `EIA930_BALANCE_<year>_Jul_Dec.csv` for 2024, 2025 and 2026. Keep them in `data/raw/`, unchanged and out of git.

**Target = `DUK` + `CPLE` + `CPLW`** (column `Balancing Authority`), added hour by hour. These are Duke Energy's three grid areas: around Charlotte, around Raleigh and around Asheville. Do the same with their forecasts to get the official forecast. If any of the three is missing, the total is missing.

| Column | Use |
| --- | --- |
| `Data Date`, `Hour Number` | Day (MM/DD/YYYY) and hour |
| `UTC Time at End of Hour` | Joining with weather |
| `Demand (MW)` | Real demand: train on it and score with it |
| `Demand (MW) (Adjusted)` | Fewer gaps: use for past-demand features only |
| `Demand Forecast (MW)` | The official forecast to beat |

Known problems (found in milestone 1):

- Nov 2, 2025 (clock change): real demand and forecast missing all day. Not used for training.
- Jan 17 to Feb 11, 2026: the official forecast is missing (stored as 0 MW). Treat 0 as missing.
- Nov 1, 2026 (clock change): real demand and forecast missing all day.
- Dec 26, 2026: demand not published yet. The file ends there.
- Jul 25, 2026, hours 1 to 13: the `CPLE` forecast is far too low. Keep it, but report the official error with and without that day.
- Times are hour ending: 1:00 means midnight to 1:00.
- Clock changes give one 23-hour day in March and one 25-hour day in November. Join on UTC; use Eastern time for hour and weekday.

### Weather: Open-Meteo Previous Runs API

- `https://previous-runs-api.open-meteo.com/v1/forecast`, free, no key, non-commercial use.
- `temperature_2m_previous_day2` and `relative_humidity_2m_previous_day2`. There is no data before 2024-01-20 12:00 UTC.
- Cities: Charlotte, Greensboro, Greenville SC (`DUK`), Raleigh, Wilmington (`CPLE`), Asheville (`CPLW`). Average them, weighted by each area's share of training demand.

### Holidays

The Python `holidays` library, US with North Carolina.

## 4. Features

**D** is the day we predict. Today is D-1. Yesterday, D-2, is the last complete day.

| Group | Features |
| --- | --- |
| Time | Hour, weekday, month, holiday |
| Weather | Forecast temperature and humidity for D, heating and cooling degrees |
| Past demand | Same hour on D-2, same hour on D-7, average of D-8 to D-2 |

- For Ridge, one-hot encode hour, weekday and month.
- Training days start on 2024-01-21, because there is no weather forecast before that. This leaves 710 usable days in 2024 and 2025.
- Demand against temperature is a U shape: high when cold and high when hot. That is why we need heating and cooling degrees.
- The high-demand model has one row per day: highest, lowest and average forecast temperature, highest demand on D-2 and D-7, weekday, month, holiday.
- **High-demand day:** its highest hour is in the top 10% of training days. Label only days with no missing hours.

## 5. Models

| Question | Baseline | Models | Main measure | Also report |
| --- | --- | --- | --- | --- |
| Demand each hour? | Same hour last week | Ridge, Random Forest, LightGBM, XGBoost, CatBoost; also the average of the last three, and stacking | MAE (MWh) | RMSE, MAPE |
| High-demand day? | Official forecast above the limit | Logistic Regression, Random Forest, SVM, with class weights; and the best hourly model above the limit | PR-AUC | Precision, recall, confusion matrix |

This is the final list of models and techniques. Do not add more.

- **The warning we use:** the best hourly model, warning if its highest hour is above the limit. Not SVM. This was decided before any 2026 result was seen.
- **2% rule:** if two hourly models are within 2% of each other, take the simpler one, in this order: Ridge, Random Forest, LightGBM, XGBoost, CatBoost.
- **Average and stack:** compare them on folds 2 to 5 only, because the stack needs an earlier fold to learn its weights. Use them only if they are more than 2% better than the best single model.
- **SVM** is only for the warning question, and its output is a score, not a probability.
- **1% rule for settings:** after the wide search (149 combinations) came one fine search (205). A model's settings change only if the fold score is at least 1% better.
- **Locked:** the choices in `reports/m3/choices.json` are final for the 2026 test. No more tuning. `src/try_params.py` is only for learning and never changes them.
- **Milestone 4:** the 2026 test ran once on 2026-12-27, with `src/final_test.py`. Do not run it again.
- **Extra comparison:** `reports/m4/comparison.md` shows the other models on 2026. It is only for learning and changes no choice.

The official forecast gives only yes or no for high-demand days, so compare with it on precision and recall. Do not use accuracy: always saying "no" would score about 90%.

## 6. Rules for a fair test

1. Train on 2024 and 2025. Test on 2026 **once**, in milestone 4. Before that, 2026 may be loaded and checked for missing rows, but not used for charts, choices or scores.
2. Never shuffle. Use five time-based folds, split by whole days. Fold 1 trains on 2024 and checks on the first fifth of 2025. Each next fold adds the part just checked to training and checks on the next fifth. This way every fold has seen all seasons. Leave a one-day gap: the last day before each check part is not used for training, because on the morning we predict its demand is not complete yet.
3. Learn scaling and the top-10% limit from the training part of each fold only.
4. High-demand days bunch in some seasons. Count them per fold, and pool all fold predictions before computing PR-AUC.
5. Choose the warning cutoff from the pooled fold predictions, never from 2026. Rule: recall of at least 80%, then the highest precision. If precision is below 50%, show me the precision-recall chart and let me decide.
6. **Never use demand from D-1.** Most of it has not happened yet.
7. **Never use `_previous_day1` weather or real observed weather.** For 6 PM tomorrow, `_previous_day1` is made at 6 PM today, which we do not have this morning. `_previous_day2` is safe.
8. Do not delete real heat-wave or cold-day peaks. Never change 2026 demand values.
9. Compare every model and the official forecast on exactly the same hours. In milestone 4, use the days where the official forecast exists for that comparison, and also report our models on all complete days.

## 7. The app

One Streamlit page. Pick a day in 2026 and see:

- Our 24-hour forecast, the official forecast and the real demand on one chart
- The high-demand warning, how many MW our highest hour is above or below the limit, and the hours to avoid (taken from our forecast, because peaks move with the season)

Say on the page that it shows past days, not live forecasts.

## 8. Milestones

| # | Build | Done when |
| --- | --- | --- |
| 1 | Folders and setup. Load and clean the CSVs, add weather and holidays, make 4 charts from 2024 and 2025: demand by hour, by month, against temperature, and holiday effect | A small report shows date range, missing hours and duplicates, and each cleaning choice is written down |
| 2 | Features, folds and baseline | Tests prove no feature uses future data, and we know the baseline and official scores on the folds |
| 3 | Train, lightly tune and compare the models | One table per question compares all models on the folds, and we picked one with a reason |
| 4 | Retrain the chosen models on 2024 and 2025, test once on 2026, show feature importance | Results are saved, win or lose. No tuning after this |
| 5 | Streamlit page and README | A new person can run it from the README |

### Steps for each milestone

Each milestone has its own folder in `docs/` and in `reports/`:

| File | What is in it |
| --- | --- |
| `docs/m<number>/plan.md` | The plan, before any code |
| `docs/m<number>/review.md` | What was built, and the review |
| `reports/m<number>/report.md` | The simple story, at most 2 pages |
| `reports/m<number>/details.md` | Before and after tables, step-by-step explanations, long tables |
| `reports/m<number>/charts/` | The charts used in the report |

1. **Plan** (`plan.md`): what and why, what I will get, new ML ideas in one or two sentences each, and yes/no checks. No code yet. **STOP** until I approve.
2. **Build:** only what the plan says. Run the tests.
3. **Report** (`report.md` and `details.md`): both made by a script. Order of `report.md`: what we wanted, what we did, what we found (charts), problems, what is next.
4. **Review** (`review.md`): run everything again first, then write it in this order:
   1. **Checklist** at the top: a table with "What we needed", "Done?" (✅ or ❌, with a short result such as "17 passed") and "Where to see it". Simple words, at most 10 rows. Mark ✅ only if it was checked by running it again.
   2. **Result:** one line, "ready for approval" or what must be fixed first.
   3. **Problems and open points.**
   4. **Three questions** to test my understanding, with the answers at the bottom of the file.
   5. **My questions:** a table with date, question and simple answer. When I ask you to add a question, add it to that milestone's table. Never delete old ones.
   6. **Details** at the end: files built, how to run, changes from the plan, and the full checks with proof (including a check of section 6).

   **STOP** until I approve, then commit to git.

**Status:** [x] 1  [x] 2  [x] 3  [x] 4  [ ] 5

## 9. Folders

```
CLAUDE.md
README.md
HOW_TO_RUN.md       # the app, step by step
requirements.txt    # only what the app needs
requirements-full.txt  # everything: app, training, tests
LICENSE             # MIT
.streamlit/         # look of the app
app.py              # Streamlit
my_params.json      # my own settings to try, never overwritten by a script
data/
  raw/              # CSV files, not in git
  processed/        # cleaned data, not in git
src/                # load.py, explore.py, features.py, train.py, stack.py, evaluate.py, compare.py, try_params.py,
                    # final_test.py, final_report.py, extra_compare.py
tests/
docs/
  VERSION2_IDEAS.md
  m1/               # plan.md, review.md
  m2/ ... m5/       # same files
reports/
  m1/
    report.md       # simple story, read this first
    details.md      # everything else
    charts/         # by_hour.png, by_month.png, vs_temperature.png, holiday_effect.png
  m2/ ... m5/       # same layout
                    # m3 also has choices.json, best_params.json, all_params.csv, my_tries.csv;
                    # "_wide" in a name = result of the wide search, before the fine search
```

Create a milestone's folders only when that milestone starts.

**Tools:** Python, pandas, scikit-learn, LightGBM, XGBoost, CatBoost, Streamlit, pytest. Use a fixed random seed.

## 10. Limits to state in the README

- The target is Duke Energy's area, not all of North or South Carolina.
- Training covers only two summers and two winters.
- Some EIA values are missing or wrong.
- The official forecast may use fresher information, so we may not beat it.
- Our weather forecast is about two days old, to avoid using the future.

## 11. Sources

- EIA-930 data: https://www.eia.gov/electricity/930-content/about.html
- Open-Meteo Previous Runs: https://open-meteo.com/en/docs/previous-runs-api
- Python holidays library: https://pypi.org/project/holidays/
