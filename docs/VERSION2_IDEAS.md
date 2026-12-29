# Predicting Tomorrow's Electricity Demand in the Carolinas with Traditional Machine Learning

This file is the project overview and the working guide. Claude Code reads it at the start of every session.

## 1. The project in short

Each morning, predict electricity demand in Duke Energy's Carolinas area (North and South Carolina) for every hour of **tomorrow**, and warn if tomorrow will be a very high-demand day. Compare traditional ML models, pick the best, and put it in a live web app that updates daily.

**Main question:** using only what is known this morning, can we come close to or beat the utility's own forecast?

**Main user:** the energy manager of a large building or campus, who pays more when demand is high and has no forecasting team. They open the app in the morning to decide whether to cut or shift power use tomorrow.

**Other users:** small electricity suppliers (how much to buy), battery owners (when to charge), grid analysts (does the official forecast look right?).

These users are an assumption. Check it with a real energy manager, such as a campus facilities office.

**The worse mistake is missing a high-demand day.** A false alarm costs little. So favor recall, but watch precision, because too many false alarms make people stop trusting the app.

## 2. How to work with me

- Work on **one milestone at a time** (section 9) and follow the steps in section 10. Stop where it says STOP.
- Explain ML choices in plain, simple language. I am learning these topics. Prefer a chart or small table over long text.
- Never invent numbers. Every result in the README must come from code that ran.
- If data or an API does not match this file, tell me. Do not guess or silently work around it.
- Do not add deep learning. This project is about traditional ML.
- Do not use 2026 for charts, choices or model scores until milestone 7. Loading it and checking for missing or duplicate rows is fine.

## 3. Current status

- [x] All six EIA files downloaded (now in the main folder)
- [ ] Files moved to `data/raw/`
- [ ] Weather and holidays (milestone 1)
- [ ] EIA API key (milestone 8)
- [ ] `EIA930_BALANCE_2026_Jul_Dec.csv` downloaded again in January 2027, before milestone 7

| File | Used for |
| --- | --- |
| `EIA930_BALANCE_2024_Jan_Jun.csv` | Training |
| `EIA930_BALANCE_2024_Jul_Dec.csv` | Training |
| `EIA930_BALANCE_2025_Jan_Jun.csv` | Training |
| `EIA930_BALANCE_2025_Jul_Dec.csv` | Training |
| `EIA930_BALANCE_2026_Jan_Jun.csv` | Test |
| `EIA930_BALANCE_2026_Jul_Dec.csv` | Test (December is not complete yet) |

They belong in `data/raw/`. Never edit or rename raw files, and keep them out of git.

## 4. Data

### Region: which rows to use

EIA has no "Carolina state" total. It reports by grid operator, and its Carolinas region (`CAR`) has these. Shares are of the region's reported demand in the July to December 2026 file:

| Code | Operator | Share | Use |
| --- | --- | --- | --- |
| `DUK` | Duke Energy Carolinas | 48% | **Yes** |
| `CPLE` | Duke Energy Progress East | 27% | **Yes** |
| `CPLW` | Duke Energy Progress West | 2% | **Yes** |
| `SC` | Santee Cooper | 11% | Not at first: about 18 days of demand missing, plus sudden false drops |
| `SCEG` | Dominion Energy South Carolina | 11% | Not at first: about 7 days of demand missing |
| `YAD` | Yadkin | none | No: it has no demand values |

**Target = `DUK` + `CPLE` + `CPLW`, added hour by hour.** Do the same with their forecasts to get the official forecast.

- If any of the three is missing in an hour, the total is missing. Never add only two.
- Always say "Duke Energy's Carolinas area", not "all of North Carolina" or "all of the Carolinas". The area crosses the state line, and parts of both states are served by others.
- **Duke combines its two Carolinas utilities on January 1, 2027.** The three codes may change or merge in EIA's data. Using their total protects us, but the daily job must check which codes exist and stop with a clear error if they changed.

### Demand history: EIA-930 balance files

Checked in `EIA930_BALANCE_2026_Jul_Dec.csv` (2026-07-01 to 2026-12-26). Check the other files too.

- 65 columns, 60 operators. Keep only the three codes above.
- Columns: `Balancing Authority`, `Data Date` (MM/DD/YYYY), `Hour Number`, `Local Time at End of Hour`, `UTC Time at End of Hour`, `Demand Forecast (MW)`, `Demand (MW)`, `Demand (MW) (Imputed)`, `Demand (MW) (Adjusted)`.
- `Adjusted` is raw demand with some gaps filled by EIA. **Use `Adjusted` for past-demand features, but train on and score only hours where raw `Demand (MW)` exists for all three.** EIA can fill gaps with the official forecast itself, which would make that forecast look perfect.
- **November 1, 2026 (clock change):** raw demand and forecast are missing all day for all three. Look for the same problem on other clock-change days.
- **The last day, December 26, has no demand yet.** It was not published when the file was downloaded.
- **July 25, 2026, hours 2 to 8:** the `CPLE` forecast is far too low (about 1,600 to 2,600 against real demand near 6,000). Keep it, since it is what was published, but report the official forecast's error with and without those hours.
- Times are **hour ending**: 1:00 means midnight to 1:00. The last hour of a day is stamped 12:00 AM of the next date, so use `Data Date` for the day.
- The March clock change gives a 23-hour day and November gives a 25-hour day (`Hour Number` reaches 25). Join tables on **UTC**; build calendar features from **Eastern local time**.
- Numbers may contain commas. Parse them safely.

### Daily updates: EIA API v2

- Base: `https://api.eia.gov/v2/electricity/rto/region-data/data/`
- Expected filters: respondents `DUK`, `CPLE`, `CPLW`; type `D` (demand) and `DF` (day-ahead forecast). Confirm them against the API's own metadata.
- At most 5,000 rows per request, so use `offset` to page.
- The key goes in `.env` as `EIA_API_KEY`. Never commit it.

### Weather: Open-Meteo Previous Runs API

- `https://previous-runs-api.open-meteo.com/v1/forecast`, no key, non-commercial use only, most models start January 2024.
- Variables: `temperature_2m_previous_day2`, `relative_humidity_2m_previous_day2`. Test one small request first to confirm names and date options, that January 2024 has values, and that **tomorrow's** hours have values (the live app needs them). If not, stop and tell me.
- Start with a few cities: Charlotte, Greensboro and Greenville SC (`DUK`), Raleigh and Wilmington (`CPLE`), Asheville (`CPLW`). Combine them with fixed weights based on each operator's share of training demand.

### Holidays

- The Python `holidays` library, US with North Carolina. Check where South Carolina differs.

## 5. Two traps to avoid

### Trap 1: weather from the future

`_previous_day1` means "predicted 24 hours before that hour". For 6 PM tomorrow, that forecast is made at 6 PM **today**, which we do not have this morning.

| Variable | Made for 6 PM tomorrow at | Safe this morning? |
| --- | --- | --- |
| `_previous_day1` | 6 PM today | No, leaks the future |
| `_previous_day2` | 6 PM yesterday | Yes |

**Use `_previous_day2` for every hour**, in training and in the live app. Never train on actual observed weather.

### Trap 2: the official forecast arrives late on EIA

EIA normally publishes the forecast for a day around 10 to 11 AM **on that same day**. So:

- **Testing on history:** use the EIA forecast column. This is fine.
- **Live app:** EIA will not have tomorrow's official forecast in the morning, and we have not found another free public source for Duke. So show **our forecast only** for tomorrow, and add the official one to the comparison once EIA publishes it.
- Say this clearly in the app. Never fill the gap with something else.

## 6. Features

Call the day being predicted **D**. Today is D-1, and yesterday (D-2) is the last complete day.

| Group | Features |
| --- | --- |
| Time | Hour, weekday, month, holiday |
| Weather | Forecast temperature and humidity for D; heating and cooling degrees (demand rises in both cold and heat); lowest temperature of D |
| Past demand | Same hour on D-2, same hour on D-7, average of D-8 to D-2 |
| Day type | Cluster of D-2 |

- **Never use demand from D-1.** Most of it has not happened yet.
- Match past hours by local clock hour. Milestone 2 decides what to do when a clock change removes or repeats an hour.
- The first 8 days of January 2024 have no full past week, so leave them out of training.
- Leave day type out until milestone 6, which tests whether it helps.
- For linear models, one-hot encode hour, weekday and month.
- The high-demand model has one row per day: highest, lowest and average forecast temperature, highest and average demand on D-2 and D-7, calendar, day type.

**High-demand day:** its highest hour is in the top 10% of training days (about 73 of 731 days in 2024 and 2025). Label a day only if all its hours have raw demand; list the days left out.

**Peaks move with the season.** In the 2026 file, the highest hour of the day is mostly 5 to 6 PM in summer, but often 8 AM on cold days in November and December. So the "hours to avoid" must come from the hourly forecast, never from a fixed time. Check this again in the training data.

## 7. Models

| Question | Type | Models |
| --- | --- | --- |
| How much power each hour tomorrow? | Regression | Linear, Ridge, Lasso, KNN, SVR, Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM |
| Will tomorrow be very high demand? | Classification | Logistic Regression, Naive Bayes, KNN, SVM, Decision Tree, Random Forest, XGBoost |
| What types of days exist? | Clustering | K-Means, hierarchical, DBSCAN |
| Which readings look wrong? | Anomaly detection | Isolation Forest |

**Baselines:** same hour last week for hourly demand; always predicting the 10% base rate for high-demand days. Also turn the official hourly forecast into a warning (its highest hour is above the limit) and compare with that.

| ML topic | Where it is used |
| --- | --- |
| Data cleaning | Missing hours, wrong values, clock changes |
| Scaling and pipelines | Linear models, KNN, SVM/SVR, K-Means |
| PCA | Shrink a day's 24 values to 2, to plot day types |
| Cross-validation | Five time-based folds |
| Hyperparameter tuning | Grid search for small models, random search for boosting |
| Class imbalance | Class weights, choosing the warning cutoff |
| Bias and variance | Learning curves |
| Stacking | Combine the best models, check if it helps |
| Explaining the model | Feature importance, SHAP |

## 8. Rules for a fair test

1. **Train on 2024 and 2025. Test on 2026, once, at the end.**
2. Never shuffle. Each fold trains on the past and checks on the next period.
3. **Split by whole days**, so one day's hours never land in both sides.
4. Fit scaling, PCA, clusters and the top-10% limit **inside each training fold**. Use pipelines.
5. High-demand days bunch in certain seasons, so some folds may have few or none. Check the count per fold. Pool the predictions from all folds before computing PR-AUC.
6. Choose the warning cutoff from those pooled fold predictions, never from 2026.
7. scikit-learn's stacking classes do not accept `TimeSeriesSplit`. Build stacking by hand from the out-of-fold predictions.
8. Isolation Forest only **flags** readings for us to look at. In milestone 2 it may use all of 2024 and 2025, because nothing is changed automatically. Do not delete real heat-wave peaks; those are the days we care about.
9. Correct only clear errors, only in training rows and past-demand features. Never "fix" 2026 target values; list any excluded hours.
10. Compare all models and the official forecast on exactly the same hours.

| Task | Main measure | Also report |
| --- | --- | --- |
| Hourly demand | MAE in MWh | RMSE, MAPE, error by hour and season |
| High-demand day | PR-AUC | Precision, recall, confusion matrix |
| Day types | Silhouette score | Do the groups make sense to a person? |

Do not use accuracy for high-demand days: always saying "no" would score about 90%.

## 9. Milestones

### 1. Setup and data
- [ ] Project folders, virtual environment, `requirements.txt`, `.gitignore`, `.env.example`
- [ ] Load all six EIA files, keep `DUK`, `CPLE`, `CPLW`, build the total, save to SQLite
- [ ] Download weather and holidays

**Done when:** a report shows row counts, date range, missing hours and duplicates.

### 2. Clean and explore (2024 and 2025 only)
- [ ] Fix clock changes, missing hours and wrong values
- [ ] Flag strange readings with Isolation Forest
- [ ] Charts: demand by hour, by month, and against temperature

**Done when:** every cleaning choice is written down.

### 3. Features and baseline
- [ ] Build both feature tables, without day type
- [ ] Build the five time-based folds and count high-demand days in each
- [ ] Tests proving no feature uses data from after the morning of D-1
- [ ] Score the baseline and the official forecast on the training folds

**Done when:** leakage tests pass and we know the numbers to beat.

### 4. Hourly demand models
- [ ] Linear models first, then KNN and SVR, then trees and boosting
- [ ] Tune with the same folds; learning curves; stacking

**Done when:** one table compares every model on the same folds.

### 5. High-demand day models
- [ ] Train and tune the classifiers with class weights
- [ ] Choose the warning cutoff, favoring recall

**Done when:** we have a precision-recall chart and a chosen cutoff with a reason.

### 6. Day types
- [ ] Compare the three clustering methods and plot with PCA
- [ ] Test whether day type improves the models from milestones 4 and 5

**Done when:** we keep or drop the feature based on fold scores.

### 7. Final test on 2026
- [ ] Check that December 2026 is complete
- [ ] Freeze the models, retrain on all of 2024 and 2025, run on 2026 once
- [ ] Compare with the baseline and the official forecast
- [ ] SHAP and error by hour, season and day type

**Done when:** results are saved, whether we win or lose. No tuning after this.

### 8. App and daily run
- [ ] Retrain the chosen models, with the same settings, on all data including 2026 for live use
- [ ] FastAPI endpoints and Streamlit page
- [ ] Docker, and a GitHub Actions daily job
- [ ] Deploy with a public link

**Done when:** the app updates by itself for several days in a row.

### 9. README
- [ ] Results table, main charts, how to run, limits, and what did not work and why

## 10. Workflow for every milestone

Follow these steps in order. Files go in `docs/m<number>/`. Use plain, simple language and keep each file to about one page.

**Step 1: PRD.md, before any code**
- What we are doing and why
- Deliverables: the exact files, tables or charts I will get
- What is not included
- ML ideas used, each explained in one or two sentences
- Acceptance checks: a list that can be answered yes or no, including the milestone's "Done when"
- Questions or decisions for me

STOP. Wait for me to say "PRD approved".

**Step 2: Build**
- Build only what the PRD says. If the plan must change, ask me and update the PRD first.
- Write tests and run them.

**Step 3: IMPLEMENTATION.md**
- What was built, and what each file does
- How to run it
- Real results, from code that ran
- What changed from the PRD and why
- Problems found and what is still open

**Step 4: REVIEW.md**
- Run everything again. Do not rely on memory.
- Mark each acceptance check pass or fail, with proof (command output, number or chart)
- Check section 5 (traps) and section 8 (fair test rules)
- List problems as "must fix" or "can wait"
- Three questions I should be able to answer if I understood this milestone

Fix every "must fix" and review again.

STOP. Wait for me to say "milestone approved". Then tick the boxes in section 9, commit to git, and start the next PRD.

## 11. The app

- Tomorrow's 24-hour forecast
- Our earlier forecasts next to the official ones, once EIA publishes them
- High-demand warning with its probability, and the hours to avoid
- Main reasons behind the forecast
- Record of past forecasts against what really happened

**Daily job notes**

- Run after yesterday's demand is available, normally by 10 AM Eastern.
- GitHub Actions schedules use UTC by default and can start late. Record when each forecast was made.
- The runner is wiped after each job, so SQLite must be saved somewhere permanent. Decide where before building the job.
- Save every forecast **before** the real value is known, and never overwrite it.

## 12. Suggested folders

```
.
├── CLAUDE.md
├── README.md
├── requirements.txt
├── .env.example
├── data/
│   ├── raw/            # original files, not in git
│   └── demand.db       # SQLite
├── notebooks/          # exploring only
├── src/
│   ├── ingest.py       # EIA, weather, holidays
│   ├── clean.py
│   ├── features.py
│   ├── splits.py       # time-based folds
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py      # daily forecast
├── api/                # FastAPI
├── app/                # Streamlit
├── docs/               # m1/, m2/ ... PRD, IMPLEMENTATION, REVIEW
├── models/
├── reports/            # tables and charts
├── tests/
└── .github/workflows/
```

**Tools:** Python, pandas, scikit-learn, XGBoost, LightGBM, SHAP, SQLite, FastAPI, Streamlit, pytest, Docker, GitHub Actions. Use a fixed random seed.

## 13. Limitations to state in the README

- The target is Duke Energy's area, not all of North or South Carolina.
- Duke's utilities combine in January 2027, after our training data, so live data may change.
- Training covers only two summers and two winters.
- EIA publishes operator data as received, so some values are missing or wrong.
- The official forecast may use fresher or better information, so we may not beat it. Report the result either way.
- Our weather forecast is up to two days old, because of Trap 1.
- The free weather service is for non-commercial use only.

## 14. Sources

- About the EIA-930 data: https://www.eia.gov/electricity/930-content/about.html
- EIA API: https://www.eia.gov/opendata/documentation.php
- Open-Meteo Previous Runs: https://open-meteo.com/en/docs/previous-runs-api
- Duke Energy combination: https://www.wspa.com/news/duke-energy-announces-start-of-combined-electric-services-in-carolinas/

## 15. Milestone 4.1: a better high-demand warning (added 2026-12-27, not started)

Version 1 is finished: CatBoost, warning if our highest hour is at or above the limit. On 2026 it caught 54 of 69 high-demand days (78%), below our goal of 80%. On high days, our highest hour was 838 MW too low on average. These ideas could help:

| Idea | In simple words | Why |
| --- | --- | --- |
| Safety margin | Warn a bit earlier, for example at the limit minus some MW | Our highest hours are too low. It will also give more false alarms |
| Quantile loss | Train the model to aim a little high instead of at the middle | Missing a high day is the worse mistake |
| Monthly training | Train again every month with the newest days | From May 2026 on we were too low every month |
| Random Forest warning | Use the daily Random Forest as the warning | It caught 56 of 69 high days in 2026. That is only 2 more, so it can be luck |
| Better clues | New inputs, for example the coldest hour of the day or how fast the temperature changes | 5 days in 2026 had hours colder than any training hour |

**Rules for a fair test:**

- Choose the margin, the settings and the model only with data up to the end of 2026.
- 2026 has been seen, so it may be used for training and choosing, but **not** as the final test again.
- **Test once on 2027 data.** Write the plan before looking at any 2027 result.
- Section 4 says that Duke combines its two Carolinas utilities on January 1, 2027. Check first that `DUK`, `CPLE` and `CPLW` still exist in the EIA files and mean the same.
