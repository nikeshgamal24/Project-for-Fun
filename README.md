# Predicting tomorrow's electricity demand in the Carolinas

This project predicts how much electricity Duke Energy's Carolinas area will need in every hour of tomorrow, using only what is known this morning. It also warns if tomorrow will be a very high-demand day, so that the energy manager of a large building can plan to use less power at the right hours.

![The app, showing July 15, 2026](docs/m5/app.png)

## Main results

The model learned from 2024 and 2025. We tested it **once** on 2026, a year it had never seen.

| Who | Average error, all 358 days | Average error, same 332 days | High-demand days caught, same 332 days |
| --- | --- | --- | --- |
| Baseline (same hour last week) | 2,803 MW (13.4%) | 2,671 MW | – |
| **Our model (CatBoost)** | **890 MW (4.2%)** | 830 MW | 43 of 55 (78%) |
| Official forecast | – | 529 MW | 52 of 55 (95%) |

- **We do not beat the official forecast.** Our error is about 3 times smaller than the baseline's, but the official forecast is clearly better.
- **Our warning missed its goal.** On all 358 days it caught 54 of 69 high-demand days (78%). We wanted at least 80%.
- **When it warns, it is usually right:** 54 of 58 warnings (93%).

The official forecast is missing on 26 days, so we compare with it only on the other 332. A *high-demand day* has its highest hour at or above 31,276 MW, the top 10% of the training days.

## How it works

1. **Get the data:** hourly demand from the U.S. government (EIA), weather forecasts and holidays.
2. **Clean it:** add Duke Energy's three grid areas together and mark missing values.
3. **Make the inputs:** hour, weekday, month, holiday, the weather forecast made two days earlier, and the demand of past days. Never anything from the future.
4. **Train and choose:** we compared five kinds of models on five time periods of 2025. CatBoost, which builds many small decision trees one after another, was the best.
5. **Test once:** we trained it on 2024 and 2025, and forecast 2026 a single time. If its highest hour reaches the limit, we warn.

## Run the app

You need [Python](https://www.python.org/downloads/) 3.13 and [Git](https://git-scm.com/downloads). The forecasts are already saved in this project, so you do not need to download data or train anything.

```bash
git clone <address of this repository> electricity-demand
cd electricity-demand
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The page opens at http://localhost:8501. It shows past days of 2026. It is not a live forecast.

New to the terminal? [HOW_TO_RUN.md](HOW_TO_RUN.md) explains every step and common problems.

## Rebuild everything

This needs more packages, about 250 MB of data, and most of an hour. The search over all model settings took 43 minutes on our computer.

**1. Install all packages**

```bash
pip install -r requirements-full.txt
```

**2. Download the six EIA files** into `data/raw/`

```bash
mkdir -p data/raw
for part in 2024_Jan_Jun 2024_Jul_Dec 2025_Jan_Jun 2025_Jul_Dec 2026_Jan_Jun 2026_Jul_Dec; do
  curl -L -o data/raw/EIA930_BALANCE_$part.csv https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_$part.csv
done
```

**3. Run the steps in this order**

```bash
python src/load.py                       # clean the data and download the weather
python src/explore.py                    # charts of 2024 and 2025
python src/features.py                   # make the inputs
python src/evaluate.py                   # score the baseline and the official forecast
python src/train.py                      # train all models (the long step)
python src/compare.py                    # compare them
python src/final_test.py --rehearsal     # the final test, practiced on 2025
python src/final_report.py               # the 2026 report, from the saved forecasts
python src/extra_compare.py --rehearsal  # the other models, practiced on 2025
python src/extra_compare.py --report     # the report about the other models
python -m pytest                         # all tests
```

**Good to know**

- EIA corrects old data, and we downloaded the last file before December 2026 was complete. With new files, numbers can be a little different. Some scripts and tests then stop on purpose, because the text no longer matches the numbers.
- The 2026 test refuses to run again, because its results are saved. That is part of a fair test.

## Project folders

| Folder or file | What is in it |
| --- | --- |
| `app.py` | The web page |
| `src/` | The code for each step |
| `tests/` | Tests, for example that no input uses the future |
| `reports/` | The results of each milestone. Start with [the 2026 test](reports/m4/report.md) |
| `docs/` | Plans, reviews and the [data dictionary](docs/DATA_DICTIONARY.md) |
| `data/` | The raw and cleaned data. Not in git |

## What did not work, and why

| What we tried | What happened | Why, probably |
| --- | --- | --- |
| Average of three models, and stacking (a small model that mixes the others) | Not better than CatBoost alone. In 2026: 895 and 901 MW, against 890 MW | The models learned from the same data and make similar mistakes |
| A fine search for better CatBoost settings | 60 combinations, and none was at least 1% better | The first, wide search had already found good settings |
| SVM (a different kind of model) as a warning | Good in 2025: 44 of 54 high-demand days. In 2026 only 49 of 69, while our warning caught 54 | It learned from only 709 days, and 2026 was different |

The other models were compared on 2026 **after** the final test, only for learning. It changed no choice. More in [the comparison](reports/m4/comparison.md).

## Limits

- The area is Duke Energy's area, not all of North or South Carolina.
- We trained on only two summers and two winters. Five days in 2026 had hours with a colder forecast than any training hour.
- Some EIA values are missing or wrong.
- The official forecast may use fresher information than we do.
- Our weather forecast is about two days old, so that we never use the future.
- On high-demand days, our highest hour was 838 MW too low on average. That is why we miss some of them.

## Future work

A better warning is the next step: a safety margin, a model that aims a little high, training every month, a Random Forest warning, and better inputs. These must be tested on 2027 data, because we have already seen 2026. The ideas are in [VERSION2_IDEAS.md](docs/VERSION2_IDEAS.md).

## Sources and thanks

- **Electricity:** U.S. Energy Information Administration, [Form EIA-930](https://www.eia.gov/electricity/930-content/about.html), downloaded in December 2026.
- **Weather:** [Open-Meteo](https://open-meteo.com/) Previous Runs API, license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We averaged six cities. The free service is for non-commercial use only.
- **Holidays:** the Python library [holidays](https://pypi.org/project/holidays/).

Thank you to everyone who makes these free to use.

This is a student project. **Duke Energy did not make, check or approve it.** The code has an [MIT license](LICENSE). The data keep their own rules.
