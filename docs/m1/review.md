# Milestone 1: Review

## Checklist

Everything below was run again on 2026-12-27: `src/explore.py`, all tests and the checksums.

| What we needed | Done? | Where to see it |
| --- | --- | --- |
| The six raw files moved to `data/raw/`, unchanged | ✅ 6 of 6 checksums match | `reports/m1/raw_checksums.sha256` |
| The three Duke areas added up hour by hour, with an hour left empty if any area is missing | ✅ 78,552 area rows → 26,184 hours | `reports/m1/report.md`, "What we did" |
| A 0 MW official forecast treated as missing | ✅ 1,104 area-hours | `details.md` step 4 |
| Clock-change days keep every hour (23 or 25) | ✅ 6 of 6 days | `details.md` appendix B |
| Weather is only the 2-day-old forecast, complete from Jan 20, 2024 | ✅ 0 hours missing after that | `details.md` appendix C |
| Four charts, from 2024 and 2025 only | ✅ 4 charts | `reports/m1/charts/` |
| A short report and a details file, in the order CLAUDE.md asks | ✅ about 1,050 words, 4 tables | `reports/m1/report.md`, `details.md` |
| **Done when:** date range, missing hours, duplicates and every cleaning choice written down | ✅ 0 duplicates, 74 hours without demand | `details.md` appendices A to C and G |
| Every processed file and column explained | ✅ 3 files, 20 column rows | `docs/DATA_DICTIONARY.md` |
| All tests pass | ✅ 17 passed | `.venv/bin/python -m pytest` |

## Result

**Ready for approval.**

## Problems and open points

- In our files, the three areas are always missing together (0 hours with only some areas missing). So the "total left empty" rule is shown on a day where all three are missing, and it is tested with made-up rows.
- Each holiday bar is based on only one or two days, and weather makes the bars noisy. Milestone 3 will show whether the holiday flag really helps the models.
- Milestone 2 must decide how to match hour 25 on the November clock-change day.

## Three questions to test your understanding

1. In the holiday chart, Veterans Day shows a rise of +11.5%. Using appendix F, why should we not believe that holidays raise demand?
2. Why do we join weather on UTC time, but read the hour for the by-hour chart from the Eastern clock?
3. Why can't we fill January 1–20, 2024 with `_previous_day1` weather, even though it exists?

The answers are at the bottom of this file.

## My questions

| Date | Question | Answer |
| --- | --- | --- |
| 2026-12-27 | What does "2024-2025" mean in the demand by hour chart? | The chart uses every day from Jan 1, 2024 to Dec 31, 2025, both years together. Each point is an average over all those days in one season. Only Nov 2, 2025 is left out, because it has no real demand. That leaves 17,519 hours and 730 days. 2026 is kept out because it is saved for the final test. |
| 2026-12-27 | What are the three Duke areas? | Three grid areas run by Duke Energy: `DUK` around Charlotte (61.9% of the power), `CPLE` around Raleigh (35.4%) and `CPLW` around Asheville (2.7%). Each is a "balancing authority", which keeps supply and demand equal in its area at every moment. We add the three together and predict that total. |
| 2026-12-27 | What is a 2-day-ahead forecast? | The temperature a weather model predicted for an hour, from a run made about 48 hours before it. On the morning before day D, this forecast already exists, so the model can really use it. A 1-day-ahead forecast for tomorrow evening is only made this evening, which is too late. |
| 2026-12-27 | Why can only 710 of 731 days be used? | 731 days in 2024 and 2025, minus 20 days (Jan 1 to 20, 2024) with no weather forecast yet, minus 1 day (Nov 2, 2025, a clock change) with no real demand: 731 − 20 − 1 = 710. |
| 2026-12-27 | Why do some holidays show more power use? | Weather is a likely reason. We compare a holiday with the same weekday a week before and after. If the holiday was colder, more heating raises demand. On all 6 dates where demand rose by more than 10%, the holiday was colder, by 12.5 °F on average. For example, Veterans Day 2025 averaged 37.9 °F against 55.2 °F on its comparison days, and demand was 24.1% higher. |

---

## Details

### Files built

| File | What it does |
| --- | --- |
| `src/load.py` | Reads the six CSVs (only the needed columns), keeps the three areas, turns a 0 forecast into missing, adds the areas hour by hour, downloads weather and adds holidays. It writes three files to `data/processed/`: `hourly.csv` (the main table), `area_hourly.csv` (one row per area and hour) and `weather_cities.csv` (a saved copy of the download, so reruns give the same weather) |
| `src/explore.py` | Makes the four charts in `reports/m1/charts/` (2024–2025 only) and writes `reports/m1/report.md` (short story, at most 2 pages) and `reports/m1/details.md` (everything) |
| `tests/test_load.py` | 17 tests: made-up examples for each rule (totals, zeros, weather weights, holiday comparisons and directions, clock hour), plus checks on the real files |
| `docs/DATA_DICTIONARY.md` | What each file in `data/processed/` contains, what one row means, row counts, where it comes from and what uses it; every column with its meaning, unit, a July 16, 2025 example and when it can be empty; a diagram from raw to processed files |
| `reports/m1/raw_checksums.sha256` | The checksums of the six CSVs, taken before the move |
| `requirements.txt`, `.gitignore`, `.venv/` | Setup |

### How to run

1. `.venv/bin/python src/load.py` (about 3 minutes, mostly the weather download).
2. `.venv/bin/python src/explore.py` (about 5 seconds).
3. `.venv/bin/python -m pytest`.

### Results (all from `reports/m1/details.md`)

- There are 26,184 hours, from Jan 1, 2024 to Dec 26, 2026, with no duplicates.
- Real demand is missing for 74 hours, on three days: Nov 2, 2025, Nov 1, 2026 and Dec 26, 2026.
- **710 of the 731 days in 2024–2025 can be used for training.** That is 731 − 20 (no weather before Jan 21, 2024) − 1 (Nov 2, 2025).
- The weather weights are DUK 61.9%, CPLE 35.4% and CPLW 2.7%.
- Peaks: winter peaks at 7–8 AM (24.9 GW) and summer at 4–5 PM (29.1 GW). July and January are the highest months.
- Demand against temperature is a U. It is lowest at 60–65 °F (16.4 GW).
- Holidays: 43 holiday days are marked. Only 4 of 14 holidays were lower in both years (New Year's Day, Good Friday, Independence Day, Thanksgiving). Washington's Birthday was higher in both years, and the other 9 changed direction.
  - On all 6 dates where demand rose by more than 10%, the holiday was colder than its comparison days (12.5 °F on average), so weather is a likely reason. Holidays may lower demand, but weather hides the effect, so we keep the flag and let the model decide.

### Changes from the plan

- **Weather gap:** there is no weather for Jan 1–20, 2024. You approved starting the training days on Jan 21.
- **Second script:** the charts and report are made by `src/explore.py`.
- **Extra file:** `area_hourly.csv`, with one row per area and hour.
- **Longer download:** weather is downloaded to Dec 27 UTC, so it covers the last hours of Dec 26 in Eastern time.
- **New folders (your request):**
  - `docs/m1/plan.md` and `review.md`, split from `docs/m1.md`;
  - `reports/m1/report.md` and `reports/m1/charts/`;
  - the checksums moved to `reports/m1/`;
  - the long report renamed to `details.md`, and a new short `report.md` added;
  - a new `docs/DATA_DICTIONARY.md`, linked from the short report.
- **New report order (your request):** sources, the three areas, six before-and-after steps, why 710 of 731 days, the charts in six steps each, summary, appendix.
- **Two tables in the short report (your request):** how the data was put together (stack 1,586,209 → 78,552 rows, add up → 26,184 hours, join weather and holidays) and what was cleaned (5 problems). You allowed up to 6 tables for this report.
- **Fourth chart (your request):** holiday effect, with its rules tested. The appendix lists every holiday date with its temperatures.
- **Clock hour in the by-hour chart:** it now uses the Eastern clock hour, not `Hour Number`. On the March clock-change day, `Hour Number` 2 ends at 3:00 AM, so the two differ.
- **New review layout (your request):** this file now follows the order in CLAUDE.md section 8, step 4.

### Full checks with proof

| # | Check | Result | Proof |
| --- | --- | --- | --- |
| 1 | Files in `data/raw/`, same checksums | Pass | `sha256sum -c reports/m1/raw_checksums.sha256` gives 6 × OK. No CSVs are left in the main folder |
| 2 | Total missing if any area is missing | Pass | Tests `test_total_missing_if_one_area_value_missing` and `..._row_absent`. Report step 3 |
| 3 | 25 / 23 distinct UTC hours | Pass | Test passes. Appendix B shows 23/23 and 25/25 for all six days |
| 4 | Forecast 0 stored as missing | Pass | Test passes. Report step 4: CPLE 0 and CPLW 0 become *empty*, and so does the total |
| 5 | Weather complete from 2024-01-20 12:00 UTC, no `_previous_day1` | Pass | Appendix C: "after that: 0". Test passes |
| 6 | Charts use 2024–2025 only | Pass | All four charts use `training_only`. Holiday comparison days outside 2024–2025 are skipped (3 dates, shown in appendix F) |
| 7 | All tests pass | Pass | `17 passed` |
| 8 | **Done when:** the report shows date range, missing hours, duplicates and every cleaning choice | Pass | `reports/m1/details.md`, appendices A–C and G |
| 9 | Report order matches CLAUDE.md section 8; short report at most 2 pages | Pass | `details.md`: headings 1–6, then the appendix. `report.md`: 6 parts, about 1,050 words, 4 tables (6 allowed) |
| 10 | Every chart explained as section 2 asks | Pass | `details.md`: steps 1–6 per chart. `report.md`: 3 parts per chart |
| 11 | Data dictionary covers every processed file and column, from the real files | Pass | 3 files and 20 column rows. Row counts and empty counts match the files (for example `hourly.csv`: 26,184 rows, `demand` empty 74 times) |

### Section 6 rules

- **Rule 1:** 2026 is never charted or scored. It appears only in step 4, to show the zero-forecast rule on real rows, which is checking for missing values. The weather weights come from 2024–2025 only.
- **Rule 7:** only `_previous_day2` weather is downloaded.
- **Rule 8:** no demand value was changed. Only the 2026 forecast zeros were set to missing.
- **Rules 2–5 and 9** (folds, cutoff, scores) start in milestone 2.

**Must fix:** none. **Can wait:** none.

---

## Answers to the three questions

1. Veterans Day was −1.0% in 2024 but +24.1% in 2025, so the holiday does not push demand the same way each year. In 2025 the holiday averaged 37.9 °F against 55.2 °F on its comparison days. The extra demand is more likely from heating on a cold day than from the holiday.
2. UTC never repeats or skips an hour, so matching on it pairs each demand hour with exactly one weather hour. For the by-hour chart we want the time people live by: 5 PM should mean 5 PM on the clock. `Hour Number` drifts from the clock on clock-change days.
3. `_previous_day1` for 6 PM tomorrow is made at 6 PM today, but we predict in the morning. Training with it would teach the model to use weather it will never have in real use. Its test scores would look better than real life.
