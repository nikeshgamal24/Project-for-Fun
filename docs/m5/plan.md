# Milestone 5 plan: the app and the README

## What and why

We build one simple web page that shows our 2026 forecasts, and a README so that a new person can understand and run the project.

Nothing is trained or tested again. All results stay as they are. Milestone 4.1 (a better warning) is skipped for now and written down in `docs/VERSION2_IDEAS.md`.

**New idea, Streamlit:** a Python tool that turns a script into a web page. We write "show a chart here", and it does the rest.

## 1. The app

`app.py`, one page. It only **reads** three saved files in `reports/m4/`: the hourly forecasts, the daily warnings and the information about the test run. No training, no downloads, no writing.

### A drawing of the page

The numbers are the real ones for July 15, 2026.

```
┌──────────────────────────────────────────────────────────────────────┐
│  Tomorrow's electricity demand in Duke Energy's Carolinas area        │
│  ⓘ Past days of 2026, not a live forecast.                            │
│  This app shows what our model predicted for each day, using only     │
│  what was known the morning before, and what really happened.         │
├──────────────────────────────────────────────────────────────────────┤
│  Pick a day: [ 2026-07-15 ▾ ]                                         │
│  Or try:  [A day we caught] [A day we missed] [A false alarm]         │
│           [A normal day]                                              │
├──────────────────────────────────────────────────────────────────────┤
│  Wednesday, July 15, 2026                                             │
│  ┌───────────────────────────────┐  ┌───────────────────────────────┐ │
│  │ ⚠ HIGH-DEMAND DAY EXPECTED    │  │ Hours to avoid                │ │
│  │ Our highest hour is 615 MW    │  │ 3 PM to 7 PM                  │ │
│  │ above the limit of 31,276 MW  │  │ (highest 4 hours in a row)    │ │
│  └───────────────────────────────┘  └───────────────────────────────┘ │
│                                                                       │
│   MW                                                                  │
│   33,000 |                      __--^^--__        ── our forecast     │
│   31,276 |- - - - - - - - - -/- - - - - - \- -    ── official         │
│          |              __--               \__    ── real demand      │
│   17,000 |--------__--                            - - the limit       │
│          +---------------------------------------                     │
│           1 AM     6 AM     noon     6 PM   midnight                  │
│                                                                       │
│  What really happened                                                 │
│  ✔ The warning was right: it was a high-demand day (33,448 MW).       │
│  Average error:  ours 1,046 MW   |   official forecast 454 MW         │
├──────────────────────────────────────────────────────────────────────┤
│  How good is it?  (all of 2026)                                       │
│  Average error   High days caught     Warnings that were right        │
│  890 MW (4.2%)   54 of 69 (78%)       54 of 58 (93%)                  │
│  It missed 15 of 69 high-demand days. Our goal was to catch 80%.      │
│  The official forecast is better: 529 MW against our 830 MW on the    │
│  same 332 days.                                                       │
│  Data: EIA-930, Open-Meteo. Not made or approved by Duke Energy.      │
└──────────────────────────────────────────────────────────────────────┘
```

### How each part works

- **Warning:** "High-demand day expected" if our highest hour is at or above the limit, otherwise "Normal day expected". Below it: how many MW above or below the limit. Each has an icon and words, not only a color.
- **Hours to avoid:** we take every group of 4 hours in a row, average our forecast, and keep the highest group. Example with made-up numbers: hours 3 to 6 PM average 30,000 MW and hours 4 to 7 PM average 31,000 MW, so we show the second group.
  - Our data uses "hour ending": hour 16 means 3 PM to 4 PM. So hours 16 to 19 are shown as **3 PM to 7 PM**.
  - On a normal day the same box says "Highest hours (no need to act)". Otherwise the page would tell people to avoid hours every day.
- **Chart:** four lines, with a legend. If the official forecast is missing (January 17 to February 11), a message says so and the other lines stay.
- **What really happened:** one of four sentences: warned and high (right), warned and not high (false alarm), not warned and high (**missed**), not warned and not high (right).
- **How good is it?** The numbers are calculated from the saved files, not typed in. So they cannot be different from the report.

### Days without data

The calendar goes from January 1 to December 31, 2026. We have 358 days. The other 7 show a clear message and no chart:

| Day | Message |
| --- | --- |
| November 1 | "No real demand was published for this day (the clock changed). Please pick another day." |
| December 26 | "The real demand of this day was not published yet when we downloaded the data." |
| December 27 to 31 | "Our data ends on December 25, 2026." |

### The example days

Chosen by simple rules, not because they look nice:

| Button | Day | Rule | What you see |
| --- | --- | --- | --- |
| A day we caught | Wed, July 15 | Our example day since milestone 4 | 615 MW above the limit |
| A day we missed | Sat, January 31 | The missed day with the highest real demand | The real peak was 36,215 MW and we expected 30,267 MW. It also shows the message about the missing official forecast |
| A false alarm | Thu, January 15 | The false alarm furthest above the limit that has an official forecast | 907 MW above the limit, but the real peak was only 29,961 MW |
| A normal day | Wed, April 15 | Third Wednesday of April, like our July rule | 6,156 MW below the limit |

## 2. The README

For someone who has never seen the project. Short sentences, in this order:

1. **What it does,** in 2 sentences.
2. **A screenshot** of the app.
3. **Main results,** in one small table (below).
4. **How it works,** in 5 steps: get data, clean it, make inputs, train and choose on 2025, test once on 2026.
5. **How to run the app.**
6. **How to rebuild everything.**
7. **Project folders.**
8. **What did not work and why.**
9. **Limits.**
10. **Future work:** milestone 4.1.
11. **Sources and thanks.**

### The results table

| Who | Average error, all 358 days | Average error, same 332 days | High days caught, same 332 days |
| --- | --- | --- | --- |
| Baseline (same hour last week) | 2,803 MW (13.4%) | 2,671 MW | – |
| **Our model (CatBoost)** | **890 MW (4.2%)** | 830 MW | 43 of 55 (78%) |
| Official forecast | – | 529 MW | 52 of 55 (95%) |

Right below it, two clear sentences: **we do not beat the official forecast**, and **our warning missed its goal**: it caught 54 of 69 high days (78%), and we wanted at least 80%. The official forecast has no "358 days" number, because it is missing on 26 days.

### What did not work

| What | What happened |
| --- | --- |
| Average of three models, and stacking | Not better than CatBoost alone, in 2025 and in 2026 |
| Fine search for CatBoost | 60 combinations, and none was at least 1% better |
| SVM as a warning | Good in 2025 (44 of 54 high days), but in 2026 it caught only 49 of 69. Ours caught 54 |

The 2026 numbers of the other models come from the extra comparison. The README says that it was done after the final test and only for learning.

### Rebuilding everything: what the README must say honestly

- The six EIA files must be downloaded by hand and put in `data/raw/`.
- EIA corrects old data, and our last file was downloaded before December was complete. So **new files can give slightly different numbers**.
- The 2026 test refuses to run again, because the results are saved. Everything before it can be rebuilt, and the rehearsal on 2025 shows that the code works.
- The search over all settings took 43 minutes on this computer.

### Sources and thanks

- **U.S. Energy Information Administration, Form EIA-930:** public domain. EIA asks to be named with a date.
- **Open-Meteo:** weather, license CC BY 4.0, with a link to the license and a note that we averaged the cities. The free service is only for non-commercial use.
- **`holidays`:** the Python library.
- "This is a student project. **Duke Energy did not make, check or approve it.**"

## 3. Two small changes to the project

- **Two lists of packages.** `requirements.txt` gets only what the app needs (Streamlit and pandas). `requirements-full.txt` gets everything. Now the installed packages take 1.4 GB, and the free hosting would install all of them just to show a chart.
- **One old test.** `test_raw_files_unchanged` fails if the raw files are not there, as in a fresh copy. It will be skipped in that case. With the raw files it checks the same as before.

## 4. Before GitHub

What is in git today: **69 files, 3.5 MB** (2.8 MB of history). The biggest file is 1.2 MB. Raw data, `.venv` and `.env` were never in git, and I found no passwords or keys. I check all of this again at the end and show you the full list.

**One thing for you to decide: your email address.** It is inside all of your commits, and it becomes public with a public repository.

| Choice | Good | Bad |
| --- | --- | --- |
| **A.** Leave it | Nothing changes. The history shows that the code was saved before the 2026 test | Your email is public |
| **B.** Replace it with GitHub's private address in all commits | Your email stays private | Every commit gets a new number. Our reports name some of them (such as `d8e738b`), so I must add a small table "old number → new number", and one test must be changed |

I suggest **A** if this address may be public, and **B** if not. It must be decided before the first upload. Later is too late, because others may have copies.

## 5. What you need to do yourself

I cannot do these steps, because they need your accounts. **I will not publish or push anything without asking you.**

**GitHub**

1. Create an account on github.com, if you do not have one.
2. Decide A or B above. For B: turn on "Keep my email addresses private" in the email settings and give me the private address shown there.
3. Create a new, **empty, public** repository. Do not add a README or a license there.
4. Give me its address. After you say yes, I connect it. You do the upload yourself, because GitHub asks you to log in.
5. Choose a license, if you want others to reuse your code. Without one, they may read it but not reuse it. MIT is a common, simple choice.

**Streamlit Community Cloud** (free)

1. Go to share.streamlit.io and log in with GitHub.
2. Click "Create app". Choose the repository, the branch `main` and the file `app.py`.
3. In "Advanced settings", choose **Python 3.13**. It is what we use, but not the standard choice there. Changing it later means deleting the app and creating it again.
4. Click "Deploy" and open the link in a private window, to see it as a stranger does.
5. Send me the link, and I add it to the README.

## 6. What you will get

| File | What it is |
| --- | --- |
| `app.py` | The page |
| `README.md` | For new readers |
| `requirements.txt`, `requirements-full.txt` | Packages for the app, and for everything |
| `tests/test_app.py` | The tests of the app and the README numbers |
| `docs/m5/app.png` | The screenshot |
| `docs/m5/review.md` | The review, with the full file list |

**No `reports/m5/`.** This milestone has no new results, so I suggest that the README takes the place of the report.

## 7. Yes/no checks

**The app**

- [ ] It opens without errors.
- [ ] All 4 example buttons work and show the right kind of day.
- [ ] All 358 days work, including the short day in March.
- [ ] November 1 and the other 6 missing days show their message.
- [ ] A day without an official forecast says so.
- [ ] The app changes no file, and does not import our training code.

**The README**

- [ ] In a fresh folder with a new environment, I follow the README word by word, and the app opens.
- [ ] In the same fresh folder, the tests pass, or are skipped if they need the raw data.
- [ ] It says clearly that we do not beat the official forecast and that the warning missed its goal.

**The numbers**

- [ ] Every result in the app and the README is the same as in `reports/m4/`. A test compares them.
- [ ] No file with results has changed.

**Before GitHub**

- [ ] No raw data, `.venv`, passwords or files over 50 MB, also not in old commits.
- [ ] You have seen the list of files and the total size.
- [ ] Nothing was published or pushed.

**Not included:** live forecasts, new models, milestone 4.1, and publishing.

## 8. Questions for you

1. Your email address: **A** (leave it) or **B** (replace it)?
2. Is it fine to use the four example days above?
3. Is it fine to split the package list in two?
4. Is it fine to have no `reports/m5/`?
5. Do you want a license, for example MIT?

**Approved on 2026-12-27,** with these answers: 1. B, replace the email address just before the first upload. 2. Yes. 3. Yes. 4. Yes, no `reports/m5/`. 5. MIT.
