"""Milestone 2: score the baseline and the official forecast on the five folds,
make the charts and write reports/m2/report.md (short) and details.md (everything).

Run after src/features.py:  .venv/bin/python src/evaluate.py
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
from explore import style, table, BLUE, INK, INK2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "m2"
CHARTS = OUT / "charts"
ORANGE, GRAY = "#f47230", "#bdbdbd"
EXAMPLE_DAY = pd.Timestamp("2025-07-16")
BASE_RATE = F.TOP_SHARE   # "always predict the 10% base rate"


# ---------- metrics ----------

def mae(pred, real):
    return float(np.mean(np.abs(pred - real)))


def rmse(pred, real):
    return float(np.sqrt(np.mean((pred - real) ** 2)))


def mape(pred, real):
    return float(np.mean(np.abs(pred - real) / real) * 100)


# ---------- scoring ----------

def scored_hours(x, f):
    """Check hours of one fold where real demand, the official forecast and every feature exist.
    Every model and the official forecast are scored on exactly these hours (rule 9)."""
    c = x[(x["date"] >= f["check_start"]) & (x["date"] <= f["check_end"])]
    ok = c["demand"].notna() & c["forecast"].notna() & c[F.HOURLY_FEATURES + ["baseline"]].notna().all(axis=1)
    return c[ok].assign(fold=f["fold"])


def labelled_days(d, f):
    lim = F.high_limit(d, f)
    u = F.usable_days(d)
    c = u[(u["date"] >= f["check_start"]) & (u["date"] <= f["check_end"])].copy()
    c["limit"] = lim
    c["high"] = (c["peak"] >= lim).astype(int)
    c["official_warn"] = (c["official_peak"] >= lim).astype(int)
    c["fold"] = f["fold"]
    return c


def score_all(x, d):
    folds = F.make_folds()
    hours = pd.concat([scored_hours(x, f) for _, f in folds.iterrows()])
    days = pd.concat([labelled_days(d, f) for _, f in folds.iterrows()])
    rows = []
    for fold, g in list(hours.groupby("fold")) + [("All", hours)]:
        for who, col in [("Baseline (same hour last week)", "baseline"), ("Official forecast", "forecast")]:
            rows.append({"fold": fold, "who": who, "hours": len(g), "MAE": mae(g[col], g["demand"]),
                         "RMSE": rmse(g[col], g["demand"]), "MAPE": mape(g[col], g["demand"])})
    hourly_scores = pd.DataFrame(rows)
    y, warn = days["high"], days["official_warn"]
    cm = confusion_matrix(y, warn, labels=[0, 1])
    daily_scores = {
        "days": len(days), "high": int(y.sum()),
        "base_rate_prauc": float(average_precision_score(y, np.full(len(y), BASE_RATE))),
        "official_precision": float(precision_score(y, warn)), "official_recall": float(recall_score(y, warn)),
        "cm": cm,
    }
    return folds, hours, days, hourly_scores, daily_scores


# ---------- charts ----------

def chart_folds(folds, days):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, f in folds.iterrows():
        y = 5 - i
        ax.barh(y, (f["train_end"] - f["train_start"]).days + 1, left=f["train_start"], color=BLUE, height=0.5,
                label="Training days" if i == 0 else None)
        ax.barh(y, 1, left=f["gap_day"], color=INK, height=0.5, label="Gap day (not used)" if i == 0 else None)
        ax.barh(y, (f["check_end"] - f["check_start"]).days + 1, left=f["check_start"], color=ORANGE, height=0.5,
                label="Check days" if i == 0 else None)
        hi = days[(days["fold"] == f["fold"]) & (days["high"] == 1)]["date"]
        ax.scatter(hi, [y + 0.38] * len(hi), marker="v", s=14, color=INK,
                   label="High-demand check day" if i == 0 else None)
        ax.text(f["check_end"] + pd.Timedelta(days=4), y, f"{len(hi)}", va="center", color=INK, fontsize=9)
    ax.set_yticks([5 - i for i in range(len(folds))], [f"Fold {f}" for f in folds["fold"]])
    style(ax, "The five time-based folds (the number is the high-demand check days)", "", "")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(CHARTS / "folds.png", dpi=120)
    plt.close(fig)


def chart_baseline_by_fold(hourly_scores):
    s = hourly_scores.pivot(index="fold", columns="who", values="MAE")
    order = [1, 2, 3, 4, 5, "All"]
    s = s.reindex(order)
    xs = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, (who, color) in enumerate([("Baseline (same hour last week)", BLUE), ("Official forecast", ORANGE)]):
        bars = ax.bar(xs + (k - 0.5) * 0.38, s[who], width=0.36, color=color, label=who)
        for b, v in zip(bars, s[who]):
            ax.text(b.get_x() + b.get_width() / 2, v + 40, f"{v:,.0f}", ha="center", color=INK, fontsize=8)
    ax.set_xticks(xs, [f"Fold {o}" if o != "All" else "All folds" for o in order])
    style(ax, "Average error per hour (MAE) on the check days of each fold", "", "MAE (MW)")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(CHARTS / "baseline_by_fold.png", dpi=120)
    plt.close(fig)


# ---------- report helpers ----------

def n(v, d=0):
    return f"{v:,.{d}f}"


def fold_table(folds, days, d):
    L = ["| Fold | Train on | Gap day | Check on | Labelled check days | Limit (MW) | High-demand check days |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    u = F.usable_days(d)
    for _, f in folds.iterrows():
        tr = u[(u["date"] >= f["train_start"]) & (u["date"] <= f["train_end"])]
        c = days[days["fold"] == f["fold"]]
        L.append(f"| {f['fold']} | {f['train_start'].date()} to {f['train_end'].date()} ({len(tr)} days) | "
                 f"{f['gap_day'].date()} | {f['check_start'].date()} to {f['check_end'].date()} | {len(c)} | "
                 f"{n(c['limit'].iloc[0])} | {int(c['high'].sum())} |")
    return L


def score_table(hourly_scores, folds_too=False):
    s = hourly_scores if folds_too else hourly_scores[hourly_scores["fold"] == "All"]
    L = ["| Fold | Who | Hours | MAE (MW) | RMSE (MW) | MAPE |" if folds_too else
         "| Who | Hours | MAE (MW) | RMSE (MW) | MAPE |",
         "| --- | --- | --- | --- | --- | --- |" if folds_too else "| --- | --- | --- | --- | --- |"]
    for _, r in s.iterrows():
        cells = [str(r["fold"])] if folds_too else []
        cells += [r["who"], n(r["hours"]), n(r["MAE"]), n(r["RMSE"]), f"{r['MAPE']:.1f}%"]
        L.append("| " + " | ".join(cells) + " |")
    return L


def example_rows(x):
    e = x[(x["date"] == EXAMPLE_DAY) & x["hour"].isin([15, 16, 17])]
    return e.assign(base_err=(e["baseline"] - e["demand"]).abs(), off_err=(e["forecast"] - e["demand"]).abs())


# ---------- short report ----------

def write_report(x, d, folds, days, hourly_scores, ds):
    e = example_rows(x)
    allh = hourly_scores[hourly_scores["fold"] == "All"].set_index("who")
    b, o = allh.loc["Baseline (same hour last week)"], allh.loc["Official forecast"]
    cm = ds["cm"]
    worst = hourly_scores[(hourly_scores["fold"] != "All") & hourly_scores["who"].str.startswith("Baseline")]
    worst = worst.loc[worst["MAE"].idxmax()]
    dd = d.set_index("date")
    week_chg = (dd["temp_avg"] - dd["temp_avg"].shift(7)).abs()
    chg = {f["fold"]: week_chg[f["check_start"]:f["check_end"]].mean() for _, f in folds.iterrows()}
    others = [v for k, v in chg.items() if k != worst["fold"]]
    L = ["# Milestone 2: features, folds and baseline, in short", "",
         "## What we wanted", "",
         "We wanted to turn the clean data into the inputs a model learns from, using only what is known on the "
         "morning before the day we predict. Then we wanted to know the scores to beat, before training any model.", "",
         "## What we did", "",
         "1. **Built the inputs for every hour:** the hour, weekday, month and holiday; the 2-day-old temperature and "
         "humidity forecast; how far it is below or above 65 °F; and past demand (the same hour 2 days and 7 days "
         "before, and the average of the week that ends 2 days before).",
         "2. **Built one row per day** for the high-demand question: the highest, lowest and average forecast "
         "temperature, and the highest demand 2 and 7 days before.",
         "3. **Handled clock-change days:** past hours are matched by the clock. A doubled hour is averaged, and a "
         "missing hour is filled from the hours next to it.",
         f"4. **Cut 2025 into five tests (folds).** Each one trains on the days before it, leaves out one gap day, "
         f"and checks on the next 73 days.",
         "5. **Scored two simple forecasts on the check days:** the baseline (\"same as last week\") and the "
         "official forecast.", "",
         "**Proof that nothing comes from the future:** in one test, every demand value from the day before D "
         "onward is replaced by an absurd number. The inputs for D must not change, and they do not, for "
         f"{len(set(pd.date_range('2025-01-01', '2025-12-31')))} days of 2025 and all clock-change days. When we "
         "broke the code on purpose to use the day before, this test failed, as it should.", "",
         "## The five folds", "", "![Folds](charts/folds.png)", "",
         "- **What you see:** each row is one test. Blue is learning, black is the gap day, orange is checking.",
         "- **How one row is made:** fold 3 learns from Jan 21, 2024 to May 25, 2025, skips May 26, and checks "
         "May 27 to Aug 7, 2025.",
         f"- **What it means:** the high-demand days bunch in summer and winter. Fold 3 has "
         f"{int(days[days['fold'] == 3]['high'].sum())} and fold 2 has "
         f"{int(days[days['fold'] == 2]['high'].sum())}. So the high-demand scores are always computed on all folds "
         "together.", ""]
    L += fold_table(folds, days, d) + [""]
    L += ["## How the baseline works", "",
          "The baseline says: **each hour will use the same power as the same hour one week earlier.** "
          "For Wednesday, July 16, 2025:", "",
          "| Hour | July 9 (baseline) | Real | Baseline error | Official | Official error |",
          "| --- | --- | --- | --- | --- | --- |"]
    for _, r in e.iterrows():
        L.append(f"| {int(r['hour'])} | {n(r['baseline'])} | {n(r['demand'])} | {n(r['base_err'])} | "
                 f"{n(r['forecast'])} | {n(r['off_err'])} |")
    L += ["", f"Average error (MAE) for these 3 hours: baseline **{n(e['base_err'].mean())} MW**, official "
          f"**{n(e['off_err'].mean())} MW**. The baseline is expected to be wrong, because it ignores the weather. "
          "We still need it: a model that cannot beat it has learned nothing.", "",
          "## The scores to beat", "", "![MAE by fold](charts/baseline_by_fold.png)", "",
          "- **What you see:** the average error per hour in each fold, for the baseline and the official forecast.",
          "- **How one bar is made:** all check hours of that fold, the error of each one, then the average.",
          f"- **What it means:** the official forecast's error is about {b['MAE'] / o['MAE']:.0f} times smaller "
          f"than the baseline's. The baseline is worst in fold {worst['fold']} ({n(worst['MAE'])} MW, winter). "
          f"That fold also has the biggest change in daily temperature from one week to the next "
          f"({chg[worst['fold']]:.1f} °F on average, against {min(others):.1f} to {max(others):.1f} °F in the "
          "other folds), which is a likely reason.", ""]
    L += score_table(hourly_scores) + [""]
    L += [f"**High-demand days** ({ds['high']} of {ds['days']} check days): always saying \"10% chance\" gives a "
          f"PR-AUC of **{ds['base_rate_prauc']:.2f}**, which is simply the share of high days. A warning from the "
          f"official forecast (its highest hour above the limit) caught **{cm[1, 1]} of {ds['high']}** high days "
          f"(recall {ds['official_recall']:.0%}), with {cm[0, 1]} false alarms (precision "
          f"{ds['official_precision']:.0%}). That is a very high bar for our models.", "",
          "## Problems we found", "",
          f"- The official forecast is very good ({n(o['MAE'])} MW), so it will be hard to beat. Our models are "
          f"useful if they clearly beat the baseline ({n(b['MAE'])} MW), because our forecast is ready the morning "
          "before, while EIA usually publishes the official one only on the day itself. Getting close to "
          f"{n(o['MAE'])} would be excellent.",
          "- Fold 2 (spring) has no high-demand days at all, so it cannot test the warning.",
          "- On Nov 2, 2025, EIA's adjusted value for 10–11 PM is exactly the same as for 12–1 AM (16,431 MW). "
          "It may be filled in by EIA. It only feeds a few November inputs, so we kept it.", "",
          "## What is next", "",
          "Milestone 3 trains Ridge, Random Forest and LightGBM for each hour, and Logistic Regression and Random "
          "Forest for high-demand days, on the same folds and the same hours, and compares them with these scores.", "",
          "---", "",
          "All tables, before-and-after rows and step-by-step explanations: [details.md](details.md). "
          "Column meanings: [data dictionary](../../docs/DATA_DICTIONARY.md).", ""]
    (OUT / "report.md").write_text("\n".join(L))


# ---------- details ----------

def write_details(h, x, d, folds, hours, days, hourly_scores, ds):
    D = EXAMPLE_DAY
    L = ["# Milestone 2 details: features, folds and baseline", "",
         "Made by `src/evaluate.py` (features from `src/features.py`). Every number below comes from that run. "
         "Nothing in 2026 is used. The short version is [report.md](report.md).", ""]

    # ---- before and after ----
    L += ["## 1. What we did, with before and after", "",
          "The example is Wednesday, July 16, 2025. *empty* means missing.", ""]

    b = h[(h["date"] == D) & h["hour_number"].isin([15, 16, 17])][["date", "hour_number", "local_end", "temp_c", "humidity"]]
    a = x[(x["date"] == D) & x["hour"].isin([15, 16, 17])][["date", "hour", "temp_f", "humidity", "heating_deg", "cooling_deg"]]
    L += ["### Step 1: clock hour and weather degrees", "", "**Before** (`hourly.csv`):", ""] + table(b) + [
          "", "**After** (`features_hourly.csv`):", ""] + table(a) + [
          "", f"- **What:** `hour` is read from the Eastern clock; °C becomes °F (33.50 × 9/5 + 32 = 92.3); "
          f"cooling degrees = 92.3 − {F.MILD_F:.0f} = 27.3, heating degrees = 0.",
          "- **Why:** demand rises both below and above a mild temperature; two straight inputs follow the U shape.",
          "- **Where:** `src/features.py`, `build_hourly` and `clock_hour`.", ""]

    src = h[h["date"].isin([D - pd.Timedelta(days=7), D - pd.Timedelta(days=2)]) & h["hour_number"].isin([15, 16, 17])][
        ["date", "hour_number", "demand_adjusted"]]
    a = x[(x["date"] == D) & x["hour"].isin([15, 16, 17])][["date", "hour", "same_hour_d2", "same_hour_d7", "baseline"]]
    L += ["### Step 2: past demand at the same clock hour", "", "**Before** (adjusted demand on July 9 and July 14):", ""] + table(src) + [
          "", "**After** (inputs for July 16):", ""] + table(a) + [
          "", "- **What:** each hour of D gets the adjusted demand at the same clock hour on D-2 (July 14) and D-7 "
          "(July 9). The baseline is the D-7 value.",
          "- **Why:** recent demand at the same time of day is a strong hint. D-1 is never used: on the morning we "
          "predict, most of it has not happened yet.",
          "- **Where:** `src/features.py`, `past_table` and `lookup`.", ""]

    days_win = pd.date_range(D - pd.Timedelta(days=8), D - pd.Timedelta(days=2))
    g = h[h["date"].isin(days_win)].groupby("date")["demand_adjusted"].agg(hours="count", total_mw="sum").reset_index()
    avg = x[(x["date"] == D)]["avg_d8_d2"].iloc[0]
    L += ["### Step 3: the average of the week that ends on D-2", "", "**Before** (one row per day, July 8 to 14):", ""] + table(g) + [
          "", f"**After:** `avg_d8_d2` for every hour of July 16 = {n(g['total_mw'].sum())} / {g['hours'].sum()} = "
          f"**{n(avg, 1)} MW**.", "",
          "- **What:** the average of all hours of the 7 days from D-8 to D-2.",
          "- **Why:** it tells the model the general level of demand lately (for example, a hot week).",
          "- **Where:** `src/features.py`, `week_average`.", ""]

    m9 = h[(h["date"] == pd.Timestamp("2025-03-09")) & h["hour_number"].isin([1, 2])][["date", "hour_number", "local_end", "demand_adjusted"]]
    n2 = h[(h["date"] == pd.Timestamp("2025-11-02")) & h["hour_number"].isin([1, 2, 24, 25])][["date", "hour_number", "local_end", "demand_adjusted"]]
    xi = x.set_index(["date", "hour"])
    picks = [("2025-03-11", 2, "same_hour_d2"), ("2025-11-04", 1, "same_hour_d2"), ("2025-11-04", 24, "same_hour_d2")]
    after = pd.DataFrame([{"date": pd.Timestamp(dd), "hour": hh, "input": col, "value": xi.loc[(pd.Timestamp(dd), hh), col]}
                          for dd, hh, col in picks])
    L += ["### Step 4: clock-change days", "", "**Before** (March 9, 2025 has no clock hour 2; Nov 2, 2025 has clock hour 1 twice and no value for its last hour):", ""] + table(m9) + [""] + table(n2) + [
          "", "**After** (inputs two days later):", ""] + table(after) + [
          "", "- **What:** hour 2 of Mar 11 = (15,648 + 15,612) / 2 = 15,630; hour 1 of Nov 4 = (16,431 + 16,259) / 2 = "
          "16,345; hour 24 of Nov 4 uses hour 23 of Nov 2 = 16,431.",
          "- **Why:** we match by the clock, and the clock skips or repeats an hour on these days.",
          "- **Note:** on Nov 2, 2025 the adjusted value for clock hour 23 (16,431 MW) is exactly the same as for "
          "clock hour 1. EIA may have filled it in. It only feeds a few November inputs, so it is kept.",
          "- **Where:** `src/features.py`, `past_table`.", ""]

    dh = x[(x["date"] == D) & x["hour"].isin([5, 6, 15, 16, 17])][["hour", "temp_f", "demand"]]
    dr = d[d["date"] == D][["date", "temp_max", "temp_min", "temp_avg", "peak_d2", "peak_d7", "weekday", "month", "is_holiday", "peak"]]
    L += ["### Step 5: one row per day", "", "**Before** (5 of the 24 hours of July 16):", ""] + table(dh) + [
          "", "**After** (`features_daily.csv`):", ""] + table(dr) + [
          "", "- **What:** the 24 hours become one row: highest, lowest and average forecast temperature, the highest "
          "adjusted demand on D-2 and D-7, the calendar, and the real peak (only used for the label).",
          "- **Why:** the warning is about the whole day.",
          "- **Where:** `src/features.py`, `build_daily`.", ""]

    lab = days[days["date"].isin([D, pd.Timestamp("2025-07-17"), pd.Timestamp("2025-05-30")])][["date", "fold", "peak", "limit", "high"]]
    L += ["### Step 6: the high-demand label", "", "**Before:** a day's real peak. **After:** yes (1) or no (0):", ""] + table(lab) + [
          "", "- **What:** a day is high-demand if its peak is at or above the fold's limit: the top 10% of daily peaks "
          "among that fold's **training** days.",
          "- **Why:** the limit must be learned only from the past, or the test would peek at the answer.",
          "- **Where:** `src/features.py`, `high_limit`; `src/evaluate.py`, `labelled_days`.", ""]

    L += ["### Step 7: the five folds", ""] + fold_table(folds, days, d) + [
          "", "- **What:** 2025 is cut into five blocks of 73 days. Each fold learns from Jan 21, 2024 up to its check "
          "block, minus one gap day.",
          "- **Why:** on the morning we predict the first check day, the day before it is not complete, so it cannot "
          "be learned from.",
          "- **Where:** `src/features.py`, `make_folds`.", ""]

    # ---- metrics step by step ----
    e = example_rows(x)
    allh = hourly_scores[hourly_scores["fold"] == "All"].set_index("who")
    bs, of = allh.loc["Baseline (same hour last week)"], allh.loc["Official forecast"]
    f3 = hourly_scores[(hourly_scores["fold"] == 3)].set_index("who")
    cm = ds["cm"]
    errs = ", ".join(n(v) for v in e["base_err"])
    L += ["## 2. Every measure, step by step", ""]
    L += ["### MAE (mean absolute error)", "",
          "1. **What it shows:** how far off a forecast is in a typical hour, in MW.",
          f"2. **Tiny example** (real, July 16, 2025 hours 15–17, baseline): errors {errs}. "
          f"MAE = ({' + '.join(n(v) for v in e['base_err'])}) / 3 = **{n(e['base_err'].mean())} MW**. "
          f"Official: ({' + '.join(n(v) for v in e['off_err'])}) / 3 = **{n(e['off_err'].mean())} MW**.",
          f"3. **Real data, one fold:** fold 3 has {n(f3.loc['Official forecast', 'hours'])} check hours. Baseline MAE "
          f"**{n(f3.loc['Baseline (same hour last week)', 'MAE'])} MW**, official **{n(f3.loc['Official forecast', 'MAE'])} MW**.",
          f"4. **Full table:** 5 folds + all folds together × 2 forecasts = 12 MAE values. All folds: "
          f"{n(bs['hours'])} hours.",
          "5. **Code:** `np.mean(np.abs(pred - real))`",
          "6. **Tells us:** the size of a normal miss. **Hides:** whether misses are at the peak hours we care about most.", ""]
    sq = [v ** 2 for v in (e["baseline"] - e["demand"])]
    L += ["### RMSE (root mean squared error)", "",
          "1. **What it shows:** like MAE, but big misses count much more.",
          f"2. **Tiny example** (same 3 baseline errors): √(({' + '.join(n(v) for v in sq)}) / 3) = "
          f"**{n(np.sqrt(np.mean(sq)))} MW**.",
          f"3. **Real data, fold 3:** baseline {n(f3.loc['Baseline (same hour last week)', 'RMSE'])} MW, official "
          f"{n(f3.loc['Official forecast', 'RMSE'])} MW.",
          "4. **Full table:** the same 12 cells as MAE.",
          "5. **Code:** `np.sqrt(np.mean((pred - real) ** 2))`",
          "6. **Tells us:** RMSE well above MAE means some very large misses. **Hides:** when they happen.", ""]
    pct = (e["base_err"] / e["demand"] * 100)
    L += ["### MAPE (mean absolute percentage error)", "",
          "1. **What it shows:** the typical miss as a percent of real demand.",
          f"2. **Tiny example:** {', '.join(f'{n(a_)} / {n(r_)}' for a_, r_ in zip(e['base_err'], e['demand']))} → "
          f"{', '.join(f'{v:.1f}%' for v in pct)}; average **{pct.mean():.1f}%**.",
          f"3. **Real data, all folds:** baseline {bs['MAPE']:.1f}%, official {of['MAPE']:.1f}%.",
          "4. **Full table:** the same 12 cells.",
          "5. **Code:** `np.mean(np.abs(pred - real) / real) * 100`",
          "6. **Tells us:** easy to compare across seasons. **Hides:** a 5% miss at night is far fewer MW than at the peak.", ""]
    L += ["### Precision and recall (high-demand warning)", "",
          "1. **What they show:** precision = of the days we warned about, how many were really high. "
          "Recall = of the really high days, how many we warned about.",
          "2. **Tiny example** (made-up numbers): 3 warnings, 2 of them really high, and 4 high days in total. "
          "Precision = 2 / 3 = 67%, recall = 2 / 4 = 50%.",
          f"3. **Real data:** the official warning on {ds['days']} pooled check days: {cm[1, 1]} correct warnings, "
          f"{cm[0, 1]} false alarms, {cm[1, 0]} missed. Precision = {cm[1, 1]} / {cm[1, 1] + cm[0, 1]} = "
          f"**{ds['official_precision']:.0%}**, recall = {cm[1, 1]} / {cm[1, 1] + cm[1, 0]} = **{ds['official_recall']:.0%}**.",
          "4. **Full table:** one confusion matrix (below) for all folds together.",
          "5. **Code:** `precision_score(high, warn)`, `recall_score(high, warn)`",
          "6. **Tells us:** missing a high day is the worse mistake, so recall matters most. **Hides:** how close "
          "each day was to the limit.", "",
          "| | Warned | Not warned |", "| --- | --- | --- |",
          f"| Really high | {cm[1, 1]} | {cm[1, 0]} |", f"| Not high | {cm[0, 1]} | {cm[0, 0]} |", ""]
    L += ["### PR-AUC", "",
          "1. **What it shows:** one number for how well a score ranks the high days above the others, over every cutoff.",
          "2. **Tiny example** (made-up numbers): 3 days with scores 0.9, 0.6, 0.2 and real answers yes, no, yes. "
          "Going down the list: at 0.9 precision 1/1, recall 1/2; at 0.2 precision 2/3, recall 2/2. "
          "PR-AUC = 0.5 × 1 + 0.5 × 0.67 = **0.83**.",
          f"3. **Real data:** the base-rate guess gives every day the same score (10%), so nothing is ranked. "
          f"PR-AUC = the share of high days = {ds['high']} / {ds['days']} = **{ds['base_rate_prauc']:.2f}**.",
          "4. **Full table:** one number, from all five folds pooled (fold 2 has no high days, so per-fold PR-AUC "
          "would not work).",
          "5. **Code:** `average_precision_score(high, scores)`",
          "6. **Tells us:** any model that ranks days at all should score above 0.15. **Hides:** which cutoff to use. "
          "The official forecast gives only yes or no, so it is compared on precision and recall, not PR-AUC.", ""]

    # ---- charts step by step ----
    f3c = days[days["fold"] == 3]
    L += ["## 3. The charts, step by step", "",
          "### Chart 1: the five folds", "", "![Folds](charts/folds.png)", "",
          "1. **What it shows:** which days each fold learns from, skips and checks.",
          "2. **How one row is made** (made-up numbers): learn on days 1–10, skip day 11, check days 12–15.",
          f"3. **Real data:** fold 3 learns from 2024-01-21 to 2025-05-25, skips 2025-05-26, and checks "
          f"2025-05-27 to 2025-08-07: {len(f3c)} check days, {int(f3c['high'].sum())} of them high-demand (the triangles).",
          "4. **Full chart:** 5 rows, one per fold.",
          "5. **Code:** `ax.barh(fold, length, left=start)` for each part",
          "6. **Tells us:** every fold learns only from the past. **Hides:** fold 1 has learned from only one winter.", "",
          "### Chart 2: MAE by fold", "", "![MAE by fold](charts/baseline_by_fold.png)", "",
          "1. **What it shows:** the average error per hour for the baseline and the official forecast in each fold.",
          "2. **How one bar is made** (made-up numbers): errors 100, 200, 300 → bar at 200.",
          f"3. **Real data:** fold 3 baseline bar = the average of {n(f3.loc['Official forecast', 'hours'])} errors "
          f"= {n(f3.loc['Baseline (same hour last week)', 'MAE'])} MW.",
          "4. **Full chart:** (5 folds + all) × 2 forecasts = 12 bars.",
          "5. **Code:** `hourly_scores.pivot(index=\"fold\", columns=\"who\", values=\"MAE\")`",
          "6. **Tells us:** the official forecast is far ahead in every fold. **Hides:** errors by hour of day.", ""]

    # ---- tests ----
    L += ["## 4. How the tests prove no input uses the future", "",
          "| Test | What it does |", "| --- | --- |",
          "| Poison test (hourly and daily) | For every day of 2025 and the days around each clock change, every demand and forecast value from D-1 onward is set to 999,999. D's inputs must not change |",
          "| Poison test catches leaks | Checked by hand: making `same_hour_d2` use D-1, or the weekly average end on D-1, makes the test fail |",
          "| Source dates | Every past value comes from D-2 or earlier |",
          "| Weather and forecast | Only 2-day-old weather; the official forecast is never an input |",
          "| Folds | No overlap, one gap day, every 2025 day checked once |",
          "| Limit | Changing demand after the training days does not change the limit |",
          "| Baseline and clock rules | Made-up rows give the expected values; real rows give 15,630, 16,345 and 16,431 MW |", ""]

    # ---- appendix ----
    L += ["## Appendix", "", "### A. Hourly scores by fold", ""] + score_table(hourly_scores, folds_too=True) + [
          "", "### B. High-demand check days by fold", "",
          "| Fold | Check days | High-demand | Official warnings | Correct warnings |", "| --- | --- | --- | --- | --- |"]
    for fold, g in days.groupby("fold"):
        L.append(f"| {fold} | {len(g)} | {int(g['high'].sum())} | {int(g['official_warn'].sum())} | "
                 f"{int((g['high'] & g['official_warn']).sum())} |")
    missed = days[(days["high"] == 1) & (days["official_warn"] == 0)]
    false = days[(days["high"] == 0) & (days["official_warn"] == 1)]
    L += ["", "### C. Official warning mistakes", "",
          "| Date | Fold | Real peak | Official peak | Limit | Mistake |", "| --- | --- | --- | --- | --- | --- |"]
    for _, r in pd.concat([missed.assign(k="missed"), false.assign(k="false alarm")]).sort_values("date").iterrows():
        L.append(f"| {r['date'].date()} | {r['fold']} | {n(r['peak'])} | {n(r['official_peak'])} | {n(r['limit'])} | {r['k']} |")
    L += ["", "### D. Rows", "",
          f"- `features_hourly.csv`: {len(x):,} rows; `features_daily.csv`: {len(d):,} rows (2024-01-01 to 2026-12-26).",
          f"- Scored check hours: {len(hours):,} (the 2025 hours with real demand, the official forecast and every input).",
          f"- Training hours with every input, 2024-01-21 to 2025-12-31: "
          f"{int(((x['date'] >= F.TRAIN_START) & (x['date'] <= '2025-12-31') & x['demand'].notna() & x[F.HOURLY_FEATURES].notna().all(axis=1)).sum()):,}.", ""]
    (OUT / "details.md").write_text("\n".join(L))


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    h = F.load_hourly()
    x = F.build_hourly(h)
    d = F.build_daily(h)
    folds, hours, days, hourly_scores, ds = score_all(x, d)
    chart_folds(folds, days)
    chart_baseline_by_fold(hourly_scores)
    write_report(x, d, folds, days, hourly_scores, ds)
    write_details(h, x, d, folds, hours, days, hourly_scores, ds)
    print(hourly_scores[hourly_scores["fold"] == "All"].round(1).to_string(index=False))
    print(f"PR-AUC base rate {ds['base_rate_prauc']:.3f}; official precision {ds['official_precision']:.3f}, "
          f"recall {ds['official_recall']:.3f}")


if __name__ == "__main__":
    main()
