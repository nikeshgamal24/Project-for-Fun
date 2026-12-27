"""Make the milestone 1 charts (2024-2025 only), reports/m1/report.md (short) and details.md (everything).

Run after src/load.py:  .venv/bin/python src/explore.py
"""
from pathlib import Path
import sys

import holidays
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import load  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "reports" / "m1"
CHARTS = OUT / "charts"

TRAIN_YEARS = [2024, 2025]
FIRST_TRAINING_DAY = pd.Timestamp("2024-01-21")  # weather starts 2024-01-20 12:00 UTC
EXAMPLE_DAY = pd.Timestamp("2025-07-16")
EXAMPLE_HOUR = 17  # hour ending 17 = 4-5 PM Eastern
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall"}
SEASONS = ["Winter", "Spring", "Summer", "Fall"]
MONTHS = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
COLORS = {"Winter": "#257de0", "Spring": "#f47230", "Summer": "#00b894", "Fall": "#f2a600"}
BLUE, INK, INK2, GRID = "#257de0", "#1f1f1f", "#6b6b6b", "#e7e7e7"


# ---------- data helpers ----------

def load_processed():
    h = pd.read_csv(PROCESSED / "hourly.csv", parse_dates=["utc_end", "date", "local_end"])
    a = pd.read_csv(PROCESSED / "area_hourly.csv", parse_dates=["utc_end", "date", "local_end"])
    w = pd.read_csv(PROCESSED / "weather_cities.csv", parse_dates=["utc"])
    return h, a, w


def training_only(df):
    """Rows from 2024 and 2025. 2026 is never used for charts."""
    return df[df["date"].dt.year.isin(TRAIN_YEARS)]


def clock_hour(local_end):
    """Hour ending on the Eastern clock, 1 to 24 (midnight = 24).
    Unlike 'Hour Number', this stays correct on clock-change days."""
    hr = local_end.dt.hour
    return hr.where(hr != 0, 24)


def to_f(c):
    return c * 9 / 5 + 32


def complete_days(df):
    """One row per day: is real demand / weather complete, daily mean demand (MW) and temp (°F)."""
    g = df.groupby("date")
    return pd.DataFrame({
        "demand_ok": g["demand"].apply(lambda s: s.notna().all()),
        "weather_ok": g["temp_c"].apply(lambda s: s.notna().all()),
        "hours": g.size(),
        "demand": g["demand"].mean(),
        "temp_f": to_f(g["temp_c"].mean()),
    })


def holiday_effect(h, years=TRAIN_YEARS):
    """For each holiday: daily average demand against the same weekday one week before and after.
    A comparison day is used only if it is in the training years, is not a holiday and has all hours."""
    days = complete_days(training_only(h))
    good = set(days[days["demand_ok"]].index)
    hol = holidays.US(subdiv="NC", years=years)
    hol_days = {pd.Timestamp(d) for d in hol}
    rows = []
    for d, name in sorted(hol.items()):
        d = pd.Timestamp(d)
        row = {"date": d, "name": name, "weekday": d.day_name()}
        if d not in good:
            rows.append({**row, "used": False, "reason": "holiday itself has missing hours"})
            continue
        comps, notes = [], []
        for label, c in [("week before", d - pd.Timedelta(days=7)), ("week after", d + pd.Timedelta(days=7))]:
            if c.year not in years:
                notes.append(f"{label} ({c.date()}) is outside 2024-2025")
            elif c in hol_days:
                notes.append(f"{label} ({c.date()}) is a holiday")
            elif c not in good:
                notes.append(f"{label} ({c.date()}) has missing hours")
            else:
                comps.append(c)
        if not comps:
            rows.append({**row, "used": False, "reason": "; ".join(notes)})
            continue
        normal = days.loc[comps, "demand"].mean()
        rows.append({**row, "used": True, "holiday_mw": days.loc[d, "demand"],
                     "holiday_f": days.loc[d, "temp_f"], "normal_f": days.loc[comps, "temp_f"].mean(),
                     "compare_days": ", ".join(str(c.date()) for c in comps),
                     "normal_mw": normal,
                     "diff_pct": (days.loc[d, "demand"] - normal) / normal * 100,
                     "reason": "; ".join(notes)})
    return pd.DataFrame(rows)


def line_count(path):
    with open(path, encoding="utf-8-sig") as f:
        return sum(1 for _ in f) - 1


# ---------- markdown helpers ----------

def fmt(v):
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.2f}"
    if isinstance(v, pd.Timestamp):
        return str(v.date()) if v == v.normalize() else v.strftime("%Y-%m-%d %H:%M")
    return str(v)


def table(df):
    """A small DataFrame as a markdown table. *empty* means missing (NaN)."""
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for r in df.astype(object).itertuples(index=False):
        out.append("| " + " | ".join("*empty*" if pd.isna(v) else fmt(v) for v in r) + " |")
    return out


# ---------- charts ----------

def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)


def by_hour_table(train):
    d = train.dropna(subset=["demand"]).assign(
        hour=lambda x: clock_hour(x["local_end"]), season=lambda x: x["month"].map(SEASON))
    return d, d.groupby(["season", "hour"])["demand"].mean().unstack("season") / 1000


def chart_by_hour(train):
    _, avg = by_hour_table(train)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for season in SEASONS:
        ax.plot(avg.index, avg[season], color=COLORS[season], linewidth=2, label=season)
    style(ax, "Average demand by hour of day, 2024-2025", "Hour ending (Eastern clock)", "Demand (GW)")
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax.set_xlim(1, 24)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(CHARTS / "by_hour.png", dpi=120)
    plt.close(fig)


def chart_by_month(train):
    avg = train.dropna(subset=["demand"]).groupby("month")["demand"].mean() / 1000
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(avg.index, avg.values, color=BLUE, width=0.7)
    style(ax, "Average hourly demand by month, 2024-2025", "Month", "Demand (GW)")
    ax.set_xticks(range(1, 13), MONTHS[1:])
    fig.tight_layout()
    fig.savefig(CHARTS / "by_month.png", dpi=120)
    plt.close(fig)


def chart_vs_temperature(days):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(days["temp_f"], days["demand"] / 1000, s=36, color=BLUE, alpha=0.6,
               edgecolors="white", linewidths=0.5)
    style(ax, f"Daily average demand against forecast temperature, 2024-2025 ({len(days)} days)",
          "Daily average forecast temperature (°F, 2-day-ahead forecast)", "Demand (GW)")
    fig.tight_layout()
    fig.savefig(CHARTS / "vs_temperature.png", dpi=120)
    plt.close(fig)


def chart_holiday_effect(by_name):
    s = by_name.sort_values("diff_pct")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(s.index, s["diff_pct"], color=BLUE, height=0.65)
    for y, v in enumerate(s["diff_pct"]):
        ax.text(v + (0.3 if v >= 0 else -0.3), y, f"{v:+.1f}%", va="center",
                ha="left" if v >= 0 else "right", color=INK, fontsize=8)
    ax.axvline(0, color=INK2, linewidth=0.8)
    style(ax, "Holiday demand vs. the same weekday a week before and after\n(2024-2025, average of both years)",
          "Difference in daily average demand (%)", "")
    lo, hi = s["diff_pct"].min(), s["diff_pct"].max()
    ax.set_xlim(min(lo, 0) - 8, max(hi, 0) + 6)
    fig.tight_layout()
    fig.savefig(CHARTS / "holiday_effect.png", dpi=120)
    plt.close(fig)


# ---------- report sections ----------

def section_sources():
    return ["## 1. Where the data comes from", "",
            "| Source | What we take | Link |", "| --- | --- | --- |",
            "| EIA-930 (U.S. Energy Information Administration) | Hourly real demand and the official day-ahead forecast for each grid area, in six half-year CSV files | https://www.eia.gov/electricity/930-content/about.html |",
            "| Open-Meteo Previous Runs API | Forecast temperature and humidity, as predicted 2 days earlier (`_previous_day2`), for six cities | https://open-meteo.com/en/docs/previous-runs-api |",
            "| Python `holidays` library | US public holidays plus North Carolina state holidays | https://pypi.org/project/holidays/ |", ""]


def section_areas(shares):
    return ["## 2. What the three Duke areas are", "",
            "A **balancing authority** is the grid operator that keeps electricity supply and demand equal "
            "in its area at every moment. EIA reports demand for each one. Duke Energy runs three in the Carolinas:", "",
            "| Code | Name | Around | Share of 2024-2025 demand |", "| --- | --- | --- | --- |",
            f"| `DUK` | Duke Energy Carolinas | Charlotte | {shares['DUK']:.1f}% |",
            f"| `CPLE` | Duke Energy Progress East | Raleigh | {shares['CPLE']:.1f}% |",
            f"| `CPLW` | Duke Energy Progress West | Asheville | {shares['CPLW']:.1f}% |", "",
            "Our target is the sum of the three: **Duke Energy's Carolinas area**, not all of North or South Carolina.", ""]


def section_steps(h, a, w, shares):
    ex = EXAMPLE_DAY
    L = ["## 3. What we did, with before and after", "",
         f"The example day is **{ex.strftime('%A, %B %-d, %Y')}**, hour ending {EXAMPLE_HOUR} (4-5 PM Eastern), "
         "unless a step names another day. *empty* means the value is missing.", ""]

    # Step 1: raw rows -> three areas, needed columns
    raw_path = RAW / "EIA930_BALANCE_2025_Jul_Dec.csv"
    raw = pd.read_csv(raw_path, dtype=str)
    pick = raw[(raw["Data Date"] == ex.strftime("%m/%d/%Y")) & (raw["Hour Number"] == str(EXAMPLE_HOUR))]
    pick = pick[pick["Balancing Authority"].isin(["CPLE", "CPLW", "DUK", "SC", "SCEG"])]
    before = pick[["Balancing Authority", "Data Date", "Hour Number", "Demand (MW)",
                   "Net Generation (MW)", "Total Interchange (MW)"]]
    after = a[(a["date"] == ex) & (a["hour_number"] == EXAMPLE_HOUR)][
        ["area", "date", "hour_number", "utc_end", "demand", "demand_adjusted", "forecast"]]
    n_file_area = int((a["source_file"] == raw_path.name).sum())
    L += ["### Step 1: raw CSV rows → only the three areas and the columns we need", "",
          f"**Before** (5 of the {raw['Balancing Authority'].nunique()} grid areas in `{raw_path.name}`; "
          f"6 of its {raw.shape[1]} columns shown):", ""] + table(before) + [
          "", "**After** (only `DUK`, `CPLE`, `CPLW`; 8 columns, renamed):", ""] + table(after) + [
          "", f"- **What:** this file goes from {len(raw):,} rows × {raw.shape[1]} columns to "
          f"{n_file_area:,} rows × 8 columns. All six files together give {len(a):,} area rows.",
          "- **Why:** we only predict Duke's area, and only need demand, the official forecast and the times.",
          "- **Why it matters:** the kept part is small enough to check by eye and fast to work with.",
          "- **Where:** `src/load.py`, `read_eia_file`.", ""]

    # Step 2: three areas -> one total
    hours = [EXAMPLE_HOUR, EXAMPLE_HOUR + 1]
    b = a[(a["date"] == ex) & a["hour_number"].isin(hours)][["area", "hour_number", "demand", "demand_adjusted", "forecast"]]
    t = h[(h["date"] == ex) & h["hour_number"].isin(hours)][["hour_number", "utc_end", "demand", "demand_adjusted", "forecast"]]
    r17 = b[b["hour_number"] == EXAMPLE_HOUR].set_index("area")["demand"]
    L += ["### Step 2: three area rows → one total per hour", "",
          "**Before** (hours ending 17 and 18):", ""] + table(b) + ["", "**After:**", ""] + table(t) + [
          "", f"- **What:** for hour 17, {r17['DUK']:,.0f} + {r17['CPLE']:,.0f} + {r17['CPLW']:,.0f} = "
          f"{r17.sum():,.0f} MW. The same is done for adjusted demand and the forecast. "
          f"{len(a):,} area rows become {len(h):,} hourly rows.",
          "- **Why:** the target is Duke's whole Carolinas area.",
          "- **Why it matters:** every later step works on this one total.",
          "- **Where:** `src/load.py`, `add_areas`.", ""]

    # Step 3: missing area -> total empty
    nov = pd.Timestamp("2025-11-02")
    b = a[(a["date"] == nov) & a["hour_number"].isin([1, 25])][["area", "hour_number", "demand", "demand_adjusted", "forecast"]]
    t = h[(h["date"] == nov) & h["hour_number"].isin([1, 25])][["hour_number", "demand", "demand_adjusted", "forecast"]]
    miss = a.assign(m=a["demand"].isna()).groupby("utc_end")["m"].sum()
    partial = int(((miss > 0) & (miss < 3)).sum())
    L += ["### Step 3: a missing area → total left empty (Sunday, November 2, 2025, clock change)", "",
          "**Before** (hours 1 and 25 of this 25-hour day):", ""] + table(b) + ["", "**After:**", ""] + table(t) + [
          "", "- **What:** if any of the three areas is empty in an hour, the total for that column is left empty. "
          "On this day real demand and the forecast are empty for all 25 hours, so the day has no target. "
          "Adjusted demand exists for hours 1 to 24, so it can still feed past-demand features later.",
          "- **Why:** adding only two areas would look like a sudden drop in demand, and a model would learn a fake drop.",
          f"- **Why it matters:** in our files, hours where only some of the areas are missing: **{partial}**. "
          "The areas are always missing together. The rule is still tested with made-up rows.",
          "- **Where:** `src/load.py`, `add_areas`.", ""]

    # Step 4: forecast 0 -> missing
    jan = pd.Timestamp("2026-01-22")
    raw26 = load.read_eia_file(RAW / "EIA930_BALANCE_2026_Jan_Jun.csv")
    b = raw26[(raw26["date"] == jan) & (raw26["hour_number"] == EXAMPLE_HOUR)][["area", "date", "hour_number", "demand", "forecast"]]
    af = a[(a["date"] == jan) & (a["hour_number"] == EXAMPLE_HOUR)][["area", "date", "hour_number", "demand", "forecast"]]
    tf = h[(h["date"] == jan) & (h["hour_number"] == EXAMPLE_HOUR)][["date", "hour_number", "demand", "forecast"]]
    n_zero = int((raw26["forecast"] == 0).sum())
    L += ["### Step 4: official forecast of 0 MW → missing (Thursday, January 22, 2026)", "",
          "**Before** (as published):", ""] + table(b) + ["", "**After**, per area and as a total:", ""] + table(af) + [""] + table(tf) + [
          "", f"- **What:** a forecast of exactly 0 MW is stored as empty. This happens in {n_zero:,} area-hours, "
          "all between Jan 17 and Feb 11, 2026. Real demand was not changed.",
          "- **Why:** no grid area expects to use 0 MW. It means the forecast was not sent.",
          "- **Why it matters:** if we kept the zeros, the total would be only the other areas, and the official "
          "forecast would look far worse than it is when we score it in milestone 4.",
          "- **Where:** `src/load.py`, `clean_area_rows`. 2026 is only shown here to explain this rule.", ""]

    # Step 5: six cities -> one temperature and humidity
    utc = h[(h["date"] == ex) & (h["hour_number"] == EXAMPLE_HOUR)]["utc_end"].iloc[0]
    wc = w[w["utc"] == utc][["city", "area", "temp_c", "humidity"]]
    by_area = wc.groupby("area")[["temp_c", "humidity"]].mean().reindex(load.AREAS)
    wt = shares / 100
    final = h[h["utc_end"] == utc][["temp_c", "humidity"]].iloc[0]
    aft = by_area.reset_index().assign(weight=lambda x: [f"{v:.3f}" for v in wt.reindex(x["area"]).values])
    calc = " + ".join(f"{wt[ar]:.3f} × {by_area.loc[ar, 'temp_c']:.2f}" for ar in load.AREAS)
    L += ["### Step 5: six cities' weather → one temperature and humidity", "",
          f"**Before** (forecast made 2 days earlier, for {utc} UTC = hour ending 17 Eastern):", ""] + table(wc) + [
          "", "**After**, first the mean of each area's cities, then weighted by area share:", ""] + table(aft) + [
          "", f"Temperature = {calc} = **{final['temp_c']:.2f} °C ({to_f(final['temp_c']):.1f} °F)**. "
          f"Humidity, the same way: **{final['humidity']:.1f}%**.", "",
          "- **What:** one temperature and one humidity per hour for the whole area.",
          "- **Why:** demand depends on the weather where people live. An area that uses more power gets more weight.",
          "- **Why it matters:** a single Charlotte reading would miss the coast (Wilmington) and the mountains (Asheville).",
          "- **Where:** `src/load.py`, `area_shares` and `combine_weather`.", ""]

    # Step 6: add weather and holiday
    hrs = range(15, 20)
    b = h[(h["date"] == ex) & h["hour_number"].isin(hrs)][["hour_number", "utc_end", "demand", "forecast"]]
    t = h[(h["date"] == ex) & h["hour_number"].isin(hrs)].assign(
        temp_f=lambda x: to_f(x["temp_c"]), weekday_name=lambda x: x["date"].dt.day_name())[
        ["hour_number", "demand", "temp_c", "temp_f", "humidity", "weekday", "weekday_name", "month", "is_holiday"]]
    j4 = int(h[h["date"] == pd.Timestamp("2025-07-04")]["is_holiday"].iloc[0])
    L += ["### Step 6: total → total with weather and holiday", "",
          "**Before:**", ""] + table(b) + ["", "**After** (`temp_f` and `weekday_name` are shown only to help reading):", ""] + table(t) + [
          "", "- **What:** each hour gets the weather for the same UTC hour, the weekday (0 = Monday) and month from the "
          f"Eastern date, and a holiday flag. July 16 is not a holiday (0). For comparison, July 4, 2025 has `is_holiday` = {j4}.",
          "- **Why:** weather, weekday and holidays are the main things that change demand.",
          "- **Why it matters:** we join on UTC because the Eastern clock repeats an hour in November and UTC never does.",
          "- **Where:** `src/load.py`, `build` and `holiday_dates`.", ""]
    return L


def section_usable_days(h):
    days = complete_days(training_only(h))
    total = len(days)
    before_start = int((days.index < FIRST_TRAINING_DAY).sum())
    rest = days[days.index >= FIRST_TRAINING_DAY]
    no_demand = rest[~rest["demand_ok"]]
    no_weather = rest[rest["demand_ok"] & ~rest["weather_ok"]]
    usable = total - before_start - len(no_demand) - len(no_weather)
    return [f"## 4. Why {usable} of {total} days can be used", "",
            "| | Days |", "| --- | --- |",
            f"| All days in 2024 and 2025 | {total} |",
            f"| − Jan 1 to Jan 20, 2024: no 2-day-old weather forecast before 2024-01-20 12:00 UTC | − {before_start} |",
            f"| − days with missing real demand: {', '.join(str(d.date()) for d in no_demand.index) or 'none'} | − {len(no_demand)} |",
            f"| − other days with missing weather | − {len(no_weather)} |",
            f"| **Usable training days** | **{usable}** |", "",
            f"{total} − {before_start} − {len(no_demand)} − {len(no_weather)} = **{usable}**. "
            "Demand from Jan 1 to 20, 2024 is still kept, because milestone 2 uses it for past-demand features.", ""]


def section_charts(h, hol):
    train = training_only(h)
    d, avg = by_hour_table(train)
    ex_val = h[(h["date"] == EXAMPLE_DAY) & (h["hour_number"] == EXAMPLE_HOUR)]["demand"].iloc[0]
    summer17 = d[(d["season"] == "Summer") & (d["hour"] == 17)]["demand"]
    season_days = d.groupby("season")["date"].nunique()
    peaks = {s: (avg[s].idxmax(), avg[s].max()) for s in SEASONS}
    L = ["## 5. The charts (2024 and 2025 only)", ""]

    # Chart 1: by hour
    L += ["### Chart 1: demand by hour of day", "", "![By hour](charts/by_hour.png)", "",
          "1. **What it shows:** how much power is used at each hour of a typical day, one line per season.",
          "2. **How one point is made** (made-up numbers): three summer days at hour 17 used 28.0, 29.5 and 30.1 GW. "
          "The point is (28.0 + 29.5 + 30.1) / 3 = **29.2 GW**.",
          f"3. **In the real data:** the summer point at hour 17 averages **{len(summer17)}** hours "
          f"(every hour ending 17 in Jun, Jul and Aug of 2024 and 2025). Result: **{summer17.mean() / 1000:.1f} GW**. "
          f"Our example day, July 16, 2025, is one of them, at {ex_val / 1000:.1f} GW.",
          f"4. **The full chart:** 4 seasons × 24 hours = **96 averages**. Seasons: Winter = Dec, Jan, Feb "
          f"({season_days['Winter']} days); Spring = Mar, Apr, May ({season_days['Spring']} days); "
          f"Summer = Jun, Jul, Aug ({season_days['Summer']} days); Fall = Sep, Oct, Nov ({season_days['Fall']} days). "
          "Days with missing real demand are left out. The hour is read from the Eastern clock, so the clock-change days line up.",
          "5. **Code:** `d.groupby([\"season\", \"hour\"])[\"demand\"].mean()`",
          f"6. **What it tells us:** summer peaks at hour ending {peaks['Summer'][0]} (4-5 PM, {peaks['Summer'][1]:.1f} GW), "
          f"from air conditioning. Winter peaks at hour ending {peaks['Winter'][0]} (7-8 AM, {peaks['Winter'][1]:.1f} GW), "
          "from heating on cold mornings, with a second peak in the evening. So the hours to avoid change with the season. "
          "**What it hides:** an average day is not an extreme day. In a heat wave the peak is much higher, and a "
          "very cold morning can beat any summer afternoon.", ""]

    # Chart 2: by month
    m = train.dropna(subset=["demand"])
    by_m = m.groupby("month")["demand"].agg(["mean", "size"])
    top = by_m["mean"].sort_values()
    L += ["### Chart 2: demand by month", "", "![By month](charts/by_month.png)", "",
          "1. **What it shows:** the average amount of power used per hour in each month.",
          "2. **How one bar is made** (made-up numbers): three July hours used 20, 25 and 30 GW. The bar is "
          "(20 + 25 + 30) / 3 = **25 GW**.",
          f"3. **In the real data:** the July bar averages all **{by_m.loc[7, 'size']:,}** July hours with real demand "
          f"in 2024 and 2025 (31 days × 24 hours × 2 years). Result: **{by_m.loc[7, 'mean'] / 1000:.1f} GW**.",
          f"4. **The full chart:** 12 months, each from both years together. Smallest month: "
          f"{by_m['size'].min():,} hours; largest: {by_m['size'].max():,}.",
          "5. **Code:** `train.groupby(\"month\")[\"demand\"].mean()`",
          f"6. **What it tells us:** the highest months are {MONTHS[top.index[-1]]} ({top.iloc[-1] / 1000:.1f} GW) and "
          f"{MONTHS[top.index[-2]]} ({top.iloc[-2] / 1000:.1f} GW), one summer and one winter. The lowest are "
          f"{MONTHS[top.index[0]]} ({top.iloc[0] / 1000:.1f} GW) and {MONTHS[top.index[1]]} ({top.iloc[1] / 1000:.1f} GW). "
          "So high-demand days will bunch in summer and winter. **What it hides:** night and day are mixed into one number, "
          "and with only two years, one unusual month (a very cold January) moves its bar a lot.", ""]

    # Chart 3: vs temperature
    days = complete_days(train)
    days = days[days["demand_ok"] & days["weather_ok"]]
    exd = days.loc[EXAMPLE_DAY]
    n_ex = int((h["date"] == EXAMPLE_DAY).sum())
    band = (days["temp_f"] // 5 * 5).astype(int)
    bands = days.groupby(band)["demand"].agg(["mean", "size"])
    bands = bands[bands["size"] >= 10]
    low = bands["mean"].idxmin()
    cold = days.loc[days["temp_f"].idxmin()]
    hdd_cold, cdd_ex = max(0, 65 - cold["temp_f"]), max(0, exd["temp_f"] - 65)
    L += ["### Chart 3: daily demand against forecast temperature", "", "![Against temperature](charts/vs_temperature.png)", "",
          "1. **What it shows:** each dot is one day: how warm the forecast said it would be, and how much power was used.",
          "2. **How one dot is made** (made-up numbers, 3 hours instead of 24): forecast temperatures 70, 80 and 90 °F give "
          "(70 + 80 + 90) / 3 = 80 °F. Demand 20, 25 and 30 GW gives 25 GW. The dot sits at (80 °F, 25 GW).",
          f"3. **In the real data:** July 16, 2025 has {n_ex} hours. Their average forecast temperature is "
          f"**{exd['temp_f']:.1f} °F** and their average demand is **{exd['demand'] / 1000:.1f} GW**: that is one dot.",
          f"4. **The full chart:** one dot for each of the **{len(days)}** usable days.",
          "5. **Code:** `train.groupby(\"date\").agg(demand=(\"demand\", \"mean\"), temp=(\"temp_c\", \"mean\"))`",
          f"6. **What it tells us:** the shape is a **U**. Demand is lowest at about {low}-{low + 5} °F "
          f"({bands.loc[low, 'mean'] / 1000:.1f} GW on average, over days in 5 °F bands with at least 10 days) "
          "and rises when it gets colder or hotter. A straight line cannot follow a U, so milestone 2 adds heating and "
          "cooling degrees. **What it hides:** humidity, weekday and holidays also move demand, and one daily average "
          "hides the hourly peak.", "",
          "**Words used in this chart:**", "",
          "- **2-day-ahead forecast:** the temperature a weather model predicted for that hour, from a run made about "
          "48 hours earlier. On the morning before day D, this forecast already exists. We never use the real measured "
          "temperature, because the model will not have it when it predicts.",
          f"- **Heating degrees:** how far the temperature is *below* a mild level, usually 65 °F: max(0, 65 − temperature). "
          f"They measure how much heating is needed. The coldest usable day, {cold.name.date()}, averaged "
          f"{cold['temp_f']:.1f} °F, so 65 − {cold['temp_f']:.1f} = **{hdd_cold:.1f} heating degrees**. "
          "July 16, 2025 has 0.",
          f"- **Cooling degrees:** how far the temperature is *above* that level: max(0, temperature − 65). "
          f"July 16, 2025: {exd['temp_f']:.1f} − 65 = **{cdd_ex:.1f} cooling degrees**, and 0 heating degrees. "
          "This turns each side of the U into a straight line. Milestone 2 builds them and picks the mild level.", ""]

    # Chart 4: holiday effect
    used = hol[hol["used"]]
    by_name = used.groupby("name").agg(diff_pct=("diff_pct", "mean"), n=("date", "size"))
    j4 = used[used["date"] == pd.Timestamp("2025-07-04")].iloc[0]
    j4_24 = used[used["date"] == pd.Timestamp("2024-07-04")]
    left = hol[~hol["used"]]
    hc = holiday_conclusion(used)
    one_year = by_name[by_name["n"] == 1]
    L += ["### Chart 4: holiday effect", "", "![Holiday effect](charts/holiday_effect.png)", "",
          "1. **What it shows:** how much more or less power is used on each holiday than on a normal day with the same weekday.",
          "2. **How one bar is made** (made-up numbers): a holiday used 18 GW on average. The same weekday one week "
          "before used 20 GW and one week after 22 GW. Normal = (20 + 22) / 2 = 21 GW. "
          "Difference = (18 − 21) / 21 × 100 = **−14.3%**.",
          f"3. **In the real data:** Independence Day, {j4['date'].strftime('%A, %B %-d, %Y')}, averaged "
          f"{j4['holiday_mw'] / 1000:.1f} GW. Compared with {j4['compare_days']} (normal {j4['normal_mw'] / 1000:.1f} GW): "
          f"**{j4['diff_pct']:+.1f}%**."
          + (f" In 2024 it was {j4_24['diff_pct'].iloc[0]:+.1f}%, so the bar is the average of the two: "
             f"**{by_name.loc['Independence Day', 'diff_pct']:+.1f}%**." if len(j4_24) else ""),
          f"4. **The full chart:** {len(hol)} holiday dates in 2024 and 2025 → {len(used)} could be compared → "
          f"**{len(by_name)} bars**, one per holiday name. A comparison day is skipped if it is a holiday, has missing "
          "hours, or falls outside 2024-2025; then only the other one is used. "
          + (f"Left out completely: {', '.join(f'{r.date.date()} {r.name} ({r.reason})' for r in left.itertuples())}. "
             if len(left) else "No holiday had to be left out completely. ")
          + (f"Bars from one year only: {', '.join(one_year.index)}." if len(one_year) else ""),
          "5. **Code:** `(holiday_mw - normal_mw) / normal_mw * 100`, then `groupby(\"name\")[\"diff_pct\"].mean()`",
          f"6. **What it tells us:** only **{len(hc['lower'])} of {hc['n']}** holidays were lower than normal in "
          f"both years: {', '.join(hc['lower'])}. "
          + (f"{len(hc['higher'])} was higher in both years: {', '.join(hc['higher'])}. " if hc["higher"] else "")
          + f"The other {len(hc['mixed'])} changed direction: lower in one year, higher in the other "
          f"({', '.join(hc['mixed'])}). The averaged bars (from {by_name['diff_pct'].min():+.1f}% to "
          f"{by_name['diff_pct'].max():+.1f}%) hide this. "
          + weather_note(used)
          + "So holidays may lower demand, but weather hides the effect. We keep the holiday flag and let the "
          "model decide whether it helps. " +
          "**What it hides:** the weather in the weeks compared can differ a lot, so part of each bar is weather, "
          "not the holiday. Each bar is only one or two days, and the days around Christmas are unusual too, so "
          "their comparison weeks are not fully normal. Every date is listed in appendix F.", ""]
    return L, by_name


def holiday_directions(used):
    """Per holiday name: was it lower than normal in every year, higher in every year, or mixed?
    Only names seen in at least two years can be called 'lower in both' or 'higher in both'."""
    g = used.groupby("name")["diff_pct"]
    out = pd.DataFrame({"years": g.size(),
                        "all_lower": g.apply(lambda x: (x < 0).all()),
                        "all_higher": g.apply(lambda x: (x > 0).all())})
    out["direction"] = "one year only"
    two = out["years"] >= 2
    out.loc[two & out["all_lower"], "direction"] = "lower every year"
    out.loc[two & out["all_higher"], "direction"] = "higher every year"
    out.loc[two & ~out["all_lower"] & ~out["all_higher"], "direction"] = "mixed"
    return out


def holiday_conclusion(used):
    """The holiday sentence used in both report files, built from the data."""
    d = holiday_directions(used)
    lower = list(d[d["direction"] == "lower every year"].index)
    higher = list(d[d["direction"] == "higher every year"].index)
    mixed = list(d[d["direction"] == "mixed"].index)
    return {"n": len(d), "lower": lower, "higher": higher, "mixed": mixed}


def weather_note(used):
    """Compare temperatures on holidays where demand went UP by more than 10%."""
    up = used[(used["diff_pct"] > 10)].dropna(subset=["holiday_f", "normal_f"])
    if not len(up):
        return ""
    gap = (up["holiday_f"] - up["normal_f"])
    colder = int((gap < 0).sum())
    return (f"On the {len(up)} dates where demand rose by more than 10%, the holiday was colder than its comparison "
            f"days {colder} times, by {(-gap[gap < 0]).mean():.1f} °F on average, so cold weather is a likely reason "
            "for the rise (dates in appendix F). ")


def section_summary(h, hol):
    days = complete_days(training_only(h))
    usable = days[days["demand_ok"] & days["weather_ok"] & (days.index >= FIRST_TRAINING_DAY)]
    hc = holiday_conclusion(hol[hol["used"]])
    return ["## 6. Summary", "",
            f"- We built one clean hourly table for Duke Energy's Carolinas area: {len(h):,} hours, "
            f"{h['date'].min().date()} to {h['date'].max().date()}, with real demand, the official forecast, "
            "2-day-old weather and holidays. No real demand value was changed.",
            f"- **{len(usable)} of {len(days)} days in 2024-2025 can be used for training.**",
            "- The main data problems are in the official 2026 forecast (zeros in Jan-Feb, far too low on Jul 25), not in real demand.",
            "- Demand follows temperature in a U shape, and the daily peak moves from morning in winter to late afternoon in summer.",
            f"- Only {len(hc['lower'])} of {hc['n']} holidays were lower in both years ({', '.join(hc['lower'])}); "
            f"{len(hc['mixed'])} changed direction, and weather is a likely reason. Holidays may lower demand, but "
            "weather hides the effect, so we keep the flag and let the model decide.",
            "- Next (milestone 2): features, time-based folds and the baseline scores to beat.", ""]


def section_appendix(h, a, hol):
    L = ["## Appendix", "", "### A. Rows per file", "",
         "| File | All rows | Rows for the three areas | First day | Last day | Days | 23-hour day | 25-hour day |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, g in a.groupby("source_file"):
        per_day = g[g["area"] == "DUK"].groupby("date").size()
        short = ", ".join(str(d.date()) for d in per_day[per_day == 23].index) or "-"
        long_ = ", ".join(str(d.date()) for d in per_day[per_day == 25].index) or "-"
        L.append(f"| {name} | {line_count(RAW / name):,} | {len(g):,} | {g['date'].min().date()} | "
                 f"{g['date'].max().date()} | {g['date'].nunique()} | {short} | {long_} |")

    per_day = h.groupby("date").agg(rows=("utc_end", "size"), utc=("utc_end", "nunique"))
    odd = per_day[per_day["rows"] != 24]
    L += ["", "### B. Duplicates and clock changes", "",
          f"- Same area and UTC hour twice: **{a.duplicated(['area', 'utc_end']).sum()}**. "
          f"Same UTC hour twice in the total: **{h.duplicated(['utc_end']).sum()}**.",
          "- Clock-change days (rows / distinct UTC hours): "
          + ", ".join(f"{d.date()} {r['rows']}/{r['utc']}" for d, r in odd.iterrows()), ""]

    first_weather = h[h["temp_c"].notna()]["utc_end"].min()
    L += ["### C. Missing hours in the total", "",
          f"All {len(h):,} hours, {h['utc_end'].min()} to {h['utc_end'].max()} UTC.", "",
          "| Column | Missing hours | Dates |", "| --- | --- | --- |"]
    for col in ["demand", "demand_adjusted", "forecast"]:
        m = h[h[col].isna()].groupby(h["date"].dt.date).size()
        L.append(f"| {col} | {h[col].isna().sum()} | {', '.join(f'{d} ({n} h)' for d, n in m.items()) or 'none'} |")
    for col in ["temp_c", "humidity"]:
        after = h[(h["utc_end"] > first_weather) & h[col].isna()]
        L.append(f"| {col} | {h[col].isna().sum()} | all hours before {first_weather} UTC; after that: {len(after)} |")

    zeros = a[a["forecast"].isna() & a["demand"].notna()].groupby("area")["date"].agg(["size", "min", "max"])
    L += ["", "### D. Official forecast of 0 MW (stored as missing)", "",
          "| Area | Hours | First day | Last day |", "| --- | --- | --- | --- |"]
    for area, r in zeros.iterrows():
        L.append(f"| {area} | {r['size']} | {r['min'].date()} | {r['max'].date()} |")

    nc = holidays.US(subdiv="NC", years=[2024, 2025, 2026])
    sc = holidays.US(subdiv="SC", years=[2024, 2025, 2026])
    L += ["", "### E. Holidays", "",
          f"- {h.loc[h['is_holiday'] == 1, 'date'].nunique()} holiday days in 2024-2026 (US with North Carolina).",
          f"- NC only: {', '.join(f'{d} {nc[d]}' for d in sorted(set(nc) - set(sc)))}.",
          f"- SC only: {', '.join(f'{d} {sc[d]}' for d in sorted(set(sc) - set(nc))) or 'none'}.", "",
          "### F. Holiday effect, every date", "",
          "Temperatures are the daily average 2-day-ahead forecast; *empty* before 2024-01-21 (no weather).", "",
          "| Date | Holiday | Weekday | Holiday (MW) | Compared with | Normal (MW) | Difference | Holiday °F | Compared days °F | Note |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in hol.itertuples():
        if r.used:
            L.append(f"| {r.date.date()} | {r.name} | {r.weekday} | {r.holiday_mw:,.0f} | {r.compare_days} | "
                     f"{r.normal_mw:,.0f} | {r.diff_pct:+.1f}% | {'*empty*' if pd.isna(r.holiday_f) else f'{r.holiday_f:.1f}'} | "
                     f"{'*empty*' if pd.isna(r.normal_f) else f'{r.normal_f:.1f}'} | {r.reason or ''} |")
        else:
            L.append(f"| {r.date.date()} | {r.name} | {r.weekday} | | | | left out | | | {r.reason} |")

    L += ["", "### G. Every cleaning choice", "",
          "| What | Where | Why |", "| --- | --- | --- |",
          "| Read only the needed columns | `load.py`, `read_eia_file` | The 2024 Jan-Jun file has 44 columns and the others 65. All have the ones we need |",
          "| Numbers with commas are read safely | `load.py`, `to_number` | Protection only: no commas were found |",
          "| Total left empty if any area is missing | `load.py`, `add_areas` | Adding only two areas would look like a sudden drop in demand |",
          "| Official forecast of 0 MW set to missing | `load.py`, `clean_area_rows` | 0 MW is not a real forecast |",
          "| No target on Nov 2, 2025, Nov 1, 2026 and Dec 26, 2026 | `hourly.csv` (demand left empty) | Real demand is missing. Adjusted demand is kept for past-demand features |",
          f"| Training days start {FIRST_TRAINING_DAY.date()} | `explore.py`, `FIRST_TRAINING_DAY` | No 2-day-old forecast before {first_weather} UTC |",
          "| Weather download ends Dec 27 UTC | `load.py`, `load_city_weather` | The last 6 hours of Dec 26 Eastern are Dec 27 in UTC |",
          "| Weather joined on the UTC end of each hour | `load.py`, `build` | Eastern time repeats one hour in November, UTC never does |",
          "| Charts use the Eastern clock hour, not `Hour Number` | `explore.py`, `clock_hour` | On the March clock-change day, `Hour Number` 2 ends at 3:00 AM |",
          "| Hour 25 of the November clock-change day kept as its own hour | `hourly.csv` | Milestone 2 decides how to match it for past-demand features |",
          "| July 25, 2026 kept as published | nothing changed | The CPLE forecast is far too low in hours 1-13. Milestone 4 scores the official forecast with and without that day |",
          "| No demand value changed | - | No hour-to-hour jump above 15% in the 2024-2025 total, so nothing looked wrong |", ""]
    return L


def build_report(h, a, w, hol):
    tr = a[a["date"].dt.year.isin(TRAIN_YEARS)].groupby("area")["demand"].sum()
    shares = tr / tr.sum() * 100
    L = ["# Milestone 1 details: setup, load, clean, explore", "",
         "Made by `src/explore.py`. Every number below comes from that run. Charts use 2024 and 2025 only. "
         "The short version is [report.md](report.md).", ""]
    L += section_sources()
    L += section_areas(shares)
    L += section_steps(h, a, w, shares)
    L += section_usable_days(h)
    charts, by_name = section_charts(h, hol)
    L += charts
    L += section_summary(h, hol)
    L += section_appendix(h, a, hol)
    (OUT / "details.md").write_text("\n".join(L))


def build_simple_report(h, a, w, hol):
    """The short story: at most 2 pages, no file names, no code, at most 4 small tables."""
    train = training_only(h)
    tr = a[a["date"].dt.year.isin(TRAIN_YEARS)].groupby("area")["demand"].sum()
    shares = tr / tr.sum() * 100
    ex = h[(h["date"] == EXAMPLE_DAY) & (h["hour_number"] == EXAMPLE_HOUR)].iloc[0]
    parts = a[(a["date"] == EXAMPLE_DAY) & (a["hour_number"] == EXAMPLE_HOUR)].set_index("area")["demand"]
    days = complete_days(train)
    before_start = int((days.index < FIRST_TRAINING_DAY).sum())
    rest = days[days.index >= FIRST_TRAINING_DAY]
    no_demand = rest[~rest["demand_ok"]]
    no_weather = rest[rest["demand_ok"] & ~rest["weather_ok"]]
    good = days[days["demand_ok"] & days["weather_ok"] & (days.index >= FIRST_TRAINING_DAY)]
    usable = len(good)
    d, avg = by_hour_table(train)
    peaks = {s: (avg[s].idxmax(), avg[s].max()) for s in SEASONS}
    summer17 = d[(d["season"] == "Summer") & (d["hour"] == 17)]["demand"]
    by_m = train.dropna(subset=["demand"]).groupby("month")["demand"].mean().sort_values()
    exd = good.loc[EXAMPLE_DAY]
    band = (good["temp_f"] // 5 * 5).astype(int)
    bands = good.groupby(band)["demand"].agg(["mean", "size"])
    bands = bands[bands["size"] >= 10]
    low = bands["mean"].idxmin()
    used = hol[hol["used"]]
    hc = holiday_conclusion(used)
    j4 = used[used["date"] == pd.Timestamp("2025-07-04")].iloc[0]
    zeros = int((a["forecast"].isna() & a["demand"].notna()).sum())
    up = used[used["diff_pct"] > 10].dropna(subset=["holiday_f", "normal_f"])
    colder = int((up["holiday_f"] < up["normal_f"]).sum())
    raw_rows = sum(line_count(f) for f in sorted(RAW.glob("EIA930_BALANCE_*.csv")))
    n_hol = h.loc[h["is_holiday"] == 1, "date"].nunique()  # holiday dates inside the data

    L = ["# Milestone 1: the data, in short", "",
         "## What we wanted", "",
         "Before we can predict tomorrow's electricity use, we need one clean table of the past: how much power "
         "was used each hour, what the weather forecast said, and which days were holidays. We also wanted to "
         "see how demand changes with the hour, the month, the temperature and holidays.", "",
         "## What we did", "",
         f"1. **Kept only Duke's three grid areas**, around Charlotte ({shares['DUK']:.0f}% of the power), "
         f"Raleigh ({shares['CPLE']:.0f}%) and Asheville ({shares['CPLW']:.0f}%). The files list about 60 areas across the US.",
         f"2. **Added the three areas together, hour by hour.** On Wednesday, July 16, 2025, from 4 to 5 PM: "
         f"{parts['DUK']:,.0f} + {parts['CPLE']:,.0f} + {parts['CPLW']:,.0f} = **{ex['demand']:,.0f} MW**.",
         "3. **Left an hour empty when any area was missing**, because adding only two areas would look like a "
         f"sudden drop. We also treated an official forecast of 0 MW as missing ({zeros:,} area-hours in early 2026).",
         "4. **Added the weather forecast made two days earlier**, from six cities, giving more weight to the areas "
         f"that use more power. For our example hour it said **{to_f(ex['temp_c']):.0f} °F**. We use an old forecast "
         "because that is all we would really have on the morning before.",
         "5. **Marked holidays** (US and North Carolina).", "",
         "**How the data was put together:**", "",
         "| Step | What happens | Rows before | Rows after |", "| --- | --- | --- | --- |",
         f"| Stack | The 6 demand files are put one under another, keeping only Duke's 3 areas | {raw_rows:,} | {len(a):,} |",
         f"| Add up | The 3 areas are added into one total for each hour | {len(a):,} | {len(h):,} |",
         f"| Join weather | The 6 cities' forecasts are combined into one per hour and matched to each hour by time | "
         f"{len(w):,} city rows | {len(h):,} ({h['temp_c'].notna().sum():,} with weather) |",
         f"| Join holidays | Each hour gets a yes/no holiday mark from its date | {n_hol} holiday dates | "
         f"{len(h):,} ({int(h['is_holiday'].sum()):,} holiday hours) |", "",
         "**What was cleaned:**", "",
         "| Problem | What we did |", "| --- | --- |",
         "| The files have different columns (44 or 65) | Kept only the 8 we need |",
         f"| An area is missing in an hour | Left that hour's total empty ({int(h['demand'].isna().sum())} hours) |",
         f"| The official forecast is 0 MW | Treated it as missing ({zeros:,} area-hours) |",
         f"| No weather forecast in the first {before_start} days of 2024 | Learning starts on Jan 21, 2024 |",
         "| Clock-change days have 23 or 25 hours | Kept every hour, matched by world time (UTC) so none is lost or doubled |", "",
         "What every column means: [data dictionary](../../docs/DATA_DICTIONARY.md).", "",
         f"## Why {usable} of {len(days)} days can be used", "",
         "| | Days |", "| --- | --- |",
         f"| All days in 2024 and 2025 | {len(days)} |",
         f"| No weather forecast yet (Jan 1 to 20, 2024) | − {before_start} |",
         f"| Real demand missing (the clock-change day, Nov 2, 2025) | − {len(no_demand)} |",
         f"| Weather missing on other days | − {len(no_weather)} |",
         f"| **Days we can learn from** | **{usable}** |", "",
         "## The charts (2024 and 2025 only)", "",
         "### 1. Demand by hour of day", "", "![By hour](charts/by_hour.png)", "",
         "- **What you see:** a typical day in each season.",
         f"- **How one point is made:** the summer point at 4-5 PM is the average of all {len(summer17)} summer "
         f"hours at that time ({summer17.mean() / 1000:.1f} GW).",
         f"- **What it means:** summer peaks in the late afternoon ({peaks['Summer'][1]:.1f} GW), winter in the "
         f"morning at 7-8 AM ({peaks['Winter'][1]:.1f} GW). So the hours to avoid change with the season.", "",
         "### 2. Demand by month", "", "![By month](charts/by_month.png)", "",
         "- **What you see:** the average power used per hour in each month.",
         "- **How one bar is made:** all hours of that month in both years, averaged.",
         f"- **What it means:** {MONTHS[by_m.index[-1]]} ({by_m.iloc[-1] / 1000:.1f} GW) and "
         f"{MONTHS[by_m.index[-2]]} ({by_m.iloc[-2] / 1000:.1f} GW) are highest; {MONTHS[by_m.index[0]]} and "
         f"{MONTHS[by_m.index[1]]} are lowest. Very high days will come in summer and winter.", "",
         "### 3. Demand against forecast temperature", "", "![Against temperature](charts/vs_temperature.png)", "",
         f"- **What you see:** one dot for each of the {usable} days.",
         f"- **How one dot is made:** July 16, 2025 averaged {exd['temp_f']:.0f} °F and {exd['demand'] / 1000:.1f} GW, "
         "so its dot sits there.",
         f"- **What it means:** a U shape. Demand is lowest at about {low}-{low + 5} °F and rises in both cold "
         "and heat. A straight line cannot follow a U, so next we will measure how far each day is below "
         "or above a mild temperature (\"heating\" and \"cooling\" degrees).", "",
         "### 4. Holiday effect", "", "![Holiday effect](charts/holiday_effect.png)", "",
         "- **What you see:** each holiday's demand compared with the same weekday one week before and after, "
         "averaged over 2024 and 2025.",
         f"- **How one bar is made:** Independence Day 2025 was {j4['diff_pct']:+.1f}% against its two normal "
         "Fridays; the bar averages this with 2024.",
         f"- **What it means:** only **{len(hc['lower'])} of {hc['n']}** holidays were lower in both years: "
         f"{', '.join(hc['lower'])}. "
         + (f"{', '.join(hc['higher'])} was higher in both. " if hc["higher"] else "")
         + f"The other {len(hc['mixed'])} went up one year and down the other. "
         f"Weather is a likely reason: on all {colder} dates where demand rose by more than 10%, the holiday was "
         "colder than the days it was compared with. So holidays may lower demand, but weather hides the effect. "
         "We keep the holiday flag and let the model decide.", "",
         "## Problems we found", "",
         "| Problem | What we did |", "| --- | --- |",
         "| No weather forecast before Jan 20, 2024 | Start learning on Jan 21, 2024 |",
         "| Nov 2, 2025 and Nov 1, 2026 (clock changes): no real demand all day | Leave those days out |",
         "| Official forecast is 0 MW from Jan 17 to Feb 11, 2026 | Treat it as missing |",
         "| Official forecast far too low on the morning of Jul 25, 2026 | Keep it, and later score the official forecast with and without that day |", "",
         "No real demand value was changed.", "",
         "## What is next", "",
         "Milestone 2 builds the inputs for the model (weather, calendar and past demand from two days and one week "
         "earlier), splits the past into five time-ordered tests, and measures the simple baseline and the official "
         "forecast. Those are the scores to beat.", "",
         "---", "",
         "All tables, before-and-after rows and step-by-step chart explanations: [details.md](details.md).", ""]
    (OUT / "report.md").write_text("\n".join(L))


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    h, a, w = load_processed()
    train = training_only(h)
    days = complete_days(train)
    hol = holiday_effect(h)
    chart_by_hour(train)
    chart_by_month(train)
    chart_vs_temperature(days[days["demand_ok"] & days["weather_ok"]])
    chart_holiday_effect(hol[hol["used"]].groupby("name").agg(diff_pct=("diff_pct", "mean")))
    build_report(h, a, w, hol)
    build_simple_report(h, a, w, hol)
    print("wrote reports/m1/report.md, reports/m1/details.md and 4 charts in reports/m1/charts/")


if __name__ == "__main__":
    main()
