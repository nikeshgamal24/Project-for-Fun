"""Milestone 4: score the saved forecasts, make the charts and write reports/m4/report.md and details.md.

It only reads saved files. It never trains a model and never makes a new forecast.
Run after src/final_test.py:  .venv/bin/python src/final_report.py
"""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402
import features as F  # noqa: E402
import final_test as X  # noqa: E402
import train as T  # noqa: E402
from explore import style, table, BLUE, INK, INK2, MONTHS  # noqa: E402

OUT = X.OUT
ORANGE, GRAY, RED = "#f47230", "#bdbdbd", "#c0262d"
BAD_DAY = pd.Timestamp("2026-07-25")            # the official forecast is far too low for 13 hours
EXAMPLES = {2025: pd.Timestamp("2025-07-16"), 2026: pd.Timestamp("2026-07-15")}   # 3rd Wednesday of July
WHO = {"baseline": "Baseline (same hour last week)", "official_forecast": "Official forecast", "our_forecast": "CatBoost"}
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
# Fixed before the 2026 test, for the "likely reason" of the 10 worst days:
BIG_TEMP_CHANGE_F = 10     # average forecast temperature against two days before
HARD_FOR_OFFICIAL = 2      # official error that day is at least 2 times its usual error
n = E.n


# ---------- scores ----------

def scores(hours, cols):
    real = hours["real_demand"]
    return pd.DataFrame([{"who": WHO[c], "MAE": E.mae(hours[c], real), "RMSE": E.rmse(hours[c], real),
                          "MAPE": E.mape(hours[c], real)} for c in cols]).set_index("who")


def warning_scores(days, col):
    warn, high = days[col].astype(int) == 1, days["high"] == 1
    caught, missed, false = int((warn & high).sum()), int((~warn & high).sum()), int((warn & ~high).sum())
    return {"days": len(days), "high": int(high.sum()), "caught": caught, "missed": missed, "false": false,
            "quiet": int((~warn & ~high).sum()),
            "recall": caught / (caught + missed) if caught + missed else float("nan"),
            "precision": caught / (caught + false) if caught + false else float("nan")}


def by_group(a, b, key):
    """MAE per month or hour: ours on set A; ours, official and baseline on set B."""
    m = lambda t, c: (t[c] - t["real_demand"]).abs().groupby(key(t)).mean()  # noqa: E731
    return pd.DataFrame({"days_a": a.groupby(key(a))["date"].nunique(), "ours_a": m(a, "our_forecast"),
                         "bias_a": (a["our_forecast"] - a["real_demand"]).groupby(key(a)).mean(),
                         "base_a": m(a, "baseline"), "days_b": b.groupby(key(b))["date"].nunique(),
                         "ours_b": m(b, "our_forecast"), "official_b": m(b, "official_forecast")})


def likely_reason(day, official_usual):
    """Simple rules, written before the test. They give a likely reason, not proof."""
    out = []
    if day["is_holiday"]:
        out.append("holiday")
    if abs(day["temp_change"]) >= BIG_TEMP_CHANGE_F:
        out.append(f"{abs(day['temp_change']):.0f}°F {'warmer' if day['temp_change'] > 0 else 'colder'} than two days before")
    if day["official"] >= HARD_FOR_OFFICIAL * official_usual:
        out.append("hard for the official forecast too")
    return "; ".join(out) or "unknown"


def day_errors(a, x, official_usual):
    """One row per day: our error, direction, official error, forecast temperature, likely reason."""
    g = a.assign(ours=(a["our_forecast"] - a["real_demand"]).abs(), bias=a["our_forecast"] - a["real_demand"],
                 off=(a["official_forecast"] - a["real_demand"]).abs()).groupby("date")
    d = pd.DataFrame({"ours": g["ours"].mean(), "bias": g["bias"].mean(), "official": g["off"].mean()})
    t = x.groupby("date").agg(temp=("temp_f", "mean"), low=("temp_f", "min"), top=("temp_f", "max"),
                              is_holiday=("is_holiday", "first"))
    t["temp_change"] = t["temp"] - t["temp"].shift(2)
    d = d.join(t)
    d["reason"] = [likely_reason(r, official_usual) for _, r in d.iterrows()]
    return d


def folds_2025():
    """The milestone 3 fold results of the locked model: hours, days and scores."""
    name, settings = X.locked()
    label = next(lab for _, s, lab in T.combos({name: T.HOURLY_GRID[name]}) if s == settings)
    keep = ["utc_end", "date", "hour", "fold", "demand", "forecast", "baseline", label]
    h = pd.read_csv(F.PROCESSED / "m3_hourly_predictions.csv", usecols=keep, parse_dates=["utc_end", "date"])
    h = h.rename(columns={"demand": "real_demand", "forecast": "official_forecast", label: "our_forecast"})
    d = pd.read_csv(F.PROCESSED / "m3_daily_predictions.csv", parse_dates=["date"],
                    usecols=["date", "fold", "peak", "limit", "high", "official_warn"])
    d = d.merge(h.groupby("date")["our_forecast"].max().rename("our_peak").reset_index(), on="date")
    d["our_warning"] = (d["our_peak"] >= d["limit"]).astype(int)
    d = d.rename(columns={"official_warn": "official_warning", "peak": "real_peak"})
    return h, d


def read(year, out):
    hours = pd.read_csv(out / f"predictions_{year}.csv", parse_dates=["utc_end", "date"])
    days = pd.read_csv(out / f"days_{year}.csv", parse_dates=["date"])
    return hours, days, json.loads((out / f"run_{year}.json").read_text()), pd.read_csv(out / f"importance_{year}.csv")


def analyse(year, out):
    """Everything both reports need, for one test year."""
    a, days, run, imp = read(year, out)
    full = a.groupby("date")["official_forecast"].transform(lambda s: s.notna().all())
    b, db = a[full], days[days["official_warning"].notna()]
    b2, db2 = b[b["date"] != BAD_DAY], db[db["date"] != BAD_DAY]
    all3, two = list(WHO), ["baseline", "our_forecast"]
    x = F.build_hourly(F.load_hourly())
    x = x[x["date"] <= a["date"].max()]
    sb = scores(b, all3)
    return {"year": year, "run": run, "a": a, "b": b, "b2": b2, "days": days, "db": db, "db2": db2, "x": x,
            "sa": scores(a, two), "sb": sb, "sb2": scores(b2, all3),
            "wa": warning_scores(days, "our_warning"),
            "wb": warning_scores(db, "our_warning"), "wb_off": warning_scores(db, "official_warning"),
            "wb2": warning_scores(db2, "our_warning"), "wb2_off": warning_scores(db2, "official_warning"),
            "prauc": float(average_precision_score(days["high"], days["our_peak"])) if days["high"].any() else float("nan"),
            "month": by_group(a, b, lambda t: t["date"].dt.month), "hour": by_group(a, b, lambda t: t["hour"]),
            "errors": day_errors(a, x, sb.loc["Official forecast", "MAE"]),
            "imp": imp.groupby("input")["mae_grows_by"].agg(["mean", "min", "max"]).sort_values("mean", ascending=False)}


# ---------- charts ----------

def finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def chart_month(r, path):
    m = r["month"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(m.index, m["ours_a"], color=BLUE, lw=2, marker="o", ms=7, label="CatBoost, all complete days")
    ax.plot(m.index, m["official_b"], color=ORANGE, lw=2, marker="s", ms=6, label="Official forecast, days where it exists")
    top = m["ours_a"].idxmax()
    ax.text(top, m.loc[top, "ours_a"] * 1.03, n(m.loc[top, "ours_a"]), ha="center", color=INK, fontsize=9)
    ax.set_xticks(m.index, [MONTHS[i] for i in m.index])
    ax.set_ylim(0, m[["ours_a", "official_b"]].max().max() * 1.2)
    style(ax, f"Average error by month, {r['year']}", "", "MAE (MW)")
    ax.legend(frameon=False, loc="upper right")
    finish(fig, path)


def chart_hour(r, path):
    h = r["hour"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(h.index, h["ours_b"], color=BLUE, lw=2, label="CatBoost")
    ax.plot(h.index, h["official_b"], color=ORANGE, lw=2, label="Official forecast")
    ax.set_xticks(range(2, 25, 2))
    ax.set_ylim(0, h[["ours_b", "official_b"]].max().max() * 1.25)
    style(ax, f"Average error by hour of the day, {r['year']} (same days for both)", "Hour ending", "MAE (MW)")
    ax.legend(frameon=False, loc="upper left")
    finish(fig, path)


def chart_examples(r, before, path):
    """The example day of 2025 (from the milestone 3 folds) next to the one of the test year."""
    fh, fd = before
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, year, hours, days in ((axes[0], 2025, fh, fd), (axes[1], r["year"], r["a"], r["days"])):
        day = EXAMPLES[year]
        e, lim = hours[hours["date"] == day].sort_values("utc_end"), days.set_index("date").loc[day, "limit"]
        for c, color, lab in (("real_demand", INK, "Real demand"), ("our_forecast", BLUE, "CatBoost"),
                              ("official_forecast", ORANGE, "Official forecast")):
            ax.plot(e["hour"], e[c], color=color, lw=2, label=lab)
        ax.axhline(lim, color=INK2, ls="--", lw=1)
        ax.text(1, lim + 150, "Limit", color=INK2, fontsize=9)
        ax.set_xticks(range(2, 25, 4))
        style(ax, f"{DAY_NAMES[day.weekday()]}, {day:%B} {day.day}, {year}", "Hour ending", "Demand (MW)")
    axes[1].set_ylabel("")
    axes[0].legend(frameon=False, loc="lower right")
    finish(fig, path)


def chart_warning(r, path):
    """Every day as one dot: real peak against our highest hour."""
    d, lim = r["days"], r["days"]["limit"].iloc[0]
    kind = [("Not high, no warning", 0, 0, GRAY, "o"), ("Caught", 1, 1, BLUE, "o"),
            ("Missed", 1, 0, RED, "X"), ("False alarm", 0, 1, ORANGE, "^")]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for lab, high, warn, color, mark in kind:
        q = d[(d["high"] == high) & (d["our_warning"] == warn)]
        ax.scatter(q["real_peak"], q["our_peak"], color=color, marker=mark, s=46 if lab != "Not high, no warning" else 22,
                   edgecolor="white", linewidth=0.7, label=f"{lab} ({len(q)})")
    ax.axvline(lim, color=INK2, ls="--", lw=1)
    ax.axhline(lim, color=INK2, ls="--", lw=1)
    style(ax, f"Each day of {r['year']}: real highest hour and our highest hour", "Real highest hour (MW)", "Our highest hour (MW)")
    ax.legend(frameon=False, loc="upper left")
    finish(fig, path)


def chart_importance(r, path):
    i = r["imp"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(i.index, i["mean"], color=BLUE, height=0.6)
    for k, v in enumerate(i["mean"]):
        ax.text(max(v, 0) + i["mean"].max() * 0.01, k, n(v), va="center", color=INK, fontsize=9)
    style(ax, "Error growth when one input is mixed up", "MAE grows by (MW)", "")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(right=i["mean"].max() * 1.12)
    finish(fig, path)


def make_charts(r, before, out):
    out.mkdir(parents=True, exist_ok=True)
    chart_month(r, out / "by_month.png")
    chart_hour(r, out / "by_hour.png")
    chart_examples(r, before, out / "example_days.png")
    chart_warning(r, out / "warning_days.png")
    chart_importance(r, out / "importance.png")


# ---------- tables ----------

def md(head, rows):
    return ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"] + [
        "| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def pct(v):
    return "–" if pd.isna(v) else f"{v:.0%}"


def signed(v):
    return ("+" if v >= 0 else "−") + n(abs(v))


def table_a(r):
    return md(["Who", "MAE (MW)", "RMSE (MW)", "MAPE"],
              [[w, n(s["MAE"]), n(s["RMSE"]), f"{s['MAPE']:.1f}%"] for w, s in r["sa"].iterrows()])


def table_b(r):
    rows = []
    for w, s in r["sb"].iterrows():
        q = r["sb2"].loc[w]
        rows.append([w, n(s["MAE"]), n(s["RMSE"]), f"{s['MAPE']:.1f}%", n(q["MAE"]), n(q["RMSE"]), f"{q['MAPE']:.1f}%"])
    return md(["Who", f"MAE, {len(r['db'])} days", "RMSE", "MAPE", "MAE without July 25", "RMSE", "MAPE"], rows)


def table_warning(r):
    lines = [("A", "CatBoost", r["wa"]), ("B", "Official forecast", r["wb_off"]), ("B", "CatBoost", r["wb"]),
             ("B without July 25", "Official forecast", r["wb2_off"]), ("B without July 25", "CatBoost", r["wb2"])]
    return md(["Days", "Who", "High days", "Caught", "Missed", "False alarms", "Recall", "Precision"],
              [[f"{s}: {w['days']} days", who, w["high"], w["caught"], w["missed"], w["false"], pct(w["recall"]),
                pct(w["precision"])] for s, who, w in lines])


def table_month(r):
    return md(["Month", "Days in A", "CatBoost MAE", "Too high or low, on average", "Days in B", "CatBoost MAE", "Official MAE"],
              [[MONTHS[i], int(m["days_a"]), n(m["ours_a"]), signed(m["bias_a"]), int(m["days_b"]), n(m["ours_b"]),
                n(m["official_b"])] for i, m in r["month"].iterrows()])


def table_hour(r):
    return md(["Hour ending", "CatBoost MAE (A)", "CatBoost MAE (B)", "Official MAE (B)"],
              [[i, n(m["ours_a"]), n(m["ours_b"]), n(m["official_b"])] for i, m in r["hour"].iterrows()])


def table_worst(r, count=10):
    rows = []
    for day, e in r["errors"].nlargest(count, "ours").iterrows():
        rows.append([f"{DAY_NAMES[day.weekday()][:3]}, {MONTHS[day.month]} {day.day}", n(e["ours"]),
                     f"too {'high' if e['bias'] > 0 else 'low'} by {n(abs(e['bias']))}",
                     "missing" if pd.isna(e["official"]) else n(e["official"]),
                     f"{e['low']:.0f} to {e['top']:.0f}°F ({signed(e['temp_change'])}°F)", e["reason"]])
    return md(["Day", "CatBoost MAE", "Too high or too low?", "Official MAE",
               "Forecast temperature (average against two days before)", "Likely reason"], rows)


def table_importance(r):
    return md(["Input", "Error grows by (MW)", "Lowest and highest of 5 times"],
              [[k, n(v["mean"]), f"{n(v['min'])} to {n(v['max'])}"] for k, v in r["imp"].iterrows()])


def main():
    before = folds_2025()
    if "--rehearsal" in sys.argv:       # only tables and charts, to check this script on 2025
        r = analyse(2025, X.REHEARSAL_OUT)
        make_charts(r, before, X.REHEARSAL_OUT / "charts")
        for t in (table_a, table_b, table_warning, table_month, table_hour, table_worst, table_importance):
            print("\n".join(t(r)), "\n")
        return
    r = analyse(2026, OUT)
    make_charts(r, before, OUT / "charts")
    for t in (table_a, table_b, table_warning, table_month, table_hour, table_worst, table_importance):
        print("\n".join(t(r)), "\n")


if __name__ == "__main__":
    main()
