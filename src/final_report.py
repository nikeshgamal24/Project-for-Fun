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
    return "0" if n(abs(v)) == "0" else ("+" if v > 0 else "−") + n(abs(v))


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


# ---------- facts for the text ----------

def same_dates(hours):
    """Without January 17 to February 11, the days on which the official forecast is missing in 2026."""
    md_ = hours["date"].dt.month * 100 + hours["date"].dt.day
    return hours[(md_ < 117) | (md_ > 211)]


def facts(r, before):
    fh, fd = before
    q = analyse(2025, X.REHEARSAL_OUT)
    bias = lambda t, c="our_forecast": float((t[c] - t["real_demand"]).mean())  # noqa: E731
    peak = lambda d: float((d["our_peak"] - d["real_peak"])[d["high"] == 1].mean())  # noqa: E731
    d, a = r["days"], r["a"]
    tr = X.training_rows(r["x"], X.PERIODS[2026])
    te = r["x"][r["x"]["date"].isin(d["date"])]
    cold = te[te["temp_f"] < tr["temp_f"].min()]
    gap = a[a["official_forecast"].isna()]
    e = {y: h[h["date"] == EXAMPLES[y]].sort_values("utc_end") for y, h in ((2025, fh), (2026, a))}
    missed = d[(d["high"] == 1) & (d["our_warning"] == 0)]
    er = r["errors"].dropna(subset=["official"])
    f = {"fold": scores(fh, list(WHO)), "fold_w": warning_scores(fd, "our_warning"),
         "fold_off_w": warning_scores(fd, "official_warning"), "fold_same": scores(same_dates(fh), list(WHO)),
         "reh": q["sa"], "reh_w": q["wa"], "reh_bias": bias(q["a"]), "bias25": bias(fh), "bias": bias(a),
         "peak25": peak(fd), "peak": peak(d), "tr": tr, "cold_days": cold["date"].nunique(),
         "cold_in_gap": cold["date"].isin(gap["date"]).all(), "train_min": tr["temp_f"].min(), "test_min": te["temp_f"].min(),
         "gap_ours": E.mae(gap["our_forecast"], gap["real_demand"]), "gap_days": gap["date"].nunique(), "missed": missed,
         "near": int((missed["above_limit"] > -500).sum()), "ex": e,
         "ex_ours": {y: E.mae(t["our_forecast"], t["real_demand"]) for y, t in e.items()},
         "ex_off": {y: E.mae(t["official_forecast"], t["real_demand"]) for y, t in e.items()},
         "beat": int((er["ours"] < er["official"]).sum()), "both_days": len(er),
         "demand25": fh["real_demand"].mean(), "demand26": a["real_demand"].mean(),
         "off_bad": scores(r["b"][r["b"]["date"] == BAD_DAY], list(WHO)).loc["Official forecast", "MAE"]}
    check_text(r, f)
    return f


def check_text(r, f):
    """The sentences in the reports are written for this result. Stop if one of them is no longer true."""
    ours = lambda t: t.loc["CatBoost", "MAE"]  # noqa: E731
    worst = r["errors"].nlargest(10, "ours").index
    claims = {
        "recall is lower than in 2025 and below 80%": r["wa"]["recall"] < min(f["fold_w"]["recall"], 0.80),
        "precision is higher than in 2025": r["wa"]["precision"] > f["fold_w"]["precision"],
        "the official warning catches more": r["wb_off"]["caught"] > r["wb"]["caught"],
        "set A is worse than the folds": ours(r["sa"]) > ours(f["fold"]),
        "set B is within 2% of the folds": abs(ours(r["sb"]) / ours(f["fold"]) - 1) < 0.02,
        "on the same dates 2026 is worse": ours(r["sb"]) > ours(f["fold_same"]),
        "the official forecast is better": r["sb"].loc["Official forecast", "MAE"] < ours(r["sb"]),
        "too low on average, and more than in 2025": f["bias"] < f["bias25"] < 0,
        "too low in every month from May": (r["month"].loc[5:, "bias_a"] < 0).all(),
        "highest hours too low, more than in 2025": f["peak"] < f["peak25"] < 0,
        "8 of the 10 worst days from January 15 to February 6": sum(pd.Timestamp("2026-01-15") <= t <= pd.Timestamp("2026-02-06") for t in worst) == 8,
        "the coldest days have no official forecast": f["cold_in_gap"],
        "temperature matters most, then hour": list(r["imp"].index[:2]) == ["Temperature (with heating and cooling degrees)", "Hour"],
        "the example day was warned": r["days"].set_index("date").loc[EXAMPLES[2026], ["high", "our_warning"]].tolist() == [1, 1],
        "January and February are the worst months": set(r["month"]["ours_a"].nlargest(2).index) == {1, 2},
        "the hardest hour is 19": r["hour"]["ours_a"].idxmax() == 19,
    }
    wrong = [k for k, ok in claims.items() if not ok]
    if wrong:
        sys.exit("STOP: these sentences no longer match the numbers: " + "; ".join(wrong))


def table_compare(r, f, details=False):
    """2025 against 2026. The details also show the rehearsal and the same dates of 2025."""
    def mae(t, w):
        return n(t.loc[w, "MAE"]) if w in t.index else "–"
    rows = []
    for w, name in (("CatBoost", "CatBoost MAE (MW)"), ("Official forecast", "Official forecast MAE (MW)"),
                    ("Baseline (same hour last week)", "Baseline MAE (MW)")):
        rows.append([name, mae(f["fold"], w)] + ([mae(f["reh"], w), mae(f["fold_same"], w)] if details else [])
                    + [mae(r["sb"], w), mae(r["sa"], w)])
    for k in ("recall", "precision"):
        rows.append([f"Warning {k}", pct(f["fold_w"][k])] + ([pct(f["reh_w"][k]), "–"] if details else [])
                    + [pct(r["wb"][k]), pct(r["wa"][k])])
    return md(["", "2025 folds"] + (["2025 rehearsal", "2025 folds, same dates as set B"] if details else [])
              + ["2026, set B", "2026, set A"], rows)


# ---------- short report ----------

def write_report(r, f, out):
    sa, sb, wa, wb, wo, fw = r["sa"], r["sb"], r["wa"], r["wb"], r["wb_off"], f["fold_w"]
    ours, off = sb.loc["CatBoost"], sb.loc["Official forecast"]
    ex = r["days"].set_index("date").loc[EXAMPLES[2026]]
    i = r["imp"]["mean"]
    L = ["# Milestone 4: the one test on 2026, in short", "",
         "## The most important result", "",
         f"**Our warning missed more high-demand days than in 2025.** It caught {wa['caught']} of {wa['high']} high days "
         f"({pct(wa['recall'])}) and missed {wa['missed']}. In 2025 it caught {pct(fw['recall'])}. Our goal was at least 80%, so "
         "**we did not reach it**, and missing a high day is our worse mistake.", "",
         f"- **When we warn, we are almost always right:** {wa['caught']} of {wa['caught'] + wa['false']} warnings ({pct(wa['precision'])}).",
         f"- **Our hourly forecast held up fairly well.** The average error is **{n(sa.loc['CatBoost', 'MAE'])} MW** on all days, against 838 MW in 2025. "
         f"That is about 3 times smaller than the baseline.",
         f"- **We do not beat the official forecast.** On the same days, it has an error of {n(off['MAE'])} MW and we have {n(ours['MAE'])} MW.", "",
         "## What we wanted and what we did", "",
         f"We wanted one honest test on a year the model has never seen. We trained CatBoost once, on {r['run']['train_days']} days of 2024 and 2025. "
         f"Then we forecast every complete day of 2026 up to December 25. The model, its settings and the warning rule were locked before. Nothing was changed after.", "",
         f"- **Set A:** all {len(r['days'])} complete days.",
         f"- **Set B:** the {len(r['db'])} days that also have an official forecast. The {f['gap_days']} missing days are all in winter, so B is easier than A.", "",
         "## The high-demand warning", "",
         f"We warn if our highest hour is at or above the limit of {n(r['run']['limit'])} MW.", ""]
    L += md(["Days", "Who", "High days", "Caught", "Missed", "False alarms", "Recall", "Precision"],
            [[s, who, w["high"], w["caught"], w["missed"], w["false"], pct(w["recall"]), pct(w["precision"])]
             for s, who, w in (("A", "CatBoost", wa), ("B", "Official forecast", wo), ("B", "CatBoost", wb))])
    L += ["", "Without July 25, the numbers for B are the same." if (r["wb2"]["caught"], r["wb2"]["false"], r["wb2_off"]["caught"], r["wb2_off"]["false"]) ==
          (wb["caught"], wb["false"], wo["caught"], wo["false"]) else "", "",
          "![Warnings](charts/warning_days.png)", "",
          "- **What you see:** every day of 2026. Red crosses are the high days we missed.",
          "- **How one point is made:** one dot is one day, with its real highest hour and our highest hour.",
          f"- **What it means:** on high days, our highest hour is {n(-f['peak'])} MW too low on average. In 2025 it was {n(-f['peak25'])} MW. "
          f"{f['near']} of the {wa['missed']} missed days were close: less than 500 MW below the limit.", "",
          "## Demand each hour", ""]
    q = r["sb2"]
    L += md(["Who", "Set A: MAE (MW)", "Set A: MAPE", "Set B: MAE (MW)", "Set B: MAPE", "Set B without July 25: MAE (MW)"],
            [[w, n(sa.loc[w, "MAE"]) if w in sa.index else "–", f"{sa.loc[w, 'MAPE']:.1f}%" if w in sa.index else "–",
              n(sb.loc[w, "MAE"]), f"{sb.loc[w, 'MAPE']:.1f}%", n(q.loc[w, "MAE"])] for w in WHO.values()])
    L += ["", "![Error by month](charts/by_month.png)", "",
          "- **What you see:** the average error in each month.",
          "- **How one point is made:** one point is the average of all hourly errors in that month.",
          f"- **What it means:** winter is the hardest. 8 of our 10 worst days are between January 15 and February 6. On {f['cold_days']} of the days in that time, "
          "the forecast temperature was lower than on any training day.", "",
          "## 2025 against 2026", ""] + table_compare(r, f)
    L += ["", "**Why is it different?** We cannot prove it, but these are likely reasons:", "",
          f"- **We were too low more often.** On average we were {n(-f['bias'])} MW too low, against {n(-f['bias25'])} MW in 2025. From May on, we were too low "
          "in every month. Demand may have grown, and the model did not learn from 2026.",
          f"- **Very cold days.** On {f['cold_days']} days in January and February, it got colder than anything the model had learned from.",
          f"- **Set B looks as good as 2025, but it has fewer winter days.** On the same dates of 2025 the error was {n(f['fold_same'].loc['CatBoost', 'MAE'])} MW, so {n(ours['MAE'])} MW is a little worse.",
          "- **Luck.** With so few high days, a few days more or less change the recall a lot.", "",
          "## Which inputs matter most?", "",
          "![Inputs](charts/importance.png)", "",
          "- **What you see:** how much the error grows when we mix up one input.",
          "- **How one point is made:** we give each hour the value of another hour, and measure the error again.",
          f"- **What it means:** the forecast temperature matters most (+{n(i.iloc[0])} MW), then the hour of the day (+{n(i.iloc[1])} MW). Holidays matter little on average, because there are few of them.", "",
          "## Our example days", "",
          "![Example days](charts/example_days.png)", "",
          "- **What you see:** the third Wednesday of July, in 2025 and in 2026.",
          "- **How one point is made:** one forecast for one hour, made without any demand from the day before.",
          f"- **What it means:** on July 15, 2026 our average error was {n(f['ex_ours'][2026])} MW, the official one {n(f['ex_off'][2026])} MW. "
          f"Our highest hour was {n(ex['real_peak'] - ex['our_peak'])} MW too low, but still above the limit, so we warned correctly.", "",
          "## Problems we found", "",
          f"- An energy manager who uses only our warning would have been surprised on {wa['missed']} high days. The official forecast missed {wo['missed']} on set B, and we missed {wb['missed']}.",
          "- A lower cutoff for the warning would catch more days, but also give more false alarms. We may not change it now: choosing it from 2026 would make the test unfair.", "",
          "## What is next", "",
          "Milestone 5: a small web page that shows these forecasts, and a README.", "",
          "---", "", "All tables, the 10 worst days and step-by-step explanations: [details.md](details.md).", ""]
    (out / "report.md").write_text("\n".join(L))


# ---------- details ----------

def write_details(r, f, out):
    from compare import six
    a, d, sa, sb, wa = r["a"], r["days"], r["sa"], r["sb"], r["wa"]
    x, run, day = r["x"], r["run"], EXAMPLES[2026]
    ex, m, h = f["ex"][2026], r["month"], r["hour"]
    L = ["# Milestone 4 details: the one test on 2026", "",
         f"The forecasts were made once by `src/final_test.py` on {run['run_at']}, with the code of commit `{run['commit']}`. This file is made by `src/final_report.py`, "
         "which only reads the saved forecasts. The short version is [report.md](report.md).", "",
         f"**The most important result:** the warning caught {wa['caught']} of {wa['high']} high days ({pct(wa['recall'])}), against {pct(f['fold_w']['recall'])} in 2025. "
         f"The hourly error is {n(sa.loc['CatBoost', 'MAE'])} MW on all complete days, against {n(f['fold'].loc['CatBoost', 'MAE'])} MW in 2025.", "",
         "## 1. What we did, with before and after", "",
         "### Step 1: choose the training days", "", "**Before** (5 days around the end of 2025, hour 17):", ""]
    near = x[x["date"].between("2025-12-29", "2026-01-02") & (x["hour"] == 17)]
    L += table(near[["date", "hour", "temp_f", "same_hour_d2", "demand"]]) + ["", "**After** (what each day is used for):", ""]
    L += table(pd.DataFrame({"date": near["date"], "used_for": ["training", "training", "nothing (gap day)", "test", "test"]})) + [
        "", f"- **What:** training ends on {run['train_last_day']}. It has {run['train_days']} days and {run['train_hours']:,} hours.",
        "- **Why:** on the morning of December 31 we predict January 1, and the demand of December 31 is not complete yet.",
        "- **Where:** `src/final_test.py`, `training_rows`.", ""]
    L += ["### Step 2: choose the test days", "", "**Before** (hour 17 of 5 days):", ""]
    pick = pd.to_datetime(["2026-01-16", "2026-01-17", "2026-07-15", "2026-07-25", "2026-11-01"])
    q = x[x["date"].isin(pick) & (x["hour"] == 17)]
    if len(q) < 5:       # November 1 is in the file, but without real demand
        q = pd.concat([q, F.build_hourly(F.load_hourly()).query("date == '2026-11-01' and hour == 17")]).drop_duplicates("utc_end")
    in_a, in_b = q["date"].isin(d["date"]), q["date"].isin(r["db"]["date"])
    L += table(q[["date", "demand", "forecast"]]) + ["", "**After:**", ""] + table(pd.DataFrame({
        "date": q["date"], "set_A": np.where(in_a, "yes", "no"), "set_B": np.where(in_b, "yes", "no"),
        "set_B_without_July_25": np.where(in_b & (q["date"] != BAD_DAY), "yes", "no")})) + [
        "", f"- **What:** set A has {len(d)} days ({len(a):,} hours), set B has {len(r['db'])} days ({len(r['b']):,} hours), and B without July 25 has {len(r['db2'])} days ({len(r['b2']):,} hours).",
        "- **Why:** everyone in one table must be scored on the same hours.",
        "- **Where:** `src/final_test.py`, `test_rows`; `src/final_report.py`, `analyse`.", ""]
    hrs = [15, 16, 17, 18, 19]
    e5 = ex[ex["hour"].isin(hrs)]
    L += ["### Step 3: from inputs to a forecast", "", "**Before** (July 15, 2026):", ""] + table(
        x[(x["date"] == day) & x["hour"].isin(hrs)][["hour", "temp_f", "humidity", "same_hour_d2", "same_hour_d7", "avg_d8_d2"]]) + ["", "**After:**", ""] + table(
        pd.DataFrame({"hour": e5["hour"], "our_forecast": e5["our_forecast"].round().astype(int), "real_demand": e5["real_demand"].astype(int),
                      "error": (e5["our_forecast"] - e5["real_demand"]).abs().round().astype(int)})) + [
        "", "- **What:** the trained model turns the inputs of one hour into MW.", "- **Why:** this is the forecast we score.",
        "- **Where:** `src/final_test.py`, `forecast_year`.", ""]
    v = d[d["date"].between(day - pd.Timedelta(days=2), day + pd.Timedelta(days=3))]
    v = v.iloc[1:]
    L += ["### Step 4: from 24 hours to one warning", "", "**Before** (5 of the 24 hours of July 15, 2026):", ""] + table(
        pd.DataFrame({"date": e5["date"], "hour": e5["hour"], "our_forecast": e5["our_forecast"].round().astype(int)})) + ["", "**After** (one row per day):", ""] + table(
        pd.DataFrame({"date": v["date"], "our_highest_hour": v["our_peak"].round().astype(int), "limit": v["limit"].round().astype(int),
                      "above_limit": v["above_limit"].round().astype(int), "warning": v["our_warning"], "real_highest_hour": v["real_peak"].astype(int), "really_high": v["high"]})) + [
        "", "- **What:** we keep the highest of the 24 forecasts and warn if it is at or above the limit.",
        f"- **Why:** the limit ({run['limit']:,} MW) is the top 10% of the daily peaks of the training days.", "- **Where:** `src/final_test.py`, `days_table`.", ""]
    te = X.test_rows(x, X.PERIODS[2026])
    mixed = te["temp_f"].to_numpy()[np.random.default_rng(T.SEED).permutation(len(te))]
    pos = np.flatnonzero((te["date"] == day) & te["hour"].isin(hrs))
    L += ["### Step 5: mix up one input (for feature importance)", "", "**Before and after** (temperature, first of the 5 times):", ""] + table(
        pd.DataFrame({"date": te["date"].iloc[pos], "hour": te["hour"].iloc[pos], "temp_f_before": te["temp_f"].iloc[pos], "temp_f_after": mixed[pos]})) + [
        "", "- **What:** each hour gets the temperature of another hour of 2026, picked at random. Its heating and cooling degrees move with it.",
        "- **Why:** if the error grows a lot, the model needs this input.", "- **Where:** `src/final_test.py`, `importance`. The saved forecasts are not changed.", ""]

    L += ["## 2. All results", "", "### Each hour, set A", ""] + table_a(r) + ["", "### Each hour, set B", ""] + table_b(r)
    L += ["", f"On July 25 the official forecast had an error of {n(f['off_bad'])} MW, because one part of it was far too low for 13 hours. Leaving that day out changes little.", "",
          f"On {f['beat']} of the {f['both_days']} days of set B, our average error was smaller than the official one.", "",
          "### The warning", ""] + table_warning(r)
    L += ["", "**Confusion matrix, CatBoost, set A:**", ""] + md(["", "We warned", "We did not warn"],
        [["Really high", f"{wa['caught']} (caught)", f"{wa['missed']} (missed)"], ["Not high", f"{wa['false']} (false alarms)", wa["quiet"]]])
    L += ["", f"**PR-AUC, CatBoost, set A: {r['prauc']:.2f}** (0.90 on the 2025 folds; always saying the same would give {wa['high'] / wa['days']:.2f}). "
          "So our highest hour still puts the days in a good order. The limit is what cuts off too many high days, because our highest hours are too low.", "",
          "### The high days we missed", ""] + md(["Day", "Real highest hour (MW)", "Our highest hour (MW)", "Below the limit by (MW)", "Official warning"],
        [[f"{MONTHS[t.date.month]} {t.date.day}", n(t.real_peak), n(t.our_peak), n(-t.above_limit),
          "missing" if pd.isna(t.official_warning) else "yes" if t.official_warning else "**no**"] for t in f["missed"].itertuples()])
    fa = d[(d["high"] == 0) & (d["our_warning"] == 1)]
    L += ["", "**False alarms:** " + ", ".join(f"{MONTHS[t.date.month]} {t.date.day} (real highest hour {n(t.real_peak)} MW)" for t in fa.itertuples()) + ".", "",
          "## 3. Where the errors are", "", "### By month", ""] + table_month(r) + ["", "### By hour", ""] + table_hour(r)
    L += ["", "### The 10 worst days", ""] + table_worst(r)
    L += ["", f"The rules for the reasons were written before the test: a holiday, a forecast temperature at least {BIG_TEMP_CHANGE_F}°F different from two days before, or an official error at least "
          f"{HARD_FOR_OFFICIAL} times its usual one. They give **likely** reasons, not proof. If no rule fits, we write \"unknown\". We have no real measured weather, so we cannot say if the weather forecast was wrong.", "",
          f"**Seen only after the test:** the lowest forecast temperature in training was {f['train_min']:.0f}°F. In 2026 it went down to {f['test_min']:.0f}°F, and {f['cold_days']} days had hours colder than any training hour. "
          "A tree model cannot guess what happens beyond what it has seen. This may explain some of the winter errors, but we did not plan this check.", "",
          "## 4. 2025 against 2026", ""] + table_compare(r, f, details=True)
    s26, s25, sm = sb.loc["CatBoost", "MAE"], f["fold"].loc["CatBoost", "MAE"], f["fold_same"]
    base_same = sm.loc["Baseline (same hour last week)", "MAE"]
    first, last = m.loc[1:4], m.loc[9:12]
    wavg = lambda t: float((t["bias_a"] * t["days_a"]).sum() / t["days_a"].sum())  # noqa: E731
    L += ["", f"\"Same dates as set B\" means the 2025 folds without January 17 to February 11. **This column was added after the test,** because set B has fewer winter days and looked better than it is. "
          f"Against it, our error grew by {s26 / sm.loc['CatBoost', 'MAE'] - 1:.0%}, and the baseline's by {sb.loc['Baseline (same hour last week)', 'MAE'] / base_same - 1:.0%}.", "",
          "The reasons from the plan, one by one:", ""]
    L += md(["Possible reason", "What we see", "Likely?"], [
        ["2026 was a harder year", f"On the same dates, the baseline got worse ({n(base_same)} → {n(sb.loc['Baseline (same hour last week)', 'MAE'])} MW), but the official forecast did not "
         f"({n(sm.loc['Official forecast', 'MAE'])} → {n(sb.loc['Official forecast', 'MAE'])} MW)", "Not clear"],
        ["Demand moved to a new level", f"We are {n(-f['bias'])} MW too low on average, against {n(-f['bias25'])} MW on the folds: {n(-wavg(first))} MW in January to April and {n(-wavg(last))} MW in September to December. "
         f"The average demand is {n(f['demand26'])} MW, against {n(f['demand25'])} MW in 2025. Weather can also cause this", "Likely, not proven"],
        ["We trained only once", f"In the rehearsal, training once gave {n(f['reh'].loc['CatBoost', 'MAE'])} MW, and the folds, which trained five times, gave {n(s25)} MW. The recall in the rehearsal was even higher ({pct(f['reh_w']['recall'])})", "Only a small part"],
        ["More training days than the folds had", "Could make the error lower. We cannot separate it", "Unknown"],
        ["Luck in choosing the settings", "838 MW was the best of many tries, so a little of it was luck", "Likely a small part"],
        ["A different number of high days", f"{wa['high']} of {wa['days']} days were high ({wa['high'] / wa['days']:.0%}), against {f['fold_w']['high']} of {f['fold_w']['days']} in 2025 ({f['fold_w']['high'] / f['fold_w']['days']:.0%}). "
         "One day changes the recall by about 1.4 points", "Luck may explain part of the lower recall"]])
    L += ["", f"**Why more missed days, but a similar hourly error?** The warning looks only at the highest hour of the day. On high days that hour was {n(-f['peak'])} MW too low on average, against {n(-f['peak25'])} MW in 2025. "
          "The average error over all hours hides this.", "", "## 5. Which inputs matter most", ""] + table_importance(r)

    # step by step
    three, err = e5.iloc[:3], (e5["our_forecast"] - e5["real_demand"]).abs().round().iloc[:3].astype(int).tolist()
    mj, i = m.loc[7], r["imp"].iloc[0]
    h17 = a[a["hour"] == 17]
    ours_mae = sa.loc["CatBoost", "MAE"]
    L += ["", "## 6. Every measure and chart, step by step", ""]
    L += six("MAE: the average error", [
        "how many MW we are wrong in a normal hour.", "made-up numbers: the errors are 100, 300 and 200 MW. (100 + 300 + 200) / 3 = 200 MW.",
        f"hours 15 to 17 of July 15, 2026 have errors of {err[0]:,}, {err[1]:,} and {err[2]:,} MW, so on average {sum(err) / 3:,.0f} MW. Over all {len(a):,} hours of set A it is {n(ours_mae)} MW.",
        "2 forecasts on set A, and 3 forecasts on B and on B without July 25: 8 averages.", "`np.mean(np.abs(pred - real))`",
        "the normal size of our error. It hides extreme days, and if we are too high or too low."])
    L += six("RMSE: big misses count more", [
        "an average error in which a big miss counts much more.", "made-up numbers: errors 100, 300 and 200. Squares: 10,000 + 90,000 + 40,000 = 140,000. Divided by 3 = 46,667. The square root is 216 MW, more than the MAE of 200.",
        f"over the {len(a):,} hours of set A: {n(sa.loc['CatBoost', 'RMSE'])} MW, against an MAE of {n(ours_mae)} MW.", "the same 8 cases as for the MAE.", "`np.sqrt(np.mean((pred - real) ** 2))`",
        "a big gap between RMSE and MAE means some very bad hours. It does not say which ones."])
    L += six("MAPE: the error in percent", [
        "how many percent we are wrong.", "made-up numbers: errors 100, 300 and 200 MW, real demand 10,000, 10,000 and 20,000 MW. That is 1%, 3% and 1%, so on average 1.7%.",
        f"over the {len(a):,} hours of set A: {sa.loc['CatBoost', 'MAPE']:.1f}%.", "the same 8 cases as for the MAE.", "`np.mean(np.abs(pred - real) / real) * 100`",
        "easy to compare with other areas. An error of the same size counts more when demand is low."])
    L += six("The warning: recall and precision", [
        "how many high days we catch, and how many of our warnings are right. One dot in the chart is one day.",
        "made-up numbers: 3 high days, and we warn on 2 of them and on 1 normal day. Recall = 2 / 3 = 67%. Precision = 2 / 3 = 67%.",
        f"{wa['high']} high days in set A. Recall = {wa['caught']} / {wa['high']} = {pct(wa['recall'])}. Precision = {wa['caught']} / {wa['caught'] + wa['false']} = {pct(wa['precision'])}.",
        f"{wa['caught']} + {wa['missed']} + {wa['false']} + {wa['quiet']} = {wa['days']} dots.", "`d[\"our_warning\"] = (d[\"our_peak\"] >= limit).astype(int)`",
        "the mistakes that matter for an energy manager. It hides how close a missed day was; the chart shows that."], "warning_days.png")
    L += six("PR-AUC", [
        "one number for how well our highest hour puts high days before normal days, for every possible cutoff.",
        "made-up numbers: three days in order of our highest hour are high, not high, high. At the first high day 1 of 1 is right (100%), at the second 2 of 3 (67%). The average is 83%.",
        f"the {wa['days']} days of set A, with {wa['high']} high days: {r['prauc']:.2f}.", "one number for set A. The official forecast is compared only by its yes or no.", "`average_precision_score(days[\"high\"], days[\"our_peak\"])`",
        "the order of the days is good. It does not say if the limit we use is a good cutoff."])
    L += six("Error by month", [
        "in which months we are more wrong.", "made-up numbers: three July hours with errors 500, 900 and 700 MW give one point: 700 MW.",
        f"July 2026 has {int(mj['days_a'])} days x 24 = {int(mj['days_a']) * 24} hours. Our average error is {n(mj['ours_a'])} MW, the official one {n(mj['official_b'])} MW.",
        "12 months x 2 lines = 24 averages. In January and February the two lines cover different days; the table in section 3 has both on the same days.",
        "`(t[c] - t[\"real_demand\"]).abs().groupby(month).mean()`", "winter is the hardest. An average hides single very bad days, such as January 31."], "by_month.png")
    L += six("Error by hour", [
        "at which time of the day we are more wrong.", "made-up numbers: hour 17 on three days has errors 800, 1,000 and 1,200 MW, so its point is 1,000 MW.",
        f"hour 17 has {len(h17)} days in set A, with an average error of {n(h.loc[17, 'ours_a'])} MW. The chart uses set B: {n(h.loc[17, 'ours_b'])} MW for us and {n(h.loc[17, 'official_b'])} MW for the official forecast.",
        "24 hours x 2 lines = 48 averages, on the same days for both.", "`(t[c] - t[\"real_demand\"]).abs().groupby(t[\"hour\"]).mean()`",
        f"the evening is the hardest (hour 19 on set A: {n(h.loc[19, 'ours_a'])} MW). It mixes winter and summer, which have their peaks at different hours."], "by_hour.png")
    L += six("The 10 worst days", [
        "the days with our biggest average error.", "made-up numbers: day 1 has 900 MW, day 2 has 2,500 MW, day 3 has 700 MW. The worst day is day 2.",
        f"each of the {len(d)} days of set A gets one average of its hours. The 10 highest are in section 3.", "10 rows from 358 daily averages.", "`errors.nlargest(10, \"ours\")`",
        "where the model fails. The likely reasons are simple rules, not proof."])
    L += six("The two example days", [
        "real demand and the two forecasts, hour by hour.", "made-up numbers: at hour 17 real demand is 32,000 and our forecast 31,500, so the two lines are 500 MW apart.",
        f"July 15, 2026: our average error is {n(f['ex_ours'][2026])} MW, the official one {n(f['ex_off'][2026])} MW. July 16, 2025 (from fold 3): {n(f['ex_ours'][2025])} and {n(f['ex_off'][2025])} MW.",
        "2 days x 3 lines x 24 hours = 144 points.", "`ax.plot(e[\"hour\"], e[c])`",
        "how an error looks on a real day. Two days say nothing about the whole year. 2026 was chosen by a rule before the test: the third Wednesday of July."], "example_days.png")
    L += six("Which inputs matter most", [
        "how much worse the forecast gets without a useful value of one input.", "made-up numbers: the error is 900 MW. With mixed-up humidity it is 1,000 MW three times, so humidity gets 1,000 − 900 = 100 MW.",
        f"temperature mixed up 5 times over {len(a):,} hours: the MAE grows by {n(i['min'])} to {n(i['max'])} MW, {n(i['mean'])} MW on average.",
        "9 inputs x 5 times = 45 new errors, averaged to 9 bars.", "`E.mae(model.predict(mixed), y) - start`",
        "what the model relies on. It does not show causes. The past-demand inputs are alike and can replace each other, so each looks less important than it is. Holidays are few, so their average effect looks small."], "importance.png")
    L += ["## 7. The files for the app", "",
          "- `predictions_2026.csv`: one row per hour. `days_2026.csv`: one row per day. The official columns are empty on the 26 days without an official forecast.",
          "- `run_2026.json`: when the test ran, with which code, settings and limit. `importance_2026.csv`: the 45 importance values.", ""]
    (out / "details.md").write_text("\n".join(L))


def main():
    before = folds_2025()
    if "--rehearsal" in sys.argv:       # only tables and charts, to check this script on 2025
        r = analyse(2025, X.REHEARSAL_OUT)
        make_charts(r, before, X.REHEARSAL_OUT / "charts")
        for t in (table_a, table_b, table_warning, table_month, table_hour, table_worst, table_importance):
            print("\n".join(t(r)), "\n")
        return
    r = analyse(2026, OUT)
    f = facts(r, before)
    make_charts(r, before, OUT / "charts")
    write_report(r, f, OUT)
    write_details(r, f, OUT)
    print("Wrote report.md, details.md and 5 charts in reports/m4/")


if __name__ == "__main__":
    main()
