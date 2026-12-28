"""EXTRA, only for learning: how would the other milestone 3 models have done on 2026?
This was done after the final test. CatBoost and the warning rule stay final, whatever it shows.

  .venv/bin/python src/extra_compare.py --rehearsal   train up to 2024-12-30, forecast 2025
  .venv/bin/python src/extra_compare.py               THE RUN: train up to 2025-12-30, forecast 2026 (only once)
  .venv/bin/python src/extra_compare.py --report      read the saved forecasts, make the chart and comparison.md

It never changes a file of the final test. The 2026 forecasts of CatBoost are read from that test.
"""
from pathlib import Path
import json
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare as C  # noqa: E402
import evaluate as E  # noqa: E402
import features as F  # noqa: E402
import final_report as R  # noqa: E402
import final_test as X  # noqa: E402
import stack as S  # noqa: E402
import train as T  # noqa: E402
from explore import style, BLUE, INK  # noqa: E402

BEST = F.ROOT / "reports" / "m3" / "best_params.json"
OUT = X.OUT
FILES = ["comparison_hours_{y}.csv", "comparison_days_{y}.csv", "comparison_run_{y}.json"]
FINAL = "CatBoost"
FINAL_WARNING = "CatBoost above the limit (final)"
LATE = ["Average of 3", "Stack"]                 # scored on folds 2 to 5 only in 2025
SPRING = pd.Timestamp("2026-03-15")              # folds 2 to 5 of 2025 start on March 15
n = E.n


# ---------- training and forecasting ----------

def milestone3():
    """The milestone 3 comparison: fold predictions, the setting of each model, and the warning cutoffs."""
    r = C.compare(*C.load())
    labels = dict(zip(r["best_hourly"]["model"], r["best_hourly"]["label"]))
    cutoffs = r["daily"].set_index("who").loc[list(T.DAILY_GRID), "cutoff"].to_dict()
    return r, labels, cutoffs


def stack_weights(r, labels, first_test_day):
    """Weights from the 2025 fold predictions. The day before the first test day (Dec 31) is left out."""
    return {m: float(w) for m, w in S.learn_weights(r["hp"], labels, first_test_day).items()}


def add_teams(t, weights):
    """Add the average of the three boosting models and, if there are weights, the stack."""
    t = t.copy()
    t["Average of 3"] = t[S.AVERAGE_OF].mean(axis=1)
    if weights:
        t["Stack"] = sum(w * t[m] for m, w in weights.items())
    return t


def forecast_hours(x, p, final_hours, weights):
    """Train every hourly model once. CatBoost is trained only for its training error."""
    settings = {m: b["settings"] for m, b in json.loads(BEST.read_text())["hourly"].items()}
    if (FINAL, settings[FINAL]) != X.locked():
        sys.exit("STOP: the CatBoost settings are not the locked ones.")
    tr, te = X.training_rows(x, p), X.test_rows(x, p)
    if not np.array_equal(te["utc_end"], final_hours["utc_end"]):
        sys.exit("STOP: the test hours are not the ones of the final test.")
    known, new = pd.DataFrame(index=tr.index), final_hours.drop(columns="our_forecast")
    for name, s in settings.items():
        m = T.make_hourly(name, s).fit(tr[F.HOURLY_FEATURES], tr["demand"])
        known[name] = m.predict(tr[F.HOURLY_FEATURES])
        # XGBoost gives 32-bit numbers. Going through text gives the same values as the saved milestone 3 file.
        new[name] = final_hours["our_forecast"] if name == FINAL else m.predict(te[F.HOURLY_FEATURES]).round(3).astype(str).astype(float)
    known, new = add_teams(known, weights), add_teams(new, weights)
    return new, {m: round(E.mae(known[m], tr["demand"]), 1) for m in known}


def forecast_days(d, p, final_days, cutoffs):
    """Train the three warning models once and use the cutoffs of milestone 3."""
    settings = {m: b["settings"] for m, b in json.loads(BEST.read_text())["daily"].items()}
    tr = T.between(F.usable_days(d), p["train_start"], p["train_end"])
    tr = tr.assign(high=(tr["peak"] >= F.high_limit(d, p)).astype(int))
    tr = tr[tr[F.DAILY_FEATURES].notna().all(axis=1)]
    te = d.set_index("date").loc[final_days["date"], F.DAILY_FEATURES]
    if te.isna().any().any():
        sys.exit("STOP: a test day has a missing input for the warning models.")
    out = final_days[["date", "real_peak", "limit", "high", "official_warning"]].copy()
    out[FINAL_WARNING] = final_days["our_warning"]
    for name, s in settings.items():
        score = T.score_of(T.make_daily(name, s).fit(tr[F.DAILY_FEATURES], tr["high"]), te).round(6)
        out["score " + name], out[name] = score, (score >= cutoffs[name]).astype(int)
    return out


def refuse(out=None, status=None):
    """The reason why the 2026 run may not start, or None."""
    old = [f.format(y=2026) for f in FILES if ((out or OUT) / f.format(y=2026)).exists()]
    if old:
        return f"the 2026 comparison already exists: {', '.join(old)}. It runs only once."
    if status is None:
        status = subprocess.run(["git", "status", "--porcelain", "--", *X.CODE, "reports/m3", "reports/m4"], cwd=F.ROOT,
                                check=True, capture_output=True, text=True).stdout
    return "there are changes that are not committed:\n" + status if status.strip() else None


def run(year, out, x, d):
    r, labels, cutoffs = milestone3()
    p = X.PERIODS[year]
    final_hours, final_days, _, _ = R.read(year, out)
    # 2025 has no earlier fold predictions, so the rehearsal has no stack.
    weights = stack_weights(r, labels, p["test_start"]) if year == 2026 else None
    hours, train_mae = forecast_hours(x, p, final_hours, weights)
    days = forecast_days(d, p, final_days, cutoffs)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=F.ROOT, check=True,
                            capture_output=True, text=True).stdout.strip()
    hours.to_csv(out / f"comparison_hours_{year}.csv", index=False)
    days.to_csv(out / f"comparison_days_{year}.csv", index=False)
    (out / f"comparison_run_{year}.json").write_text(json.dumps({
        "note": "Extra comparison for learning, made after the final test. It changes no choice.",
        "commit": commit, "run_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "training_mae": train_mae, "stack_weights": weights, "warning_cutoffs": cutoffs}, indent=2) + "\n")
    print(f"{year}: {len(hours):,} hours and {len(days)} days saved in {out.relative_to(F.ROOT)}/ (commit {commit}). No scores were printed.")
    return hours, days, r, labels


def same_as_fold1(hours, days, r, labels):
    """Biggest difference with fold 1 of milestone 3, for every model."""
    hp, dp = r["hp"][r["hp"]["fold"] == 1], r["dp"][r["dp"]["fold"] == 1]
    a, b = hp.merge(hours, on="utc_end", suffixes=("_m3", "")), dp.merge(days, on="date", suffixes=("_m3", ""))
    if (len(a), len(b)) != (len(hp), len(dp)):
        return {"rows missing": float("inf")}
    out = {m: float((a[lab] - a[m]).abs().max()) for m, lab in labels.items()}
    for q in r["best_daily"].itertuples():
        out["Warning: " + q.model] = float(max((b[q.label] - b["score " + q.model]).abs().max(),
                                               (b["warn_" + q.model] - b[q.model]).abs().max()))
    return out


# ---------- scores ----------

def analyse(year, out):
    hours = pd.read_csv(out / f"comparison_hours_{year}.csv", parse_dates=["utc_end", "date"])
    days = pd.read_csv(out / f"comparison_days_{year}.csv", parse_dates=["date"])
    info = json.loads((out / f"comparison_run_{year}.json").read_text())
    r, labels, _ = milestone3()
    models = list(info["training_mae"])
    old, late = r["hourly"].set_index("who")["MAE"], r["comb"]["table"]["MAE"]
    full = hours.groupby("date")["official_forecast"].transform(lambda s: s.notna().all())
    sets = {"A": hours, "B": hours[full]}
    tables = {}
    for key, h in sets.items():
        t = pd.DataFrame({"train": pd.Series(info["training_mae"]), "fold": old.reindex(models), "late": late.reindex(models),
                          "MAE": {m: E.mae(h[m], h["real_demand"]) for m in models},
                          "MAPE": {m: E.mape(h[m], h["real_demand"]) for m in models}}).loc[models]
        t["rank"], t["rank_late"] = t["MAE"].rank().astype(int), t["late"].rank()
        tables[key] = t
    spring = hours[hours["date"] >= SPRING.replace(year=year)]
    d25 = r["daily"].set_index("who")
    warn, who = {}, [FINAL_WARNING] + list(T.DAILY_GRID)
    for key, d in (("A", days), ("B", days[days["official_warning"].notna()])):
        warn[key] = {w: R.warning_scores(d, w) for w in who}
        if key == "B":
            warn[key] = {"Official forecast above the limit": R.warning_scores(d, "official_warning"), **warn[key]}
    return {"year": year, "info": info, "models": models, "sets": sets, "tables": tables, "warn": warn, "days": days,
            "spring": pd.Series({m: E.mae(spring[m], spring["real_demand"]) for m in models}), "spring_days": spring["date"].nunique(),
            "ref": {k: {w: (E.mae(h[c], h["real_demand"]), E.mape(h[c], h["real_demand"]))
                        for w, c in (("Baseline (same hour last week)", "baseline"), ("Official forecast", "official_forecast"))
                        if h[c].notna().all()} for k, h in sets.items()},
            "old": old, "old_late": late,
            "warn25": {w: d25.loc["Best hourly model, above the limit" if w == FINAL_WARNING else w] for w in
                       ["Official forecast above the limit"] + who}}


# ---------- chart and tables ----------

def chart(a, path):
    t = a["tables"]["A"].sort_values("MAE", ascending=False)
    ys = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for y, (m, v) in zip(ys, t.iterrows()):
        part = m in LATE
        old = v["late"] if part else v["fold"]
        ax.barh(y + 0.2, old, height=0.36, color="#bdbdbd", hatch="///" if part else None, edgecolor="white", linewidth=0)
        ax.barh(y - 0.2, v["MAE"], height=0.36, color=BLUE)
        ax.text(old + 12, y + 0.2, n(old) + (" (folds 2 to 5 only)" if part else ""), va="center", color=INK, fontsize=9)
        ax.text(v["MAE"] + 12, y - 0.2, n(v["MAE"]), va="center", color=INK, fontsize=9)
    ax.set_yticks(ys, [f"{m} (final)" if m == FINAL else m for m in t.index])
    keys = [plt.Rectangle((0, 0), 1, 1, color="#bdbdbd"),
            plt.Rectangle((0, 0), 1, 1, facecolor="#bdbdbd", hatch="///", edgecolor="white", linewidth=0),
            plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    ax.legend(keys, ["2025, all five folds", "2025, folds 2 to 5 only (no winter start)", f"{a['year']}, all complete days"], frameon=False,
              loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=3, fontsize=9)
    ax.set_xlim(0, max(t["MAE"].max(), t["fold"].max()) * 1.12)
    style(ax, "Average error of every model (shorter is better)", "MAE (MW)", "")
    ax.grid(axis="y", visible=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    R.finish(fig, path)


def show(m):
    return f"**{m} (final)**" if m == FINAL else m


def hourly_table(a, key):
    rows = [[show(m), n(v["train"]), f"{n(v['late'])} *" if m in LATE else n(v["fold"]), n(v["MAE"]), f"{v['MAPE']:.1f}%", v["rank"]]
            for m, v in a["tables"][key].sort_values("MAE").iterrows() for v in [v.to_dict() | {"rank": int(v["rank"])}]]
    for w, (mae, mape) in a["ref"][key].items():
        rows.append([w, "–", n(a["old"][w]), n(mae), f"{mape:.1f}%", "–"])
    return R.md(["Who", "Training MAE", "2025 fold MAE", f"{a['year']} MAE", f"{a['year']} MAPE", "Rank"], rows)


def order_table(a):
    """Everyone on the same part of the year: March 15 to the end."""
    old, new = a["old_late"][a["models"]], a["spring"]
    ro, rn = old.rank().astype(int), new.rank().astype(int)
    return R.md(["Who", "2025, folds 2 to 5: MAE", "Rank", f"{a['year']}, from March 15: MAE", "Rank", "Change"],
                [[show(m), n(old[m]), ro[m], n(new[m]), rn[m], f"{new[m] / old[m] - 1:+.0%}".replace("-", "−")]
                 for m in new.sort_values().index])


def warning_table(a, key):
    rows = []
    for w, s in a["warn"][key].items():
        o = a["warn25"][w]
        rows.append([f"**{w}**" if w == FINAL_WARNING else w, s["caught"], s["missed"], s["false"], R.pct(s["recall"]),
                     R.pct(s["precision"]), f"{R.pct(o['recall'])} / {R.pct(o['precision'])}"])
    high = a["warn"][key][FINAL_WARNING]["high"]
    return R.md(["Who", f"Caught (of {high})", "Missed", "False alarms", "Recall", "Precision", "2025 recall / precision"], rows)


def print_all(a):
    for t in (hourly_table(a, "A"), hourly_table(a, "B"), order_table(a), warning_table(a, "A"), warning_table(a, "B")):
        print("\n".join(t), "\n")
    print(a["info"])


def main():
    if "--rehearsal" in sys.argv:
        x, d = T.load_tables()                       # cut at the end of 2025
        diff = same_as_fold1(*run(2025, X.REHEARSAL_OUT, x, d))
        for m, v in diff.items():
            print(f"  {m}: biggest difference with fold 1 = {v}")
        chart(analyse(2025, X.REHEARSAL_OUT), X.REHEARSAL_OUT / "charts" / "comparison.png")
        ok = max(diff.values()) == 0
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    if "--report" in sys.argv:
        a = analyse(2026, OUT)
        chart(a, OUT / "charts" / "comparison.png")
        print_all(a)
        return
    why = refuse()
    if why:
        sys.exit(f"REFUSED: {why}")
    h = F.load_hourly()
    run(2026, OUT, F.build_hourly(h), F.build_daily(h))


if __name__ == "__main__":
    main()
