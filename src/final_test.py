"""Milestone 4: train the locked model once and forecast a whole year it has never seen.

  .venv/bin/python src/final_test.py --rehearsal   train up to 2024-12-30, forecast 2025
  .venv/bin/python src/final_test.py               THE REAL TEST: train up to 2025-12-30, forecast 2026

The real test runs only once: it refuses if 2026 results exist or if the code is not committed.
It saves the forecasts and prints no scores. The scores are made by src/final_report.py.
"""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402
import features as F  # noqa: E402
import train as T  # noqa: E402

CHOICES = F.ROOT / "reports" / "m3" / "choices.json"
OUT = F.ROOT / "reports" / "m4"
REHEARSAL_OUT = F.PROCESSED / "m4_rehearsal"
CODE = ["src", "tests", "requirements.txt", "reports/m3/choices.json"]   # must be committed before the test
FILES = ["predictions_{y}.csv", "days_{y}.csv", "run_{y}.json", "importance_{y}.csv"]

PERIODS = {
    2025: {"train_start": F.TRAIN_START, "train_end": pd.Timestamp("2024-12-30"),
           "test_start": pd.Timestamp("2025-01-01"), "test_end": pd.Timestamp("2025-12-31")},
    2026: {"train_start": F.TRAIN_START, "train_end": pd.Timestamp("2025-12-30"),
           "test_start": pd.Timestamp("2026-01-01"), "test_end": pd.Timestamp("2026-12-25")},
}
# Inputs that are mixed up together: all three temperature columns come from the same temperature.
GROUPS = {
    "Temperature (with heating and cooling degrees)": ["temp_f", "heating_deg", "cooling_deg"],
    "Humidity": ["humidity"], "Hour": ["hour"], "Weekday": ["weekday"], "Month": ["month"], "Holiday": ["is_holiday"],
    "Same hour, 2 days before": ["same_hour_d2"], "Same hour, 7 days before": ["same_hour_d7"],
    "Average of the last complete week": ["avg_d8_d2"],
}
REPEATS = 5


def locked():
    """The model name and settings from choices.json. Stops if the choice is not the one we approved."""
    c = json.loads(CHOICES.read_text())
    if c["warning"]["rule"] != "warn if its highest predicted hour is at or above the limit":
        sys.exit("STOP: the warning rule in choices.json is not the approved one.")
    return c["hourly"]["model"], c["hourly"]["settings"]


def training_rows(x, p):
    tr = T.between(x, p["train_start"], p["train_end"])
    return tr[tr[F.HOURLY_FEATURES + ["demand"]].notna().all(axis=1)]


def test_rows(x, p):
    """Every hour of the complete days: no missing real demand and no missing input."""
    t = T.between(x, p["test_start"], p["test_end"])
    ok = t[F.HOURLY_FEATURES + ["baseline", "demand"]].notna().all(axis=1)
    return t[ok.groupby(t["date"]).transform("all")].sort_values("utc_end")


def forecast_year(x, d, p):
    """Train once, then forecast every complete day of the test year."""
    name, settings = locked()
    tr, te = training_rows(x, p), test_rows(x, p)
    model = T.make_hourly(name, settings).fit(tr[F.HOURLY_FEATURES], tr["demand"])
    hours = pd.DataFrame({"utc_end": te["utc_end"], "date": te["date"], "hour": te["hour"],
                          "real_demand": te["demand"], "our_forecast": model.predict(te[F.HOURLY_FEATURES]).round(3),
                          "official_forecast": te["forecast"], "baseline": te["baseline"]}).reset_index(drop=True)
    return model, tr, te, hours, days_table(hours, F.high_limit(d, p))


def days_table(hours, limit):
    """One row per day: the highest hours and the two warnings (at or above the limit)."""
    g = hours.groupby("date")
    d = pd.DataFrame({"real_peak": g["real_demand"].max(), "our_peak": g["our_forecast"].max(),
                      "official_peak": g["official_forecast"].max().where(g["official_forecast"].count() == g.size())})
    d["limit"] = limit
    d["above_limit"] = (d["our_peak"] - limit).round(3)
    d["high"] = (d["real_peak"] >= limit).astype(int)
    d["our_warning"] = (d["our_peak"] >= limit).astype(int)
    d["official_warning"] = (d["official_peak"] >= limit).astype(int).where(d["official_peak"].notna()).astype("Int64")
    return d.reset_index()


def importance(model, te):
    """Permutation importance: mix up one group of inputs and see how much the MAE grows."""
    rng = np.random.default_rng(T.SEED)
    X, y = te[F.HOURLY_FEATURES], te["demand"].to_numpy()
    start = E.mae(model.predict(X), y)
    rows = []
    for name, cols in GROUPS.items():
        for k in range(REPEATS):
            mixed = X.copy()
            mixed[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
            rows.append({"input": name, "repeat": k + 1, "mae_grows_by": E.mae(model.predict(mixed), y) - start})
    return pd.DataFrame(rows)


def refuse(out=None, status=None):
    """The reason why the real test may not run, or None."""
    out = out or OUT
    old = [f.format(y=2026) for f in FILES if (out / f.format(y=2026)).exists()]
    if old:
        return f"2026 results already exist: {', '.join(old)}. The test runs only once."
    if status is None:
        status = subprocess.run(["git", "status", "--porcelain", "--", *CODE], cwd=F.ROOT, check=True,
                                capture_output=True, text=True).stdout
    if status.strip():
        return "the code has changes that are not committed:\n" + status
    return None


def save(year, out, x, d):
    out.mkdir(parents=True, exist_ok=True)
    p = PERIODS[year]
    model, tr, te, hours, days = forecast_year(x, d, p)
    # The forecasts are saved first, before anything is scored.
    hours.to_csv(out / f"predictions_{year}.csv", index=False)
    days.to_csv(out / f"days_{year}.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=F.ROOT, check=True,
                            capture_output=True, text=True).stdout.strip()
    (out / f"run_{year}.json").write_text(json.dumps({
        "commit": commit, "run_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "model": locked()[0],
        "settings": locked()[1], "train_first_day": str(tr["date"].min().date()),
        "train_last_day": str(tr["date"].max().date()), "train_days": int(tr["date"].nunique()),
        "train_hours": len(tr), "limit": round(float(days["limit"].iloc[0]), 1),
        "test_days": len(days), "test_hours": len(hours)}, indent=2) + "\n")
    importance(model, te).to_csv(out / f"importance_{year}.csv", index=False)
    print(f"{year}: trained on {len(tr):,} hours up to {tr['date'].max().date()}, forecast {len(days)} days "
          f"({len(hours):,} hours). Saved in {out.relative_to(F.ROOT)}/ (commit {commit}). No scores were printed.")
    return hours


def same_as_fold1(hours):
    """How many hours of fold 1 were compared, and the biggest difference in MW."""
    name, settings = locked()
    label = next(lab for m, s, lab in T.combos({name: T.HOURLY_GRID[name]}) if s == settings)
    old = pd.read_csv(F.PROCESSED / "m3_hourly_predictions.csv", usecols=["utc_end", "fold", label],
                      parse_dates=["utc_end"])
    old = old[old["fold"] == 1]
    both = old.merge(hours, on="utc_end")
    if len(both) != len(old):
        return len(both), float("inf")
    return len(both), float((both[label] - both["our_forecast"]).abs().max())


def main():
    if "--rehearsal" in sys.argv:
        x, d = T.load_tables()      # cut at the end of 2025
        count, diff = same_as_fold1(save(2025, REHEARSAL_OUT, x, d))
        print(f"Same as fold 1 of milestone 3? {count} hours compared, biggest difference {diff} MW: "
              f"{'PASS' if diff == 0 else 'FAIL'}")
        sys.exit(0 if diff == 0 else 1)
    why = refuse()
    if why:
        sys.exit(f"REFUSED: {why}")
    h = F.load_hourly()
    save(2026, OUT, F.build_hourly(h), F.build_daily(h))


if __name__ == "__main__":
    main()
