"""Build the hourly and daily feature tables and the five time-based folds.

D is the day we predict. On the morning of D-1 we know demand up to the end of D-2,
the 2-day-old weather forecast for D, and the calendar. Nothing else.

Run:  .venv/bin/python src/features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

TRAIN_START = pd.Timestamp("2024-01-21")   # no weather forecast before this
MILD_F = 65.0                               # mild level for heating and cooling degrees
GAP_DAYS = 1                                # days left out between training and checking
N_FOLDS = 5
TOP_SHARE = 0.10                            # high-demand day = top 10% of training-day peaks

HOURLY_FEATURES = ["hour", "weekday", "month", "is_holiday", "temp_f", "humidity",
                   "heating_deg", "cooling_deg", "same_hour_d2", "same_hour_d7", "avg_d8_d2"]
DAILY_FEATURES = ["temp_max", "temp_min", "temp_avg", "peak_d2", "peak_d7",
                  "weekday", "month", "is_holiday"]


def load_hourly():
    return pd.read_csv(PROCESSED / "hourly.csv", parse_dates=["utc_end", "date", "local_end"])


def clock_hour(local_end):
    """Hour ending on the Eastern clock, 1 to 24 (midnight = 24)."""
    hr = local_end.dt.hour
    return hr.where(hr != 0, 24)


def past_table(h):
    """Adjusted demand by day and clock hour (a table of days x 24 hours), with the clock-change rules:
    - a clock hour seen twice (November) -> the average of the two values
    - a missing clock hour (March hour 2, or Nov 2, 2025 hour 24) -> the average of the hour before
      and after on the same day (only the hour before for hour 24)."""
    d = h.assign(clock=clock_hour(h["local_end"]))
    t = d.groupby(["date", "clock"])["demand_adjusted"].mean().unstack("clock").reindex(columns=range(1, 25))
    filled = t.copy()
    for c in range(1, 25):
        prev = t[c - 1] if c > 1 else np.nan
        nxt = t[c + 1] if c < 24 else np.nan
        guess = pd.concat([pd.Series(prev, index=t.index), pd.Series(nxt, index=t.index)], axis=1).mean(axis=1)
        filled[c] = t[c].fillna(guess)
    return filled


def lookup(past, dates, hours, days_back):
    """The value at the same clock hour, `days_back` days before each date."""
    src = dates - pd.Timedelta(days=days_back)
    stacked = past.stack()
    idx = pd.MultiIndex.from_arrays([src, hours])
    return stacked.reindex(idx).to_numpy(), src


def week_average(h):
    """Average adjusted demand over all hours of D-8 to D-2, for each date D. Missing hours are skipped."""
    daily = h.groupby("date")["demand_adjusted"].agg(["sum", "count"])
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()), fill_value=0)
    # window D-8 .. D-2 = 7 days ending 2 days before D
    s = daily["sum"].rolling(7, min_periods=7).sum().shift(2)
    n = daily["count"].rolling(7, min_periods=7).sum().shift(2)
    avg = (s / n).where(n > 0)
    return avg


def build_hourly(h):
    """One row per hour of D. Also returns source dates (kept out of the saved file) for the tests."""
    out = h[["utc_end", "date", "hour_number", "local_end", "weekday", "month", "is_holiday",
             "humidity", "demand", "forecast"]].copy()
    out["hour"] = clock_hour(h["local_end"])
    out["temp_f"] = h["temp_c"] * 9 / 5 + 32
    out["heating_deg"] = (MILD_F - out["temp_f"]).clip(lower=0)
    out["cooling_deg"] = (out["temp_f"] - MILD_F).clip(lower=0)
    past = past_table(h)
    out["same_hour_d2"], out["src_d2"] = lookup(past, out["date"], out["hour"], 2)
    out["same_hour_d7"], out["src_d7"] = lookup(past, out["date"], out["hour"], 7)
    out["avg_d8_d2"] = week_average(h).reindex(out["date"]).to_numpy()
    out["src_avg_last"] = out["date"] - pd.Timedelta(days=2)
    out["baseline"] = out["same_hour_d7"]  # same hour last week
    return out


def build_daily(h):
    """One row per day D, for the high-demand model."""
    g = h.assign(temp_f=h["temp_c"] * 9 / 5 + 32).groupby("date")
    day = pd.DataFrame({
        "temp_max": g["temp_f"].max(), "temp_min": g["temp_f"].min(), "temp_avg": g["temp_f"].mean(),
        "weather_ok": g["temp_f"].apply(lambda s: s.notna().all()),
        "weekday": g["weekday"].first(), "month": g["month"].first(), "is_holiday": g["is_holiday"].first(),
        "peak": g["demand"].max(),
        "demand_ok": g["demand"].apply(lambda s: s.notna().all()),
        "official_peak": g["forecast"].max(),
        "forecast_ok": g["forecast"].apply(lambda s: s.notna().all()),
    })
    adj_peak = g["demand_adjusted"].max()
    full = pd.date_range(day.index.min(), day.index.max())
    adj_peak = adj_peak.reindex(full)
    day["peak_d2"] = adj_peak.shift(2).reindex(day.index)
    day["peak_d7"] = adj_peak.shift(7).reindex(day.index)
    day.loc[~day["weather_ok"], ["temp_max", "temp_min", "temp_avg"]] = np.nan
    day.index.name = "date"
    return day.reset_index()


def make_folds(year=2025):
    """Five folds. Check parts: 2025 cut into five blocks of whole days.
    Training: every day from TRAIN_START up to the check start, minus a one-day gap."""
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    folds = []
    for i, block in enumerate(np.array_split(days, N_FOLDS), start=1):
        check_start, check_end = block[0], block[-1]
        train_end = check_start - pd.Timedelta(days=GAP_DAYS + 1)
        folds.append({"fold": i, "train_start": TRAIN_START, "train_end": train_end,
                      "gap_day": check_start - pd.Timedelta(days=1),
                      "check_start": check_start, "check_end": check_end})
    return pd.DataFrame(folds)


def usable_days(daily):
    """Days that can be labelled and learned from: all real demand and all weather present."""
    return daily[daily["demand_ok"] & daily["weather_ok"] & (daily["date"] >= TRAIN_START)]


def high_limit(daily, fold):
    """The high-demand limit, learned from the training days of one fold only."""
    tr = usable_days(daily)
    tr = tr[(tr["date"] >= fold["train_start"]) & (tr["date"] <= fold["train_end"])]
    return tr["peak"].quantile(1 - TOP_SHARE)


def main():
    h = load_hourly()
    hourly = build_hourly(h)
    daily = build_daily(h)
    keep = ["utc_end", "date", "hour_number", "local_end"] + HOURLY_FEATURES + ["baseline", "demand", "forecast"]
    hourly[keep].to_csv(PROCESSED / "features_hourly.csv", index=False)
    daily.to_csv(PROCESSED / "features_daily.csv", index=False)
    print(f"features_hourly.csv: {len(hourly)} rows; features_daily.csv: {len(daily)} rows")


if __name__ == "__main__":
    main()
