"""Milestone 2 tests: no feature may use data from after the morning of D-1."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import features as F  # noqa: E402

needs_data = pytest.mark.skipif(not (ROOT / "data" / "processed" / "hourly.csv").exists(),
                                reason="run src/load.py first")
POISON = 999_999.0
CLOCK_DAYS = ["2024-03-10", "2024-11-03", "2025-03-09", "2025-11-02"]


@pytest.fixture(scope="module")
def h():
    return F.load_hourly()


def poison_days():
    """Every day of 2025, plus the clock-change days and the days that look back at them."""
    days = set(pd.date_range("2025-01-01", "2025-12-31"))
    for d in CLOCK_DAYS:
        d = pd.Timestamp(d)
        days |= {d + pd.Timedelta(days=k) for k in (0, 2, 7, 8)}
    return sorted(days)


def window(h, D):
    return h[(h["date"] >= D - pd.Timedelta(days=10)) & (h["date"] <= D + pd.Timedelta(days=5))].copy()


def poison(sub, D):
    """Replace every demand and forecast value from D-1 onward with an absurd number."""
    bad = sub["date"] >= D - pd.Timedelta(days=1)
    for col in ["demand", "demand_adjusted", "forecast"]:
        sub.loc[bad, col] = POISON
    return sub


def same(a, b):
    return np.allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True)


# ---------- 1. poison tests ----------

@needs_data
def test_poison_hourly_features(h):
    bad_days = []
    for D in poison_days():
        sub = window(h, D)
        clean = F.build_hourly(sub)
        dirty = F.build_hourly(poison(sub.copy(), D))
        a = clean[clean["date"] == D][F.HOURLY_FEATURES + ["baseline"]]
        b = dirty[dirty["date"] == D][F.HOURLY_FEATURES + ["baseline"]]
        if not same(a, b):
            bad_days.append(D)
    assert bad_days == []


@needs_data
def test_poison_daily_features(h):
    bad_days = []
    for D in poison_days():
        sub = window(h, D)
        a = F.build_daily(sub).set_index("date").loc[[D], F.DAILY_FEATURES]
        b = F.build_daily(poison(sub.copy(), D)).set_index("date").loc[[D], F.DAILY_FEATURES]
        if not same(a, b):
            bad_days.append(D)
    assert bad_days == []


# ---------- 2. source dates ----------

@needs_data
def test_source_dates_are_d2_or_earlier(h):
    x = F.build_hourly(h)
    limit = x["date"] - pd.Timedelta(days=2)
    assert (x["src_d2"] <= limit).all() and (x["src_d7"] <= limit).all() and (x["src_avg_last"] <= limit).all()


# ---------- 3. weather and official forecast ----------

@needs_data
def test_only_two_day_old_weather_and_no_official_forecast_feature():
    w = pd.read_csv(ROOT / "data" / "processed" / "weather_cities.csv", nrows=5)
    assert not any("previous_day1" in c for c in w.columns)
    for cols in (F.HOURLY_FEATURES, F.DAILY_FEATURES):
        assert "forecast" not in cols and "demand" not in cols and "official_peak" not in cols


# ---------- 4. folds ----------

def test_folds_have_gap_and_no_overlap():
    folds = F.make_folds()
    checked = []
    for _, f in folds.iterrows():
        assert f["train_end"] <= f["check_start"] - pd.Timedelta(days=2)      # one-day gap
        assert f["gap_day"] == f["check_start"] - pd.Timedelta(days=1)
        assert f["train_end"] < f["gap_day"] < f["check_start"]
        checked += list(pd.date_range(f["check_start"], f["check_end"]))
    assert len(checked) == len(set(checked)) == 365
    assert set(checked) == set(pd.date_range("2025-01-01", "2025-12-31"))
    assert list(folds["train_start"].unique()) == [F.TRAIN_START]


# ---------- 5. limit uses training days only ----------

@needs_data
def test_limit_ignores_check_days(h):
    daily = F.build_daily(h)
    for _, f in F.make_folds().iterrows():
        before = F.high_limit(daily, f)
        changed = daily.copy()
        later = changed["date"] > f["train_end"]   # gap day, check part and everything after
        changed.loc[later, "peak"] = POISON
        assert F.high_limit(changed, f) == before


# ---------- 6. baseline and the clock-change rules (made-up rows) ----------

def made_up(days):
    """days: {date: list of (local_end, demand)}"""
    rows = []
    for d, hours in days.items():
        for t, v in hours:
            rows.append({"date": pd.Timestamp(d), "local_end": pd.Timestamp(t), "demand_adjusted": v})
    return pd.DataFrame(rows)


def normal_day(d, base):
    d = pd.Timestamp(d)
    return [(d + pd.Timedelta(hours=k), base + k) for k in range(1, 25)]


def test_baseline_is_same_hour_last_week():
    h = made_up({"2025-07-09": normal_day("2025-07-09", 1000), "2025-07-16": normal_day("2025-07-16", 5000)})
    past = F.past_table(h)
    vals, _ = F.lookup(past, pd.Series([pd.Timestamp("2025-07-16")] * 2), pd.Series([1, 17]), 7)
    assert list(vals) == [1001, 1017]


def test_clock_hour_seen_twice_is_averaged():
    d = "2025-11-02"
    hours = [("2025-11-02 01:00", 100.0), ("2025-11-02 01:00", 200.0)] + \
            [(pd.Timestamp(d) + pd.Timedelta(hours=k), 50.0) for k in range(2, 25)]
    assert F.past_table(made_up({d: hours})).loc[pd.Timestamp(d), 1] == 150.0


def test_missing_clock_hour_uses_neighbours():
    d = pd.Timestamp("2025-03-09")
    hours = [(d + pd.Timedelta(hours=k), float(k * 10)) for k in range(1, 25) if k != 2]
    assert F.past_table(made_up({d: hours})).loc[d, 2] == (10 + 30) / 2


def test_missing_hour_24_uses_hour_23():
    d = pd.Timestamp("2025-11-02")
    hours = [(d + pd.Timedelta(hours=k), float(k)) for k in range(1, 24)] + [(d + pd.Timedelta(hours=24), np.nan)]
    assert F.past_table(made_up({d: hours})).loc[d, 24] == 23.0


# ---------- 7. the numbers in the plan ----------

@needs_data
def test_example_day_values(h):
    x = F.build_hourly(h)
    r = x[(x["date"] == "2025-07-16") & (x["hour"] == 17)].iloc[0]
    assert (r["same_hour_d2"], r["same_hour_d7"], r["demand"]) == (33660, 33759, 32293)
    assert round(r["avg_d8_d2"]) == 24962 and round(r["temp_f"], 1) == 92.3 and round(r["cooling_deg"], 1) == 27.3


@needs_data
def test_clock_change_values(h):
    x = F.build_hourly(h).set_index(["date", "hour"])
    assert x.loc[(pd.Timestamp("2025-03-11"), 2), "same_hour_d2"] == 15630
    assert x.loc[(pd.Timestamp("2025-11-04"), 1), "same_hour_d2"] == 16345
    assert x.loc[(pd.Timestamp("2025-11-04"), 24), "same_hour_d2"] == 16431
