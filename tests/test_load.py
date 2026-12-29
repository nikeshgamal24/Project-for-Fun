import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import explore  # noqa: E402
import load  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
needs_data = pytest.mark.skipif(not (PROCESSED / "hourly.csv").exists(), reason="run src/load.py first")


def area_rows(values):
    """Made-up rows for one hour. values: {area: (demand, adjusted, forecast)}"""
    t = pd.Timestamp("2024-07-01 18:00")
    return pd.DataFrame([
        {"utc_end": t, "date": pd.Timestamp("2024-07-01"), "hour_number": 14,
         "local_end": pd.Timestamp("2024-07-01 14:00"), "area": a,
         "demand": d, "demand_adjusted": adj, "forecast": f}
        for a, (d, adj, f) in values.items()
    ])


# ---- small made-up examples ----

def test_numbers_with_commas():
    s = load.to_number(pd.Series(["12,345", " 678 ", "", "1,000,000"]))
    assert s.iloc[0] == 12345 and s.iloc[1] == 678 and np.isnan(s.iloc[2]) and s.iloc[3] == 1_000_000


def test_total_is_sum_of_three_areas():
    out = load.add_areas(area_rows({"DUK": (10, 10, 11), "CPLE": (5, 5, 6), "CPLW": (1, 1, 1)}))
    assert out.loc[0, "demand"] == 16 and out.loc[0, "forecast"] == 18


def test_total_missing_if_one_area_value_missing():
    out = load.add_areas(area_rows({"DUK": (10, 10, 11), "CPLE": (np.nan, 5, 6), "CPLW": (1, 1, 1)}))
    assert np.isnan(out.loc[0, "demand"])
    assert out.loc[0, "demand_adjusted"] == 16  # other columns are still fine


def test_total_missing_if_one_area_row_absent():
    out = load.add_areas(area_rows({"DUK": (10, 10, 11), "CPLE": (5, 5, 6)}))
    assert out[["demand", "demand_adjusted", "forecast"]].isna().all(axis=None)


def test_zero_forecast_becomes_missing():
    rows = load.clean_area_rows(area_rows({"DUK": (10, 10, 0), "CPLE": (5, 5, 6), "CPLW": (1, 1, 1)}))
    assert np.isnan(load.add_areas(rows).loc[0, "forecast"])


def test_weather_weights_and_missing():
    t = pd.Timestamp("2024-07-01 18:00")
    w = pd.DataFrame([
        {"utc": t, "area": "DUK", "temp_c": 30, "humidity": 50},
        {"utc": t, "area": "DUK", "temp_c": 20, "humidity": 50},  # DUK mean = 25
        {"utc": t, "area": "CPLE", "temp_c": 20, "humidity": 50},
        {"utc": t, "area": "CPLW", "temp_c": 10, "humidity": 50},
    ])
    shares = pd.Series({"DUK": 0.5, "CPLE": 0.4, "CPLW": 0.1})
    out = load.combine_weather(w, shares)
    assert out.loc[0, "temp_c"] == pytest.approx(0.5 * 25 + 0.4 * 20 + 0.1 * 10)
    out = load.combine_weather(w[w["area"] != "CPLW"], shares)
    assert np.isnan(out.loc[0, "temp_c"])


def test_charts_use_training_years_only():
    df = pd.DataFrame({"date": pd.to_datetime(["2024-05-01", "2025-12-31", "2026-01-01"])})
    assert explore.training_only(df)["date"].dt.year.max() == 2025


# ---- checks on the real data ----

@pytest.mark.skipif(not list((ROOT / "data" / "raw").glob("*.csv")), reason="the raw EIA files are not in git")
def test_raw_files_unchanged():
    for line in (ROOT / "reports" / "m1" / "raw_checksums.sha256").read_text().splitlines():
        digest, name = line.split()
        path = ROOT / "data" / "raw" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name


@needs_data
def test_clock_change_days_have_distinct_utc_hours():
    h = pd.read_csv(PROCESSED / "hourly.csv", parse_dates=["utc_end", "date"])
    assert not h["utc_end"].duplicated().any()
    days = h.groupby("date")["utc_end"].nunique()
    for d in ["2024-03-10", "2025-03-09", "2026-03-08"]:
        assert days[pd.Timestamp(d)] == 23
    for d in ["2024-11-03", "2025-11-02", "2026-11-01"]:
        assert days[pd.Timestamp(d)] == 25


@needs_data
def test_only_three_areas_and_no_zero_forecast():
    a = pd.read_csv(PROCESSED / "area_hourly.csv")
    assert set(a["area"]) == {"DUK", "CPLE", "CPLW"}
    assert not (a["forecast"] == 0).any()


@needs_data
def test_weather_is_two_days_old_and_complete():
    w = pd.read_csv(PROCESSED / "weather_cities.csv", parse_dates=["utc"])
    assert not any("previous_day1" in c for c in w.columns)
    h = pd.read_csv(PROCESSED / "hourly.csv", parse_dates=["utc_end", "date"])
    have = h[h["utc_end"] >= pd.Timestamp("2024-01-20 12:00")]
    assert have["temp_c"].notna().all() and have["humidity"].notna().all()
    assert h[h["utc_end"] < pd.Timestamp("2024-01-20 12:00")]["temp_c"].isna().all()
    assert h["date"].max() == pd.Timestamp("2026-12-26")


# ---- holiday effect (made-up days) ----

def made_up_hours(day_values):
    """24 hours per day with a flat demand. day_values: {date: MW or None}"""
    rows = []
    for d, v in day_values.items():
        for hr in range(1, 25):
            rows.append({"date": pd.Timestamp(d), "demand": np.nan if v is None else v, "temp_c": 20.0})
    return pd.DataFrame(rows)


def test_holiday_uses_both_weeks():
    h = made_up_hours({"2025-06-27": 20000, "2025-07-04": 18000, "2025-07-11": 22000})
    r = explore.holiday_effect(h).set_index("date").loc[pd.Timestamp("2025-07-04")]
    assert r["used"] and r["diff_pct"] == pytest.approx((18000 - 21000) / 21000 * 100)


def test_holiday_skips_comparison_with_missing_hours():
    h = made_up_hours({"2025-06-27": None, "2025-07-04": 18000, "2025-07-11": 20000})
    r = explore.holiday_effect(h).set_index("date").loc[pd.Timestamp("2025-07-04")]
    assert r["compare_days"] == "2025-07-11" and r["diff_pct"] == pytest.approx(-10)


def test_holiday_skips_comparison_that_is_a_holiday():
    # Dec 25, 2024 + 7 days = Jan 1, 2025, which is itself a holiday
    h = made_up_hours({"2024-12-18": 20000, "2024-12-25": 15000, "2025-01-01": 15000})
    r = explore.holiday_effect(h).set_index("date").loc[pd.Timestamp("2024-12-25")]
    assert r["compare_days"] == "2024-12-18"


def test_holiday_left_out_if_no_comparison():
    h = made_up_hours({"2025-07-04": 18000})
    r = explore.holiday_effect(h).set_index("date").loc[pd.Timestamp("2025-07-04")]
    assert not r["used"]


def test_clock_hour_on_clock_change_day():
    local = pd.Series(pd.to_datetime(["2024-03-10 01:00", "2024-03-10 03:00", "2024-03-11 00:00"]))
    assert list(explore.clock_hour(local)) == [1, 3, 24]


def test_holiday_directions():
    used = pd.DataFrame({"name": ["A", "A", "B", "B", "C", "C", "D"],
                         "diff_pct": [-5, -2, -5, 3, 4, 1, -9]})
    d = explore.holiday_directions(used)["direction"]
    assert d["A"] == "lower every year" and d["B"] == "mixed"
    assert d["C"] == "higher every year" and d["D"] == "one year only"
