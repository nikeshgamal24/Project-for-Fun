"""Build data/processed/hourly.csv from the EIA files, weather and holidays.

Run:  .venv/bin/python src/load.py
"""
from pathlib import Path
import time

import holidays
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

AREAS = ["DUK", "CPLE", "CPLW"]
COLUMNS = {
    "Balancing Authority": "area",
    "Data Date": "date",
    "Hour Number": "hour_number",
    "Local Time at End of Hour": "local_end",
    "UTC Time at End of Hour": "utc_end",
    "Demand (MW)": "demand",
    "Demand (MW) (Adjusted)": "demand_adjusted",
    "Demand Forecast (MW)": "forecast",
}
VALUES = ["demand", "demand_adjusted", "forecast"]
TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"

CITIES = {  # name: (latitude, longitude, area)
    "Charlotte": (35.2271, -80.8431, "DUK"),
    "Greensboro": (36.0726, -79.7920, "DUK"),
    "Greenville SC": (34.8526, -82.3940, "DUK"),
    "Raleigh": (35.7796, -78.6382, "CPLE"),
    "Wilmington": (34.2104, -77.8868, "CPLE"),
    "Asheville": (35.5951, -82.5515, "CPLW"),
}
WEATHER_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
WEATHER_VARS = ["temperature_2m_previous_day2", "relative_humidity_2m_previous_day2"]


def to_number(series):
    """Turn text like '12,345' or '' into a number (or NaN)."""
    return pd.to_numeric(series.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def read_eia_file(path):
    """Read one EIA file, keep the three Duke areas and the columns we need."""
    df = pd.read_csv(path, usecols=list(COLUMNS), dtype=str)
    df = df.rename(columns=COLUMNS)
    df = df[df["area"].isin(AREAS)].copy()
    for col in VALUES:
        df[col] = to_number(df[col])
    df["hour_number"] = df["hour_number"].astype(int)
    df["utc_end"] = pd.to_datetime(df["utc_end"], format=TIME_FORMAT)
    df["local_end"] = pd.to_datetime(df["local_end"], format=TIME_FORMAT)
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    df["source_file"] = path.name
    return df


def read_all_eia():
    files = sorted(RAW.glob("EIA930_BALANCE_*.csv"))
    return pd.concat([read_eia_file(f) for f in files], ignore_index=True)


def clean_area_rows(df):
    """Cleaning that is done per area, before adding the areas together."""
    df = df.copy()
    # A forecast of 0 MW is not a real forecast: treat it as missing (approved decision).
    df.loc[df["forecast"] == 0, "forecast"] = float("nan")
    return df


def add_areas(df):
    """One row per UTC hour. A total is missing if any of the three areas is missing."""
    keys = ["utc_end", "date", "hour_number", "local_end"]
    wide = df.pivot(index=keys, columns="area", values=VALUES)  # fails if an hour is duplicated
    out = pd.DataFrame(index=wide.index)
    for col in VALUES:
        parts = wide[col].reindex(columns=AREAS)  # an absent area becomes NaN
        out[col] = parts.sum(axis=1, min_count=len(AREAS)).where(parts.notna().all(axis=1))
    return out.reset_index().sort_values("utc_end").reset_index(drop=True)


def area_shares(df):
    """Each area's share of real demand in 2024 and 2025 (training years)."""
    train = df[df["date"].dt.year.isin([2024, 2025])]
    totals = train.groupby("area")["demand"].sum()
    return (totals / totals.sum()).reindex(AREAS)


def download_city(lat, lon, start, end):
    params = {
        "latitude": lat, "longitude": lon, "hourly": ",".join(WEATHER_VARS),
        "start_date": start, "end_date": end, "timezone": "GMT",
    }
    for attempt in range(3):
        r = requests.get(WEATHER_URL, params=params, timeout=120)
        if r.ok:
            h = r.json()["hourly"]
            return pd.DataFrame({
                "utc": pd.to_datetime(h["time"]),
                "temp_c": h[WEATHER_VARS[0]],
                "humidity": h[WEATHER_VARS[1]],
            })
        time.sleep(5)
    r.raise_for_status()


def load_city_weather(start="2024-01-01", end="2026-12-27"):  # end in UTC covers Dec 26 Eastern
    """Download once and keep a copy, so later runs give the same result."""
    path = PROCESSED / "weather_cities.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["utc"])
    frames = []
    for name, (lat, lon, area) in CITIES.items():
        w = download_city(lat, lon, start, end)
        w["city"], w["area"] = name, area
        frames.append(w)
    weather = pd.concat(frames, ignore_index=True)
    weather.to_csv(path, index=False)
    return weather


def combine_weather(weather, shares):
    """Average the cities in each area, then weight the areas by demand share.
    An hour is missing if any area is missing."""
    by_area = weather.groupby(["utc", "area"])[["temp_c", "humidity"]].mean().unstack("area")
    out = pd.DataFrame(index=by_area.index)
    for col in ["temp_c", "humidity"]:
        parts = by_area[col].reindex(columns=AREAS)
        out[col] = (parts * shares).sum(axis=1).where(parts.notna().all(axis=1))
    return out.reset_index()


def holiday_dates(years=(2024, 2025, 2026)):
    return set(holidays.US(subdiv="NC", years=years).keys())


def build():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    rows = clean_area_rows(read_all_eia())
    hourly = add_areas(rows)
    shares = area_shares(rows)
    weather = combine_weather(load_city_weather(), shares)
    # Open-Meteo values are for an instant. We use the value at the END of each EIA hour.
    hourly = hourly.merge(weather, left_on="utc_end", right_on="utc", how="left").drop(columns="utc")
    hourly["weekday"] = hourly["date"].dt.day_of_week  # 0 = Monday, from the Eastern-time day
    hourly["month"] = hourly["date"].dt.month
    hol = holiday_dates()
    hourly["is_holiday"] = hourly["date"].dt.date.isin(hol).astype(int)
    hourly.to_csv(PROCESSED / "hourly.csv", index=False)
    rows.to_csv(PROCESSED / "area_hourly.csv", index=False)
    print(f"hourly.csv: {len(hourly)} rows; area shares: {shares.round(4).to_dict()}")
    return hourly, rows, shares


if __name__ == "__main__":
    build()
