"""The web page: pick a day in 2026 and see our forecast, the warning and what really happened.

It only reads the saved files in reports/m4/. It trains nothing, downloads nothing and changes nothing.
Run:  streamlit run app.py
"""
from datetime import date
from pathlib import Path
import json

import altair as alt
import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent / "reports" / "m4"
FIRST, LAST = date(2026, 1, 1), date(2026, 12, 31)
GOAL = 0.80                      # we wanted to catch at least 80% of the high-demand days
EXAMPLES = {
    "A day we caught": date(2026, 7, 15),
    "A day we missed": date(2026, 1, 31),
    "A false alarm": date(2026, 1, 15),
    "A normal day": date(2026, 4, 15),
}
LINES = {"real_demand": ("Real demand", "#1f1f1f"), "our_forecast": ("Our forecast", "#257de0"),
         "official_forecast": ("Official forecast", "#f47230")}


@st.cache_data
def load():
    hours = pd.read_csv(DATA / "predictions_2026.csv", parse_dates=["utc_end", "date"])
    days = pd.read_csv(DATA / "days_2026.csv", parse_dates=["date"])
    return hours, days, json.loads((DATA / "run_2026.json").read_text())


def clock(hour):
    """16 -> '4 PM'. Hour 24 and hour 0 are midnight."""
    hour = int(hour) % 24
    return f"{hour % 12 or 12} {'AM' if hour < 12 else 'PM'}"


def highest_hours(h, count=4):
    """The hours in a row with the highest average in our forecast, as (start, end) on the clock.
    The data uses hour ending: hours 16 to 19 are 3 PM to 7 PM."""
    end = h["our_forecast"].rolling(count).mean().to_numpy().argsort()[::-1]
    last = next(i for i in end if i >= count - 1)
    return int(h["hour"].iloc[last - count + 1]) - 1, int(h["hour"].iloc[last])


def average_error(h, column):
    return (h[column] - h["real_demand"]).abs().mean()


def year_results(hours, days):
    """The 2026 results, calculated from the saved forecasts."""
    both = hours[hours.groupby("date")["official_forecast"].transform(lambda s: s.notna().all())]
    warned, high = days["our_warning"] == 1, days["high"] == 1
    return {"mae": average_error(hours, "our_forecast"),
            "mape": ((hours["our_forecast"] - hours["real_demand"]).abs() / hours["real_demand"]).mean(),
            "caught": int((warned & high).sum()), "high": int(high.sum()), "warnings": int(warned.sum()),
            "same_days": both["date"].nunique(), "mae_same": average_error(both, "our_forecast"),
            "official_same": average_error(both, "official_forecast")}


def missing_message(day):
    if day == date(2026, 11, 1):
        return "No real demand was published for November 1 (the clock changed that day). Please pick another day."
    if day == date(2026, 12, 26):
        return "The real demand of December 26 was not published yet when we downloaded the data. Please pick another day."
    return "Our data ends on December 25, 2026. Please pick an earlier day."


def chart(h, limit, window):
    cols = [c for c in LINES if h[c].notna().any()]
    t = h.melt("hour", cols, "line", "MW").assign(line=lambda q: q["line"].map(lambda c: LINES[c][0]))
    t["time"] = t["hour"].map(clock)
    names, colors = zip(*(LINES[c] for c in cols))
    x = alt.X("hour:Q", title="Time of day", scale=alt.Scale(domain=[0, 24]), axis=alt.Axis(
        values=[0, 3, 6, 9, 12, 15, 18, 21, 24], grid=False,
        labelExpr="datum.value % 24 == 0 ? 'midnight' : datum.value == 12 ? 'noon' : (datum.value % 12) + (datum.value < 12 ? ' AM' : ' PM')"))
    low, top = min(t["MW"].min(), limit), max(t["MW"].max(), limit)
    y = alt.Y("MW:Q", title="Demand (MW)", scale=alt.Scale(domain=[low * 0.96, top * 1.03], zero=False))
    band = alt.Chart(pd.DataFrame({"a": [window[0]], "b": [window[1]]})).mark_rect(color="#257de0", opacity=0.08).encode(
        x=alt.X("a:Q"), x2="b:Q")
    lines = alt.Chart(t).mark_line(strokeWidth=2.5).encode(
        x=x, y=y, color=alt.Color("line:N", title=None, scale=alt.Scale(domain=list(names), range=list(colors)),
                                  legend=alt.Legend(orient="top", labelFontSize=13, columns=2)),
        tooltip=[alt.Tooltip("line:N", title="Line"), alt.Tooltip("time:N", title="Hour ending"), alt.Tooltip("MW:Q", format=",.0f")])
    points = lines.mark_circle(size=120, opacity=0)              # bigger targets for the mouse
    rule = alt.Chart(pd.DataFrame({"MW": [limit]})).mark_rule(strokeDash=[6, 4], color="#6b6b6b").encode(y="MW:Q")
    text = alt.Chart(pd.DataFrame({"MW": [limit], "hour": [0.2], "t": [f"Limit: {limit:,.0f} MW"]})).mark_text(
        align="left", dy=-8, color="#6b6b6b", fontSize=12).encode(x="hour:Q", y="MW:Q", text="t:N")
    return (band + rule + text + lines + points).properties(height=360)


def show_day(day, hours, days):
    h = hours[hours["date"] == pd.Timestamp(day)].sort_values("utc_end")
    if h.empty:
        st.info(missing_message(day), icon="📅")
        return
    d = days[days["date"] == pd.Timestamp(day)].iloc[0]
    limit, warned, high, window = d["limit"], d["our_warning"] == 1, d["high"] == 1, highest_hours(h)
    where = "above" if warned else "below"
    st.subheader(f"{day:%A}, {day:%B} {day.day}, {day.year}")

    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**⚠️ High-demand day expected**" if warned else "**✅ Normal day expected**")
        st.write(f"Our highest hour is **{abs(d['above_limit']):,.0f} MW {where}** the limit of {limit:,.0f} MW.")
    with right.container(border=True):
        st.markdown("**Hours to avoid**" if warned else "**Highest hours (no need to act)**")
        st.write(f"**{clock(window[0])} to {clock(window[1])}**: the 4 hours in a row with the highest average in our forecast.")

    has_official = h["official_forecast"].notna().all()
    if not has_official:
        st.info("The official forecast is missing for this day, so the chart shows only our forecast and the real demand.", icon="ℹ️")
    st.altair_chart(chart(h, limit, window), width="stretch")
    st.caption(f"The light blue area shows the {'hours to avoid' if warned else 'highest hours'} in our forecast.")

    st.markdown("**What really happened**")
    peak = f"The real highest hour was {d['real_peak']:,.0f} MW, and we expected {d['our_peak']:,.0f} MW."
    if warned and high:
        st.success(f"The warning was right: it was a high-demand day. {peak}", icon="✅")
    elif warned:
        st.warning(f"False alarm: we warned, but it was not a high-demand day. {peak}", icon="🔔")
    elif high:
        st.error(f"We missed it: it was a high-demand day, and we did not warn. {peak}", icon="❌")
    else:
        st.success(f"Right: we did not warn, and it was a normal day. {peak}", icon="✅")
    a, b = st.columns(2)
    a.metric("Our average error", f"{average_error(h, 'our_forecast'):,.0f} MW")
    b.metric("Official forecast, average error", f"{average_error(h, 'official_forecast'):,.0f} MW" if has_official else "missing")


def show_results(r):
    st.subheader("How good is it?")
    st.caption("Our model on all complete days of 2026, tested once.")
    a, b, c = st.columns(3)
    a.metric("Average error", f"{r['mae']:,.0f} MW ({r['mape']:.1%})")
    b.metric("High days we caught", f"{r['caught'] / r['high']:.0%}")
    c.metric("Warnings that were right", f"{r['caught'] / r['warnings']:.0%}")
    st.markdown(
        f"- We **missed {r['high'] - r['caught']} of {r['high']}** high-demand days. Our goal was to catch at least {GOAL:.0%}, "
        f"so we did not reach it.\n"
        f"- **The official forecast is better:** its average error is {r['official_same']:,.0f} MW, and ours is {r['mae_same']:,.0f} MW "
        f"on the same {r['same_days']} days.")


def main():
    st.set_page_config(page_title="Electricity demand in the Carolinas", page_icon="⚡", layout="centered")
    hours, days, _ = load()
    st.header("Tomorrow's electricity demand in Duke Energy's Carolinas area")
    st.warning("**Past days of 2026, not a live forecast.**", icon="🕒")
    st.write("This page shows what our model predicted for each hour of a day, using only what was known the morning before, "
             "and what really happened.")
    st.session_state.setdefault("day", EXAMPLES["A day we caught"])
    for col, (name, day) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        col.button(name, width="stretch", on_click=st.session_state.update, kwargs={"day": day})
    day = st.date_input("Or pick a day", key="day", min_value=FIRST, max_value=LAST)
    show_day(day, hours, days)
    st.divider()
    show_results(year_results(hours, days))
    st.caption("A high-demand day has its highest hour at or above the limit: the top 10% of the training days (2024 and 2025). "
               "Data: U.S. Energy Information Administration (Form EIA-930) and Open-Meteo (CC BY 4.0). "
               "This is a student project. Duke Energy did not make, check or approve it.")


if __name__ == "__main__":
    main()
