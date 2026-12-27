# Milestone 1: the data, in short

## What we wanted

Before we can predict tomorrow's electricity use, we need one clean table of the past: how much power was used each hour, what the weather forecast said, and which days were holidays. We also wanted to see how demand changes with the hour, the month, the temperature and holidays.

## What we did

1. **Kept only Duke's three grid areas**, around Charlotte (62% of the power), Raleigh (35%) and Asheville (3%). The files list about 60 areas across the US.
2. **Added the three areas together, hour by hour.** On Wednesday, July 16, 2025, from 4 to 5 PM: 20,351 + 11,138 + 804 = **32,293 MW**.
3. **Left an hour empty when any area was missing**, because adding only two areas would look like a sudden drop. We also treated an official forecast of 0 MW as missing (1,104 area-hours in early 2026).
4. **Added the weather forecast made two days earlier**, from six cities, giving more weight to the areas that use more power. For our example hour it said **92 °F**. We use an old forecast because that is all we would really have on the morning before.
5. **Marked holidays** (US and North Carolina).

**How the data was put together:**

| Step | What happens | Rows before | Rows after |
| --- | --- | --- | --- |
| Stack | The 6 demand files are put one under another, keeping only Duke's 3 areas | 1,586,209 | 78,552 |
| Add up | The 3 areas are added into one total for each hour | 78,552 | 26,184 |
| Join weather | The 6 cities' forecasts are combined into one per hour and matched to each hour by time | 157,248 city rows | 26,184 (25,722 with weather) |
| Join holidays | Each hour gets a yes/no holiday mark from its date | 43 holiday dates | 26,184 (1,032 holiday hours) |

**What was cleaned:**

| Problem | What we did |
| --- | --- |
| The files have different columns (44 or 65) | Kept only the 8 we need |
| An area is missing in an hour | Left that hour's total empty (74 hours) |
| The official forecast is 0 MW | Treated it as missing (1,104 area-hours) |
| No weather forecast in the first 20 days of 2024 | Learning starts on Jan 21, 2024 |
| Clock-change days have 23 or 25 hours | Kept every hour, matched by world time (UTC) so none is lost or doubled |

What every column means: [data dictionary](../../docs/DATA_DICTIONARY.md).

## Why 710 of 731 days can be used

| | Days |
| --- | --- |
| All days in 2024 and 2025 | 731 |
| No weather forecast yet (Jan 1 to 20, 2024) | − 20 |
| Real demand missing (the clock-change day, Nov 2, 2025) | − 1 |
| Weather missing on other days | − 0 |
| **Days we can learn from** | **710** |

## The charts (2024 and 2025 only)

### 1. Demand by hour of day

![By hour](charts/by_hour.png)

- **What you see:** a typical day in each season.
- **How one point is made:** the summer point at 4-5 PM is the average of all 184 summer hours at that time (29.1 GW).
- **What it means:** summer peaks in the late afternoon (29.1 GW), winter in the morning at 7-8 AM (24.9 GW). So the hours to avoid change with the season.

### 2. Demand by month

![By month](charts/by_month.png)

- **What you see:** the average power used per hour in each month.
- **How one bar is made:** all hours of that month in both years, averaged.
- **What it means:** Jul (24.6 GW) and Jan (23.4 GW) are highest; Oct and Apr are lowest. Very high days will come in summer and winter.

### 3. Demand against forecast temperature

![Against temperature](charts/vs_temperature.png)

- **What you see:** one dot for each of the 710 days.
- **How one dot is made:** July 16, 2025 averaged 82 °F and 25.8 GW, so its dot sits there.
- **What it means:** a U shape. Demand is lowest at about 60-65 °F and rises in both cold and heat. A straight line cannot follow a U, so next we will measure how far each day is below or above a mild temperature ("heating" and "cooling" degrees).

### 4. Holiday effect

![Holiday effect](charts/holiday_effect.png)

- **What you see:** each holiday's demand compared with the same weekday one week before and after, averaged over 2024 and 2025.
- **How one bar is made:** Independence Day 2025 was -7.4% against its two normal Fridays; the bar averages this with 2024.
- **What it means:** only **4 of 14** holidays were lower in both years: Good Friday, Independence Day, New Year's Day, Thanksgiving Day. Washington's Birthday was higher in both. The other 9 went up one year and down the other. Weather is a likely reason: on all 6 dates where demand rose by more than 10%, the holiday was colder than the days it was compared with. So holidays may lower demand, but weather hides the effect. We keep the holiday flag and let the model decide.

## Problems we found

| Problem | What we did |
| --- | --- |
| No weather forecast before Jan 20, 2024 | Start learning on Jan 21, 2024 |
| Nov 2, 2025 and Nov 1, 2026 (clock changes): no real demand all day | Leave those days out |
| Official forecast is 0 MW from Jan 17 to Feb 11, 2026 | Treat it as missing |
| Official forecast far too low on the morning of Jul 25, 2026 | Keep it, and later score the official forecast with and without that day |

No real demand value was changed.

## What is next

Milestone 2 builds the inputs for the model (weather, calendar and past demand from two days and one week earlier), splits the past into five time-ordered tests, and measures the simple baseline and the official forecast. Those are the scores to beat.

---

All tables, before-and-after rows and step-by-step chart explanations: [details.md](details.md).
