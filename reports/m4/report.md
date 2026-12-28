# Milestone 4: the one test on 2026, in short

## The most important result

**Our warning missed more high-demand days than in 2025.** It caught 54 of 69 high days (78%) and missed 15. In 2025 it caught 85%. Our goal was at least 80%, so **we did not reach it**, and missing a high day is our worse mistake.

- **When we warn, we are almost always right:** 54 of 58 warnings (93%).
- **Our hourly forecast held up fairly well.** The average error is **890 MW** on all days, against 838 MW in 2025. That is about 3 times smaller than the baseline.
- **We do not beat the official forecast.** On the same days, it has an error of 529 MW and we have 830 MW.

## What we wanted and what we did

We wanted one honest test on a year the model has never seen. We trained CatBoost once, on 709 days of 2024 and 2025. Then we forecast every complete day of 2026 up to December 25. The model, its settings and the warning rule were locked before. Nothing was changed after.

- **Set A:** all 358 complete days.
- **Set B:** the 332 days that also have an official forecast. The 26 missing days are all in winter, so B is easier than A.

## The high-demand warning

We warn if our highest hour is at or above the limit of 31,276 MW.

| Days | Who | High days | Caught | Missed | False alarms | Recall | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | CatBoost | 69 | 54 | 15 | 4 | 78% | 93% |
| B | Official forecast | 55 | 52 | 3 | 2 | 95% | 96% |
| B | CatBoost | 55 | 43 | 12 | 2 | 78% | 96% |

Without July 25, the numbers for B are the same.

![Warnings](charts/warning_days.png)

- **What you see:** every day of 2026. Red crosses are the high days we missed.
- **How one point is made:** one dot is one day, with its real highest hour and our highest hour.
- **What it means:** on high days, our highest hour is 838 MW too low on average. In 2025 it was 298 MW. 4 of the 15 missed days were close: less than 500 MW below the limit.

## Demand each hour

| Who | Set A: MAE (MW) | Set A: MAPE | Set B: MAE (MW) | Set B: MAPE | Set B without July 25: MAE (MW) |
| --- | --- | --- | --- | --- | --- |
| Baseline (same hour last week) | 2,803 | 13.4% | 2,671 | 13.0% | 2,656 |
| Official forecast | – | – | 529 | 2.6% | 524 |
| CatBoost | 890 | 4.2% | 830 | 4.0% | 830 |

![Error by month](charts/by_month.png)

- **What you see:** the average error in each month.
- **How one point is made:** one point is the average of all hourly errors in that month.
- **What it means:** winter is the hardest. 8 of our 10 worst days are between January 15 and February 6. On 5 of the days in that time, the forecast temperature was lower than on any training day.

## 2025 against 2026

|  | 2025 folds | 2026, set B | 2026, set A |
| --- | --- | --- | --- |
| CatBoost MAE (MW) | 838 | 830 | 890 |
| Official forecast MAE (MW) | 547 | 529 | – |
| Baseline MAE (MW) | 2,770 | 2,671 | 2,803 |
| Warning recall | 85% | 78% | 78% |
| Warning precision | 88% | 96% | 93% |

**Why is it different?** We cannot prove it, but these are likely reasons:

- **We were too low more often.** On average we were 167 MW too low, against 43 MW in 2025. From May on, we were too low in every month. Demand may have grown, and the model did not learn from 2026.
- **Very cold days.** On 5 days in January and February, it got colder than anything the model had learned from.
- **Set B looks as good as 2025, but it has fewer winter days.** On the same dates of 2025 the error was 804 MW, so 830 MW is a little worse.
- **Luck.** With so few high days, a few days more or less change the recall a lot.

## Which inputs matter most?

![Inputs](charts/importance.png)

- **What you see:** how much the error grows when we mix up one input.
- **How one point is made:** we give each hour the value of another hour, and measure the error again.
- **What it means:** the forecast temperature matters most (+3,235 MW), then the hour of the day (+1,074 MW). Holidays matter little on average, because there are few of them.

## Our example days

![Example days](charts/example_days.png)

- **What you see:** the third Wednesday of July, in 2025 and in 2026.
- **How one point is made:** one forecast for one hour, made without any demand from the day before.
- **What it means:** on July 15, 2026 our average error was 1,046 MW, the official one 454 MW. Our highest hour was 1,557 MW too low, but still above the limit, so we warned correctly.

## Problems we found

- An energy manager who uses only our warning would have been surprised on 15 high days. The official forecast missed 3 on set B, and we missed 12.
- A lower cutoff for the warning would catch more days, but also give more false alarms. We may not change it now: choosing it from 2026 would make the test unfair.

## What is next

Milestone 5: a small web page that shows these forecasts, and a README.

---

All tables, the 10 worst days and step-by-step explanations: [details.md](details.md).
