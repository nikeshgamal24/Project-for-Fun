# Extra comparison: all models on 2026

> **This was done after the final test, only for learning. It changes nothing.** CatBoost and our warning rule stay final.

## The answer, in short

- **Each hour: CatBoost is still the best model,** with an average error of 890 MW. But the first three are almost equal: the average of 3 has 895 MW and the stack 901 MW.
- **The order stayed almost the same.** Only the stack and XGBoost changed places.
- **Every model got worse on all days of 2026.** So the problem is not only CatBoost.
- **The warning: Random Forest did a little better than ours.** It caught 56 of 69 high days, and we caught 54. We still do not switch. The reason is at the end.

## What we did

1. We trained every model of milestone 3 once, on the same 709 days as CatBoost, with the settings locked in milestone 3. No tuning.
2. **Average of 3:** the plain average of LightGBM, XGBoost and CatBoost.
3. **Stack:** a weighted sum. The weights come only from the 2025 fold forecasts, without December 31: CatBoost 0.39, LightGBM 0.33, XGBoost 0.21, Ridge 0.08, Random Forest 0.00.
4. The three warning models use the cutoffs chosen in milestone 3.
5. The CatBoost forecasts are the ones saved in the final test. It was not tested again.

**From single forecasts to a team, on July 15, 2026.** Before (three of the five models):

| Hour | LightGBM | XGBoost | CatBoost | Real demand |
| --- | --- | --- | --- | --- |
| 15 | 30,575 | 30,515 | 30,767 | 31,257 |
| 16 | 31,097 | 30,935 | 31,313 | 32,244 |
| 17 | 30,818 | 30,596 | 30,861 | 33,063 |
| 18 | 31,471 | 30,973 | 31,510 | 33,448 |
| 19 | 32,198 | 31,451 | 31,891 | 33,170 |

After:

| Hour | Average of 3 | Stack |
| --- | --- | --- |
| 15 | 30,619 | 30,704 |
| 16 | 31,115 | 31,189 |
| 17 | 30,758 | 30,843 |
| 18 | 31,318 | 31,404 |
| 19 | 31,846 | 31,865 |

For hour 15: (30,575 + 30,515 + 30,767) / 3 = 30,619 MW. The stack multiplies each forecast by its weight and adds them up.

## Demand each hour

**MAE** is the average error: add up the errors of all hours and divide by the number of hours. With made-up errors of 100, 300 and 200 MW, it is 200 MW. **MAPE** is the same in percent of the real demand.

**Set A: all complete days (358 days, 8,591 hours)**

| Who | Training MAE | 2025 fold MAE | 2026 MAE | 2026 MAPE | Rank |
| --- | --- | --- | --- | --- | --- |
| **CatBoost (final)** | 515 | 838 | 890 | 4.2% | 1 |
| Average of 3 | 510 | 731 * | 895 | 4.2% | 2 |
| Stack | 543 | 763 * | 901 | 4.2% | 3 |
| LightGBM | 589 | 857 | 915 | 4.3% | 4 |
| XGBoost | 465 | 858 | 922 | 4.3% | 5 |
| Random Forest | 233 | 1,003 | 1,013 | 4.8% | 6 |
| Ridge | 1,259 | 1,388 | 1,451 | 7.1% | 7 |
| Baseline (same hour last week) | – | 2,770 | 2,803 | 13.4% | – |

\* The average and the stack were scored on **folds 2 to 5 only** in 2025. Those folds leave out January to mid-March, the hardest part, so these numbers look too good next to the others.

**Set B: days with an official forecast (332 days, 7,967 hours)**

| Who | Training MAE | 2025 fold MAE | 2026 MAE | 2026 MAPE | Rank |
| --- | --- | --- | --- | --- | --- |
| **CatBoost (final)** | 515 | 838 | 830 | 4.0% | 1 |
| Average of 3 | 510 | 731 * | 831 | 4.0% | 2 |
| Stack | 543 | 763 * | 838 | 4.1% | 3 |
| LightGBM | 589 | 857 | 847 | 4.1% | 4 |
| XGBoost | 465 | 858 | 857 | 4.1% | 5 |
| Random Forest | 233 | 1,003 | 961 | 4.7% | 6 |
| Ridge | 1,259 | 1,388 | 1,381 | 7.0% | 7 |
| Baseline (same hour last week) | – | 2,770 | 2,671 | 13.0% | – |
| Official forecast | – | 547 | 529 | 2.6% | – |

\* The average and the stack were scored on **folds 2 to 5 only** in 2025. Those folds leave out January to mid-March, the hardest part, so these numbers look too good next to the others.

- The rank counts only our seven models.
- **On set B, most models look better than in 2025.** That is because 26 winter days are missing there, not because they improved.
- **A low training error does not mean a good model.** Random Forest has the lowest one (233 MW), but is only number 6 on new days. It remembers the days it has seen.
- The training error of the stack only adds up models that already saw those days. It says little.

![2025 and 2026](charts/comparison.png)

- **What you see:** the error of every model in 2025 (gray) and in 2026 (blue).
- **How one point is made:** one blue bar is the average of 8,591 hourly errors.
- **What it means:** the blue bars are longer than the gray ones for every model. For the average and the stack, part of the difference is only the missing winter in their gray bar.

## Did the order stay the same?

To be fair to the average and the stack, this table uses the same part of the year for everyone: from March 15, where fold 2 starts.

| Who | 2025, folds 2 to 5: MAE | Rank | 2026, from March 15: MAE | Rank | Change |
| --- | --- | --- | --- | --- | --- |
| **CatBoost (final)** | 730 | 1 | 813 | 1 | +11% |
| Average of 3 | 731 | 2 | 815 | 2 | +12% |
| Stack | 763 | 5 | 822 | 3 | +8% |
| LightGBM | 762 | 4 | 831 | 4 | +9% |
| XGBoost | 755 | 3 | 842 | 5 | +12% |
| Random Forest | 893 | 6 | 952 | 6 | +7% |
| Ridge | 1,260 | 7 | 1,367 | 7 | +9% |

**Almost.** CatBoost stays first, the average second, LightGBM fourth, Random Forest sixth and Ridge last. XGBoost fell from third to fifth, and the stack climbed from fifth to third.

The first five are close together, so their order can easily change by luck.

## Which models got worse?

**All of them.** From March 15, the errors grew by 7% (Random Forest) to 12% (XGBoost). The official forecast also got worse in that time, from 498 to 528 MW (+6%).

On the whole year, XGBoost and LightGBM got worse the most (about 7%), and Random Forest the least (1%).

All models learned from the same days and use the same inputs. So a likely reason is that 2026 was different from 2024 and 2025. This is not proven.

## The high-demand warning

- **Caught:** a high day, and the model warned. **Missed:** a high day without a warning. **False alarm:** a warning on a normal day.
- **Recall** = caught / all high days. For our warning: 54 / 69 = 78%.
- **Precision** = caught / all warnings. For our warning: 54 / 58 = 93%.

**Set A: 358 days**

| Who | Caught (of 69) | Missed | False alarms | Recall | Precision | 2025 recall / precision |
| --- | --- | --- | --- | --- | --- | --- |
| **CatBoost above the limit (final)** | 54 | 15 | 4 | 78% | 93% | 85% / 88% |
| Logistic Regression | 53 | 16 | 39 | 77% | 58% | 89% / 62% |
| Random Forest | 56 | 13 | 5 | 81% | 92% | 81% / 88% |
| SVM | 49 | 20 | 3 | 71% | 94% | 81% / 88% |

**Set B: 332 days**

| Who | Caught (of 55) | Missed | False alarms | Recall | Precision | 2025 recall / precision |
| --- | --- | --- | --- | --- | --- | --- |
| Official forecast above the limit | 52 | 3 | 2 | 95% | 96% | 98% / 90% |
| **CatBoost above the limit (final)** | 43 | 12 | 2 | 78% | 96% | 85% / 88% |
| Logistic Regression | 41 | 14 | 31 | 75% | 57% | 89% / 62% |
| Random Forest | 45 | 10 | 2 | 82% | 96% | 81% / 88% |
| SVM | 43 | 12 | 1 | 78% | 98% | 81% / 88% |

- This Random Forest is not the one of the hourly tables. It was trained on whole days and only answers "high day or not?".
- **Random Forest** caught 2 more high days than our warning, with 1 more false alarm. It is the only one of our models with a recall of at least 80%.
- **SVM** fell from a recall of 81% to 71%, and **Logistic Regression** from 89% to 77%.
- **Logistic Regression** also gives 39 false alarms.
- **The official forecast** is still clearly the best warning.

## Why we do not switch

Random Forest won the warning by 2 days out of 69. That can be luck: in 2025 our warning caught 2 more than Random Forest.

More important: 2026 was our exam. If we pick the winner after seeing the exam, its score is no longer a fair test. We would need a new year to know if it is really better.

**What we can learn for a next version:** Random Forest is worth another look as a warning, tested on days that nobody has seen yet.

---

Made by `src/extra_compare.py`. The forecasts were made once, on 2026-12-27 19:59, with the code of commit `41e6507`. The final results are in [report.md](report.md).
