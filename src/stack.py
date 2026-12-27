"""Milestone 3: combine the hourly models (simple average and stacking).

Uses only the saved check-day predictions, so every prediction was made on days the model
had not seen. For fold k the stacking weights are learned from earlier folds only, and the
last day before fold k is left out, because its demand is not complete when we predict.
Fold 1 has no earlier fold, so stacking is scored on folds 2 to 5.
"""
from sklearn.linear_model import LinearRegression

AVERAGE_OF = ["LightGBM", "XGBoost", "CatBoost"]


def best_labels(preds, scores):
    """{model: label of its setting with the lowest pooled fold MAE}."""
    s = scores[scores["question"] == "hourly"].drop_duplicates("label")
    mae = {l: (preds[l] - preds["demand"]).abs().mean() for l in s["label"]}
    return {m: min(g["label"], key=mae.get) for m, g in s.groupby("model", sort=False)}


def average(preds, best):
    """The plain mean of the three boosting models. Nothing is learned here."""
    return preds[[best[m] for m in AVERAGE_OF]].mean(axis=1)


def learn_weights(preds, best, day):
    """One weight of 0 or more per model, from check days at least 2 days before `day`."""
    past = preds[(day - preds["date"]).dt.days >= 2]
    cols = list(best.values())
    m = LinearRegression(positive=True, fit_intercept=False).fit(past[cols], past["demand"])
    return dict(zip(best, m.coef_))


def stack(preds, best):
    """Stacked predictions (empty in fold 1) and the weights used in each fold."""
    out, weights = preds["demand"] * float("nan"), {}
    for k in sorted(preds["fold"].unique())[1:]:
        rows = preds["fold"] == k
        w = learn_weights(preds, best, preds.loc[rows, "date"].min())
        weights[k] = w
        out[rows] = sum(w[m] * preds.loc[rows, best[m]] for m in best)
    return out, weights
