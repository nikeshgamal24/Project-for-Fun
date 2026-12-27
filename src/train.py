"""Milestone 3: train every model and setting on the five folds and save the predictions.

Grid search (small models): every combination of the listed settings.
Random search (LightGBM, XGBoost, CatBoost): a fixed number of random combinations,
always including the best settings of the wide search.
205 combinations x 5 folds = 1,025 trainings. Nothing after 2025-12-31 is kept.

Run after src/features.py:
  .venv/bin/python src/train.py --time   estimate the total time first
  .venv/bin/python src/train.py          the full run, with one progress line per training
"""
from pathlib import Path
import sys
import time

import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402
import features as F  # noqa: E402

LAST_DAY = pd.Timestamp("2025-12-31")   # 2026 is only for milestone 4
SEED, JOBS, TREES = 42, 3, 300


def sample(space, n, first=None):
    """n random combinations from space (random search). `first` is always one of them."""
    picked = [{k: first[k] for k in space}] if first else []
    for p in ParameterSampler(space, n_iter=n, random_state=SEED):
        p = {k: p[k] for k in space}
        if p not in picked and len(picked) < n:
            picked.append(p)
    return picked


# Fine search: values close around the best settings of the wide search.
LIGHTGBM_SPACE = {"num_leaves": [4, 5, 6, 7, 8, 9, 10, 12], "n_estimators": [1500, 2000, 2500, 3000, 4000],
                  "learning_rate": [0.03, 0.04, 0.05, 0.06, 0.07], "min_child_samples": [10, 15, 20, 25, 30],
                  "colsample_bytree": [0.4, 0.5, 0.6, 0.7], "reg_lambda": [5, 10, 15, 20, 30]}
XGBOOST_SPACE = {"max_depth": [5, 6, 7], "n_estimators": [700, 850, 1000, 1250, 1500, 2000],
                 "learning_rate": [0.01, 0.015, 0.02, 0.025, 0.03], "min_child_weight": [10, 15, 20, 30, 40],
                 "subsample": [0.5, 0.6, 0.7, 0.8], "colsample_bytree": [0.4, 0.5, 0.6, 0.7],
                 "reg_lambda": [5, 10, 15, 20, 30]}
CATBOOST_SPACE = {"depth": [3, 4, 5], "iterations": [1500, 2000, 2500, 3000, 4000],
                  "learning_rate": [0.03, 0.04, 0.05, 0.06, 0.07], "l2_leaf_reg": [1, 2, 3, 4, 5, 7],
                  "rsm": [0.6, 0.7, 0.8, 0.9, 1.0]}

# Best settings of the wide search. They are always the first combination tried.
LIGHTGBM_FIRST = {"num_leaves": 7, "n_estimators": 2000, "learning_rate": 0.05, "min_child_samples": 20,
                  "colsample_bytree": 0.6, "reg_lambda": 10}
XGBOOST_FIRST = {"max_depth": 6, "n_estimators": 1000, "learning_rate": 0.02, "min_child_weight": 20,
                 "subsample": 0.7, "colsample_bytree": 0.6, "reg_lambda": 10}
CATBOOST_FIRST = {"depth": 4, "iterations": 2000, "learning_rate": 0.05, "l2_leaf_reg": 3, "rsm": 1.0}

# Simplest first: this order decides the 2% rule.
# A dict means "try every combination"; a list holds the exact combinations to try.
HOURLY_GRID = {
    "Ridge": {"alpha": [0.001, 0.01, 0.1, 1]},
    "Random Forest": {"min_samples_leaf": [1, 2, 3], "max_features": [0.4, 0.5, 0.6]},
    "LightGBM": sample(LIGHTGBM_SPACE, 50, LIGHTGBM_FIRST),
    "XGBoost": sample(XGBOOST_SPACE, 50, XGBOOST_FIRST),
    "CatBoost": sample(CATBOOST_SPACE, 60, CATBOOST_FIRST),
}
DAILY_GRID = {
    "Logistic Regression": {"C": [0.3, 0.5, 1, 2, 3]},
    "Random Forest": {"min_samples_leaf": [3, 4, 5, 6, 7], "max_features": [0.2, 0.3, 0.4]},
    "SVM": {"C": [300, 1000, 3000], "gamma": [0.003, 0.005, 0.01, 0.02]},
}


def scaled(features, model):
    """One yes/no column per hour, weekday and month; the other inputs scaled.
    The scaling is learned in fit(), so from the training rows only."""
    cats = [c for c in ["hour", "weekday", "month"] if c in features]
    nums = [c for c in features if c not in cats]
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
                              ("num", StandardScaler(), nums)])
    return make_pipeline(prep, model)


def make_hourly(name, p):
    if name == "Ridge":
        return scaled(F.HOURLY_FEATURES, Ridge(**p))
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=TREES, random_state=SEED, n_jobs=JOBS, **p)
    if name == "LightGBM":
        return LGBMRegressor(random_state=SEED, n_jobs=JOBS, deterministic=True,
                             force_row_wise=True, verbose=-1, **p)
    if name == "XGBoost":
        return XGBRegressor(random_state=SEED, n_jobs=JOBS, tree_method="hist", **p)
    if name == "CatBoost":
        return CatBoostRegressor(random_seed=SEED, thread_count=JOBS, verbose=False, allow_writing_files=False, **p)
    raise ValueError(f"Unknown hourly model: {name}")


def make_daily(name, p):
    if name == "Logistic Regression":
        return scaled(F.DAILY_FEATURES, LogisticRegression(class_weight="balanced", max_iter=5000, **p))
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=TREES, class_weight="balanced", random_state=SEED,
                                      n_jobs=JOBS, **p)
    return scaled(F.DAILY_FEATURES, SVC(kernel="rbf", class_weight="balanced", **p))


def combos(grid):
    """Every (model, settings, label) in the grid."""
    for name, g in grid.items():
        for p in (g if isinstance(g, list) else [{k: p[k] for k in g} for p in ParameterGrid(g)]):
            yield name, p, f"{name} | " + ", ".join(f"{k}={v}" for k, v in p.items())


def score_of(model, X):
    """The warning score: distance from the border for SVM, a 0-to-1 score for the others."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def between(t, start, end):
    return t[(t["date"] >= start) & (t["date"] <= end)]


def hourly_parts(x, f):
    """Training rows (up to the day before the gap day) and check rows of one fold."""
    tr = between(x, f["train_start"], f["train_end"])
    return tr[tr[F.HOURLY_FEATURES + ["demand"]].notna().all(axis=1)], E.scored_hours(x, f)


def daily_parts(d, f):
    tr = between(F.usable_days(d), f["train_start"], f["train_end"])
    tr = tr.assign(high=(tr["peak"] >= F.high_limit(d, f)).astype(int))
    return tr[tr[F.DAILY_FEATURES].notna().all(axis=1)], E.labelled_days(d, f)


class Progress:
    """Prints one line after each training. The time left is estimated from the average time of each
    model so far (a model not seen yet counts as an average training), so it is rough at the start."""

    def __init__(self, folds):
        self.left = {(q, name): len(list(combos({name: g}))) * folds
                     for q, grid in (("hourly", HOURLY_GRID), ("daily", DAILY_GRID)) for name, g in grid.items()}
        self.total, self.done, self.spent = sum(self.left.values()), 0, {}
        self.start = self.last = time.time()

    def step(self, question, name, fold):
        now = time.time()
        self.spent.setdefault((question, name), []).append(now - self.last)
        self.last, self.done = now, self.done + 1
        self.left[question, name] -= 1
        so_far = now - self.start
        mean = {k: sum(v) / len(v) for k, v in self.spent.items()}
        left = sum(count * mean.get(k, so_far / self.done) for k, count in self.left.items())
        print(f"{self.done}/{self.total} ({self.done / self.total:.0%}) | {name} ({question}) | fold {fold} | "
              f"{so_far / 60:.1f} min so far | about {left / 60:.0f} min left", flush=True)


def run_hourly(x, folds, grid=HOURLY_GRID, progress=None):
    preds, scores = [], []
    for _, f in folds.iterrows():
        tr, ck = hourly_parts(x, f)
        out = ck[["utc_end", "date", "hour", "fold", "demand", "forecast", "baseline"]].copy()
        for name, p, label in combos(grid):
            m = make_hourly(name, p).fit(tr[F.HOURLY_FEATURES], tr["demand"])
            out[label] = m.predict(ck[F.HOURLY_FEATURES]).round(3)
            scores.append({"question": "hourly", "model": name, "label": label, "fold": f["fold"], "rows": len(tr),
                           "train_score": round(E.mae(m.predict(tr[F.HOURLY_FEATURES]), tr["demand"]), 4)})
            if progress:
                progress.step("hourly", name, f["fold"])
        preds.append(out)
    return pd.concat(preds), pd.DataFrame(scores)


def run_daily(d, folds, grid=DAILY_GRID, progress=None):
    preds, scores = [], []
    for _, f in folds.iterrows():
        tr, ck = daily_parts(d, f)
        out = ck[["date", "fold", "peak", "limit", "high", "official_warn"]].copy()
        for name, p, label in combos(grid):
            m = make_daily(name, p).fit(tr[F.DAILY_FEATURES], tr["high"])
            out[label] = score_of(m, ck[F.DAILY_FEATURES]).round(6)
            scores.append({"question": "daily", "model": name, "label": label, "fold": f["fold"], "rows": len(tr),
                           "train_score": round(average_precision_score(tr["high"], score_of(m, tr[F.DAILY_FEATURES])), 4)})
            if progress:
                progress.step("daily", name, f["fold"])
        preds.append(out)
    return pd.concat(preds), pd.DataFrame(scores)


def load_tables():
    """The feature tables, cut at the end of 2025."""
    h = F.load_hourly()
    h = h[h["date"] <= LAST_DAY]
    return F.build_hourly(h), F.build_daily(h)


def slowest(name):
    """The combination with the most work, to estimate the time."""
    work = {"LightGBM": lambda p: p["n_estimators"] * p["num_leaves"],
            "XGBoost": lambda p: p["n_estimators"] * 2 ** p["max_depth"],
            "CatBoost": lambda p: p["iterations"] * 2 ** p["depth"],
            "Random Forest": lambda p: p["max_features"] / p["min_samples_leaf"],
            "Ridge": lambda p: 1}[name]
    return max((p for n, p, _ in combos({name: HOURLY_GRID[name]})), key=work)


def estimate():
    """Train the slowest combination of each hourly model once, on the biggest fold.
    Time x combinations x 5 folds is an upper limit; the real run should be faster."""
    x, _ = load_tables()
    tr, _ = hourly_parts(x, F.make_folds().iloc[-1])
    total = 0
    for name in HOURLY_GRID:
        t = time.time()
        make_hourly(name, slowest(name)).fit(tr[F.HOURLY_FEATURES], tr["demand"])
        t = time.time() - t
        n = len(list(combos({name: HOURLY_GRID[name]})))
        total += t * n * 5
        print(f"{name}: slowest training {t:.1f} s, {n} combinations, at most {t * n * 5 / 60:.0f} min")
    print(f"Hourly models together: at most about {total / 60:.0f} min (the daily models are small)")


def main():
    t0 = time.time()
    x, d = load_tables()
    folds = F.make_folds()
    progress = Progress(len(folds))
    hp, hs = run_hourly(x, folds, progress=progress)
    dp, ds = run_daily(d, folds, progress=progress)
    hp.to_csv(F.PROCESSED / "m3_hourly_predictions.csv", index=False)
    dp.to_csv(F.PROCESSED / "m3_daily_predictions.csv", index=False)
    s = pd.concat([hs, ds])
    s.to_csv(F.PROCESSED / "m3_training_scores.csv", index=False)
    print(f"{s['label'].nunique()} labels, {len(s)} trainings, {len(hp)} check hours, {len(dp)} check days, "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    estimate() if "--time" in sys.argv else main()
