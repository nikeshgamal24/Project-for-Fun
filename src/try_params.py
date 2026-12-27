"""Try your own settings for one hourly model on our five time-based folds.

1. Edit my_params.json in the main folder.
2. Run, for example:  .venv/bin/python src/try_params.py LightGBM

It compares your settings with reports/m3/best_params.json and adds one line to
reports/m3/my_tries.csv. It never changes choices.json or best_params.json, and never loads 2026.
"""
from datetime import datetime
from pathlib import Path
import csv
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402
import features as F  # noqa: E402
import train as T  # noqa: E402

MY_PARAMS = F.ROOT / "my_params.json"
BEST = F.ROOT / "reports" / "m3" / "best_params.json"
TRIES = F.ROOT / "reports" / "m3" / "my_tries.csv"
CLOSE = 0.02
HEADER = ["date", "model", "settings", "training_mae", "fold_mae"] + [f"fold_{k}" for k in range(1, 6)] + ["best_mae", "result"]

# setting: (whole number?, lowest, highest). Models share some names, so the limits are the same for all.
LIMITS = {
    "alpha": (False, 0, 1e6), "min_samples_leaf": (True, 1, 1000), "max_features": (False, 0.01, 1),
    "num_leaves": (True, 2, 1024), "n_estimators": (True, 1, 5000), "iterations": (True, 1, 5000),
    "learning_rate": (False, 0.001, 1), "min_child_samples": (True, 1, 5000), "min_child_weight": (False, 0, 5000),
    "colsample_bytree": (False, 0.1, 1), "subsample": (False, 0.1, 1), "reg_lambda": (False, 0, 1000),
    "rsm": (False, 0.1, 1),
    "max_depth": (True, 1, 12), "depth": (True, 1, 10), "l2_leaf_reg": (False, 0, 1000),
}


# settings added after my_params.json was made: if missing, the value that changes nothing is used
DEFAULTS = {"rsm": 1.0}


class Wrong(Exception):
    """A mistake in the command or in my_params.json, with a message for the user."""


def setting_names(model):
    return list(next(p for _, p, _ in T.combos({model: T.HOURLY_GRID[model]})))


def check(model, p):
    """Stop with a clear message if a setting is missing, unknown or has an impossible value."""
    names = setting_names(model)
    if not isinstance(p, dict):
        raise Wrong(f"The settings of {model} must look like {{\"{names[0]}\": value}}.")
    for k in p:
        if k not in names:
            raise Wrong(f"{model} has no setting called \"{k}\". Use: {', '.join(names)}.")
    for k in names:
        if k not in p and k in DEFAULTS:
            print(f"Note: \"{k}\" is not in your settings for {model}, so {DEFAULTS[k]} is used. You may add it.")
            p = {**p, k: DEFAULTS[k]}
    for k in names:
        if k not in p:
            raise Wrong(f"The setting \"{k}\" is missing for {model}. Copy it from reports/m3/best_params.json.")
        whole, low, high = LIMITS[k]
        v = p[k]
        kind = "a whole number" if whole else "a number"
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v <= high or (whole and v != int(v)):
            raise Wrong(f"{k} = {json.dumps(v)} is not possible. It must be {kind} from {low:g} to {high:g}.")
    return {k: int(p[k]) if LIMITS[k][0] else p[k] for k in names}


def read_settings(model, path=None):
    path = path or MY_PARAMS
    if model not in T.HOURLY_GRID:
        raise Wrong(f"There is no hourly model called \"{model}\". Use: {', '.join(T.HOURLY_GRID)}.")
    try:
        mine = json.loads(path.read_text())
    except FileNotFoundError:
        raise Wrong(f"{path.name} does not exist. Run src/compare.py to make it.")
    except json.JSONDecodeError as e:
        raise Wrong(f"{path.name} is not valid JSON (line {e.lineno}): {e.msg}. Check commas and quotes.")
    if not isinstance(mine, dict) or model not in mine:
        raise Wrong(f"{path.name} has no settings for {model}.")
    return check(model, mine[model])


def run(model, p):
    """Train on the five folds with the same code as src/train.py."""
    x, _ = T.load_tables()
    preds, scores = T.run_hourly(x, F.make_folds(), {model: [p]})
    label = scores["label"].iloc[0]
    return {"train": float(scores["train_score"].mean()), "fold": E.mae(preds[label], preds["demand"]),
            "folds": [E.mae(g[label], g["demand"]) for _, g in preds.groupby("fold")]}


def verdict(mine, best):
    if mine < best * (1 - CLOSE):
        return "better by more than 2%"
    return "about the same" if mine <= best * (1 + CLOSE) else "worse"


def save(model, p, s, best, result, path=None):
    """Add one line. The file is only ever opened to append, so old tries stay."""
    path = path or TRIES
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(HEADER)
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), model, json.dumps(p), round(s["train"], 1),
                    round(s["fold"], 1), *[round(v, 1) for v in s["folds"]], round(best, 1), result])


def show(model, p, s, b, result):
    print(f"\n{model}: your settings against the best so far\n")
    print(f"{'':<20}{'yours':>10}{'best':>10}")
    for k in p:
        print(f"{k:<20}{p[k]:>10}{b['settings'][k]:>10}{'' if p[k] == b['settings'][k] else '   <- changed'}")
    print("-" * 40)
    rows = [("Training MAE (MW)", s["train"], b["training_score"]), ("Fold MAE (MW)", s["fold"], b["fold_score"])]
    rows += [(f"  Fold {k}", v, b["score_in_each_fold"][str(k)]) for k, v in enumerate(s["folds"], 1)]
    for name, mine, best in rows:
        print(f"{name:<20}{mine:>10,.0f}{best:>10,.0f}")
    print(f"\nResult: {result} ({s['fold'] / b['fold_score'] - 1:+.1%} fold error; lower is better)")
    print(f"Saved in {TRIES.relative_to(F.ROOT)}")


def main(args):
    if len(args) != 1:
        raise Wrong(f"Give one model name, for example: src/try_params.py LightGBM\nModels: {', '.join(T.HOURLY_GRID)}")
    model = args[0]
    p = read_settings(model)
    if not BEST.exists():
        raise Wrong("reports/m3/best_params.json does not exist. Run src/compare.py first.")
    best = json.loads(BEST.read_text())["hourly"][model]
    print(f"Training {model} on the five folds...", flush=True)
    s = run(model, p)
    result = verdict(s["fold"], best["fold_score"])
    save(model, p, s, best["fold_score"], result)
    show(model, p, s, best, result)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Wrong as e:
        sys.exit(f"Problem: {e}")
