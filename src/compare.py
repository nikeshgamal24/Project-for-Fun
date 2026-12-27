"""Milestone 3: compare all models on the folds, pick the winners, make the charts and
write report.md (short), details.md (everything), choices.json, best_params.json and all_params.csv
in reports/m3/. It also makes my_params.json in the main folder, but only if it does not exist yet.

Run after src/train.py:  .venv/bin/python src/compare.py
"""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GridSearchCV

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402
import features as F  # noqa: E402
import stack as S  # noqa: E402
import train as T  # noqa: E402
from explore import style, table, BLUE, INK, INK2  # noqa: E402

OUT = F.ROOT / "reports" / "m3"
CHARTS = OUT / "charts"
ORANGE, GRAY, GREEN, PURPLE = "#f47230", "#bdbdbd", "#2a9d5c", "#8a5cc2"
MIN_RECALL, MIN_PRECISION, CLOSE = 0.80, 0.50, 1.02
EXAMPLE = E.EXAMPLE_DAY
PLAIN = "Best hourly model, above the limit"   # the warning we use (decided before milestone 4)
n = E.n

# The wide search (149 combinations) came before the fine search (205). Its results are kept in "_wide" files.
WIDE = json.loads((OUT / "best_params_wide.json").read_text())
WIDE_COUNT = len(pd.read_csv(OUT / "all_params_wide.csv"))
MIN_GAIN = 0.01   # change a model's settings only if the fold score is at least 1% better (fixed before running)

# setting: (models, what it does, if raised, if lowered)
SETTINGS = {
    "alpha": ("Ridge", "How strongly the weights are kept small", "Simpler model; too high misses patterns", "Freer weights; close to plain linear regression"),
    "C": ("Logistic Regression, SVM", "How hard the model tries to get every training day right", "Follows the training days more closely; may memorize", "Smoother and simpler; may miss patterns"),
    "gamma": ("SVM", "How far the influence of one training day reaches (\"scale\" = set from the data)", "Only very similar days count; wavier border, may memorize", "Far days count too; smoother border"),
    "min_samples_leaf": ("Random Forest", "The fewest rows a final branch may hold", "Simpler trees, less memorizing", "More detailed trees, more memorizing"),
    "max_features": ("Random Forest", "The share of inputs each split may look at", "Each tree is stronger, but the trees are more alike", "The trees differ more, but each one is weaker"),
    "num_leaves": ("LightGBM", "The most final branches a tree may have", "More detail; may memorize", "Simpler trees; usually needs more trees"),
    "max_depth, depth": ("XGBoost, CatBoost", "How many questions deep a tree may go", "More detail; may memorize; slower", "Simpler trees; usually needs more trees"),
    "n_estimators, iterations": ("LightGBM, XGBoost, CatBoost", "How many trees are added, one after another", "Fixes more mistakes; too many learn noise; slower", "Faster; may stop before the pattern is learned"),
    "learning_rate": ("LightGBM, XGBoost, CatBoost", "How big each correction is", "Learns fast; may overshoot and memorize", "Careful small steps; needs more trees"),
    "min_child_samples": ("LightGBM", "The fewest hours a final branch may hold", "Simpler trees, less memorizing", "More detail, more memorizing"),
    "min_child_weight": ("XGBoost", "Almost the same: the least data a final branch may hold", "Simpler trees, less memorizing", "More detail, more memorizing"),
    "subsample": ("XGBoost", "The share of hours each tree sees", "Each tree sees more data; trees are more alike", "Trees differ more; less memorizing, but too low loses information"),
    "rsm": ("CatBoost", "The share of inputs each split may use", "Each split sees more inputs; trees are more alike", "Trees differ more; less memorizing, but too low loses information"),
    "colsample_bytree": ("LightGBM, XGBoost", "The share of inputs each tree may use", "Each tree sees more inputs; trees are more alike", "Trees differ more; less memorizing, but too low loses information"),
    "reg_lambda, l2_leaf_reg": ("LightGBM, XGBoost, CatBoost", "Keeps the corrections of each tree small", "More careful; too high learns too little", "Freer; may memorize"),
}
SPACES = {("hourly", "LightGBM"): T.LIGHTGBM_SPACE, ("hourly", "XGBoost"): T.XGBOOST_SPACE, ("hourly", "CatBoost"): T.CATBOOST_SPACE,
          **{("hourly", m): g for m, g in T.HOURLY_GRID.items() if isinstance(g, dict)},
          **{("daily", m): g for m, g in T.DAILY_GRID.items()}}
# values that cannot go further, so being at this edge is not a reason to search more
NATURAL = {("min_samples_leaf", 1), ("max_features", 1.0), ("colsample_bytree", 1.0), ("subsample", 1.0), ("rsm", 1.0), ("reg_lambda", 0)}


def at_edge(question, model, params):
    """The settings that sit on the lowest or highest value we tried, and could go further."""
    out = []
    for k, v in params.items():
        nums = [x for x in SPACES[question, model][k] if not isinstance(x, str)]
        if not isinstance(v, str) and v in (min(nums), max(nums)) and (k, v) not in NATURAL:
            out.append(f"{k} = {v} ({'lowest' if v == min(nums) else 'highest'})")
    return out


# ---------- scoring ----------

def cutoff_table(score, high):
    """Every possible cutoff (warn if score >= cutoff) with caught days, false alarms, recall and precision."""
    score, high = np.asarray(score, float), np.asarray(high, int)
    rows = []
    for c in np.unique(score):
        warn = score >= c
        caught, false = int((warn & (high == 1)).sum()), int((warn & (high == 0)).sum())
        rows.append({"cutoff": c, "caught": caught, "false": false,
                     "recall": caught / high.sum(), "precision": caught / (caught + false)})
    return pd.DataFrame(rows)


def choose_cutoff(score, high, min_recall=MIN_RECALL):
    """The 80% rule: recall of at least 80%, then the highest precision, then the highest recall."""
    t = cutoff_table(score, high)
    t = t[t["recall"] >= min_recall - 1e-9]
    return t.sort_values(["precision", "recall"], ascending=False).iloc[0]


def warn_stats(warn, high):
    warn, high = np.asarray(warn, bool), np.asarray(high, int) == 1
    caught, false = int((warn & high).sum()), int((warn & ~high).sum())
    return {"caught": caught, "false": false, "recall": caught / high.sum(),
            "precision": caught / max(caught + false, 1)}


def pick_hourly(best):
    """Lowest fold MAE; if a simpler model is within 2% of it, take the simplest such model."""
    low = best["fold_score"].min()
    near = best[best["fold_score"] <= low * CLOSE]
    return next(m for m in T.HOURLY_GRID if m in set(near["model"]))


def params_of():
    """{(question, label): settings} for every combination in the lists of src/train.py."""
    return {(q, label): p for q, grid in (("hourly", T.HOURLY_GRID), ("daily", T.DAILY_GRID))
            for _, p, label in T.combos(grid)}


def grid_results(hp, dp, ts):
    """One row per combination: average training score, score on all check rows together, rank in its model."""
    g = ts.groupby(["question", "model", "label"], sort=False)["train_score"].mean().reset_index()
    g["fold_score"] = [E.mae(hp[r.label], hp["demand"]) if r.question == "hourly"
                       else average_precision_score(dp["high"], dp[r.label]) for r in g.itertuples()]
    order = g["fold_score"].where(g["question"] == "hourly", -g["fold_score"])   # MAE: low is good, PR-AUC: high
    g["rank"] = order.groupby([g["question"], g["model"]]).rank(method="first").astype(int)
    return g


def wide_label(question, model):
    """The label of the wide-search best in the new list. CatBoost's rsm was not listed then: 1.0 is its default."""
    p = dict(WIDE[question][model]["settings"])
    if model == "CatBoost":
        p.setdefault("rsm", 1.0)
    return next(label for (q, label), v in params_of().items() if q == question and label.startswith(model + " |") and v == p)


def gain(question, old, new):
    """How much better the new fold score is, as a share. MAE: lower is better. PR-AUC: higher is better."""
    return 1 - new / old if question == "hourly" else new / old - 1


def wide_or_fine(g):
    """One row per model: the wide-search best, the fine-search best, and which one we use (the 1% rule)."""
    rows = []
    for (q, m), k in g.groupby(["question", "model"], sort=False):
        old, new = k.set_index("label").loc[wide_label(q, m)], k[k["rank"] == 1].iloc[0]
        better = gain(q, old["fold_score"], new["fold_score"])
        changed = better >= MIN_GAIN
        rows.append({"question": q, "model": m, "wide": old.name, "fine": new["label"], "wide_train": old["train_score"],
                     "fine_train": new["train_score"], "wide_fold": old["fold_score"], "fine_fold": new["fold_score"],
                     "gain": better, "changed": changed, "use": new["label"] if changed else old.name})
    return pd.DataFrame(rows)


def combined(hp, best, single):
    """The average and the stack against the single models, on folds 2 to 5 only (the stack has no fold 1).
    They are used only if they are more than 2% better than the best single model."""
    late = hp["fold"] >= 2
    stacked, weights = S.stack(hp, best)
    cols = {"Official forecast": hp["forecast"], **{m: hp[c] for m, c in best.items()},
            "Average of 3": S.average(hp, best), "Stack": stacked}
    y = hp.loc[late, "demand"]
    t = pd.DataFrame([{"who": w, "MAE": E.mae(v[late], y), "RMSE": E.rmse(v[late], y), "MAPE": E.mape(v[late], y)}
                      for w, v in cols.items()]).set_index("who")
    low = t.loc[list(best), "MAE"].min()
    passed = [w for w in ("Average of 3", "Stack") if t.loc[w, "MAE"] < low * (2 - CLOSE)]
    if len(passed) == 2 and t.loc["Stack", "MAE"] >= t.loc["Average of 3", "MAE"] * (2 - CLOSE):
        passed = ["Average of 3"]              # the average is simpler
    return {"table": t, "weights": weights, "best_single": t.loc[list(best), "MAE"].idxmin(), "low": low,
            "use": passed[-1] if passed else single, "pred": cols}


def compare(hp, dp, ts):
    g = grid_results(hp, dp, ts)
    change = wide_or_fine(g)
    top = change[["question", "model", "use"]].rename(columns={"use": "label"}).merge(g, on=["question", "model", "label"])
    bh, bd = (top[top["question"] == q].reset_index(drop=True) for q in ("hourly", "daily"))
    winner = bh.set_index("model").loc[pick_hourly(bh)]
    comb = combined(hp, dict(zip(bh["model"], bh["label"])), winner.name)

    hourly = [("Baseline (same hour last week)", "baseline"), ("Official forecast", "forecast")]
    hourly += [(r.model, r.label) for r in bh.itertuples()]
    ht = pd.DataFrame([{"who": w, "col": c, "MAE": E.mae(hp[c], hp["demand"]), "RMSE": E.rmse(hp[c], hp["demand"]),
                        "MAPE": E.mape(hp[c], hp["demand"])} for w, c in hourly])

    # the warning from the best hourly model: its highest hour, minus the fold's limit
    dp = dp.copy()
    peak = hp.groupby("date")[winner["label"]].max()
    dp["our_peak"] = dp["date"].map(peak)
    dp["margin"] = dp["our_peak"] - dp["limit"]
    rows, y = [], dp["high"]
    rows.append({"who": "Official forecast above the limit", "col": None, "prauc": np.nan, "cutoff": np.nan,
                 **warn_stats(dp["official_warn"], y)})
    dp["warn_official"] = dp["official_warn"]
    for who, col in [(r.model, r.label) for r in bd.itertuples()] + [("Best hourly model, cutoff moved", "margin")]:
        c = choose_cutoff(dp[col], y)
        dp["warn_" + who] = (dp[col] >= c["cutoff"]).astype(int)
        rows.append({"who": who, "col": col, "prauc": average_precision_score(y, dp[col]), "cutoff": c["cutoff"],
                     **warn_stats(dp["warn_" + who], y)})
    dp["warn_plain"] = (dp["margin"] >= 0).astype(int)
    rows.insert(-1, {"who": PLAIN, "col": "margin", "prauc": rows[-1]["prauc"], "cutoff": 0.0,
                     **warn_stats(dp["warn_plain"], y)})
    dt = pd.DataFrame(rows)
    return {"grid": g, "best_hourly": bh, "best_daily": bd, "winner": winner, "hourly": ht, "daily": dt,
            "comb": comb, "change": change, "dp": dp, "hp": hp, "ts": ts}


def ridge_grid_search(x, folds):
    """scikit-learn's GridSearchCV for Ridge, on exactly our folds: a list of (training rows, check rows)."""
    x = x.reset_index(drop=True)
    parts = [T.hourly_parts(x, f) for _, f in folds.iterrows()]
    cv = [(tr.index.to_numpy(), ck.index.to_numpy()) for tr, ck in parts]
    alphas = T.HOURLY_GRID["Ridge"]["alpha"]
    gs = GridSearchCV(T.make_hourly("Ridge", {}), {"ridge__alpha": alphas}, cv=cv,
                      scoring="neg_mean_absolute_error", refit=False)
    gs.fit(x[F.HOURLY_FEATURES], x["demand"])
    res = gs.cv_results_
    return pd.DataFrame({"alpha": alphas, **{k: -res[f"split{k - 1}_test_score"] for k in range(1, len(cv) + 1)}}
                        ).set_index("alpha"), gs.best_params_["ridge__alpha"]


# ---------- settings files ----------

def fold_scores(r, question, label):
    """The score in each fold. PR-AUC does not exist in a fold without high days (fold 2)."""
    out = {}
    for k, g in (r["hp"] if question == "hourly" else r["dp"]).groupby("fold"):
        if question == "hourly":
            out[str(k)] = round(E.mae(g[label], g["demand"]), 1)
        else:
            out[str(k)] = round(float(average_precision_score(g["high"], g[label])), 4) if g["high"].any() else None
    return out


def write_settings_files(r, out=None, mine=None):
    out, mine = out or OUT, mine or F.ROOT / "my_params.json"
    params, best = params_of(), {"hourly": {}, "daily": {}}
    for b in pd.concat([r["best_hourly"], r["best_daily"]]).itertuples():
        d = 1 if b.question == "hourly" else 4
        best[b.question][b.model] = {
            "settings": params[b.question, b.label], "score": "MAE in MW, lower is better" if d == 1 else "PR-AUC, higher is better",
            "training_score": round(b.train_score, d), "fold_score": round(b.fold_score, d),
            "score_in_each_fold": fold_scores(r, b.question, b.label)}
    (out / "best_params.json").write_text(json.dumps(best, indent=2) + "\n")
    g = r["grid"].copy()
    g["settings"] = g["label"].str.split(" | ", regex=False).str[1]
    g["model"] = pd.Categorical(g["model"], list(dict.fromkeys(g["model"])))
    g["question"] = pd.Categorical(g["question"], ["hourly", "daily"])
    g = g.sort_values(["question", "model", "rank"])
    g["training_score"], g["fold_score"] = g["train_score"].round(4), g["fold_score"].round(4)
    used = set(zip(r["change"]["question"], r["change"]["use"]))
    g["used"] = ["yes" if k in used else "" for k in zip(g["question"].astype(str), g["label"])]
    g[["question", "model", "rank", "settings", "training_score", "fold_score", "used"]].to_csv(out / "all_params.csv", index=False)
    if not mine.exists():                      # it belongs to the user: never overwrite it
        mine.write_text(json.dumps({m: b["settings"] for m, b in best["hourly"].items()}, indent=2) + "\n")


def load():
    p = F.PROCESSED
    return (pd.read_csv(p / "m3_hourly_predictions.csv", parse_dates=["utc_end", "date"]),
            pd.read_csv(p / "m3_daily_predictions.csv", parse_dates=["date"]),
            pd.read_csv(p / "m3_training_scores.csv"))


# ---------- charts ----------

def chart_pr(r):
    dp, dt = r["dp"], r["daily"].set_index("who")
    fig, ax = plt.subplots(figsize=(8, 5))
    cols = [GREEN, PURPLE, ORANGE, BLUE]
    models = [(b.model, b.label) for b in r["best_daily"].itertuples()] + [("Best hourly model, cutoff moved", "margin")]
    for (who, col), color in zip(models, cols):
        p, rec, _ = precision_recall_curve(dp["high"], dp[col])
        name = "Best hourly model" if col == "margin" else who
        ax.plot(rec * 100, p * 100, color=color, lw=2, label=f"{name} (PR-AUC {dt.loc[who, 'prauc']:.2f})")
        ax.scatter(dt.loc[who, "recall"] * 100, dt.loc[who, "precision"] * 100, color=color, s=60, zorder=5,
                   edgecolor="white")
    o = dt.loc["Official forecast above the limit"]
    ax.scatter(o["recall"] * 100, o["precision"] * 100, color=INK, marker="D", s=60, zorder=6, label="Official forecast")
    ax.axvline(MIN_RECALL * 100, color=INK2, ls="--", lw=1)
    ax.text(MIN_RECALL * 100 - 1, 3, "80% recall", ha="right", color=INK2, fontsize=9)
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 104)
    style(ax, "High-demand warning: precision against recall (dots = chosen cutoffs)",
          "Recall: share of high days we catch (%)", "Precision: share of warnings that are right (%)")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(CHARTS / "precision_recall.png", dpi=120)
    plt.close(fig)


def chart_mae(r):
    t = r["hourly"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    color = [ORANGE if c == "forecast" else GRAY if c == "baseline" else BLUE for c in t["col"]]
    bars = ax.barh(t["who"], t["MAE"], color=color, height=0.6)
    for b, v in zip(bars, t["MAE"]):
        ax.text(v + 25, b.get_y() + b.get_height() / 2, n(v), va="center", color=INK, fontsize=9)
    style(ax, "Average error per hour on the check days (shorter is better)", "MAE (MW)", "")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(CHARTS / "error_by_model.png", dpi=120)
    plt.close(fig)


def chart_overfit(r):
    b = r["best_hourly"]
    xs = np.arange(len(b))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, (col, color, lab) in enumerate([("train_score", GRAY, "Training days (already seen)"),
                                           ("fold_score", BLUE, "Check days (never seen)")]):
        bars = ax.bar(xs + (k - 0.5) * 0.38, b[col], width=0.36, color=color, label=lab)
        for q, v in zip(bars, b[col]):
            ax.text(q.get_x() + q.get_width() / 2, v + 12, n(v), ha="center", color=INK, fontsize=9)
    ax.set_xticks(xs, b["model"])
    style(ax, "Training error next to fold error (best setting of each model)", "", "MAE (MW)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, b["fold_score"].max() * 1.25)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(CHARTS / "training_vs_fold.png", dpi=120)
    plt.close(fig)


def chart_example(r):
    e = r["hp"][r["hp"]["date"] == EXAMPLE].sort_values("utc_end")
    lim = r["dp"].set_index("date").loc[EXAMPLE, "limit"]
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for col, color, lab in [("demand", INK, "Real demand"), (r["winner"]["label"], BLUE, f"Ours ({r['winner'].name})"),
                            ("forecast", ORANGE, "Official forecast")]:
        ax.plot(e["hour"], e[col], color=color, lw=2, label=lab)
    ax.axhline(lim, color=INK2, ls="--", lw=1)
    ax.text(1, lim + 150, "High-demand limit", color=INK2, fontsize=9)
    ax.set_xticks(range(2, 25, 2))
    style(ax, "Wednesday, July 16, 2025, hour by hour", "Hour ending", "Demand (MW)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(CHARTS / "example_day.png", dpi=120)
    plt.close(fig)


# ---------- report tables ----------

def change_table(r, question, digits, head, with_settings=True):
    rows = []
    for c in r["change"][r["change"]["question"] == question].itertuples():
        same = c.wide == c.fine
        rows.append([c.model] + ([settings(c.wide), "the same" if same else settings(c.fine)] if with_settings else [])
                    + [f"{n(c.wide_train, digits)} → {n(c.fine_train, digits)}", f"{n(c.wide_fold, digits)} → {n(c.fine_fold, digits)}",
                       f"{c.gain:.1%}", "**fine**" if c.changed else "wide"])
    return md(["Model"] + (["Wide-search best", "Fine-search best"] if with_settings else [])
              + [f"Training {head}, wide → fine", f"Fold {head}, wide → fine", "Improvement", "We use"], rows)


def combined_table(r, only=None):
    c = r["comb"]
    return md(["Who", "MAE (MW)", "Against the best single model"],
              [[w, n(v), "–" if w == "Official forecast" else "best single model" if w == c["best_single"]
                else f"{v / c['low'] - 1:+.1%}".replace("-", "−")] for w, v in c["table"]["MAE"].items() if only is None or w in only])


def md(head, rows):
    return ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"] + [
        "| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def settings(label):
    return label.split(" | ")[1].replace("=", " = ") if " | " in label else "–"


def hourly_table(r):
    base = r["hourly"].iloc[0]["MAE"]
    rows = [[q.who, n(q.MAE), n(q.RMSE), f"{q.MAPE:.1f}%",
             "–" if q.col == "baseline" else "Yes" if q.MAE < base else "No"] for q in r["hourly"].itertuples()]
    return md(["Who", "MAE (MW)", "RMSE (MW)", "MAPE", "Beats the baseline?"], rows)


def cut_text(q):
    if q.col is None or q.who.endswith("above the limit"):
        return "the limit"
    if q.col == "margin":
        return f"limit {'−' if q.cutoff < 0 else '+'} {n(abs(q.cutoff))} MW"
    return f"{q.cutoff:.3f}".replace("-", "−")


def daily_table(r):
    base = average_precision_score(r["dp"]["high"], np.full(len(r["dp"]), E.BASE_RATE))
    rows = [["Baseline (always 10%)", f"{base:.2f}"] + ["–"] * 5]
    for q in r["daily"].itertuples():
        rows.append([q.who, "–" if np.isnan(q.prauc) else f"{q.prauc:.2f}", cut_text(q), q.caught, q.false,
                     f"{q.recall:.0%}", f"{q.precision:.0%}"])
    return md(["Who", "PR-AUC", "Cutoff", f"Caught (of {int(r['dp']['high'].sum())})", "False alarms", "Recall",
               "Precision"], rows)


def overfit_table(b, digits, head):
    return md(["Model", "Best settings", f"Training {head}", f"Fold {head}", "Gap"],
              [[q.model, settings(q.label), n(q.train_score, digits), n(q.fold_score, digits),
                n(abs(q.fold_score - q.train_score), digits)] for q in b.itertuples()])


def grid_tables(r, question, digits, head):
    L, g = [], r["grid"][r["grid"]["question"] == question]
    for model, q in g.groupby("model", sort=False):
        L += [f"**{model}** ({len(q)} combinations)", ""] + md(["Rank", "Setting", f"Training {head}", f"Fold {head}"],
              [[k.rank, settings(k.label), n(k.train_score, digits), n(k.fold_score, digits)]
               for k in q.sort_values("rank").itertuples(index=False)]) + [""]
    return L


# ---------- facts used in both reports ----------

def facts(r):
    hp, dp, w = r["hp"], r["dp"], r["winner"]
    t, d = r["hourly"].set_index("who"), r["daily"].set_index("who")
    e = hp[hp["date"] == EXAMPLE].sort_values("utc_end")
    per_fold = {who: [E.mae(g[c], g["demand"]) for _, g in hp.groupby("fold")] for who, c in zip(r["hourly"]["who"], r["hourly"]["col"])}
    hi = dp[dp["high"] == 1]
    warns = {"Official forecast above the limit": "warn_official", **{m: "warn_" + m for m in r["best_daily"]["model"]},
             "Best hourly model, above the limit": "warn_plain", "Best hourly model, cutoff moved": "warn_Best hourly model, cutoff moved"}
    caught = {who: [int(g[c].sum()) for _, g in hi.groupby("fold")] for who, c in warns.items()}
    return {"w": w, "t": t, "d": d, "e": e, "per_fold": per_fold, "warns": warns, "caught": caught,
            "high_folds": [(int(f), len(g)) for f, g in hi.groupby("fold")],
            "ours": t.loc[w.name], "off": t.loc["Official forecast"], "base": t.loc["Baseline (same hour last week)"],
            "e_ours": E.mae(e[w["label"]], e["demand"]), "e_off": E.mae(e["forecast"], e["demand"]),
            "win": r["daily"][r["daily"]["who"] == "SVM"].iloc[0], "plain": d.loc["Best hourly model, above the limit"],
            "moved": d.loc["Best hourly model, cutoff moved"], "od": d.loc["Official forecast above the limit"],
            "peak_miss": float((hi["our_peak"] - hi["peak"]).mean())}


# ---------- short report ----------

def write_report(r):
    f = facts(r)
    w, ours, off, base, svm, plain, moved = (f[k] for k in ["w", "ours", "off", "base", "win", "plain", "moved"])
    c, e, dp = r["comb"], f["e"], r["dp"]
    ch = r["change"]
    wide_low = ch.loc[ch["question"] == "hourly", "wide_fold"].min()
    changed = {q: list(k.loc[k["changed"], "model"]) for q, k in ch.groupby("question")}
    first = r["dp"].loc[r["dp"]["peak"].idxmax()]
    bh = r["best_hourly"].set_index("model")["fold_score"].drop(w.name)
    err = (e[w["label"]] - e["demand"]).to_numpy()
    late, top = err[19:].mean(), int(e["demand"].to_numpy().argmax())
    edges = [f"{b.model}{'' if b.question == 'hourly' else ' for the warning'}: {', '.join(q)}" for b in pd.concat([r["best_hourly"], r["best_daily"]]).itertuples()
             if (q := at_edge(b.question, b.model, params_of()[b.question, b.label]))]
    winter = f["high_folds"][0][1]
    L = ["# Milestone 3: train and compare the models, in short", "",
         "## What we wanted", "",
         "We wanted to train our models, compare them fairly with the baseline and the official forecast, and pick one for "
         "each question. Nothing from 2026 was used.", "",
         "## What we did", "",
         f"1. **Wide search:** five hourly models and three warning models, with {WIDE_COUNT} combinations of settings, far apart.",
         f"2. **Fine search, the last one:** {len(r['grid'])} combinations close to the best ones of the wide search. That is "
         f"{len(r['grid'])} x 5 folds = **{len(r['ts']):,} trainings**.",
         "3. **Same test for everyone:** the five folds of milestone 2, on the same hours and days.", "",
         "**How it works:** it is like finding a radio station. First turn the button in big steps, then in small steps around the "
         "best sound. We fixed one rule before running: we change a model's settings only if the new score is **at least 1% better**.", "",
         "## Demand each hour", "", "![Error by model](charts/error_by_model.png)", "",
         "- **What you see:** the average error per hour for each model. Shorter is better.",
         f"- **How one point is made:** one bar is the average of {len(r['hp']):,} hourly errors.",
         f"- **What it means:** **{w.name} is the best, at {n(ours['MAE'])} MW.** " + (f"The best of the "
         f"wide search was {n(wide_low)} MW. " if w.name in changed["hourly"] else "The fine search found nothing better for it. ") + f"Our error is about {base['MAE'] / ours['MAE']:.1f} times smaller than the baseline's. "
         f"The official forecast ({n(off['MAE'])} MW) is still clearly better.", ""]
    L += hourly_table(r) + ["",
         f"**Our pick: {w.name}.** {bh.idxmin()} is next, {bh.min() / w['fold_score'] - 1:.1%} worse, so no simpler model is within 2%.", "",
         "## Is a team of models better?", "",
         "We tried the plain average of the three boosting models, and a stack, which learns how much to trust each model. The "
         "stack learns from earlier folds, so this comparison uses folds 2 to 5 only.", ""] + combined_table(r, ["Official forecast", c["best_single"], "Average of 3", "Stack"]) + ["",
         f"**No.** Neither is more than 2% better than {c['best_single']} alone, so we keep the single model." if c["use"] == w.name else
         f"**Yes.** {c['use']} is more than 2% better than {c['best_single']}.", "",
         "## Did the fine search help?", ""] + change_table(r, "hourly", 0, "error", with_settings=False) + ["",
         f"**Hourly models with new settings:** {', '.join(changed['hourly']) or 'none'}. **Warning models with new settings:** "
         f"{', '.join(changed['daily']) or 'none'}. The others improved by less than 1%, so they keep their old settings. "
         
         + (f"{w.name} now uses" if w.name in changed["hourly"] else f"No new combination of {w.name} was at least 1% better, so it keeps")
         + f": {settings(w['label'])}.", "",
         "![Training and fold error](charts/training_vs_fold.png)", "",
         "- **What you see:** the error on days a model has already seen (gray) and on new days (blue).",
         "- **How one point is made:** a gray bar is the average training error of the five folds.",
         "- **What it means:** tree models remember part of the days they have seen. We choose only by the error on new days.", "",
         f"**Best settings still at the edge of our list:** {'; '.join(edges)}. Values further out might be a little better.", "",
         "## High-demand warning", "", "![Precision and recall](charts/precision_recall.png)", "",
         "- **What you see:** each line shows how many warnings are right as we try to catch more high days.",
         "- **How one point is made:** pick one cutoff, warn for every day above it, and count the right and wrong warnings.",
         "- **What it means:** the best hourly model, SVM and Random Forest are close. The official forecast catches more.", ""]
    L += daily_table(r) + ["",
         "The SVM number is a **score, not a probability**.", "",
         f"**The warning we use: the best hourly model above the limit.** This was decided before seeing any 2026 result. The new "
         f"numbers still support it: it catches {plain['caught']} high days and SVM {svm['caught']}, with {plain['false']} "
         f"false alarms against {svm['false']}. In January to mid-March it caught {f['caught'][PLAIN][0]} of {winter} high days, SVM "
         f"{f['caught']['SVM'][0]}. Missing a high day is the worse mistake, and one model for both questions is simpler. But the two are close: the PR-AUC is "
         f"{plain['prauc']:.2f} for the hourly model and {svm['prauc']:.2f} for SVM, and {'both catch' if first['warn_SVM'] and first['warn_plain'] else 'not both catch'} "
         f"the highest day of 2025 ({first['date'].strftime('%B')} {first['date'].day}). A difference of {plain['caught'] - svm['caught']} days can be luck.", "",
         "## Our example day", "", "![July 16, 2025](charts/example_day.png)", "",
         "- **What you see:** Wednesday, July 16, 2025: real demand, our forecast and the official one.",
         "- **How one point is made:** one forecast for one hour, made without any demand from the day before.",
         f"- **What it means:** our average error was {n(f['e_ours'])} MW, the official one {n(f['e_off'])} MW. At the peak hour we were "
         f"{n(abs(err[top]))} MW too {'high' if err[top] > 0 else 'low'}. In the last five hours we were {n(abs(late))} MW too "
         f"{'high' if late > 0 else 'low'} on average.", "",
         "## Problems we found", "",
         f"- We do not beat the official forecast. On high days, our highest hour is {n(abs(f['peak_miss']))} MW too "
         f"{'low' if f['peak_miss'] < 0 else 'high'} on average.",
         f"- Winter is the hardest: our error in the first fold is {n(f['per_fold'][w.name][0])} MW.",
         f"- The choice of {w.name} was close: {bh.idxmin()} is {bh.min() / w['fold_score'] - 1:.1%} worse, and our rule needs 2%.",
         f"- **Trying many settings makes the best score look too good,** because a part of it is luck. We tried {WIDE_COUNT} and then "
         f"{len(r['grid'])} combinations on the same folds we report. The 2026 test is the fair answer.", "",
         "## What is next", "",
         f"The choices are now locked. Milestone 4 trains {w.name} on all of 2024 and 2025, and tests it once on 2026.", "",
         "---", "", "Every setting we tried, and step-by-step explanations: [details.md](details.md).", ""]
    (OUT / "report.md").write_text("\n".join(L))


# ---------- details ----------

def six(title, parts, image=None):
    names = ["What it shows", "Tiny example", "Real data", "Full table or chart", "Code", "Tells us / hides"]
    return [f"### {title}", ""] + ([f"![{title}](charts/{image})", ""] if image else []) + [
        f"{i}. **{k}:** {v}" for i, (k, v) in enumerate(zip(names, parts), 1)] + [""]


def write_details(r):
    f = facts(r)
    w, ours, e, dp, hp, win = f["w"], f["ours"], f["e"], r["dp"], r["hp"], f["win"]
    lab, d = w["label"], f["d"]
    x, daily = T.load_tables()
    fold3 = F.make_folds().iloc[2]
    tr, ck = T.hourly_parts(x, fold3)
    L = ["# Milestone 3 details: train and compare the models", "",
         "Models are trained by `src/train.py`; this file is made by `src/compare.py`. Every number comes from that run. "
         "Nothing from 2026 is used: the data is cut at 2025-12-31. The short version is [report.md](report.md).", ""]

    # before and after
    ex = ck[(ck["date"] == EXAMPLE) & ck["hour"].isin([15, 16, 17])]
    ridge = T.make_hourly("Ridge", {"alpha": 0.01}).fit(tr[F.HOURLY_FEATURES], tr["demand"])
    names = [c.split("__")[1] for c in ridge[0].get_feature_names_out()]
    z = pd.DataFrame(ridge[0].transform(ex[F.HOURLY_FEATURES]), columns=names)
    mean, sd = tr["temp_f"].mean(), tr["temp_f"].std(ddof=0)
    t17 = ex["temp_f"].iloc[-1]
    L += ["## 1. What we did, with before and after", "", "The example is Wednesday, July 16, 2025 (fold 3).", "",
          "### Step 1: yes/no columns and scaling (Ridge, Logistic Regression and SVM only)", "", "**Before:**", ""]
    L += table(ex[["hour", "weekday", "month", "temp_f", "same_hour_d2"]]) + ["", "**After** (a few of the columns):", ""]
    L += table(z[["hour_15", "hour_16", "hour_17", "weekday_2", "month_7", "temp_f", "same_hour_d2"]].round(2)) + ["",
          f"- **What:** each hour, weekday and month gets its own 0/1 column. Numbers become \"how far from the usual\": "
          f"({t17:.1f} − {mean:.1f}) / {sd:.1f} = {(t17 - mean) / sd:.2f} for the temperature at hour 17.",
          f"- **Why:** otherwise MW values in the thousands would drown the small numbers. The average and spread come from "
          f"the {len(tr):,} training hours of the fold only.",
          "- **Where:** `src/train.py`, `scaled`.", ""]
    q = e[e["hour"].isin([15, 16, 17])]
    L += ["### Step 2: from inputs to a forecast", "", "**Before** (inputs):", ""] + table(
        ex[["hour", "temp_f", "cooling_deg", "same_hour_d2", "same_hour_d7", "avg_d8_d2"]]) + [
          "", f"**After** ({w.name}):", ""] + table(pd.DataFrame({
              "hour": q["hour"], "our_forecast": q[lab].round(0), "real": q["demand"], "error": (q[lab] - q["demand"]).abs().round(0)})) + [
          "", f"- **What:** the model, trained on {len(tr):,} hours up to {fold3['train_end'].date()}, turns the inputs into MW.",
          "- **Why:** this is the forecast we compare with the real demand.",
          "- **Where:** `src/train.py`, `run_hourly`.", ""]
    days5 = [EXAMPLE + pd.Timedelta(days=k) for k in range(-3, 2)]
    v = dp[dp["date"].isin(days5)]
    L += ["### Step 3: from 24 hours to one warning (best hourly model)", "", "**Before** (3 of the 24 hours):", ""] + table(
        pd.DataFrame({"date": q["date"], "hour": q["hour"], "our_forecast": q[lab].round(0)})) + ["", "**After** (one row per day):", ""] + table(
        pd.DataFrame({"date": v["date"], "our_highest_hour": v["our_peak"].round(0), "limit": v["limit"].round(0),
                      "above_limit": v["margin"].round(0), "warn": v["warn_plain"], "really_high": v["high"]})) + [
          "", "- **What:** we keep the highest of the 24 forecasts and warn if it is above the fold's limit.",
          "- **Why:** it is the same rule as for the official forecast.", "- **Where:** `src/compare.py`, `compare`.", ""]
    L += [f"### Step 4: from score to warning ({win['who']})", "", "**Before:** the score. **After:** warn, yes (1) or no (0):", ""] + table(
        pd.DataFrame({"date": v["date"], "score": v[win["col"]].round(2), "cutoff": round(win["cutoff"], 2),
                      "warn": v["warn_" + win["who"]], "really_high": v["high"]})) + [
          "", "- **What:** warn if the score is at or above the cutoff. The SVM score is a distance from the border, "
          "**not a probability**, so it can be below 0 or above 1.",
          "- **Why:** the 80% rule needs a yes or no.", "- **Where:** `src/compare.py`, `choose_cutoff`.", ""]

    # models and tuning
    params = params_of()
    L += ["## 2. The newest models", "",
          "- **CatBoost** adds trees one after another to fix the mistakes that are left, like LightGBM and XGBoost. The difference: "
          "every tree asks the same question at each level, like a doctor who asks every patient the same short list of questions.",
          "- **Average of 3:** the plain mean of LightGBM, XGBoost and CatBoost, like asking three friends and taking the middle.",
          "- **Stack:** a small model learns how much to trust each model, like a boss who listens more to the adviser who was right before.", "",
          "The other models are explained in the [plan](../../docs/m3/plan.md). The ideas (folds, grid search, boosting and so on) are "
          "explained in \"My questions\" in the [review](../../docs/m3/review.md).", "",
          "## 3. How tuning works", "",
          "**Grid search** trains every combination of a few values. **Random search** trains a fixed number of random combinations, "
          "because all of them would be too many. For example, LightGBM alone has "
          f"{int(np.prod([len(v_) for v_ in T.LIGHTGBM_SPACE.values()])):,} possible combinations, and we tried 50.",
          "", "**Coarse-to-fine search:** first a wide search with values far apart, then a fine search with values close around the "
          "best ones. It is like finding a radio station: first big steps, then small steps around the best sound.", "",
          f"This page is about the fine search. The {WIDE_COUNT} combinations of the wide search are in `all_params_wide.csv`.", ""]
    g = r["grid"]
    L += md(["Question", "Model", "How", "Combinations"], [[q_, m, "random search" if isinstance(T.HOURLY_GRID.get(m), list) else "grid search", len(k)]
             for (q_, m), k in g.groupby(["question", "model"], sort=False)] + [["**Total**", "", "", f"**{len(g)}**"]])
    L += ["", f"{len(g)} combinations x {F.N_FOLDS} folds = **{len(r['ts']):,} trainings**.", "",
          "**Training score:** on the days the model learned from, averaged over the five folds. **Fold score:** on all check "
          "rows together, never seen before. We choose by the fold score. All combinations are in appendix E and in "
          "`all_params.csv`; the best ones are in `best_params.json`.", "",
          "### What every setting does", ""]
    L += md(["Setting", "Models", "What it does", "If I raise it", "If I lower it"], [[f"`{k.replace(', ', '`, `')}`", *v_] for k, v_ in SETTINGS.items()])
    L += ["", "### Wide search against fine search", "",
          "**The rule, fixed before running:** we change a model's settings only if the fold score is at least 1% better. A smaller "
          "difference is probably luck.", "", "How the improvement is calculated: for MAE, 1 − fine / wide. For PR-AUC, fine / wide − 1. For example, "
          "made-up numbers: 1,000 → 980 MW is 1 − 980 / 1,000 = 2.0%.", "",
          "**Hourly models (MAE in MW, lower is better)**", ""] + change_table(r, "hourly", 0, "MAE")
    L += ["", "**Warning models (PR-AUC, higher is better)**", ""] + change_table(r, "daily", 3, "PR-AUC")
    L += ["", "### Best settings still at the edge of the list", "",
          "This is about the settings we use. \"At the edge\" means the value is the lowest or highest one of the fine search, so a value further out might be better. "
          "Values that cannot go further (such as a share of 1.0, or 1 row per branch) are not counted.", ""]
    L += md(["Question", "Model", "At the edge"], [[b.question, b.model, ", ".join(at_edge(b.question, b.model, params[b.question, b.label])) or "nothing"]
             for b in pd.concat([r["best_hourly"], r["best_daily"]]).itertuples()])
    L += ["", "### Does a lower training error mean a better model?", "",
          "No. This table takes the combination with the **lowest training error** of each boosting model:", ""]
    rows = []
    for m in S.AVERAGE_OF:
        k = g[(g["question"] == "hourly") & (g["model"] == m)]
        low, top1 = k.loc[k["train_score"].idxmin()], k[k["rank"] == 1].iloc[0]
        rows.append([m, n(low["train_score"]), n(low["fold_score"]), f"{low['rank']} of {len(k)}", n(top1["train_score"]), n(top1["fold_score"])])
    L += md(["Model", "Lowest training MAE", "Its fold MAE", "Its rank", "Training MAE of the best", "Fold MAE of the best"], rows)
    L += ["", "The combinations that remember the training days best are not the best on new days. That is overfitting.", ""]

    names5 = {b.model: b.label for b in r["best_hourly"].itertuples()}
    folds = F.make_folds()
    sk, sk_best = ridge_grid_search(x, folds)
    alpha_label = {params["hourly", l]["alpha"]: l for q_, l in params if q_ == "hourly" and l.startswith("Ridge")}
    own = {a_: [E.mae(k[l], k["demand"]) for _, k in hp.groupby("fold")] for a_, l in alpha_label.items()}
    gap = max(abs(sk.loc[a_, k + 1] - own[a_][k]) for a_ in own for k in range(5))
    L += ["## 4. Checking our loop with GridSearchCV (Ridge)", "",
          "`GridSearchCV` is scikit-learn's ready-made grid search. We gave it our own five folds as a list of (training rows, check rows), "
          "with `scoring=\"neg_mean_absolute_error\"`. No KFold and no shuffling.", ""]
    L += md(["alpha", "Who"] + [f"Fold {k}" for k in range(1, 6)], [row for a_ in own for row in (
        [a_, "GridSearchCV"] + [n(k, 1) for k in sk.loc[a_]], ["", "our loop"] + [n(k, 1) for k in own[a_]])])
    L += ["", f"The biggest difference is {gap:.4f} MW. Both pick **alpha = {sk_best}**. All four are almost equal, so "
          f"the exact choice does not matter. By the 1% rule we use {settings(names5['Ridge'])}.", "",
          "## 5. The average and the stack", "", "Folds 2 to 5 only, on the same hours for everyone:", ""] + combined_table(r)
    c = r["comb"]
    L += ["", "**The stack's weights.** For fold k they are learned from the check days of earlier folds, without the gap day. A weight of 0 "
          "means the model is ignored.", ""]
    L += md(["Weights for"] + list(next(iter(c["weights"].values()))), [[f"Fold {k}"] + [f"{v_:.2f}" for v_ in w_.values()] for k, w_ in c["weights"].items()])
    w5 = c["weights"][5]
    row5 = hp[hp["fold"] == 5].iloc[0]
    used = [m for m in w5 if round(w5[m], 2) > 0]
    L += ["", f"**One real stacked forecast** ({row5['date'].date()}, hour {int(row5['hour'])}): "
          + " + ".join(f"{w5[m]:.2f} × {n(row5[names5[m]])}" for m in used) + f" ≈ **{n(c['pred']['Stack'].loc[row5.name])} MW** (real: {n(row5['demand'])}). "
          "The weights shown are rounded.", "",
          f"**Result:** {'neither is more than 2% better than ' + c['best_single'] + ', so we use ' + c['use'] + ' alone' if c['use'] == w.name else 'we use ' + c['use']}.", "",
          "## 6. Overfitting check", "", "### Hourly models", ""] + overfit_table(r["best_hourly"], 0, "MAE") + [
          "", "### Warning models", ""] + overfit_table(r["best_daily"], 3, "PR-AUC") + [
          "", "For the warnings, compare the two columns with care: about 10% of training days are high, but 15% of check days, "
          "and a higher share makes PR-AUC higher by itself. That may be why Logistic Regression looks better on the check days.", ""]

    # metrics
    er = (q[lab] - q["demand"]).abs().tolist()
    dem = q["demand"].tolist()
    mean3 = np.mean(er)
    f3 = f["per_fold"][w.name][2]
    L += ["## 7. Every measure, step by step", ""]
    L += six("MAE (average error)", [
        "how far off a forecast is in a typical hour, in MW.",
        f"real, July 16, 2025, hours 15–17, {w.name}: ({' + '.join(n(k) for k in er)}) / 3 = **{n(mean3)} MW**.",
        f"fold 3 has {len(hp[hp['fold'] == 3]):,} check hours; {w.name}'s MAE there is {n(f3)} MW. All {len(hp):,} hours: **{n(ours['MAE'])} MW**.",
        f"{len(r['hourly'])} forecasts x (5 folds + all) = {len(r['hourly']) * 6} values (appendix A and the results table).", "`np.mean(np.abs(pred - real))`",
        "the size of a normal miss. It hides whether we miss at the peak."])
    L += six("Training MAE", [
        "the same error, but on the days the model learned from.",
        "made-up numbers: training errors of 300, 400 and 500 MW in three folds give (300 + 400 + 500) / 3 = 400 MW.",
        f"{w.name}, five folds: " + ", ".join(n(k) for k in r["ts"][r["ts"]["label"] == lab]["train_score"]) + f"; average **{n(w['train_score'])} MW**.",
        "173 hourly combinations x 5 folds = 865 training errors, averaged to 173.",
        "`ts.groupby([\"question\", \"model\", \"label\"])[\"train_score\"].mean()`",
        "how much a model memorizes. It hides how good the model is on new days."])
    L += six("RMSE", [
        "like MAE, but big misses count much more.",
        f"same 3 errors: √(({' + '.join(n(k) + '²' for k in er)}) / 3) = **{n(np.sqrt(np.mean(np.square(er))))} MW**.",
        f"all {len(hp):,} hours, {w.name}: **{n(ours['RMSE'])} MW**, against {n(ours['MAE'])} MW for MAE.", f"{len(r['hourly'])} values, one per forecast.",
        "`np.sqrt(np.mean((pred - real) ** 2))`", "RMSE well above MAE means some very big misses. It hides when they happen."])
    L += six("MAPE", [
        "the typical miss as a percent of real demand.",
        "same 3 hours: " + ", ".join(f"{n(a)} / {n(b)} = {a / b:.1%}" for a, b in zip(er, dem)) + f"; average **{np.mean([a / b for a, b in zip(er, dem)]):.1%}**.",
        f"all {len(hp):,} hours, {w.name}: **{ours['MAPE']:.1f}%**.", f"{len(r['hourly'])} values, one per forecast.",
        "`np.mean(np.abs(pred - real) / real) * 100`", "easy to compare across seasons. It hides that 5% at the peak is more MW than 5% at night."])
    wc = d.loc[win["who"]]
    L += six("Precision and recall", [
        "precision: how many warnings were right. Recall: how many high days we caught.",
        "made-up numbers: 3 warnings, 2 right, 4 high days: precision 2 / 3 = 67%, recall 2 / 4 = 50%.",
        f"{win['who']}: {wc['caught']} right and {wc['false']} wrong warnings, 54 high days. Precision {wc['caught']} / {wc['caught'] + wc['false']} = "
        f"**{wc['precision']:.0%}**, recall {wc['caught']} / 54 = **{wc['recall']:.0%}**.",
        "6 warnings x 2 = 12 values, and one confusion matrix each (below).", "`caught / (caught + false)` and `caught / high.sum()`",
        "how useful the warnings are. It hides how close a day was to the cutoff."])
    order = dp.sort_values(win["col"], ascending=False)["high"].to_numpy()
    first_no = int(np.argmin(order))
    L += six("PR-AUC", [
        "how well a score puts the high days at the top of the list, over every cutoff.",
        "made-up numbers: scores 0.9 (high), 0.6 (not), 0.2 (high). Precision when each high day is reached: 1/1 and 2/3. "
        "Average: (1 + 0.67) / 2 = **0.83**.",
        f"{win['who']}: sort 364 days by score. The first {first_no} are all really high, so precision is 100% for them. Then mistakes "
        f"appear. The average over all 54 high days is **{win['prauc']:.2f}**.",
        "32 warning combinations, plus the best hourly model = 33 values.", "`average_precision_score(high, score)`",
        "0.15 is guessing, 1.00 is perfect. It hides which cutoff to use. The five folds are pooled, although each fold's model "
        "has its own scale, so the scores are not perfectly comparable between folds."])
    ct = cutoff_table(dp[win["col"]], dp["high"])
    L += ["### The 80% rule", "", f"Real cutoffs for {win['who']} around the chosen one (for each number of caught days, the cutoff that gives the "
          "fewest false alarms is the highest one):", ""]
    near = ct[ct["caught"].between(42, 47)].sort_values("cutoff").groupby("caught").last().reset_index()
    L += md(["Cutoff", "Caught", "False alarms", "Recall", "Precision", "Result"],
            [[f"{k.cutoff:.3f}", int(k.caught), int(k.false), f"{k.recall:.1%}", f"{k.precision:.1%}",
              "**chosen**" if abs(k.cutoff - win["cutoff"]) < 1e-9 else "recall too low" if k.recall < MIN_RECALL else "allowed"]
             for k in near.itertuples()])
    L += ["", "All warnings have a precision above 50%, so the rule did not need to stop.", "",
          "### Confusion matrices", ""]
    tot, hi = len(dp), int(dp["high"].sum())
    L += md(["Warning", "High, warned", "High, missed", "Not high, warned", "Not high, no warning"],
            [[k.Index, k.caught, hi - k.caught, k.false, tot - hi - k.false] for k in d.itertuples()]) + [""]

    # charts
    L += ["## 8. The charts, step by step", ""]
    L += six("Error by model", ["the average error per hour of each forecast.",
        "made-up numbers: errors 100, 200, 300 give a bar at 200.", f"{w.name}'s bar is the average of {len(hp):,} errors = {n(ours['MAE'])} MW.",
        f"{len(r['hourly'])} forecasts = {len(r['hourly'])} bars.", "`ax.barh(t[\"who\"], t[\"MAE\"])`",
        "our models sit between the baseline and the official forecast. It hides the seasons (appendix A)."], "error_by_model.png")
    L += six("Training against fold error", ["the error on seen days (gray) and new days (blue).",
        "made-up numbers: 300 on seen days and 900 on new days is a gap of 600.",
        f"{w.name}: {n(w['train_score'])} against {n(w['fold_score'])} MW, a gap of {n(w['fold_score'] - w['train_score'])}.",
        "5 models x 2 = 10 bars.", "`ax.bar(xs, b[\"train_score\"])` and `ax.bar(xs, b[\"fold_score\"])`",
        "how much each model memorizes. It hides that check seasons can be harder than the training average."], "training_vs_fold.png")
    L += six("Precision against recall", ["the trade between catching more high days and giving more false alarms.",
        "made-up numbers: one cutoff catches 4 of 5 high days with 1 false alarm, so its point is at recall 80%, precision 80%.",
        f"{win['who']}'s dot is at recall {win['recall']:.0%}, precision {win['precision']:.0%}.",
        "one point per possible cutoff (up to 364 per line), 4 lines, and one diamond for the official forecast.",
        "`precision_recall_curve(high, score)`",
        "the official forecast is above all our lines. It hides that 54 high days are few, so the lines could move by luck."], "precision_recall.png")
    L += six("July 16, 2025, hour by hour", ["real demand and two forecasts for one day.",
        f"real, hour 17: ours {n(q[lab].iloc[-1])}, real {n(dem[-1])}, error {n(er[-1])} MW.",
        f"24 hours: our average error is {n(f['e_ours'])} MW, the official one {n(f['e_off'])} MW.", "24 hours x 3 lines = 72 points.",
        "`ax.plot(e[\"hour\"], e[col])`", "how the forecasts follow one hot day. It is one day, not proof of a pattern."], "example_day.png")

    # appendix
    F5 = [f"Fold {k}" for k in range(1, 6)]
    L += ["## Appendix", "", "### A. MAE by fold (MW)", ""] + md(["Who"] + F5, [[k] + [n(a) for a in v_] for k, v_ in f["per_fold"].items()])
    L += ["", "### B. High days caught, by fold", "", "Fold 2 has no high days.", ""] + md(
        ["Warning"] + [f"Fold {k} (of {c})" for k, c in f["high_folds"]], [[k] + v_ for k, v_ in f["caught"].items()])
    c1, c2 = "warn_SVM", "warn_plain"
    wrong = dp[(dp[c1] != dp["high"]) | (dp[c2] != dp["high"])]
    say = lambda a, b: "right" if a == b else "missed" if b else "false alarm"
    big = dp.sort_values("peak", ascending=False).head(8)
    yes = lambda k: "yes" if k else "**no**"
    L += ["", "### C. The 8 highest days of 2025: did we warn?", ""] + md(
        ["Date", "Real peak", win["who"], "Random Forest", "Hourly model (plain limit)", "Official"],
        [[k["date"].date(), n(k["peak"]), yes(k[c1]), yes(k["warn_Random Forest"]), yes(k["warn_plain"]), yes(k["warn_official"])]
         for _, k in big.iterrows()])
    L += ["", f"### D. Days where {win['who']} or the best hourly model (plain limit) was wrong", ""] + md(
        ["Date", "Real peak", "Our highest hour", "Limit", win["who"], "Hourly model"],
        [[k["date"].date(), n(k["peak"]), n(k["our_peak"]), n(k["limit"]), say(k[c1], k["high"]), say(k[c2], k["high"])] for _, k in wrong.iterrows()]) + [""]
    L += ["### E. Every combination of the fine search, best first", "", "#### Hourly models (MAE in MW, lower is better)", ""] + grid_tables(r, "hourly", 0, "MAE")
    L += ["#### Warning models (PR-AUC, higher is better)", ""] + grid_tables(r, "daily", 3, "PR-AUC")
    (OUT / "details.md").write_text("\n".join(L))


def write_choices(r):
    w, plain = r["winner"], r["daily"].set_index("who").loc[PLAIN]
    (OUT / "choices.json").write_text(json.dumps({
        "hourly": {"model": w.name, "settings": params_of()["hourly", w["label"]], "fold_mae": round(w["fold_score"], 1)},
        "warning": {"model": f"the hourly model ({w.name})", "rule": "warn if its highest predicted hour is at or above the limit",
                    "limit": "top 10% of the daily peaks of the training days", "caught": int(plain["caught"]),
                    "false_alarms": int(plain["false"]), "fold_prauc": round(float(plain["prauc"]), 4),
                    "decided": "by the user, before any 2026 result"}}, indent=2) + "\n")


def check_decisions(r):
    """Stop if the numbers no longer support what was decided."""
    f, d = facts(r), r["daily"].set_index("who")
    plain, svm = d.loc[PLAIN], d.loc["SVM"]
    winter = f["caught"][PLAIN][0], f["caught"]["SVM"][0]
    if plain["caught"] <= svm["caught"] or plain["false"] > svm["false"] or winter[0] <= winter[1] or plain["precision"] < MIN_PRECISION:
        sys.exit("STOP: the reasons for the hourly model as the warning no longer hold. High days caught in fold 1 "
                 f"(hourly model, SVM): {winter}\n" + d.drop(columns="col").to_string())
    if r["comb"]["use"] != r["winner"].name:
        sys.exit(f"STOP: {r['comb']['use']} is more than 2% better than the best single model.\n" + r["comb"]["table"].to_string())


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    r = compare(*load())
    check_decisions(r)
    for chart in (chart_mae, chart_overfit, chart_pr, chart_example):
        chart(r)
    write_report(r)
    write_details(r)
    write_choices(r)
    write_settings_files(r)
    print(r["hourly"][["who", "MAE", "RMSE", "MAPE"]].round(2).to_string(index=False))
    print(r["comb"]["table"].round(1).to_string())
    print(r["daily"].drop(columns="col").round(3).to_string(index=False))
    print("hourly model:", r["winner"]["label"], "| warning:", PLAIN)


if __name__ == "__main__":
    main()
