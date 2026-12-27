"""Milestone 3 tests: fair training, fair scoring, and the 80% rule."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import compare as C  # noqa: E402
import features as F  # noqa: E402
import stack as S  # noqa: E402
import train as T  # noqa: E402
import try_params as P  # noqa: E402

needs_data = pytest.mark.skipif(not (F.PROCESSED / "m3_daily_predictions.csv").exists(),
                                reason="run src/train.py first")
# one small setting per model, so the tests are quick
plt_close = C.plt.close
SMALL_HOURLY = {"Ridge": {"alpha": [1]}, "Random Forest": {"min_samples_leaf": [20], "max_features": [0.5]},
                "LightGBM": {"num_leaves": [15], "n_estimators": [200]},
                "XGBoost": {"max_depth": [4], "n_estimators": [200]},
                "CatBoost": {"depth": [4], "iterations": [200], "rsm": [0.8]}}
SMALL_DAILY = {"Logistic Regression": {"C": [1]}, "Random Forest": {"min_samples_leaf": [5]}, "SVM": {"C": [1]}}


@pytest.fixture(scope="module")
def tables():
    return T.load_tables()


@pytest.fixture(scope="module")
def fold1():
    return F.make_folds().iloc[:1]


def test_grid_has_205_combinations_and_1025_trainings():
    hourly, daily = ([(n, tuple(p.items())) for n, p, _ in T.combos(g)] for g in (T.HOURLY_GRID, T.DAILY_GRID))
    assert len(set(hourly)) == len(hourly) == 173 and len(set(daily)) == len(daily) == 32
    assert (len(hourly) + len(daily)) * F.N_FOLDS == 1025


def test_wide_search_best_settings_are_in_the_new_list():
    for q, grid in (("hourly", T.HOURLY_GRID), ("daily", T.DAILY_GRID)):
        for m in grid:
            assert (q, C.wide_label(q, m)) in C.params_of()      # raises StopIteration if it is missing


def test_one_percent_rule():
    label = C.wide_label("hourly", "Ridge")
    other = next(lab for q, lab in C.params_of() if lab.startswith("Ridge") and lab != label)
    for new, changed in ((991, False), (990, True), (1100, False)):
        g = pd.DataFrame({"question": "hourly", "model": "Ridge", "label": [label, other], "train_score": 1.0,
                          "fold_score": [1000, new], "rank": [2, 1] if new < 1000 else [1, 2]})
        row = C.wide_or_fine(g).iloc[0]
        assert row["changed"] == changed and row["use"] == (other if changed else label)
    assert C.gain("daily", 0.80, 0.84) == pytest.approx(0.05)     # PR-AUC: higher is better


def test_progress_prints_one_line_per_training(capsys):
    p = T.Progress(5)
    assert p.total == 1025
    p.step("hourly", "Ridge", 1)
    line = capsys.readouterr().out
    assert line.startswith("1/1025 (0%) | Ridge (hourly) | fold 1 |") and "min left" in line


@needs_data
def test_wide_search_best_gives_the_same_score_again():
    r = C.compare(*C.load())
    for c in r["change"].itertuples():
        d = 1 if c.question == "hourly" else 4
        old = C.WIDE[c.question][c.model]
        assert round(c.wide_fold, d) == old["fold_score"] and round(c.wide_train, d) == old["training_score"]


@needs_data
def test_no_2026_data(tables):
    x, d = tables
    hp, dp, _ = C.load()
    for t in (x, d, hp, dp):
        assert t["date"].max() <= pd.Timestamp("2025-12-31")


@needs_data
def test_training_rows_end_before_the_gap_day(tables):
    x, d = tables
    for _, f in F.make_folds().iterrows():
        for tr, ck in (T.hourly_parts(x, f), T.daily_parts(d, f)):
            assert tr["date"].max() < f["gap_day"] < ck["date"].min()


@needs_data
def test_scaling_uses_training_rows_only(tables, fold1):
    tr, _ = T.daily_parts(tables[1], fold1.iloc[0])
    m = T.make_daily("SVM", {"C": 1}).fit(tr[F.DAILY_FEATURES], tr["high"])
    scaler = m[0].named_transformers_["num"]
    nums = m[0].transformers_[1][2]
    assert np.allclose(scaler.mean_, tr[nums].astype(float).mean())


@needs_data
def test_same_rows_for_everyone():
    hp, dp, ts = C.load()
    assert len(hp) == 8735 and len(dp) == 364 and dp["high"].sum() == 54
    assert hp.notna().all().all() and dp.notna().all().all()
    assert not hp["utc_end"].duplicated().any() and not dp["date"].duplicated().any()
    assert len(ts) == 1025


@needs_data
def test_check_demand_does_not_change_predictions(tables, fold1):
    """Replace the real demand of the check days by an absurd number. The predictions must not move.
    (The past-demand inputs stay as they are; the poison tests of milestone 2 cover those.)"""
    x, d = tables
    f = fold1.iloc[0]
    x2, d2 = x.copy(), d.copy()
    x2.loc[x2["date"] >= f["gap_day"], "demand"] = 999_999.0
    d2.loc[d2["date"] >= f["gap_day"], "peak"] = 999_999.0
    for run, a, b, grid in ((T.run_hourly, x, x2, SMALL_HOURLY), (T.run_daily, d, d2, SMALL_DAILY)):
        pa, pb = run(a, fold1, grid)[0], run(b, fold1, grid)[0]
        labels = [lab for _, _, lab in T.combos(grid)]
        assert np.allclose(pa[labels], pb[labels], atol=0.01)


@needs_data
def test_same_result_twice(tables, fold1):
    for run, t, grid in ((T.run_hourly, tables[0], SMALL_HOURLY), (T.run_daily, tables[1], SMALL_DAILY)):
        pd.testing.assert_frame_equal(run(t, fold1, grid)[0], run(t, fold1, grid)[0])


def test_80_percent_rule_on_the_plan_example():
    """The example in the plan: 5 high days, cutoffs 0.7 / 0.5 / 0.3."""
    score = [0.7] * 3 + [0.5] * 2 + [0.3] * 5
    high = [1, 1, 1] + [1, 0] + [1, 0, 0, 0, 0]
    c = C.choose_cutoff(score, high)
    assert (c["cutoff"], c["caught"], c["false"], c["recall"], c["precision"]) == (0.5, 4, 1, 0.8, 0.8)


def test_80_percent_rule_needs_44_of_54():
    score = np.r_[np.linspace(1, 0.5, 54), np.full(10, 0.1)]
    high = np.r_[np.ones(54), np.zeros(10)].astype(int)
    t = C.cutoff_table(score, high)
    assert t[t["recall"] >= 0.8]["caught"].min() == 44


def test_two_percent_rule_takes_the_simplest():
    def best(*scores):
        return pd.DataFrame({"model": list(T.HOURLY_GRID), "fold_score": scores})
    assert C.pick_hourly(best(1500, 1015, 1010, 1000, 1005)) == "Random Forest"
    assert C.pick_hourly(best(1500, 1100, 1010, 1000, 1005)) == "LightGBM"
    assert C.pick_hourly(best(1500, 1100, 1050, 1010, 1000)) == "XGBoost"
    assert C.pick_hourly(best(1500, 1100, 1050, 1040, 1000)) == "CatBoost"


# ---------- GridSearchCV ----------

@needs_data
def test_gridsearchcv_matches_our_own_loop(tables):
    x, _ = tables
    folds = F.make_folds()
    sk, sk_best = C.ridge_grid_search(x, folds)
    preds, _ = T.run_hourly(x, folds, {"Ridge": T.HOURLY_GRID["Ridge"]})
    labels = {p["alpha"]: label for _, p, label in T.combos({"Ridge": T.HOURLY_GRID["Ridge"]})}
    for alpha, label in labels.items():
        ours = [(g[label] - g["demand"]).abs().mean() for _, g in preds.groupby("fold")]
        assert np.allclose(sk.loc[alpha], ours, atol=0.01)
    pooled = {a: (preds[lab] - preds["demand"]).abs().mean() for a, lab in labels.items()}
    assert sk_best == min(pooled, key=pooled.get)


# ---------- stacking ----------

@needs_data
def test_stack_weights_never_use_the_fold_its_gap_day_or_later():
    """Everything from the gap day of fold k onward becomes absurd. The weights of fold k must not move."""
    r = C.compare(*C.load())
    hp, best = r["hp"], dict(zip(r["best_hourly"]["model"], r["best_hourly"]["label"]))
    _, real = S.stack(hp, best)
    cols = ["demand"] + list(best.values())
    folds = F.make_folds().set_index("fold")
    assert sorted(real) == [2, 3, 4, 5]
    for k in real:
        def poisoned(first_day):
            bad = hp.copy()
            rows = bad["date"] >= first_day
            bad.loc[rows, cols] = np.random.default_rng(0).uniform(0, 999_999, (rows.sum(), len(cols)))
            return S.stack(bad, best)[1][k]
        gap = folds.loc[k, "gap_day"]
        assert poisoned(gap) == real[k]
        assert poisoned(gap - pd.Timedelta(days=1)) != real[k]   # one day earlier is used, so the test can fail


# ---------- try_params ----------

needs_best = pytest.mark.skipif(not P.BEST.exists(), reason="run src/compare.py first")


@needs_best
@pytest.mark.parametrize("model", ["Ridge", "LightGBM"])
def test_try_params_gives_the_best_score_and_changes_nothing_else(model, tmp_path, monkeypatch):
    best = json.loads(P.BEST.read_text())["hourly"]
    mine, tries = tmp_path / "my_params.json", tmp_path / "my_tries.csv"
    mine.write_text(json.dumps({m: b["settings"] for m, b in best.items()}))
    tries.write_text(",".join(P.HEADER) + "\nold try\n")
    monkeypatch.setattr(P, "MY_PARAMS", mine)
    monkeypatch.setattr(P, "TRIES", tries)
    monkeypatch.setattr(P, "show", lambda *a: None)
    seen, real = [], T.run_hourly
    monkeypatch.setattr(T, "run_hourly", lambda x, *a: seen.append(x["date"].max()) or real(x, *a))
    files = [P.BEST, P.BEST.parent / "choices.json"]
    before = [f.read_bytes() for f in files]
    P.main([model])
    assert max(seen) <= pd.Timestamp("2025-12-31")
    assert [f.read_bytes() for f in files] == before
    lines = tries.read_text().splitlines()
    assert lines[1] == "old try" and len(lines) == 3
    row = pd.read_csv(tries, skiprows=[1]).iloc[-1]
    assert abs(row["fold_mae"] - best[model]["fold_score"]) <= 0.1
    assert np.allclose([row[f"fold_{k}"] for k in range(1, 6)], list(best[model]["score_in_each_fold"].values()), atol=0.11)
    assert row["result"] == "about the same"


@pytest.mark.parametrize("change, words", [
    ({"num_leafs": 15}, "no setting called"), ({"num_leaves": "many"}, "whole number"), ({"num_leaves": 15.5}, "whole number"),
    ({"learning_rate": 0}, "from 0.001 to 1"), ({"learning_rate": True}, "not possible"), ({"num_leaves": None}, "not possible")])
def test_try_params_explains_mistakes(change, words):
    with pytest.raises(P.Wrong, match=words):
        P.check("LightGBM", {**T.LIGHTGBM_FIRST, **change})


def test_try_params_explains_a_wrong_model_a_missing_setting_and_broken_json(tmp_path):
    f = tmp_path / "my_params.json"
    with pytest.raises(P.Wrong, match="no hourly model called"):
        P.read_settings("LightGMB", f)
    with pytest.raises(P.Wrong, match="does not exist"):
        P.read_settings("LightGBM", f)
    f.write_text('{"LightGBM": {"num_leaves": 15,}}')
    with pytest.raises(P.Wrong, match="not valid JSON"):
        P.read_settings("LightGBM", f)
    f.write_text('{"LightGBM": {"num_leaves": 15}}')
    with pytest.raises(P.Wrong, match="is missing"):
        P.read_settings("LightGBM", f)


def test_try_params_accepts_old_catboost_settings_without_rsm(capsys):
    old = {"depth": 4, "iterations": 2000, "learning_rate": 0.05, "l2_leaf_reg": 3}
    assert P.check("CatBoost", old) == {**old, "rsm": 1.0}
    assert "rsm" in capsys.readouterr().out


def test_verdict_words():
    assert [P.verdict(m, 1000) for m in (979, 981, 1020, 1021)] == [
        "better by more than 2%", "about the same", "about the same", "worse"]


@needs_best
def test_my_params_is_never_overwritten(tmp_path):
    mine = tmp_path / "my_params.json"
    mine.write_text("my own text")
    C.write_settings_files(C.compare(*C.load()), out=tmp_path, mine=mine)
    assert mine.read_text() == "my own text"


# ---------- the same numbers everywhere ----------

def cells(text, heading):
    """The rows of the first table after a heading, as lists of cells (without the header)."""
    lines = text.split(heading, 1)[1].splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("| ---"))
    rows = []
    for l in lines[start + 1:]:
        if not l.startswith("|"):
            break
        rows.append([c.strip().strip("*") for c in l.strip("|").split("|")])
    return rows


@needs_best
def test_every_number_is_the_same_everywhere(monkeypatch, tmp_path):
    r = C.compare(*C.load())
    out = P.BEST.parent
    best, choice = json.loads(P.BEST.read_text()), json.loads((out / "choices.json").read_text())
    report, details = (out / "report.md").read_text(), (out / "details.md").read_text()
    params = C.params_of()

    # best_params.json and all_params.csv against the predictions
    used = pd.read_csv(out / "all_params.csv")
    assert len(used) == 205
    used = used[used["used"] == "yes"].set_index(["question", "model"])
    assert len(used) == 8
    for q, table, d in (("hourly", r["best_hourly"], 1), ("daily", r["best_daily"], 4)):
        for b in table.itertuples():
            j = best[q][b.model]
            assert j["settings"] == params[q, b.label]
            assert j["fold_score"] == round(b.fold_score, d) and j["training_score"] == round(b.train_score, d)
            assert round(used.loc[(q, b.model), "fold_score"], d) == pytest.approx(j["fold_score"], abs=10 ** -d)
            assert used.loc[(q, b.model), "settings"] == b.label.split(" | ")[1]

    # choices.json
    w = choice["hourly"]["model"]
    assert choice["hourly"]["settings"] == best["hourly"][w]["settings"]
    assert choice["hourly"]["fold_mae"] == best["hourly"][w]["fold_score"] == round(r["winner"]["fold_score"], 1)

    # tables in both reports
    mae = {row[0]: row[1] for row in cells(report, "## Demand each hour")}
    over = {row[0]: row for row in cells(details, "## 6. Overfitting check")}
    folds = {row[0]: row[1:] for row in cells(details, "### A. MAE by fold")}
    for m, j in best["hourly"].items():
        exact = r["best_hourly"].set_index("model").loc[m]
        assert mae[m] == over[m][3] == C.n(exact["fold_score"]) and over[m][2] == C.n(exact["train_score"])
        assert [float(v.replace(",", "")) for v in folds[m]] == pytest.approx(list(j["score_in_each_fold"].values()), abs=0.6)
    warn = {row[0]: row for row in cells(report, "## High-demand warning")}
    matrix = {row[0]: row for row in cells(details, "### Confusion matrices")}
    for q in r["daily"].itertuples():
        assert [warn[q.who][3], warn[q.who][4]] == [str(q.caught), str(q.false)] == [matrix[q.who][1], matrix[q.who][3]]
    assert [choice["warning"]["caught"], choice["warning"]["false_alarms"]] == [int(v) for v in warn[C.PLAIN][3:5]]
    team = {row[0]: row[1] for row in cells(report, "## Is a team of models better?")}
    team2 = {row[0]: row[1] for row in cells(details, "## 5. The average and the stack")}
    assert all(team2[k] == v for k, v in team.items())

    # the numbers drawn in the charts
    figs = []
    monkeypatch.setattr(C, "CHARTS", tmp_path)
    monkeypatch.setattr(C.plt, "close", figs.append)
    for chart in (C.chart_mae, C.chart_overfit, C.chart_pr, C.chart_example):
        chart(r)
    bars, pairs, pr, day = (f.axes[0] for f in figs)
    assert [t.get_text() for t in bars.texts] == list(mae.values())[::-1]
    assert [t.get_text() for t in pairs.texts] == [over[m][2] for m in best["hourly"]] + [over[m][3] for m in best["hourly"]]
    names = " ".join(t.get_text() for t in pr.get_legend().get_texts())
    for m in ("Logistic Regression", "Random Forest", "SVM"):
        assert f"{m} (PR-AUC {warn[m][1]})" in names
    assert f"Best hourly model (PR-AUC {warn[C.PLAIN][1]})" in names
    ours = r["hp"][r["hp"]["date"] == C.EXAMPLE].sort_values("utc_end")
    assert np.allclose(day.lines[0].get_ydata(), ours["demand"]) and np.allclose(day.lines[1].get_ydata(), ours[r["winner"]["label"]])
    for f in figs:                                    # the saved pictures are the ones just drawn
        plt_close(f)
    for name in ("error_by_model", "training_vs_fold", "precision_recall", "example_day"):
        assert (tmp_path / f"{name}.png").read_bytes() == (out / "charts" / f"{name}.png").read_bytes()
