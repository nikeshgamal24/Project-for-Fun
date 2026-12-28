"""Milestone 4 tests: one fair test, made only once."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import features as F  # noqa: E402
import final_report as R  # noqa: E402
import final_test as X  # noqa: E402
import train as T  # noqa: E402

needs_data = pytest.mark.skipif(not (F.PROCESSED / "m3_hourly_predictions.csv").exists(), reason="run src/train.py first")
P26 = X.PERIODS[2026]


@pytest.fixture(scope="module")
def h():
    return F.load_hourly()


# ---------- before the test ----------

def test_settings_come_from_choices_json():
    c = json.loads(X.CHOICES.read_text())["hourly"]
    assert X.locked() == (c["model"], c["settings"]) == ("CatBoost", {
        "depth": 4, "iterations": 2000, "learning_rate": 0.05, "l2_leaf_reg": 3, "rsm": 1.0})


def test_a_different_warning_rule_stops_the_script(tmp_path, monkeypatch):
    c = json.loads(X.CHOICES.read_text())
    c["warning"]["rule"] = "something else"
    (tmp_path / "c.json").write_text(json.dumps(c))
    monkeypatch.setattr(X, "CHOICES", tmp_path / "c.json")
    with pytest.raises(SystemExit):
        X.locked()


@needs_data
def test_training_period_and_limit(h):
    x, d = F.build_hourly(h), F.build_daily(h)
    tr = X.training_rows(x, P26)
    assert (tr["date"].min(), tr["date"].max()) == (pd.Timestamp("2024-01-21"), pd.Timestamp("2025-12-30"))
    assert tr["date"].nunique() == 709 and len(tr) == 17015
    assert round(F.high_limit(d, P26)) == 31276


@needs_data
def test_2026_demand_changes_neither_the_model_nor_the_limit(h):
    """Every 2026 demand and forecast value is replaced by an absurd one. Model and limit must stay the same."""
    bad = h.copy()
    bad.loc[bad["date"] >= "2026-01-01", ["demand", "demand_adjusted", "forecast"]] = 9_999_999.0
    name, settings = X.locked()
    probe = X.training_rows(F.build_hourly(h), P26)[F.HOURLY_FEATURES].iloc[::50]
    answers, limits = [], []
    for t in (h, bad):
        tr = X.training_rows(F.build_hourly(t), P26)
        answers.append(T.make_hourly(name, settings).fit(tr[F.HOURLY_FEATURES], tr["demand"]).predict(probe))
        limits.append(F.high_limit(F.build_daily(t), P26))
    assert np.array_equal(*answers) and limits[0] == limits[1]


@needs_data
def test_no_input_of_a_2026_day_uses_demand_from_the_day_before_or_later(h):
    cols = F.HOURLY_FEATURES + ["baseline"]
    days = list(pd.date_range("2026-01-01", "2026-12-25", freq="6D")) + [
        pd.Timestamp(s) for s in ("2026-03-08", "2026-03-10", "2026-11-03", "2026-11-08", "2026-12-25")]
    for D in days:
        sub = h[(h["date"] >= D - pd.Timedelta(days=10)) & (h["date"] <= D + pd.Timedelta(days=2))]
        dirty = sub.copy()
        dirty.loc[dirty["date"] >= D - pd.Timedelta(days=1), ["demand", "demand_adjusted", "forecast"]] = 9_999_999.0
        a, b = (t.loc[t["date"] == D, cols].to_numpy(float) for t in (F.build_hourly(sub), F.build_hourly(dirty)))
        assert len(a) >= 23
        assert np.array_equal(a, b, equal_nan=True), D


@needs_data
def test_which_2026_days_are_tested(h):
    """Only counts days; no 2026 value is looked at."""
    te = X.test_rows(F.build_hourly(h), P26)
    full = te["forecast"].notna().groupby(te["date"]).all()
    assert len(te) == 8591 and len(full) == 358 and full.sum() == 332
    assert pd.Timestamp("2026-11-01") not in full.index and full.index.max() == pd.Timestamp("2026-12-25")
    assert full[R.EXAMPLES[2026]] and full[R.BAD_DAY]


@needs_data
def test_rehearsal_gives_the_same_forecasts_as_fold_1():
    x, d = T.load_tables()
    assert x["date"].max() == pd.Timestamp("2025-12-31")
    hours = X.forecast_year(x, d, X.PERIODS[2025])[3]
    assert X.same_as_fold1(hours) == (1751, 0.0)


@pytest.mark.parametrize("name", [f.format(y=2026) for f in X.FILES])
def test_refuses_if_any_2026_result_exists(tmp_path, name):
    assert X.refuse(tmp_path, status="") is None
    (tmp_path / name).write_text("x")
    assert "already exist" in X.refuse(tmp_path, status="")


def test_refuses_if_the_code_is_not_committed(tmp_path):
    assert "not committed" in X.refuse(tmp_path, status=" M src/features.py\n")


# ---------- the calculations, with made-up numbers ----------

def test_warning_is_at_or_above_the_limit():
    hours = pd.DataFrame({"date": pd.to_datetime(["2025-01-01"] * 2 + ["2025-01-02"] * 2),
                          "real_demand": [90, 100, 80, 99], "our_forecast": [70, 100, 60, 99.9],
                          "official_forecast": [100, 90, np.nan, 200]})
    d = X.days_table(hours, 100)
    assert d["high"].tolist() == [1, 0] and d["our_warning"].tolist() == [1, 0]
    assert d["official_warning"].iloc[0] == 1 and pd.isna(d["official_warning"].iloc[1])     # one hour missing


def test_warning_scores_on_the_plan_example():
    d = pd.DataFrame({"high": [1] * 40 + [0] * 60, "w": [1] * 34 + [0] * 6 + [1] * 4 + [0] * 56})
    s = R.warning_scores(d, "w")
    assert (s["caught"], s["missed"], s["false"], s["quiet"]) == (34, 6, 4, 56)
    assert round(s["recall"], 2) == 0.85 and round(s["precision"], 2) == 0.89


def test_likely_reason_rules():
    day = {"is_holiday": 0, "temp_change": -9.9, "official": 1000}
    assert R.likely_reason(day, 501) == "unknown"
    text = R.likely_reason({"is_holiday": 1, "temp_change": -12, "official": 1000}, 500)
    assert text == "holiday; 12°F colder than two days before; hard for the official forecast too"


def test_importance_of_an_unused_input_is_zero():
    class OnlyTemperature:
        def predict(self, X_):
            return X_["temp_f"].to_numpy()
    te = pd.DataFrame({c: np.arange(50.0) for c in F.HOURLY_FEATURES}).assign(demand=np.arange(50.0))
    i = X.importance(OnlyTemperature(), te).groupby("input")["mae_grows_by"].mean()
    assert i.pop("Temperature (with heating and cooling degrees)") > 0 and (i == 0).all()


def test_groups_hold_every_input_once():
    assert sorted(c for g in X.GROUPS.values() for c in g) == sorted(F.HOURLY_FEATURES)


@needs_data
def test_2025_numbers_are_the_milestone_3_numbers():
    hours, days = R.folds_2025()
    s, w = R.scores(hours, list(R.WHO)), R.warning_scores(days, "our_warning")
    assert s["MAE"].round().tolist() == [2770, 547, 838]
    assert (w["caught"], w["high"], w["false"]) == (46, 54, 6)


@needs_data
def test_choices_json_is_the_committed_one():
    out = subprocess.run(["git", "diff", "HEAD", "--stat", "--", str(X.CHOICES)], cwd=ROOT, capture_output=True, text=True)
    assert out.stdout == ""
