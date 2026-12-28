"""Tests for the extra comparison (for learning, after the final test)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import extra_compare as M  # noqa: E402
import features as F  # noqa: E402
import final_report as R  # noqa: E402
import final_test as X  # noqa: E402
import train as T  # noqa: E402

pytestmark = pytest.mark.skipif(not (F.PROCESSED / "m3_hourly_predictions.csv").exists() or
                                not (X.REHEARSAL_OUT / "predictions_2025.csv").exists(),
                                reason="run src/train.py and src/final_test.py --rehearsal first")


@pytest.fixture(scope="module")
def m3():
    return M.milestone3()


@pytest.fixture(scope="module")
def rehearsal(m3):
    """Train every model on 2024 and forecast 2025."""
    x, d = T.load_tables()
    assert x["date"].max() == d["date"].max() == pd.Timestamp("2025-12-31")
    hours, days, _, _ = R.read(2025, X.REHEARSAL_OUT)
    p = X.PERIODS[2025]
    new, train_mae = M.forecast_hours(x, p, hours, None)
    return new, M.forecast_days(d, p, days, m3[2]), train_mae


def test_every_model_gives_the_same_forecasts_as_fold_1(rehearsal, m3):
    diff = M.same_as_fold1(rehearsal[0], rehearsal[1], m3[0], m3[1])
    assert len(diff) == 8 and set(diff.values()) == {0.0}


def test_settings_and_cutoffs_are_the_ones_of_milestone_3(m3):
    r, labels, cutoffs = m3
    best = json.loads(M.BEST.read_text())
    params = {(q, lab): s for q, g in (("hourly", T.HOURLY_GRID), ("daily", T.DAILY_GRID)) for _, s, lab in T.combos(g)}
    assert {m: params["hourly", lab] for m, lab in labels.items()} == {m: b["settings"] for m, b in best["hourly"].items()}
    assert {m: round(c, 3) for m, c in cutoffs.items()} == {"Logistic Regression": 0.578, "Random Forest": 0.798, "SVM": 0.970}


def test_stack_weights_ignore_dec_31_but_use_dec_30(m3):
    r, labels, _ = m3
    first = X.PERIODS[2026]["test_start"]
    real = M.stack_weights(r, labels, first)
    assert list(real) == list(T.HOURLY_GRID) and min(real.values()) >= 0
    for day, same in (("2025-12-31", True), ("2025-12-30", False)):
        bad = r["hp"].copy()
        rows = bad["date"] == day
        assert rows.sum() == 24
        bad.loc[rows, ["demand", *labels.values()]] = np.random.default_rng(0).uniform(0, 999_999, (24, 1 + len(labels)))
        assert (M.stack_weights({"hp": bad}, labels, first) == real) == same


def test_teams_are_the_same_as_in_milestone_3(m3):
    """Fold 5, calculated with the new code, must be equal to the average and the stack of milestone 3."""
    r, labels, _ = m3
    f5 = r["hp"][r["hp"]["fold"] == 5]
    single = pd.DataFrame({m: f5[lab] for m, lab in labels.items()})
    t = M.add_teams(single, M.stack_weights(r, labels, f5["date"].min()))
    for who in M.LATE:
        assert np.allclose(t[who], r["comb"]["pred"][who][f5.index])


def test_refuses_a_second_run_or_code_that_is_not_committed(tmp_path):
    assert M.refuse(tmp_path, status="") is None
    assert "not committed" in M.refuse(tmp_path, status=" M src/stack.py\n")
    for f in M.FILES:
        (tmp_path / f.format(y=2026)).write_text("x")
        assert "already exists" in M.refuse(tmp_path, status="")
        (tmp_path / f.format(y=2026)).unlink()


def test_final_test_files_are_unchanged():
    files = ["src/final_test.py", "src/final_report.py", "tests/test_final.py", "reports/m3/choices.json",
             "reports/m4/report.md", "reports/m4/details.md"] + [f"reports/m4/{f.format(y=2026)}" for f in X.FILES]
    out = subprocess.run(["git", "diff", "--name-only", "1ca5cc1", "--", *files], cwd=ROOT, check=True, capture_output=True, text=True)
    assert out.stdout == ""         # 1ca5cc1 = the commit with the approved milestone 4 results
