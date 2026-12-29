"""Milestone 5 tests: the app works on every kind of day, and its numbers are the official ones."""
import ast
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import app as A  # noqa: E402

M4 = ROOT / "reports" / "m4"


def open_app(day=None):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    if day:
        at.date_input[0].set_value(day).run()
    assert not at.exception
    return at


def words(at):
    parts = [*at.header, *at.subheader, *at.markdown, *at.caption, *at.info, *at.success, *at.warning, *at.error]
    return " ".join(p.value for p in parts) + " " + " ".join(f"{m.label} {m.value}" for m in at.metric)


def charts(at):
    return len(at.get("vega_lite_chart")) + len(at.get("arrow_vega_lite_chart"))


def test_opens_without_errors_and_says_it_is_not_live():
    at = open_app()
    assert "Past days of 2026, not a live forecast" in words(at) and charts(at) == 1


@pytest.mark.parametrize("name, start, end", [
    ("A day we caught", "High-demand day expected", "The warning was right"),
    ("A day we missed", "Normal day expected", "We missed it"),
    ("A false alarm", "High-demand day expected", "False alarm: we warned"),
    ("A normal day", "Normal day expected", "Right: we did not warn"),
])
def test_example_buttons(name, start, end):
    at = open_app(date(2026, 9, 9))
    next(b for b in at.button if b.label == name).click().run()
    assert not at.exception and at.date_input[0].value == A.EXAMPLES[name]
    assert start in words(at) and end in words(at) and charts(at) == 1


def test_example_days_follow_their_rules():
    d = pd.read_csv(M4 / "days_2026.csv", parse_dates=["date"])
    missed = d[(d["high"] == 1) & (d["our_warning"] == 0)]
    false = d[(d["high"] == 0) & (d["our_warning"] == 1) & d["official_warning"].notna()]
    assert missed.loc[missed["real_peak"].idxmax(), "date"].date() == A.EXAMPLES["A day we missed"]
    assert false.loc[false["above_limit"].idxmax(), "date"].date() == A.EXAMPLES["A false alarm"]
    for name in ("A day we caught", "A normal day"):            # third Wednesday of the month
        day = A.EXAMPLES[name]
        assert day.weekday() == 2 and 15 <= day.day <= 21


@pytest.mark.parametrize("day, text", [
    (date(2026, 11, 1), "the clock changed"), (date(2026, 12, 26), "not published yet"),
    *[(date(2026, 12, k), "ends on December 25") for k in range(27, 32)]])
def test_missing_days_show_a_message_and_no_chart(day, text):
    at = open_app(day)
    assert text in " ".join(i.value for i in at.info) and charts(at) == 0


def test_day_without_an_official_forecast_says_so():
    at = open_app(date(2026, 1, 20))
    assert "official forecast is missing" in words(at) and "Official forecast, average error missing" in words(at)
    assert "official forecast is missing" not in words(open_app(date(2026, 7, 15)))


def test_every_day_works():
    """All 365 days go through the function that shows a day."""
    def one_page():
        import app
        import pandas as pd
        hours, days, _ = app.load()
        for day in pd.date_range(app.FIRST, app.LAST):
            app.show_day(day.date(), hours, days)
    at = AppTest.from_function(one_page, default_timeout=120).run()
    assert not at.exception
    assert charts(at) == 358 and len(at.subheader) == 358


def test_hours_to_avoid():
    h = pd.DataFrame({"hour": range(1, 25), "our_forecast": [10.0] * 15 + [20, 30, 30, 20] + [10.0] * 5})
    assert A.highest_hours(h) == (15, 19)
    assert (A.clock(15), A.clock(19), A.clock(0), A.clock(12), A.clock(24)) == ("3 PM", "7 PM", "12 AM", "12 PM", "12 AM")
    hours, days, _ = A.load()
    for _, g in hours.groupby("date"):                          # the slow and simple way gives the same answer
        g = g.sort_values("utc_end").reset_index(drop=True)
        best = max(range(len(g) - 3), key=lambda i: g["our_forecast"][i:i + 4].mean())
        assert A.highest_hours(g) == (g["hour"][best] - 1, g["hour"][best + 3])


def test_year_results_are_the_official_ones():
    r = A.year_results(*A.load()[:2])
    report = (M4 / "report.md").read_text()
    assert f"| CatBoost | {r['mae']:,.0f} | {r['mape']:.1%} | {r['mae_same']:,.0f} |" in report
    assert f"It caught {r['caught']} of {r['high']} high days ({r['caught'] / r['high']:.0%}) and missed {r['high'] - r['caught']}." in report
    assert f"{r['caught']} of {r['warnings']} warnings ({r['caught'] / r['warnings']:.0%})" in report
    assert f"error of {r['official_same']:,.0f} MW and we have {r['mae_same']:,.0f} MW" in report
    text = words(open_app())
    for part in ("890 MW (4.2%)", "78%", "93%", "missed 15 of 69", "529 MW", "830 MW", "332 days"):
        assert part in text, part


def test_app_only_reads():
    code = (ROOT / "app.py").read_text()
    names = {n.name.split(".")[0] for x in ast.walk(ast.parse(code)) if isinstance(x, ast.Import) for n in x.names}
    names |= {x.module.split(".")[0] for x in ast.walk(ast.parse(code)) if isinstance(x, ast.ImportFrom)}
    assert names == {"datetime", "pathlib", "json", "altair", "pandas", "streamlit"}
    assert not re.search(r"to_csv|write_text|write_bytes|open\(|requests|urllib", code)


def test_readme_numbers_are_the_official_ones():
    text = (ROOT / "README.md").read_text()
    hours, days, run = A.load()
    r = A.year_results(hours, days)
    both = hours[hours.groupby("date")["official_forecast"].transform(lambda s: s.notna().all())]
    same = days[days["official_warning"].notna()]
    high = same["high"] == 1
    base = A.average_error(hours, "baseline")
    base_pct = ((hours["baseline"] - hours["real_demand"]).abs() / hours["real_demand"]).mean()
    ours, official = (int((high & (same[c] == 1)).sum()) for c in ("our_warning", "official_warning"))
    k = int(high.sum())
    for part in (
        f"| Baseline (same hour last week) | {base:,.0f} MW ({base_pct:.1%}) | {A.average_error(both, 'baseline'):,.0f} MW | – |",
        f"| **Our model (CatBoost)** | **{r['mae']:,.0f} MW ({r['mape']:.1%})** | {r['mae_same']:,.0f} MW | {ours} of {k} ({ours / k:.0%}) |",
        f"| Official forecast | – | {r['official_same']:,.0f} MW | {official} of {k} ({official / k:.0%}) |",
        f"caught {r['caught']} of {r['high']} high-demand days ({r['caught'] / r['high']:.0%})",
        f"{r['caught']} of {r['warnings']} warnings ({r['caught'] / r['warnings']:.0%})",
        f"{run['limit']:,.0f} MW", f"all {len(days)} days", f"other {len(same)}", f"only {run['train_days']} days"):
        assert part in text, part
    peaks = days[days["high"] == 1]
    assert f"{(peaks['real_peak'] - peaks['our_peak']).mean():,.0f} MW too low" in text


def test_readme_what_did_not_work_is_the_same_as_in_the_reports():
    text, comparison = (ROOT / "README.md").read_text(), (M4 / "comparison.md").read_text()
    h = pd.read_csv(M4 / "comparison_hours_2026.csv")
    team = [f"{A.average_error(h, m):,.0f}" for m in ("Average of 3", "Stack", "CatBoost")]
    assert "In 2026: {} and {} MW, against {} MW".format(*team) in text
    d = pd.read_csv(M4 / "comparison_days_2026.csv")
    svm, ours = (int(((d["high"] == 1) & (d[c] == 1)).sum()) for c in ("SVM", "CatBoost above the limit (final)"))
    assert f"In 2026 only {svm} of {d['high'].sum()}, while our warning caught {ours}" in text and f"| SVM | {svm} |" in comparison
    m3 = (ROOT / "reports" / "m3" / "report.md").read_text()
    assert "| SVM | 0.92 | 0.970 | 44 |" in m3 and "Good in 2025: 44 of 54" in text


def test_readme_links_and_files_exist():
    text = (ROOT / "README.md").read_text()
    for link in re.findall(r"\]\((?!http)([^)]+)\)", text):
        assert (ROOT / link).exists(), link
    for script in re.findall(r"python (src/\w+\.py)", text):
        assert (ROOT / script).exists(), script
