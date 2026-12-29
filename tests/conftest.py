"""The data files are not in git. In a fresh copy of the project, a test that needs one is skipped, not failed.
Only a missing file inside data/ counts. Every other error still fails, and with the data nothing is skipped."""
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parent.parent / "data"


def skip_if_data_is_missing(error):
    name = Path(str(error.filename or ""))
    if DATA in name.parents and not name.exists():
        pytest.skip(f"needs {name.relative_to(DATA.parent)}, which is not in git")
    raise error


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    try:
        return (yield)
    except FileNotFoundError as error:
        skip_if_data_is_missing(error)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except FileNotFoundError as error:
        skip_if_data_is_missing(error)
