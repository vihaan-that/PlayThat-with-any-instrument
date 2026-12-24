"""Shared pytest setup: markers, --update-baseline, and the `scores` recorder."""
import json
import os
from pathlib import Path

import pytest

HERE = Path(__file__).parent
_RECORDED: list[dict] = []
_UPDATE_BASELINE = False


def pytest_addoption(parser):
    parser.addoption("--update-baseline", action="store_true", default=False,
                     help="write recorded scores to tests/baseline.json")


def pytest_configure(config):
    global _UPDATE_BASELINE
    _UPDATE_BASELINE = config.getoption("--update-baseline")


@pytest.fixture
def scores(request):
    """Call scores(metric, value) to record a result for this test."""
    def record(metric: str, value: float):
        _RECORDED.append({"test": request.node.nodeid, "metric": metric, "value": float(value)})
    return record


def pytest_sessionfinish(session, exitstatus):
    if not _RECORDED:
        return
    scores_path = Path(os.environ["TEST_SCORES_PATH"]) if os.environ.get("TEST_SCORES_PATH") else HERE / "scores.json"
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(_RECORDED, indent=2))
    if _UPDATE_BASELINE and exitstatus == 0:  # merge into existing baseline; never on failures
        path = HERE / "baseline.json"
        try:
            base = json.loads(path.read_text())
        except (OSError, ValueError):
            base = {}
        for r in _RECORDED:
            base.setdefault(r["test"], {})[r["metric"]] = r["value"]
        path.write_text(json.dumps(base, indent=2, sort_keys=True))
