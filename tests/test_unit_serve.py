import pytest

pytestmark = pytest.mark.unit


@pytest.fixture
def serve(tmp_path, monkeypatch):
    import sys
    monkeypatch.setattr(sys, "argv", ["serve.py"])  # serve reads its port from argv on import
    import serve as srv
    monkeypatch.setattr(srv, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(srv, "JOBS", {})
    return srv


def _job(srv, tmp_path, result, state="done"):
    (tmp_path / "j1").mkdir()
    srv.JOBS["j1"] = {"id": "j1", "state": state, "done": True, "result": result}


def test_meter_endpoint_logic_updates_and_saves(serve, tmp_path):
    import json
    beats = [i * 0.5 for i in range(16)]
    _job(serve, tmp_path, {"mode": "piano", "beats": beats, "downbeats": beats[::4],
                           "chords": [{"t": 0, "d": 8, "name": "G"}], "layers": {}})
    code, res = serve.edit_result("j1", lambda r: serve.pipeline.apply_meter(r, "3/4"))
    assert code == 200 and res["meter"]["label"] == "3/4" and res["downbeats"][:2] == [0.0, 1.5]
    saved = json.loads((tmp_path / "j1" / "job.json").read_text())
    assert saved["result"]["meter"]["beats_per_bar"] == 3


def test_meter_endpoint_errors(serve, tmp_path):
    assert serve.edit_result("nope", lambda r: r)[0] == 404
    _job(serve, tmp_path, {"beats": [0, 0.5], "layers": {}}, state="running")
    assert serve.edit_result("j1", lambda r: r)[0] == 409
    serve.JOBS["j1"]["state"] = "done"
    assert serve.edit_result("j1", lambda r: serve.pipeline.apply_meter(r, "x/4"))[0] == 400
