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


def test_lyrics_endpoint_aligns_on_the_jobs_vocals(serve, tmp_path, monkeypatch):
    import lyrics
    stem = serve.ROOT / "jobs" / "_unit_test_vocals.wav"
    stem.parent.mkdir(exist_ok=True)
    stem.write_bytes(b"")
    try:
        _job(serve, tmp_path, {"mode": "song", "layers": {}, "stems": {"vocals": "/jobs/_unit_test_vocals.wav"}})
        serve.JOBS["j1"]["range"] = [12.0, None]
        seen = {}

        def fake_align(vocals, text, lang, offset):
            seen.update(vocals=vocals, text=text, offset=offset)
            return {"words": [{"t": offset + 1, "d": 0.3, "w": "hello"}],
                    "lines": [{"t": offset + 1, "d": 0.3, "text": "hello"}], "language": "en"}
        monkeypatch.setattr(lyrics, "align_words", fake_align)
        code, res = serve.lyrics_job("j1", "hello\n")
        assert code == 200 and res["words"][0]["t"] == 13.0 and seen["offset"] == 12.0
        assert seen["vocals"] == stem.resolve()
        assert serve.lyrics_job("nope", "x")[0] == 404
    finally:
        stem.unlink()


def test_lyrics_endpoint_needs_a_vocals_stem(serve, tmp_path):
    _job(serve, tmp_path, {"mode": "piano", "layers": {}, "stems": {}})
    assert serve.lyrics_job("j1", "la la")[0] == 409


def test_prebuilt_songs_carry_their_separated_parts(serve, tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(serve, "ROOT", tmp_path)
    work = tmp_path / "jobs" / "lines-full" / "work"
    sep = work / "0" / "sep" / "htdemucs_6s" / "mix"
    sep.mkdir(parents=True)
    for name in ("vocals", "bass", "vocals_padded"):
        (sep / f"{name}.wav").write_bytes(b"")
    for i in (0, 1):   # song 1 was never separated
        (work / f"{i}.five.json").write_text(json.dumps([{"t": f"Song {i}", "i": f"n{i}"}]))
    serve.load_lines_full_jobs()
    job = serve.JOBS["f00000000000"]
    assert set(job["result"]["stems"]) == {"vocals", "bass"}
    assert serve.job_vocals(job) == (sep / "vocals.wav").resolve()   # so its lyrics can be lined up too
    assert serve.JOBS["f00000000001"]["result"]["stems"] == {}


def test_parse_range(serve):
    pr = serve.parse_range
    assert pr(None, 100) is None and pr("items=1-2", 100) is None and pr("bytes=-", 100) is None
    assert pr("bytes=0-", 100) == (0, 99)
    assert pr("bytes=10-19", 100) == (10, 19)
    assert pr("bytes=90-500", 100) == (90, 99)
    assert pr("bytes=-30", 100) == (70, 99)
    assert pr("bytes=100-", 100) == "unsatisfiable"
    assert pr("bytes=5-2", 100) == "unsatisfiable"


def test_glow_endpoint_errors_and_cache(serve, tmp_path):
    assert serve.build_glow_png("bad!", "vocals")[0] == 404
    assert serve.build_glow_png("a1", "invalid")[0] == 400
    assert serve.build_glow_png("a1", "vocals")[0] == 404
    d = tmp_path / "a1"
    d.mkdir()
    fake_png = b"\x89PNG\r\n\x1a\nfake"
    (d / "glow_voc.png").write_bytes(fake_png)
    code, data = serve.build_glow_png("a1", "vocals")
    assert code == 200 and data == fake_png


def test_static_files_answer_range_requests(serve, tmp_path, monkeypatch):
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer
    f = serve.ROOT / "jobs" / "_unit_test_range.bin"
    f.parent.mkdir(exist_ok=True)
    f.write_bytes(bytes(range(256)) * 4)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/jobs/_unit_test_range.bin"
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=10-19"}))
        assert r.status == 206 and r.read() == bytes(range(10, 20))
        assert r.headers["Content-Range"] == "bytes 10-19/1024"
        assert urllib.request.urlopen(url).read() == f.read_bytes()   # no Range: the whole file
        # "from here on" is answered a piece at a time, so six stems never hold all of a browser's connections
        monkeypatch.setattr(serve, "RANGE_PIECE", 100)
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=1000-"}))
        assert r.read() == f.read_bytes()[1000:]
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=20-"}))
        assert r.status == 206 and r.headers["Content-Range"] == "bytes 20-119/1024" and len(r.read()) == 100
        try:
            urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=5000-"}))
            raise AssertionError("expected 416")
        except urllib.error.HTTPError as e:
            assert e.code == 416
    finally:
        srv.shutdown()
        f.unlink()
