"""Cross-genre evaluation suite covering all 13 genres in downloads/library/library.json.

Run the real-audio cross-genre benchmark (never pass --update-baseline):

    TEST_SCORES_PATH=tests/reports/baseline-before-cg.json \
      .venv/bin/pytest --ignore=.env tests/test_cross_genre.py -m "real or user" [-k ...]

Unit tests in this module (`@pytest.mark.unit`) validate the manifest schema and scoring helpers
without audio files or model loading.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import mir_eval
import pytest

from tests.metrics import beat_f, boundary_hit, chord_accuracy, parse_chord
from tests.test_datasets import (
    _audio_seconds,
    _norm_words,
    chord_scores,
    clip_truth,
    tonic_cents,
)

HERE = Path(__file__).parent
ROOT = HERE.parent
MANIFEST_PATH = HERE / "cross_genre_manifest.json"
CACHE_ROOT = HERE / "data" / "cross_genre"
CANONICAL_STYLES = {
    "western",
    "metal",
    "hiphop",
    "jazzpop",
    "synthpop",
    "folk",
    "indian-film",
    "indian-classical",
}
SECTION_TOL = 3.0
ITEM_TIMEOUT = float(os.environ.get("TEST_ITEM_TIMEOUT", "600"))


# ------------------------------------------------------------------ pure scoring helpers
def _parse_key(key: str | None) -> tuple[int, str] | None:
    """Parse 'C# minor' / 'Db major' / 'Am' into (semitone 0..11, 'maj'|'min')."""
    if not key or not isinstance(key, str):
        return None
    s = key.strip()
    m = re.match(r"^([A-G][#b]?)\s*(.*)$", s)
    if not m:
        return None
    tonic_str, rest = m.group(1), m.group(2).strip().lower()
    try:
        pc = int(mir_eval.chord.pitch_class_to_semitone(tonic_str))
    except Exception:
        return None
    if rest in ("", "maj", "major", "m_maj"):
        mode = "maj"
    elif rest in ("m", "min", "minor"):
        mode = "min"
    elif "min" in rest:
        mode = "min"
    elif "maj" in rest:
        mode = "maj"
    else:
        return None
    return pc, mode


def key_matches(ref_key: str | None, est_key: str | None, allowed_keys: list[str] | None = None) -> bool:
    """Enharmonic-aware key match: 'Db major' == 'C# major'."""
    est = _parse_key(est_key)
    if est is None:
        return False
    refs = list(allowed_keys or [])
    if ref_key:
        refs.insert(0, ref_key)
    return any(_parse_key(r) == est for r in refs if r)


def meter_matches(ref_meter: dict | int | None, est_meter: dict | int | None) -> bool:
    """Compare beats_per_bar and (when ref specifies compound) compound vs simple meter."""
    if ref_meter is None or est_meter is None:
        return False
    ref_bpb = ref_meter.get("beats_per_bar") if isinstance(ref_meter, dict) else ref_meter
    est_bpb = est_meter.get("beats_per_bar") if isinstance(est_meter, dict) else est_meter
    if ref_bpb is None or est_bpb is None or int(ref_bpb) != int(est_bpb):
        return False
    if isinstance(ref_meter, dict) and "compound" in ref_meter and isinstance(est_meter, dict) and "compound" in est_meter:
        return bool(ref_meter["compound"]) == bool(est_meter["compound"])
    return True


def tempo_error_pct(ref_bpm: float, est_bpm: float | None) -> float:
    """Percentage error |est - ref| / ref * 100 (100.0 when missing/non-positive)."""
    if not ref_bpm or ref_bpm <= 0:
        return 0.0
    if not est_bpm or est_bpm <= 0:
        return 100.0
    return float(abs(float(est_bpm) - float(ref_bpm)) / float(ref_bpm) * 100.0)


def resolve_clip(item: dict, audio_dur: float | None = None) -> tuple[float, float | None]:
    """Resolve [start, end] from item['clip'] and optional TEST_CLIP env var."""
    clip = item.get("clip")
    if isinstance(clip, (list, tuple)) and len(clip) == 2:
        start = float(clip[0] or 0.0)
        end = None if clip[1] is None else float(clip[1])
    else:
        start, end = 0.0, None
    env = os.environ.get("TEST_CLIP")
    if env is not None and env.strip() != "":
        val = float(env)
        if val <= 0:
            return 0.0, None
        end = start + val if end is None else min(end, start + val)
    if audio_dur and end is not None and end > audio_dur:
        end = audio_dur
    return start, end


def score_cross_genre_item(
    item: dict,
    result: dict,
    start: float = 0.0,
    end: float | None = None,
) -> dict[str, tuple[float, bool]]:
    """Score one cross-genre item -> {metric: (value, lower_is_better)}."""
    truth_raw = item.get("truth") or {}
    truth = clip_truth(truth_raw, start, end)
    m: dict[str, tuple[float, bool]] = {}

    allowed_styles = item.get("allowed_styles") or [item["style"]]
    if truth_raw.get("style") and truth_raw["style"] not in allowed_styles:
        allowed_styles = [*allowed_styles, truth_raw["style"]]
    m["style_accuracy"] = (float(result.get("style") in allowed_styles), False)

    if truth_raw.get("key") or truth_raw.get("allowed_keys"):
        m["key_accuracy"] = (
            float(key_matches(truth_raw.get("key"), result.get("key"), truth_raw.get("allowed_keys"))),
            False,
        )

    if truth_raw.get("tempo"):
        m["tempo_err_pct"] = (tempo_error_pct(float(truth_raw["tempo"]), result.get("tempo")), True)

    if truth.get("chords"):
        m["chord_accuracy"] = (chord_accuracy(truth["chords"], result.get("chords", [])), False)
        has_triad_or_7th = any(
            (p := parse_chord(c["name"])) is not None and p[1] in ("maj", "min")
            for c in truth["chords"]
        )
        if has_triad_or_7th:
            for k, v in chord_scores(truth["chords"], result.get("chords", [])).items():
                m[k] = (v, False)

    if truth.get("beats"):
        m["beat_f"] = (beat_f(truth["beats"], result.get("beats", [])), False)

    if truth.get("downbeats"):
        m["downbeat_f"] = (beat_f(truth["downbeats"], result.get("downbeats", [])), False)

    if truth_raw.get("meter") is not None:
        m["meter_correct"] = (float(meter_matches(truth_raw["meter"], result.get("meter"))), False)

    secs = truth.get("sections") or []
    interior = [s["t"] for s in secs if s["t"] > start + 0.5]
    if interior:
        est_secs = [s["t"] for s in result.get("sections", []) if s.get("t", 0.0) > start + 0.5]
        m["section_boundary_hit"] = (boundary_hit(interior, est_secs, SECTION_TOL), False)

    if truth_raw.get("tonic_hz"):
        est_hz = result.get("tonic_hz")
        m["tonic_cents_err"] = (tonic_cents(float(truth_raw["tonic_hz"]), float(est_hz)) if est_hz else 600.0, True)

    if truth_raw.get("raga"):
        raw_raga = truth_raw["raga"]
        want = {_norm_words(r) for r in (raw_raga if isinstance(raw_raga, list) else [raw_raga])}
        got = [_norm_words(r.get("name", "")) for r in (result.get("raga_suggestions") or [])[:3]]
        m["raga_top3"] = (float(any(g in want for g in got)), False)

    if truth_raw.get("tala"):
        raw_tala = truth_raw["tala"]
        want = {_norm_words(t) for t in (raw_tala if isinstance(raw_tala, list) else [raw_tala])}
        top = _norm_words(((result.get("tala_candidates") or [{}])[0]).get("name", ""))
        m["tala_top1"] = (float(top in want), False)

    return m


# ------------------------------------------------------------------ manifest & cached runner
def load_manifest(path: Path = MANIFEST_PATH) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text())


@pytest.fixture(scope="session")
def cg_result():
    """Run pipeline.run in an isolated subprocess per track with hash-keyed caching."""
    def get(item: dict) -> tuple[dict, float, float, float | None]:
        audio = ROOT / item["audio"]
        if not audio.exists():
            pytest.skip(f"audio file not present: {item['audio']}")
        dur = _audio_seconds(audio)
        start, end = resolve_clip(item, dur)
        mode = item.get("mode", "song")

        h = hashlib.sha256(audio.read_bytes())
        for f in sorted(ROOT.glob("*.py")):
            h.update(f.name.encode() + f.read_bytes())
        h.update(f"{mode}:{start}:{end}".encode())
        key = h.hexdigest()

        work = CACHE_ROOT / item["id"]
        cache = work / "result.json"
        if cache.exists():
            try:
                c = json.loads(cache.read_text())
                if c.get("key") == key:
                    if c.get("timed_out"):
                        pytest.skip(f"timed out after {ITEM_TIMEOUT:.0f} s on previous run (cached)")
                    return c["result"], c["seconds"], start, end
            except ValueError:
                pass

        work.mkdir(parents=True, exist_ok=True)
        out = work / "_run.json"
        cmd = [
            sys.executable,
            "-m",
            "tests.run_item",
            str(audio),
            str(work),
            mode,
            str(start),
            "-" if end is None else str(end),
            str(out),
        ]
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=ITEM_TIMEOUT)
        except subprocess.TimeoutExpired:
            cache.write_text(json.dumps({"key": key, "timed_out": True, "seconds": time.time() - t0}))
            pytest.skip(f"timed out after {ITEM_TIMEOUT:.0f} s")
        if proc.returncode < 0:
            cache.write_text(json.dumps({"key": key, "timed_out": True, "seconds": time.time() - t0}))
            pytest.skip(f"stopped by signal {-proc.returncode}")
        if proc.returncode != 0:
            tail = (proc.stderr or "").strip().splitlines()[-3:]
            raise RuntimeError(f"pipeline failed for {item['id']}: {tail}")
        run_data = json.loads(out.read_text())
        out.unlink(missing_ok=True)
        result, secs = run_data["result"], run_data["seconds"]
        cache.write_text(json.dumps({"key": key, "seconds": secs, "result": result}))
        return result, secs, start, end

    return get


def _params():
    items = load_manifest()
    if not items:
        return [pytest.param(None, marks=pytest.mark.skip(reason="cross_genre_manifest.json missing or empty"), id="none")]
    return [pytest.param(it, id=f"{it['style']}|{it['genre']}|{it['id']}") for it in items]


@pytest.mark.real
@pytest.mark.parametrize("item", _params())
def test_cross_genre_item(item, scores, cg_result):
    if item is None:
        pytest.skip("no cross-genre manifest items")
    result, secs, start, end = cg_result(item)
    sc = score_cross_genre_item(item, result, start, end)
    assert sc, f"{item['id']} produced no scorable metrics"
    for metric, (value, _) in sc.items():
        scores(metric, value)
    scores("seconds", secs)


# ------------------------------------------------------------------ unit tests
@pytest.mark.unit
def test_cross_genre_scoring_helpers_and_report(tmp_path, monkeypatch):
    from tests import report

    assert key_matches("Db major", "C# major")
    assert key_matches("Eb minor", "D# minor")
    assert not key_matches("C major", "C minor")
    assert not key_matches("C major", None)

    assert meter_matches({"beats_per_bar": 3, "compound": True, "label": "9/8"}, {"beats_per_bar": 3, "compound": True})
    assert not meter_matches({"beats_per_bar": 3, "compound": True, "label": "9/8"}, {"beats_per_bar": 3, "compound": False})
    assert meter_matches({"beats_per_bar": 4, "compound": False}, 4)

    assert tempo_error_pct(120.0, 126.0) == pytest.approx(5.0)
    assert tempo_error_pct(120.0, None) == 100.0

    item = {
        "id": "demo",
        "genre": "metal",
        "style": "metal",
        "allowed_styles": ["metal"],
        "clip": [10.0, 40.0],
        "truth": {
            "tempo": 120.0,
            "meter": {"beats_per_bar": 4, "compound": False, "label": "4/4"},
            "key": "E minor",
            "chords": [{"t": 10.0, "d": 4.0, "name": "E5"}],
            "sections": [{"t": 10.0, "d": 16.0, "label": "A"}, {"t": 26.0, "d": 14.0, "label": "B"}],
        },
    }
    res = {
        "style": "metal",
        "tempo": 120.0,
        "meter": {"beats_per_bar": 4, "compound": False, "label": "4/4"},
        "key": "E minor",
        "chords": [{"t": 10.0, "d": 4.0, "name": "E5"}],
        "sections": [{"t": 10.0, "d": 16.0, "label": "A"}, {"t": 26.5, "d": 13.5, "label": "B"}],
    }
    sc = {k: v[0] for k, v in score_cross_genre_item(item, res, 10.0, 40.0).items()}
    assert sc["style_accuracy"] == 1.0
    assert sc["key_accuracy"] == 1.0
    assert sc["tempo_err_pct"] == 0.0
    assert sc["meter_correct"] == 1.0
    assert sc["section_boundary_hit"] == 1.0
    assert sc["chord_accuracy"] == 1.0
    assert "chord_majmin" not in sc

    triad_item = {**item, "truth": {**item["truth"], "chords": [{"t": 10.0, "d": 4.0, "name": "Em"}]}}
    triad_res = {**res, "chords": [{"t": 10.0, "d": 4.0, "name": "Em"}]}
    sc2 = {k: v[0] for k, v in score_cross_genre_item(triad_item, triad_res, 10.0, 40.0).items()}
    assert sc2["chord_majmin"] == 1.0 and sc2["chord_sevenths"] == 1.0

    recs = [
        {"test": "tests/test_cross_genre.py::test_cross_genre_item[metal|metal|chop_suey]", "metric": "style_accuracy", "value": 1.0},
        {"test": "tests/test_cross_genre.py::test_cross_genre_item[metal|metal|chop_suey]", "metric": "key_accuracy", "value": 1.0},
        {"test": "tests/test_cross_genre.py::test_cross_genre_item[metal|metal|chop_suey]", "metric": "tempo_err_pct", "value": 2.5},
    ]
    agg = report.aggregate(recs)
    rendered = report.render(agg, md=True)
    assert "metal*" in rendered
    assert "key_accuracy" in rendered and "style_accuracy" in rendered and "tempo_err_pct" in rendered
    assert "2.5% (1)" in rendered

    monkeypatch.setenv("TEST_CLIP", "25")
    assert resolve_clip({"clip": [10.0, 55.0]}, 200.0) == (10.0, 35.0)
    monkeypatch.setenv("TEST_CLIP", "0")
    assert resolve_clip({"clip": [10.0, 55.0]}, 200.0) == (0.0, None)


@pytest.mark.unit
def test_conftest_test_scores_path_env(tmp_path, monkeypatch):
    from tests import conftest
    out = tmp_path / "nested" / "cg_scores.json"
    monkeypatch.setenv("TEST_SCORES_PATH", str(out))
    monkeypatch.setattr(conftest, "_RECORDED", [{"test": "t", "metric": "m", "value": 1.0}])
    monkeypatch.setattr(conftest, "_UPDATE_BASELINE", False)
    conftest.pytest_sessionfinish(None, 0)
    assert out.exists()
    assert json.loads(out.read_text()) == [{"test": "t", "metric": "m", "value": 1.0}]


@pytest.mark.unit
def test_cross_genre_manifest_schema():
    if not MANIFEST_PATH.exists():
        pytest.skip("cross_genre_manifest.json not yet created")
    items = load_manifest()
    lib_path = ROOT / "downloads" / "library" / "library.json"
    lib_genres = {x["genre"] for x in json.loads(lib_path.read_text())}

    assert len(items) >= 33
    assert {it["genre"] for it in items} == lib_genres
    seen_ids = set()
    for it in items:
        assert it["id"] not in seen_ids, f"duplicate id {it['id']}"
        seen_ids.add(it["id"])
        assert it["style"] in CANONICAL_STYLES
        for s in it.get("allowed_styles") or []:
            assert s in CANONICAL_STYLES
        assert it.get("mode", "song") in ("song", "piano", "guitar", "listen")
        assert isinstance(it.get("references"), list) and len(it["references"]) >= 1
        clip = it.get("clip")
        assert isinstance(clip, list) and len(clip) == 2 and clip[0] >= 0 and (clip[1] is None or clip[1] > clip[0])
        tr = it.get("truth") or {}
        assert tr.get("tempo") and tr["tempo"] > 0
        assert tr.get("meter") and tr["meter"].get("beats_per_bar")
        if tr.get("key"):
            assert _parse_key(tr["key"]) is not None, f"bad key in {it['id']}: {tr['key']}"
        for c in tr.get("chords") or []:
            assert c["d"] > 0 and "name" in c
