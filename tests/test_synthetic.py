"""Synthetic songs with exact answers; asserts are relative to tests/baseline.json."""
import hashlib
import json
import shutil
import time
from pathlib import Path

import pytest
import soundfile as sf

from tests.metrics import beat_f, boundary_hit, chord_accuracy, note_f1
from tests.synth import SCORES, render

HERE = Path(__file__).parent
DATA = HERE / "data" / "synth"
ROOT = HERE.parent
_TRUTH: dict[str, dict] = {}
_WARM: list[int] = []


@pytest.fixture(scope="session")
def synth_song():
    """synth_song(name) -> (wav path, truth); renders to tests/data/synth/<name>.wav (cached per session)."""
    DATA.mkdir(parents=True, exist_ok=True)

    def get(name: str):
        wav = DATA / f"{name}.wav"
        if name not in _TRUTH:
            _TRUTH[name] = render(SCORES[name], wav)
        return wav, _TRUTH[name]
    return get


@pytest.fixture(scope="session")
def pipeline_result():
    """pipeline_result(wav) -> (result, seconds); cached as <name>/result.json keyed by wav + pipeline.py hash."""
    def get(wav: Path):
        import pipeline
        work = wav.with_suffix("")
        h = hashlib.sha256(wav.read_bytes())
        for f in sorted(ROOT.glob("*.py")):  # every top-level module pipeline.py may import
            h.update(f.name.encode() + f.read_bytes())
        key = h.hexdigest()
        cache = work / "result.json"
        if cache.exists():
            try:
                c = json.loads(cache.read_text())
                if c.get("key") == key:
                    return c["result"], c["seconds"]
            except ValueError:
                pass
        if not _WARM:  # untimed warm-up so the first timed song doesn't pay model loading
            warm = work.with_name(work.name + "_warmup")
            try:
                pipeline.run(wav, warm, "song")
            finally:
                shutil.rmtree(warm, ignore_errors=True)
            _WARM.append(1)
        t = time.time()
        result = pipeline.run(wav, work, "song")
        secs = time.time() - t
        cache.write_text(json.dumps({"key": key, "seconds": secs, "result": result}))
        return result, secs
    return get


def _baseline(request, metric):
    try:
        return json.loads((HERE / "baseline.json").read_text()).get(request.node.nodeid, {}).get(metric)
    except (OSError, ValueError):
        return None


def _check(request, scores, metric, value, lower_better=False):
    scores(metric, value)
    base = _baseline(request, metric)
    if base is None:
        return
    if lower_better:
        assert value <= base * 1.5, f"{metric}: {value:.3f} > 1.5 x baseline {base:.3f}"
    else:
        assert value >= base - 0.02, f"{metric}: {value:.3f} < baseline {base:.3f} - 0.02"


@pytest.mark.slow
@pytest.mark.parametrize("name", list(SCORES))
def test_synthetic_song(name, request, scores, synth_song, pipeline_result):
    wav, truth = synth_song(name)
    result, secs = pipeline_result(wav)
    sc = SCORES[name]
    dur = sf.info(str(wav)).duration
    chk = lambda m, v, lb=False: _check(request, scores, m, v, lb)

    est_bass = result.get("layers", {}).get("bass", {}).get("notes", [])
    chk("bass_note_f1", note_f1(truth["bass"], est_bass))
    chk("chord_accuracy", chord_accuracy(truth["chords"], result.get("chords", [])))
    chk("beat_f", beat_f(truth["beats"], result.get("beats", [])))
    chk("downbeat_f", beat_f(truth["downbeats"], result.get("downbeats", [])))
    meter = result.get("meter")
    bpb = meter.get("beats_per_bar") if isinstance(meter, dict) else meter  # contract v2: dict; old: int
    chk("meter_correct", float(bpb == truth["meter"]))
    bar = sc.meter * 60.0 / sc.tempo
    ref_b = [s["t"] for s in truth["sections"] if s["t"] > 0]
    est_b = [s["t"] for s in result.get("sections", [])]
    chk("section_boundary_hit", boundary_hit(ref_b, est_b, bar))
    if name == "pop_C_4_4":  # Task 6 acceptance
        assert boundary_hit(ref_b, est_b, bar) >= 0.66
        assert "".join(s["label"].rstrip("\u2032") for s in result.get("sections", [])) == "ABA"
    chk("seconds_per_audio_minute", secs / (dur / 60.0), True)
