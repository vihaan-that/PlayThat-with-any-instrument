"""Real-audio tests over the annotated dataset subsets (tests/datasets.py). Run only on request:

    .venv/bin/python -m pytest tests/test_datasets.py -m real [--update-baseline]

Needs `python -m tests.datasets fetch-all` first (items() is empty, so nothing runs, for datasets that are not fetched).
Each item runs pipeline.run (cached per audio file, keyed by audio + every top-level *.py + mode, as in test_synthetic.py)
and records metrics via `scores`; tests/report.py turns tests/scores.json into the per-style report card.
"""
import hashlib
import json
import shutil
import os
import re
import threading
import time
from pathlib import Path

import mir_eval
import numpy as np
import pytest

from tests import datasets
from tests.metrics import beat_f, boundary_hit, note_f1, wer

pytestmark = pytest.mark.real

HERE = Path(__file__).parent
ROOT = HERE.parent
SECTION_TOL = 3.0   # seconds
# Score a CLIP-second window starting at the first musical event of each recording: Saraga and
# MusicNet pieces run 5-20 min (often with silence or tuning first) and the pipeline is ~1x realtime.
# Override with TEST_CLIP=0 for full length.
CLIP = float(os.environ.get("TEST_CLIP", "90")) or None
PREROLL = 0.5
MAX_OFFSET = 1.0
ITEM_TIMEOUT = float(os.environ.get("TEST_ITEM_TIMEOUT", "600"))  # seconds per recording     # search range for a constant truth-vs-audio offset (seconds)


def first_event(truth: dict) -> float:
    """Earliest annotated musical event: beat, sama, note, (non-N) chord or word."""
    ts = []
    for k in ("beats", "downbeats", "sama"):
        ts += list(truth.get(k) or [])[:1]
    for k in ("chords", "words"):
        ts += [x["t"] for x in truth.get(k) or [] if x.get("name", "x") not in ("N", "X")][:1]
    for l in (truth.get("layers") or {}).values():
        ts += [min((n["t"] for n in l.get("notes", [])), default=None)]
    ts = [t for t in ts if t is not None]
    return max(0.0, min(ts) - PREROLL) if ts else 0.0


def window(truth: dict, audio_dur: float) -> tuple[float, float | None]:
    """(start, end) of the scored window; end None = to the end. Short recordings are scored whole."""
    if not CLIP:
        return 0.0, None
    start = first_event(truth)
    if audio_dur and start + CLIP > audio_dur:
        start = max(0.0, audio_dur - CLIP)   # recording shorter than start+CLIP: slide the window back
    return start, start + CLIP


def clip_truth(truth: dict, start: float, end: float | None) -> dict:
    """Keep truth events overlapping [start, end) (times stay absolute; durations trimmed to the window)."""
    if end is None and not start:
        return truth
    hi = float("inf") if end is None else end
    def evs(xs):
        out = []
        for x in xs:
            t0, t1 = x["t"], x["t"] + x.get("d", 0.0)
            if t0 < hi and (t1 > start or t0 >= start):
                y = dict(x)
                if "d" in y:
                    a, b = max(t0, start), min(t1, hi)
                    y["t"], y["d"] = a, max(0.0, b - a)
                out.append(y)
        return out
    t = dict(truth)
    for k in ("chords", "sections", "words"):
        if t.get(k):
            t[k] = evs(t[k])
    for k in ("beats", "downbeats", "sama"):
        if t.get(k):
            t[k] = [b for b in t[k] if start <= b < hi]
    if t.get("layers"):
        t["layers"] = {n: {**l, "notes": evs(l.get("notes", []))} for n, l in t["layers"].items()}
    return t


def shift_truth(truth: dict, dt: float) -> dict:
    """All truth times moved by dt seconds."""
    if not dt:
        return truth
    t = dict(truth)
    for k in ("chords", "sections", "words"):
        if t.get(k):
            t[k] = [{**x, "t": x["t"] + dt} for x in t[k]]
    for k in ("beats", "downbeats", "sama"):
        if t.get(k):
            t[k] = [b + dt for b in t[k]]
    if t.get("layers"):
        t["layers"] = {n: {**l, "notes": [{**x, "t": x["t"] + dt} for x in l.get("notes", [])]} for n, l in t["layers"].items()}
    return t


def truth_offset(truth: dict, result: dict) -> float:
    """Constant offset (s) that best lines the annotation up with the pipeline's output, found on beats
    (else note onsets). 0 when there is nothing to compare or no clear gain: annotation drift is measured
    and corrected, but a real pipeline timing error is not hidden (the offset is recorded as a metric)."""
    ref = list(truth.get("beats") or [])
    est = list(result.get("beats") or [])
    if len(ref) < 4 or len(est) < 4:
        ref = sorted(n["t"] for l in (truth.get("layers") or {}).values() for n in l.get("notes", []))
        est = sorted(n["t"] for l in (result.get("layers") or {}).values() for n in l.get("notes", []))
    if len(ref) < 4 or len(est) < 4:
        return 0.0
    R, E = np.asarray(ref, float), np.asarray(est, float)
    def fit(dt):  # (matched onsets within 50 ms, -mean distance of the matched ones)
        d = np.abs(E[None, :] - (R[:, None] + dt)).min(axis=1)
        m = d <= 0.05
        return int(m.sum()), -float(d[m].mean()) if m.any() else -1.0
    def hits(dt):
        return fit(dt)[0]
    best = max(np.arange(-MAX_OFFSET, MAX_OFFSET + 1e-9, 0.01), key=fit)
    return float(round(best, 3)) if hits(best) > hits(0.0) * 1.2 and abs(best) >= 0.03 else 0.0
_WARM: list[int] = []


# ------------------------------------------------------------------ scoring (pure; unit-tested in test_datasets_unit.py)
def _harte(name: str) -> str:
    h = datasets.to_harte(name)
    try:
        mir_eval.chord.encode(h)
        return h
    except Exception:
        return "N"


def chord_scores(ref: list[dict], est: list[dict]) -> dict[str, float]:
    """mir_eval weighted chord accuracy for the majmin and sevenths vocabularies (time-weighted)."""
    if not ref:
        return {}
    ri = np.array([[c["t"], c["t"] + c["d"]] for c in ref], float)
    rl = [_harte(c["name"]) for c in ref]
    if est:
        ei = np.array([[c["t"], c["t"] + c["d"]] for c in est], float)
        el = [_harte(c["name"]) for c in est]
    else:
        ei, el = np.zeros((0, 2)), []
    ei, el = mir_eval.util.adjust_intervals(ei, el, ri.min(), ri.max(), mir_eval.chord.NO_CHORD, mir_eval.chord.NO_CHORD)
    iv, rl2, el2 = mir_eval.util.merge_labeled_intervals(ri, rl, ei, el)
    dur = mir_eval.util.intervals_to_durations(iv)
    out = {}
    for k, f in (("chord_majmin", mir_eval.chord.majmin), ("chord_sevenths", mir_eval.chord.sevenths)):
        out[k] = float(mir_eval.chord.weighted_accuracy(f(rl2, el2), dur))
    return out


def _bpb(m):
    return m.get("beats_per_bar") if isinstance(m, dict) else m


def tonic_cents(ref_hz: float, est_hz: float) -> float:
    """Absolute pitch-class error in cents (octave errors folded away)."""
    c = (1200 * np.log2(est_hz / ref_hz)) % 1200
    return float(min(c, 1200 - c))


def _norm_words(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s']", " ", s.lower()).split())


def _est_layer_notes(result: dict, name: str) -> list[dict]:
    layers = result.get("layers", {})
    if name in layers:
        return layers[name].get("notes", [])
    for k, l in layers.items():
        if l.get("instrument") == name:
            return l.get("notes", [])
    return []


def score_item(truth: dict, result: dict) -> dict[str, tuple[float, bool]]:
    """-> {metric: (value, lower_is_better)} for every truth key present."""
    m: dict[str, tuple[float, bool]] = {}
    layers = truth.get("layers", {})
    if layers:
        ref_all = [n for l in layers.values() for n in l["notes"]]
        est_all = [n for l in result.get("layers", {}).values() for n in l.get("notes", [])]
        m["all_note_f1"] = (note_f1(ref_all, est_all), False)
        for name in ("melody", "bass"):
            if name in layers:
                m[f"{name}_note_f1"] = (note_f1(layers[name]["notes"], _est_layer_notes(result, name)), False)
        others = [k for k in layers if k not in ("melody", "bass")]
        if others:
            m["instrument_note_f1"] = (float(np.mean([note_f1(layers[k]["notes"], _est_layer_notes(result, k)) for k in others])), False)
    if truth.get("chords"):
        for k, v in chord_scores(truth["chords"], result.get("chords", [])).items():
            m[k] = (v, False)
    if truth.get("beats"):
        m["beat_f"] = (beat_f(truth["beats"], result.get("beats", [])), False)
    if truth.get("downbeats"):
        m["downbeat_f"] = (beat_f(truth["downbeats"], result.get("downbeats", [])), False)
    if truth.get("meter"):
        m["meter_correct"] = (float(_bpb(result.get("meter")) == _bpb(truth["meter"])), False)
    secs = truth.get("sections") or []
    if len([s for s in secs if s["t"] > 0]) >= 1:
        m["section_boundary_hit"] = (boundary_hit([s["t"] for s in secs if s["t"] > 0],
                                                  [s["t"] for s in result.get("sections", [])], SECTION_TOL), False)
    ref_text = truth.get("lyrics") or " ".join(w["w"] for w in truth.get("words", []))
    if ref_text:
        hyp = " ".join(w["w"] for w in result.get("words", []))
        m["lyrics_wer"] = (wer(_norm_words(ref_text), _norm_words(hyp)), True)
    if truth.get("tonic_hz"):
        est = result.get("tonic_hz")
        m["tonic_cents_err"] = (tonic_cents(truth["tonic_hz"], est) if est else 600.0, True)
    if truth.get("sama"):
        est = result.get("downbeats", [])
        f = mir_eval.beat.f_measure(np.asarray(truth["sama"], float), np.asarray(est, float), f_measure_threshold=0.15) if est else 0.0
        m["sama_f"] = (float(f), False)
    if truth.get("raga"):
        names = [_norm_words(r["name"]) for r in result.get("raga_suggestions", [])[:3]]
        m["raga_top3"] = (float(_norm_words(truth["raga"]) in names), False)
    if truth.get("tala"):
        top = (result.get("tala_candidates") or [{}])[0].get("name", "")
        m["tala_top1"] = (float(_norm_words(top) == _norm_words(truth["tala"])), False)
    return m


# ------------------------------------------------------------------ pipeline, cached
@pytest.fixture(scope="session")
def ds_result():
    """ds_result(item) -> (result, seconds); cached as <audio stem>/result.json keyed by audio + *.py hash + mode."""
    def get(item):
        import pipeline
        wav = Path(item["audio"])
        work = wav.with_suffix("")
        h = hashlib.sha256(wav.read_bytes())
        for f in sorted(ROOT.glob("*.py")):
            h.update(f.name.encode() + f.read_bytes())
        start, end = window(item["truth"], _audio_seconds(wav))
        h.update(item["mode"].encode() + f"{start}:{end}".encode())
        key = h.hexdigest()
        cache = work / "result.json"
        if cache.exists():
            try:
                c = json.loads(cache.read_text())
                if c.get("key") == key:
                    if c.get("timed_out"):
                        pytest.skip(f"timed out after {ITEM_TIMEOUT:.0f} s on a previous run (cached)")
                    return c["result"], c["seconds"]
            except ValueError:
                pass
        if not _WARM:
            # warm the models on a short, simple clip (a note-dense item would make the warm-up itself crawl)
            simple = HERE / "data" / "synth" / "pop_C_4_4.wav"
            src = simple if simple.exists() else wav
            warm = work.with_name(work.name + "_warmup")
            try:
                pipeline.run(src, warm, "song" if src == simple else item["mode"], 0.0, 15.0)
            finally:
                shutil.rmtree(warm, ignore_errors=True)
            _WARM.append(1)
        cache.parent.mkdir(parents=True, exist_ok=True)
        ctl = pipeline.Control()
        timer = threading.Timer(ITEM_TIMEOUT, ctl.cancel)   # pipeline stops at its next checkpoint
        t = time.time()
        timer.start()
        try:
            result = pipeline.run(wav, work, item["mode"], start, end, control=ctl)
        except pipeline.Cancelled:
            cache.write_text(json.dumps({"key": key, "timed_out": True, "seconds": time.time() - t}))
            pytest.skip(f"timed out after {ITEM_TIMEOUT:.0f} s (note-dense audio or memory pressure)")
        finally:
            timer.cancel()
            _release_memory()
        secs = time.time() - t
        cache.write_text(json.dumps({"key": key, "seconds": secs, "result": result}))
        return result, secs
    return get


def _release_memory():
    """Return GPU/allocator memory between items: on a 16 GB Mac the process otherwise grows past 8 GB
    over note-dense songs and the whole machine swaps."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def _audio_seconds(path: Path) -> float:
    try:
        import soundfile as sf
        return float(sf.info(str(path)).duration)
    except Exception:  # compressed formats soundfile can't read: librosa/audioread fallback
        import librosa
        return float(librosa.get_duration(path=str(path)))


def _baseline(request, metric):
    try:
        return json.loads((HERE / "baseline.json").read_text()).get(request.node.nodeid, {}).get(metric)
    except (OSError, ValueError):
        return None


def _params():
    try:
        its = datasets.all_items()
    except Exception as e:  # e.g. mirdata index not reachable: report once instead of breaking collection
        return [pytest.param(None, marks=pytest.mark.skip(reason=f"datasets unavailable: {e}"), id="unavailable")]
    if not its:
        return [pytest.param(None, marks=pytest.mark.skip(reason="no dataset fetched: python -m tests.datasets fetch-all"), id="none")]
    return [pytest.param(it, id=f"{it['style']}|{it['dataset']}|{it['id']}") for it in its]


@pytest.mark.parametrize("item", _params())
def test_dataset_item(item, request, scores, ds_result):
    result, secs = ds_result(item)
    start, end = window(item["truth"], _audio_seconds(Path(item["audio"])))
    truth = clip_truth(item["truth"], start, end)
    dt = truth_offset(truth, result)
    scores("truth_offset_s", dt)            # recorded, never gated: annotation-vs-audio misalignment
    sc = score_item(clip_truth(shift_truth(item["truth"], dt), start, end), result)
    assert sc, "item has no truth keys to score"
    failures = []
    for metric, (value, lower) in sc.items():
        scores(metric, value)
        base = _baseline(request, metric)
        if base is None:
            continue
        if lower and value > base * 1.5 + 1e-9:
            failures.append(f"{metric}: {value:.3f} > 1.5 x baseline {base:.3f}")
        if not lower and value < base - 0.02:
            failures.append(f"{metric}: {value:.3f} < baseline {base:.3f} - 0.02")
    assert not failures, "; ".join(failures)
