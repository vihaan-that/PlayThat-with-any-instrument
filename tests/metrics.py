"""Evaluation metrics shared by the unit, synthetic, real-song and dataset tests.

Notes are dicts {t, d, p, a?} (seconds, seconds, MIDI pitch, amplitude); chords are {t, d, name}.
"""
import re

import numpy as np
import mir_eval
from mir_eval.chord import pitch_class_to_semitone


# ---------------------------------------------------------------- notes
def _arrays(notes, octave_free=False):
    if not notes:
        return np.zeros((0, 2)), np.zeros(0)
    iv = np.array([[n["t"], n["t"] + max(n["d"], 1e-3)] for n in notes], dtype=float)
    p = np.array([n["p"] for n in notes], dtype=float)
    if octave_free:
        p = p % 12 + 60
    return iv, mir_eval.util.midi_to_hz(p)


def note_f1(ref: list[dict], est: list[dict], octave_free=False) -> float:
    """Note F1: onset within 50 ms, pitch within 50 cents, offsets ignored."""
    if not ref and not est:
        return 1.0
    if not ref or not est:
        return 0.0
    ri, rp = _arrays(ref, octave_free)
    ei, ep = _arrays(est, octave_free)
    _, _, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ri, rp, ei, ep, onset_tolerance=0.05, pitch_tolerance=50.0, offset_ratio=None)
    return float(f)


def coverage_of(notes, active_windows: list[tuple[float, float]]) -> float:
    """Share of the active windows' total duration during which at least one note sounds."""
    total = sum(b - a for a, b in active_windows)
    if total <= 0:
        return 0.0
    spans = sorted((n["t"], n["t"] + n["d"]) for n in notes)
    merged: list[list[float]] = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    covered = sum(max(0.0, min(b, wb) - max(a, wa)) for wa, wb in active_windows for a, b in merged)
    return covered / total


# ---------------------------------------------------------------- chords
_CHORD_RE = re.compile(r"^([A-G][#b]?)(.*?)(?:/[^/]+)?$")


_HARTE = {"maj": "", "min": "m", "min7": "m7", "maj7": "maj7", "hdim7": "m7b5", "min6": "m6",
          "maj6": "6", "min9": "m9", "maj9": "maj9"}


def parse_chord(name: str):
    """-> (root pitch class 0-11, kind, extension) or None for "N"/unparseable.

    kind is one of maj, min, dim, sus, pow; extension is what follows (e.g. "7", "maj7", "sus4")."""
    name = name.strip()
    if name in ("N", "X", ""):
        return None
    if ":" in name:  # Harte notation: root:quality[/bass-interval]
        root, q = name.split(":", 1)
        q = q.split("/")[0]
        name = root + _HARTE.get(q, q)
    m = _CHORD_RE.match(name)
    if not m:
        return None
    root, s = pitch_class_to_semitone(m.group(1)), m.group(2)
    if s.startswith(("maj", "M")):
        return root, "maj", "maj" + s.lstrip("majM")
    if s.startswith(("m7b5", "ø")):
        return root, "dim", "ø7"
    if s.startswith(("dim", "°")):
        return root, "dim", "7" if "7" in s else ""
    if s.startswith(("min", "m")):
        return root, "min", s[3:] if s.startswith("min") else s[1:]
    if s.startswith("sus"):
        return root, "sus", s
    if s.startswith("5"):
        return root, "pow", "5"
    return root, "maj", s  # "", "7", "9", "6", "aug" ...


def chord_accuracy(ref: list[dict], est: list[dict], hop=0.1) -> float:
    """Share of time frames (ref "N" frames ignored) whose root and quality (maj/min/dim/sus/pow) match."""
    def label_at(chords, t):
        for c in chords:
            if c["t"] <= t < c["t"] + c["d"]:
                return parse_chord(c["name"])
        return None

    if not ref:
        return 0.0
    end = max(c["t"] + c["d"] for c in ref)
    hit = tot = 0
    for t in np.arange(hop / 2, end, hop):
        r = label_at(ref, t)
        if r is None:
            continue
        e = label_at(est, t)
        tot += 1
        hit += e is not None and e[:2] == r[:2]
    return hit / tot if tot else 0.0


_MAJ = {0: "I", 1: "bII", 2: "II", 3: "bIII", 4: "III", 5: "IV", 6: "bV", 7: "V", 8: "bVI", 9: "VI", 10: "bVII", 11: "VII"}
_MIN = {0: "I", 1: "bII", 2: "II", 3: "III", 4: "#III", 5: "IV", 6: "bV", 7: "V", 8: "VI", 9: "#VI", 10: "VII", 11: "#VII"}


def roman(name: str, key: str) -> str:
    """Roman numeral of chord `name` in `key` ("C major", "A minor"), e.g. roman("Am", "C major") == "vi"."""
    tonic_name, mode = key.split()
    tonic = pitch_class_to_semitone(tonic_name)
    parsed = parse_chord(name)
    if parsed is None:
        return "N"
    root, kind, ext = parsed
    deg = (_MIN if mode.lower().startswith("min") else _MAJ)[(root - tonic) % 12]
    if kind in ("min", "dim"):
        deg = deg.lower()
    return deg + ("°" if kind == "dim" and ext != "ø7" else "") + ext


# ---------------------------------------------------------------- beats, boundaries, words
def beat_f(ref: list[float], est: list[float]) -> float:
    if len(ref) == 0 or len(est) == 0:
        return 0.0
    return float(mir_eval.beat.f_measure(np.asarray(ref, float), np.asarray(est, float)))


def boundary_hit(ref: list[float], est: list[float], tol: float) -> float:
    """Share of reference boundaries with an estimated boundary within `tol` seconds."""
    if not len(ref):
        return 0.0
    e = np.asarray(est, float)
    if not e.size:
        return 0.0
    return float(np.mean([np.min(np.abs(e - r)) <= tol for r in ref]))


def wer(ref: str, hyp: str) -> float:
    """Word error rate (word-level Levenshtein / reference length)."""
    r, h = ref.split(), hyp.split()
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[-1] / len(r)
