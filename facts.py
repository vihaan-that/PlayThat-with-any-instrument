"""Song facts derived from the beat grid and the transcribed notes: meter, key, sections.

Every function here is pure (arrays in, plain Python out) except `sections`, which reads audio.
Times are whatever the caller passes in; pipeline.run passes clip-relative times and shifts.
"""
from __future__ import annotations

import numpy as np

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]  # same spelling as pipeline.py

# Krumhansl-Kessler key profiles
_KS_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


# --------------------------------------------------------------------------- meter
def beats_per_bar(beats, downbeats) -> list[int]:
    """Number of beats inside each bar [downbeat_i, downbeat_i+1)."""
    b = np.asarray(sorted(beats), float)
    d = np.asarray(sorted(downbeats), float)
    if len(d) < 2 or len(b) < 2:
        return []
    tol = 0.25 * float(np.median(np.diff(b)))  # a beat a hair before the downbeat belongs to the new bar
    return [int(np.sum((b >= d0 - tol) & (b < d1 - tol))) for d0, d1 in zip(d[:-1], d[1:])]


def meter_from(beats, downbeats) -> int:
    """The median count of beats per bar, rounded to 3 or 4 (4 when there are no bars)."""
    counts = beats_per_bar(beats, downbeats)
    if not counts:
        return 4
    return 3 if float(np.median(counts)) < 3.5 else 4


METER_CHOICES = (2, 3, 4, 5, 6, 7, 8, 9)


def meter_label(beats_per_bar: int, compound: bool) -> str:
    """(3, True) -> "9/8", (5, False) -> "5/4", (2, True) -> "6/8"."""
    return f"{3 * beats_per_bar}/8" if compound else f"{beats_per_bar}/4"


def parse_meter_label(label: str) -> tuple[int, bool]:
    """Inverse of meter_label: "9/8" -> (3, True), "7/8" -> (7, False), "5/4" -> (5, False).
    An x/8 numerator divisible by 3 (6, 9, 12) is compound; other x/8 meters count eighths."""
    num, den = (int(x) for x in label.strip().split("/"))
    if num < 1 or den not in (2, 4, 8, 16):
        raise ValueError(f"bad meter {label!r}")
    if den == 8 and num % 3 == 0 and num > 3:
        return num // 3, True
    return num, False


def needs_redecode(beats, downbeats) -> bool:
    """True when the bars are not cleanly 3 or 4 beats long: the median count is something
    else, or the counts spread (IQR > 0.5 beat)."""
    counts = beats_per_bar(beats, downbeats)
    if len(counts) < 2:
        return False
    q1, med, q3 = np.percentile(counts, [25, 50, 75])
    return med not in (3, 4) or (q3 - q1) > 0.5


def redecode(activations: np.ndarray, fps: int = 50, choices=METER_CHOICES):
    """madmom DBN downbeat decoding of Beat This! activations (T x 2: beat-not-downbeat,
    downbeat) with one bar length per candidate in `choices`; madmom keeps the HMM with the
    best log-probability. Returns (beats, downbeats, beats_per_bar), or None without madmom."""
    try:
        from madmom.features.downbeats import DBNDownBeatTrackingProcessor
    except ImportError:
        return None
    dbn = DBNDownBeatTrackingProcessor(beats_per_bar=list(choices), min_bpm=55.0, max_bpm=215.0,
                                       fps=fps, transition_lambda=100)
    out = dbn(np.asarray(activations, dtype=float))
    if not len(out):
        return None
    beats = out[:, 0].astype(float)
    downbeats = out[out[:, 1] == 1][:, 0].astype(float)
    return beats, downbeats, int(out[:, 1].max())


def onsets_per_beat(beats, onsets) -> list[int]:
    b = np.asarray(sorted(beats), float)
    o = np.asarray(sorted(onsets), float)
    if len(b) < 2:
        return []
    tol = 0.08 * float(np.median(np.diff(b)))
    return [int(np.sum((o >= b0 - tol) & (o < b1 - tol))) for b0, b1 in zip(b[:-1], b[1:])]


def is_compound(beats, onsets) -> bool:
    """Each beat splits in three: the median number of onsets per beat is about 3, or the
    off-beat onsets sit at 1/3 and 2/3 of the beat more often than at 1/2 (and 1/4, 3/4)."""
    counts = onsets_per_beat(beats, onsets)
    if not counts or np.median(counts) < 2:
        return False
    b = np.asarray(sorted(beats), float)
    o = np.asarray(sorted(onsets), float)
    o = o[(o >= b[0]) & (o < b[-1])]
    i = np.clip(np.searchsorted(b, o, side="right") - 1, 0, len(b) - 2)
    phase = (o - b[i]) / (b[i + 1] - b[i])
    near = lambda c: np.sum(np.abs(phase - c) < 0.06)
    triple = near(1 / 3) + near(2 / 3)
    duple = near(0.5) + near(0.25) + near(0.75)
    if triple + duple < 0.5 * len(counts):
        return 2.5 <= float(np.median(counts)) <= 3.5
    return bool(triple > duple)


def estimate_meter(beats, downbeats, onsets) -> dict:
    """{"beats_per_bar", "compound", "label", "conf"} from the bar grid and the onsets."""
    counts = beats_per_bar(beats, downbeats)
    if counts:
        vals, n = np.unique(counts, return_counts=True)
        bpb = int(vals[np.argmax(n)])
        bpb = bpb if bpb in METER_CHOICES else meter_from(beats, downbeats)
        conf = round(float(np.mean(np.asarray(counts) == bpb)), 2)
    else:
        bpb, conf = 4, 0.0
    compound = is_compound(beats, onsets)
    return {"beats_per_bar": bpb, "compound": compound, "label": meter_label(bpb, compound), "conf": conf}


def downbeats_for(beats, old_downbeats, beats_per_bar: int) -> list[float]:
    """Every `beats_per_bar`-th beat, starting at the phase that keeps most of the old downbeats."""
    b = np.asarray(sorted(beats), float)
    if not len(b):
        return []
    old = np.asarray(sorted(old_downbeats), float)
    tol = 0.25 * (float(np.median(np.diff(b))) if len(b) > 1 else 0.5)

    def hits(ph):
        cand = b[ph::beats_per_bar]
        if not len(old):
            return (ph == 0, 0)
        # most old downbeats kept; on a tie, the bar that starts where the song's first bar did
        return (sum(np.any(np.abs(old - c) < tol) for c in cand), np.any(np.abs(cand - old[0]) < tol))
    best = max(range(min(beats_per_bar, len(b))), key=hits)
    return [float(x) for x in b[best::beats_per_bar]]


# --------------------------------------------------------------------------- key
def _chord_pcs(name: str) -> list[int]:
    """Pitch classes of a chord name (C, Cm, C7, Cmaj7, Cm7, Csus2/4, Cdim, Caug, C5, C/E)."""
    if not name or name == "N":
        return []
    base, _, bass = name.partition("/")
    r = 2 if len(base) > 1 and base[1] in "#b" else 1
    try:
        root = (NAMES.index(base[:r]) if base[:r] in NAMES
                else {"Db": 1, "D#": 3, "Gb": 6, "G#": 8, "A#": 10, "Cb": 11, "E#": 5, "Fb": 4, "B#": 0}[base[:r]])
    except KeyError:
        return []
    q = base[r:]
    iv = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10),
          "sus2": (0, 2, 7), "sus4": (0, 5, 7), "dim": (0, 3, 6), "aug": (0, 4, 8), "5": (0, 7)}.get(q, (0, 4, 7))
    return [(root + i) % 12 for i in iv]


def pitch_class_histogram(notes: list[dict], chords: list[dict] | None = None) -> np.ndarray:
    """Duration-weighted 12-bin histogram of the notes (plus chord tones, weighted by chord length)."""
    h = np.zeros(12)
    for n in notes or []:
        h[int(n["p"]) % 12] += max(0.0, float(n.get("d", 0.0)))
    for c in chords or []:
        for pc in _chord_pcs(c.get("name", "")):
            h[pc] += max(0.0, float(c.get("d", 0.0)))
    return h


def estimate_key(notes: list[dict], chords: list[dict]) -> tuple[str, float]:
    """Krumhansl profile on a duration-weighted pitch-class histogram -> ("D minor", 0.81).

    The confidence is the winning profile correlation, clipped to 0..1."""
    h = pitch_class_histogram(notes, chords)
    if h.sum() <= 0:
        return "C major", 0.0
    best, name = -2.0, "C major"
    for tonic in range(12):
        for prof, mode in ((_KS_MAJ, "major"), (_KS_MIN, "minor")):
            r = float(np.corrcoef(h, np.roll(prof, tonic))[0, 1])
            if r > best:
                best, name = r, f"{NAMES[tonic]} {mode}"
    return name, round(float(np.clip(best, 0.0, 1.0)), 2)
