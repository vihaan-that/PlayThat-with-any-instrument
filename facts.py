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
BAR_CHOICES = METER_CHOICES[1:]   # for decoding: a "bar of 2" was half a bar of 4 on 6 of 7 labelled recordings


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


def redecode(activations: np.ndarray, fps: int = 50, choices=BAR_CHOICES, min_bpm=55.0, steadiness=100):
    """madmom DBN downbeat decoding of Beat This! activations (T x 2: beat-not-downbeat,
    downbeat) with one bar length per candidate in `choices`; madmom keeps the HMM with the
    best log-probability. Returns (beats, downbeats, beats_per_bar), or None without madmom."""
    try:
        from madmom.features.downbeats import DBNDownBeatTrackingProcessor
    except ImportError:
        return None
    dbn = DBNDownBeatTrackingProcessor(beats_per_bar=list(choices), min_bpm=min_bpm, max_bpm=215.0,
                                       fps=fps, transition_lambda=steadiness)
    out = dbn(np.asarray(activations, dtype=float))
    if not len(out):
        return None
    beats = out[:, 0].astype(float)
    downbeats = out[out[:, 1] == 1][:, 0].astype(float)
    return beats, downbeats, int(out[:, 1].max())


def comfortable_speed(beats, downbeats, slow=75, fast=160):
    """Count at a speed people tap to: over `fast` every other beat, under `slow` twice as many (bars of 4 only:
    a slow 3 may be a dotted beat). The bars change with the beats, so a 4/4 song stays 4/4. -> (beats, downbeats)"""
    b, d = np.asarray(beats, float), np.asarray(downbeats, float)
    if len(b) < 8 or len(d) < 3 or meter_from(b, d) != 4:
        return b, d
    gap = float(np.median(np.diff(b)))
    if 60 / gap > fast:
        d = d[::2]
        on = [np.sum(np.abs(b[k::2][:, None] - d).min(axis=0) < gap / 4) for k in (0, 1)]
        return b[int(np.argmax(on))::2], d
    if 60 / gap < slow:
        half = lambda x: np.sort(np.r_[x, (x[:-1] + x[1:]) / 2])
        b = half(b)
        mids = (d[:-1] + d[1:]) / 2
        return b, np.sort(np.r_[d, [b[np.argmin(np.abs(b - m))] for m in mids]])
    return b, d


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


def key_name(tonic: int, mode: str) -> str:
    """(1, "major") -> "Db major", (8, "minor") -> "G# minor": the spelling musicians use."""
    names = {"major": {1: "Db"}, "minor": {8: "G#"}}[mode]
    return f"{names.get(tonic, NAMES[tonic])} {mode}"


def spell_chord(name: str, key: str) -> str:
    """The same chord, root and slash bass spelled as the key does: A#m in F major -> Bbm."""
    if not name or name == "N":
        return name
    fifths = lambda n: "FCGDAEB".index(n[0]) - 1 + 7 * (n[1:].count("#") - n[1:].count("b"))   # C = 0, G = 1, F = -1
    tonic, mode = key.split()
    home = fifths(tonic) - (3 if mode == "minor" else 0)
    low = max(-6, min(home - (3 if mode == "minor" else 5), -1))       # Gb..F to F..A#: no Cb or E#

    def spell(n):
        k = low + (fifths(n) - low) % 12
        return "FCGDAEB"[(k + 1) % 7] + ("#" if k > 5 else "b" if k < -1 else "")
    main, _, bass = name.partition("/")
    r = 2 if main[1:2] in ("#", "b") else 1
    return spell(main[:r]) + main[r:] + (f"/{spell(bass)}" if bass else "")


_DEGREES = ["1", "b2", "2", "b3", "3", "4", "#4", "5", "b6", "6", "b7", "7"]
_NUMERALS = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"]


def tonic_pc(key: str) -> int:
    n = key.split()[0]
    return ("C D EF G A B".index(n[0]) + n.count("#") - n.count("b")) % 12


def degree(p: float, key: str) -> str:
    """The note `p` (midi) counted from home: "1", "b3", "5"..."""
    return _DEGREES[(int(round(p)) - tonic_pc(key)) % 12]


def roman(name: str, key: str) -> str:
    """The chord counted from home, small letters for minor: Eb in C minor -> bIII, G#m7 in F# major -> ii7."""
    import chords
    if name in ("N", "X", ""):
        return "N"
    root, kind, _ = chords._split_name(name)
    num = _NUMERALS[(root - tonic_pc(key)) % 12]
    if kind == "dim":
        return num.lower() + "°"
    small = kind.startswith("m") and not kind.startswith("maj")
    return num.lower() + kind[1:] if small else num + kind


def home_hz(key: str, cents: float) -> float:
    """Home (Sa) in the octave from C3, in a recording `cents` off concert pitch."""
    return round(440 * 2 ** ((48 + tonic_pc(key) - 69 + cents / 100) / 12), 2)


def settle_home(key: str, heard: float | None) -> str:
    """A key and its relative (Eb major, C minor) are made of the same notes, so counting notes can confuse them; the
    drone tells which one is home. `heard` = the home note found by ear, in midi; any other note changes nothing."""
    tonic, minor = tonic_pc(key), key.endswith("minor")
    other = (tonic + (3 if minor else -3)) % 12
    return key_name(other, "major" if minor else "minor") if heard is not None and int(round(heard)) % 12 == other else key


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
                best, name = r, key_name(tonic, mode)
    return name, round(float(np.clip(best, 0.0, 1.0)), 2)


# --------------------------------------------------------------------------- sections
PRIME = "′"  # A′


def first_appearance(clusters) -> list[str]:
    """Cluster ids -> letters in order of first appearance: [2, 2, 0, 0, 2] -> A A B B A."""
    names: dict = {}
    for c in clusters:
        names.setdefault(c, chr(ord("A") + len(names)))
    return [names[c] for c in clusters]


def segments_of(labels) -> list[tuple[int, int, object]]:
    """Runs of equal labels -> [(first index, end index exclusive, label)]."""
    out = []
    for i, x in enumerate(labels):
        if out and out[-1][2] == x:
            out[-1] = (out[-1][0], i + 1, x)
        else:
            out.append((i, i + 1, x))
    return out


def merge_short(labels, min_bars: int = 4) -> list:
    """Absorb runs shorter than `min_bars` into a neighbour (the longer one; the previous on
    a tie), shortest first, until every run is long enough or only one run is left."""
    labels = list(labels)
    while True:
        segs = segments_of(labels)
        short = [s for s in segs if s[1] - s[0] < min_bars]
        if not short or len(segs) == 1:
            return labels
        a, b, _ = min(short, key=lambda s: (s[1] - s[0], s[0]))
        i = next(k for k, s in enumerate(segs) if s[0] == a)
        prev = segs[i - 1] if i > 0 else None
        nxt = segs[i + 1] if i + 1 < len(segs) else None
        pick = prev if nxt is None or (prev is not None and prev[1] - prev[0] >= nxt[1] - nxt[0]) else nxt
        labels[a:b] = [pick[2]] * (b - a)


def _bar_features(wav, downbeats):
    """Bar-synchronous chroma_cqt + 13 MFCC (each dimension standardised) -> (bars x 25), bar start times."""
    import librosa
    sr, hop = 22050, 512
    y, _ = librosa.load(str(wav), sr=sr, mono=True)
    dur = len(y) / sr
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=hop, n_mfcc=13)
    n = min(chroma.shape[1], mfcc.shape[1])
    starts = [float(t) for t in sorted(downbeats) if 0 <= t < dur]
    frames = librosa.util.fix_frames(librosa.time_to_frames(starts, sr=sr, hop_length=hop), x_min=0, x_max=n)
    feats = np.vstack([librosa.util.sync(chroma[:, :n], frames, aggregate=np.median),
                       librosa.util.sync(mfcc[:, :n], frames, aggregate=np.mean)]).T
    times = librosa.frames_to_time(frames, sr=sr, hop_length=hop)
    if starts and times[0] < starts[0] - 0.05:  # drop the pickup before the first downbeat
        feats, times = feats[1:], times[1:]
    feats, times = feats[:len(starts)], np.asarray(starts[:len(feats)])
    feats = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-9)
    return feats, times, dur


def cluster_bars(feats: np.ndarray, kmin: int = 2, kmax: int = 5) -> tuple[np.ndarray, float]:
    """Laplacian segmentation (McFee & Ellis 2014) on bar features. Returns (cluster per bar, conf)."""
    import librosa
    import scipy.linalg
    import scipy.sparse.csgraph
    from sklearn.cluster import KMeans
    n = len(feats)
    if n < 2 * kmin:
        return np.zeros(n, int), 0.0
    R = librosa.segment.recurrence_matrix(feats.T, mode="affinity", width=2, sym=True,
                                          k=max(2, min(n - 3, 2 * int(np.ceil(np.sqrt(n))))))
    dist = np.sum(np.diff(feats, axis=0) ** 2, axis=1)
    sim = np.exp(-dist / (np.median(dist) + 1e-9))
    R_path = np.diag(sim, 1) + np.diag(sim, -1)
    deg_path, deg_rec = R_path.sum(axis=1), R.sum(axis=1)
    mu = deg_path.dot(deg_path + deg_rec) / (np.sum((deg_path + deg_rec) ** 2) + 1e-9)
    A = mu * R + (1 - mu) * R_path
    L = scipy.sparse.csgraph.laplacian(A, normed=True)
    evals, evecs = scipy.linalg.eigh(L)
    kmax = min(kmax, n // 2)
    gaps = {k: evals[k] - evals[k - 1] for k in range(kmin, kmax + 1)}
    k = max(gaps, key=gaps.get)
    cnorm = np.cumsum(evecs ** 2, axis=1) ** 0.5
    X = evecs[:, :k] / (cnorm[:, k - 1:k] + 1e-9)
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
    conf = float(np.clip(gaps[k] / (evals[k] + 1e-9), 0.0, 1.0))
    return labels, conf


def _prime_marks(feats, bar_labels: list[str]) -> list[bool]:
    """Per segment: True when a repeat differs from the label's first instance by more than
    the 75th percentile of within-label bar distances."""
    segs = segments_of(bar_labels)
    first: dict[str, tuple[int, int]] = {}
    out = []
    for a, b, lab in segs:
        if lab not in first:
            first[lab] = (a, b)
            out.append(False)
            continue
        fa, fb = first[lab]
        m = min(b - a, fb - fa)
        d = np.linalg.norm(feats[a:a + m] - feats[fa:fa + m], axis=1).mean()
        idx = [i for i, x in enumerate(bar_labels) if x == lab]
        within = [np.linalg.norm(feats[i] - feats[j]) for ii, i in enumerate(idx) for j in idx[ii + 1:]]
        out.append(bool(within) and d > np.percentile(within, 75))
    return out


def shortest_part(bars: int, least: int = 4) -> int:
    """Bars a part must last: 1/24 of the song, so a six-minute song is not told in scraps of 4 bars.
    (Iron Man 16 -> 12 parts, Nagumomu 18 -> 9; no change on the 5 songs with labelled parts.)"""
    return max(least, round(bars / 24))


def sections(wav, downbeats: list[float], min_bars: int = 4) -> list[dict]:
    """[{t, d, label, conf}] song sections (A, B, A′ ...) on the bar grid; times as `downbeats`.
    The first section starts at 0 and the last ends at the end of the audio."""
    feats, starts, dur = _bar_features(wav, downbeats)
    if len(feats) < 2 * min_bars:
        return [{"t": 0.0, "d": round(dur, 3), "label": "A", "conf": 0.0}] if dur > 0 else []
    clusters, conf = cluster_bars(feats)
    bar_labels = first_appearance(merge_short(clusters, shortest_part(len(feats), min_bars)))
    bar_labels = first_appearance(bar_labels)  # re-letter after merging
    segs = segments_of(bar_labels)
    primes = _prime_marks(feats, bar_labels)
    out = []
    for (a, b, lab), prime in zip(segs, primes):
        t0 = 0.0 if a == 0 else float(starts[a])
        t1 = float(starts[b]) if b < len(starts) else dur
        out.append({"t": round(t0, 3), "d": round(t1 - t0, 3), "label": lab + (PRIME if prime else ""),
                    "conf": round(conf, 2)})
    return out
