"""Large-vocabulary chord recognition for Piano Coach.

Engine: BTC (puar-playground/btc-chord, MIT) when `transformers` + the pinned model are available;
otherwise a librosa chroma + extended-template Viterbi fallback. Both paths then go through the same
post-processing: power chords (guitar/other stem chroma has no third) and slash chords (bass stem
plays a non-root pitch class for most of the chord).

Chord dict: {t, d, name, bass?, conf}. Names: C Cm C7 Cmaj7 Cm7 Csus2 Csus4 Cdim Caug C5 C/E, N.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]  # same spelling as pipeline.py
_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

BTC_REPO = "puar-playground/btc-chord"
BTC_REVISION = "d436f2f664f5107cd987774279b8ce171846e376"  # pinned; see requirements-lock.txt
_BTC = None  # None = not tried yet, False = unavailable, else the loaded model

POWER_THIRD_RATIO = 0.25   # chroma at the 3rd < 0.25 * mean(root, 5th)  ->  power chord
SLASH_FRACTION = 0.60      # bass pc != root for >= 60% of the chord's beats  ->  slash chord

SR = 22050
HOP = 512

# Harte quality -> display suffix (anything outside the app vocabulary collapses to the nearest name)
_QUALITY = {
    "maj": "", "min": "m", "7": "7", "maj7": "maj7", "min7": "m7", "sus2": "sus2", "sus4": "sus4",
    "dim": "dim", "aug": "aug", "5": "5",
    "min6": "m", "maj6": "", "minmaj7": "m", "dim7": "dim", "hdim7": "dim", "9": "7", "maj9": "maj7",
    "min9": "m7", "11": "7", "13": "7", "": "",
}


def _pc(name: str) -> int:
    """Pitch class of a note name such as C, C#, Eb."""
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[name[0]]
    for ch in name[1:]:
        base += 1 if ch == "#" else -1 if ch == "b" else 0
    return base % 12


def _split_name(name: str) -> tuple[int, str, str]:
    """'Ebm/G' -> (root pc, quality suffix, bass part). Root is 1-2 chars."""
    main, _, bass = name.partition("/")
    n = 2 if len(main) > 1 and main[1] in "#b" else 1
    return _pc(main[:n]), main[n:], bass


def simplify_harte(label: str) -> str:
    """Harte label ('C:maj7', 'A:min7', 'A#:min', 'N', 'X') -> display name ('Cmaj7', 'Am7', 'Bbm')."""
    if label in ("N", "X", ""):
        return "N"
    main, _, _slash = label.partition("/")
    root, _, qual = main.partition(":")
    qual = qual.split("(")[0]
    return NAMES[_pc(root)] + _QUALITY.get(qual, "")


# --------------------------------------------------------------------------- rules
def power_chord_name(chroma: np.ndarray) -> str | None:
    """Name `<root>5` if the (12,) chroma is a root+fifth dyad with no third, else None."""
    c = np.asarray(chroma, dtype=float)
    if c.max() <= 0:
        return None
    pair = c + np.roll(c, -7)                       # pair[r] = chroma[r] + chroma[r + 7]
    ok = (c >= 0.4 * c.max()) & (np.roll(c, -7) >= 0.4 * c.max())
    if not ok.any():
        return None
    r = int(np.argmax(np.where(ok, pair, -1)))
    return NAMES[r] + "5" if _third_is_absent(c, r) else None


def _third_is_absent(c: np.ndarray, r: int) -> bool:
    third = max(c[(r + 3) % 12], c[(r + 4) % 12])
    return third < POWER_THIRD_RATIO * (c[r] + c[(r + 7) % 12]) / 2


def apply_power_chord(name: str, chroma: np.ndarray, mix_chroma: np.ndarray | None = None) -> str:
    """Turn a plain major/minor triad into `<root>5` when the third is weak in the guitar/other
    stem chroma AND (if given) in the full-mix chroma."""
    if name == "N":
        return name
    root, qual, _ = _split_name(name)
    if qual not in ("", "m"):
        return name
    c = np.asarray(chroma, dtype=float)
    if c[root] <= 0 or c[(root + 7) % 12] <= 0.2 * c[root] or not _third_is_absent(c, root):
        return name
    if mix_chroma is not None and not _third_is_absent(np.asarray(mix_chroma, dtype=float), root):
        return name
    return NAMES[root] + "5"


def slash_bass(name: str, bass_pcs) -> str:
    """Add `/<bass>` when the bass pitch class differs from the root for >= 60% of the beats.

    `bass_pcs` is one pitch class per beat (negative = silent / unknown, ignored)."""
    pcs = [int(p) for p in bass_pcs if p is not None and p >= 0]
    if name == "N" or not pcs:
        return name
    root, _, bass = _split_name(name)
    off = [p for p in pcs if p != root]
    if bass or len(off) < SLASH_FRACTION * len(pcs) - 1e-9:
        return name
    top = max(set(off), key=off.count)
    return f"{name}/{NAMES[top]}"


# --------------------------------------------------------------------------- BTC
def _load_btc():
    global _BTC
    if _BTC is None:
        try:
            from transformers import AutoModel
            _BTC = AutoModel.from_pretrained(BTC_REPO, revision=BTC_REVISION, trust_remote_code=True,
                                             device="cpu")
        except Exception:
            _BTC = False
    return _BTC or None


def btc_available() -> bool:
    return _load_btc() is not None


def _btc_segments(mix: Path) -> list[tuple[float, float, str]] | None:
    model = _load_btc()
    if model is None:
        return None
    try:
        out = model.predict(str(mix))
    except Exception:
        return None
    return [(float(s["start"]), float(s["end"]), simplify_harte(s["chord"])) for s in out] or None


# --------------------------------------------------------------------------- features
def _stem(stems, *names):
    for n in names:
        if stems and stems.get(n) and Path(stems[n]).exists():
            return Path(stems[n])
    return None


def _beat_bounds(beats, dur: float) -> np.ndarray:
    b = np.asarray(sorted(float(x) for x in beats if 0 <= x < dur), dtype=float)
    if len(b) < 2:
        b = np.arange(0, dur, 0.5)
    return np.unique(np.concatenate([[0.0], b, [dur]]))


def _features(mix: Path, stems, bounds_t: np.ndarray):
    """Per-beat chroma of the mix, of the guitar/other stem, and bass pitch class per beat."""
    import librosa

    y, _ = librosa.load(str(mix), sr=SR, mono=True)
    n_frames = 1 + len(y) // HOP
    fb = librosa.util.fix_frames(librosa.time_to_frames(bounds_t, sr=SR, hop_length=HOP),
                                 x_min=0, x_max=n_frames)

    def chroma_of(sig):
        ch = librosa.feature.chroma_cqt(y=sig, sr=SR, hop_length=HOP, bins_per_octave=36)
        ch = np.pad(ch[:, :n_frames], ((0, 0), (0, max(0, n_frames - ch.shape[1]))))
        return librosa.util.sync(ch, fb, aggregate=np.median)

    mix_ch = chroma_of(y)
    gp = _stem(stems, "guitar", "other")
    gtr_ch = chroma_of(librosa.load(str(gp), sr=SR, mono=True)[0]) if gp else mix_ch

    bp = _stem(stems, "bass")
    if bp is not None:
        yb, _ = librosa.load(str(bp), sr=SR, mono=True)
        bch = librosa.feature.chroma_cqt(y=yb, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C1"),
                                         n_octaves=3, bins_per_octave=36)[:, :n_frames]
        bch = np.pad(bch, ((0, 0), (0, max(0, n_frames - bch.shape[1]))))
        bsync = librosa.util.sync(bch, fb, aggregate=np.median)
        rms = librosa.util.sync(librosa.feature.rms(y=yb, hop_length=HOP)[:, :n_frames], fb,
                                aggregate=np.mean)[0]
    else:  # lowest clearly sounding note of the mix
        cq = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C1"),
                                n_bins=48, bins_per_octave=12))[:, :n_frames]
        peak = cq.max(axis=0)
        loud = peak > 0.05 * (np.percentile(peak, 95) + 1e-9)
        bch = np.zeros((12, n_frames))
        for f in np.nonzero(loud)[0]:
            col = cq[:, f]
            is_peak = (col >= np.r_[0, col[:-1]]) & (col >= np.r_[col[1:], 0])  # skip CQT leakage bins
            idx = np.nonzero(is_peak & (col >= 0.3 * peak[f]))[0]
            if len(idx):
                bch[idx[0] % 12, f] = 1.0
        bsync = librosa.util.sync(bch, fb, aggregate=np.mean)
        rms = librosa.util.sync(np.pad(peak, (0, max(0, n_frames - len(peak))))[None, :n_frames], fb,
                                aggregate=np.mean)[0]
    silent = rms < 0.1 * (np.median(rms) + 1e-9)
    bass_pc = np.where(silent, -1, bsync.argmax(axis=0))
    times = librosa.frames_to_time(fb, sr=SR, hop_length=HOP)
    energy = librosa.util.sync(librosa.feature.rms(y=y, hop_length=HOP)[:, :n_frames], fb,
                               aggregate=np.mean)[0]
    return times, mix_ch, gtr_ch, bass_pc, bsync, energy


# --------------------------------------------------------------------------- librosa fallback
_TEMPLATES = [  # (suffix, intervals, prior: extended chords must beat triads by a margin)
    ("", (0, 4, 7), 0.0), ("m", (0, 3, 7), 0.0), ("7", (0, 4, 7, 10), -0.06),
    ("maj7", (0, 4, 7, 11), -0.06), ("m7", (0, 3, 7, 10), -0.06), ("sus2", (0, 2, 7), -0.08),
    ("sus4", (0, 5, 7), -0.08), ("dim", (0, 3, 6), -0.08), ("aug", (0, 4, 8), -0.10),
]


def _fallback_labels(mix_ch, bsync, energy):
    import librosa

    labels, templ, prior = [], [], []
    for r in range(12):
        for q, iv, p in _TEMPLATES:
            v = np.zeros(12)
            v[[(r + i) % 12 for i in iv]] = 1
            v[r] += 0.3
            templ.append(v / np.linalg.norm(v))
            labels.append(NAMES[r] + q)
            prior.append(p)
    templ, prior = np.array(templ), np.array(prior)
    roots = np.repeat(np.arange(12), len(_TEMPLATES))
    norm = mix_ch / (np.linalg.norm(mix_ch, axis=0, keepdims=True) + 1e-9)
    bs = bsync / (bsync.max(axis=0, keepdims=True) + 1e-9)
    score = templ @ norm + prior[:, None] + 0.35 * bs[roots]
    silent = energy < 0.15 * (np.median(energy) + 1e-9)
    prob = np.exp(12 * score)
    prob /= prob.sum(axis=0, keepdims=True)
    st = np.vstack([prob, np.where(silent, 1.0, 1e-3)[None, :]])
    st /= st.sum(axis=0, keepdims=True)
    path = librosa.sequence.viterbi(st, librosa.sequence.transition_loop(len(labels) + 1, 0.85))
    labels.append("N")
    return [labels[s] for s in path], [float(st[s, i]) for i, s in enumerate(path)]


# --------------------------------------------------------------------------- main entry
def _template_conf(name: str, chroma: np.ndarray) -> float:
    if name == "N":
        return 0.0
    root, qual, _ = _split_name(name)
    iv = {t[0]: t[1] for t in _TEMPLATES}.get(qual, (0, 7) if qual == "5" else (0, 4, 7))
    v = np.zeros(12)
    v[[(root + i) % 12 for i in iv]] = 1
    n = np.linalg.norm(chroma)
    return float(np.clip(v @ chroma / (np.linalg.norm(v) * n + 1e-9), 0, 1)) if n > 0 else 0.0


def recognise(mix, stems, beats, downbeats=None) -> list[dict]:
    """Chords [{t, d, name, bass?, conf}] for `mix`. `stems` maps stem name -> wav path (or None)."""
    import librosa

    mix = Path(mix)
    dur = float(librosa.get_duration(path=str(mix)))
    bounds_t = _beat_bounds(beats, dur)
    times, mix_ch, gtr_ch, bass_pc, bsync, energy = _features(mix, stems, bounds_t)
    nb = len(times) - 1

    segs = _btc_segments(mix)
    if segs is not None:
        # snap BTC boundaries (~0.09 s grid) to the nearest beat so chords change on beats
        starts = []
        for s, _e, _n in segs:
            j = int(np.argmin(np.abs(times[:nb] - s)))
            starts.append(float(times[j]) if abs(times[j] - s) < 0.15 else s)
        names = [n for *_x, n in segs]
        ends = starts[1:] + [dur]
        beat_names = []
        for i in range(nb):
            mid = (times[i] + times[i + 1]) / 2
            k = max((j for j, s in enumerate(starts) if s <= mid), default=0)
            beat_names.append(names[k])
        conf_src = None
    else:
        beat_names, conf_src = _fallback_labels(mix_ch[:, :nb], bsync[:, :nb], energy[:nb])

    # group consecutive beats with the same base label, then refine each group
    out: list[dict] = []
    i = 0
    while i < nb:
        j = i
        while j + 1 < nb and beat_names[j + 1] == beat_names[i]:
            j += 1
        name = beat_names[i]
        t0, t1 = float(times[i]), float(times[j + 1])
        if name != "N":
            seg_g = np.median(gtr_ch[:, i:j + 1], axis=1)
            name = apply_power_chord(name, seg_g, np.median(mix_ch[:, i:j + 1], axis=1))
            name = slash_bass(name, bass_pc[i:j + 1])
        conf = (float(np.mean(conf_src[i:j + 1])) if conf_src is not None
                else _template_conf(name.split("/")[0], np.median(mix_ch[:, i:j + 1], axis=1)))
        c = {"t": round(t0, 3), "d": round(t1 - t0, 3), "name": name, "conf": round(conf, 2)}
        if "/" in name:
            c["bass"] = name.split("/")[1]
        if out and out[-1]["name"] == name:
            out[-1]["d"] = round(t1 - out[-1]["t"], 3)
        else:
            out.append(c)
        i = j + 1
    beat = float(np.median(np.diff(times))) if len(times) > 1 else 0.5
    if len(out) > 1 and out[-1]["name"] == "N" and out[-1]["d"] < 2 * beat:
        out.pop()  # trailing silence shorter than two beats (song-end tail)
    return out
