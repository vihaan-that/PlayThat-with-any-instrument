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


def home_chord(found: list[dict], tune: list[dict], y=None, sr=SR) -> list[dict]:
    """When a song stays on one root (0.75 of its chords or more), the instruments often hold only that note and
    its fifth, and the model guesses the third, or names no chord at all. The held notes of the `tune` say whether
    home is major or minor; with neither third in the tune, it is `<root>5`. Home goes on through "N" for as long
    as the instruments (`y`: everything but voice and drums) sound."""
    sung = np.zeros(12)
    for n in tune:
        sung[int(round(n["p"])) % 12] += n["d"]
    r = one_root(found)
    if not sung.sum() or r is None:
        return found
    minor, major = sung[[(r + 3) % 12, (r + 4) % 12]] / sung.sum()
    kind = "5" if max(minor, major) < 0.05 else "m" if minor >= 2 * major else "" if major >= 2 * minor else None
    usual = max((c for c in found if c["name"] != "N" and _split_name(c["name"])[0] == r), key=lambda c: c["d"])["name"]
    home = usual if kind is None else NAMES[r] + kind             # both thirds sung: leave it as heard
    level = lambda q: float(np.sqrt(np.mean(np.square(q)))) if len(q) else 0.0
    out: list[dict] = []
    for c in found:
        if c["name"] == "N":
            sounds = y is not None and level(y[int(c["t"] * sr):int((c["t"] + c["d"]) * sr)]) > 0.1 * level(y)
            c = {**c, "name": home} if sounds else c
        else:
            root, quality, _ = _split_name(c["name"])
            if root == r and kind is not None and quality in ("", "m", "5", "7") and not (kind == "" and quality in ("", "7")):
                c = {**c, "name": home}
        if out and out[-1]["name"] == c["name"]:
            out[-1] = {**out[-1], "d": round(c["t"] + c["d"] - out[-1]["t"], 3)}
        else:
            out.append(c)
    return out


def one_root(found: list[dict]) -> int | None:
    """The root a song hardly leaves (0.75 of its chords or more), or None."""
    time = np.zeros(12)
    for c in found:
        if c["name"] != "N":
            time[_split_name(c["name"])[0]] += c["d"]
    return int(time.argmax()) if time.sum() and time.max() >= 0.75 * time.sum() else None


def home_key(found: list[dict]) -> str | None:
    """The key of a song that hardly leaves one chord: that chord, when it is always major or always minor."""
    import facts
    root = one_root(found)
    kinds = {_split_name(c["name"])[1] for c in found if c["name"] != "N" and _split_name(c["name"])[0] == root}
    return facts.key_name(root, "minor" if kinds == {"m"} else "major") if kinds in ({""}, {"m"}) else None


def at_phrases(cuts, starts) -> tuple[np.ndarray, np.ndarray]:
    """The bar lines `cuts` with each of `starts` in place of the bar line next to it, and which of them come from
    `starts`. Of two starts too close to hold a chord each, the one named first stays."""
    cuts, half = sorted(float(c) for c in cuts), float(np.median(np.diff(cuts))) / 2 if len(cuts) > 1 else 0
    kept: list[float] = []
    for s in starts:
        if all(abs(s - k) > min(0.6, 0.7 * half) for k in kept):
            kept.append(float(s))
    lines = [(c, False) for c in cuts if not any(abs(c - s) <= half for s in kept)] + [(s, True) for s in kept]
    lines.sort()
    return np.array([c for c, _ in lines]), np.array([p for _, p in lines], bool)


def suggested(tune, cuts, key: str, found, starts=(), sound=None) -> list[dict]:
    """Chords that would fit the `tune` where the recording has only its home chord or none: about one per bar (`cuts`),
    home favoured. `sound` = listen.harmony_jumps of the recording: then a chord may change where the harmony jumps, and
    is fitted to what sounds in that stretch as well as to the tune. They stay guesses: with the real chords of 5 band
    songs hidden, 48% were right (19% from the tune alone, 21% for never leaving home). `found` = chords with their
    `source`; a song whose chords move gets them only where one chord stands still (`standing`). `starts` = where the
    phrases of the tune start: none runs through from one phrase into the next."""
    import facts
    import listen
    bars, home = np.asarray(cuts, float), facts.tonic_pc(key)
    chroma, fps, jumps = sound if sound else (None, 1, ())
    cuts, moved = at_phrases(bars, [*starts, *jumps])
    new = np.isin(cuts, starts)
    n, W = len(cuts) - 1, np.zeros((max(len(cuts) - 1, 0), 12))
    for x in tune:
        for k in range(max(int(np.searchsorted(cuts, x["t"], "right")) - 1, 0), n):
            shared = min(x["t"] + x["d"], cuts[k + 1]) - max(x["t"], cuts[k])
            if shared <= 0:
                break
            W[k, int(round(x["p"])) % 12] += shared
    if not W.sum() and chroma is None:
        return []
    triads = np.array([[(p - r) % 12 in (0, third, 7) for p in range(12)] for third in (4, 3) for r in range(12)], float)
    scale = W.sum(0) >= 0.03 * W.sum()
    w = W / (W.sum(1, keepdims=True) + 1e-9)
    fits = w @ triads.T - 0.5 * (w @ (1 - triads.T))
    for step, bonus in ((0, 0.15), (5, 0.075), (7, 0.075)):
        fits[:, [(home + step) % 12, (home + step) % 12 + 12]] += bonus
    fits -= (9 if chroma is None else 0.2) * (triads @ ~scale)
    if chroma is not None:                                       # what sounds in the recording just there
        at = (cuts * fps).astype(int)
        heard = np.array([chroma[:, i:max(j, i + 1)].mean(1) if i < chroma.shape[1] else np.zeros(12) for i, j in zip(at, at[1:])])
        unit = lambda M: (M - M.mean(1, keepdims=True)) / (np.linalg.norm(M - M.mean(1, keepdims=True), axis=1, keepdims=True) + 1e-9)
        fits += 2 * unit(heard) @ unit(triads).T
    still = standing(found, bars)
    for a, b, name in still:                                     # a guess must not rub against the chord that sounds: a
        if name != "N":                                          # note a semitone from one of that chord's costs, two are out
            root, q, _ = _split_name(name)
            third = [] if q == "5" else [(root + (3 if q.startswith("m") and q[:3] != "maj" else 4)) % 12]
            sounds = np.isin(np.arange(12), [root, (root + 7) % 12, *third])
            rub = triads @ (~sounds & (np.roll(sounds, 1) | np.roll(sounds, -1)))
            for t in third:                                      # nor hold its third the other way, A against C#
                rub[triads[:, (2 * root + 7 - t) % 12] > 0] = 2
            fits[(cuts[:-1] < b - 0.1) & (cuts[1:] > a + 0.1)] -= np.where(rub >= 2, 9, 0.15 * rub)
    path = listen.cheapest_path(fits, np.where(moved[:n], 0.05, 0.15))
    edge = np.r_[0, np.flatnonzero(np.diff(path)) + 1, n]
    for a, b in zip(edge, edge[1:]):                             # one chord over several phrases, or over 3 bars and more:
        if chroma is not None and cuts[b] - cuts[a] < 4 * np.median(np.diff(bars)):
            continue                                             # what sounds there says it holds: let it, up to 4 bars
        spans = np.r_[a, a + 1 + np.flatnonzero(new[a + 1:b]), b]           # every other phrase, or pair of bars, takes
        parts = [k for p, q in zip(spans, spans[1:]) for k in (range(p, q, 2) if q - p >= 3 else [p])]        # the next
        for k, stop in list(zip(parts, parts[1:] + [b]))[1::2]:             # best chord with that stretch's main note in it
            at = slice(k, stop)
            other = np.where((np.arange(24) % 12 != path[a] % 12) & (triads[:, W[at].sum(0).argmax()] > 0), fits[at].sum(0), -9)
            if W[at].sum() and other.max() > -5:
                path[at] = other.argmax()
    inside = lambda a, b, spans: any(p - 0.1 <= (a + b) / 2 <= q + 0.1 for p, q, _ in spans)
    if one_root(found) is None and any(c["name"] != "N" for c in found):      # its chords move
        bare = [inside(a, b, still) for a, b in zip(cuts, cuts[1:])]
    else:
        bare = [sum(min(c["t"] + c["d"], b) - max(c["t"], a) for c in found
                    if c["source"] == "heard" and c["name"] != "N" and c["t"] < b and c["t"] + c["d"] > a) < 0.5 * (b - a)
                for a, b in zip(cuts, cuts[1:])]
    blank = [s for s in still if s[2] == "N"]
    out: list[dict] = []
    for k, (a, b, q) in enumerate(zip(cuts, cuts[1:], path)):
        name = NAMES[q % 12] + ("m" if q > 11 else "")
        if not bare[k] or fits[k, q] < -5 or not W[k].sum() and inside(a, b, blank):     # silence needs no chord
            continue
        if out and not new[k] and out[-1]["name"] == name and abs(out[-1]["t"] + out[-1]["d"] - a) < 0.02:
            out[-1]["d"] = round(float(b) - out[-1]["t"], 3)
        else:
            out.append({"t": round(float(a), 3), "d": round(float(b - a), 3), "name": name, "source": "suggested"})
    return out


def standing(found, cuts, bars: float = 2) -> list[tuple[float, float, str]]:
    """(start, end, name) of every stretch where one chord holds, or none is heard ("N"), for `bars` bars or more;
    `cuts` = the bar lines."""
    if len(cuts) < 2:
        return []
    out, end = [[min(0.0, float(cuts[0])), min(0.0, float(cuts[0])), "N"]], float(cuts[-1])
    for c in [*found, {"t": end, "d": 0, "name": ""}]:
        if c["t"] - out[-1][1] > 0.1:
            out.append([out[-1][1], c["t"], "N"])
        if out[-1][2] == c["name"]:
            out[-1][1] = c["t"] + c["d"]
        else:
            out.append([c["t"], c["t"] + c["d"], c["name"]])
    return [(a, b, name) for a, b, name in out if name and b - a >= (bars - 0.1) * float(np.median(np.diff(cuts)))]


def combined(found, guesses, cuts) -> list[dict]:
    """The recording's chords, with the `suggested` ones laid in where one chord stands still or none is heard. A chord
    keeps the first bar of its stretch, so a real one is never replaced whole; chords that move stay exactly as they are."""
    still, bar, out = standing(found, cuts), float(np.median(np.diff(cuts))) if len(cuts) > 1 else 0, []
    piece = lambda c, a, b: {**c, "t": round(float(a), 3), "d": round(float(b - a), 3)}
    laid = []
    for a, b, name in still:
        own = next((c for c in found if c["name"] == name != "N" and c["t"] <= a + 0.01 < c["t"] + c["d"]), None)
        lay, at = [], a
        for g in guesses:
            p, q = max(g["t"], a + 0.9 * bar * (own is not None)), min(g["t"] + g["d"], b)
            if q - p < min(0.6, 0.4 * bar) or g["name"] == name and p > g["t"]:       # a sliver is no chord
                continue
            if own and p - at > 0.02:
                lay.append(piece(own, at, p))
            lay.append(piece(own if g["name"] == name else g, p, q))        # the chord that is heard anyway is no guess
            at = q
        if lay:
            laid.append((a, b))
            if own and b - at > 0.4 * bar:
                lay.append(piece(own, at, b))
            elif own:                                            # too short to be a chord of its own
                lay[-1] = piece(lay[-1], lay[-1]["t"], b)
            out += lay
    out += [c for c in found if not any(a - 0.01 <= c["t"] < b - 0.01 for a, b in laid)]
    return sorted(out, key=lambda c: c["t"])


def flowing(tune, found, key: str, seconds: float, fps: int = 25) -> np.ndarray:
    """One slow voice between home and the tune, in midi, `fps` times a second and never silent: a note of the chord
    that sounds and that agrees with the phrase around it, sliding to the next over a second. For singing over with
    home and its fifth held (`listen.pad`). It is made up, not heard in the recording."""
    import facts
    from scipy.ndimage import gaussian_filter1d
    n, home = int(seconds * fps) + 1, facts.tonic_pc(key)
    W, C = np.zeros((n, 12)), np.zeros((n, 12))
    for x in tune:
        W[int(x["t"] * fps):int((x["t"] + x["d"]) * fps) + 1, int(round(x["p"])) % 12] += 1
    third = 3 if "minor" in key else 4
    C[:, [home, (home + third) % 12, (home + 7) % 12]] = 1       # home where no chord sounds
    for c in found:
        if c["name"] == "N":
            continue
        root, q, _ = _split_name(c["name"])
        minor = q.startswith("m") and not q.startswith("maj") or q == "dim"
        a, b = int(c["t"] * fps), int((c["t"] + c["d"]) * fps) + 1
        C[a:b] = 0
        C[a:b, [root, (root + (3 if minor else 4)) % 12, (root + (6 if q == "dim" else 7)) % 12]] = 1
    W = gaussian_filter1d(W, 0.75 * fps, axis=0)
    W /= np.maximum(W.sum(1, keepdims=True), 1)
    voice = np.arange(57, 71)                                    # A3..A#4, around the singer
    agree = np.array([0.4, -1, -0.5, 1, 1, 0.5, -1, 0.5, 1, 1, -0.5, -1])      # with a note of the tune, by semitones between them
    fits = W @ agree[(np.arange(12)[:, None] - voice) % 12] + 1.2 * C[:, voice % 12] - 0.3 * np.isin((voice - home) % 12, (0, 7))
    cost = 0.35 * np.abs(voice[:, None] - voice) + 1.5 * (voice[:, None] != voice)
    best, came = fits[0], np.zeros((n, len(voice)), int)
    for t in range(1, n):
        step = best[:, None] - cost * fps / 10
        came[t] = step.argmax(0)
        best = step.max(0) + fits[t]
    path = [int(best.argmax())]
    for t in range(n - 1, 0, -1):
        path.append(int(came[t, path[-1]]))
    glide = np.hanning(fps + 2)[1:-1]
    return np.convolve(np.pad(voice[path[::-1]].astype(float), fps // 2, "edge"), glide / glide.sum(), "valid")[:n]


def sources(found: list[dict]) -> list[dict]:
    """Say of each chord where it comes from: "home" is the one chord of a song that hardly leaves it (a drone, or
    one held chord), "heard" is any other chord the instruments play. See also `suggested`."""
    home = one_root(found)
    return [{**c, "source": "home" if c["name"] != "N" and _split_name(c["name"])[0] == home else "heard"} for c in found]


def tuning(y, sr=SR) -> float:
    """How far a recording is off concert pitch, in cents (-50..50)."""
    import librosa
    return 100 * float(librosa.estimate_tuning(y=y, sr=sr, resolution=0.01)) if len(y) and np.abs(y).max() > 0 else 0.0


def in_tune(mix, stems, cents: float, out) -> tuple[Path, dict, float]:
    """Copies of `mix` and `stems` in the folder `out`, played at another speed so that they are in tune ->
    (mix, stems, how many times longer they last). The chord model knows concert pitch only: 35 cents sharp took
    it from 0.92 to 0.76 right on 8 labelled clips; 35 flat did no harm."""
    import librosa
    import soundfile as sf
    k = 2 ** (cents / 1200)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def copy(p):
        y, sr = librosa.load(str(p), sr=SR, mono=True)
        sf.write(out / Path(p).name, librosa.resample(y, orig_sr=sr, target_sr=sr * k), sr)
        return out / Path(p).name
    return copy(mix), {n: copy(p) for n, p in stems.items() if p and n != "drums"}, k


def slash_bass(name: str, bass_pcs) -> str:
    """Add `/<bass>` when the bass pitch class differs from the root for >= 60% of the beats.

    `bass_pcs` is one pitch class per beat (negative = silent / unknown, ignored)."""
    pcs = [int(p) for p in bass_pcs if p is not None and p >= 0]
    if name == "N" or not pcs:
        return name
    root, kind, bass = _split_name(name)
    minor = kind.startswith("m") and not kind.startswith("maj") or kind == "dim"
    # a chord tone, the 7th, or the 2nd (F/G); anything else is a passing or misheard bass, never C/C#
    fits = {2, 3 if minor else 4, 6 if kind == "dim" else 7, 10, 11}
    off = [p for p in pcs if (p - root) % 12 in fits]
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
    energy = librosa.util.sync(librosa.feature.rms(y=y, hop_length=HOP)[:, :n_frames], fb,
                               aggregate=np.mean)[0]
    silent = rms < 0.1 * (np.median(rms) + 1e-9)
    if bp is not None:                      # with no bass player, the stem holds only what leaked into it
        silent |= rms < 0.1 * np.median(energy)
    bass_pc = np.where(silent, -1, bsync.argmax(axis=0))
    times = librosa.frames_to_time(fb, sr=SR, hop_length=HOP)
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


# --------------------------------------------------------------------------- riffs
def riff_chords(found, notes, beats) -> list[dict]:
    """Chords of a riff song, named beat by beat from what the distorted guitar strikes: root and fifth, or
    a single note, is `X5`; with a third it is a major or minor chord. A hit rings on until the notes stop;
    where the guitar is silent `found` (the chord model's answer) stands. Times on one clock."""
    notes, out = sorted(notes, key=lambda n: n["t"]), []
    name, until = None, 0.0
    for t0, t1 in zip(beats[:-1], beats[1:]):
        early = 0.15 * (t1 - t0)                    # a hit a hair before the beat belongs to it
        struck = [n for n in notes if t0 - early <= n["t"] < t1 - early]
        if struck:
            hit = [n["p"] for n in struck if n["t"] <= struck[0]["t"] + 0.05]
            low, pcs = min(hit), {p % 12 for p in hit}
            root = (low + 5) % 12 if (low + 7) % 12 not in pcs and (low + 5) % 12 in pcs else low % 12
            third = "m" if (root + 3) % 12 in pcs else "" if (root + 4) % 12 in pcs else "5"
            name, until = NAMES[root] + third, max(n["t"] + n["d"] for n in struck)
        if name and (struck or until > (t0 + t1) / 2):
            pieces = [(t0, t1, name, 0.9)]
        else:
            name = None
            pieces = [(max(t0, c["t"]), min(t1, c["t"] + c["d"]), c["name"], c.get("conf", 0.5)) for c in found
                      if c["t"] < t1 - 0.02 and c["t"] + c["d"] > t0 + 0.02]
        for a, b, n, conf in pieces:
            if out and out[-1]["name"] == n and a - out[-1]["t"] - out[-1]["d"] < 0.02:
                out[-1]["d"] = round(b - out[-1]["t"], 3)
            else:
                out.append({"t": round(a, 3), "d": round(b - a, 3), "name": n, "conf": conf})
    return out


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


HELD_SEVENTH = 0.5   # a 7th (sus, dim ...) is kept when the model hears it for this share of the chord


def band(mix, stems) -> np.ndarray:
    """Everything but voice and drums, mono at SR; the whole mix without a full set of stems. Where only the
    bass and the voice are left, the voice stays in: there it is the voice that spells out the chord."""
    import librosa
    parts = [Path(stems[k]) for k in ("bass", "guitar", "piano", "other") if stems and stems.get(k) and Path(stems[k]).exists()]
    ys = [librosa.load(str(p), sr=SR, mono=True)[0] for p in (parts if len(parts) == 4 else [mix])]
    n = min(map(len, ys))
    y = sum(v[:n] for v in ys)
    if len(parts) == 4 and stems.get("vocals") and Path(stems["vocals"]).exists():
        v = librosa.load(str(stems["vocals"]), sr=SR, mono=True)[0][:n]
        v = np.pad(v, (0, n - len(v)))
        half = SR // 2
        level = lambda x: np.sqrt(np.convolve(x ** 2, np.ones(2 * half) / (2 * half), "same")[::half] + 1e-12)
        bare = np.convolve(level(y - ys[0][:n]) < 0.05 * level(v), np.ones(3), "same") >= 2
        y = y + np.interp(np.arange(n), np.arange(len(bare)) * half, bare.astype(float)) * v
    return y


def follow_bass(y, sr, segs, times, downbeats, tones=None, sections=None) -> list[str]:
    """One name per beat: listen.chords_over_bass picks root and major/minor (0.76 of the time right on 11
    labelled recordings, 0.72 for the trained model snapped to beats); the trained model adds the colour."""
    import listen
    segs = segs or []
    tones = listen.lowest_tones(y, sr, times) if tones is None else tones
    plain = listen.chords_over_bass(y, sr, times, downbeats or [], tones, segs, sections)
    names = [next((n for s, e, n in segs if s <= (a + b) / 2 < e), "N") for a, b in zip(times, times[1:])]   # where the band is too quiet
    for c in plain:
        root, kind, _ = _split_name(c["name"])
        heard: dict[str, float] = {}
        for s, e, n in segs:
            both = min(e, c["t"] + c["d"]) - max(s, c["t"])
            if both > 0:
                heard[n] = heard.get(n, 0.0) + both
        name = NAMES[root] + kind
        for n, long in heard.items():
            if n == "N":
                if long > 0.5 * c["d"]:
                    name = "N"
                continue
            r, q, _ = _split_name(n)
            minor = q.startswith("m") and not q.startswith("maj") or q == "dim"
            if r == root and minor == (kind == "m") and q not in ("", "m") and long >= HELD_SEVENTH * c["d"]:
                name = n
        for i in range(len(names)):
            if c["t"] - 0.01 <= (times[i] + times[i + 1]) / 2 < c["t"] + c["d"]:
                names[i] = name
    return names


def recognise(mix, stems, beats, downbeats=None, sections=None, has_bass=True) -> list[dict]:
    """Chords [{t, d, name, bass?, conf}] for `mix`. `stems` maps stem name -> wav path (or None).
    `has_bass=False`: the low voice is a drum, so no slash chords."""
    import librosa

    mix = Path(mix)
    dur = float(librosa.get_duration(path=str(mix)))
    bounds_t = _beat_bounds(beats, dur)
    times, mix_ch, gtr_ch, bass_pc, bsync, energy = _features(mix, stems, bounds_t)
    nb = len(times) - 1

    segs = _btc_segments(mix)
    if segs is not None:
        beat_names = follow_bass(band(mix, stems), SR, segs, [float(t) for t in times], downbeats, sections=sections)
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
            if has_bass:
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
