"""Synthetic songs with exact ground truth: bass saw on every beat, a pad chord per bar, noise drums."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


@dataclass
class Score:
    key: str                          # "C major", "A minor"
    tempo: float                      # bpm (quarter-note beats)
    meter: int                        # beats per bar
    form: str                         # e.g. "ABA"
    sections: dict[str, list[str]]    # label -> chord name per bar ("C", "Am", "G7")


Truth = dict


def _root_quality(name: str) -> tuple[int, str]:
    pc = _PC[name[0]]
    rest = name[1:]
    if rest[:1] == "#":
        pc, rest = pc + 1, rest[1:]
    elif rest[:1] == "b":
        pc, rest = pc - 1, rest[1:]
    return pc % 12, ("min" if rest.startswith("m") and not rest.startswith("maj") else "maj")


def _saw(freq: float, n: int) -> np.ndarray:
    ph = (np.arange(n) * freq / SR) % 1.0
    return 2 * ph - 1


def _lowpass(x: np.ndarray, a: float) -> np.ndarray:
    # one-pole low-pass via recursive filter on blocks (simple, fast enough)
    from scipy.signal import lfilter
    return lfilter([a], [1, -(1 - a)], x)


def render(score: Score, path: Path) -> Truth:
    rng = np.random.default_rng(7)
    spb = 60.0 / score.tempo
    bar_len = score.meter * spb
    bars = [(label, chord) for label in score.form for chord in score.sections[label]]
    n_bars = len(bars)
    total = int(round(n_bars * bar_len * SR)) + SR  # 1 s tail
    bass, pad, drums = (np.zeros(total) for _ in range(3))
    truth: Truth = {"bass": [], "chords": [], "beats": [], "downbeats": [], "sections": [],
                    "meter": score.meter, "key": score.key}
    prev = None
    for b, (label, chord) in enumerate(bars):
        t0 = b * bar_len
        if label != prev:
            truth["sections"].append({"t": round(t0, 4), "label": label})
            prev = label
        high = label != score.form[0]          # later-section variant: higher register, busier drums
        root, q = _root_quality(chord)
        truth["chords"].append({"t": round(t0, 4), "d": round(bar_len, 4), "name": chord})
        truth["downbeats"].append(round(t0, 4))
        # pad: triad, whole bar
        third = 3 if q == "min" else 4
        base = 60 + (12 if high else 0)
        n0, n1 = int(t0 * SR), int((t0 + bar_len) * SR)
        n = n1 - n0
        env = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (0.05 * SR))
        for iv in (0, third, 7):
            p = base + (root + iv) % 12
            pad[n0:n1] += 0.10 * _saw(440 * 2 ** ((p - 69) / 12), n) * env
        for k in range(score.meter):
            t = t0 + k * spb
            truth["beats"].append(round(t, 4))
            # bass: saw, root every beat
            p = (48 if high else 36) + root
            bd = spb * 0.9
            m = int(bd * SR)
            i0 = int(t * SR)
            e = np.minimum(1, np.arange(m) / (0.005 * SR)) * np.exp(-np.arange(m) / SR * 2.0)
            bass[i0:i0 + m] += 0.45 * _saw(440 * 2 ** ((p - 69) / 12), m) * e
            truth["bass"].append({"t": round(t, 4), "d": round(bd, 4), "p": p, "a": 0.8})
            # drums: kick (noise burst + low thump) on 1 and 3 (every beat in the busy variant)
            if k % 2 == 0 or high:
                kn = int(0.12 * SR)
                tt = np.arange(kn) / SR
                kick = (np.sin(2 * np.pi * (60 + 80 * np.exp(-tt * 40)) * tt) * 0.5
                        + _lowpass(rng.standard_normal(kn), 0.2) * 0.4) * np.exp(-tt * 28)
                drums[i0:i0 + kn] += kick
            # hi-hat clicks: eighths (offbeats only in the busy variant)
            for h in ((1,) if high else (0, 1)):
                hi = int((t + h * spb / 2) * SR)
                hn = int(0.03 * SR)
                hat = np.diff(rng.standard_normal(hn + 1)) * np.exp(-np.arange(hn) / SR * 150)
                drums[hi:hi + hn] += 0.12 * hat
    mix = bass + pad + drums
    mix *= 0.8 / max(1e-9, np.abs(mix).max())
    sf.write(str(path), np.stack([mix, mix], 1).astype(np.float32), SR, subtype="PCM_16")
    return truth


SCORES = {
    "pop_C_4_4": Score("C major", 100, 4, "ABA", {"A": ["C", "G", "Am", "F"] * 2, "B": ["F", "G", "C", "C"] * 2}),
    "minor_A_4_4": Score("A minor", 120, 4, "ABA", {"A": ["Am", "F", "C", "G"] * 2, "B": ["Dm", "E", "Am", "Am"] * 2}),
    "waltz_G_3_4": Score("G major", 90, 3, "ABA", {"A": ["G", "D", "Em", "C"] * 3, "B": ["C", "D", "G", "G"] * 3}),
}
