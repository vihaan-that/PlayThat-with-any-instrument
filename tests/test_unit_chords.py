import builtins

import numpy as np
import pytest
import soundfile as sf

import chords

pytestmark = pytest.mark.unit

PC = {"C": 0, "E": 4, "G": 7, "B": 11}


def test_power_chord_from_dyad_chroma():
    chroma = np.zeros(12)
    chroma[PC["E"]] = 1.0
    chroma[PC["B"]] = 0.9
    assert chords.power_chord_name(chroma) == "E5"
    # with a clear third (E minor triad) it is not a power chord
    chroma[PC["G"]] = 0.8
    assert chords.power_chord_name(chroma) is None


def test_power_chord_rule_on_named_chord():
    chroma = np.zeros(12)
    chroma[PC["E"]] = 1.0
    chroma[PC["B"]] = 1.0
    chroma[PC["G"]] = 0.1  # < 0.25 * mean(root, fifth)
    assert chords.apply_power_chord("Em", chroma) == "E5"
    chroma[PC["G"]] = 0.4
    assert chords.apply_power_chord("Em", chroma) == "Em"
    assert chords.apply_power_chord("Cmaj7", chroma) == "Cmaj7"  # only plain triads


def test_power_chord_needs_weak_third_in_mix_too():
    stem = np.zeros(12)
    stem[5] = 1.0   # F
    stem[0] = 0.9   # C (5th), no A/Ab in the stem
    mix = stem.copy()
    mix[9] = 0.6    # clear major 3rd in the full mix
    assert chords.apply_power_chord("F", stem, mix) == "F"
    mix[9] = 0.05
    assert chords.apply_power_chord("F", stem, mix) == "F5"


def test_slash_bass():
    # C chord over an E bass for every beat
    assert chords.slash_bass("C", [PC["E"]] * 4) == "C/E"
    # bass on the root most of the time: no slash
    assert chords.slash_bass("C", [0, 0, 0, PC["E"]]) == "C"
    # exactly 60% of beats off-root is enough
    assert chords.slash_bass("C", [PC["E"]] * 3 + [0] * 2) == "C/E"
    assert chords.slash_bass("C", [PC["E"]] * 2 + [0] * 3) == "C"


def test_simplify_harte():
    assert chords.simplify_harte("C:maj7") == "Cmaj7"
    assert chords.simplify_harte("A:min7") == "Am7"
    assert chords.simplify_harte("G:sus4") == "Gsus4"
    assert chords.simplify_harte("C") == "C"
    assert chords.simplify_harte("A:min") == "Am"
    assert chords.simplify_harte("C:7") == "C7"
    assert chords.simplify_harte("A#:min") == "Bbm"
    assert chords.simplify_harte("D:dim") == "Ddim"
    assert chords.simplify_harte("D:aug") == "Daug"
    assert chords.simplify_harte("N") == "N"
    assert chords.simplify_harte("X") == "N"


def test_btc_fallback_when_missing(tmp_path, monkeypatch):
    sr = 22050
    t = np.arange(int(sr * 6)) / sr

    def tri(f):
        return sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3))

    c = tri(261.63) + tri(329.63) + tri(392.0)
    g = tri(196.0) + tri(246.94) + tri(293.66)
    y = np.where(t < 3, c, g) * 0.1
    wav = tmp_path / "mix.wav"
    sf.write(wav, y, sr)

    real_import = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("transformers"):
            raise ImportError(name)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    monkeypatch.setattr(chords, "_BTC", None, raising=False)
    beats = [i * 0.5 for i in range(12)]
    out = chords.recognise(wav, None, beats, beats[::4])
    assert out and all({"t", "d", "name", "conf"} <= set(c) for c in out)
    assert out[0]["name"] == "C"
    assert out[-1]["name"] == "G"
