import numpy as np
import pytest

import style

pytestmark = pytest.mark.unit
SR = 16000


def _t(sec):
    return np.arange(int(sec * SR)) / SR


def test_steady_sine_is_sung():
    y = 0.3 * np.sin(2 * np.pi * 220 * _t(1.0))
    assert style.vocal_type_from_audio(y, SR, mix_rms=0.2) == "sung"


def test_noise_bursts_are_rap():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(SR) * 0.3
    env = (np.sin(2 * np.pi * 4 * _t(1.0)) > 0.1).astype(float)  # syllable-like gaps
    assert style.vocal_type_from_audio(y * env, SR, mix_rms=0.2) == "rap"


def test_sustained_noise_is_scream():
    rng = np.random.default_rng(1)
    y = rng.standard_normal(SR) * 0.3
    assert style.vocal_type_from_audio(y, SR, mix_rms=0.2) == "scream"


def test_silence_is_none():
    assert style.vocal_type_from_audio(np.zeros(SR), SR, mix_rms=0.2) == "none"
    quiet = 0.001 * np.sin(2 * np.pi * 220 * _t(1.0))
    assert style.vocal_type_from_audio(quiet, SR, mix_rms=0.2) == "none"


def _res(names, bpb=4, compound=False, sections=None, layers=None):
    chords = [{"t": i * 2.0, "d": 2.0, "name": n} for i, n in enumerate(names)]
    return {"chords": chords, "tempo": 120.0, "meter": {"beats_per_bar": bpb, "compound": compound},
            "sections": sections or [], "layers": layers or {}}


def test_jazzpop_from_sevenths():
    names = ["Cmaj7", "Am7", "G7", "G", "C", "Dm7", "F", "C", "Am", "G"]  # 4/10 = 40%
    out = style.guess_style(_res(names), None)
    assert out["style"] == "jazzpop"
    assert set(out["scores"]) >= {"western", "metal", "hiphop", "jazzpop", "synthpop", "folk",
                                  "indian-film", "indian-classical"}


def test_metal_from_power_chords_and_flatness():
    names = ["E5", "G5", "A5", "E5", "D5", "E5", "A5", "C", "E5", "G5"]  # 90% power
    out = style.guess_style(_res(names), None, features={"flatness": 0.2})
    assert out["style"] == "metal"


def test_indian_classical_drone_low_changes():
    chroma = np.full(12, 0.02)
    chroma[2] = chroma[9] = 0.4  # Sa=D, Pa=A
    res = _res(["Dm"] * 20)
    res["chords"].append({"t": 40.0, "d": 2.0, "name": "A"})  # 1 change over ~20 bars
    res["downbeats"] = [i * 2.0 for i in range(21)]
    out = style.guess_style(res, None, features={"chroma": chroma})
    assert out["style"] == "indian-classical"


def test_tie_goes_to_western():
    assert style.guess_style(_res(["C", "F", "G", "C"]), None)["style"] == "western"


def test_hiphop_synthpop_folk():
    secs = [{"t": 0, "d": 30, "vocal": "rap"}, {"t": 30, "d": 10, "vocal": "sung"}]
    assert style.guess_style(_res(["C", "G"], sections=secs), None)["style"] == "hiphop"
    lay = {"synth_pad": {"notes": []}}
    assert style.guess_style(_res(["C", "G"], layers=lay), None)["style"] == "synthpop"
    assert style.guess_style(_res(["C", "G"], bpb=6, compound=True), None)["style"] == "folk"


def test_split_rap_melody():
    def n(t):
        return {"t": t, "d": 0.4, "p": 60, "a": 0.7}

    res = {"sections": [{"t": 0, "d": 10, "vocal": "sung"}, {"t": 10, "d": 10, "vocal": "rap"}],
           "layers": {"melody": {"label": "Vocal melody", "notes": [n(1), n(11), n(12)]}}}
    out = style.split_rap_melody(res)
    assert [x["t"] for x in out["layers"]["melody"]["notes"]] == [1]
    assert [x["t"] for x in out["layers"]["vocal_rhythm"]["notes"]] == [11, 12]
    assert len(res["layers"]["melody"]["notes"]) == 3  # input untouched
