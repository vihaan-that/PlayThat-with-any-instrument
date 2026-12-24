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


def test_rap_gets_a_rhythm_layer_and_keeps_its_melody():
    def n(t):
        return {"t": t, "d": 0.4, "p": 60, "a": 0.7}

    res = {"sections": [{"t": 0, "d": 10, "vocal": "sung"}, {"t": 10, "d": 10, "vocal": "rap"}],
           "layers": {"melody": {"label": "Vocal melody", "notes": [n(1), n(11), n(12)]}}}
    out = style.split_rap_melody(res)
    assert [x["t"] for x in out["layers"]["melody"]["notes"]] == [1, 11, 12]     # a rapped line keeps its pitch
    assert [x["t"] for x in out["layers"]["vocal_rhythm"]["notes"]] == [11, 12]
    assert len(res["layers"]["melody"]["notes"]) == 3  # input untouched


# ---------------------------------------------------------------- texture
def _tone(midi, sec=20, sr=22050):
    return np.sin(2 * np.pi * 440 * 2 ** ((midi - 69) / 12) * np.arange(int(sec * sr)) / sr)


def test_a_drone_stays_and_chords_do_not():
    sr = 22050
    tanpura = sum(_tone(p) for p in (45, 52, 57))
    tune = np.concatenate([_tone(p, 1) for p in (57, 59, 61, 64, 66) * 4])
    loop = np.concatenate([sum(_tone(r + k, 2) for k in (0, 4, 7)) for r in (48, 53, 55, 50, 52) * 2])
    assert style.stays(tanpura + tune, sr) > style.PEDAL > style.stays(loop, sr)


def test_textures():
    t = style.texture_of
    assert t(bass=0.0, vocals=0.9, rest=0.04, pedal=0.7) == "drone"       # voice and tanpura
    assert t(bass=0.5, vocals=0.7, rest=0.5, pedal=0.84) == "drone"        # harmonium in the bass stem
    assert t(bass=0.0, vocals=0.9, rest=0.3, pedal=0.4) == "harmonic"      # piano ballad
    assert t(bass=0.0, vocals=1.0, rest=0.001, pedal=1.0) == "harmonic"    # a lone singer: nothing to drone
    assert t(bass=0.7, vocals=0.5, rest=0.7, pedal=1.0) == "harmonic"      # band on a pedal note
    assert t(bass=0.5, vocals=0.4, rest=0.6, pedal=0.5, distorted=0.7) == "riff"
    assert t(bass=0.5, vocals=0.5, rest=0.5, pedal=0.3, rapped=0.9) == "rhythm"


def _heard(texture, lang=None, vocal="rap", compound=False):
    return {"texture": texture, "lyrics_language": lang, "chords": [], "layers": {}, "meter": {"beats_per_bar": 4, "compound": compound},
            "sections": [{"t": 0, "d": 30, "vocal": vocal}]}


def test_style_follows_what_is_heard():
    g = lambda *a, **k: style.guess_style(_heard(*a, **k))["style"]
    assert g("drone", "te") == g("drone") == "indian-classical"
    assert g("drone", "pa") == "indian-film"
    assert g("drone", compound=True) == "folk"
    english = _heard("drone", "en")
    assert style.guess_style(english)["style"] == "indian-classical"        # hardly a word: not really English
    assert style.guess_style({**english, "words": [{}] * 60})["style"] == "folk"
    assert g("riff", vocal="scream") == "metal"
    assert g("harmonic", "ta", vocal="sung") == "indian-film"
    assert g("rhythm", "te") == g("rhythm", "en") == "hiphop"


def test_a_sliding_singer_is_sung_and_speech_is_not():
    y = _tone(57, 6)
    glide = lambda a, b, n: np.linspace(a, b, n)
    line = np.concatenate([np.r_[np.full(18, a), glide(a, b, 14)] for a, b in zip((57, 64, 59, 66) * 5, (64, 59, 66, 57) * 5)])
    talk = np.concatenate([glide(a, b, 32) for a, b in zip((57, 64, 59, 66) * 5, (64, 59, 66, 57) * 5)])
    kind = lambda p: style.vocal_type_from_audio(y, 22050, f0_fn=lambda *_: 440 * 2 ** ((np.resize(p, 600) - 69) / 12))
    assert (kind(line), kind(talk)) == ("sung", "rap")
