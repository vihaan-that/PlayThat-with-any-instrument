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


def _hit(t, *pitches, d=0.4):
    return [{"t": t, "d": d, "p": p, "a": 0.8} for p in pitches]


def test_riff_is_named_from_the_guitar_not_the_chord_model():
    beats = [i * 0.5 for i in range(9)]
    # Iron Man: B5 D5 D5 E5, then an upside-down G5 (fifth below), a lone E, two silent beats
    notes = (_hit(0.0, 47, 54) + _hit(0.5, 50, 57) + _hit(1.0, 50, 57) + _hit(1.5, 52, 59)
             + _hit(2.0, 50, 55) + _hit(2.5, 40))
    model = [{"t": 0.0, "d": 4.0, "name": "Em", "conf": 0.5}]
    got = chords.riff_chords(model, notes, beats)
    assert [(c["name"], c["t"], c["d"]) for c in got] == [
        ("B5", 0.0, 0.5), ("D5", 0.5, 1.0), ("E5", 1.5, 0.5), ("G5", 2.0, 0.5), ("E5", 2.5, 0.5), ("Em", 3.0, 1.0)]


def test_a_riff_with_a_third_is_a_chord():
    got = chords.riff_chords([], _hit(0.0, 45, 48, 52) + _hit(0.5, 45, 49, 52), [0.0, 0.5, 1.0])
    assert [c["name"] for c in got] == ["Am", "A"]


def test_recognise_follows_the_bass_and_keeps_a_held_seventh(tmp_path, monkeypatch):
    import soundfile as sf
    sr, bar = 22050, np.arange(2 * 22050) / 22050
    tone = lambda *ps: sum(np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * bar) for p in ps)
    sf.write(tmp_path / "m.wav", 0.1 * np.concatenate([tone(36, 60, 64, 67), tone(43, 59, 62, 65, 67)] * 4), sr)
    # the trained model changes half a beat late and hears a 7th in passing on C, all through on G
    segs = [x for i in range(4) for x in ((4.0 * i, 4 * i + 0.4, "C7"), (4 * i + 0.4, 4 * i + 2.25, "C"), (4 * i + 2.25, 4 * i + 4.0, "G7"))]
    monkeypatch.setattr(chords, "_btc_segments", lambda mix: segs)
    got = chords.recognise(tmp_path / "m.wav", None, [i * 0.5 for i in range(32)], [i * 2.0 for i in range(8)])
    assert [c["name"] for c in got] == ["C", "G7"] * 4
    assert all(abs(c["t"] - 2.0 * i) < 0.06 for i, c in enumerate(got))


def test_slash_only_with_a_bass_that_belongs():
    assert chords.slash_bass("C", [1] * 4) == "C"
    assert chords.slash_bass("Am", [PC["C"]] * 4) == "Am/C"
    assert chords.slash_bass("F", [PC["G"]] * 4) == "F/G"


@pytest.mark.unit
def test_the_voice_counts_where_only_the_bass_is_left(tmp_path):
    import soundfile as sf
    sr, t = chords.SR, np.arange(chords.SR * 8) / chords.SR
    tone = lambda hz: 0.3 * np.sin(2 * np.pi * hz * t)
    guitar = np.where(t < 4, tone(392), 0)                                  # the guitar stops half way
    stems = {}
    for name, y in {"bass": tone(98), "guitar": guitar, "piano": 0 * t, "other": 0 * t, "vocals": tone(740)}.items():
        stems[name] = tmp_path / f"{name}.wav"
        sf.write(stems[name], y, sr)
    y = chords.band(tmp_path / "unused.wav", stems)
    power = lambda a, b, hz: abs(np.vdot(np.exp(2j * np.pi * hz * t[a * sr:b * sr]), y[a * sr:b * sr]))
    assert power(5, 7, 740) > 100 * power(1, 3, 740)


@pytest.mark.unit
def test_a_bass_stem_with_no_bass_in_it_names_no_slash_chord(tmp_path):
    # Raghuvamsa Sudha has no bass player: what leaked into the bass stem turned F# into F#/A# for most of the song
    import soundfile as sf
    t = np.arange(chords.SR * 4) / chords.SR
    tone = lambda f: np.sin(2 * np.pi * f * t)
    sf.write(tmp_path / "mix.wav", 0.3 * tone(370) + 0.2 * tone(554), chords.SR)
    for loud, silent in ((0.3, False), (0.002, True)):
        sf.write(tmp_path / "bass.wav", loud * tone(58.27), chords.SR, subtype="FLOAT")       # A#1
        pcs = chords._features(tmp_path / "mix.wav", {"bass": tmp_path / "bass.wav"}, np.arange(0, 4.1, 0.5))[3]
        assert all(p < 0 for p in pcs) if silent else [int(p) for p in pcs][2] == 10


@pytest.mark.unit
def test_over_a_drone_the_singer_decides_major_or_minor():
    # Nagumomu: the tanpura gives F# and C#; only the voice has a third (A), and the chord model said F# major
    song = [{"t": 0, "d": 20, "name": "F#"}, {"t": 20, "d": 5, "name": "N"}, {"t": 25, "d": 10, "name": "F#7"}, {"t": 35, "d": 2, "name": "B"}]
    sung = lambda third: [{"t": 0, "d": 4, "p": 66}, {"t": 4, "d": 2, "p": 66 + third}, {"t": 6, "d": 4, "p": 73}]
    names = lambda chords_, tune: [c["name"] for c in chords.home_chord(chords_, tune)]
    assert names(song, sung(3)) == ["F#m", "N", "F#m", "B"]
    assert names(song, sung(4)) == ["F#", "N", "F#7", "B"]
    assert names(song, sung(2)) == ["F#5", "N", "F#5", "B"]            # nobody has a third: do not invent one
    assert names(song, []) == ["F#", "N", "F#7", "B"]                  # nothing sung, nothing learnt
    moving = [{"t": 0, "d": 9, "name": "G"}, {"t": 9, "d": 9, "name": "D"}]
    assert names(moving, sung(3)) == ["G", "D"]                        # chords that move are heard, not decided here


@pytest.mark.unit
def test_home_goes_on_sounding_where_the_model_names_no_chord():
    # Nagumomu: "no chord" for half the song, over a tanpura that never stops. Rocky Road opens with a lone voice.
    song = [{"t": 0, "d": 4, "name": "N"}, {"t": 4, "d": 8, "name": "F#"}, {"t": 12, "d": 4, "name": "N"}, {"t": 16, "d": 4, "name": "F#"}]
    tune = [{"t": 0, "d": 4, "p": 66}, {"t": 4, "d": 2, "p": 69}]
    drone = np.sin(2 * np.pi * 185 * np.arange(20 * 1000) / 1000)
    lone_voice_first = np.where(np.arange(20 * 1000) < 4000, 0, drone)
    got = lambda y: [(c["name"], c["t"], c["d"]) for c in chords.home_chord(song, tune, y, 1000)]
    assert got(drone) == [("F#m", 0, 20)]
    assert got(lone_voice_first) == [("N", 0, 4), ("F#m", 4, 16)]


# ------------------------------------------------------- where a chord comes from: heard, home, suggested
def C(t, name, d=2.0):
    return {"t": float(t), "d": d, "name": name}


def test_every_chord_says_where_it_comes_from():
    still = chords.sources([C(0, "F#m", 10), C(10, "B"), C(12, "F#m", 8)])
    assert [c["source"] for c in still] == ["home", "heard", "home"]
    moving = chords.sources([C(0, "Cm"), C(2, "Eb"), C(4, "Bb"), C(6, "Cm")])
    assert {c["source"] for c in moving} == {"heard"}


def test_a_song_on_one_chord_is_in_that_key():
    assert chords.home_key([C(0, "F#m", 10), C(10, "B")]) == "F# minor"
    assert chords.home_key([C(0, "D", 10)]) == "D major"
    assert chords.home_key([C(0, "Dmaj7", 10)]) is None and chords.home_key([C(0, "F#5", 10)]) is None
    assert chords.home_key([C(0, "Cm"), C(2, "Eb"), C(4, "Bb")]) is None


def test_suggested_chords_fit_the_tune_and_fill_only_what_is_bare():
    note = lambda t, p: {"t": float(t), "d": 0.6, "p": p}
    tune = [note(b * 2 + i * 0.65, p) for b, ps in enumerate([(66, 69, 73), (71, 74, 78), (73, 76, 80), (66, 69, 73)])
            for i, p in enumerate(ps)]                                      # F#m, Bm, C#m, F#m spelled out
    bars = [0.0, 2.0, 4.0, 6.0, 8.0]
    found = chords.sources([C(0, "F#m", 8)])
    got = chords.suggested(tune, bars, "F# minor", found)
    assert [(c["t"], c["name"]) for c in got] == [(0.0, "F#m"), (2.0, "Bm"), (4.0, "C#m"), (6.0, "F#m")]
    assert {c["source"] for c in got} == {"suggested"}
    assert chords.suggested(tune, bars, "F# minor", chords.sources([C(0, "F#m"), C(2, "D"), C(4, "E"), C(6, "A")])) == []
    assert chords.suggested([], bars, "F# minor", found) == []


def test_a_song_off_concert_pitch_is_retuned_before_its_chords_are_named(tmp_path):
    import soundfile as sf
    t = np.arange(chords.SR * 4) / chords.SR
    sf.write(tmp_path / "m.wav", 0.3 * np.sin(2 * np.pi * 440 * 2 ** (35 / 1200) * t), chords.SR)
    mix, stems, k = chords.in_tune(tmp_path / "m.wav", {}, 35, tmp_path / "out")
    y, sr = sf.read(mix)
    peak = np.abs(np.fft.rfft(y)).argmax() * sr / len(y)
    assert abs(peak - 440) < 0.5 and abs(len(y) / sr - 4 * k) < 0.01 and stems == {}


# ------------------------------------------------------- one chord for a long time: suggestions laid in, and a line that flows
D = lambda t, d, n, s: {"t": t, "d": d, "name": n, "source": s}
flat = lambda cs: [(c["t"], c["d"], c["name"], c["source"]) for c in cs]


def test_combined_keeps_moving_chords_and_fills_only_the_ones_that_stand_still():
    bars = np.arange(0, 21, 2.0)
    found = [D(0, 2, "F#m", "home"), D(2, 2, "B", "heard"), D(4, 6, "F#m", "home"), D(10, 4, "F#m", "home"), D(14, 2, "E", "heard"), D(16, 4, "N", "heard")]
    guesses = [D(0, 4, "D", "suggested"), D(6, 2, "B", "suggested"), D(8, 2, "F#m", "suggested"), D(10, 4, "E", "suggested")]
    assert flat(chords.combined(found, guesses, bars)) == [
        (0, 2, "F#m", "home"), (2, 2, "B", "heard"), (4, 2, "F#m", "home"), (6, 2, "B", "suggested"), (8, 2, "F#m", "home"),
        (10, 4, "E", "suggested"), (14, 2, "E", "heard"), (16, 4, "N", "heard")]
    assert chords.combined(found, [], bars) == found                      # nothing to add: exactly what was heard


def test_combined_fills_a_blank_start():
    found, guesses = [D(8, 2, "C", "home"), D(10, 2, "G", "heard")], [D(1, 3, "Cm", "suggested"), D(4, 4, "Ab", "suggested")]
    assert flat(chords.combined(found, guesses, np.arange(0, 13, 2.0))) == flat(guesses + found)


def test_a_moving_song_gets_suggestions_only_where_a_chord_stands_still():
    C = lambda t, d, n: D(t, d, n, "heard")
    bars = np.arange(0, 21, 2.0)
    found = [C(0, 2, "F"), C(2, 2, "C"), C(4, 2, "Dm"), C(6, 8, "F"), C(14, 2, "Bb"), C(16, 2, "C"), C(18, 2, "F")]
    tune = [{"t": 2.0 * i, "d": 2.0, "p": p} for i, p in enumerate([65, 67, 65, 69, 67, 64, 72, 70, 67, 65])]
    got = chords.suggested(tune, bars, "F major", found)
    assert got and min(c["t"] for c in got) >= 6 and max(c["t"] + c["d"] for c in got) <= 14


SCALE = [{"t": 24, "d": 2, "p": 71}, {"t": 26, "d": 2, "p": 69}, {"t": 28, "d": 4, "p": 63}, {"t": 28, "d": 4, "p": 61}]
HOME = [D(0, 28, "F#m", "home"), D(28, 4, "B", "heard")]


def test_a_guess_does_not_rub_against_the_chord_that_sounds():
    bars, tune = np.arange(0, 21, 2.0), [{"t": 2.0 * i, "d": 2.0, "p": p} for i, p in enumerate([69, 69, 69, 69, 69, 69, 61, 64, 62, 65])]
    tune += [{"t": 14.0, "d": 2.0, "p": 60}, {"t": 18.0, "d": 2.0, "p": 66}]
    found = [D(0, 12, "F", "heard"), D(12, 2, "Bb", "heard"), D(14, 2, "C", "heard"), D(16, 2, "Dm", "heard"), D(18, 2, "F", "heard")]
    names = {c["name"] for c in chords.suggested(tune, bars, "F major", found)}
    assert len(names) > 1 and not names & {"A", "C#m", "F#m"}                                           # C# and E against F and C
    rap = [{"t": 2.0 * i, "d": 2.0, "p": p} for i, p in enumerate([56, 56, 60, 63, 56, 56, 57, 60, 64, 57])]        # a rapped G# C D#
    over = [D(0, 12, "Am", "heard"), D(12, 2, "Dm", "heard"), D(14, 2, "Em", "heard"), D(16, 2, "G", "heard"), D(18, 2, "Am", "heard")]
    assert not {c["name"] for c in chords.suggested(rap, bars, "A minor", over)} & {"G#", "G#m", "Ab"}


def test_a_held_note_still_gets_chords_that_move():
    bars = np.arange(0, 33, 2.0)
    got = chords.suggested([{"t": 0, "d": 24, "p": 66}] + SCALE, bars, "F# minor", HOME)
    assert len({c["name"] for c in got if c["t"] < 24}) >= 2
    assert all(c["name"] in ("F#m", "B", "D", "F#", "Bm") for c in got if c["t"] + c["d"] <= 24)       # each has the F# in it
    assert max(c["d"] for c in got if c["t"] + c["d"] <= 24) <= 4
    quiet = chords.suggested([{"t": 0, "d": 2, "p": 66}] + SCALE, bars, "F# minor", HOME)
    assert {c["name"] for c in quiet if c["t"] < 24} == {"F#m"}                                         # nobody plays a tune: home, no guess


def test_a_suggested_chord_never_runs_through_a_breath():
    bars, starts = np.arange(0, 33, 2.0), [0.0, 5.0, 11.5, 17.0]
    tune = [{"t": a, "d": b - a - 0.5, "p": 66} for a, b in zip(starts, starts[1:] + [24])] + SCALE
    got = chords.suggested(tune, bars, "F# minor", HOME, starts)
    for s in starts[1:]:
        assert not any(c["t"] < s - 0.01 and c["t"] + c["d"] > s + 0.01 for c in got), s                 # a chord starts with the phrase
    names = [c["name"] for c in got if c["t"] < 24]
    assert all(a != b for a, b in zip(names, names[1:]))                                                 # and they do not all sit on home


def test_the_flowing_line_glides_with_the_chords_and_never_stops():
    found = [{"t": 0, "d": 6, "name": "F#m"}, {"t": 6, "d": 6, "name": "B"}, {"t": 12, "d": 6, "name": "F#m"}]
    tune = [{"t": 0, "d": 6, "p": 66}, {"t": 6, "d": 6, "p": 71}, {"t": 12, "d": 6, "p": 66}]
    p = chords.flowing(tune, found, "F# minor", 30.0)
    assert len(p) == 751 and np.isfinite(p).all()                         # 25 a second, also after the last note
    assert np.abs(np.diff(p)).max() < 0.7                                 # slides, no steps
    at = lambda t: round(float(p[int(t * 25)])) % 12
    assert at(3) in (1, 6, 9) and at(9) in (3, 6, 11) and at(3) != at(9)  # a note of the chord that sounds


@pytest.mark.unit
def test_suggested_chords_follow_what_sounds_and_change_where_it_jumps():
    fps, bars = 10.0, [0, 2, 4, 6, 8, 10, 12]
    sounds = lambda *spans: np.array([[1.0 if p in tones else 0.05 for a, b, tones in spans for _ in range(int((b - a) * fps))] for p in range(12)])
    home = [{"t": 0, "d": 12, "name": "Am", "source": "home"}]
    am, f, dm = (9, 0, 4), (5, 9, 0), (2, 5, 9)
    C = sounds((0, 4.7, am), (4.7, 8, f), (8, 12, dm))
    got = chords.suggested([], bars, "A minor", home, sound=(C, fps, np.array([4.7, 8.0])))
    assert [(round(c["t"], 1), c["name"]) for c in got] == [(0, "Am"), (4.7, "F"), (8, "Dm")]
    steady = chords.suggested([], bars[:4], "A minor", [{**home[0], "d": 6}], sound=(sounds((0, 6, am)), fps, np.array([1.3, 3.1, 4.9])))
    assert {c["name"] for c in steady} == {"Am"} and len(steady) == 1       # the notes jump about, the chord holds: one chord
    clash = chords.suggested([], bars, "A minor", home, sound=(sounds((0, 12, (9, 1, 4))), fps, np.zeros(0)))
    assert not {c["name"] for c in clash} & {"A", "F#m", "C#", "C#m"}       # C# against the C that home holds
