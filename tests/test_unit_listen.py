"""Ear exam, level 1 (pulse) and level 2 (memory). Unit tests use made-up songs; the `real` ones
use recordings with human-checked labels (python -m tests.datasets fetch-all)."""
from pathlib import Path

import numpy as np
import pytest

import facts
import listen

unit = pytest.mark.unit


def song(form: str, seed=0):
    """Bars of random notes from a letter per bar, e.g. "abcdabcd": same letter = same bar, slightly re-played."""
    rng = np.random.default_rng(seed)
    bars = {c: rng.random((listen.STEPS, 12)) ** 3 for c in sorted(set(form))}
    return np.array([bars[c] + 0.05 * rng.random((listen.STEPS, 12)) for c in form])


@unit
def test_pulse_of_a_steady_song():
    beats = np.arange(0, 60, 0.5)
    p = listen.pulse(beats, beats[::4])
    assert (p["bpm"], p["bar_beats"], p["steady"], p["doubtful"]) == (120.0, 4, 1.0, [])


@unit
def test_pulse_admits_where_it_lost_count():
    beats = np.arange(0, 60, 0.5)
    bars = [b for b in beats[::4] if b != 20.0]   # one bar line missed: that bar has 8 beats
    assert listen.pulse(beats, bars)["doubtful"] == [18.0]


@unit
def test_speeding_up_slowly_is_still_steady():
    beats = np.cumsum(np.linspace(0.6, 0.45, 120))
    assert listen.pulse(beats, beats[::4])["steady"] == 1.0


@unit
@pytest.mark.parametrize("switch", [40.0, 80.0])   # mostly slow, then mostly fast
def test_keeps_one_count_when_the_clapping_flips_speed(switch):
    beats = np.r_[np.arange(0, switch, 0.4), np.arange(switch, 120, 0.8)]
    fast, slow = np.arange(0, switch, 1.6), np.arange(switch, 120, 3.2)
    b, d, flipped = listen.one_speed(beats, np.r_[fast, slow])
    gap = 0.4 if switch == 80.0 else 0.8
    assert flipped and np.mean(np.abs(np.diff(b) - gap) < 0.01) > 0.95
    assert np.mean(np.abs(np.diff(d) - 4 * gap) < 0.01) > 0.9


@unit
def test_a_real_change_of_tempo_is_left_alone():
    beats = np.r_[np.arange(0, 60, 0.38), np.arange(60, 120, 0.58)]   # B.Y.O.B.: 158 then 103
    b, d, flipped = listen.one_speed(beats, beats[::4])
    assert not flipped and len(b) == len(beats)


@unit
def test_keep_clapping_when_the_music_stops():
    beats = np.arange(0, 60, 0.5) + np.random.default_rng(0).normal(0, 0.01, 120)
    got = listen.keep_clapping(beats, 29.9, 4.0)
    want = np.arange(30, 33.9, 0.5)
    assert len(got) == len(want) and np.max(np.abs(np.array(got) - want)) < 0.07


@unit
@pytest.mark.parametrize("form,loop", [("abcd" * 4, (4, 4)), ("abcdef" * 5, (6, 5)), ("ab" * 6, (2, 6)),
                                       ("abcdefgh", (8, 1)), ("abcd" * 3 + "x", (4, 3))])
def test_hears_the_round_that_repeats(form, loop):
    assert listen.find_loop(listen.alike(song(form)), 0, len(form)) == loop


@unit
def test_same_sound_but_different_notes_is_a_new_part():
    notes = listen.alike(song("abcdefghabcd"))
    assert listen.really_the_same(notes, [(0, 4), (4, 8), (8, 12)], ["A", "A", "A"]) == ["A", "B", "A"]


@unit
def test_unsure_when_it_claps_where_nothing_was_heard():
    act = np.full((50 * 40, 2), 1e-3)
    beats = np.arange(0, 39, 0.5)
    for i, b in enumerate(beats):
        act[int(b * 50), 1 if i % 4 == 0 else 0] = 0.98
    assert not listen.count(beats, beats[::4], act, 50)[2]["unsure"]
    assert listen.count(beats + 0.25, beats[::4] + 0.25, act, 50)[2]["unsure"]


@unit
def test_writes_down_a_wobbly_tune():
    t = np.arange(300)
    pitch = np.repeat([60.0, 64.0, 64.0], 100) + 0.3 * np.sin(t / 3) + 0.2   # vibrato, a little sharp
    onset = np.where(np.isin(t, (0, 100, 200)), 3.0, 0.0)                     # the 64 is sung twice
    got = listen.write_tune(pitch, onset, np.ones(300))
    assert [n["p"] for n in got] == [60, 64, 64]
    assert np.allclose([n["t"] for n in got], [0, 1, 2], atol=0.03)
    assert listen.write_tune(np.full(50, np.nan), np.zeros(50), np.zeros(50)) == []


@unit
def test_bass_is_the_lowest_held_note_whoever_plays_it():
    sr, t = 11025, np.arange(11025 * 4) / 11025
    note = lambda m: sum(np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * k * t) / k for k in (1, 2, 3))
    y = np.where(t < 2, note(43) + note(59) + note(62), note(48) + note(64) + note(67))
    y[t >= 3] = 0
    got = listen.lowest_tones(y, sr, np.arange(0, 4.1, 0.5))
    assert list(got[[0, 1, 2, 4]]) == [43, 43, 43, 48] and np.isnan(got[-1])


@unit
def test_the_bass_as_a_line_keeps_its_slide():
    sr, t = 11025, np.arange(11025 * 6) / 11025
    m = np.interp(t, [0, 2, 4, 6], [40, 40, 45, 45])           # hold, slide up, hold
    phase = 2 * np.pi * np.cumsum(440 * 2 ** ((m - 69) / 12)) / sr
    got = listen.lowest_line(sum(np.sin(k * phase) / k for k in (1, 2, 3)) + np.sin(2 * np.pi * 330 * t), sr)
    at = lambda s: got["pitch"][int(s * got["fps"])]
    assert np.allclose([at(1), at(3), at(5)], [40, 42.5, 45], atol=0.35)


@unit
def test_rounds_vote_on_the_repeating_bass():
    beats = np.arange(0, 32, 1.0)
    tones = np.tile([40.0, 40, 43, 45, 47, 47, 45, 43], 4)
    tones[3], tones[10], tones[17] = 60, np.nan, 28       # a wrong note, a missed one, an octave slip
    part = [{"label": "A", "bar": 1, "bars": 8, "loop_bars": 2, "times": 4}]
    (g,) = listen.ground(tones, beats, beats[::4], part)
    assert g["pattern"] == [40, 40, 43, 45, 47, 47, 45, 43] and g["rounds"] == 4 and g["agree"] > 0.9


@unit
def test_a_drone_is_what_never_stops():
    sr, t = 11025, np.arange(11025 * 24) / 11025
    tone = lambda m: np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t)
    tune = sum(tone(m) * ((t // 3).astype(int) % 4 == i) for i, m in enumerate((62, 64, 67, 69)))
    assert listen.always_there(0.3 * tone(54) + tune, sr)[0] == 6      # a quiet F sharp under a loud tune


@unit
def test_one_note_or_several():
    t = np.arange(16000) / 16000
    note = lambda f: sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3))
    f0 = np.full(100, 220.0)
    assert np.median(listen.alone(note(220), 16000, f0)) > 0.95
    assert np.median(listen.alone(note(220) + note(277) + note(330), 16000, f0)) < listen.ONE_NOTE


@unit
def test_hum_keeps_the_slide_and_the_silence():
    line = {"pitch": np.r_[np.linspace(57, 69, 100), np.full(50, np.nan)], "loud": np.ones(150)}   # A3 up to A4
    y = listen.hum(line, sr=8000)
    speed = lambda a, b: np.sum(np.diff(np.sign(y[a:b])) > 0) * 8000 / (b - a)
    assert len(y) == 12000 and np.max(np.abs(y[8400:])) < 1e-6
    assert speed(200, 1000) < 250 and speed(7000, 7800) > 400
    assert not listen.hum({"pitch": np.full(5, np.nan), "loud": np.ones(5)}).any()


# ------------------------------------------------------------------ real recordings
@pytest.mark.real
def test_follows_a_guitar_solo_and_knows_a_strum():
    from tests import datasets
    items = [i for i in datasets.all_items() if i["dataset"] == "guitarset"]
    if not items:
        pytest.skip("no labelled guitar fetched")
    right, clear = [], {"solo": [], "comp": []}
    for it in items:
        s = listen.follow(it["audio"])
        clear[it["id"][-4:]].append(np.mean(s["clear"][np.isfinite(s["pitch"])]))
        if it["id"].endswith("solo"):
            for n in it["truth"]["layers"]["guitar"]["notes"]:
                mid = s["pitch"][int((n["t"] + 0.2 * n["d"]) * 100):int((n["t"] + 0.8 * n["d"]) * 100) + 1]
                right.append(np.isfinite(mid).any() and abs(np.nanmedian(mid) - n["p"]) < 0.6)
    print("\nguitar solo", round(float(np.mean(right)), 2), {k: round(float(np.mean(v)), 2) for k, v in clear.items()})
    assert np.mean(right) >= 0.85 and np.mean(clear["solo"]) > np.mean(clear["comp"]) + 0.2


@pytest.mark.real
def test_finds_the_drone_under_indian_recordings():
    import librosa
    from tests import datasets
    items = [i for i in datasets.all_items() if i["dataset"].startswith("saraga") and i["truth"].get("tonic_hz")]
    if not items:
        pytest.skip("no Indian recordings fetched")
    place = [listen.always_there(librosa.load(i["audio"], sr=11025, duration=150)[0], 11025)
             .index(round(69 + 12 * np.log2(i["truth"]["tonic_hz"] / 440)) % 12) for i in items]
    print("\nhome note ranked", [p + 1 for p in place])
    assert max(place) <= 1 and place.count(0) >= 0.8 * len(place)


@pytest.mark.real
def test_writes_down_real_singers():
    from tests import datasets
    from tests.metrics import note_f1
    items = [i for i in datasets.all_items() if i["dataset"] == "vocadito"]
    if not items:
        pytest.skip("no labelled singers fetched")
    f = [note_f1(i["truth"]["layers"]["melody"]["notes"], listen.tune(i["audio"])) for i in items]
    f = [x["f1"] if isinstance(x, dict) else x for x in f]
    print("\ntune", np.round(f, 2), round(float(np.mean(f)), 2))
    assert np.mean(f) >= 0.58


@pytest.mark.real
def test_level_1_on_every_beat_labelled_recording(tmp_path):
    """MusicNet's "1" is not scored: its labels start the bar count at the first note, ignoring pickups."""
    import librosa
    import soundfile as sf
    import pipeline
    from tests import datasets
    from tests.metrics import beat_f
    from tests.test_datasets import first_event
    floor = {"tinyaam": 0.9, "guitarset": 0.8, "pop909": 0.8, "musicnet": 0.5}
    got, wrong, owned_up = {}, 0, 0
    for it in datasets.all_items():
        if it["dataset"] not in floor or not it["truth"].get("beats"):
            continue
        T, s = it["truth"], first_event(it["truth"])
        y, sr = librosa.load(it["audio"], sr=22050, offset=s, duration=90)
        wav = tmp_path / "clip.wav"
        sf.write(wav, y, sr)
        b, d, p = listen.count(*pipeline.beat_times(wav, with_activations=True), pipeline.BEAT_FPS)
        cut = lambda k: [x - s for x in T[k] if s <= x < s + len(y) / sr]
        sc = [beat_f(cut("beats"), list(b))] + ([beat_f(cut("downbeats"), list(d))] if it["dataset"] != "musicnet" else [])
        got.setdefault(it["dataset"], []).append(np.mean(sc))
        if min(sc) < 0.8:
            wrong, owned_up = wrong + 1, owned_up + p["unsure"]
    if not got:
        pytest.skip("no labelled songs fetched")
    print("\n", {k: round(float(np.mean(v)), 2) for k, v in got.items()}, f"wrong {wrong}, admitted {owned_up}")
    for k, v in got.items():
        assert np.mean(v) >= floor[k], k
    assert owned_up >= 0.6 * wrong   # 6 of 9 on 2026-12-22: guards against getting worse, not the goal


def _labelled():
    from tests import datasets
    try:
        return [i for i in datasets.all_items() if i["dataset"] == "tinyaam" and i["truth"].get("sections")]
    except Exception:
        return []


@pytest.mark.real
def test_level_1_and_2_on_recordings():
    from tests.metrics import beat_f, boundary_hit
    items = _labelled()
    if not items:
        pytest.skip("no labelled songs fetched")
    clap, mute, parts, false_alarm = [], [], [], []
    for it in items:
        T, r = it["truth"], listen.listen(Path(it["audio"]))
        true_beats = np.asarray(T["beats"], float)
        clap.append(beat_f(T["beats"], r["beats"]))
        for t0 in np.linspace(20, true_beats[-1] - 10, 5):   # mute 4 s, keep clapping
            want = true_beats[(true_beats >= t0) & (true_beats < t0 + 4)]
            got = np.asarray(listen.keep_clapping(r["beats"], t0, 4))
            mute.append(np.mean([np.min(np.abs(got - w)) < 0.1 for w in want]) if len(want) and len(got) else 0.0)
        true = [s["t"] for s in T["sections"] if s["t"] > 0]
        mine = [s["t"] + i * s["d"] / s["times"] for s in r["sections"] for i in range(s["times"])]
        mine = [t for t in mine if t > 0.5]
        parts.append(boundary_hit(true, mine, 1.0))
        false_alarm.append(1 - boundary_hit(mine, true, 1.0))
    print(f"\nclap {np.mean(clap):.2f}  mute {np.mean(mute):.2f}  parts {np.mean(parts):.2f}  false alarms {np.mean(false_alarm):.2f}")
    assert np.mean(clap) >= 0.9 and np.mean(mute) >= 0.8
    assert np.mean(parts) >= 0.9 and np.mean(false_alarm) <= 0.15


def _band(roots, minor, sr=22050, beat=0.5, per=4):
    """`per` beats of each triad with its root in the bass."""
    t = np.arange(int(sr * beat * per)) / sr
    tone = lambda m, a: a * sum(np.sin(2 * np.pi * k * 440 * 2 ** ((m - 69) / 12) * t) / k ** 2 for k in (1, 2, 3))
    return np.concatenate([tone(36 + r, 0.5) + sum(tone(60 + r + i, 0.2) for i in (0, 3 if m else 4, 7))
                           for r, m in zip(roots, minor)]).astype(np.float32)


@pytest.mark.unit
def test_chords_follow_the_bass_and_repeats_are_written_once():
    y = _band([0, 9, 5, 7] * 2, [0, 1, 0, 0] * 2)            # C Am F G, twice, one bar each
    beats, bars = np.arange(33) * 0.5, np.arange(9) * 2.0
    found = listen.chords_over_bass(y, 22050, beats, bars, np.repeat([36, 45, 41, 43] * 2, 4).astype(float))
    assert [c["name"] for c in found] == ["C", "Am", "F", "G"] * 2
    assert [c["t"] for c in found] == list(bars[:-1])
    part = {"label": "A", "bar": 1, "loop_bars": 4, "times": 2}
    wrong = [dict(c) for c in found]
    wrong[5]["name"] = "A"                                    # one round misheard: agreement drops
    got = listen.chart(wrong, beats, bars, [part])
    assert got[0]["rounds"] == 2 and got[0]["agree"] < 1
    assert [b[0] for b in listen.chart(found, beats, bars, [part])[0]["bars"]] == ["C", "Am", "F", "G"]


@pytest.mark.unit
def test_no_chord_named_in_silence():
    y = np.r_[_band([0], [0]), np.zeros(22050 * 2, np.float32)]
    found = listen.chords_over_bass(y, 22050, np.arange(9) * 0.5, [0, 2, 4], [36.0] * 4 + [np.nan] * 4)
    assert [c["name"] for c in found] == ["C"] and found[0]["d"] <= 2.5


@pytest.mark.real
def test_sung_line_when_the_voice_and_the_mix_differ_in_length():
    v = 0.3 * np.sin(2 * np.pi * 220 * np.arange(44100 * 4) / 44100).astype(np.float32)
    for n in (len(v) - 900, len(v) + 900):
        assert abs(np.nanmedian(listen.sung_line(v, np.resize(v, n), 44100)["pitch"]) - 57) < 0.5


@pytest.mark.real
def test_transcribe_finds_the_chords_on_recordings():
    from tests import datasets
    from tests.test_datasets import chord_scores
    try:
        items = [i for i in datasets.all_items() if i["truth"].get("chords") and i["id"] in
                 ("0001", "00_Rock1-130-A_comp", "00_Jazz1-130-D_comp")]
    except Exception:
        items = []
    if not items:
        pytest.skip("no recordings with chords fetched")
    right = [chord_scores(i["truth"]["chords"], listen.transcribe(Path(i["audio"]))["chords"])["chord_majmin"] for i in items]
    print(f"\nchords {np.round(right, 2)}")
    assert np.mean(right) >= 0.8


@pytest.mark.unit
def test_rumble_below_the_range_is_not_a_note():
    c = np.zeros(66)
    c[:3] = 1.0, 0.6, 0.2                       # energy spilling in from under the lowest note
    assert listen.lowest_in(c, 0.01) is None
    c[14] = 0.9
    assert listen.lowest_in(c, 0.01) == 14


@pytest.mark.unit
@pytest.mark.parametrize("texture", ["drone", "harmonic"])
def test_transcribe_asks_what_the_song_can_answer(monkeypatch, tmp_path, texture):
    import soundfile as sf
    import chords
    import pipeline
    import style
    y = 0.2 * _band([5, 10, 0, 5], [0, 0, 0, 0], sr=44100)            # F Bb C F
    stems = {}
    for k in ("vocals", "drums", "bass", "guitar", "piano", "other"):
        stems[k] = tmp_path / f"{k}.wav"
        sf.write(stems[k], y if k == "other" else 0 * y, 44100)
    sf.write(tmp_path / "m.wav", y, 44100)
    beats = [i * 0.5 for i in range(16)]
    monkeypatch.setattr(pipeline, "separate", lambda *a: stems)
    monkeypatch.setattr(style, "hear_texture", lambda s: {"texture": texture, "has_bass": False})
    monkeypatch.setattr(listen, "listen", lambda w: {"beats": beats, "downbeats": beats[::4], "sections": [
        {"label": "A", "bar": 1, "loop_bars": 4, "times": 1}]})
    monkeypatch.setattr(listen, "sung_line", lambda *a: {"pitch": np.full(800, np.nan)})
    monkeypatch.setattr(chords, "_btc_segments", lambda w: None)       # and without the trained model
    got = listen.transcribe(tmp_path / "m.wav")
    assert np.isfinite(got["bass"]["pitch"]).any()                         # the lowest voice, though nobody plays a bass
    assert [c["name"] for c in got["chords"]] == ["F", "Bb", "C", "F"]       # a drone does not take the chords away
    assert ("raga" in got) == (texture == "drone")


@pytest.mark.unit
def test_a_slow_song_may_change_chord_in_mid_bar():
    # The Fruits: 77 beats a minute, two chords to a bar, and a bass too faint to help
    y = _band([7, 0, 3, 2] * 2, [1, 1, 0, 0] * 2, beat=0.8, per=2)          # Gm Cm Eb D
    y = y + 0.2 * sum(np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * np.arange(len(y)) / 22050) for p in (55, 62, 67))   # open strings ring on
    found = listen.chords_over_bass(y, 22050, np.arange(17) * 0.8, np.arange(5) * 3.2, np.full(16, np.nan),
                                    [(1.6 * i, 1.6 * i + 1.6, n) for i, n in enumerate(["Gm", "Cm", "Eb", "D"] * 2)])
    assert [c["name"] for c in found] == ["Gm", "Cm", "D#", "D"] * 2


@pytest.mark.unit
def test_rounds_of_a_part_get_the_same_chords():
    beats, bars = np.arange(24) * 0.5, np.arange(7) * 2.0                   # three rounds of two bars
    part = [{"bar": 1, "loop_bars": 2, "times": 3}]
    heard = [{"t": 0.0, "d": 3.0, "name": "Gm"}, {"t": 3.0, "d": 1.0, "name": "D"}, {"t": 4.0, "d": 4.0, "name": "Gm"},   # the D missed
             {"t": 8.0, "d": 3.0, "name": "Gm"}, {"t": 11.0, "d": 1.0, "name": "D"}]
    got = listen.same_each_round(heard, beats, bars, part)
    assert [(c["t"], c["d"], c["name"]) for c in got] == [(0, 3, "Gm"), (3, 1, "D"), (4, 3, "Gm"), (7, 1, "D"), (8, 3, "Gm"), (11, 1, "D")]
    assert listen.same_each_round(heard[:3], beats, bars, [{**part[0], "times": 2}]) == heard[:3]      # two rounds: no majority


@pytest.mark.unit
def test_only_a_part_that_swallows_the_song_is_cut_by_layers():
    X = np.zeros((40, 3)); X[:20, 0], X[20:, 1] = 1, 1
    X += np.random.default_rng(0).normal(0, 0.05, X.shape)
    assert [p[:2] for p in listen.split_giant([(0, 40, "0A", 0.5)], X)] == [(0, 20), (20, 40)]
    apart = [(0, 20, "0A", 0.5), (20, 40, "1B", 0.5)]
    assert listen.split_giant(apart, X) == apart


@pytest.mark.unit
def test_a_faint_change_heard_in_every_round_is_a_change():
    y = _band([7, 2] * 4, [1, 0] * 4, per=4)                                # Gm D, one bar each, four times
    ring = sum(np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * np.arange(len(y)) / 22050) for p in (55, 58, 62))
    n = len(y) // 32                                                        # Gm rings on, loudly, under all of it
    args = (y + ring * 0.15, 22050, np.arange(33) * n / 22050, np.arange(9) * 4 * n / 22050, np.full(32, np.nan))
    names = lambda **k: [c["name"] for c in listen.chords_over_bass(*args, **k)]
    assert names() == ["Gm"]
    assert names(sections=[{"label": "A", "bar": 1, "loop_bars": 2, "times": 4}]) == ["Gm", "D"] * 4
    rounded = args[2] + np.resize([0.0, 0.023, -0.023], 33)                   # beat times a frame or so off the bar lines
    found = listen.chords_over_bass(args[0], 22050, rounded, *args[3:], sections=[{"label": "A", "bar": 1, "loop_bars": 2, "times": 4}])
    assert [c["name"] for c in found] == ["Gm", "D"] * 4


@pytest.mark.unit
def test_a_drone_in_the_bass_does_not_name_the_chords():
    y = _band([2, 7, 9, 2] * 2, [1, 1, 0, 1] * 2)                          # Dm Gm A Dm
    y = y + 1.0 * np.sin(2 * np.pi * 73.42 * np.arange(len(y)) / 22050)     # over a D that never stops
    found = lambda tones: [c["name"] for c in listen.chords_over_bass(y, 22050, np.arange(33) * 0.5, np.arange(9) * 2.0, tones)]
    right = ["Dm", "Gm", "A", "Dm", "Gm", "A", "Dm"]
    assert found(np.full(32, 38.0)) == found(np.full(32, np.nan)) == right


# ------------------------------------------------------- five parts for every song, whoever plays
@unit
def test_a_drum_slides_between_the_semitones_and_a_bass_plays_them():
    line = lambda p: {"pitch": np.asarray(p, float), "loud": np.ones(len(p))}
    skin = line(42 + np.tile(np.linspace(0.9, -0.9, 40), 20))                     # a tabla's low skin, around F#
    bass = line(np.repeat([36, 39, 34, 32, 36, 43] * 4, 40) + 0.03)
    drone = line(np.full(800, 38.0))
    walking = line(np.concatenate([np.linspace(p - 0.5, p + 0.5, 40) for p in (33, 36, 40, 43, 45, 41, 38, 34)] * 3))
    assert listen.is_drum(skin) and listen.is_drum(skin, strong=False)
    assert not any(listen.is_drum(x) for x in (bass, drone, walking))
    assert listen.is_drum(walking, strong=False)                                    # a faint one is leftovers
    assert not listen.is_drum(line(bass["pitch"] - 0.4), tuned=-0.4)                # a flat recording is still in tune with itself
    assert not listen.is_drum(line([np.nan] * 50))


@unit
def test_lowest_line_stays_below_middle_c():
    import listen
    t = np.arange(22050 * 3) / 22050
    tone = lambda m: np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t) * 0.3
    low, high = listen.lowest_line(tone(43) + tone(67), 22050), listen.lowest_line(tone(67), 22050)
    assert abs(np.nanmedian(low["pitch"]) - 43) < 0.3 and not np.isfinite(high["pitch"]).any()


@unit
def test_lead_line_finds_the_tune_over_a_chord_and_writes_it_down():
    import listen
    sr, line = 22050, [72, 76, 79, 76]
    t = np.arange(sr) / sr
    tone = lambda m, a: a * np.sin(2 * np.pi * 440 * 2 ** ((m + 0.3 - 69) / 12) * t)      # 30 cents sharp
    y = np.concatenate([tone(m, 0.4) + tone(55, 0.12) + tone(60, 0.12) for m in line])
    notes = listen.as_notes(listen.lead_line(y, sr))
    assert [n["p"] for n in notes] == line
    assert all(abs(n["t"] - i) < 0.15 for i, n in enumerate(notes))
    assert listen.as_notes({"pitch": np.full(50, 60.6), "loud": np.ones(50), "fps": 50}, 0.4)[0]["p"] == 60
    mixed = {"pitch": np.r_[np.full(50, 42.05), np.linspace(44.4, 43.6, 50), np.full(50, 45.35)], "loud": np.ones(150), "fps": 100}
    assert [n["p"] for n in listen.as_notes(mixed)] == [42, 44, 45]
    assert [n["p"] for n in listen.as_notes(mixed, steady=True)] == [42]              # not the slide, not the one between two keys


# ------------------------------------------------------- the tune when nobody sings, and sound that does not die away
@pytest.mark.unit
def test_one_clear_instrument_is_followed_with_its_slides_and_in_its_own_octave():
    sr = 22050; t = np.arange(6 * sr) / sr
    p = 66 + 2 * np.clip(t - 3, 0, 1)                                    # holds F#4, slides up to G#4
    f = np.cumsum(440 * 2 ** ((p - 69) / 12)) / sr
    y = 0.3 * sum(np.sin(2 * np.pi * k * f) / k for k in range(1, 6))
    line, notes = listen.played_line(y, np.ones(600, bool), sr)
    mid = line["pitch"][50:550]
    assert line["fps"] == 100 and np.isfinite(mid).mean() > 0.95
    assert np.nanmax(np.abs(mid - p[(np.arange(50, 550) * sr // 100)])) < 0.5   # the slide itself, not steps
    assert {n["p"] for n in notes} >= {66, 68} and {n["p"] for n in notes} <= {66, 67, 68}
    assert not np.isfinite(listen.played_line(y, np.zeros(600, bool), sr)[0]["pitch"]).any()   # somebody sings: no lead


@pytest.mark.unit
def test_a_chord_held_for_a_minute_never_fades():
    sr = 8000
    y = listen.pad([(0, 50, [54, 57, 61]), (50, 2, [59, 63, 66])], 52 * sr, sr)
    level = np.sqrt((y.reshape(-1, sr) ** 2).mean(1))                    # one second at a time
    assert level.min() > 0.4 * level.max()
    assert np.abs(np.diff(y)).max() < 0.5 * np.abs(y).max()              # no click where the chord changes
    assert not listen.pad([], sr, sr).any()


@pytest.mark.unit
def test_phrases_start_after_a_breath_or_a_deep_dip():
    on, loud = np.ones(4000, bool), np.ones(4000)
    on[500:530] = on[900:910] = False                                    # 0.3 s is a breath, 0.1 s a consonant
    on[3000:] = False
    on[3500:3520] = True                                                 # 0.2 s of sound is no phrase
    loud[1800:1840] = 0.1                                                # echo hides the breath, but the sound dips
    got = [(x["t"], round(x["t"] + x["d"], 2)) for x in listen.phrases(on, loud)]
    assert got[0] == (0, 5) and got[-1][1] == 30 and len(got) == 3
    assert got[1][0] == 5.3 and 18 <= got[2][0] <= 18.4
    assert listen.phrases(np.zeros(100, bool), np.zeros(100)) == []


@pytest.mark.unit
def test_an_empty_bass_track_is_not_called_a_drum():
    sr = 22050; t = np.arange(8 * sr) / sr
    slide = 1e-4 * np.sin(2 * np.pi * np.cumsum(92.5 * 2 ** ((0.9 - 3.6 * (t % 0.5)) / 12)) / sr)     # what separation leaves behind
    guitar = 0.2 * np.sin(2 * np.pi * np.where(t % 2 < 1, 110.0, 146.83) * t)
    assert not listen.drum_below(slide, guitar, sr, has_bass=False)
    assert listen.drum_below(slide * 5000, guitar, sr)                                                  # the same sound, loud, is one
    assert listen.drum_below(slide * 0, slide * 5000, sr, has_bass=False)                               # and when it leaked into the rest


@pytest.mark.unit
def test_harmony_jumps_where_the_notes_change_and_never_in_silence():
    sr, t = 22050, np.arange(4 * 22050) / 22050
    tone = lambda notes: sum(np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t) for m in notes) * 0.1
    y = np.concatenate([tone((60, 64, 67)), tone((62, 65, 69)), np.zeros(4 * sr), tone((62, 65, 69))])
    y[::sr // 2] += 0.5                                          # clicks, like a drum: not harmony
    chroma, fps, jumps = listen.harmony_jumps(y, sr)
    assert chroma.shape[0] == 12 and abs(chroma.shape[1] / fps - 16) < 0.3
    assert np.abs(jumps - 4).min() < 0.3                         # C to Dm
    assert not ((jumps > 0.5) & (jumps < 3.4)).any() and not ((jumps > 8.7) & (jumps < 11.3)).any()
    assert len(listen.harmony_jumps(y[:sr // 2], sr)[2]) == 0    # too short to compare anything
