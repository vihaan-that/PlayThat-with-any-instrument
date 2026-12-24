import numpy as np
import pytest

import pipeline
from tests.metrics import chord_accuracy, note_f1, roman, wer

pytestmark = pytest.mark.unit


def N(t, d, p, a=0.8):
    return {"t": t, "d": d, "p": p, "a": a}


def test_metrics_perfect():
    x = [N(0, 0.5, 60), N(0.5, 0.5, 64), N(1.0, 0.5, 67)]
    c = [{"t": 0, "d": 1, "name": "C"}, {"t": 1, "d": 1, "name": "Am"}]
    assert note_f1(x, x) == 1.0
    assert chord_accuracy(c, c) == 1.0
    assert wer("a b", "a b") == 0


def test_roman():
    assert roman("G", "C major") == "V"
    assert roman("Am", "C major") == "vi"
    assert roman("Bb", "F major") == "IV"


def test_roman_qualities():
    assert roman("C7", "C major") == "I7"
    assert roman("Cmaj7", "C major") == "Imaj7"
    assert roman("Am7", "C major") == "vi7"
    assert roman("Csus4", "C major") == "Isus4"
    assert roman("E5", "C major") == "III5"
    assert roman("C/E", "C major") == "I"
    assert roman("Bdim", "C major") == "vii°"
    assert roman("Bb", "C major") == "bVII"
    assert roman("F#m", "A major") == "vi"
    assert roman("Dm", "A minor") == "iv"


def test_other_metrics():
    from tests.metrics import beat_f, boundary_hit, coverage_of
    assert beat_f([0.5, 1.0, 1.5, 2.0], [0.5, 1.0, 1.5, 2.0]) == 1.0
    assert beat_f([0.5, 1.0, 1.5, 2.0], []) == 0.0
    assert boundary_hit([1.0, 2.0], [1.05, 5.0], 0.1) == 0.5
    assert coverage_of([N(0, 1, 60)], [(0, 2)]) == 0.5
    assert note_f1([N(0, 1, 60)], [N(0, 1, 72)]) == 0.0
    assert note_f1([N(0, 1, 60)], [N(0, 1, 72)], octave_free=True) == 1.0
    assert note_f1([], []) == 1.0 and note_f1([N(0, 1, 60)], []) == 0.0
    assert wer("a b c d", "a x c") == 0.5


def test_mono_line_keeps_highest_overlapping():
    # louder note wins an overlap; the earlier note is cut at the later one's onset
    out = pipeline.mono_line([N(0, 1.0, 60, 0.5), N(0.5, 1.0, 64, 0.9)])
    assert [(n["t"], n["p"]) for n in out] == [(0, 60), (0.5, 64)]
    assert out[0]["d"] == pytest.approx(0.5)
    # a quieter overlapping note is dropped
    out = pipeline.mono_line([N(0, 1.0, 60, 0.9), N(0.5, 1.0, 64, 0.5)])
    assert [n["p"] for n in out] == [60]
    # blips shorter than min_dur are dropped
    assert pipeline.mono_line([N(0, 0.05, 60)]) == []


def test_cleanup_poly_merges_restrike_within_150ms():
    out = pipeline.cleanup_poly([N(0, 0.5, 60, 0.5), N(0.1, 0.5, 60, 0.8)])
    assert len(out) == 1
    assert out[0]["t"] == 0 and out[0]["d"] == pytest.approx(0.6) and out[0]["a"] == 0.8
    # a restrike after 150 ms or more is kept
    assert len(pipeline.cleanup_poly([N(0, 0.5, 60), N(0.2, 0.5, 60)])) == 2
    # quiet note on an overtone (octave) of a louder sounding note is removed
    out = pipeline.cleanup_poly([N(0, 1, 48, 0.9), N(0.2, 0.5, 60, 0.3)])
    assert [n["p"] for n in out] == [48]


def test_snap_chords_moves_to_onset_within_0_6s():
    chords = [{"t": 0.0, "d": 2.0, "name": "C"}, {"t": 2.0, "d": 2.0, "name": "G"}]
    notes = [N(0.0, 1, 60), N(2.3, 1, 67)]
    out = pipeline.snap_chords(chords, notes)
    assert [c["t"] for c in out] == [0.0, 2.3]
    assert out[0]["d"] == pytest.approx(2.3) and out[1]["d"] == pytest.approx(1.7)
    # nearest onset farther than the window: chord stays put
    out = pipeline.snap_chords(chords, [N(0.0, 1, 60), N(3.0, 1, 67)])
    assert [c["t"] for c in out] == [0.0, 2.0]
    # no notes: returned unchanged
    assert pipeline.snap_chords(chords, []) == chords


def test_harte_notation():
    from tests.metrics import parse_chord
    pairs = [("C:maj", "C"), ("C:min", "Cm"), ("A:min7", "Am7"), ("G:7", "G7"), ("C:maj7", "Cmaj7"),
             ("G:sus4", "Gsus4"), ("E:5", "E5"), ("C:maj/3", "C/E")]
    for h, short in pairs:
        assert parse_chord(h)[:2] == parse_chord(short)[:2], h
    assert parse_chord("N") is None and parse_chord("X") is None
    assert roman("A:min", "C:major".replace(":", " ")) == "vi"


def test_chord_accuracy_partial_ignores_n():
    ref = [{"t": 0, "d": 1, "name": "C"}, {"t": 1, "d": 1, "name": "N"}, {"t": 2, "d": 1, "name": "Am"}]
    est = [{"t": 0, "d": 1, "name": "C"}, {"t": 1, "d": 1, "name": "G"}, {"t": 2, "d": 1, "name": "F"}]
    assert chord_accuracy(ref, est) == pytest.approx(0.5)


# ----------------------------------------------------------------- Task 4: coverage + group layers
def test_all_groups_become_layers():
    fake = {"violin": [N(i, 0.5, 60) for i in range(10)], "synth_lead": [N(i, 0.5, 72) for i in range(9)],
            "flutes": [N(i, 0.5, 80) for i in range(3)], "drums": [N(i * 0.1, 0.1, 36) for i in range(50)]}
    layers = pipeline.instrument_layers(fake)
    assert set(layers) == {"violin", "synth_lead"}
    assert layers["violin"]["label"] == "Violin (original part)" and layers["violin"]["instrument"] == "violin"
    assert layers["synth_lead"]["label"] == "Synth lead (original part)"
    assert len(layers["violin"]["notes"]) == 10


def _stem(path, loud_spans, dur=30.0, sr=8000):
    import numpy as np
    import soundfile as sf
    y = np.zeros(int(dur * sr))
    t = np.arange(len(y)) / sr
    for a, b in loud_spans:
        m = (t >= a) & (t < b)
        y[m] = 0.3 * np.sin(2 * np.pi * 220 * t[m])
    sf.write(str(path), y, sr)
    return path


def test_coverage_full_and_half(tmp_path):
    stem = _stem(tmp_path / "v.wav", [(0, 10), (20, 30)])
    assert pipeline.coverage([N(0, 10, 60)], stem) == pytest.approx(0.5)
    assert pipeline.coverage([N(0, 10, 60), N(20, 10, 60)], stem) == pytest.approx(1.0)


def test_coverage_silent_stem_is_1(tmp_path):
    assert pipeline.coverage([], _stem(tmp_path / "s.wav", [])) == 1.0


# ----------------------------------------------------------------- chords.recognise wiring
def test_chord_tones_extended_names():
    assert pipeline.chord_tones("C") == (0, [0, 4, 7])
    assert pipeline.chord_tones("Am7") == (9, [0, 3, 10])
    assert pipeline.chord_tones("E5") == (4, [0, 7])
    assert pipeline.chord_tones("C/E") == (0, [0, 4, 7])
    assert pipeline.chord_tones("Bbmaj7") == (10, [0, 4, 11])
    assert pipeline.chord_tones("G#m") == (8, [0, 3, 7])


def test_accompaniment_skips_no_chord_and_plays_power_chords():
    out = pipeline.chord_accompaniment([{"t": 0, "d": 2, "name": "E5"}, {"t": 2, "d": 1, "name": "N"},
                                        {"t": 3, "d": 2, "name": "Gsus4"}], [0, 2, 4])
    assert sorted({n["t"] for n in out}) == [0, 3, 4]  # Gsus4 is struck again on the bar at 4 s
    assert len([n for n in out if n["t"] == 0]) == 2 and len([n for n in out if n["t"] == 3]) == 3


def test_chords_and_beats_uses_recognise(monkeypatch, tmp_path):
    import numpy as np
    import chords
    seen = {}
    monkeypatch.setattr(pipeline, "beat_times", lambda w, **kw: (np.arange(0, 8, 0.5), np.arange(0, 8, 2.0), None))

    monkeypatch.setattr("listen.song_map", lambda *a: ["the parts"])

    monkeypatch.setattr(chords, "band", lambda *a: np.zeros(10))

    def fake(mix, stems, beats, downbeats, sections, has_bass=True):
        assert sections == ["the parts"] and has_bass
        seen.update(mix=mix, stems=stems, beats=beats, downbeats=downbeats)
        return [{"t": 0.0, "d": 8.0, "name": "C/E", "bass": "E", "conf": 0.9}]
    monkeypatch.setattr(chords, "recognise", fake)
    cb = pipeline.chords_and_beats(tmp_path / "m.wav", tmp_path / "m.wav", {"bass": 1})
    assert cb["chords"][0]["name"] == "C/E" and seen["stems"] == {"bass": 1}
    assert cb["downbeats"] == [0.0, 2.0, 4.0, 6.0] and cb["tempo"] == 120.0 and len(cb["beats"]) == 16


def test_apply_meter_rebuilds_bars_and_cover():
    beats = [i * 0.5 for i in range(24)]
    res = {"mode": "song", "beats": beats, "downbeats": beats[::4],
           "meter": {"beats_per_bar": 4, "compound": False, "label": "4/4", "conf": 0.9},
           "chords": [{"t": 0.0, "d": 12.0, "name": "C"}],
           "sections": [{"t": 0.0, "d": 6.0, "label": "A"}, {"t": 6.0, "d": 6.0, "label": "B"}],
           "layers": {"melody": {"label": "Vocal melody", "notes": [N(0, 1, 72)]}}}
    out = pipeline.apply_meter(res, "6/8")
    assert out["meter"]["label"] == "6/8" and out["meter"]["beats_per_bar"] == 2 and out["meter"]["compound"]
    assert out["downbeats"][:3] == [0.0, 1.0, 2.0]
    assert len({n["t"] for n in out["layers"]["chords"]["notes"]}) == 12   # struck on every new bar
    assert len(out["layers"]["arrangement"]["notes"]) == 1 + 36
    out = pipeline.apply_meter(res, "7/8")
    assert out["meter"]["label"] == "7/8" and out["meter"]["beats_per_bar"] == 7
    assert out["sections"][1]["t"] in out["downbeats"]


# ----------------------------------------------------------------- style wiring
def test_add_style_marks_sections_and_moves_rap(monkeypatch, tmp_path):
    import style
    vocals = tmp_path / "vocals.wav"
    vocals.write_bytes(b"")
    seen = {}

    def fake_types(path, secs):
        seen["secs"] = secs
        return ["sung", "rap"]
    monkeypatch.setattr(style, "vocal_types", fake_types)
    monkeypatch.setattr(style, "guess_style", lambda res, stems=None, features=None:
                        {"style": "hiphop", "scores": {"hiphop": 0.9, "western": 0.5}})
    res = {"mode": "song", "sections": [{"t": 10.0, "d": 4.0, "label": "A"}, {"t": 14.0, "d": 4.0, "label": "B"}],
           "layers": {"melody": {"label": "Vocal melody", "notes": [N(11, 0.5, 70), N(15, 0.5, 72)]}}}
    out = pipeline.add_style(res, {"vocals": vocals}, start=10.0)
    assert seen["secs"][0]["t"] == 0.0  # the stem is clip-relative
    assert [x["vocal"] for x in out["sections"]] == ["sung", "rap"]
    assert out["style"] == "hiphop" and out["style_scores"]["hiphop"] == 0.9
    assert [n["t"] for n in out["layers"]["melody"]["notes"]] == [11, 15]
    assert [n["t"] for n in out["layers"]["vocal_rhythm"]["notes"]] == [15]


def test_add_style_without_stems_still_guesses():
    out = pipeline.add_style({"mode": "piano", "chords": [], "layers": {}}, None)
    assert out["style"] in ("western", "folk", "jazzpop") and "style_scores" in out


# ----------------------------------------------------------------- lyrics wiring
def test_add_lyrics_absolute_words_with_roman(monkeypatch, tmp_path):
    import lyrics
    seen = {}

    def fake(vocals, offset, mix=None):
        seen.update(offset=offset, mix=mix)
        words = [{"t": offset + 1.0, "d": 0.4, "w": "नमस्ते"}]
        lyrics._add_roman(words, "hi")
        return {"words": words, "lines": [{"t": offset + 1.0, "d": 0.4, "text": "नमस्ते"}], "language": "hi"}
    monkeypatch.setattr(lyrics, "transcribe_words", fake)
    res = pipeline.add_lyrics({}, tmp_path / "v.wav", tmp_path / "m.wav", start=5.0)
    assert seen == {"offset": 5.0, "mix": tmp_path / "m.wav"}
    assert res["words"][0]["t"] == 6.0 and res["words"][0]["roman"] == "namaste"
    assert res["lyrics_language"] == "hi"


def test_add_lyrics_silent_vocals_leave_no_words(monkeypatch, tmp_path):
    import lyrics
    monkeypatch.setattr(lyrics, "transcribe_words", lambda v, o, mix=None: None)
    assert "words" not in pipeline.add_lyrics({}, tmp_path / "v.wav", None)


# ----------------------------------------------------------------- Indian mode wiring
def _fake_indian(monkeypatch, sama):
    import indian

    def fake(mix, vocals, style, tonic=None):
        out = {"tonic_hz": 146.8, "svaras": [{"t": 1.0, "d": 0.3, "svara": "S", "octave": 0, "cents": 0,
                                               "gamaka": "none"}],
               "raga_suggestions": [{"name": "Mohanam", "score": 0.8}], "tala_candidates": []}
        if sama and style == "indian-classical":
            out["downbeats"] = [0.5, 4.5]
        return out
    monkeypatch.setattr(indian, "analyse", fake)


def test_add_indian_classical_sama_replaces_downbeats(monkeypatch, tmp_path):
    _fake_indian(monkeypatch, sama=True)
    res = {"style": "indian-classical", "downbeats": [10.0, 12.0], "layers": {}}
    out = pipeline.add_indian(res, tmp_path / "m.wav", tmp_path / "v.wav", start=10.0)
    assert out["downbeats"] == [10.5, 14.5] and out["svaras"][0]["t"] == 11.0
    assert out["tonic_hz"] == 146.8 and out["raga_suggestions"][0]["name"] == "Mohanam"


def test_add_indian_film_keeps_downbeats(monkeypatch, tmp_path):
    _fake_indian(monkeypatch, sama=True)
    res = {"style": "indian-film", "downbeats": [10.0, 12.0], "layers": {}}
    assert pipeline.add_indian(res, tmp_path / "m.wav", None, start=10.0)["downbeats"] == [10.0, 12.0]


# ----------------------------------------------------------------- MuScriptor pause/cancel inside a chunk
class _FakeLM:
    def __init__(self):
        self.steps = 0
        self.max_seen = None

    def generate(self, prompt=None, conditions=(), max_gen_len=256, **kw):
        self.max_seen = max_gen_len
        for _ in range(max_gen_len):  # a chunk that never emits EOS and never finishes a note
            self.steps += 1
            yield _


class _FakeMus:
    """transcribe() like MuScriptor's: one chunk, tokens pulled from _model.generate, no note events."""
    def __init__(self):
        self._model = _FakeLM()

    def transcribe(self, path, instruments=None):
        from muscriptor.events import ProgressEvent
        yield ProgressEvent(completed=0, total=1)
        for _ in self._model.generate(max_gen_len=2000):
            pass
        yield ProgressEvent(completed=1, total=1)


def _wav(tmp_path):
    import numpy as np
    import soundfile as sf
    p = tmp_path / "x.wav"
    sf.write(str(p), np.zeros((800, 1)), 8000)
    return p


def test_cancel_inside_a_muscriptor_chunk(monkeypatch, tmp_path):
    fake = _FakeMus()
    monkeypatch.setattr(pipeline, "load_muscriptor", lambda: fake)
    ctl = pipeline.Control()
    pipeline._CTL.c = ctl
    orig = fake._model.generate

    def gen(*a, **kw):  # the user presses Cancel after 50 tokens of the chunk
        for i, x in enumerate(orig(*a, **kw)):
            if i == 50:
                ctl.cancel()
            yield x
    fake._model.__class__ = type("LM", (_FakeLM,), {"generate": lambda self, *a, **kw: gen(*a, **kw)})
    with pytest.raises(pipeline.Cancelled):
        pipeline.muscriptor(_wav(tmp_path))
    assert fake._model.steps <= 52
    assert "generate" not in vars(fake._model)  # the wrapper is removed again


def test_muscriptor_token_cap_and_time_budget(monkeypatch, tmp_path):
    fake = _FakeMus()
    monkeypatch.setattr(pipeline, "load_muscriptor", lambda: fake)
    pipeline._CTL.c = pipeline.Control()
    monkeypatch.setattr(pipeline, "MUS_CHUNK_TOKENS", 300)
    assert pipeline.muscriptor(_wav(tmp_path)) == {}
    assert fake._model.max_seen == 300 and fake._model.steps == 300
    fake2 = _FakeMus()
    monkeypatch.setattr(pipeline, "load_muscriptor", lambda: fake2)
    monkeypatch.setattr(pipeline, "MUS_CHUNK_TOKENS", 2000)
    monkeypatch.setattr(pipeline, "MUS_CHUNK_SECONDS", 0.0)  # budget used up after the first token
    pipeline.muscriptor(_wav(tmp_path))
    assert fake2._model.steps <= 2


# ----------------------------------------------------------------- one note at a time, and what a drone keeps
def test_mono_line_equal_loudness_keeps_the_new_note():
    # MuScriptor gives every note the same loudness: a small overlap must not swallow the next note
    out = pipeline.mono_line([N(0, 0.55, 40), N(0.5, 0.5, 43), N(1.0, 0.5, 43)], merge=0)
    assert [(n["t"], n["p"]) for n in out] == [(0, 40), (0.5, 43), (1.0, 43)]
    # two notes struck together are one: the lower for a bass
    assert [n["p"] for n in pipeline.mono_line([N(0, 1, 52), N(0.01, 1, 40)], low=True)] == [40]
    assert [n["p"] for n in pipeline.mono_line([N(0, 1, 52), N(0.01, 1, 40)])] == [52]


def test_a_drone_song_keeps_its_chords_but_its_drum_is_no_bass(monkeypatch, tmp_path):
    # a drone says where home is; the singer still needs chords to sing over (Sanson Ki Mala: Cm Eb Ab Bb).
    # Its "bass" was the tabla's low skin, which named chords like Eb/F
    import numpy as np
    import soundfile as sf
    import chords
    import listen
    import style
    t = np.arange(22050 * 8) / 22050
    tone = lambda f, a: a * np.sin(2 * np.pi * f * t)
    slide = 92.5 * 2 ** ((0.9 - 3.6 * (t % 0.5)) / 12)
    stems = {}
    for k, y in {"vocals": tone(440, 0.6), "bass": 0.4 * np.sin(2 * np.pi * np.cumsum(slide) / 22050), "drums": 0 * t,
                 "guitar": 0 * t, "piano": 0 * t,
                 "other": tone(261.6, 0.2) + tone(311.1, 0.2) + tone(392, 0.2)}.items():
        stems[k] = tmp_path / f"{k}.wav"
        sf.write(stems[k], y, 22050)
    assert style.hear_texture(stems)["texture"] == "drone"
    sf.write(tmp_path / "m.wav", sum(sf.read(p)[0] for p in stems.values()) / 2, 22050)
    monkeypatch.setattr(pipeline, "beat_times", lambda w, **kw: (np.arange(0, 8, 0.5), np.arange(0, 8, 2.0), None))
    monkeypatch.setattr(listen, "song_map", lambda *a: [])
    monkeypatch.setattr(chords, "_btc_segments", lambda w: [(0.0, 8.0, "Eb")])
    monkeypatch.setattr(chords, "follow_bass", lambda y, sr, segs, beats, *a, **kw: ["Eb"] * (len(beats) - 1))
    monkeypatch.setattr(chords, "_features", lambda m, s, b: (np.asarray(b), np.ones((12, len(b))), np.ones((12, len(b))),
                                                              np.full(len(b) - 1, 5), None, None))
    got = pipeline.chords_and_beats(tmp_path / "m.wav", tmp_path / "m.wav", stems)
    assert got["drum"] and {c["name"] for c in got["chords"]} == {"Eb"}
    monkeypatch.setattr(listen, "is_drum", lambda *a: False)
    assert {c["name"] for c in pipeline.chords_and_beats(tmp_path / "m.wav", tmp_path / "m.wav", stems)["chords"]} == {"Eb/F"}
    # with the drum out of the way, the lowest voice is the C of the harmonium, and the voice keeps its curve
    res = {"has_bass": True, "tuning_cents": 0, "key": "C minor", "downbeats": got["downbeats"], "chords": got["chords"],
           "layers": {"bass": {"label": "Bass line", "notes": [N(0, 8, 42)]}, "melody": {"label": "Vocal melody", "notes": [N(0, 8, 69)]}}}
    monkeypatch.setattr(listen, "sung_line", lambda *a: {"pitch": np.r_[np.full(400, 69.0), np.full(400, np.nan)], "loud": np.ones(800)})
    pipeline.add_harmony(pipeline.add_lines(res, stems, True, 10.0))
    assert res["layers"]["bass"]["drum"] and {n["p"] for n in res["layers"]["bass"]["notes"]} == {60} and res["layers"]["bass"]["notes"][0]["t"] >= 10
    assert res["vocal_line"]["pitch"][:3] == [69.0] * 3 and res["vocal_line"]["pitch"][-1] is None
    assert min(n["t"] for n in res["layers"]["lead"]["notes"]) >= 14                    # the lead only after the voice stops
    assert res["layers"]["melody"]["notes"][0]["deg"] == "6" and res["tonic_hz"] == 130.81
    assert {(c["roman"], c["source"]) for c in res["chords"]} == {("bIII", "home")}
    curve = res["lead_line"]["pitch"]
    assert res["phrases"][0] == {"t": 10.0, "d": 4.0} and res["phrases"][1]["t"] >= 14
    assert res["lead_line"]["t"] == 10 and curve[0] is None and curve[-10] is not None
    assert {c["source"] for c in res["combined_chords"]} <= {"home", "suggested"} and res["combined_chords"][0]["source"] == "home"
    assert res["flow"]["home"] == 48 and len(res["flow"]["pitch"]) > 16 * 25 and None not in res["flow"]["pitch"]


def test_gamaka_is_not_rap(monkeypatch, tmp_path):
    import style
    (tmp_path / "v.wav").write_bytes(b"")
    monkeypatch.setattr(style, "vocal_types", lambda p, s: ["rap"])
    res = {"texture": "drone", "sections": [{"t": 0.0, "d": 4.0, "label": "A"}],
           "layers": {"melody": {"label": "Vocal melody", "notes": [N(1, 0.5, 70)]}}}
    out = pipeline.add_style(res, {"vocals": tmp_path / "v.wav"})
    assert out["sections"][0]["vocal"] == "sung" and out["layers"]["melody"]["notes"] and "vocal_rhythm" not in out["layers"]


@pytest.mark.unit
def test_harmony_is_heard_in_the_songs_own_time(tmp_path):
    import soundfile as sf
    t = np.arange(4 * 22050) / 22050
    tone = lambda notes: sum(np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t) for m in notes) * 0.1
    sf.write(tmp_path / "m.wav", np.concatenate([tone((57, 60, 64)), tone((53, 57, 60))]), 22050)
    sound = pipeline.hear_harmony(tmp_path / "m.wav", 30.0)      # the clip starts 30 s into the song
    assert np.abs(sound[2] - 34).min() < 0.3 and abs(sound[0].shape[1] / sound[1] - 38) < 0.3
    res = pipeline.add_harmony({"key": "A minor", "downbeats": [30, 32, 34, 36, 38], "beats": [], "layers": {},
                                "chords": [{"t": 30, "d": 8, "name": "Am"}]}, sound)
    assert [c["name"] for c in res["combined_chords"]] == ["Am", "F"] and abs(res["combined_chords"][1]["t"] - 34) < 0.3
