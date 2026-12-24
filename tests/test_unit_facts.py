import numpy as np
import pytest

import facts
import pipeline

unit = pytest.mark.unit


@unit
def test_meter_from_waltz():
    beats = np.arange(0, 30, 0.5)
    downbeats = np.arange(0, 30, 1.5)
    assert facts.meter_from(beats, downbeats) == 3


@unit
def test_meter_from_four():
    assert facts.meter_from(np.arange(0, 30, 0.5), np.arange(0, 30, 2.0)) == 4
    assert facts.meter_from([0, 0.5], []) == 4


@unit
def test_restrike_every_bar():
    chords = [{"t": 0.0, "d": 8.0, "name": "C"}]
    out = pipeline.chord_accompaniment(chords, [0.0, 2.0, 4.0, 6.0])
    assert len(out) == 12
    assert sorted({n["t"] for n in out}) == [0.0, 2.0, 4.0, 6.0]
    assert all(n["d"] == 2.0 for n in out)


@unit
def test_estimate_key_c_major_scale():
    scale = [60, 62, 64, 65, 67, 69, 71, 72]
    notes = [{"t": i * 0.5, "d": 0.5, "p": p} for i, p in enumerate(scale)]
    key, conf = facts.estimate_key(notes, [])
    assert key == "C major" and 0 < conf <= 1


@unit
def test_estimate_key_d_minor_from_chords():
    chords = [{"t": 0, "d": 4, "name": "Dm"}, {"t": 4, "d": 2, "name": "Gm"}, {"t": 6, "d": 2, "name": "A7"},
              {"t": 8, "d": 4, "name": "Dm"}]
    assert facts.estimate_key([], chords)[0] == "D minor"


@pytest.mark.slow
def test_facts_absolute_times():
    import shutil
    from pathlib import Path
    from tests.synth import SCORES, render
    data = Path(__file__).parent / "data" / "synth"  # stems must live under the project (result paths)
    data.mkdir(parents=True, exist_ok=True)
    wav = data / "pop_C_4_4.wav"
    if not wav.exists():
        render(SCORES["pop_C_4_4"], wav)
    work = data / "pop_C_4_4_start10"
    try:
        res = pipeline.run(wav, work, "song", start=10)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    db = res["downbeats"]
    assert db and all(d >= 10 for d in db)
    assert 10 <= db[0] <= 12.4


# ----------------------------------------------------------------- Task 5c: meter beyond 3/4 and 4/4
@unit
def test_compound_from_triplet_onsets():
    beats = np.arange(0, 20, 0.6)
    onsets = sorted(b + k * 0.2 for b in beats for k in range(3))
    assert facts.is_compound(beats, onsets)
    m = facts.estimate_meter(beats, beats[::3], onsets)
    assert (m["beats_per_bar"], m["compound"], m["label"]) == (3, True, "9/8")


@unit
def test_straight_eighths_not_compound():
    beats = np.arange(0, 20, 0.5)
    onsets = sorted(b + k * 0.25 for b in beats for k in range(2))
    assert not facts.is_compound(beats, onsets)
    assert not facts.is_compound(beats, beats)  # one onset per beat: no subdivision at all


@unit
def test_meter_label():
    assert facts.meter_label(3, True) == "9/8"
    assert facts.meter_label(5, False) == "5/4"
    assert facts.meter_label(2, True) == "6/8"
    assert facts.parse_meter_label("9/8") == (3, True)
    assert facts.parse_meter_label("7/8") == (7, False)
    assert facts.parse_meter_label("5/4") == (5, False)


@unit
def test_needs_redecode_only_for_unclean_bars():
    beats = np.arange(0, 40, 0.5)
    assert not facts.needs_redecode(beats, beats[::4])
    assert not facts.needs_redecode(beats, beats[::3])
    assert facts.needs_redecode(beats, beats[::5])
    mixed = np.cumsum([0] + [2.0, 1.5] * 12)  # bars of 4 and 3 beats alternating
    assert facts.needs_redecode(beats, mixed)


@unit
def test_redecode_finds_five_four():
    pytest.importorskip("madmom")
    fps = 50
    act = np.full((fps * 30, 2), 1e-3)
    for i, t in enumerate(np.arange(0, 30, 0.5)):
        act[int(t * fps), 1 if i % 5 == 0 else 0] = 0.9
    beats, downbeats, k = facts.redecode(act, fps)
    assert k == 5
    assert np.allclose(np.diff(downbeats), 2.5, atol=0.05)


@unit
def test_downbeats_for_keeps_phase():
    beats = list(np.arange(0, 12, 0.5))
    assert facts.downbeats_for(beats, [0.5, 2.5, 4.5], 3)[:3] == [0.5, 2.0, 3.5]  # tie: keep the first bar
    assert facts.downbeats_for(beats, [1.0, 2.5, 4.0, 6.5], 3)[:2] == [1.0, 2.5]


# ----------------------------------------------------------------- Task 6: sections
@unit
def test_labels_first_appearance():
    assert facts.first_appearance([2, 2, 0, 0, 2]) == ["A", "A", "B", "B", "A"]


@unit
def test_merge_short_segments():
    # a 1-bar blip inside A is absorbed; a 2-bar run between two long runs joins the longer neighbour
    assert facts.merge_short([0] * 4 + [1] + [0] * 3, 4) == [0] * 8
    assert facts.merge_short([0] * 6 + [1] * 2 + [2] * 4, 4) == [0] * 8 + [2] * 4
    assert facts.merge_short([0, 1], 4) in ([0, 0], [1, 1])


@unit
def test_sections_on_synthetic_aba(tmp_path):
    """Three 8-bar sections A B A of clearly different timbre/harmony -> A B A boundaries on bars."""
    import soundfile as sf
    sr, bar = 22050, 2.0
    t = np.arange(int(sr * bar)) / sr
    rng = np.random.default_rng(0)
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)

    def a(i):  # soft sine chords, C and G alternating
        root = (60, 67)[i % 2]
        return sum(0.15 * np.sin(2 * np.pi * hz(root + k) * t) for k in (0, 4, 7))

    def b(i):  # buzzy square-wave chords, F and Am alternating, an octave higher
        root = (77, 81)[i % 2]
        return sum(0.08 * np.sign(np.sin(2 * np.pi * hz(root + k) * t)) for k in (0, 3 + (i % 2 == 0), 7))
    y = np.concatenate([a(i) for i in range(8)] + [b(i) for i in range(8)] + [a(i) for i in range(8)])
    y = y + 0.01 * rng.standard_normal(len(y))
    sf.write(str(tmp_path / "aba.wav"), y, sr)
    secs = facts.sections(tmp_path / "aba.wav", list(np.arange(0, 48, bar)))
    assert [s["label"].rstrip(facts.PRIME) for s in secs] == ["A", "B", "A"]
    assert [s["t"] for s in secs] == [0.0, 16.0, 32.0]
    assert secs[-1]["t"] + secs[-1]["d"] == pytest.approx(48.0, abs=0.01)


# ----------------------------------------------------------------- spelling
@unit
@pytest.mark.parametrize("key, before, after", [
    ("F major", "A#m", "Bbm"), ("G minor", "D#", "Eb"), ("Db major", "F#maj7", "Gbmaj7"), ("Bb major", "D#/G#", "Eb/Ab"),
    ("E major", "Abm", "G#m"), ("B minor", "Bb5", "A#5"), ("A minor", "Abdim", "G#dim"), ("C major", "A#", "Bb"),
    ("D major", "A#7", "Bb7"), ("C major", "N", "N"),
])
def test_chords_are_spelled_in_the_key(key, before, after):
    assert facts.spell_chord(before, key) == after


@unit
def test_flat_keys_get_flat_names():
    scale = [61, 63, 65, 66, 68, 70, 72, 73]
    assert facts.estimate_key([{"t": i, "d": 1, "p": p} for i, p in enumerate(scale)], [])[0] == "Db major"


@unit
def test_every_spelling_is_one_the_app_can_read():
    for tonic in range(12):
        for mode in ("major", "minor"):
            for root in facts.NAMES:
                name = facts.spell_chord(root, facts.key_name(tonic, mode))
                assert pipeline.chord_tones(name) == pipeline.chord_tones(root)
                assert facts._chord_pcs(name) == facts._chord_pcs(root)


@unit
@pytest.mark.parametrize("bpm, heard", [(200, 100), (166, 83), (71, 142), (120, 120)])
def test_speed_and_bars_change_together(bpm, heard):
    beats = 0.4 + np.arange(64) * 60 / bpm
    b, d = facts.comfortable_speed(beats, beats[::4])
    assert 60 / np.median(np.diff(b)) == pytest.approx(heard)
    assert facts.estimate_meter(b, d, [])["label"] == "4/4" and set(np.round(d, 3)) <= set(np.round(b, 3))


@unit
def test_a_slow_three_is_left_alone():
    beats = np.arange(40) * 1.0
    assert len(facts.comfortable_speed(beats, beats[::3])[0]) == 40


@unit
def test_redecode_never_answers_two():
    pytest.importorskip("madmom")
    act = np.full((50 * 30, 2), 1e-3)
    for i, t in enumerate(np.arange(0, 30, 0.5)):
        act[int(t * 50), 1 if i % 2 == 0 else 0] = 0.9
    assert facts.redecode(act, 50)[2] == 4


def test_parts_of_a_long_song_are_not_scraps():
    assert [facts.shortest_part(n) for n in (30, 71, 227, 412)] == [4, 4, 9, 17]


# ------------------------------------------------------------------ harmony: home, numerals, degrees
@unit
def test_roman_numerals_against_home():
    got = [facts.roman(c, "C minor") for c in ("Cm", "Eb", "Ab", "Bb", "Gm", "G7", "Bdim", "C5", "Eb/G", "N")]
    assert got == ["i", "bIII", "bVI", "bVII", "v", "V7", "vii°", "I5", "bIII", "N"]
    assert [facts.roman(c, "F# major") for c in ("F#", "G#m7", "C#", "Bmaj7")] == ["I", "ii7", "V", "IVmaj7"]


@unit
def test_home_in_hz_follows_the_tuning():
    assert facts.home_hz("A minor", 0) == 220.0
    assert abs(facts.home_hz("C minor", -27) - 128.8) < 0.1          # Sanson Ki Mala, a quarter-semitone flat


@unit
def test_degrees_and_svaras():
    assert [facts.degree(p, "D major") for p in (62, 66, 69, 72, 63)] == ["1", "3", "5", "b7", "b2"]


@unit
def test_a_drone_decides_between_a_key_and_its_relative():
    assert facts.settle_home("Eb major", 60.1) == "C minor"            # Sanson Ki Mala: the same notes, home is C
    assert facts.settle_home("C minor", 63) == "Eb major"
    for heard in (63, 65, None):                                       # the key's own home, another note, nothing heard
        assert facts.settle_home("Eb major", heard) == "Eb major"
