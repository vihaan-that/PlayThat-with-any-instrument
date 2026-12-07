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
