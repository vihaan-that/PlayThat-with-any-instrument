import json
import os
import subprocess
import sys

import pytest

import cover_style

pytestmark = pytest.mark.unit

BEAT = 0.5
ROOTS = {"C": 48, "F": 53, "G": 43, "Am": 45}
THIRD = {"C": 4, "F": 4, "G": 4, "Am": 3}
PROG = ["C", "F", "G", "Am"] * 2


def _song(lh_fn, bars=8):
    notes, chords = [], []
    for b in range(bars):
        c = PROG[b % len(PROG)]
        t0 = b * 4 * BEAT
        chords.append({"t": t0, "d": 4 * BEAT, "name": c})
        notes += lh_fn(c, t0)
        notes += [{"t": t0 + i * BEAT, "d": BEAT * 0.9, "p": 72 + (i * 2) % 7, "a": 0.7} for i in range(4)]
    beats = [i * BEAT for i in range(bars * 4 + 1)]
    return notes, beats, chords


def alberti(c, t0):
    r = ROOTS[c]
    seq = [r, r + 7, r + THIRD[c], r + 7] * 2
    return [{"t": t0 + i * BEAT / 2, "d": 0.9 * BEAT / 2, "p": p, "a": 0.6} for i, p in enumerate(seq)]


def held(c, t0):
    return [dict(n, d=t0 + 4 * BEAT - n["t"] - 0.01) for n in alberti(c, t0)]


def block(c, t0):
    r = ROOTS[c]
    return [{"t": t0 + b * BEAT * 2, "d": BEAT * 1.8, "p": r + o, "a": 0.6}
            for b in range(2) for o in (0, 7, 12 + THIRD[c])]


def test_alberti_template_and_arpeggio_share():
    p = cover_style.learn(*_song(alberti), name="alb")
    assert p["arpeggio_share"] > 0.8
    top = p["lh_templates"][0]
    assert [e["chord_tone"] for e in top] == [0, 2, 1, 2, 0, 2, 1, 2]
    assert [e["beat_frac"] for e in top] == [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]
    assert all(e["octave"] == 0 for e in top)
    assert len(p["lh_templates"]) <= 6
    assert 40 <= p["lh_low"] <= 53 and p["lh_span"] >= 7
    assert p["notes_per_beat"]["l"] == pytest.approx(2.0, abs=0.3)
    assert p["notes_per_beat"]["r"] == pytest.approx(1.0, abs=0.3)


def test_block_chords_not_arpeggio():
    assert cover_style.learn(*_song(block))["arpeggio_share"] < 0.2


def test_pedal_on_sustained_overlaps():
    assert cover_style.learn(*_song(held))["pedal_per_bar"] == pytest.approx(1.0, abs=0.2)
    assert cover_style.learn(*_song(alberti))["pedal_per_bar"] == 0.0


def test_empty_and_one_hand_inputs():
    for args in [([], [], []), ([], None, None)]:
        p = cover_style.learn(*args)
        assert p["arpeggio_share"] == 0 and p["pedal_per_bar"] == 0 and p["lh_templates"] == []
        assert p["notes_per_beat"] == {"r": 0.0, "l": 0.0}
    one = [{"t": i * 0.5, "d": 0.4, "p": 72 + i % 5, "a": 0.5} for i in range(16)]
    p = cover_style.learn(one, [i * 0.5 for i in range(9)], [])
    assert set(p) == {"name", "notes_per_beat", "lh_low", "lh_span", "arpeggio_share",
                      "lh_templates", "extensions", "pedal_per_bar"}
    assert p["notes_per_beat"]["l"] == 0.0 and p["notes_per_beat"]["r"] > 0
    json.dumps(p)


def test_extensions_and_chord_parse():
    chords = [{"t": 0, "d": 2, "name": "Cmaj7"}, {"t": 2, "d": 1, "name": "Dm9"}, {"t": 3, "d": 1, "name": "G"}]
    p = cover_style.learn(*_song(alberti)[:2], chords)
    assert p["extensions"]["maj7"] == pytest.approx(0.5) and p["extensions"]["m9"] == pytest.approx(0.25)
    assert cover_style.parse_chord("C:maj7")[3] == 11


def test_cli(tmp_path):
    notes, beats, chords = _song(alberti)
    src, dst = tmp_path / "n.json", tmp_path / "mystyle.json"
    src.write_text(json.dumps({"notes": notes, "beats": beats, "chords": chords}))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, os.path.join(root, "cover_style.py"), str(src), str(dst)],
                   check=True, capture_output=True)
    assert json.loads(dst.read_text())["name"] == "mystyle"
