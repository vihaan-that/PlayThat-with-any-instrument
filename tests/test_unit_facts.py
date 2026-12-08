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
