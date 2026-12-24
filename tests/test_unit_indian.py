from pathlib import Path

import numpy as np
import pytest

import indian

pytestmark = pytest.mark.unit

HOP = 0.01  # 10 ms frames
ALLOWED = ["S", "R2", "G3", "P", "D2"]


def track(segments):
    """segments: list of (seconds, cents or callable(t)->cents)."""
    out = []
    for dur, c in segments:
        n = int(round(dur / HOP))
        out += [c(i * HOP) if callable(c) else c for i in range(n)]
    return np.array(out, float)


def test_quantise_steady_notes():
    sv = indian.quantise(track([(0.4, 0), (0.4, 200), (0.4, 400)]), ALLOWED, hop=HOP)
    assert [s["svara"] for s in sv] == ["S", "R2", "G3"]
    assert all(s["gamaka"] == "none" and s["octave"] == 0 for s in sv)
    assert sv[1]["t"] == pytest.approx(0.4, abs=0.02)


def test_quantise_kampita():
    osc = lambda t: 400 + 80 * np.sin(2 * np.pi * 6 * t)
    sv = indian.quantise(track([(0.6, osc)]), ALLOWED, hop=HOP)
    assert len(sv) == 1 and sv[0]["gamaka"] == "kampita" and sv[0]["svara"] == "G3"


def test_quantise_glide():
    ramp = lambda t: 200 * t / 0.2  # 0 -> 200 cents in 200 ms
    sv = indian.quantise(track([(0.4, 0), (0.2, ramp), (0.4, 200)]), ALLOWED, hop=HOP)
    assert "glide" in [s["gamaka"] for s in sv]


def test_quantise_grace():
    sv = indian.quantise(track([(0.4, 0), (0.05, 200), (0.4, 400)]), ALLOWED, hop=HOP)
    assert [s["gamaka"] for s in sv].count("grace") == 1
    assert [s["svara"] for s in sv if s["gamaka"] != "grace"] == ["S", "G3"]


def test_quantise_octave_value():
    sv = indian.quantise(track([(0.4, 1200), (0.4, -500)]), ALLOWED, hop=HOP)
    assert (sv[0]["svara"], sv[0]["octave"]) == ("S", 1)
    assert (sv[1]["svara"], sv[1]["octave"]) == ("P", -1)


def test_quantise_unvoiced_gaps():
    c = track([(0.4, 0), (0.3, np.nan), (0.4, 200)])
    sv = indian.quantise(c, ALLOWED, hop=HOP)
    assert [s["svara"] for s in sv] == ["S", "R2"]


def test_ragas_json():
    ragas = indian.load_ragas()
    names = {r["name"] for r in ragas}
    for n in ["Abheri", "Kadanakutuhalam", "Sri", "Kalyani", "Sankarabharanam", "Todi", "Bhairavi",
              "Mohanam", "Hamsadhwani", "Kharaharapriya", "Mayamalavagowla", "Hindolam"]:
        assert n in names
    assert 28 <= len(ragas) <= 40
    for r in ragas:
        assert r["source"]
        for s in r["arohana"] + r["avarohana"]:
            assert s in indian.SVARAS


def test_svara_table():
    assert list(indian.SVARAS) == ["S", "R1", "R2", "R3", "G1", "G2", "G3", "M1", "M2", "P",
                                   "D1", "D2", "D3", "N1", "N2", "N3"]
    assert indian.SVARAS["R2"] == indian.SVARAS["G1"] == 200 and indian.SVARAS["P"] == 700


def _hist(svaras, extra=None):
    h = np.zeros(12)
    for s in svaras:
        h[indian.SVARAS[s] // 100] = 1.0
    for k, v in (extra or {}).items():
        h[k] = v
    return h


def test_suggest_ragas_mohanam():
    top = indian.suggest_ragas(_hist(["S", "R2", "G3", "P", "D2"]), indian.load_ragas())
    assert len(top) == 3
    assert "Mohanam" in [t["name"] for t in top]
    assert top[0]["score"] >= top[1]["score"]


def test_suggest_ragas_penalises_outside_energy():
    ragas = indian.load_ragas()
    clean = indian.suggest_ragas(_hist(["S", "R2", "G3", "P", "D2"]), ragas)[0]["score"]
    dirty = indian.suggest_ragas(_hist(["S", "R2", "G3", "P", "D2"], {1: 0.8}), ragas)[0]["score"]
    assert dirty < clean


def fake_worker(calls):
    def run(op, wav):
        calls.append(op)
        if op == "tonic":
            return {"tonic_hz": 220.0}
        if op == "pitch":
            n = 300
            f = np.where(np.arange(n) < 150, 220.0, 220.0 * 2 ** (200 / 1200))
            return {"hop": 0.01, "f0": f.tolist()}
        if op == "tala":
            return {"tala_candidates": [{"name": "Adi", "beats": 8, "score": 0.7}],
                    "sama": [0.5, 4.5]}
        raise AssertionError(op)
    return run


def test_analyse_classical_uses_worker(monkeypatch):
    calls = []
    monkeypatch.setattr(indian, "_run_worker", fake_worker(calls))
    r = indian.analyse("mix.wav", "voc.wav", "indian-classical")
    assert calls == ["tonic", "pitch", "tala"]
    assert r["tonic_hz"] == 220.0
    assert [s["svara"] for s in r["svaras"]][:2] == ["S", "R2"]
    assert len(r["raga_suggestions"]) == 3
    assert r["tala_candidates"][0]["name"] == "Adi"
    assert r["downbeats"] == [0.5, 4.5]


def test_analyse_film_no_ragas(monkeypatch):
    monkeypatch.setattr(indian, "_run_worker", lambda op, wav: None)
    monkeypatch.setattr(indian, "_fallback_tonic", lambda mix: 261.63)
    monkeypatch.setattr(indian, "_fallback_pitch", lambda vocals: (0.01, np.full(300, 261.63)))
    r = indian.analyse("mix.wav", "voc.wav", "indian-film")
    assert r["tonic_hz"] == 261.63
    assert r["raga_suggestions"] == []
    assert "downbeats" not in r


def test_analyse_worker_missing_falls_back(monkeypatch):
    monkeypatch.setattr(indian, "_run_worker", lambda op, wav: None)
    monkeypatch.setattr(indian, "_sa_of", lambda *a: None)      # too little singing: the key of the mix is left
    monkeypatch.setattr(indian, "_fallback_tonic", lambda mix: 200.0)
    monkeypatch.setattr(indian, "_fallback_pitch", lambda vocals: (0.01, np.full(300, 200.0)))
    r = indian.analyse("m", "v", "indian-classical")
    assert r["tonic_hz"] == 200.0 and r["tala_candidates"] == []
    assert r["svaras"] and r["svaras"][0]["svara"] == "S"


def test_run_worker_uses_isolated_mode(monkeypatch):
    seen = {}

    class P:
        returncode = 0
        stdout = '{"tonic_hz": 123.0}'
        stderr = ""

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return P()

    monkeypatch.setattr(indian, "IAM_PY", Path(__file__))  # exists
    monkeypatch.setattr(indian.subprocess, "run", fake_run)
    assert indian._run_worker("tonic", "x.wav") == {"tonic_hz": 123.0}
    assert "-I" in seen["cmd"] and seen["cmd"][-2:] == ["tonic", "x.wav"]
    assert "tests" not in str(seen["kw"]["cwd"])


def test_run_worker_absent_venv(monkeypatch, tmp_path):
    monkeypatch.setattr(indian, "IAM_PY", tmp_path / "nope")
    assert indian._run_worker("tonic", "x.wav") is None


# ------------------------------------------------------------------ the raga way (Sa, notes, returning lines)
def _sing(notes, sa=50.37, each=0.6):
    """Midi line, 100 a second: semitones over an off-piano Sa; None = a breath."""
    return np.concatenate([np.full(int(each * 100), np.nan if n is None else sa + n) for n in notes])


def _drone(sa=50.37, seconds=20, sr=22050):
    t = np.arange(seconds * sr) / sr
    return sum(np.sin(2 * np.pi * 440 * 2 ** ((sa + k - 69) / 12) * t) for k in (-12, -5, 0)).astype(np.float32) * 0.2


MOHANAM_LINE = [0, 2, 4, 7, 9, 7, 4, 2, 0, 0, None]


def test_sa_between_piano_keys_and_the_scale_over_it():
    h = indian.hear(_sing(MOHANAM_LINE * 3), _drone(), 22050)
    assert abs(h["sa"]["midi"] - 50.37 % 12) < 0.1
    assert [n["name"] for n in h["notes"]] == ["S", "R2", "G3", "P", "D2"]
    assert h["raga_suggestions"][0]["name"] == "Mohanam"


def test_a_line_that_returns_slower_is_found_and_a_new_one_is_not():
    line, other = [0, 4, 7, 12, 7, 4], [12, 11, 5, 1, 6, 11]
    gap = np.full(100, np.nan)
    p = np.concatenate([_sing(line, 0, 0.5), gap, _sing(other, 0, 0.5), gap, _sing(line, 0, 0.6), gap])
    got = indian.returning_lines(p)
    assert len(got) == 1 and len(got[0]) == 2
    assert abs(got[0][0]) < 0.5 and abs(got[0][1] - 8) < 1


def test_nothing_sung_is_not_a_raga():
    assert indian.hear(np.full(500, np.nan), _drone(seconds=5), 22050) == {}


def test_a_raga_may_use_a_note_one_way_only():
    # Khamaj: N3 on the way up, N2 on the way down; upside down it is not Khamaj
    ragas = [r for r in indian.load_ragas() if r["name"] == "Khamaj"]
    share = _hist(["S", "G3", "M1", "P", "D2", "N3", "N2", "R2"])
    rise, fall = _hist(["G3", "M1", "P", "D2", "N3"]), _hist(["N2", "D2", "P", "M1", "G3", "R2"])
    right = indian.suggest_ragas(share, ragas, 1, rise, fall)[0]["score"]
    assert right > indian.suggest_ragas(share, ragas, 1, fall, rise)[0]["score"] and 0 < right <= 1


def test_sa_by_ear_when_the_worker_is_missing(monkeypatch, tmp_path):
    import soundfile as sf
    sf.write(tmp_path / "m.wav", _drone(), 22050)
    sf.write(tmp_path / "v.wav", np.zeros(22050 * 20), 22050)
    line = _sing(MOHANAM_LINE * 3)
    monkeypatch.setattr(indian, "_run_worker", lambda op, wav: None)
    monkeypatch.setattr(indian, "_fallback_pitch", lambda v: (0.01, np.nan_to_num(440 * 2 ** ((line - 69) / 12))))
    r = indian.analyse(tmp_path / "m.wav", tmp_path / "v.wav", "indian-classical")
    off = 1200 * np.log2(r["tonic_hz"] / (440 * 2 ** ((50.37 - 69) / 12)))
    assert abs((off + 600) % 1200 - 600) < 15 and r["raga_suggestions"][0]["name"] == "Mohanam"
