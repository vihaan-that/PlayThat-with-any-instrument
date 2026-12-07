"""Lyrics: transcription (mocked Whisper), paste-and-align (mocked MMS_FA), romanisation."""
import sys
import types

import numpy as np
import pytest
import soundfile as sf

import lyrics

pytestmark = pytest.mark.unit
SR = 16000


def _wav(path, data, sr=SR):
    sf.write(str(path), np.asarray(data, dtype="float32"), sr)
    return path


def _tone(n, f=440):
    return 0.3 * np.sin(2 * np.pi * f * np.arange(n) / SR)


@pytest.fixture
def fake_whisper(monkeypatch):
    calls = []
    result = {"language": "en", "segments": [
        {"start": 0.5, "end": 2.0, "text": " hello there", "words": [
            {"word": " hello", "start": 0.5, "end": 1.0}, {"word": " there", "start": 1.0, "end": 2.0}]},
        {"start": 3.0, "end": 4.0, "text": " friend", "words": [
            {"word": " friend", "start": 3.0, "end": 4.0}]}]}

    def fake(path, **kw):
        calls.append((path, kw))
        return result
    mod = types.ModuleType("mlx_whisper")
    mod.transcribe = fake
    monkeypatch.setitem(sys.modules, "mlx_whisper", mod)
    return calls, result


def test_lyrics_none_on_silence(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("model must not load")
    mod = types.ModuleType("mlx_whisper")
    mod.transcribe = boom
    monkeypatch.setitem(sys.modules, "mlx_whisper", mod)
    v = _wav(tmp_path / "v.wav", np.zeros(2 * SR))
    assert lyrics.transcribe_words(v, 0.0) is None


def test_silence_gate_relative_to_mix(tmp_path, fake_whisper):
    v = _wav(tmp_path / "v.wav", 0.001 * _tone(SR))
    m = _wav(tmp_path / "m.wav", _tone(SR))
    assert lyrics.transcribe_words(v, 0.0, mix=m) is None
    v2 = _wav(tmp_path / "v2.wav", _tone(SR))
    assert lyrics.transcribe_words(v2, 0.0, mix=m) is not None


def test_lines_offset_applied(tmp_path, fake_whisper):
    calls, _ = fake_whisper
    v = _wav(tmp_path / "v.wav", _tone(SR))
    out = lyrics.transcribe_words(v, 10.0)
    assert out["language"] == "en"
    assert all(w["t"] >= 10 for w in out["words"]) and all(l["t"] >= 10 for l in out["lines"])
    assert [w["w"] for w in out["words"]] == ["hello", "there", "friend"]
    assert out["words"][0] == {"t": 10.5, "d": 0.5, "w": "hello"}
    assert out["lines"][0] == {"t": 10.5, "d": 1.5, "text": "hello there"}
    kw = calls[0][1]
    assert kw["path_or_hf_repo"] == "mlx-community/whisper-large-v3-turbo"
    assert kw["word_timestamps"] is True and kw["condition_on_previous_text"] is False


def test_no_words_gives_none(tmp_path, monkeypatch):
    mod = types.ModuleType("mlx_whisper")
    mod.transcribe = lambda p, **k: {"language": "en", "segments": [{"start": 0, "end": 1, "text": "", "words": []}]}
    monkeypatch.setitem(sys.modules, "mlx_whisper", mod)
    v = _wav(tmp_path / "v.wav", _tone(SR))
    assert lyrics.transcribe_words(v, 0.0) is None


def test_romanise_hindi():
    assert lyrics.romanise("नमस्ते", "hi") == "namaste"
    assert lyrics.romanise("hello", "en") == "hello"


def test_romanise_urdu_script_is_latin():
    out = lyrics.romanise("محبت", "ur")
    assert out and out.isascii()


def test_align_words_three_bursts(tmp_path, monkeypatch):
    gap = np.zeros(SR // 2)
    v = _wav(tmp_path / "v.wav", np.concatenate([gap, _tone(SR // 4), gap, _tone(SR // 4), gap, _tone(SR // 4)]))
    seen = {}

    def fake_mms(path, tokens):
        seen["tokens"] = tokens
        return [(0.5, 0.75), (1.25, 1.5), (2.0, 2.25)]
    monkeypatch.setattr(lyrics, "_mms_align", fake_mms)
    out = lyrics.align_words(v, "a b c", "en", 5.0)
    assert [w["w"] for w in out["words"]] == ["a", "b", "c"]
    ts = [w["t"] for w in out["words"]]
    assert ts == sorted(ts) and ts[0] == 5.5 and len(set(ts)) == 3
    assert seen["tokens"] == ["a", "b", "c"]
    assert out["lines"] == [{"t": 5.5, "d": pytest.approx(1.75), "text": "a b c"}]
    assert "roman" not in out["words"][0]


def test_align_keeps_user_words_and_adds_roman(tmp_path, monkeypatch):
    v = _wav(tmp_path / "v.wav", _tone(SR))
    monkeypatch.setattr(lyrics, "_mms_align", lambda p, toks: [(0.0, 0.4), (0.5, 0.9)])
    out = lyrics.align_words(v, "नमस्ते दुनिया\n", "hi", 0.0)
    assert [w["w"] for w in out["words"]] == ["नमस्ते", "दुनिया"]
    assert out["words"][0]["roman"] == "namaste"
    assert len(out["lines"]) == 1


def test_align_multiline_and_empty(tmp_path, monkeypatch):
    v = _wav(tmp_path / "v.wav", _tone(SR))
    monkeypatch.setattr(lyrics, "_mms_align", lambda p, toks: [(0.0, 0.2), (0.3, 0.5), (0.6, 0.9)])
    out = lyrics.align_words(v, "one two\n\nthree", "en", 0.0)
    assert [l["text"] for l in out["lines"]] == ["one two", "three"]
    with pytest.raises(ValueError):
        lyrics.align_words(v, "   ", "en", 0.0)
