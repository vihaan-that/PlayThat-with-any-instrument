"""Timed lyrics: Whisper transcription, paste-and-align (MMS_FA) and romanisation.

Output of transcribe_words / align_words (see docs/superpowers/contracts/result-v2.md):
    {"words": [{t, d, w, roman?}], "lines": [{t, d, text}], "language": str}
`offset` is the clip's start in song seconds and is added to every time.
"""
import gc
import re
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

WHISPER_REPO = "mlx-community/whisper-large-v3-turbo"
SILENCE_RATIO = 0.02      # vocals RMS below this x mix RMS: nothing sung
SILENCE_FLOOR = 1e-3      # absolute floor when no mix is given

_uroman = None


def _rms(path: Path) -> float:
    data, _ = sf.read(str(path), dtype="float32", always_2d=True)
    return float(np.sqrt(np.mean(np.square(data)))) if data.size else 0.0


def _is_silent(vocals: Path, mix: Path | None) -> bool:
    v = _rms(vocals)
    return v < (SILENCE_RATIO * _rms(mix) if mix else SILENCE_FLOOR)


def transcribe_words(vocals: Path, offset: float, mix: Path | None = None) -> dict | None:
    """Whisper large-v3-turbo with word timestamps. None when silent or no words.

    The silence gate is vocals RMS < 0.02 x mix RMS; pass `mix` for that, otherwise
    an absolute floor is used."""
    if _is_silent(Path(vocals), Path(mix) if mix else None):
        return None
    import mlx_whisper
    res = mlx_whisper.transcribe(str(vocals), path_or_hf_repo=WHISPER_REPO,
                                 word_timestamps=True, condition_on_previous_text=False)
    _free_whisper()
    words, lines = [], []
    for seg in res.get("segments", []):
        text = seg.get("text", "").strip()
        for w in seg.get("words", []):
            tok = w["word"].strip()
            if tok:
                words.append({"t": round(w["start"] + offset, 3),
                              "d": round(max(w["end"] - w["start"], 0.0), 3), "w": tok})
        if text:
            lines.append({"t": round(seg["start"] + offset, 3),
                          "d": round(max(seg["end"] - seg["start"], 0.0), 3), "text": text})
    if not words:
        return None
    lang = res.get("language") or "en"
    _add_roman(words, lang)
    return {"words": words, "lines": lines, "language": lang}


def _free_whisper():
    """Whisper keeps its model in a module-level cache; drop it and clear MLX's buffers."""
    try:
        from mlx_whisper import transcribe as tmod
        cache = getattr(getattr(tmod, "ModelHolder", None), "model", None)
        if cache is not None:
            tmod.ModelHolder.model = None
            tmod.ModelHolder.model_path = None
            del cache
    except Exception:
        pass
    gc.collect()
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass


# ---------- romanisation ----------

_INDIC = {  # unicode block start -> sanscript scheme name
    0x0900: "DEVANAGARI", 0x0980: "BENGALI", 0x0A00: "GURMUKHI", 0x0A80: "GUJARATI",
    0x0B00: "ORIYA", 0x0B80: "TAMIL", 0x0C00: "TELUGU", 0x0C80: "KANNADA", 0x0D00: "MALAYALAM",
}


def _strip_marks(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def _uroman_inst():
    global _uroman
    if _uroman is None:
        import uroman
        _uroman = uroman.Uroman()
    return _uroman


def _is_latin(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return all(ord(c) < 0x250 for c in letters)


def romanise(text: str, lang: str | None = None) -> str:
    """Readable lowercase Latin: Indic scripts via IAST with diacritics stripped;
    other non-Latin scripts (incl. Urdu/Arabic) via uroman. Latin text is returned unchanged."""
    if _is_latin(text):
        return text
    from indic_transliteration import sanscript
    out = []
    for ch in re.findall(r"\S+|\s+", text):
        block = next((_INDIC[ord(c) & ~0x7F] for c in ch if (ord(c) & ~0x7F) in _INDIC), None)
        if block:
            conv = sanscript.transliterate(ch, getattr(sanscript, block), sanscript.IAST)
            out.append(_strip_marks(conv).lower())
        elif _is_latin(ch):
            out.append(ch)
        else:
            out.append(_strip_marks(_uroman_inst().romanize_string(ch)).lower())
    return "".join(out)


def _add_roman(words: list[dict], lang: str | None):
    for w in words:
        if not _is_latin(w["w"]):
            w["roman"] = romanise(w["w"], lang)


# ---------- paste-and-align ----------

def _norm_token(word: str) -> str:
    """Alignment token: romanised, lowercase a-z and apostrophe only."""
    return re.sub(r"[^a-z']", "", _strip_marks(romanise(word)).lower())


def _mms_align(path: Path, tokens: list[str]) -> list[tuple[float, float]]:
    """Forced-align `tokens` (a-z words) against the audio with torchaudio MMS_FA.
    Returns one (start_s, end_s) per token, clip-relative. Needs a ~1.2 GB download on first use."""
    import torch
    import torchaudio
    bundle = torchaudio.pipelines.MMS_FA
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wave = torch.from_numpy(data.mean(axis=1))[None]
    if sr != bundle.sample_rate:
        wave = torchaudio.functional.resample(wave, sr, bundle.sample_rate)
    model = bundle.get_model(with_star=False)
    try:
        with torch.inference_mode():
            emission, _ = model(wave)
        spans = bundle.get_aligner()(emission[0], bundle.get_tokenizer()(tokens))
        scale = wave.size(1) / emission.size(1) / bundle.sample_rate
        return [(s[0].start * scale, s[-1].end * scale) for s in spans]
    finally:
        del model
        gc.collect()


def align_words(vocals: Path, text: str, lang: str | None, offset: float) -> dict:
    """Align pasted lyrics to the vocals. Displayed words stay as typed; each line of
    the pasted text becomes a line. Words with no alignable letters are dropped."""
    entries = []  # (line_index, word, token)
    for li, line in enumerate(l for l in text.splitlines() if l.strip()):
        for w in line.split():
            tok = _norm_token(w)
            if tok:
                entries.append((li, w, tok))
    if not entries:
        raise ValueError("no lyrics to align")
    spans = _mms_align(Path(vocals), [e[2] for e in entries])
    words, by_line = [], {}
    for (li, w, _), (s, e) in zip(entries, spans):
        rec = {"t": round(s + offset, 3), "d": round(max(e - s, 0.0), 3), "w": w}
        words.append(rec)
        by_line.setdefault(li, []).append(rec)
    lines = [{"t": ws[0]["t"], "d": round(ws[-1]["t"] + ws[-1]["d"] - ws[0]["t"], 3),
              "text": " ".join(x["w"] for x in ws)} for _, ws in sorted(by_line.items())]
    _add_roman(words, lang)
    return {"words": words, "lines": lines, "language": lang or "und"}
