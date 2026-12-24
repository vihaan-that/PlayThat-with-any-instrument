"""Vocal type per section (sung|rap|scream|none) and style profile guess.

Pure-array helpers (vocal_type_from_audio, guess_style, split_rap_melody) are
unit-testable without audio files or models. Only vocal_types() / _f0_fcpe()
touch torchfcpe (CPU).
"""
from __future__ import annotations

import copy
import re
from pathlib import Path

import numpy as np

STYLES = ["western", "metal", "hiphop", "jazzpop", "synthpop", "folk", "indian-film", "indian-classical"]
HOP_S = 0.010
NONE_REL = 0.1      # vocals RMS < 0.1 x mix -> none
SUNG_VOICED = 0.5
SUNG_CENTS = 60.0
SUNG_HELD = 0.35       # or this share of the voice on held notes: 100 of 101 sung 15 s windows, 6 of 12 rap ones
SCREAM_FLATNESS = 0.3
SCREAM_SUSTAIN = 0.7   # fraction of frames that must be active for a scream (noise bursts with gaps = rap)


def _rms(y) -> float:
    y = np.asarray(y, dtype=np.float64)
    return float(np.sqrt(np.mean(y * y))) if y.size else 0.0


def _frames(y, sr, win_s=0.04):
    import librosa
    win, hop = int(win_s * sr), int(HOP_S * sr)
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))
    return librosa.util.frame(y, frame_length=win, hop_length=hop).T


def _f0_acf(y, sr, fmin=70.0, fmax=1000.0, thresh=0.5):
    """Small numpy autocorrelation f0 tracker at 10 ms. Returns f0 (0 = unvoiced)."""
    fr = _frames(np.asarray(y, dtype=np.float64), sr)
    fr = fr - fr.mean(axis=1, keepdims=True)
    n = fr.shape[1]
    spec = np.fft.rfft(fr, 2 * n, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), axis=1)[:, :n]
    ac0 = ac[:, :1] + 1e-12
    ac = ac / ac0
    lo, hi = int(sr / fmax), min(int(sr / fmin), n - 2)
    seg = ac[:, lo:hi]
    k = np.argmax(seg, axis=1)
    peak = seg[np.arange(len(seg)), k]
    lag = (k + lo).astype(float)
    i = np.clip(k + lo, 1, n - 2)
    a, b, c = ac[np.arange(len(ac)), i - 1], ac[np.arange(len(ac)), i], ac[np.arange(len(ac)), i + 1]
    den = a - 2 * b + c
    shift = 0.5 * (a - c) / np.where(np.abs(den) > 1e-12, den, np.inf)
    f0 = sr / (lag + np.clip(shift, -1, 1))
    return np.where((peak >= thresh) & (ac0[:, 0] > 1e-9), f0, 0.0)


_FCPE = None


def _f0_fcpe(y, sr):
    """torchfcpe f0 at 10 ms on CPU (0 = unvoiced)."""
    global _FCPE
    import librosa
    import torch
    from torchfcpe import spawn_bundled_infer_model
    if _FCPE is None:
        _FCPE = spawn_bundled_infer_model(device="cpu")
    y16 = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else np.asarray(y, dtype=np.float32)
    n = max(1, int(len(y16) / 160))
    with torch.no_grad():
        f0 = _FCPE.infer(torch.from_numpy(y16)[None, :, None], sr=16000, decoder_mode="local_argmax",
                         threshold=0.006, f0_min=70, f0_max=1000, interp_uv=False,
                         output_interp_target_length=n)
    return np.nan_to_num(f0[0, :, 0].cpu().numpy())


def _flatness(y, sr, active):
    import librosa
    fr = _frames(np.asarray(y, dtype=np.float64), sr)
    w = np.hanning(fr.shape[1])
    mag = np.abs(np.fft.rfft(fr * w, axis=1)) ** 2 + 1e-12
    flat = np.exp(np.mean(np.log(mag), axis=1)) / np.mean(mag, axis=1)
    m = active[: len(flat)]
    return float(np.mean(flat[: len(m)][m])) if m.any() else 0.0


def _within_note_cents(f0) -> float:
    """Median over voiced runs (>= 5 frames) of the pitch std in cents; inf if no runs."""
    stds, run = [], []
    for v in list(f0) + [0.0]:
        if v > 0:
            run.append(v)
            continue
        if len(run) >= 5:
            c = 1200 * np.log2(np.array(run) / np.median(run))
            stds.append(float(np.std(c)))
        run = []
    return float(np.median(stds)) if stds else float("inf")


def vocal_type_from_audio(y, sr, mix_rms: float | None = None, f0_fn=None) -> str:
    """Classify one stretch of vocal audio as sung|rap|scream|none.

    mix_rms: RMS of the full mix (none when vocals RMS < 0.1 x mix). f0_fn(y, sr)
    returns f0 per 10 ms (0 = unvoiced); defaults to a fast numpy tracker.
    """
    y = np.asarray(y, dtype=np.float64)
    r = _rms(y)
    if r < 1e-4 or (mix_rms is not None and r < NONE_REL * mix_rms):
        return "none"
    fr_rms = np.sqrt(np.mean(_frames(y, sr) ** 2, axis=1))
    active = fr_rms > 0.2 * np.percentile(fr_rms, 95)
    if not active.any():
        return "none"
    f0 = (f0_fn or _f0_acf)(y, sr)
    m = min(len(f0), len(active))
    voiced = (f0[:m] > 0) & active[:m]
    ratio = float(voiced.sum() / max(1, active[:m].sum()))
    if ratio >= SUNG_VOICED:
        if _within_note_cents(np.where(voiced, f0[:m], 0.0)) <= SUNG_CENTS:
            return "sung"
        import indian                  # real singers slide and shake, but keep landing on notes
        cents = np.where(voiced, 1200 * np.log2(np.maximum(f0[:m], 1) / 440), np.nan)
        if sum(h[1] for h in indian.held_notes(cents)) * 100 >= SUNG_HELD * voiced.sum():
            return "sung"
    if ratio < SUNG_VOICED and _flatness(y, sr, active) > SCREAM_FLATNESS and active.mean() >= SCREAM_SUSTAIN:
        return "scream"
    return "rap"


def _mix_rms(vocals: Path, y, sr) -> float:
    """RMS of the mix: sum of sibling stems if present, else the vocals' own loudest section proxy."""
    import soundfile as sf
    mix = None
    for n in ("vocals", "bass", "drums", "guitar", "piano", "other"):
        p = Path(vocals).with_name(n + ".wav")
        if not p.exists():
            continue
        s, ssr = sf.read(str(p), dtype="float32", always_2d=True)
        s = s.mean(axis=1)
        if mix is None:
            mix = s
        else:
            k = min(len(mix), len(s))
            mix = mix[:k] + s[:k]
    return _rms(mix) if mix is not None else _rms(y)


def vocal_types(vocals: Path, sections) -> list[str]:
    """One of sung|rap|scream|none per section, from the vocals stem."""
    import soundfile as sf
    y, sr = sf.read(str(vocals), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    mix = _mix_rms(Path(vocals), y, sr)
    out = []
    for s in sections:
        a, b = int(s["t"] * sr), int((s["t"] + s["d"]) * sr)
        seg = y[a:b]
        out.append("none" if len(seg) < int(0.1 * sr) else vocal_type_from_audio(seg, sr, mix, f0_fn=_f0_fcpe))
    return out


# ---------------------------------------------------------------- rap split

def split_rap_melody(res: dict) -> dict:
    """Copy the notes of rap/scream sections to layers.vocal_rhythm (onsets only). They stay in the melody too:
    how a section is sung is a label, not a reason to lose its pitch."""
    out = copy.deepcopy(res)
    spans = [(s["t"], s["t"] + s["d"]) for s in out.get("sections", []) if s.get("vocal") in ("rap", "scream")]
    mel = out.get("layers", {}).get("melody")
    if not spans or not mel:
        return out
    moved = [{**n, "d": min(n.get("d", 0.1), 0.1)} for n in mel.get("notes", []) if any(a <= n["t"] < b for a, b in spans)]
    if moved:
        vr = out["layers"].setdefault("vocal_rhythm", {"label": "Rapped words (rhythm only)", "notes": []})
        vr["notes"] = sorted(vr.get("notes", []) + moved, key=lambda n: n["t"])
    return out


# ---------------------------------------------------------------- texture
VOICE_LED, PEDAL = 0.45, 0.5   # tuned on 60 s of 36 songs + 5 Saraga recordings, checked on other parts of them


def stays(y, sr) -> float:
    """0..1: how loud the most faithful pitch class still is in the quietest fifth of the seconds.
    A drone (tanpura, harmonium, pedal) never leaves; the notes of a chord come and go."""
    import librosa
    C = librosa.feature.chroma_cqt(y=np.asarray(y, np.float32), sr=sr, hop_length=2048, norm=None)
    k = max(1, sr // 2048 + 1)
    if C.shape[1] < k:
        return 0.0
    C = C[:, :C.shape[1] // k * k].reshape(12, -1, k).mean(axis=2)
    loud = C.sum(axis=0)
    C = C[:, loud > 0.1 * np.median(loud)]
    return float(np.percentile(C / (C.max(axis=0) + 1e-9), 20, axis=1).max()) if C.shape[1] else 0.0


def texture_of(bass, vocals, rest, pedal, distorted=0.0, rapped=0.0) -> str:
    """drone | riff | rhythm | harmonic. Loudness as a share of the mix; `distorted` = share of the notes
    played by distorted guitars; `rapped` = share of the voice that is rap or scream."""
    if rest > 0.02 and vocals > VOICE_LED and pedal >= PEDAL and (bass < 0.25 or (vocals > 0.65 and pedal >= 0.7)):
        return "drone"
    if distorted >= 0.4:
        return "riff"
    return "rhythm" if rapped > 0.5 else "harmonic"


def hear_texture(stems, parts=None) -> dict:
    """{texture, has_bass} from the separated stems and, when there, the transcribed parts. Both are hints:
    `has_bass` says whether the bass stem is loud enough to write the bass from; without it the bass is the lowest
    voice of whatever plays."""
    import librosa
    y = {k: librosa.load(str(p), sr=22050, mono=True)[0] for k, p in stems.items()}
    n = min(len(v) for v in y.values())              # separated stems can differ by a few samples
    y = {k: v[:n] for k, v in y.items()}
    mix = sum(y.values())
    rest = sum(v for k, v in y.items() if k not in ("vocals", "drums"))
    level = lambda v: _rms(v) / (_rms(mix) + 1e-9)
    counts = {k: len(v) for k, v in (parts or {}).items() if k not in ("drums", "voice")}
    bass = level(y["bass"])
    kind = texture_of(bass, level(y["vocals"]), level(rest), max(stays(rest, 22050), stays(mix, 22050)),
                      counts.get("distorted_electric_guitar", 0) / max(1, sum(counts.values())))
    # under a strong voice, a faint "bass" was a tabla's low skin or a guitar's low strings; real ones were 0.22 up
    return {"texture": kind, "has_bass": bass > (0.2 if level(y["vocals"]) > 0.6 else 0.1)}


# -------------------------------------------------------------- style guess

def _is_ext(name: str) -> bool:
    m = re.match(r"^[A-G][#b]?(.*?)(?:/[A-G][#b]?)?$", name)
    q = m.group(1) if m else ""
    return any(x in q for x in ("7", "9", "6")) and not q.startswith("sus")


def chord_stats(res: dict) -> dict:
    names = [c["name"] for c in res.get("chords", []) if c.get("name") and c["name"] != "N"]
    n = max(1, len(names))
    changes = sum(1 for a, b in zip(names, names[1:]) if a != b)
    meter = res.get("meter") or {}
    bpb = meter if isinstance(meter, int) else meter.get("beats_per_bar", 4)
    db = res.get("downbeats") or []
    if len(db) >= 2:
        bars = len(db) - 1
    else:
        ch = res.get("chords", [])
        dur = (ch[-1]["t"] + ch[-1].get("d", 0) - ch[0]["t"]) if ch else 0
        bars = dur * (res.get("tempo") or 120) / 60 / max(1, bpb)
    return {
        "ext_share": sum(_is_ext(c) for c in names) / n,
        "power_share": sum(c.endswith("5") and not c.endswith("/5") for c in names) / n,
        "change_rate": changes / max(1.0, bars),
    }


def drone_strength(chroma) -> float:
    """Share of chroma energy on the strongest pitch class (Sa) plus its fifth (Pa).

    chroma: 12-vector summary, or 12 x T array (averaged over time).
    """
    c = np.asarray(chroma, dtype=float)
    if c.ndim == 2:
        c = c.mean(axis=1)
    tot = c.sum()
    if tot <= 0:
        return 0.0
    sa = int(np.argmax(c))
    return float((c[sa] + c[(sa + 7) % 12]) / tot)


def _stem_features(stems) -> dict:
    """Audio-derived features (flatness, chroma) from stems; empty when unavailable."""
    feats = {}
    try:
        import librosa
        import soundfile as sf
        g = (stems or {}).get("guitar") or (stems or {}).get("other")
        if g and Path(g).exists():
            y, sr = sf.read(str(g), dtype="float32", always_2d=True)
            y = y.mean(axis=1)[: sr * 60]
            feats["flatness"] = float(np.mean(librosa.feature.spectral_flatness(y=y)))
        o = (stems or {}).get("other") or (stems or {}).get("piano")
        if o and Path(o).exists():
            y, sr = sf.read(str(o), dtype="float32", always_2d=True)
            y = y.mean(axis=1)[: sr * 60]
            feats["chroma"] = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    except Exception:
        pass
    return feats


# Whisper's codes for the languages of India (and Urdu, Nepali, Sinhala)
INDIAN = {"hi", "ur", "pa", "te", "ta", "kn", "ml", "mr", "gu", "bn", "sa", "as", "ne", "sd", "si"}


def vocal_share(res: dict, *kinds) -> float:
    """Share of the voiced sections that are sung in one of `kinds` (rap, scream, sung)."""
    long = lambda ks: sum(s.get("d", 0) for s in res.get("sections", []) if s.get("vocal") in ks)
    return long(kinds) / (long(("sung", "rap", "scream")) or 1.0)


def _x(value, thr) -> float:
    """Score in [0, 1]; > 0.5 means the heuristic fired (value above its threshold)."""
    return float(min(1.0, 0.5 * value / thr)) if thr > 0 else 0.0


def guess_style(res: dict, stems=None, features: dict | None = None) -> dict:
    """Guess the style from result facts plus optional stems / precomputed features.

    features may hold "flatness" (guitar-stem spectral flatness) and "chroma"
    (12-vector or 12xT summary). Western is a fixed 0.5 baseline, so ties and
    no-fire cases fall to western.
    """
    feats = dict(features or {})
    if stems and not {"flatness", "chroma"} <= set(feats):
        for k, v in _stem_features(stems).items():
            feats.setdefault(k, v)
    cs = chord_stats(res)
    rap, rap_share = vocal_share(res, "rap"), vocal_share(res, "rap", "scream")
    meter = res.get("meter") or {}
    compound = bool(meter.get("compound")) if isinstance(meter, dict) else False
    layers = res.get("layers", {})
    synth = any(k.startswith(("synth_pad", "synth_lead")) for k in layers)
    texture, lang = res.get("texture"), res.get("lyrics_language")
    if lang and len(res.get("words", [])) < sum(x.get("d", 0) for x in res.get("sections", [])):
        lang = lang if lang in INDIAN else None        # under a word a second: Whisper hears "Thank you." in an alapana

    scores = {s: 0.0 for s in STYLES}
    scores["western"] = 0.5
    scores["hiphop"] = _x(rap if texture == "riff" else rap_share, 0.5)
    scores["jazzpop"] = _x(cs["ext_share"], 0.3)
    if "flatness" in feats:
        scores["metal"] = min(_x(cs["power_share"], 0.5), _x(feats["flatness"], 0.05))
    scores["synthpop"] = 1.0 if synth else 0.0
    scores["folk"] = 1.0 if compound else 0.0
    if "chroma" in feats:
        d = _x(drone_strength(feats["chroma"]), 0.5)
        low = _x(0.1 / max(cs["change_rate"], 1e-3), 1.0)
        scores["indian-classical"] = min(d, low)
        scores["indian-film"] = round(0.45 * d, 3) if scores["indian-classical"] <= 0.5 else 0.0
    heard = None                       # what the ear is sure of outranks the hints above
    if texture == "drone":
        heard = "folk" if compound or (lang and lang not in INDIAN) else "indian-film" if lang == "pa" else "indian-classical"
    elif texture == "riff":
        heard = "metal"
    elif lang in INDIAN and scores["hiphop"] <= 0.5:
        heard = "indian-film"
    if heard:
        scores = {k: min(v, 0.5) for k, v in scores.items()} | {heard: 1.0}
    scores = {k: round(v, 3) for k, v in scores.items()}
    best = max(scores.values())
    winners = [k for k, v in scores.items() if v == best]
    return {"style": "western" if "western" in winners else winners[0], "scores": scores}
