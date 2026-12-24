#!/usr/bin/env python3
"""Multimodal audio inspection tool for music-analysis.

Renders a compact (< 95 KB) multi-panel diagnostic figure (waveform + stem/band RMS,
log-f CQT spectrogram, 12-bin chromagram + bass chroma, melody/bass f0 contours,
and optional result.json overlays), plus concise JSON stats and optional < 95 KB MP3 clip.

Usage:
  .venv/bin/python tools/inspect_audio.py <audio_path> --out <img_path> \
      [--start 0 --dur 45] [--result <result.json>] [--stems-dir <dir>] \
      [--json-out <stats.json>] [--audio-clip <clip.mp3>]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import librosa
from PIL import Image

MAX_BYTES = 95000
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def _find_bin(name: str) -> str:
    for cand in (
        Path(sys.executable).parent / name,
        Path(__file__).resolve().parent.parent / ".venv" / "bin" / name,
    ):
        if cand.exists():
            return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Could not find {name} executable")


def probe_duration(audio_path: Path) -> float:
    import re
    import soundfile as sf
    try:
        return float(sf.info(str(audio_path)).duration)
    except Exception:
        pass
    try:
        ffmpeg = _find_bin("ffmpeg")
        p = subprocess.run([ffmpeg, "-i", str(audio_path)], capture_output=True, text=True)
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", p.stderr)
        if m:
            return int(m.group(1)) * 3600.0 + int(m.group(2)) * 60.0 + float(m.group(3))
    except Exception:
        pass
    return float(librosa.get_duration(path=str(audio_path)))


def load_audio_slice(audio_path: Path, start: float, dur: float, sr: int = 22050) -> np.ndarray:
    ffmpeg = _find_bin("ffmpeg")
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-ss", f"{max(0.0, start):.3f}",
        "-t", f"{max(0.1, dur):.3f}",
        "-i", str(audio_path),
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "f32le", "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    y = np.frombuffer(raw, dtype=np.float32).copy()
    return y


def _unwrap_result(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    data = json.loads(path.read_text())
    if isinstance(data, dict) and isinstance(data.get("result"), dict):
        res = dict(data["result"])
        if "mode" not in res and "mode" in data:
            res["mode"] = data["mode"]
        return res
    return data if isinstance(data, dict) else None


def _discover_stems(stems_dir: Path | None, result: dict | None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if stems_dir and stems_dir.exists():
        for p in sorted(stems_dir.iterdir()):
            if p.suffix.lower() in (".wav", ".flac", ".m4a", ".mp3"):
                out[p.stem] = p
    elif result and isinstance(result.get("stems"), dict):
        for k, v in result["stems"].items():
            p = Path(v)
            if p.exists():
                out[k] = p
    return out


def _rms_envelope(y: np.ndarray, hop_length: int = 512, frame_length: int = 2048) -> np.ndarray:
    return librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]


def _estimate_f0_contours(y: np.ndarray, sr: int, hop_length: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times = librosa.frames_to_time(np.arange(1 + len(y) // hop_length), sr=sr, hop_length=hop_length)
    # Fast YIN for melody (80..900 Hz) and bass (32..220 Hz)
    f0_mel = librosa.yin(y, fmin=80.0, fmax=900.0, sr=sr, frame_length=2048, hop_length=hop_length)
    f0_bass = librosa.yin(y, fmin=32.0, fmax=220.0, sr=sr, frame_length=4096, hop_length=hop_length)
    n = min(len(times), len(f0_mel), len(f0_bass))
    times = times[:n]
    f0_mel = f0_mel[:n]
    f0_bass = f0_bass[:n]

    # Mask unvoiced / silent frames via RMS + spectral flatness / band energy
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop_length))[:, :n]
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    rms = np.sqrt(np.mean(S ** 2, axis=0) + 1e-12)
    rms_thr = max(float(np.percentile(rms, 20)) * 1.2, float(np.max(rms)) * 0.04)

    low_mask = (freqs >= 30) & (freqs <= 230)
    mid_mask = (freqs >= 85) & (freqs <= 1200)
    low_e = np.sqrt(np.mean(S[low_mask] ** 2, axis=0) + 1e-12)
    mid_e = np.sqrt(np.mean(S[mid_mask] ** 2, axis=0) + 1e-12)

    mel_valid = (rms > rms_thr) & (mid_e > float(np.max(mid_e)) * 0.05) & (f0_mel > 82.0) & (f0_mel < 880.0)
    bass_valid = (rms > rms_thr) & (low_e > float(np.max(low_e)) * 0.07) & (f0_bass > 34.0) & (f0_bass < 215.0)

    mel_out = np.where(mel_valid, f0_mel, np.nan)
    bass_out = np.where(bass_valid, f0_bass, np.nan)
    return times, mel_out, bass_out


def _compute_stats(
    audio_path: Path,
    y: np.ndarray,
    sr: int,
    start: float,
    dur_actual: float,
    total_dur: float,
    stems: dict[str, Path],
    result: dict | None,
) -> tuple[dict, dict]:
    hop = 512
    rms_val = float(np.sqrt(np.mean(y ** 2) + 1e-12))

    # Tempo & onset rate
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo_arr = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=hop)
    est_tempo = float(np.atleast_1d(tempo_arr)[0]) if len(np.atleast_1d(tempo_arr)) else 0.0
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=hop, units="time")
    onset_rate = float(len(onsets) / max(dur_actual, 0.1))

    # STFT-based flatness & low-band energy ratio
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    P = S ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    flatness = float(np.mean(librosa.feature.spectral_flatness(S=S + 1e-9)))
    total_p = float(np.sum(P) + 1e-12)
    low_p = float(np.sum(P[freqs < 250.0]))
    mid_p = float(np.sum(P[(freqs >= 250.0) & (freqs < 2000.0)]))
    high_p = float(np.sum(P[freqs >= 2000.0]))
    low_band_ratio = float(low_p / total_p)

    # CQT & chromas
    C_full = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C1"),
                                n_bins=84, bins_per_octave=12))
    y_harm = librosa.effects.harmonic(y, margin=2.0)
    chroma = librosa.feature.chroma_cqt(
        y=y_harm, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C2"),
        n_octaves=5, bins_per_octave=36
    )
    # Bass chroma (C1..B2 = first 24 bins of C_full)
    c_bass = C_full[:24, :]
    bass_chroma = c_bass[:12, :] + c_bass[12:24, :]
    b_max = np.max(bass_chroma, axis=0, keepdims=True) + 1e-9
    bass_chroma_norm = bass_chroma / b_max

    chroma_mean = np.mean(chroma, axis=1)
    if np.max(chroma_mean) > 0:
        chroma_norm = chroma_mean / np.max(chroma_mean)
    else:
        chroma_norm = chroma_mean
    top_idx = np.argsort(chroma_norm)[::-1][:4]
    chroma_peaks = [{"note": NOTE_NAMES[i], "strength": round(float(chroma_norm[i]), 3)} for i in top_idx]

    # Stem RMS if stems provided
    stem_rms: dict[str, float] = {}
    stem_curves: dict[str, np.ndarray] = {}
    for sname, spath in stems.items():
        try:
            ys = load_audio_slice(spath, start, dur_actual, sr=sr)
            if len(ys) > 0:
                stem_rms[sname] = round(float(np.sqrt(np.mean(ys ** 2) + 1e-12)), 5)
                stem_curves[sname] = _rms_envelope(ys, hop_length=hop)
        except Exception:
            pass

    stats = {
        "audio": str(audio_path),
        "duration": round(total_dur, 3),
        "window": [round(start, 3), round(start + dur_actual, 3)],
        "rms": round(rms_val, 5),
        "estimated_tempo_librosa": round(est_tempo, 2),
        "onset_rate": round(onset_rate, 3),
        "spectral_flatness": round(flatness, 5),
        "low_band_ratio": round(low_band_ratio, 4),
        "band_ratios": {
            "low_lt_250hz": round(low_band_ratio, 4),
            "mid_250_2k": round(mid_p / total_p, 4),
            "high_gt_2k": round(high_p / total_p, 4),
        },
        "chroma_peaks": chroma_peaks,
    }
    if stem_rms:
        stats["stem_rms"] = stem_rms

    if result:
        stats["result_summary"] = {
            "style": result.get("style"),
            "style_scores": result.get("style_scores"),
            "tempo": result.get("tempo"),
            "meter": result.get("meter"),
            "key": result.get("key"),
            "tonic_hz": result.get("tonic_hz"),
            "raga": (result.get("raga_suggestions") or [{}])[0].get("name") if result.get("raga_suggestions") else None,
            "tala": (result.get("tala_candidates") or [{}])[0].get("name") if result.get("tala_candidates") else None,
            "n_chords": len(result.get("chords") or []),
            "n_beats": len(result.get("beats") or []),
            "n_sections": len(result.get("sections") or []),
        }

    # Band RMS curves (fallback when no stems)
    band_curves = {
        "low (<250Hz)": np.sqrt(np.mean(P[freqs < 250.0], axis=0) + 1e-12),
        "mid (0.25-2k)": np.sqrt(np.mean(P[(freqs >= 250.0) & (freqs < 2000.0)], axis=0) + 1e-12),
        "high (>2kHz)": np.sqrt(np.mean(P[freqs >= 2000.0], axis=0) + 1e-12),
    }

    viz = {
        "C_db": librosa.amplitude_to_db(C_full, ref=np.max),
        "chroma": chroma,
        "bass_chroma": bass_chroma_norm,
        "stem_curves": stem_curves,
        "band_curves": band_curves,
        "hop": hop,
    }
    return stats, viz


def _save_under_limit(fig: plt.Figure, out_path: Path, max_bytes: int = MAX_BYTES) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115)
    plt.close(fig)
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    ext = out_path.suffix.lower()

    if ext == ".png":
        for colors in (128, 64, 48, 32):
            for scale in (1.0, 0.88, 0.76, 0.65):
                cur = im if scale == 1.0 else im.resize(
                    (max(320, int(im.width * scale)), max(200, int(im.height * scale))),
                    Image.Resampling.LANCZOS,
                )
                q_im = cur.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
                out_buf = io.BytesIO()
                q_im.save(out_buf, format="PNG", optimize=True)
                if out_buf.tell() < max_bytes:
                    out_path.write_bytes(out_buf.getvalue())
                    return out_buf.tell()
    else:
        for scale in (1.0, 0.90, 0.80, 0.70, 0.60):
            cur = im if scale == 1.0 else im.resize(
                (max(320, int(im.width * scale)), max(200, int(im.height * scale))),
                Image.Resampling.LANCZOS,
            )
            for q in (84, 78, 72, 65, 58, 50, 42):
                out_buf = io.BytesIO()
                cur.save(out_buf, format="JPEG", quality=q, optimize=True, progressive=True)
                if out_buf.tell() < max_bytes:
                    out_path.write_bytes(out_buf.getvalue())
                    return out_buf.tell()

    raise RuntimeError(f"Unable to compress {out_path} below {max_bytes} bytes")


def render_figure(
    audio_path: Path,
    y: np.ndarray,
    sr: int,
    start: float,
    dur_actual: float,
    stats: dict,
    viz: dict,
    result: dict | None,
    out_path: Path,
) -> int:
    end = start + dur_actual
    hop = viz["hop"]
    t_wave = np.linspace(start, end, num=len(y), endpoint=False)

    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.6,
    })

    fig = plt.figure(figsize=(11.2, 7.6), facecolor="#ffffff")
    gs = gridspec.GridSpec(
        5, 1,
        height_ratios=[1.15, 1.55, 1.05, 0.72, 1.25],
        hspace=0.34,
        left=0.06, right=0.985, top=0.90, bottom=0.055,
    )

    # Title banner
    peaks_str = " ".join(f"{p['note']}({p['strength']:.2f})" for p in stats["chroma_peaks"][:3])
    title_1 = (
        f"{audio_path.name}  [{start:.1f}-{end:.1f}s / {stats['duration']:.1f}s]  |  "
        f"librosaBPM={stats['estimated_tempo_librosa']:.1f}  onset/s={stats['onset_rate']:.2f}  "
        f"flat={stats['spectral_flatness']:.3f}  lowRatio={stats['low_band_ratio']:.2f}  chroma:{peaks_str}"
    )
    title_2 = ""
    if result:
        rs = stats.get("result_summary", {})
        m_lbl = (rs.get("meter") or {}).get("label") if isinstance(rs.get("meter"), dict) else rs.get("meter")
        bits = [
            f"style={rs.get('style')}",
            f"tempo={rs.get('tempo')}",
            f"meter={m_lbl}",
            f"key={rs.get('key')}",
        ]
        if rs.get("tonic_hz"):
            bits.append(f"Sa={rs['tonic_hz']:.1f}Hz")
        if rs.get("raga"):
            bits.append(f"raga={rs['raga']}")
        if rs.get("tala"):
            bits.append(f"tala={rs['tala']}")
        title_2 = "Result: " + "  |  ".join(str(b) for b in bits)
    fig.suptitle(title_1 + ("\n" + title_2 if title_2 else ""), fontsize=8.5, fontweight="bold", y=0.975)

    # ---------------- Panel 1: Waveform + Stem/Band RMS + Beats/Sections
    ax1 = fig.add_subplot(gs[0])
    # Downsample waveform envelope to ~1200 bins for crisp rendering
    n_bins = min(1200, max(100, len(y) // 16))
    step = max(1, len(y) // n_bins)
    trim = (len(y) // step) * step
    y_blk = y[:trim].reshape(-1, step)
    t_blk = t_wave[:trim].reshape(-1, step)[:, 0]
    ax1.fill_between(t_blk, y_blk.min(axis=1), y_blk.max(axis=1), color="#9db4c8", alpha=0.55, linewidth=0)

    # Overlay stem or band RMS on twinx (normalized)
    ax1_r = ax1.twinx()
    curves = viz["stem_curves"] if viz["stem_curves"] else viz["band_curves"]
    palette = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
    max_curve = max((float(np.max(c)) for c in curves.values() if len(c)), default=1e-6) + 1e-9
    for idx, (cname, cvals) in enumerate(curves.items()):
        tc = start + librosa.frames_to_time(np.arange(len(cvals)), sr=sr, hop_length=hop)
        m = tc <= end + 0.05
        ax1_r.plot(tc[m], cvals[m] / max_curve, linewidth=0.9, alpha=0.9,
                   color=palette[idx % len(palette)], label=cname)
    ax1_r.set_ylim(0, 1.15)
    ax1_r.set_yticks([])
    ax1_r.legend(loc="upper right", ncol=min(6, len(curves)), fontsize=6.5, frameon=True, framealpha=0.75)

    # Overlay result beats, downbeats, sections
    if result:
        for b in result.get("beats") or []:
            if start <= b <= end:
                ax1.axvline(b, color="#444444", alpha=0.22, linewidth=0.5)
        for db in result.get("downbeats") or []:
            if start <= db <= end:
                ax1.axvline(db, color="#b2182b", alpha=0.65, linewidth=0.9, linestyle="--")
        for s in result.get("sections") or []:
            st, sd = float(s.get("t", 0)), float(s.get("d", 0))
            if st + sd >= start and st <= end:
                x0 = max(start, st)
                ax1.axvline(x0, color="#006d2c", alpha=0.7, linewidth=1.1)
                lbl = f"{s.get('label', '')}" + (f"({s['vocal']})" if s.get("vocal") else "")
                ax1.text(x0 + 0.25, 0.88, lbl, transform=ax1.get_xaxis_transform(),
                         fontsize=7, fontweight="bold", color="#00441b",
                         bbox=dict(boxstyle="round,pad=0.12", facecolor="#e5f5e0", edgecolor="none", alpha=0.8))

    ax1.set_xlim(start, end)
    ax1.set_ylim(-1.05 * max(0.05, float(np.max(np.abs(y)))), 1.05 * max(0.05, float(np.max(np.abs(y)))))
    ax1.set_ylabel("Amp")
    ax1.set_title("Waveform + " + ("Stem RMS" if viz["stem_curves"] else "Band Energy") +
                  (" + Beats/Sections" if result else ""), loc="left", pad=2)
    ax1.tick_params(labelbottom=False)

    # ---------------- Panel 2: Log-f CQT Spectrogram
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    C_db = viz["C_db"]
    ax2.imshow(
        C_db, origin="lower", aspect="auto", cmap="magma",
        extent=[start, end, 0, C_db.shape[0]], vmin=-65, vmax=0, interpolation="nearest"
    )
    oct_ticks = [0, 12, 24, 36, 48, 60, 72]
    oct_labels = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]
    ax2.set_yticks(oct_ticks)
    ax2.set_yticklabels(oct_labels)
    if result and result.get("tonic_hz"):
        sa = float(result["tonic_hz"])
        c1_hz = librosa.note_to_hz("C1")
        for mult, col, ls, lbl in [(0.5, "#00e5ff", ":", None), (1.0, "#00e5ff", "-", "Sa"),
                                   (1.5, "#76ff03", "--", "Pa"), (2.0, "#00e5ff", "-", "2Sa"),
                                   (4.0, "#00e5ff", ":", None)]:
            hz = sa * mult
            if c1_hz <= hz <= c1_hz * (2 ** 7):
                bin_pos = 12.0 * np.log2(hz / c1_hz)
                ax2.axhline(bin_pos, color=col, linestyle=ls, linewidth=0.95, alpha=0.85)
                if lbl:
                    ax2.text(start + 0.3, bin_pos + 0.7, lbl, color=col, fontsize=6.5, fontweight="bold")
    ax2.set_ylabel("CQT Pitch")
    ax2.set_title("Log-Frequency CQT Spectrogram (C1–B7)", loc="left", pad=2)
    ax2.tick_params(labelbottom=False)

    # ---------------- Panel 3a: 12-bin Harmonic Chromagram + Chords
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax3.imshow(
        viz["chroma"], origin="lower", aspect="auto", cmap="viridis",
        extent=[start, end, 0, 12], vmin=0, vmax=1, interpolation="nearest"
    )
    ax3.set_yticks(np.arange(12) + 0.5)
    ax3.set_yticklabels(NOTE_NAMES, fontsize=5.8)
    if result and result.get("chords"):
        last_x = -1e9
        for ch in result["chords"]:
            ct, cd = float(ch.get("t", 0)), float(ch.get("d", 0))
            if ct + cd >= start and ct <= end:
                x0 = max(start, ct)
                ax3.axvline(x0, color="#ffffff", alpha=0.4, linewidth=0.5)
                if x0 - last_x >= max(1.2, dur_actual / 28.0):
                    nm = str(ch.get("name", ""))
                    if ch.get("bass") and "/" not in nm:
                        nm = f"{nm}/{ch['bass']}"
                    ax3.text(x0 + 0.1, 10.6, nm, color="#ffffff", fontsize=6.3, fontweight="bold",
                             bbox=dict(boxstyle="square,pad=0.08", facecolor="#000000", edgecolor="none", alpha=0.55))
                    last_x = x0
    ax3.set_ylabel("Chroma")
    ax3.set_title("12-Bin Harmonic Chromagram" + (" + Result Chords" if result and result.get("chords") else ""),
                  loc="left", pad=2)
    ax3.tick_params(labelbottom=False)

    # ---------------- Panel 3b: Bass Chromagram
    ax4 = fig.add_subplot(gs[3], sharex=ax1)
    ax4.imshow(
        viz["bass_chroma"], origin="lower", aspect="auto", cmap="cividis",
        extent=[start, end, 0, 12], vmin=0, vmax=1, interpolation="nearest"
    )
    ax4.set_yticks([0.5, 4.5, 7.5, 11.5])
    ax4.set_yticklabels(["C", "E", "G", "B"], fontsize=6.5)
    ax4.set_ylabel("Bass PC")
    ax4.set_title("Bass Chromagram (C1–B2, 32–130 Hz)", loc="left", pad=2)
    ax4.tick_params(labelbottom=False)

    # ---------------- Panel 4: F0 Melody & Bass Contours
    ax5 = fig.add_subplot(gs[4], sharex=ax1)
    t_f0, f0_mel, f0_bass = _estimate_f0_contours(y, sr, hop_length=hop)
    t_f0 = start + t_f0
    ax5.plot(t_f0, f0_mel, ".", markersize=2.0, color="#1f77b4", alpha=0.85, label="melody f0 (YIN)")
    ax5.plot(t_f0, f0_bass, ".", markersize=2.2, color="#d95f02", alpha=0.85, label="bass f0 (YIN)")

    if result and isinstance(result.get("layers"), dict):
        mel_notes = (result["layers"].get("melody") or {}).get("notes") or []
        bass_notes = (result["layers"].get("bass") or {}).get("notes") or []
        for idx, n in enumerate(mel_notes):
            nt, nd, npitch = float(n.get("t", 0)), float(n.get("d", 0)), float(n.get("p", 60))
            if nt + nd >= start and nt <= end:
                hz = float(librosa.midi_to_hz(npitch))
                ax5.hlines(hz, max(start, nt), min(end, nt + nd), colors="#08306b", linewidth=1.6,
                           label="result melody" if idx == 0 else None)
        for idx, n in enumerate(bass_notes):
            nt, nd, npitch = float(n.get("t", 0)), float(n.get("d", 0)), float(n.get("p", 40))
            if nt + nd >= start and nt <= end:
                hz = float(librosa.midi_to_hz(npitch))
                ax5.hlines(hz, max(start, nt), min(end, nt + nd), colors="#7f2704", linewidth=1.6,
                           label="result bass" if idx == 0 else None)

    if result and result.get("tonic_hz"):
        sa = float(result["tonic_hz"])
        for mult in (0.5, 1.0, 2.0):
            if 32 <= sa * mult <= 900:
                ax5.axhline(sa * mult, color="#00acc1", linestyle="--", linewidth=0.8, alpha=0.75)

    ax5.set_yscale("log")
    ax5.set_ylim(32, 920)
    ax5.set_yticks([55, 110, 220, 440, 880])
    ax5.set_yticklabels(["55", "110", "220", "440", "880"])
    ax5.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax5.grid(True, which="major", axis="y", alpha=0.25, linewidth=0.5)
    ax5.legend(loc="upper right", ncol=4, fontsize=6.5, frameon=True, framealpha=0.8)
    ax5.set_ylabel("Hz (log)")
    ax5.set_xlabel("Time (s)")
    ax5.set_title("Melody & Bass F0 Contours" + (" + Result Notes" if result else ""), loc="left", pad=2)

    return _save_under_limit(fig, out_path)


def export_audio_clip(audio_path: Path, clip_path: Path, start: float, clip_dur: float, max_bytes: int = MAX_BYTES) -> int:
    ffmpeg = _find_bin("ffmpeg")
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, min(15.0, clip_dur))
    for br in ("48k", "40k", "32k", "24k", "16k"):
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-ss", f"{max(0.0, start):.3f}",
            "-t", f"{dur:.3f}",
            "-i", str(audio_path),
            "-vn", "-ac", "1", "-ar", "22050", "-b:a", br,
            str(clip_path),
        ]
        subprocess.check_call(cmd)
        sz = clip_path.stat().st_size
        if sz < max_bytes:
            return sz
    raise RuntimeError(f"Audio clip {clip_path} exceeded {max_bytes} bytes even at lowest bitrate")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate <95KB multimodal audio diagnostic figure & stats.")
    ap.add_argument("audio_path", type=Path, help="Input audio file (.m4a, .mp3, .wav, ...)")
    ap.add_argument("--out", required=True, type=Path, help="Output image path (.jpg or .png)")
    ap.add_argument("--start", type=float, default=0.0, help="Start offset in seconds (default 0)")
    ap.add_argument("--dur", type=float, default=45.0, help="Window duration in seconds (default 45)")
    ap.add_argument("--result", type=Path, default=None, help="Optional result.json or job.json")
    ap.add_argument("--stems-dir", type=Path, default=None, help="Optional directory containing separated stems")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to write stats JSON")
    ap.add_argument("--audio-clip", type=Path, default=None, help="Optional <95KB mono MP3 clip path (12-15s)")
    args = ap.parse_args(argv)

    if not args.audio_path.exists():
        print(f"ERROR: audio not found: {args.audio_path}", file=sys.stderr)
        return 2

    total_dur = probe_duration(args.audio_path)
    start = max(0.0, min(args.start, max(0.0, total_dur - 1.0)))
    req_dur = min(args.dur, max(0.5, total_dur - start))

    sr = 22050
    y = load_audio_slice(args.audio_path, start, req_dur, sr=sr)
    if len(y) == 0:
        print(f"ERROR: decoded 0 samples from {args.audio_path}", file=sys.stderr)
        return 3
    dur_actual = len(y) / sr

    result = _unwrap_result(args.result)
    stems = _discover_stems(args.stems_dir, result)
    stats, viz = _compute_stats(args.audio_path, y, sr, start, dur_actual, total_dur, stems, result)
    img_bytes = render_figure(args.audio_path, y, sr, start, dur_actual, stats, viz, result, args.out)
    assert os.path.getsize(args.out) < MAX_BYTES, f"{args.out} size {os.path.getsize(args.out)} >= {MAX_BYTES}"
    stats["image_out"] = str(args.out)
    stats["image_bytes"] = img_bytes

    if args.audio_clip:
        clip_dur = min(14.0, max(min(12.0, dur_actual), min(15.0, dur_actual)))
        clip_bytes = export_audio_clip(args.audio_path, args.audio_clip, start, clip_dur)
        assert os.path.getsize(args.audio_clip) < MAX_BYTES
        stats["audio_clip_out"] = str(args.audio_clip)
        stats["audio_clip_bytes"] = clip_bytes

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(stats, indent=2))

    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
