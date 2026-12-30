#!/usr/bin/env python3
"""Local helper for Piano Coach.

  python3 serve.py            -> open http://localhost:8000

* Serves piano-coach.html on localhost (browsers allow microphone access there).
* /api/transcribe  high-quality transcription (pipeline.py: Transkun, Demucs, Basic Pitch,
                   chord recognition). Runs in the project's .venv, which this script
                   switches to automatically.
* /api/meter?id=&label=9/8   override the meter of a finished job (new bars, chord re-strikes, cover)
* /api/lyrics?id=[&lang=]  POST pasted lyrics (text body): aligned to that job's vocals stem
* /api/export?id=  zip of stems + README (POST the MIDI bytes as the body to add song.mid)
* /api/glow?id=&layer=vocals|rest  cached CQT spectral glow PNG for the Five Layers viewer
* /api/fetch?url=  downloads a YouTube video with yt-dlp (pip install yt-dlp) into ./downloads/.
                   Only download videos you have the right to use for personal practice.
"""
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
VENV_PY = ROOT / ".venv" / "bin" / "python"
# Re-launch inside the project's virtual environment (where the AI models are installed)
if VENV_PY.exists() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
    os.execv(str(VENV_PY), [str(VENV_PY), __file__, *sys.argv[1:]])

DOWNLOADS = ROOT / "downloads"
JOBS_DIR = ROOT / "jobs"
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000

try:
    import pipeline  # noqa: E402
    HQ_ERROR = None
except Exception as e:  # models not installed: the page falls back to in-browser Basic Pitch
    pipeline, HQ_ERROR = None, f"{type(e).__name__}: {e}"

JOBS: dict[str, dict] = {}
GPU_LOCK = threading.Lock()  # one heavy job at a time


CONTROLS: dict[str, "pipeline.Control"] = {}
PUBLIC = ("id", "name", "mode", "range", "state", "stage", "pct", "done", "error", "created", "started", "finished")


def run_job(job_id: str, src: Path, params: dict):
    job, ctl = JOBS[job_id], CONTROLS[job_id]

    def progress(stage, pct):
        job.update(stage=stage, pct=pct)
        ctl.checkpoint()  # waits here while paused; raises Cancelled when cancelled

    got_lock = False
    try:
        # wait in the queue without holding the GPU (a paused queued job lets the next one go first)
        while True:
            if ctl.cancelled:
                raise pipeline.Cancelled()
            if not ctl.paused and GPU_LOCK.acquire(timeout=0.5):
                got_lock = True
                break
            if ctl.paused:
                time.sleep(0.3)
            else:
                job["stage"] = "Waiting for the previous transcription to finish"
        job.update(state="paused" if ctl.paused else "running", started=time.time())
        job["result"] = pipeline.run(src, src.parent, params["mode"], params["start"], params["end"],
                                     params["isolate"], progress, control=ctl, lyrics=params.get("lyrics", True))
        job["state"] = "done"
    except pipeline.Cancelled:
        job.update(state="cancelled", stage="Cancelled")
        shutil.rmtree(src.parent, ignore_errors=True)  # stems + wavs of a song are ~0.5 GB
    except subprocess.CalledProcessError as e:
        err = (e.stderr or b"").decode(errors="replace").strip().splitlines()
        job.update(state="error", error=err[-1] if err else str(e))
    except Exception as e:
        traceback.print_exc()
        job.update(state="error", error=f"{type(e).__name__}: {e}")
    finally:
        if got_lock:
            GPU_LOCK.release()
        job.update(done=True, finished=time.time())
        CONTROLS.pop(job_id, None)
        if job["state"] in ("done", "error"):  # keep results across server restarts
            try:
                (src.parent / "job.json").write_text(json.dumps(job))
            except OSError:
                pass


def save_job(job: dict):
    try:
        (JOBS_DIR / job["id"] / "job.json").write_text(json.dumps(job))
    except OSError:
        pass


def edit_result(job_id: str, edit, heavy: bool = False) -> tuple[int, dict]:
    """Apply `edit(result) -> result` to a finished job's result and save it. A `heavy` edit
    (one that loads a model) needs the GPU lock and is refused while a transcription runs."""
    job = JOBS.get(job_id)
    if not job:
        return 404, {"error": "unknown job"}
    if job.get("state") != "done" or not job.get("result"):
        return 409, {"error": f"job is {job.get('state')}, not done"}
    if heavy and not GPU_LOCK.acquire(timeout=1):
        return 503, {"error": "a transcription is running; try again when it has finished"}
    try:
        job["result"] = edit(job["result"])
    except ValueError as e:
        return 400, {"error": str(e)}
    except Exception as e:
        traceback.print_exc()
        return 500, {"error": f"{type(e).__name__}: {e}"}
    finally:
        if heavy:
            GPU_LOCK.release()
    save_job(job)
    return 200, job["result"]


def job_vocals(job: dict) -> Path | None:
    rel = ((job.get("result") or {}).get("stems") or {}).get("vocals")
    p = (ROOT / rel.lstrip("/")).resolve() if rel else None
    return p if p and p.is_relative_to(ROOT) and p.exists() else None


def lyrics_job(job_id: str, text: str, lang: str | None = None) -> tuple[int, dict]:
    job = JOBS.get(job_id)
    if not job:
        return 404, {"error": "unknown job"}
    vocals = job_vocals(job)
    if vocals is None:
        return 409, {"error": "this job has no vocals stem (song mode keeps one)"}
    start = float((job.get("range") or [0])[0] or 0)
    return edit_result(job_id, lambda r: pipeline.align_lyrics(r, vocals, text, start, lang), heavy=True)


def load_lines_full_jobs():
    """Expose prebuilt Five Layers songs from lines-full (read-only, zero disk duplication)."""
    base = next((p for p in (ROOT / "jobs" / "lines-full", ROOT / ".claude" / "worktrees" / "cross-genre" / "jobs" / "lines-full")
                 if (p / "work").is_dir()), None)
    if base is None:
        return None
    for f in sorted((base / "work").glob("*.five.json"), key=lambda p: int(p.stem.split(".")[0]) if p.stem.split(".")[0].isdigit() else 999):
        stem = f.stem.split(".")[0]
        if not stem.isdigit():
            continue
        i = int(stem)
        try:
            d = json.loads(f.read_text())[0]
        except (OSError, ValueError, IndexError, KeyError):
            continue
        jid = f"f{i:011d}"
        if jid in JOBS:
            continue
        facts_str = d.get("facts") or ""
        key = facts_str.split(" · ")[0] if " · " in facts_str else (d.get("home") or "C") + " major"
        tu = float(d.get("tu") or 0.0)
        cents = round(tu * 100.0, 1)
        meter_lbl = next((x.strip() for x in facts_str.split(" · ") if "/" in x and len(x.strip()) <= 5), "4/4")
        try:
            bpb = int(meter_lbl.split("/")[0])
            compound = meter_lbl.endswith("/8") and bpb % 3 == 0 and bpb > 3
            if compound:
                bpb //= 3
        except ValueError:
            bpb, compound, meter_lbl = 4, False, "4/4"
        home_hz = 0.0
        for part in facts_str.split(" · "):
            if " Hz" in part and "=" in part:
                try:
                    home_hz = float(part.split("=")[1].split("Hz")[0].strip())
                except ValueError:
                    pass
        to_chords = lambda arr: [{"t": float(c[0]), "d": float(c[1]), "name": c[2], "conf": float(c[3]), "roman": c[4], "source": c[5]}
                                 for c in (arr or []) if len(c) >= 6]
        mel_notes = [{"t": float(x[0]), "d": float(x[1]), "p": int(x[2]), "a": 0.75, "h": "r", "deg": x[3]}
                     for x in (d.get("nt") or []) if len(x) >= 5 and not x[4]]
        lead_notes = [{"t": float(x[0]), "d": float(x[1]), "p": int(x[2]), "a": 0.65, "h": "r", "deg": x[3]}
                      for x in (d.get("nt") or []) if len(x) >= 5 and x[4]]
        # Convert bass pitch curve to sparse notes for timeline / play / MIDI
        bfps = float(d.get("f") or 25.0)
        bp = d.get("p") or []
        bl = d.get("l") or []
        bass_notes, cur_p, cur_a = [], None, 0
        for k, v in enumerate(bp + [None]):
            q = None if v is None else int(round(v - tu))
            if q != cur_p:
                if cur_p is not None and (k - cur_a) / bfps >= 0.08:
                    amp = max(0.25, min(1.0, (bl[cur_a] / 9.0) if cur_a < len(bl) else 0.65))
                    bass_notes.append({"t": round(cur_a / bfps, 3), "d": round((k - cur_a) / bfps, 3), "p": cur_p, "a": round(amp, 2), "h": "l"})
                cur_p, cur_a = q, k
        drum = "is a drum" in facts_str
        has_bass = "bass player heard" in facts_str
        tag = d.get("i") or f"n{i}"
        sections = [{"t": float(p["t"]), "d": float(p["d"]), "label": p["l"], "vocal": p.get("v") or "sung", "conf": 0.8}
                    for p in (d.get("parts") or [])]
        res = {
            "version": 2,
            "mode": "song",
            "title": d.get("t"),
            "tempo": float(d.get("bpm") or 0),
            "beats": d.get("bt") or [],
            "downbeats": d.get("db") or [],
            "meter": {"beats_per_bar": bpb, "compound": compound, "label": meter_lbl, "conf": 0.8},
            "key": key,
            "key_confidence": 0.85,
            "tuning_cents": cents,
            "tonic_hz": home_hz,
            "has_bass": has_bass,
            "chords": to_chords(d.get("ch")),
            "suggested_chords": to_chords(d.get("sg")),
            "combined_chords": to_chords(d.get("cb")),
            "phrases": [{"t": float(t), "d": 0.5} for t in (d.get("ph") or [])],
            "vocal_line": {"fps": 25, "t": 0.0, "pitch": d.get("m") or [], "loud": [x / 9.0 for x in (d.get("ml") or [])]},
            "lead_line": {"fps": 25, "t": 0.0, "pitch": d.get("ld") or []},
            "bass_line": {"fps": bfps, "t": 0.0, "pitch": bp, "loud": [x / 9.0 for x in bl]},
            "flow": {"fps": 25, "t": 0.0, "home": 48 + int(d.get("d") or 0), "pitch": d.get("fl") or []},
            "sections": sections,
            "layers": {
                "melody": {"label": "Vocal melody", "notes": mel_notes},
                **({"lead": {"label": "Lead line where nobody sings", "notes": lead_notes}} if lead_notes else {}),
                "bass": {"label": "Bass line" if has_bass else "Lowest voice (no bass player)", "drum": drum, "notes": bass_notes},
            },
            "stems": {p.stem: "/" + p.relative_to(ROOT).as_posix() for p in sorted((base / "work" / stem / "sep").rglob("*.wav"))
                      if not p.stem.endswith("_padded")},
            "media": f"/lines-full/{tag}_s.m4a",
            "glow_voc": f"/lines-full/{tag}v.png",
            "glow_rest": f"/lines-full/{tag}.png",
            "audition": {k: f"/lines-full/{tag}_{k}.m4a" for k in ("s", "m", "b", "c", "x", "g", "f", "mf", "vc", "vx", "vg")
                         if (base / f"{tag}_{k}.m4a").is_file()},
        }
        JOBS[jid] = {
            "id": jid, "name": d.get("t") or f"Song {i}", "mode": "song", "range": [0.0, None],
            "state": "done", "stage": "Done", "pct": 1.0, "done": True, "error": None,
            "created": 1800000000.0 - i, "started": 1800000000.0 - i, "finished": 1800000000.0 - i,
            "result": res,
        }
    return base


LINES_FULL_DIR = None


def load_saved_jobs():
    if JOBS_DIR.exists():
        for f in JOBS_DIR.glob("*/job.json"):
            try:
                job = json.loads(f.read_text())
                JOBS[job["id"]] = job
            except (OSError, ValueError, KeyError):
                pass


def control_job(job_id: str, action: str) -> tuple[int, dict]:
    job, ctl = JOBS.get(job_id), CONTROLS.get(job_id)
    if not job:
        return 404, {"error": "unknown job"}
    if job["done"] or ctl is None:
        return 409, {"error": f"job already {job['state']}"}
    if action == "pause":
        ctl.pause()
        job["state"] = "paused"
    elif action == "resume":
        ctl.resume()
        job["state"] = "running" if job.get("started") else "queued"
    elif action == "cancel":
        ctl.cancel()
        job["stage"] = "Cancelling…"
    else:
        return 400, {"error": "action must be pause, resume or cancel"}
    return 200, {k: job.get(k) for k in PUBLIC}


# ---------------------------------------------------------------------- DAW export
JOB_ID_RE = re.compile(r"[0-9a-f]{1,64}")


def export_job_dir(job_id):
    """jobs/<id> for a hex id that exists, else None. Never resolves outside JOBS_DIR."""
    if not isinstance(job_id, str) or not JOB_ID_RE.fullmatch(job_id):
        return None
    d = JOBS_DIR / job_id
    if d.is_symlink() or not d.is_dir() or d.resolve().parent != JOBS_DIR.resolve():
        return None
    return d


def export_readme(result):
    result = result or {}
    meter = result.get("meter")
    meter = meter.get("label") if isinstance(meter, dict) else (f"{meter}/4" if meter else "unknown")
    secs = result.get("sections") or []
    lines = [
        "Piano Coach - Open in a DAW",
        "===========================",
        "",
        f"Title:    {result.get('title') or result.get('name') or 'untitled'}",
        f"Tempo:    {round(float(result['tempo']), 1) if result.get('tempo') else 'unknown'} BPM",
        f"Key:      {result.get('key') or 'unknown'}",
        f"Meter:    {meter}",
        "Sections: " + (", ".join(f"{x.get('label', '?')} @ {float(x.get('t', 0)):.1f}s" for x in secs) or "none detected"),
        "",
        "Contents",
        "  song.mid     multitrack MIDI (tempo/meter track, one track per layer, Cover RH and Cover LH)",
        "  stems/*.wav  the separated audio stems (vocals, drums, bass, ...)",
        "",
        "How to import (GarageBand, Logic Pro, Reaper)",
        "  1. Create a new empty project and set its tempo to the BPM above (and the time signature).",
        "  2. Drag song.mid into the project and drop it at bar 1. Each MIDI track becomes an instrument track.",
        "  3. Drag the stems/*.wav files in, also at bar 1. They start at the same moment as the MIDI.",
        "  4. If the audio sits a little off the grid, nudge the stems; the MIDI is timed from the song start.",
        "",
    ]
    return "\n".join(lines)


def build_glow_png(job_id, layer):
    """Cached CQT spectrogram glow PNG (green vocals, blue instruments) for jobs/<id> or prebuilt lines-full songs.
    Returns (status_code, png_bytes | error_str)."""
    if layer not in ("vocals", "rest"):
        return 400, "layer must be vocals or rest"
    job = JOBS.get(job_id)
    if job and LINES_FULL_DIR is not None:
        rel = (job.get("result") or {}).get("glow_voc" if layer == "vocals" else "glow_rest")
        if rel and rel.startswith("/lines-full/"):
            p = (LINES_FULL_DIR / rel.removeprefix("/lines-full/")).resolve()
            if p.is_file() and LINES_FULL_DIR.resolve() in p.parents:
                return 200, p.read_bytes()
    d = export_job_dir(job_id)
    if d is None:
        return 404, "unknown job"
    cache = d / ("glow_voc.png" if layer == "vocals" else "glow_rest.png")
    if cache.is_file():
        return 200, cache.read_bytes()
    stems = {p.stem: p for p in (d / "sep").rglob("*.wav") if not p.is_symlink()} if (d / "sep").is_dir() else {}
    if layer == "vocals":
        src = stems.get("vocals")
        if not src:
            return 404, "vocals stem not found"
        sources = [src]
        rgb = (30, 170, 95)
    else:
        sources = [stems[k] for k in ("bass", "guitar", "piano", "other") if k in stems]
        if not sources:
            mix = d / "mix.wav"
            if not mix.is_file():
                return 404, "instrument audio not found"
            sources = [mix]
        rgb = (60, 130, 230)
    try:
        import librosa
        import numpy as np
        from PIL import Image
        sr, lo, hi = 22050, 24, 84
        ys = [librosa.load(str(p), sr=sr, mono=True)[0] for p in sources]
        n = min(len(y) for y in ys)
        y = sum(v[:n] for v in ys)
        if not len(y):
            return 404, "empty audio"
        nbins = (hi - lo + 1) * 3
        C = np.abs(librosa.cqt(y, sr=sr, hop_length=512, fmin=librosa.midi_to_hz(lo - 1 / 3),
                               n_bins=nbins, bins_per_octave=36))
        ref = float(np.percentile(C, 99.7)) + 1e-6
        A = np.clip(1 + librosa.amplitude_to_db(C, ref=ref) / 38, 0, 1) ** 1.4
        im = np.zeros((*A.shape, 4), np.uint8)
        im[..., :3] = rgb
        im[..., 3] = (A[::-1] * 200).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(im).save(buf, format="PNG", optimize=True)
        data = buf.getvalue()
        try:
            cache.write_bytes(data)
        except OSError:
            pass
        return 200, data
    except Exception as e:
        return 500, f"{type(e).__name__}: {e}"


def build_export_zip(job_dir, midi_bytes, result):
    """Zip bytes: song.mid (if given), stems/*.wav from <job_dir>/sep, README.txt. Reads only inside job_dir."""
    job_dir = Path(job_dir).resolve()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        if midi_bytes:
            z.writestr("song.mid", midi_bytes)
        sep = job_dir / "sep"
        if sep.is_dir():
            seen = set()
            for f in sorted(sep.rglob("*.wav")):
                if f.is_symlink() or not f.is_file() or job_dir not in f.resolve().parents:
                    continue
                name = f"stems/{f.stem}.wav"
                if name not in seen:
                    seen.add(name)
                    z.write(f, name)
        z.writestr("README.txt", export_readme(result))
    return buf.getvalue()


def parse_range(header: str | None, size: int):
    """A single "bytes=a-b" / "bytes=a-" / "bytes=-n" Range header -> (start, end) inclusive,
    None when there is no usable header (serve the whole file), or "unsatisfiable" (416)."""
    m = re.fullmatch(r"\s*bytes=(\d*)-(\d*)\s*", header or "")
    if not m or (m[1] == "" and m[2] == ""):
        return None
    if m[1] == "":
        start, end = max(0, size - int(m[2])), size - 1
    else:
        start, end = int(m[1]), min(int(m[2]), size - 1) if m[2] else size - 1
    return (start, end) if start <= end and start < size else "unsatisfiable"


class _Limited(io.RawIOBase):
    """Reads at most n bytes of an open file (a Range response body for copyfile)."""

    def __init__(self, f, n):
        self.f, self.left = f, n

    def read(self, size=-1):
        if self.left <= 0:
            return b""
        size = self.left if size is None or size < 0 else min(size, self.left)
        data = self.f.read(size)
        self.left -= len(data)
        return data

    def close(self):
        self.f.close()
        super().close()


RANGE_PIECE = 2 << 20  # about 12 s of a wav stem. A whole file would hold one of the browser's 6 connections while it plays


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def send_head(self):
        """Static files with Range support, so the browser can seek in videos and stems."""
        path = self.translate_path(urlparse(self.path).path)
        rng = self.headers.get("Range")
        if not rng or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        span = parse_range(rng, size)
        if span is None:
            return super().send_head()
        if span == "unsatisfiable":
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        start, end = span
        if rng.strip().endswith("-"):   # "from here on": the browser asks again for the rest when it needs it
            end = min(end, start + RANGE_PIECE - 1)
        f = open(path, "rb")
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-type", self.guess_type(path))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        return _Limited(f, end - start + 1)

    def log_message(self, fmt, *args):  # keep the console quiet about polling
        if "/api/job" not in (str(args[0]) if args else ""):
            super().log_message(fmt, *args)

    def send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_export(self, q, midi):
        d = export_job_dir(q.get("id", ""))
        if d is None:
            return self.send_json(404, {"error": "unknown job"})
        job = JOBS.get(q["id"]) or {}
        body = build_export_zip(d, midi, job.get("result"))
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Disposition", f'attachment; filename="piano-coach-{q["id"][:8]}.zip"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # ------------------------------------------------------------------ POST
    def do_POST(self):
        u = urlparse(self.path)
        if u.path == "/api/export":  # ?id= ; body = the MIDI bytes from the page
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if export_job_dir(q.get("id", "")) is None:
                return self.send_json(404, {"error": "unknown job"})
            length = int(self.headers.get("Content-Length") or 0)
            return self.send_export(q, self.rfile.read(length) if length else b"")
        if u.path.startswith("/api/job/"):  # /api/job/pause|resume|cancel?id=
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            return self.send_json(*control_job(q.get("id", ""), u.path.rsplit("/", 1)[1]))
        if u.path == "/api/meter":  # ?id=&label=9/8 : new bars + re-strikes + cover, no re-transcription
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if pipeline is None:
                return self.send_json(501, {"error": f"High-quality models not installed ({HQ_ERROR})"})
            label = q.get("label", "")
            return self.send_json(*edit_result(q.get("id", ""), lambda r: pipeline.apply_meter(r, label)))
        if u.path == "/api/lyrics":  # ?id=[&lang=] text body: align pasted lyrics to that job's vocals
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if pipeline is None:
                return self.send_json(501, {"error": f"High-quality models not installed ({HQ_ERROR})"})
            length = int(self.headers.get("Content-Length") or 0)
            text = self.rfile.read(length).decode("utf-8", errors="replace") if length else ""
            if not text.strip():
                return self.send_json(400, {"error": "paste the lyrics as the request body"})
            return self.send_json(*lyrics_job(q.get("id", ""), text, q.get("lang") or None))
        if u.path != "/api/transcribe":
            return self.send_json(404, {"error": "not found"})
        if pipeline is None:
            return self.send_json(501, {"error": f"High-quality models not installed ({HQ_ERROR})"})
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        mode = q.get("mode", "piano")
        if mode not in ("piano", "song", "guitar", "listen"):
            return self.send_json(400, {"error": "mode must be piano, song, guitar or listen"})
        try:
            start = max(0.0, float(q.get("start") or 0))
            end = float(q["end"]) if q.get("end") else None
        except ValueError:
            return self.send_json(400, {"error": "start/end must be numbers"})
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return self.send_json(400, {"error": "no file uploaded"})
        job_id = uuid.uuid4().hex[:12]
        work = JOBS_DIR / job_id
        work.mkdir(parents=True)
        ext = Path(q.get("name", "input.mp4")).suffix.lower()
        ext = ext if ext.isascii() and 1 < len(ext) <= 6 and ext[1:].isalnum() else ".bin"
        src = work / f"input{ext}"
        with open(src, "wb") as f:
            left = length
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        JOBS[job_id] = {"id": job_id, "name": q.get("name") or "video", "mode": mode, "range": [start, end],
                        "state": "queued", "stage": "Queued", "pct": 0, "done": False, "created": time.time()}
        CONTROLS[job_id] = pipeline.Control()
        params = {"mode": mode, "start": start, "end": end, "isolate": q.get("isolate", "1") == "1",
                  "lyrics": q.get("lyrics", "1") == "1"}
        threading.Thread(target=run_job, args=(job_id, src, params), daemon=True).start()
        self.send_json(202, {"job": job_id})

    # ------------------------------------------------------------------ GET
    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path in ("/", "/index.html"):
            self.send_response(302)
            self.send_header("Location", "/piano-coach.html")
            self.end_headers()
            return
        if u.path == "/api/status":
            return self.send_json(200, {"hq": pipeline is not None, "error": HQ_ERROR})
        if u.path == "/api/jobs":  # newest first, without the (large) results
            jobs = sorted(JOBS.values(), key=lambda j: -j["created"])
            return self.send_json(200, {"jobs": [{k: j.get(k) for k in PUBLIC} for j in jobs]})
        if u.path == "/api/job":
            job = JOBS.get(q.get("id", ""))
            return self.send_json(200, job) if job else self.send_json(404, {"error": "unknown job"})
        if u.path == "/api/export":  # stems + README only; POST adds the MIDI
            return self.send_export(q, b"")
        if u.path == "/api/glow":
            code, payload = build_glow_png(q.get("id", ""), q.get("layer", "rest"))
            if code != 200:
                return self.send_json(code, {"error": payload})
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if u.path == "/api/fetch":
            return self.fetch_youtube(q.get("url", "").strip())
        for prefix in ("/lines-full/", "/jobs/lines-full/"):
            if u.path.startswith(prefix) and LINES_FULL_DIR is not None:
                rel = u.path[len(prefix):]
                target = (LINES_FULL_DIR / rel).resolve()
                if not target.is_file() or LINES_FULL_DIR.resolve() not in target.parents:
                    return self.send_error(404, "Not found")
                orig = self.translate_path
                self.translate_path = lambda _p, _t=str(target): _t
                try:
                    return super().do_GET()
                finally:
                    self.translate_path = orig
        return super().do_GET()

    def fetch_youtube(self, url):
        if not url.startswith(("https://", "http://")):
            return self.send_json(400, {"error": "Please paste a full http(s) link"})
        venv_bin = ROOT / ".venv" / "bin"
        # prefer the project's yt-dlp; .venv/bin also holds Deno, which yt-dlp needs for YouTube
        ytdlp = str(venv_bin / "yt-dlp") if (venv_bin / "yt-dlp").exists() else shutil.which("yt-dlp")
        cmd = [ytdlp] if ytdlp else [sys.executable, "-m", "yt_dlp"]
        env = {**os.environ, "PATH": f"{venv_bin}{os.pathsep}{os.environ.get('PATH', '')}"}
        DOWNLOADS.mkdir(exist_ok=True)
        try:
            out = subprocess.run(env=env, args=
                cmd + [
                    "--no-playlist", "--restrict-filenames",
                    # a single mp4 file that already has audio+video: no merging needed
                    "-f", "18/best[ext=mp4][acodec!=none][vcodec!=none]/bestaudio[ext=m4a]/best",
                    "-o", str(DOWNLOADS / "%(id)s.%(ext)s"),
                    "--print", "after_move:%(title)s\t%(filepath)s",
                    "--", url,
                ],
                capture_output=True, text=True, timeout=600,
            )
        except FileNotFoundError:
            return self.send_json(501, {"error": "yt-dlp is not installed. Run: .venv/bin/pip install yt-dlp"})
        except subprocess.TimeoutExpired:
            return self.send_json(504, {"error": "Download timed out"})
        if out.returncode != 0:
            err = (out.stderr or out.stdout).strip().splitlines()
            msg = err[-1] if err else "download failed"
            if "No module named yt_dlp" in msg:
                msg = "yt-dlp is not installed. Run: uv pip install --python .venv/bin/python yt-dlp"
            return self.send_json(502, {"error": msg})
        title, path = out.stdout.strip().splitlines()[-1].split("\t", 1)
        rel = Path(path).resolve().relative_to(ROOT).as_posix()
        self.send_json(200, {"title": title, "file": "/" + rel})


if __name__ == "__main__":
    load_saved_jobs()
    LINES_FULL_DIR = load_lines_full_jobs()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"PlayThat running at http://localhost:{PORT}  (Ctrl+C to stop)", flush=True)
    if LINES_FULL_DIR:
        print(f"Loaded Five Layers library from {LINES_FULL_DIR}", flush=True)
    print("High-quality transcription:", "ready" if pipeline else f"unavailable ({HQ_ERROR})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
