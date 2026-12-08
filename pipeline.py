"""High-quality transcription pipeline for Piano Coach — the best models that run on this Mac.

Modes
-----
piano   Real piano cover / solo piano  -> Transkun (piano-specialist transcription model)
song    Full song with vocals / band   -> Demucs 6-stem separation (for listening + bass/chord cues)
                                          MuScriptor-large (multi-instrument transcription) for the
                                          vocal melody, bass line, piano and guitar parts;
                                          arranged for two hands
guitar  Guitar video                   -> (optional) Demucs guitar isolation,
                                          MuScriptor restricted to guitars

Beats come from Beat This! and chords from chroma + bass-root voting on that beat grid.
If MuScriptor isn't available (its weights need a Hugging Face login), the song and guitar
modes fall back to Basic Pitch on the separated stems.
All times are absolute seconds in the original video.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import warnings
from pathlib import Path

import numpy as np

import facts

warnings.filterwarnings("ignore")
VENV_BIN = Path(sys.executable).parent
FFMPEG = str(VENV_BIN / "ffmpeg")
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


class Cancelled(Exception):
    """The user cancelled the transcription."""


class Control:
    """Pause / resume / cancel for one running job (driven from serve.py's buttons).

    Python steps stop at the next checkpoint (MuScriptor checks after every chunk of audio);
    helper programs (ffmpeg, Demucs, Transkun) are frozen with SIGSTOP or killed right away."""

    def __init__(self):
        self.cancelled = False
        self.running = threading.Event()
        self.running.set()
        self.proc: subprocess.Popen | None = None

    @property
    def paused(self) -> bool:
        return not self.running.is_set()

    def _signal(self, sig):
        p = self.proc
        if p and p.poll() is None:
            try:
                os.kill(p.pid, sig)
            except ProcessLookupError:
                pass

    def pause(self):
        self.running.clear()
        self._signal(signal.SIGSTOP)

    def resume(self):
        self._signal(signal.SIGCONT)
        self.running.set()

    def cancel(self):
        self.cancelled = True
        self._signal(signal.SIGCONT)
        self._signal(signal.SIGKILL)
        self.running.set()

    def checkpoint(self):
        self.running.wait()
        if self.cancelled:
            raise Cancelled()


_CTL = threading.local()


def _ctl() -> Control:
    c = getattr(_CTL, "c", None)
    if c is None:
        c = _CTL.c = Control()
    return c


def _run(cmd: list[str]):
    """subprocess.run(check=True, capture_output=True) that pause/cancel can reach."""
    ctl = _ctl()
    ctl.checkpoint()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ctl.proc = p
    if ctl.paused:  # paused in the gap before the program started
        ctl._signal(signal.SIGSTOP)
    try:
        out, err = p.communicate()
    finally:
        ctl.proc = None
    ctl.checkpoint()
    if p.returncode:
        raise subprocess.CalledProcessError(p.returncode, cmd, out, err)


def _device() -> str:
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


# --------------------------------------------------------------------------- audio
def extract_audio(src: Path, dst: Path, start: float, end: float | None) -> float:
    """Any video/audio -> 44.1 kHz stereo wav of [start, end]. Returns duration."""
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-ss", f"{start:.3f}"]
    if end:
        cmd += ["-t", f"{end - start:.3f}"]  # a duration, so it's unambiguous after a fast seek
    cmd += ["-i", str(src), "-vn", "-ac", "2", "-ar", "44100", str(dst)]
    _run(cmd)
    import soundfile as sf
    return sf.info(str(dst)).duration


def separate(mix: Path, out: Path) -> dict[str, Path]:
    """Demucs htdemucs_6s -> vocals, drums, bass, guitar, piano, other."""
    _run([sys.executable, "-m", "demucs", "-n", "htdemucs_6s", "-d", _device(), "-o", str(out), str(mix)])
    d = out / "htdemucs_6s" / mix.stem
    return {p.stem: p for p in d.glob("*.wav")}


def rms(path: Path) -> float:
    import soundfile as sf
    y, _ = sf.read(str(path), always_2d=True)
    return float(np.sqrt(np.mean(y ** 2)) + 1e-12)


def mix_files(paths: list[Path], dst: Path) -> Path:
    import soundfile as sf
    ys, sr = [], 44100
    for p in paths:
        y, sr = sf.read(str(p), always_2d=True)
        ys.append(y)
    n = min(len(y) for y in ys)
    sf.write(str(dst), sum(y[:n] for y in ys), sr)
    return dst


# --------------------------------------------------------------------------- transcribers
def transkun(wav: Path, mid: Path) -> list[dict]:
    exe = str(VENV_BIN / "transkun")
    try:
        _run([exe, str(wav), str(mid), "--device", _device()])
    except subprocess.CalledProcessError:  # some ops may be unsupported on MPS -> fall back to CPU
        _run([exe, str(wav), str(mid)])
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(str(mid))
    return [{"t": n.start, "d": n.end - n.start, "p": n.pitch, "a": n.velocity / 127}
            for inst in pm.instruments for n in inst.notes]


_BP_MODEL = None


def basic_pitch(wav: Path, onset=0.5, frame=0.3, min_len_ms=80, fmin=None, fmax=None) -> list[dict]:
    global _BP_MODEL
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model, predict
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):  # basic-pitch prints debug info per chunk
        if _BP_MODEL is None:
            _BP_MODEL = Model(ICASSP_2022_MODEL_PATH)
        _, _, events = predict(str(wav), _BP_MODEL, onset_threshold=onset, frame_threshold=frame,
                               minimum_note_length=min_len_ms, minimum_frequency=fmin,
                               maximum_frequency=fmax, melodia_trick=True)
    return [{"t": float(s), "d": float(e - s), "p": int(p), "a": float(a)} for s, e, p, a, *_ in events]


# --------------------------------------------------------------------------- MuScriptor
_MODELS_DIR = Path(__file__).resolve().parent / "models"


def _pick_size() -> str:
    """MUSCRIPTOR_SIZE if set, else the biggest locally converted model, else large (needs HF login)."""
    if os.environ.get("MUSCRIPTOR_SIZE"):
        return os.environ["MUSCRIPTOR_SIZE"]
    for size in ("large", "medium", "small"):
        if (_MODELS_DIR / f"muscriptor-{size}" / "model.safetensors").exists():
            return size
    return "large"


MUS_SIZE = _pick_size()  # small | medium | large
_MUS = None
_MUS_ERROR: str | None = None
GUITARS = ["acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar"]
BASSES = ("electric_bass", "acoustic_bass", "contrabass")
PIANOS = ("acoustic_piano", "electric_piano")


def load_muscriptor():
    """Load MuScriptor once (fp16 on Apple GPU). Returns None + remembers why if it can't."""
    global _MUS, _MUS_ERROR
    if _MUS is None and _MUS_ERROR is None:
        try:
            from muscriptor import TranscriptionModel
            # local weights converted from the GGUF release (convert_gguf.py) need no login;
            # the "muscriptor-<size>" folder name tells the loader which architecture it is
            local = Path(__file__).resolve().parent / "models" / f"muscriptor-{MUS_SIZE}" / "model.safetensors"
            _MUS = TranscriptionModel.load_model(str(local) if local.exists() else MUS_SIZE)
        except Exception as e:  # most likely: not logged in to Hugging Face / license not accepted
            msg = str(e).splitlines()[0] if str(e) else type(e).__name__
            gated = any(w in msg.lower() for w in ("gated", "401", "403", "access", "token", "login"))
            _MUS_ERROR = ("MuScriptor weights need a Hugging Face login (see README)" if gated else msg)
    return _MUS


def muscriptor_status() -> str:
    from huggingface_hub import get_token
    if _MUS is not None:
        return f"MuScriptor-{MUS_SIZE} loaded"
    if _MUS_ERROR:
        return _MUS_ERROR
    local = Path(__file__).resolve().parent / "models" / f"muscriptor-{MUS_SIZE}" / "model.safetensors"
    if local.exists() or get_token():
        return f"MuScriptor-{MUS_SIZE} ready to load"
    return "MuScriptor weights missing (run convert_gguf.py, or log in to Hugging Face)"


def muscriptor(wav: Path, instruments: list[str] | None = None, progress=None) -> dict[str, list[dict]] | None:
    """Multi-instrument transcription -> {instrument group name: notes}. None if unavailable."""
    model = load_muscriptor()
    if model is None:
        return None
    import soundfile as sf
    from muscriptor.events import NoteEndEvent, ProgressEvent
    # The model misses notes that begin on the very first sample (a clip cut right on a note),
    # so feed it half a second of silence first and take that back off the times.
    PAD = 0.5
    y, sr = sf.read(str(wav), always_2d=True)
    padded = wav.with_name(wav.stem + "_padded.wav")
    sf.write(str(padded), np.vstack([np.zeros((int(PAD * sr), y.shape[1])), y]), sr)
    by: dict[str, list[dict]] = {}
    ctl = _ctl()
    for ev in model.transcribe(str(padded), instruments=instruments):
        ctl.checkpoint()  # pause / cancel between chunks
        if isinstance(ev, NoteEndEvent):
            s = ev.start_event
            t = float(s.start_time) - PAD
            if s.instrument != "drums" and t > -0.05:
                by.setdefault(s.instrument, []).append(
                    {"t": max(0.0, t), "d": max(0.03, float(ev.end_time - s.start_time)), "p": int(s.pitch), "a": 0.8})
        elif isinstance(ev, ProgressEvent) and progress and ev.total:
            progress(ev.completed / ev.total)
    return by


def instrument_layers(parts: dict[str, list[dict]], min_notes: int = 8) -> dict[str, dict]:
    """Every MuScriptor group with >= min_notes notes as its own layer (times as given).
    Drums have no pitches to practise, and the voice group is already the melody layer."""
    return {k: {"label": f"{k.replace('_', ' ').capitalize()} (original part)", "instrument": k,
                "notes": sorted(notes, key=lambda n: n["t"])}
            for k, notes in parts.items() if k not in ("drums", "voice") and len(notes) >= min_notes}


_BEATS = None


def coverage(notes: list[dict], stem: Path, win: float = 2.0) -> float:
    """Share of the stretches where the stem is clearly playing that have at least one note."""
    import soundfile as sf
    y, sr = sf.read(str(stem), always_2d=True)
    y = y.mean(axis=1)
    n = int(win * sr)
    level = np.array([np.sqrt(np.mean(y[i:i + n] ** 2)) for i in range(0, len(y) - n // 2, n)])
    if not len(level) or level.max() <= 0:
        return 1.0
    active = level > 0.25 * np.percentile(level, 90)
    covered = np.zeros(len(level), bool)
    for x in notes:
        covered[int(x["t"] // win): int((x["t"] + x["d"]) // win) + 1] = True
    return float((active & covered[:len(active)]).sum() / max(1, active.sum()))


def beat_times(wav: Path) -> tuple[np.ndarray, np.ndarray]:
    """(beats, downbeats). Beat This! (state-of-the-art open beat tracker) on Apple GPU;
    librosa as a fallback, which takes every 4th beat as a downbeat."""
    global _BEATS
    try:
        if _BEATS is None:
            from beat_this.inference import File2Beats
            _BEATS = File2Beats(checkpoint_path="final0", device=_device(), dbn=False)
        beats, downbeats = _BEATS(str(wav))
        return np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float)
    except Exception:
        import librosa
        y, sr = librosa.load(str(wav), sr=22050, mono=True)
        _, b = librosa.beat.beat_track(y=y, sr=sr, hop_length=512, units="time")
        b = np.asarray(b, dtype=float)
        return b, b[::4]


OVERTONES = (12, 19, 24, 28, 31)  # octave, octave+5th, 2 octaves, 2 oct+3rd, 2 oct+5th


def cleanup_poly(notes: list[dict]) -> list[dict]:
    """Remove the typical artefacts of polyphonic transcription of plucked/strummed instruments."""
    notes = sorted((dict(n) for n in notes), key=lambda n: n["t"])
    # 1) strum double-triggers: same pitch re-detected within 150 ms -> one note
    out: list[dict] = []
    for n in notes:
        dup = next((m for m in reversed(out[-16:]) if m["p"] == n["p"] and n["t"] - m["t"] < 0.15), None)
        if dup:
            dup["d"] = max(dup["t"] + dup["d"], n["t"] + n["d"]) - dup["t"]
            dup["a"] = max(dup["a"], n["a"])
        else:
            out.append(n)
    # 2) quiet notes sitting on an overtone of a louder note that is sounding at that moment
    def sounding(m, t):
        return m["t"] - 0.06 <= t <= m["t"] + m["d"]
    # (Merging "restarted" ringing notes was tried and removed: it can't tell them apart from
    #  genuine re-plucks of the same note, and losing real notes is worse for practice.)
    return [n for n in out if not any(
        m is not n and (n["p"] - m["p"]) in OVERTONES and n["a"] < 0.7 * m["a"] and sounding(m, n["t"])
        for m in out)]


def snap_chords(chords: list[dict], notes: list[dict], window=0.6) -> list[dict]:
    """Move each chord change to the nearest actual note attack (beat grids can be off without drums)."""
    if not notes or not chords:
        return chords
    onsets = np.array(sorted({round(n["t"], 2) for n in notes}))
    starts = []
    for c in chords:
        i = np.argmin(np.abs(onsets - c["t"]))
        starts.append(float(onsets[i]) if abs(onsets[i] - c["t"]) <= window else c["t"])
    end = chords[-1]["t"] + chords[-1]["d"]
    out = []
    for i, c in enumerate(chords):
        nxt = starts[i + 1] if i + 1 < len(chords) else end
        if nxt - starts[i] > 0.05:
            out.append({**c, "t": starts[i], "d": nxt - starts[i]})
    return out


def mono_line(notes: list[dict], min_dur=0.09) -> list[dict]:
    """Reduce to one note at a time (keep the louder note on overlaps), drop blips."""
    out: list[dict] = []
    for n in sorted((n for n in notes if n["d"] >= min_dur), key=lambda n: n["t"]):
        if out and n["t"] < out[-1]["t"] + out[-1]["d"] - 0.03:
            prev = out[-1]
            if n["a"] <= prev["a"]:
                continue
            prev["d"] = n["t"] - prev["t"]
            if prev["d"] < min_dur:
                out.pop()
        # merge a repeated pitch that was split by a tiny gap (common with vocals)
        if out and out[-1]["p"] == n["p"] and n["t"] - (out[-1]["t"] + out[-1]["d"]) < 0.06:
            out[-1]["d"] = n["t"] + n["d"] - out[-1]["t"]
            continue
        out.append(dict(n))
    return out


def fit_range(notes: list[dict], target_median: int) -> list[dict]:
    """Shift a line by whole octaves so it sits in a comfortable register."""
    if not notes:
        return notes
    med = float(np.median([n["p"] for n in notes]))
    shift = 12 * round((target_median - med) / 12)
    return [{**n, "p": n["p"] + shift} for n in notes]


# --------------------------------------------------------------------------- chords
def chords_and_beats(harmonic: Path, rhythm: Path, bass: Path | None = None
                     ) -> tuple[list[dict], list[float], list[float], float]:
    """Beat-synchronous chord recognition.

    Chroma of the harmonic instruments is matched against major/minor templates, the lowest
    sounding pitch class (from the bass stem, or the low register of the harmonic audio) votes
    for the chord root, and a Viterbi pass keeps chords from flickering.
    """
    import librosa
    sr = 22050
    bt, downbeats = beat_times(rhythm)
    tempo = float(60 / np.median(np.diff(bt))) if len(bt) > 1 else 0.0
    if 0 < tempo < 75:  # half-time lock: split each beat so chords can change on every real beat
        bt = np.sort(np.concatenate([bt, (bt[:-1] + bt[1:]) / 2]))
        tempo *= 2
    beats = librosa.time_to_frames(bt, sr=sr, hop_length=512)
    y_h, _ = librosa.load(str(harmonic), sr=sr, mono=True)
    chroma = librosa.feature.chroma_cqt(y=y_h, sr=sr, hop_length=512, bins_per_octave=36)
    n_frames = chroma.shape[1]
    beats = np.array([b for b in beats if b < n_frames], dtype=int)
    if len(beats) < 4:  # no clear beat: use half-second slices
        beats = np.arange(0, n_frames, int(0.5 * sr / 512))
    bounds = librosa.util.fix_frames(beats, x_min=0, x_max=n_frames)
    sync = librosa.util.sync(chroma, bounds, aggregate=np.median)
    energy = librosa.util.sync(librosa.feature.rms(y=y_h, hop_length=512)[:, :n_frames], bounds, aggregate=np.mean)[0]
    # bass chroma: what pitch class is lowest/strongest down low?
    if bass is not None:
        y_b, _ = librosa.load(str(bass), sr=22050, mono=True)
    else:
        y_b = y_h
    if bass is not None:
        # isolated bass stem (one note at a time): its strongest low pitch class is the bass note,
        # and averaging over the beat shrugs off leaked kick-drum thumps
        bch = librosa.feature.chroma_cqt(y=y_b, sr=sr, hop_length=512, fmin=librosa.note_to_hz("C1"),
                                         n_octaves=3, bins_per_octave=36)[:, :n_frames]
        if bch.shape[1] < n_frames:
            bch = np.pad(bch, ((0, 0), (0, n_frames - bch.shape[1])))
        bsync = librosa.util.sync(bch, bounds, aggregate=np.median)
    else:
        # mixed guitar/piano audio: take the *lowest* clearly sounding note in each frame, not the
        # loudest (an upper string or an overtone is often louder, but the bass note names the chord)
        cq = np.abs(librosa.cqt(y_b, sr=sr, hop_length=512, fmin=librosa.note_to_hz("C1"),
                                n_bins=48, bins_per_octave=12))[:, :n_frames]  # C1..B4, 1 bin/semitone
        peak = cq.max(axis=0)
        loud_enough = peak > 0.05 * (np.percentile(peak, 95) + 1e-9)
        bch = np.zeros((12, cq.shape[1]))
        for f in np.nonzero(loud_enough)[0]:
            idx = np.nonzero(cq[:, f] >= 0.3 * peak[f])[0]
            if len(idx):
                bch[idx[0] % 12, f] = 1.0
        if bch.shape[1] < n_frames:
            bch = np.pad(bch, ((0, 0), (0, n_frames - bch.shape[1])))
        bsync = librosa.util.sync(bch, bounds, aggregate=np.mean)  # share of frames with that bass note
    bsync = bsync / (bsync.max(axis=0, keepdims=True) + 1e-9)

    labels, templ = [], []
    for r in range(12):
        for q, iv in (("", (0, 4, 7)), ("m", (0, 3, 7))):
            v = np.zeros(12)
            v[[(r + i) % 12 for i in iv]] = 1
            v[r] += 0.3  # root a bit heavier
            templ.append(v / np.linalg.norm(v))
            labels.append(NAMES[r] + q)
    templ = np.array(templ)
    norm = sync / (np.linalg.norm(sync, axis=0, keepdims=True) + 1e-9)
    score = templ @ norm  # (24, beats)
    roots = np.repeat(np.arange(12), 2)  # template i has root roots[i]
    score = score + 0.35 * bsync[roots]  # the bass note votes for the root
    silent = energy < 0.15 * (np.median(energy) + 1e-9)
    prob = np.exp(12 * score)
    prob /= prob.sum(axis=0, keepdims=True)
    n_state = np.vstack([prob, np.where(silent, 1.0, 1e-3)[None, :]])  # + "N" (no chord)
    n_state /= n_state.sum(axis=0, keepdims=True)
    path = librosa.sequence.viterbi(n_state, librosa.sequence.transition_loop(25, 0.85))
    labels.append("N")

    times = librosa.frames_to_time(bounds, sr=sr, hop_length=512)
    chords: list[dict] = []
    for i, s in enumerate(path):
        t0, t1 = float(times[i]), float(times[i + 1]) if i + 1 < len(times) else float(times[i]) + 0.5
        if chords and chords[-1]["name"] == labels[s]:
            chords[-1]["d"] = t1 - chords[-1]["t"]
        else:
            chords.append({"t": t0, "d": t1 - t0, "name": labels[s]})
    beat_list = librosa.frames_to_time(beats, sr=sr, hop_length=512).tolist()
    return [c for c in chords if c["name"] != "N"], beat_list, [float(d) for d in downbeats], tempo


def chord_tones(name: str) -> tuple[int, list[int]]:
    minor = name.endswith("m")
    root = NAMES.index(name[:-1] if minor else name)
    return root, [0, 3, 7] if minor else [0, 4, 7]


def chord_accompaniment(chords: list[dict], downbeats: list[float] | None = None) -> list[dict]:
    """Beginner-friendly left hand: a 3-note chord at each change, choosing the inversion
    closest to the previous chord (smooth voice-leading, like a teacher would show you).
    A chord that is held for longer is played again on every downbeat inside it."""
    out, prev = [], None
    downbeats = sorted(downbeats or [])
    for c in chords:
        root, iv = chord_tones(c["name"])
        options = []
        for base in range(43, 60):  # lowest note between G2 and B3
            if base % 12 in [(root + i) % 12 for i in iv]:
                pcs = sorted({(root + i) % 12 for i in iv}, key=lambda x: (x - base) % 12)
                voicing = [base + (pc - base) % 12 for pc in pcs]
                if voicing[-1] <= 64:
                    options.append(voicing)
        if prev is None:  # start in root position around C3
            voicing = min(options, key=lambda v: (v[0] % 12 != root, abs(v[0] - 50)))
        else:
            voicing = min(options, key=lambda v: sum(abs(a - b) for a, b in zip(v, prev)))
        prev = voicing
        end = c["t"] + c["d"]
        inside = [b for b in downbeats if c["t"] + 0.3 < b < end - 0.3]
        if inside or downbeats:
            hits = [c["t"]] + inside
        else:  # no bar grid at all: one strike every ~2.5 s
            hits = [float(x) for x in np.arange(c["t"], end - 0.3, 2.5)] or [c["t"]]
        for i, t in enumerate(hits):
            t1 = hits[i + 1] if i + 1 < len(hits) else end
            out += [{"t": round(float(t), 3), "d": round(float(min(t1 - t, 4.0)), 3), "p": p, "a": 0.55, "h": "l"}
                    for p in voicing]
    return out


# --------------------------------------------------------------------------- main entry
def run(src: Path, work: Path, mode: str, start: float = 0.0, end: float | None = None,
        isolate: bool = True, progress=lambda stage, pct: None, control: Control | None = None) -> dict:
    _CTL.c = control or Control()
    work.mkdir(parents=True, exist_ok=True)
    progress("Extracting audio from the video", 0.03)
    mix = work / "mix.wav"
    extract_audio(src, mix, start, end)
    shift = lambda notes: [{**n, "t": round(n["t"] + start, 4), "d": round(n["d"], 4)} for n in notes]
    result: dict = {"version": 2, "mode": mode, "layers": {}, "stems": {}}
    rel = lambda p: "/" + p.resolve().relative_to(Path(__file__).resolve().parent).as_posix()

    if mode == "piano":
        progress("Transcribing piano with Transkun", 0.15)
        notes = transkun(mix, work / "piano.mid")
        result["layers"]["piano"] = {"label": "Piano (note-for-note)", "notes": shift(notes)}
        result["engine"] = "Transkun"
        harm = rhythm = mix

    elif mode == "song":
        progress("Separating vocals, bass, piano, guitar, drums (Demucs)", 0.1)
        stems = separate(mix, work / "sep")
        result["stems"] = {k: rel(v) for k, v in stems.items()}
        harm = mix_files([stems[s] for s in ("piano", "guitar", "other") if s in stems], work / "harmonic.wav")
        rhythm = mix
        result["_bass_stem"] = stems["bass"]
        stage = f"Transcribing every instrument with MuScriptor-{MUS_SIZE}"
        progress(stage + " (the first run downloads the model)", 0.2)
        parts = muscriptor(mix, progress=lambda f: progress(stage, 0.2 + 0.35 * f))
        melody = bass = None
        if parts is not None:
            result["engine"] = f"MuScriptor-{MUS_SIZE} + Demucs"
            voice = parts.get("voice", [])
            # where the band covered the singer (or the bass) in the full mix, the model misses whole
            # verses: then listen to the isolated stem, which Demucs already made
            if rms(stems["vocals"]) > 0.1 * rms(mix) and coverage(voice, stems["vocals"]) < 0.7:
                st = "Transcribing the isolated vocals (the full mix hid some of the singing)"
                again = (muscriptor(stems["vocals"], ["voice"], lambda f: progress(st, 0.55 + 0.07 * f)) or {})
                if len(again.get("voice", [])) > len(voice):
                    voice = again["voice"]
            bass_notes = [n for k in BASSES for n in parts.get(k, [])]
            if rms(stems["bass"]) > 0.1 * rms(mix) and coverage(bass_notes, stems["bass"]) < 0.7:
                st = "Transcribing the isolated bass (the full mix hid some of it)"
                again = muscriptor(stems["bass"], list(BASSES), lambda f: progress(st, 0.62 + 0.06 * f)) or {}
                again_notes = [n for k in BASSES for n in again.get(k, [])]
                if len(again_notes) > len(bass_notes):
                    bass_notes = again_notes
            if voice:
                melody = fit_range(mono_line(voice), 70)
            if bass_notes:
                bass = fit_range(mono_line(bass_notes, 0.08), 40)
            for k, layer in instrument_layers(parts).items():
                result["layers"][k] = {**layer, "notes": shift(layer["notes"])}
        else:
            result["engine"] = f"Basic Pitch + Demucs ({muscriptor_status()})"
            if rms(stems["piano"]) > 0.25 * rms(mix):  # the song has a real piano part: transcribe it too
                progress("The song has piano in it, so transcribing that part too (Transkun)", 0.68)
                result["layers"]["piano"] = {"label": "Original piano part", "notes": shift(transkun(stems["piano"], work / "piano.mid"))}
        if melody is None:
            progress("Transcribing the vocal melody (Basic Pitch)", 0.7)
            melody = fit_range(mono_line(basic_pitch(stems["vocals"], onset=0.45, frame=0.35, min_len_ms=90,
                                                     fmin=80, fmax=1100)), 70)
        if bass is None:
            progress("Transcribing the bass line (Basic Pitch)", 0.75)
            bass = fit_range(mono_line(basic_pitch(stems["bass"], onset=0.5, frame=0.3, min_len_ms=100,
                                                   fmin=30, fmax=400)), 40)
        result["layers"]["melody"] = {"label": "Vocal melody", "notes": shift([{**n, "h": "r"} for n in melody])}
        result["layers"]["bass"] = {"label": "Bass line", "notes": shift([{**n, "h": "l"} for n in bass])}
        result["_melody"] = melody

    elif mode == "guitar":
        src_wav = mix
        if isolate:
            progress("Isolating the guitar (Demucs)", 0.1)
            stems = separate(mix, work / "sep")
            result["stems"] = {k: rel(v) for k, v in stems.items()}
            if rms(stems["guitar"]) > 0.1 * rms(mix):
                src_wav = stems["guitar"]
        stage = f"Transcribing guitar with MuScriptor-{MUS_SIZE}"
        progress(stage + " (the first run downloads the model)", 0.3)
        parts = muscriptor(src_wav, GUITARS, progress=lambda f: progress(stage, 0.3 + 0.45 * f))
        notes = [n for k in GUITARS for n in (parts or {}).get(k, [])]
        if notes:
            result["engine"] = f"MuScriptor-{MUS_SIZE}"
        else:
            result["engine"] = f"Basic Pitch ({muscriptor_status() if parts is None else 'MuScriptor heard no guitar'})"
            progress("Transcribing guitar notes (Basic Pitch)", 0.6)
            notes = cleanup_poly(basic_pitch(src_wav, onset=0.5, frame=0.3, min_len_ms=70, fmin=75, fmax=1400))
        result["layers"]["guitar"] = {"label": "Guitar notes (on piano)", "notes": shift(notes)}
        harm = src_wav
        rhythm = mix

    else:
        raise ValueError(f"unknown mode {mode}")

    progress("Recognising chords and beats", 0.8)
    chords, beats, downbeats, tempo = chords_and_beats(harm, rhythm, result.pop("_bass_stem", None))
    # align chord changes with real note attacks (bass line in songs, all notes otherwise)
    ref = result["layers"].get("bass") or next(iter(result["layers"].values()), None)
    if ref:
        chords = snap_chords(chords, [{**n, "t": n["t"] - start} for n in ref["notes"]])
    chords_abs = [{**c, "t": round(c["t"] + start, 3), "d": round(c["d"], 3)} for c in chords]
    result["chords"] = chords_abs
    result["beats"] = [round(b + start, 3) for b in beats]
    result["tempo"] = round(tempo, 1)
    result["downbeats"] = [round(b + start, 3) for b in downbeats]
    bpb = facts.meter_from(beats, downbeats)
    counts = facts.beats_per_bar(beats, downbeats)
    result["meter"] = {"beats_per_bar": bpb, "compound": False, "label": f"{bpb}/4",
                       "conf": round(sum(c == bpb for c in counts) / len(counts), 2) if counts else 0.0}
    all_notes = [n for layer in result["layers"].values() for n in layer["notes"]]
    result["key"], result["key_confidence"] = facts.estimate_key(all_notes, chords_abs)

    accomp = chord_accompaniment(chords_abs, result["downbeats"])
    result["layers"]["chords"] = {"label": "Chords only (LH, 3-note chords)", "notes": accomp}
    if mode == "song":
        result["layers"]["arrangement"] = {
            "label": "Piano arrangement: melody (RH) + chords (LH)",
            "notes": result["layers"]["melody"]["notes"] + accomp}
        result.pop("_melody", None)
        result["default"] = "arrangement"
    elif mode == "guitar":
        result["default"] = "guitar"
    else:
        result["default"] = "piano"
    progress("Done", 1.0)
    return result


if __name__ == "__main__":  # quick CLI:  .venv/bin/python pipeline.py song input.mp4 [start] [end]
    import json
    m, f = sys.argv[1], Path(sys.argv[2])
    s = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    e = float(sys.argv[4]) if len(sys.argv) > 4 else None
    r = run(f, Path("jobs/cli"), m, s, e, progress=lambda st, p: print(f"[{p:4.0%}] {st}", file=sys.stderr))
    print(json.dumps({k: (v if k != "layers" else {n: len(l["notes"]) for n, l in v.items()}) for k, v in r.items()
                      if k not in ("beats",)}, indent=1)[:3000])
