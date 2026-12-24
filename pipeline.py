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

Beats and downbeats come from Beat This!; chords from chords.py (BTC + power/slash rules) on that grid.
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
import time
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

    Python steps stop at the next checkpoint (MuScriptor checks at every generated token);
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
    with _checked_generation(model, ctl):
        events = list(_collect(model.transcribe(str(padded), instruments=instruments), ctl, progress,
                               NoteEndEvent, ProgressEvent))
    for ev in events:
        s = ev.start_event
        t = float(s.start_time) - PAD
        if s.instrument != "drums" and t > -0.05:
            by.setdefault(s.instrument, []).append(
                {"t": max(0.0, t), "d": max(0.03, float(ev.end_time - s.start_time)), "p": int(s.pitch), "a": 0.8})
    return by


def _collect(stream, ctl: "Control", progress, NoteEndEvent, ProgressEvent):
    """Note-end events of a MuScriptor stream; pause / cancel are checked at every event."""
    for ev in stream:
        ctl.checkpoint()
        if isinstance(ev, NoteEndEvent):
            yield ev
        elif isinstance(ev, ProgressEvent) and progress and ev.total:
            progress(ev.completed / ev.total)


# MuScriptor has no public step callback, stopping criterion or token-cap argument:
# transcribe() hard-codes max_gen_len=2000 per 5 s chunk and only yields an event when a
# note starts or ends, so a chunk that decodes thousands of non-note tokens never reaches
# the event-loop checkpoint. The one seam is the language model's own generate(), a
# generator that yields one token per step; _checked_generation wraps it on the instance
# (restored afterwards) to (1) check pause/cancel on every token, (2) cap tokens per chunk,
# and (3) stop a chunk that runs past a wall-clock budget. Ending generate() early is what
# MuScriptor does itself when a chunk never emits EOS (it warns and moves on to the next
# chunk, keeping the notes found so far).
MUS_CHUNK_TOKENS = int(os.environ.get("MUSCRIPTOR_CHUNK_TOKENS", "2000"))   # = MuScriptor's own cap
MUS_CHUNK_SECONDS = float(os.environ.get("MUSCRIPTOR_CHUNK_SECONDS", "120"))  # normal chunks take seconds


class _checked_generation:
    def __init__(self, model, ctl: "Control"):
        self.lm = getattr(model, "_model", None)
        self.ctl = ctl
        self.capped: list[int] = []  # per chunk that was cut short: tokens generated

    def __enter__(self):
        lm, ctl, capped = self.lm, self.ctl, self.capped
        if lm is None or not hasattr(lm, "generate"):
            return self
        orig = lm.generate

        def generate(*args, **kwargs):
            if "max_gen_len" in kwargs:
                kwargs["max_gen_len"] = min(int(kwargs["max_gen_len"]), MUS_CHUNK_TOKENS)
            t0, n = time.monotonic(), 0
            paused_for = 0.0
            for step in orig(*args, **kwargs):
                p0 = time.monotonic()
                ctl.checkpoint()  # blocks while paused, raises Cancelled
                paused_for += time.monotonic() - p0
                n += 1
                yield step
                if time.monotonic() - t0 - paused_for > MUS_CHUNK_SECONDS:
                    capped.append(n)
                    print(f"[pipeline] MuScriptor chunk stopped after {n} tokens "
                          f"({MUS_CHUNK_SECONDS:.0f} s budget)", file=sys.stderr)
                    return

        lm.generate = generate
        return self

    def __exit__(self, *exc):
        if self.lm is not None and "generate" in vars(self.lm):
            del self.lm.generate  # back to the class method
        return False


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


BEAT_FPS = 50  # Beat This! frame rate


def beat_times(wav: Path, with_activations: bool = False):
    """(beats, downbeats). Beat This! (state-of-the-art open beat tracker) on Apple GPU;
    librosa as a fallback, which takes every 4th beat as a downbeat.
    with_activations=True adds a third item: the (T x 2) madmom-style activations
    [beat-but-not-downbeat, downbeat] at BEAT_FPS, or None for the librosa fallback."""
    global _BEATS
    try:
        if _BEATS is None:
            from beat_this.inference import File2Beats
            _BEATS = File2Beats(checkpoint_path="final0", device=_device(), dbn=False)
        from beat_this.preprocessing import load_audio
        signal, sr = load_audio(str(wav))
        beat_logits, db_logits = _BEATS.spect2frames(_BEATS.signal2spect(signal, sr))
        beats, downbeats = _BEATS.frames2beats(beat_logits, db_logits)
        out = (np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float))
        if not with_activations:
            return out
        eps = 1e-5  # the same combination Beat This! feeds madmom's DBN
        b = beat_logits.float().sigmoid().cpu().numpy().astype(float) * (1 - eps) + eps / 2  # no float64 on MPS
        d = db_logits.float().sigmoid().cpu().numpy().astype(float) * (1 - eps) + eps / 2
        return (*out, np.stack([np.maximum(b - d, eps / 2), d], axis=1))
    except Exception:
        import librosa
        y, sr = librosa.load(str(wav), sr=22050, mono=True)
        _, b = librosa.beat.beat_track(y=y, sr=sr, hop_length=512, units="time")
        b = np.asarray(b, dtype=float)
        return (b, b[::4], None) if with_activations else (b, b[::4])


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


def mono_line(notes: list[dict], min_dur=0.09, merge=0.06, low=False) -> list[dict]:
    """Reduce to one note at a time: the louder note wins an overlap, the newer one when equally loud
    (MuScriptor gives every note the same loudness). Of notes struck together keep the highest, or the
    lowest with `low`. A pitch that returns within `merge` s is one note split in two (common with
    vocals); 0 keeps every pluck. Blips are dropped."""
    out: list[dict] = []
    for n in sorted((n for n in notes if n["d"] >= min_dur), key=lambda n: n["t"]):
        if out and n["t"] < out[-1]["t"] + out[-1]["d"] - 0.03:
            prev = out[-1]
            if n["a"] < prev["a"]:
                continue
            if n["t"] - prev["t"] < 0.05 and n["a"] == prev["a"]:
                if (n["p"] < prev["p"]) == low:
                    prev["p"], prev["d"] = n["p"], n["d"]
                continue
            prev["d"] = n["t"] - prev["t"]
            if prev["d"] < min_dur:
                out.pop()
        if out and out[-1]["p"] == n["p"] and n["t"] - (out[-1]["t"] + out[-1]["d"]) < merge and merge:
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
def steady_beats(rhythm: Path):
    """(beats, downbeats, fine) at a speed one would tap; fine = every beat the tracker heard, a chord may change on it."""
    bt, downbeats, act = beat_times(rhythm, with_activations=True)
    if act is not None and facts.needs_redecode(bt, downbeats):
        again = facts.redecode(act, BEAT_FPS)
        if again is not None and len(again[1]) >= 2:
            bt, downbeats, _ = again
    fine = bt
    bt, downbeats = facts.comfortable_speed(bt, downbeats)
    return bt, downbeats, fine if len(fine) > len(bt) else bt


def chords_and_beats(mix: Path, rhythm: Path, stems: dict[str, Path] | None = None, has_bass: bool = True) -> dict:
    """Beats + downbeats from Beat This!, then chords.recognise on that grid (BTC with
    power/slash-chord rules; a template + bass-root Viterbi fallback when BTC is unavailable).

    When the bars are not cleanly 3 or 4 beats long, madmom's DBN re-decodes the Beat This!
    activations with 3..9 beats per bar (facts.redecode). A song off concert pitch is retuned first. Returns
    {chords, beats, downbeats, tempo, fine: the quickest grid a chord may change on, tuning_cents,
    drum: the low voice is a tuned drum, not a bass}. `has_bass` = the bass stem is loud."""
    import tempfile
    import librosa
    import chords as chordrec
    import listen
    bt, downbeats, fine = steady_beats(rhythm)
    tempo = float(60 / np.median(np.diff(bt))) if len(bt) > 1 else 0.0
    if 0 < tempo < 75:
        fine = np.sort(np.concatenate([bt, (bt[:-1] + bt[1:]) / 2]))
    bars = [float(d) for d in downbeats]
    full = stems if stems and len(stems) == 6 else None
    parts = listen.song_map(mix, bars, full)
    cents = chordrec.tuning(chordrec.band(mix, {n: p for n, p in (stems or {}).items() if n != "vocals"}))
    drum = False
    if full:
        y = {k: librosa.load(str(stems[k]), sr=22050)[0] for k in ("bass", "guitar", "piano", "other")}
        drum = listen.drum_below(y["bass"], y["guitar"] + y["piano"] + y["other"], 22050, cents / 100, has_bass)
    with tempfile.TemporaryDirectory() as d:
        m, st, k = chordrec.in_tune(mix, stems or {}, cents, d) if abs(cents) > 15 else (mix, stems or {}, 1.0)
        grid, slow = (fine * k).tolist(), [b * k for b in bars]
        found = chordrec.recognise(m, st, grid, slow, parts, not drum)
    found = [{**c, "t": round(c["t"] / k, 3), "d": round(c["d"] / k, 3)} for c in found] if k != 1 else found
    return {"chords": found, "beats": [float(b) for b in bt], "downbeats": bars, "tempo": tempo,
            "fine": [float(b) for b in fine], "tuning_cents": round(cents), "drum": drum}


_QUALITY_TONES = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 10), "maj7": (0, 4, 11), "m7": (0, 3, 10),
                  "sus2": (0, 2, 7), "sus4": (0, 5, 7), "dim": (0, 3, 6), "aug": (0, 4, 8), "5": (0, 7)}
_ENHARMONIC = {"Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb", "Cb": "B", "Fb": "E", "E#": "F", "B#": "C"}


def chord_tones(name: str) -> tuple[int, list[int]]:
    """Root pitch class + the (at most 3) intervals a beginner's left hand plays.
    7th chords keep root, 3rd and 7th (the 5th is the note to leave out); a slash bass is ignored."""
    base = name.split("/")[0]
    r = 2 if len(base) > 1 and base[1] in "#b" else 1
    root_name = _ENHARMONIC.get(base[:r], base[:r])
    return NAMES.index(root_name), list(_QUALITY_TONES.get(base[r:], (0, 4, 7)))


def chord_accompaniment(chords: list[dict], downbeats: list[float] | None = None) -> list[dict]:
    """Beginner-friendly left hand: a 3-note chord at each change, choosing the inversion
    closest to the previous chord (smooth voice-leading, like a teacher would show you).
    A chord that is held for longer is played again on every downbeat inside it."""
    out, prev = [], None
    downbeats = sorted(downbeats or [])
    for c in chords:
        if c["name"] == "N":
            continue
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


# --------------------------------------------------------------------------- bars and meter
def onset_times(result: dict, drums: Path | None, mix: Path, start: float = 0.0) -> list[float]:
    """Clip-relative onsets for the compound-meter test: the drum stem when it is clearly
    playing, else the attacks of every transcribed note."""
    if drums is not None and Path(drums).exists() and rms(Path(drums)) > 0.05 * rms(mix):
        import librosa
        y, sr = librosa.load(str(drums), sr=22050, mono=True)
        return [float(t) for t in librosa.onset.onset_detect(y=y, sr=sr, units="time", backtrack=False)]
    return sorted({round(n["t"] - start, 3) for k, layer in result.get("layers", {}).items()
                   if k not in ("chords", "arrangement") for n in layer.get("notes", [])})


def rebuild_accompaniment(result: dict) -> dict:
    """(Re)build the left-hand chord layer, re-struck on every downbeat, and the song's
    melody + chords arrangement from result["chords"] / ["downbeats"] (absolute times)."""
    accomp = chord_accompaniment(result.get("chords", []), result.get("downbeats", []))
    result["layers"]["chords"] = {"label": "Chords only (LH, 3-note chords)", "notes": accomp}
    if result.get("mode") == "song" and "melody" in result["layers"]:
        result["layers"]["arrangement"] = {
            "label": "Piano arrangement: melody (RH) + chords (LH)",
            "notes": result["layers"]["melody"]["notes"] + accomp}
    return result


def _ffmpeg_on_path():
    """mlx-whisper decodes audio by running `ffmpeg` from PATH; ours lives in .venv/bin, which
    is not on PATH when serve.py re-launches itself with the venv's python."""
    path = os.environ.get("PATH", "")
    if str(VENV_BIN) not in path.split(os.pathsep):
        os.environ["PATH"] = f"{VENV_BIN}{os.pathsep}{path}"


def _free_gpu():
    import gc
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def add_lyrics(result: dict, vocals: Path, mix: Path | None, start: float = 0.0) -> dict:
    """words / lines (absolute times; non-Latin words get `roman`) from Whisper on the vocals
    stem. lyrics.py loads Whisper only for this call and frees it afterwards."""
    import lyrics as lyr
    _free_gpu()  # give Whisper the memory MuScriptor's buffers were holding
    _ffmpeg_on_path()
    got = lyr.transcribe_words(Path(vocals), start, mix=Path(mix) if mix else None)
    if got:
        result["words"], result["lines"] = got["words"], got["lines"]
        result["lyrics_language"] = got.get("language")
    return result


def align_lyrics(result: dict, vocals: Path, text: str, start: float = 0.0, lang: str | None = None) -> dict:
    """User-pasted lyrics (POST /api/lyrics) forced-aligned to the vocals stem; replaces words/lines."""
    import lyrics as lyr
    _free_gpu()
    got = lyr.align_words(Path(vocals), text, lang or result.get("lyrics_language"), start)
    result["words"], result["lines"] = got["words"], got["lines"]
    result["lyrics_language"] = got.get("language")
    return result


def add_style(result: dict, stems: dict[str, Path] | None, start: float = 0.0) -> dict:
    """sections[i].vocal (sung/rap/scream/none, from the vocals stem), style + style_scores,
    then rap/scream melody notes moved to layers.vocal_rhythm. Returns the updated result."""
    import style
    vocals = (stems or {}).get("vocals")
    secs = result.get("sections") or []
    if vocals is not None and Path(vocals).exists() and secs:
        kinds = style.vocal_types(Path(vocals), [{**x, "t": x["t"] - start} for x in secs])
        for x, kind in zip(secs, kinds):
            # gamakas slide too much to pass for held notes, but nobody raps over a tanpura
            x["vocal"] = "sung" if result.get("texture") == "drone" and kind != "none" else kind
    if result.get("texture") == "harmonic" and style.vocal_share(result, "rap", "scream") > 0.5:
        result["texture"] = "rhythm"
    guess = style.guess_style(result, stems)
    result["style"], result["style_scores"] = guess["style"], guess["scores"]
    return style.split_rap_melody(result)


def add_lines(result: dict, stems: dict[str, Path], drum: bool, start: float = 0.0) -> dict:
    """What every song has, whoever plays it, read from the sound itself: `phrases` [{t, d}] between
    the breaths of the tune; `vocal_line`, the singer's pitch as an
    unbroken curve (25 a second, midi, None = silent, whatever the way of singing); `lead_line` and layers.lead, the
    tune of the instruments where nobody sings; and layers.bass, the lowest voice, when no bass player was written down."""
    import librosa
    import listen
    y = {k: librosa.load(str(p), sr=22050, mono=True)[0] for k, p in stems.items() if k != "drums"}
    n = min(map(len, y.values()))
    y = {k: v[:n] for k, v in y.items()}
    tuned = result.get("tuning_cents", 0) / 100
    above = y["guitar"] + y["piano"] + y["other"]
    voice = listen.sung_line(y["vocals"], sum(y.values()), 22050)
    sung = voice["pitch"]
    # 100 a second -> 25, None where silent
    slim = lambda p: {"fps": 25, "t": start, "pitch": [round(float(np.nanmean(q)), 2) if np.isfinite(q).any() else None
                                                       for q in p[:len(p) // 4 * 4].reshape(-1, 4)]}
    result["vocal_line"] = slim(sung)
    shift = lambda notes: [{**x, "t": round(x["t"] + start, 3)} for x in notes]
    line, notes = listen.played_line(above, listen.nobody_sings(sung), 22050, tuned)
    n = len(line["pitch"])
    result["phrases"] = shift(listen.phrases(np.isfinite(sung[:n]) | np.isfinite(line["pitch"]),
                                             np.where(np.isfinite(sung[:n]), voice["loud"][:n], line["loud"])))
    if notes:
        result["lead_line"] = slim(line["pitch"])
        result["layers"]["lead"] = {"label": "Lead line where nobody sings", "notes": shift(notes)}
    if drum or not result["has_bass"] or not result["layers"].get("bass", {}).get("notes"):
        low = listen.as_notes(listen.lowest_line(above if drum else above + y["bass"], 22050), tuned, steady=drum)
        result["layers"]["bass"] = {"label": "Lowest voice (no bass player)", "drum": drum,
                                    "notes": shift([{**x, "h": "l"} for x in low])}
    return result


def hear_harmony(mix, start: float = 0.0):
    """listen.harmony_jumps of a recording that begins `start` seconds into the song, in the song's own time."""
    import librosa
    import listen
    chroma, fps, jumps = listen.harmony_jumps(librosa.load(str(mix), sr=22050, mono=True)[0], 22050)
    return np.pad(chroma, ((0, 0), (int(round(start * fps)), 0))), fps, jumps + start


def add_harmony(result: dict, sound=None) -> dict:
    """Home and everything counted from it: tonic_hz, a roman numeral and a `source` on every chord, chords the tune
    suggests where the instruments give none (`suggested_chords`, never mixed into `chords`), both together where a chord
    stands still (`combined_chords`), a slow voice to sing over (`flow`), degrees on the tune. `sound` = hear_harmony."""
    import chords as chordrec
    key, layers = result["key"], result["layers"]
    result["tonic_hz"] = facts.home_hz(key, result.get("tuning_cents", 0))
    result["chords"] = chordrec.sources(result["chords"])
    tune = [n for k in ("melody", "lead") for n in layers.get(k, {}).get("notes", [])]
    bars = result.get("downbeats") or []
    beats, starts = np.asarray(result.get("beats") or [-9.0], float), []
    for x in result.get("phrases", []):                          # a singer comes in around the beat, a chord on it
        near = float(beats[np.abs(beats - x["t"]).argmin()])
        starts.append(near if abs(near - x["t"]) < 0.35 else x["t"])
    result["suggested_chords"] = chordrec.suggested(tune, bars, key, result["chords"], starts, sound)
    for c in result["chords"] + result["suggested_chords"]:
        c["name"] = facts.spell_chord(c["name"], key)
        c["roman"] = facts.roman(c["name"], key)
        if "/" in c["name"]:
            c["bass"] = c["name"].split("/")[1]
    result["combined_chords"] = chordrec.combined(result["chords"], result["suggested_chords"], bars)
    end = max([x["t"] + x["d"] for x in tune + result["chords"]], default=0)
    result["flow"] = {"fps": 25, "t": 0.0, "home": 48 + facts.tonic_pc(key),
                      "pitch": np.round(chordrec.flowing(tune, result["combined_chords"], key, end), 2).tolist()}
    for n in tune:
        n["deg"] = facts.degree(n["p"], key)
    return result


def add_indian(result: dict, mix: Path, vocals: Path | None, start: float = 0.0) -> dict:
    """Indian mode (indian.analyse): tonic_hz, svaras, raga_suggestions, tala_candidates, with
    times made absolute. For Carnatic/Hindustani classical, the sama replaces the downbeats."""
    import indian
    got = indian.analyse(Path(mix), Path(vocals) if vocals else Path(mix), result.get("style", ""), result.get("tonic_hz"))
    for k in ("tonic_hz", "raga_suggestions", "tala_candidates"):
        if k in got:
            result[k] = got[k]
    if result.get("lyrics_language") in ("hi", "ur", "pa"):   # the same cycles by their northern names
        north = {"Adi": "Keherwa", "Rupaka": "Dadra", "Tisra Triputa": "Dadra"}
        for x in result.get("tala_candidates", []):
            x["name"] = north.get(x["name"], x["name"])
    result["svaras"] = [{**x, "t": round(x["t"] + start, 3)} for x in got.get("svaras", [])]
    if result.get("style") == "indian-classical" and got.get("downbeats"):
        result["downbeats"] = [round(float(t) + start, 3) for t in got["downbeats"]]
    return result


def apply_meter(result: dict, label: str) -> dict:
    """The user's meter override (POST /api/meter): new downbeats on the existing beat grid,
    bars, chord re-strikes and the cover, without re-transcribing. Section starts snap to the
    nearest new downbeat."""
    bpb, compound = facts.parse_meter_label(label)
    beats = result.get("beats") or []
    if not beats:
        raise ValueError("this result has no beat grid")
    result["downbeats"] = [round(t, 3) for t in facts.downbeats_for(beats, result.get("downbeats", []), bpb)]
    # keep the user's spelling (7/8 counts eighths, which meter_label would call 7/4)
    result["meter"] = {"beats_per_bar": bpb, "compound": compound, "label": label.strip(), "conf": 1.0}
    db = np.asarray(result["downbeats"])
    secs = result.get("sections") or []
    if secs and len(db):
        end = secs[-1]["t"] + secs[-1]["d"]
        starts = [secs[0]["t"]] + [float(db[np.argmin(np.abs(db - s["t"]))]) for s in secs[1:]]
        for i, s in enumerate(secs):
            s["t"] = round(starts[i], 3)
            s["d"] = round((starts[i + 1] if i + 1 < len(secs) else end) - starts[i], 3)
        result["sections"] = [s for s in secs if s["d"] > 0]
    return rebuild_accompaniment(result)


# --------------------------------------------------------------------------- main entry
def run(src: Path, work: Path, mode: str, start: float = 0.0, end: float | None = None,
        isolate: bool = True, progress=lambda stage, pct: None, control: Control | None = None,
        lyrics: bool = True) -> dict:
    _CTL.c = control or Control()
    work.mkdir(parents=True, exist_ok=True)
    progress("Extracting audio from the video", 0.03)
    mix = work / "mix.wav"
    extract_audio(src, mix, start, end)
    shift = lambda notes: [{**n, "t": round(n["t"] + start, 4), "d": round(n["d"], 4)} for n in notes]
    result: dict = {"version": 2, "mode": mode, "layers": {}, "stems": {}}
    rel = lambda p: "/" + p.resolve().relative_to(Path(__file__).resolve().parent).as_posix()

    if mode == "listen":   # module 1 of the ear: only the pulse and the song map
        import listen
        progress("Clapping along, then mapping the parts", 0.3)
        result.update(listen.listen(mix))
        for k in ("beats", "downbeats"):
            result[k] = [round(t + start, 3) for t in result[k]]
        result["sections"] = [{**x, "t": round(x["t"] + start, 3)} for x in result["sections"]]
        result["pulse"]["doubtful"] = [round(t + start, 2) for t in result["pulse"]["doubtful"]]
        result["audio"], result["start"] = rel(mix), start
        progress("Done", 1.0)
        return result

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
        harm = rhythm = mix  # chords.recognise reads the stems it needs itself
        result["_stems"] = stems
        stage = f"Transcribing every instrument with MuScriptor-{MUS_SIZE}"
        progress(stage + " (the first run downloads the model)", 0.2)
        parts = muscriptor(mix, progress=lambda f: progress(stage, 0.2 + 0.35 * f))
        import style
        progress("Hearing what kind of music it is", 0.55)
        result.update(style.hear_texture(stems, parts))
        melody, bass = None, None if result["has_bass"] else []           # [] = add_lines writes the lowest voice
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
            bass_notes = [n for k in BASSES for n in parts.get(k, [])] if result["has_bass"] else []
            if result["has_bass"] and coverage(bass_notes, stems["bass"]) < 0.7:
                st = "Transcribing the isolated bass (the full mix hid some of it)"
                again = muscriptor(stems["bass"], list(BASSES), lambda f: progress(st, 0.62 + 0.06 * f)) or {}
                again_notes = [n for k in BASSES for n in again.get(k, [])]
                if len(again_notes) > len(bass_notes):
                    bass_notes = again_notes
            if voice:
                melody = mono_line(voice)
            if bass_notes:
                bass = mono_line(bass_notes, 0.08, merge=0, low=True)
            for k, layer in instrument_layers(parts).items():
                result["layers"][k] = {**layer, "notes": shift(layer["notes"])}
        else:
            result["engine"] = f"Basic Pitch + Demucs ({muscriptor_status()})"
            if rms(stems["piano"]) > 0.25 * rms(mix):  # the song has a real piano part: transcribe it too
                progress("The song has piano in it, so transcribing that part too (Transkun)", 0.68)
                result["layers"]["piano"] = {"label": "Original piano part", "notes": shift(transkun(stems["piano"], work / "piano.mid"))}
        if melody is None:
            progress("Transcribing the vocal melody (Basic Pitch)", 0.7)
            melody = mono_line(basic_pitch(stems["vocals"], onset=0.45, frame=0.35, min_len_ms=90,
                                                     fmin=80, fmax=1100))
        if bass is None:
            progress("Transcribing the bass line (Basic Pitch)", 0.75)
            bass = fit_range(mono_line(basic_pitch(stems["bass"], onset=0.5, frame=0.3, min_len_ms=100,
                                                   fmin=30, fmax=400)), 40)
        placed = fit_range(melody, 70)                    # within reach of the right hand
        result["layers"]["melody"] = {"label": "Vocal melody", "notes": shift([{**n, "h": "r"} for n in placed]),
                                      "octave": (placed[0]["p"] - melody[0]["p"]) // 12 if melody else 0}
        if bass:
            result["layers"]["bass"] = {"label": "Bass line", "notes": shift([{**n, "h": "l"} for n in bass])}
        result["_melody"] = melody
        if lyrics:
            progress("Writing down the words (Whisper)", 0.78)
            add_lyrics(result, stems["vocals"], mix, start)

    elif mode == "guitar":
        src_wav = mix
        if isolate:
            progress("Isolating the guitar (Demucs)", 0.1)
            stems = separate(mix, work / "sep")
            result["stems"] = {k: rel(v) for k, v in stems.items()}
            result["_stems"] = {k: v for k, v in stems.items() if k in ("guitar", "bass")}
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
    stems_for_chords = result.pop("_stems", None)
    cb = chords_and_beats(harm, rhythm, stems_for_chords, result.get("has_bass", True))
    chords, beats, downbeats = cb["chords"], cb["beats"], cb["downbeats"]
    result["tuning_cents"] = cb["tuning_cents"]
    if cb["drum"]:
        result["layers"].pop("bass", None)
    # align chord changes with real note attacks (bass line in songs, all notes otherwise)
    ref = result["layers"].get("bass") or next(iter(result["layers"].values()), None)
    if result.get("texture") == "riff":
        import chords as chordrec
        riff = result["layers"]["distorted_electric_guitar"]["notes"]
        chords = chordrec.riff_chords(chords, [{**n, "t": n["t"] - start} for n in riff], cb["fine"])
    elif ref:
        chords = snap_chords(chords, [{**n, "t": n["t"] - start} for n in ref["notes"]])
    if mode == "song":
        import chords as chordrec
        chords = chordrec.home_chord(chords, result["layers"].get("melody", {}).get("notes", []),
                                     chordrec.band(mix, {k: v for k, v in (stems_for_chords or {}).items() if k != "vocals"}))
    chords_abs = [{**c, "t": round(c["t"] + start, 3), "d": round(c["d"], 3)} for c in chords]
    result["chords"] = chords_abs
    result["beats"] = [round(b + start, 3) for b in beats]
    result["tempo"] = round(cb["tempo"], 1)
    result["downbeats"] = [round(b + start, 3) for b in downbeats]
    result["meter"] = facts.estimate_meter(beats, downbeats,
                                           onset_times(result, (stems_for_chords or {}).get("drums"), mix, start))
    progress("Finding the song's sections", 0.84)
    result["sections"] = [{**x, "t": round(x["t"] + start, 3)} for x in facts.sections(mix, downbeats)]
    all_notes = [n for layer in result["layers"].values() for n in layer["notes"]]
    result["key"], result["key_confidence"] = facts.estimate_key(all_notes, chords_abs)
    import chords as chordrec
    result["key"] = chordrec.home_key(chords_abs) or result["key"]
    if result.get("texture") == "drone":
        import indian
        result["key"] = facts.settle_home(result["key"], indian.heard_home(mix, stems_for_chords["vocals"], cb["tuning_cents"] / 100))
    if mode == "song":
        progress("Following the voice, the lead and the lowest voice", 0.85)
        add_lines(result, stems_for_chords, cb["drum"], start)
    add_harmony(result, hear_harmony(mix, start))
    result["default"] = {"song": "arrangement", "guitar": "guitar"}.get(mode, "piano")
    result.pop("_melody", None)
    progress("Guessing the style and how each section is sung", 0.86)
    result = add_style(result, stems_for_chords if mode == "song" else None, start)
    if result.get("style") in ("indian-classical", "indian-film"):
        progress("Finding Sa, the svaras and raga suggestions", 0.9)
        add_indian(result, mix, (stems_for_chords or {}).get("vocals") if mode == "song" else None, start)
    rebuild_accompaniment(result)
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
