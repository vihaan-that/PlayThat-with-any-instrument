"""Indian-music analysis: tonic, svaras with gamakas, raga suggestions, tala.

Runs in the main venv. Heavy lifting (compiam / Essentia) is done by iam_worker.py inside
.venv-iam, called as a subprocess; when it is not available we fall back to a key root
(librosa) for the tonic and torchfcpe for pitch, and report no tala.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
IAM_PY = Path(__file__).resolve().parents[0] / ".venv-iam" / "bin" / "python"
if not IAM_PY.exists():  # worktrees share the venv living in the main checkout
    for p in HERE.parents:
        if (p / ".venv-iam" / "bin" / "python").exists():
            IAM_PY = p / ".venv-iam" / "bin" / "python"
            break
WORKER = HERE / "iam_worker.py"
WORKER_CWD = Path("/")  # fixed cwd outside any data folder
WORKER_TIMEOUT = 900

# svara -> cents above the tonic (Carnatic 16-name system)
SVARAS = {
    "S": 0, "R1": 100, "R2": 200, "R3": 300, "G1": 200, "G2": 300, "G3": 400,
    "M1": 500, "M2": 600, "P": 700, "D1": 800, "D2": 900, "D3": 1000,
    "N1": 900, "N2": 1000, "N3": 1100,
}
# default names for the 12 chromatic positions when no raga is known
DEFAULT_ALLOWED = ["S", "R1", "R2", "G2", "G3", "M1", "M2", "P", "D1", "D2", "N2", "N3"]

STABLE_MIN_S = 0.080
STABLE_CENTS = 30.0
KAMPITA_CYCLE_P2P = 50.0
KAMPITA_MIN_CYCLES = 2
GLIDE_MIN_CENTS = 100.0


def load_ragas(path=None) -> list[dict]:
    with open(path or HERE / "ragas.json") as f:
        return json.load(f)


def _label(med: float, allowed: list[str]) -> tuple[str, int]:
    """Nearest allowed svara (any octave) to an absolute cents value -> (name, octave)."""
    best = None
    for name in allowed:
        sc = SVARAS[name]
        k = round((med - sc) / 1200.0)
        d = abs(med - sc - 1200 * k)
        if best is None or d < best[0]:
            best = (d, name, int(k))
    return best[1], best[2]


def _cycles(dev: np.ndarray, p2p: float) -> int:
    """Count full oscillation cycles with hysteresis at +-p2p/2 around zero."""
    hi = p2p / 2
    state, flips = 0, 0
    for v in dev:
        if v >= hi and state != 1:
            flips += state == -1
            state = 1
        elif v <= -hi and state != -1:
            flips += state == 1
            state = -1
    return flips // 2  # each hi<->lo flip is half a cycle


def _stable_pieces(c: np.ndarray) -> list[tuple[int, int]]:
    """Greedy split of a voiced run into pieces that stay within +-30 cents of their start."""
    pieces, i, n = [], 0, len(c)
    while i < n:
        anchor = float(np.median(c[i:i + 5]))
        j = i + 1
        while j < n and abs(c[j] - anchor) <= STABLE_CENTS:
            j += 1
        pieces.append((i, j))
        i = j
    return pieces


def _monotonic(seg: np.ndarray) -> bool:
    d = np.diff(seg)
    if len(d) == 0:
        return False
    sign = np.sign(seg[-1] - seg[0])
    return sign != 0 and np.mean(np.sign(d) * sign >= 0) >= 0.85


def _quantise_run(c: np.ndarray, off: int, allowed, hop) -> list[dict]:
    pieces = _stable_pieces(c)
    min_n = int(round(STABLE_MIN_S / hop))
    # merge adjacent stable pieces of the same svara (slow drift), keep short ones as transitions
    stable: list[list] = []  # [start, end]
    trans: list[tuple[int, int]] = []
    cur = None
    for a, b in pieces:
        if b - a >= min_n:
            name, octv = _label(float(np.median(c[a:b])), allowed)
            if cur and cur[1] == a and cur[2] == (name, octv):
                cur[1] = b
            else:
                cur = [a, b, (name, octv)]
                stable.append(cur)
        else:
            cur = None
    covered = np.zeros(len(c), bool)
    for a, b, _ in stable:
        covered[a:b] = True
    # transition regions = maximal stretches not covered by a stable note
    i = 0
    while i < len(c):
        if covered[i]:
            i += 1
            continue
        j = i
        while j < len(c) and not covered[j]:
            j += 1
        trans.append((i, j))
        i = j

    # a short "stable" piece touching an oscillating region is just the swing of the kampita
    absorb_max = int(round(0.15 / hop))
    changed = True
    while changed:
        changed = False
        for ti, (a, b) in enumerate(trans):
            seg = c[a:b]
            if (b - a) * hop < STABLE_MIN_S or _cycles(seg - np.median(seg), KAMPITA_CYCLE_P2P) < KAMPITA_MIN_CYCLES:
                continue
            for s in list(stable):
                if s[1] == a or s[0] == b:
                    if s[1] - s[0] <= absorb_max and abs(np.median(c[s[0]:s[1]]) - np.median(seg)) <= 100:
                        stable.remove(s)
                        trans[ti] = (min(a, s[0]), max(b, s[1]))
                        changed = True
                        break
            if changed:
                break
    trans.sort()

    notes: list[dict] = []
    for a, b, (name, octv) in stable:
        seg = c[a:b]
        notes.append({"t": (off + a) * hop, "d": (b - a) * hop, "svara": name, "octave": octv,
                      "cents": round(float(np.median(seg)), 1), "gamaka": "none",
                      "_a": a, "_b": b})
    for a, b in trans:
        seg = c[a:b]
        med = float(np.median(seg))
        dur = (b - a) * hop
        name, octv = _label(med, allowed)
        gamaka = None
        t0, d0 = (off + a) * hop, dur
        if dur >= STABLE_MIN_S and _cycles(seg - med, KAMPITA_CYCLE_P2P) >= KAMPITA_MIN_CYCLES:
            gamaka = "kampita"
        elif abs(seg[-1] - seg[0]) > GLIDE_MIN_CENTS and _monotonic(seg):
            # a slide arrives at the following stable note, else stands alone
            nxt = next((n for n in notes if n["_a"] == b), None)
            if nxt is not None:
                nxt["t"], nxt["d"], nxt["gamaka"] = t0, nxt["d"] + d0, "glide"
                continue
            name, octv = _label(float(seg[-1]), allowed)
            gamaka = "glide"
        else:
            gamaka = "grace" if dur < STABLE_MIN_S else "none"
        if gamaka == "none" and dur < STABLE_MIN_S:
            gamaka = "grace"
        notes.append({"t": t0, "d": d0, "svara": name, "octave": octv,
                      "cents": round(med, 1), "gamaka": gamaka, "_a": a, "_b": b})
    return notes


def quantise(cents_track, allowed: list[str] | None = None, hop: float = 0.01) -> list[dict]:
    """Turn a cents-above-tonic track (NaN = unvoiced) into svara events.

    stable >= 80 ms within +-30 cents -> svara; oscillation >= 2 cycles of >= 50 cents ->
    kampita; monotonic slide > 100 cents -> glide (merged into the note it arrives at);
    notes shorter than 80 ms -> grace.
    """
    c = np.asarray(cents_track, float)
    allowed = allowed or DEFAULT_ALLOWED
    voiced = ~np.isnan(c)
    out: list[dict] = []
    i = 0
    while i < len(c):
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < len(c) and voiced[j]:
            j += 1
        out += _quantise_run(c[i:j], i, allowed, hop)
        i = j
    out.sort(key=lambda n: n["t"])
    for n in out:
        n.pop("_a", None)
        n.pop("_b", None)
        n["t"], n["d"] = round(n["t"], 3), round(n["d"], 3)
    return out


def suggest_ragas(pitch_class_hist, ragas: list[dict], k: int = 3, up=None, down=None) -> list[dict]:
    """Top-k ragas for a 12-bin histogram of time spent per note over Sa. `up` and `down` count the notes
    reached from below and from above: a raga may use a note in one direction only. Each raga is a guess at
    how the time is spent (Sa and Pa held longest, a little spill outside the scale); score = exp(-distance)
    from what was heard, 1 = exactly that. The spill and the weight of Sa and Pa were set on 7 recordings."""
    if np.sum(pitch_class_hist) <= 0:
        return []
    pcs = lambda svaras: {SVARAS[s] // 100 % 12 for s in svaras}

    def apart(heard, scale):
        h = np.asarray(heard, float) / np.sum(heard)
        guess = np.array([(1.05 if i in scale else 0.05) + (2 if i in (0, 7) and i in scale else 0) for i in range(12)])
        return float(np.sum(h[h > 0] * np.log(h[h > 0] / (guess / guess.sum())[h > 0])))
    scored = []
    for r in ragas:
        rise, fall = pcs(r["arohana"]), pcs(r["avarohana"])
        far = apart(pitch_class_hist, rise | fall)
        far += sum(0.5 * apart(way, scale) for way, scale in ((up, rise), (down, fall)) if way is not None and np.sum(way))
        scored.append({"name": r["name"], "score": round(float(np.exp(-far)), 4)})
    scored.sort(key=lambda s: -s["score"])
    return scored[:k]


def _run_worker(op: str, wav) -> dict | None:
    """Call iam_worker.py in .venv-iam; None when unavailable or it fails."""
    if not Path(IAM_PY).exists():
        return None
    try:
        p = subprocess.run([str(IAM_PY), "-I", str(WORKER), op, str(wav)], cwd=str(WORKER_CWD),
                           capture_output=True, text=True, timeout=WORKER_TIMEOUT)
        if p.returncode != 0:
            print(f"[indian] worker {op} failed: {p.stderr[-300:]}", file=sys.stderr)
            return None
        return json.loads(p.stdout)
    except Exception as e:  # noqa: BLE001
        print(f"[indian] worker {op} unavailable: {e}", file=sys.stderr)
        return None


_KS_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _fallback_tonic(mix) -> float:
    """Essentia-free tonic: key root (Krumhansl) of the mix, folded into 110-220 Hz."""
    import librosa

    y, sr = librosa.load(str(mix), sr=22050, mono=True)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    best = (-2.0, 0)
    for root in range(12):
        for prof in (_KS_MAJ, _KS_MIN):
            r = float(np.corrcoef(chroma, np.roll(prof, root))[0, 1])
            if r > best[0]:
                best = (r, root)
    tuning = float(librosa.estimate_tuning(y=y, sr=sr))
    hz = 440.0 * 2 ** ((best[1] - 9 + tuning) / 12.0)  # A=440 -> pitch class 9
    while hz < 110:
        hz *= 2
    while hz >= 220:
        hz /= 2
    return round(hz, 2)


def _fallback_pitch(vocals, low=60) -> tuple[float, np.ndarray]:
    """torchfcpe f0 (Hz, 0 = unvoiced) at 10 ms hop."""
    import librosa
    import torch
    from torchfcpe import spawn_bundled_infer_model

    y, _ = librosa.load(str(vocals), sr=16000, mono=True)
    model = spawn_bundled_infer_model(device="cpu")
    with torch.no_grad():
        f0 = model.infer(torch.from_numpy(y).float()[None, :, None], sr=16000,
                         decoder_mode="local_argmax", threshold=0.006, f0_min=low, f0_max=1200,
                         interp_uv=False)
    return 0.01, f0[0, :, 0].numpy()


def _cents(f0, tonic_hz: float) -> np.ndarray:
    f0 = np.asarray(f0, float)
    out = np.full(len(f0), np.nan)
    ok = f0 > 0
    out[ok] = 1200.0 * np.log2(f0[ok] / tonic_hz)
    return out


def _sa_of(cents, hop, mix, vocals) -> float | None:
    """Sa in Hz (C3 to B3) by find_sa, from a pitch line in cents over 440 Hz; None with too little singing."""
    import librosa
    y, sr = librosa.load(str(mix), sr=22050, mono=True)
    if Path(vocals) != Path(mix):
        v = librosa.load(str(vocals), sr=sr, mono=True)[0]
        y = y - librosa.util.fix_length(v, size=len(y))
    step = max(1, round(0.01 / hop))
    sa = find_sa(69 + np.asarray(cents)[::step] / 100, y, sr)
    return float(440 * 2 ** ((sa["midi"] + 48 - 69) / 12)) if sa else None    # C3 to B3


def heard_home(mix, vocals, tuned=0.0) -> float | None:
    """The home note by ear, from where the singing rests and what never stops sounding, in midi less the recording's
    own tuning (`tuned` semitones); None with too little singing."""
    hop, f0 = _fallback_pitch(vocals)
    sa = _sa_of(_cents(f0, 440.0), hop, mix, vocals)
    return None if sa is None else 69 + 12 * float(np.log2(sa / 440)) - tuned


def analyse(mix, vocals, style: str, tonic: float | None = None) -> dict:
    """Return the Indian-mode keys of result v2 (see docs/superpowers/contracts/result-v2.md). `tonic` = Sa in Hz,
    when the caller already knows it."""
    classical = style == "indian-classical"
    res: dict = {}

    pitch = None
    tala = None
    if classical:
        t = None if tonic else _run_worker("tonic", mix)
        tonic = tonic or (t and t.get("tonic_hz"))
        pitch = _run_worker("pitch", vocals)
        tala = _run_worker("tala", mix)
    if pitch and pitch.get("f0"):
        hop, f0 = pitch.get("hop", 0.01), np.asarray(pitch["f0"], float)
    else:
        hop, f0 = _fallback_pitch(vocals)
    if not tonic and classical:     # by ear; the key of the mix takes the drone's Pa or Ma for Sa
        tonic = _sa_of(_cents(f0, 440.0), hop, mix, vocals)
    if not tonic:
        tonic = _fallback_tonic(mix)

    cents = _cents(f0, tonic)
    res["tonic_hz"] = round(float(tonic), 2)
    if classical:
        ragas = load_ragas()
        share, up, down = note_use(held_notes(cents, hop))
        res["raga_suggestions"] = suggest_ragas(share, ragas, 3, up, down)
        top = next((r for r in ragas if res["raga_suggestions"]
                    and r["name"] == res["raga_suggestions"][0]["name"]), None)
        allowed = None
        if top:
            allowed = sorted({s for s in top["arohana"] + top["avarohana"]}, key=lambda s: SVARAS[s])
        res["svaras"] = quantise(cents, allowed, hop=hop)
        res["tala_candidates"] = (tala or {}).get("tala_candidates", [])
        if tala and tala.get("sama"):
            res["downbeats"] = list(tala["sama"])  # sama replaces generic downbeats
    else:
        res["svaras"] = quantise(cents, None, hop=hop)
        res["raga_suggestions"] = []
        res["tala_candidates"] = []
    return res


# --------------------------------------------------------------------------- listening the raga way
SVARA_12 = ["S", "R1", "R2", "G2", "G3", "M1", "M2", "P", "D1", "D2", "N2", "N3"]


def held_notes(cents, hop=0.01) -> list[tuple[float, float, float]]:
    """Where the voice sits still (within 60 cents, 80 ms or more): [(start, seconds, cents)]."""
    out, i, n = [], 0, len(cents)
    while i < n:
        if not np.isfinite(cents[i]):
            i += 1
            continue
        j, lo, hi = i + 1, cents[i], cents[i]
        while j < n and np.isfinite(cents[j]) and max(hi, cents[j]) - min(lo, cents[j]) <= 2 * STABLE_CENTS:
            lo, hi, j = min(lo, cents[j]), max(hi, cents[j]), j + 1
        if (j - i) * hop >= STABLE_MIN_S:
            out.append((i * hop, (j - i) * hop, float(np.median(cents[i:j]))))
        i = j
    return out


def note_use(held):
    """Per svara (12 bins over Sa) of held notes in cents: (share of the time, times reached from below, from above)."""
    if not held:
        return np.zeros(12), np.zeros(12, int), np.zeros(12, int)
    start, long, cents = np.array(held).T
    note = np.round(cents / 100).astype(int)
    step = np.r_[0, np.diff(note)]
    joined = np.r_[False, start[1:] - (start + long)[:-1] < 0.4]
    way = lambda ok: np.bincount(note[ok & joined] % 12, minlength=12)
    return np.bincount(note % 12, long, 12) / long.sum(), way((step > 0) & (step < 8)), way((step < 0) & (step > -8))


def find_sa(pitch, rest, sr) -> dict:
    """Sa as a listener finds it: the note held most, the note phrases end on, the note the drone never
    leaves, with Pa above it. `pitch` = the sung line in midi, 100 a second; `rest` = the music without
    voice or drums. {midi 0..12 (not rounded to a piano key), sure 0..1}, or {} with too little singing."""
    import librosa
    import listen
    held = held_notes(np.asarray(pitch, float) * 100)
    if not held:
        return {}
    start, long, cents = np.array(held).T
    tuning = np.angle(np.sum(long * np.exp(2j * np.pi * cents / 100))) / (2 * np.pi)
    note = np.round(cents / 100 - tuning).astype(int) % 12
    ends = np.r_[start[1:] - (start + long)[:-1], 9] > 0.4                      # a breath comes after it
    share = lambda w: np.bincount(note, w, 12) / max(w.sum(), 1e-9)
    C, _ = listen.low_sound(librosa.resample(np.asarray(rest, np.float32), orig_sr=sr, target_sr=22050), 22050)
    drone = np.zeros(36)                                                       # thirds of a semitone
    for i, v in enumerate(np.quantile(C.reshape(-1, C.shape[-1]), 0.25, axis=1)):
        drone[(listen.LOWEST * 3 + i - 1) % 36] += v
    drone /= drone.max() + 1e-9
    drone = np.array([drone[int(round((s + tuning) * 3)) % 36] for s in range(12)])
    score = 0.3 * share(long * ends) + 0.7 * share(long) + 0.2 * drone + 0.2 * np.roll(share(long), -7)
    first, second = np.sort(score)[::-1][:2]
    return {"midi": float((score.argmax() + tuning) % 12), "sure": round(float((first - second) / first), 2)}


def returning_lines(semitones, window=3.0, close=0.5) -> list[list[float]]:
    """Sung lines that come back, most often first: [[start, start, ...]]. Lines are compared by shape,
    and may be stretched in time, as a singer does. `semitones` is 100 a second. `close` was set so that
    1 in 20 lines "returned" in a different song."""
    p = np.asarray(semitones, float)
    q = np.array([np.nanmedian(p[i:i + 10]) if np.isfinite(p[i:i + 10]).any() else 99 for i in range(0, len(p) - 9, 10)])
    W, n, lines = int(window * 10), len(q), []
    sung = q < 90
    onsets = [i for i in range(n - W) if sung[i] and not sung[max(0, i - 3):i].any()]
    for i in sorted(set(onsets) | set(range(0, n - W, W))):
        line = q[i:i + W]
        if sung[i:i + W].mean() < 0.8 or np.std(line[sung[i:i + W]]) < 1.2:    # silence, or one held note
            continue
        prev = None
        for v in line:
            d = np.minimum(np.abs(v - q), 4)
            prev = d if prev is None else d + np.minimum(np.minimum(prev + 0.3, np.r_[9e9, prev[:-1]]),
                                                         np.r_[9e9, 9e9, prev[:-2]])
        cost, at = prev / W, [i]
        for j in np.argsort(cost):
            if cost[j] >= close:
                break
            s = max(0, int(j) - W + 1)
            if all(abs(s - a) >= W for a in at):
                at.append(s)
        if len(at) > 1:
            lines.append(at)
    taken, out = np.zeros(n + W, bool), []
    for at in sorted(lines, key=len, reverse=True):
        free = [a for a in at if not taken[a:a + W].any()]
        if len(free) > 1:
            for a in free:
                taken[a:a + W] = True
            out.append(sorted(round(a / 10, 1) for a in free))
    return sorted(out, key=len, reverse=True)


def hear(pitch, rest, sr) -> dict:
    """A song that moves over a drone, not through chords: where Sa is, which notes are used and how much,
    which way each is reached, which ragas fit, and which lines come back."""
    sa = find_sa(pitch, rest, sr)
    if not sa:
        return {}
    over_sa = np.asarray(pitch, float) - sa["midi"]
    share, up, down = note_use(held_notes(over_sa * 100))
    return {"sa": sa, "notes": [{"name": SVARA_12[k], "share": round(float(share[k]), 3), "up": int(up[k]),
                                 "down": int(down[k])} for k in range(12) if share[k] >= 0.04],
            "raga_suggestions": suggest_ragas(share, load_ragas(), 3, up, down), "lines": returning_lines(over_sa)}
