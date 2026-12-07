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


def suggest_ragas(pitch_class_hist, ragas: list[dict], k: int = 3) -> list[dict]:
    """Top-k ragas by cosine similarity of the 12-bin pitch-class histogram (relative to the
    tonic) with the raga's pitch-class set, scaled down by the share of energy outside it."""
    h = np.asarray(pitch_class_hist, float)
    if h.sum() <= 0:
        return []
    h = h / h.max()
    scored = []
    for r in ragas:
        pcs = {SVARAS[s] // 100 % 12 for s in r["arohana"] + r["avarohana"]}
        v = np.zeros(12)
        v[list(pcs)] = 1.0
        cos = float(h @ v / (np.linalg.norm(h) * np.linalg.norm(v)))
        outside = float(h[[i for i in range(12) if i not in pcs]].sum() / h.sum())
        scored.append({"name": r["name"], "score": round(cos * (1.0 - outside), 4)})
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


def _fallback_pitch(vocals) -> tuple[float, np.ndarray]:
    """torchfcpe f0 (Hz, 0 = unvoiced) at 10 ms hop."""
    import librosa
    import torch
    from torchfcpe import spawn_bundled_infer_model

    y, _ = librosa.load(str(vocals), sr=16000, mono=True)
    model = spawn_bundled_infer_model(device="cpu")
    with torch.no_grad():
        f0 = model.infer(torch.from_numpy(y).float()[None, :, None], sr=16000,
                         decoder_mode="local_argmax", threshold=0.006, f0_min=60, f0_max=1200,
                         interp_uv=False)
    return 0.01, f0[0, :, 0].numpy()


def _cents(f0, tonic_hz: float) -> np.ndarray:
    f0 = np.asarray(f0, float)
    out = np.full(len(f0), np.nan)
    ok = f0 > 0
    out[ok] = 1200.0 * np.log2(f0[ok] / tonic_hz)
    return out


def _pc_hist(cents: np.ndarray) -> np.ndarray:
    v = cents[~np.isnan(cents)]
    if len(v) == 0:
        return np.zeros(12)
    return np.bincount(np.round(v / 100.0).astype(int) % 12, minlength=12).astype(float)


def analyse(mix, vocals, style: str) -> dict:
    """Return the Indian-mode keys of result v2 (see docs/superpowers/contracts/result-v2.md)."""
    classical = style == "indian-classical"
    res: dict = {}

    tonic = None
    pitch = None
    tala = None
    if classical:
        t = _run_worker("tonic", mix)
        tonic = t and t.get("tonic_hz")
        pitch = _run_worker("pitch", vocals)
        tala = _run_worker("tala", mix)
    if not tonic:
        tonic = _fallback_tonic(mix)
    if pitch and pitch.get("f0"):
        hop, f0 = pitch.get("hop", 0.01), np.asarray(pitch["f0"], float)
    else:
        hop, f0 = _fallback_pitch(vocals)

    cents = _cents(f0, tonic)
    res["tonic_hz"] = round(float(tonic), 2)
    if classical:
        hist = _pc_hist(cents)
        ragas = load_ragas()
        res["raga_suggestions"] = suggest_ragas(hist, ragas)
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
