"""Indian-music worker. Runs inside .venv-iam (compiam + Essentia), never in the main venv.

    .venv-iam/bin/python -I iam_worker.py <tonic|pitch|tala> <wav>  >  out.json

Prints one JSON object on stdout (logs go to stderr). Exit code 1 on failure so the caller
(indian.py) can fall back.  compiam and Essentia are AGPL-3.0 (private local app: fine).
"""
import json
import os
import sys
from collections import Counter

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# bar length in beats -> tala names that commonly use it (first = most common)
TALAS = {
    8: [("Adi", 8)],
    4: [("Adi", 8)],  # Adi counted per two beats by some trackers
    3: [("Rupaka", 3), ("Tisra Triputa", 3)],
    5: [("Khanda Chapu", 5)],
    7: [("Misra Chapu", 7)],
}


def tonic(wav):
    import essentia.standard as es

    audio = es.MonoLoader(filename=wav, sampleRate=44100)()
    hz = float(es.TonicIndianArtMusic()(audio))
    return {"tonic_hz": round(hz, 3)}


def pitch(wav):
    import numpy as np
    from compiam import load_model

    m = load_model("melody:ftanet-carnatic")
    out = np.asarray(m.predict(wav, hop_size=80))  # rows: time, Hz (0 = unvoiced)
    hop = float(np.median(np.diff(out[:, 0]))) if len(out) > 1 else 0.01
    return {"hop": round(hop, 4), "t0": float(out[0, 0]) if len(out) else 0.0,
            "f0": [round(float(f), 2) for f in out[:, 1]]}


def tala(wav):
    from compiam import load_model

    m = load_model("rhythm:beat-this-carnatic")
    out = m.predict(wav)  # [[time, position-in-bar], ...]; position 1 = downbeat (sama)
    rows = [(float(t), int(p)) for t, p in out]
    sama = [round(t, 3) for t, p in rows if p == 1]
    bars, cur = [], 0
    for _, p in rows:
        if p == 1 and cur:
            bars.append(cur)
            cur = 0
        cur = max(cur, p)
    cnt = Counter(bars)
    total = sum(cnt.values()) or 1
    cands = []
    for n, c in cnt.most_common():
        for name, beats in TALAS.get(n, []):
            cands.append({"name": name, "beats": beats, "score": round(c / total, 3)})
    cands.sort(key=lambda d: -d["score"])
    return {"tala_candidates": cands[:3], "sama": sama,
            "beats": [round(t, 3) for t, _ in rows]}


OPS = {"tonic": tonic, "pitch": pitch, "tala": tala}

if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in OPS:
        print("usage: iam_worker.py <tonic|pitch|tala> <wav>", file=sys.stderr)
        sys.exit(2)
    try:
        result = OPS[sys.argv[1]](sys.argv[2])
    except Exception as e:  # noqa: BLE001
        print(f"iam_worker {sys.argv[1]} failed: {e!r}", file=sys.stderr)
        sys.exit(1)
    sys.stdout.write(json.dumps(result))
