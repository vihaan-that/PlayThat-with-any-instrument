"""Learn a pianist's arranging style ("preset") from a solo-piano cover transcribed to MIDI notes.

    learn(midi_notes, beats, chords, name="style") -> Preset (plain dict, JSON-serialisable)
    CLI: python cover_style.py <notes.json> <out_preset.json>

Inputs
  midi_notes: [{t, d, p, a}]  seconds / MIDI pitch (Transkun output, no hand labels)
  beats:      beat times in seconds (floats, or dicts with "t"); bars are 4 beats starting at the first beat
  chords:     [{t, d, name}] names such as C, Am, G7, Cmaj7, Cadd9, Dm9, C6/9 (Harte "C:maj7" also accepted)

Preset = {name, notes_per_beat:{r,l}, lh_low, lh_span, arpeggio_share,
          lh_templates:[[{beat_frac, chord_tone, octave}]], extensions:{add9,maj7,m9,"6/9"},
          pedal_per_bar}

Conventions
  beat_frac   position in the bar in beats (0 <= x < 4), quantised to 0.25 beat (eighths -> 0, .5, 1, ...).
  chord_tone  index into [root, 3rd, 5th, 7th-or-6th] of the chord sounding at the onset
              (so root-5-3-5 is [0, 2, 1, 2]); other pitches snap to the nearest chord tone by pitch class.
  octave      whole octaves above the bar's bass reference (the chord root at or below the bar's lowest LH note).
  lh_templates  k-medoids medoids (k <= 6, k chosen by silhouette), most frequent cluster first.
              Distance between two bars = Jaccard distance of their (beat_frac, chord_tone, octave) sets.
  lh_low / lh_span  median over LH bars of the lowest LH pitch / (highest - lowest LH pitch), in MIDI semitones.
  arpeggio_share  share of LH bars that are arpeggiated: >= 3 onset groups, >= 3 distinct pitches and
                  >= 60% of onset groups single-note (blocked/chorded bars fail the last test).
  extensions  share of chord time (by duration) carrying each extension, from the chord names.
  pedal_per_bar  estimated pedal changes per bar (see _pedal): a bar is "pedalled" when LH notes with
                 different onsets (>30 ms apart) stay sounding together (>= 4 at once over >= 3 onset
                 groups: more than fingers hold in an arpeggio); each release cluster (>= 3 LH offsets
                 within 80 ms) in a pedalled bar counts as one pedal change. Transkun durations include
                 pedal sustain, so this is a statistic of the transcription, not a measured pedal.

Hand split (no labels): onsets in a bar are 2-means clustered by pitch. When the cluster centres are
>= 9 semitones apart the bar's threshold is their midpoint, otherwise (one hand playing, or a close
texture) the previous threshold is kept (initially the median midpoint of the clean bars). Thresholds are
smoothed (average with the previous bar's: continuity) and clamped to 48..72. Within a bar, notes within
3 semitones of the threshold go to the hand whose last pitch is nearer; the rest split by the threshold.
"""
import json
import re
import sys
from collections import Counter

import numpy as np

SIMUL = 0.030
BEATS_PER_BAR = 4
GRID = 0.25
MIN_GAP = 9
_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_RE = re.compile(r"^([A-G])([#b]?)(.*)$")
_HARTE = {"maj": "", "min": "m", "maj7": "maj7", "min7": "m7", "7": "7", "dim": "dim", "hdim7": "m7b5"}


def parse_chord(name):
    """-> (root_pc, third, fifth, seventh_or_sixth, quality_string) or None."""
    name = (name or "").strip()
    if "6/9" not in name:
        name = name.split("/")[0]
    if ":" in name:
        r, q = name.split(":", 1)
        name = r + _HARTE.get(q, q)
    m = _RE.match(name)
    if not m:
        return None
    root = (_PC[m.group(1)] + {"#": 1, "b": -1, "": 0}[m.group(2)]) % 12
    q = m.group(3)
    minor = q.startswith("m") and not q.startswith("maj")
    dim = q.startswith(("dim", "m7b5", "ø"))
    third, fifth = (3 if (minor or dim) else 4), (6 if dim else 7)
    if q.startswith("sus"):
        third = 5
    if q.startswith(("maj", "M")):
        sev = 11
    elif "6" in q and "7" not in q:
        sev = 9
    elif any(x in q for x in ("7", "9", "11", "13")):
        sev = 9 if q.startswith("dim") else 10
    else:
        sev = 11 if third == 4 else 10
    return root, third, fifth, sev, q


def _beat_times(beats, notes):
    b = sorted(float(x["t"] if isinstance(x, dict) else x) for x in (beats or []))
    if len(b) < 2:
        t0 = min(n["t"] for n in notes)
        t1 = max(n["t"] + n["d"] for n in notes)
        b = list(np.arange(t0, t1 + 0.5, 0.5))
    return np.array(b)


def _split_hands(notes, bar_of, nbars):
    """-> list of 'L'/'R' per note (same order as notes)."""
    hand = ["R"] * len(notes)
    by_bar = [[] for _ in range(nbars)]
    for i, n in enumerate(notes):
        by_bar[bar_of[i]].append(i)
    info, mids = [], []
    for idxs in by_bar:
        if not idxs:
            info.append(None)
            continue
        ps = np.array([notes[i]["p"] for i in idxs], float)
        lo, hi = ps.min(), ps.max()
        for _ in range(20):
            msk = np.abs(ps - lo) <= np.abs(ps - hi)
            if msk.all() or (~msk).all():
                break
            nlo, nhi = ps[msk].mean(), ps[~msk].mean()
            if nlo == lo and nhi == hi:
                break
            lo, hi = nlo, nhi
        info.append(((lo + hi) / 2, hi - lo))
        if hi - lo >= MIN_GAP:
            mids.append((lo + hi) / 2)
    default = float(np.median(mids)) if mids else 60.0
    thr_prev, last = None, {"L": 48.0, "R": 72.0}
    for bi, idxs in enumerate(by_bar):
        if not idxs:
            continue
        mid, gap = info[bi]
        if gap >= MIN_GAP:
            thr = mid if thr_prev is None else 0.5 * thr_prev + 0.5 * mid
        else:
            thr = thr_prev if thr_prev is not None else default
        thr = min(72.0, max(48.0, thr))
        thr_prev = thr
        for i in sorted(idxs, key=lambda j: notes[j]["t"]):
            p = notes[i]["p"]
            if abs(p - thr) <= 3:
                h = "L" if abs(p - last["L"]) <= abs(p - last["R"]) else "R"
            else:
                h = "L" if p < thr else "R"
            hand[i] = h
            last[h] = p
    return hand


def _groups(ns):
    """Group notes whose onsets lie within SIMUL of the group's first onset."""
    out = []
    for n in sorted(ns, key=lambda x: x["t"]):
        if out and n["t"] - out[-1][0]["t"] <= SIMUL:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def _is_arp(ns):
    g = _groups(ns)
    if len(g) < 3 or len({n["p"] for n in ns}) < 3:
        return False
    return sum(len(x) == 1 for x in g) / len(g) >= 0.6


def _pedal(lh):
    """-> number of pedal changes (release clusters) in a bar's LH notes; 0 if the bar is not pedalled."""
    if len(_groups(lh)) < 3:
        return 0
    best = 0
    for t in sorted({n["t"] for n in lh}):
        sounding = [n for n in lh if n["t"] <= t + 1e-6 and n["t"] + n["d"] > t + 0.02]
        if len({round(n["t"] / SIMUL) for n in sounding}) >= 3:
            best = max(best, len(sounding))
    if best < 4:
        return 0
    ends = sorted(n["t"] + n["d"] for n in lh)
    clusters, i = 0, 0
    while i < len(ends):
        j = i
        while j + 1 < len(ends) and ends[j + 1] - ends[i] <= 0.08:
            j += 1
        if j - i + 1 >= 3:
            clusters += 1
        i = j + 1
    return max(clusters, 1)


def _chord_at(chords, t):
    for c in chords:
        if c[0] <= t + 1e-6 < c[0] + c[1]:
            return c[2]
    return None


def _bar_template(lh, bar_start, beat_len, chords):
    """-> sorted tuple of (beat_frac, chord_tone, octave)."""
    lowest = min(n["p"] for n in lh)
    pcs = {n["p"] % 12 for n in lh}
    r0 = lowest % 12
    fallback = (r0, 3 if (r0 + 3) % 12 in pcs and (r0 + 4) % 12 not in pcs else 4, 7, 10, "")
    out = set()
    for n in lh:
        ch = _chord_at(chords, n["t"]) or fallback
        root = ch[0]
        ref = lowest - ((lowest - root) % 12)
        offs = [0, ch[1], ch[2], ch[3]]
        rel = (n["p"] - root) % 12
        tone = min(range(4), key=lambda k: (min((rel - offs[k]) % 12, (offs[k] - rel) % 12), k))
        oct_ = int(round((n["p"] - ref - offs[tone]) / 12.0))
        frac = round((n["t"] - bar_start) / beat_len / GRID) * GRID
        frac = min(max(frac, 0.0), BEATS_PER_BAR - GRID)
        out.add((frac, tone, max(oct_, 0)))
    return tuple(sorted(out))


def _jac(a, b):
    sa, sb = set(a), set(b)
    u = len(sa | sb)
    return 1.0 - (len(sa & sb) / u if u else 1.0)


def _kmedoids(D, w, k, iters=50):
    med = [int(np.argmax(w))]
    while len(med) < k:  # weighted farthest-first init
        d = D[:, med].min(axis=1) * np.sqrt(w)
        d[med] = -1
        med.append(int(np.argmax(d)))
    for _ in range(iters):
        lab = np.argmin(D[:, med], axis=1)
        new = []
        for c in range(k):
            m = np.where(lab == c)[0]
            if len(m) == 0:
                new.append(med[c])
                continue
            cost = (D[np.ix_(m, m)] * w[m][None, :]).sum(axis=1)
            new.append(int(m[np.argmin(cost)]))
        if new == med:
            break
        med = new
    return med, np.argmin(D[:, med], axis=1)


def _silhouette(D, w, lab, k):
    s = 0.0
    for i in range(len(D)):
        same = lab == lab[i]
        ws = w[same].sum() - w[i]
        a = ((D[i, same] * w[same]).sum() / ws) if ws > 0 else 0.0
        b = min((D[i, lab == c] * w[lab == c]).sum() / w[lab == c].sum() for c in range(k) if c != lab[i])
        s += w[i] * ((b - a) / max(a, b, 1e-9) if ws > 0 else 0.0)
    return s / w.sum()


def cluster_templates(bar_templates, kmax=6):
    """List of per-bar template tuples -> medoid templates (k <= kmax), biggest cluster first."""
    if not bar_templates:
        return []
    cnt = Counter(bar_templates)
    uniq = list(cnt)
    w = np.array([cnt[u] for u in uniq], float)
    n = len(uniq)
    if n == 1:
        return [uniq[0]]
    D = np.array([[_jac(a, b) for b in uniq] for a in uniq])
    best = None
    for k in range(2, min(kmax, n) + 1):
        med, lab = _kmedoids(D, w, k)
        if len(set(lab)) < k:
            continue
        sc = _silhouette(D, w, lab, k)
        if best is None or sc > best[0] + 1e-9:
            best = (sc, med, lab, k)
    if best is None:
        return [uniq[int(np.argmax(w))]]
    _, med, lab, k = best
    sizes = [w[lab == c].sum() for c in range(k)]
    return [uniq[med[c]] for c in np.argsort(sizes)[::-1]]


def _empty(name):
    return {"name": name, "notes_per_beat": {"r": 0.0, "l": 0.0}, "lh_low": 0, "lh_span": 0,
            "arpeggio_share": 0.0, "lh_templates": [],
            "extensions": {"add9": 0.0, "maj7": 0.0, "m9": 0.0, "6/9": 0.0}, "pedal_per_bar": 0.0}


def _extensions(chords):
    ext = {"add9": 0.0, "maj7": 0.0, "m9": 0.0, "6/9": 0.0}
    tot = 0.0
    for c in chords:
        p = parse_chord(c["name"])
        if p is None or c["d"] <= 0:
            continue
        tot += c["d"]
        q = p[4]
        if "6/9" in c["name"] or q == "69":
            ext["6/9"] += c["d"]
        elif "add9" in q:
            ext["add9"] += c["d"]
        elif re.match(r"^(m|min)9", q):
            ext["m9"] += c["d"]
        elif re.match(r"^(maj|M)(7|9|11|13)", q):
            ext["maj7"] += c["d"]
    return {k: round(v / tot, 4) if tot else 0.0 for k, v in ext.items()}


def learn(midi_notes, beats, chords, name="style"):
    notes = [{"t": float(n["t"]), "d": float(n.get("d", 0.1)), "p": int(n["p"])}
             for n in (midi_notes or []) if "t" in n and "p" in n]
    preset = _empty(name)
    chs = [{"t": float(c["t"]), "d": float(c["d"]), "name": c["name"]}
           for c in (chords or []) if c.get("name") and "t" in c and "d" in c]
    preset["extensions"] = _extensions(chs)
    if not notes:
        return preset
    bt = _beat_times(beats, notes)
    t_end = max(n["t"] + n["d"] for n in notes)
    beat_len = float(np.median(np.diff(bt)))
    bar_len = BEATS_PER_BAR * beat_len
    starts = [float(bt[i]) for i in range(0, len(bt), BEATS_PER_BAR)]
    while starts[-1] + bar_len <= t_end:
        starts.append(starts[-1] + bar_len)
    sa = np.array(starts)
    nbars = len(starts)
    bar_of = [int(min(max(np.searchsorted(sa, n["t"] + 1e-6, side="right") - 1, 0), nbars - 1)) for n in notes]
    hand = _split_hands(notes, bar_of, nbars)
    n_beats = max((t_end - bt[0]) / beat_len, 1.0)
    preset["notes_per_beat"] = {"r": round(hand.count("R") / n_beats, 3), "l": round(hand.count("L") / n_beats, 3)}
    cl = []
    for c in chs:
        pc = parse_chord(c["name"])
        if pc is not None:
            cl.append((c["t"], c["d"], pc))
    lows, spans, arps, templ, pedal = [], [], 0, [], 0
    for b in range(nbars):
        lh = [n for n, h, bo in zip(notes, hand, bar_of) if h == "L" and bo == b]
        if not lh:
            continue
        ps = [n["p"] for n in lh]
        lows.append(min(ps))
        spans.append(max(ps) - min(ps))
        arps += _is_arp(lh)
        pedal += _pedal(lh)
        templ.append(_bar_template(lh, starts[b], beat_len, cl))
    if templ:
        preset["lh_low"] = int(round(float(np.median(lows))))
        preset["lh_span"] = int(round(float(np.median(spans))))
        preset["arpeggio_share"] = round(arps / len(templ), 3)
        preset["pedal_per_bar"] = round(pedal / nbars, 3)
        preset["lh_templates"] = [[{"beat_frac": f, "chord_tone": t, "octave": o} for f, t, o in tpl]
                                  for tpl in cluster_templates(templ)]
    return preset


def main(argv):
    if len(argv) != 3:
        print("usage: python cover_style.py <notes.json> <out_preset.json>")
        return 2
    data = json.load(open(argv[1]))
    if isinstance(data, list):
        data = {"notes": data}
    name = re.sub(r"\.json$", "", argv[2].replace("\\", "/").split("/")[-1])
    p = learn(data.get("notes", []), data.get("beats", []), data.get("chords", []), name=name)
    json.dump(p, open(argv[2], "w"), indent=2)
    print(json.dumps({k: v for k, v in p.items() if k != "lh_templates"}), "templates:", len(p["lh_templates"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
