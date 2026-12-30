#!/usr/bin/env python3
"""Draws the README's figures into docs/images/ from the app's own functions, the prebuilt songs and tests/reports.

  .venv/bin/python tools/readme_figures.py            all of them, about a minute
  .venv/bin/python tools/readme_figures.py drone bass only these
"""
import json
import os
import re
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
WANTED, sys.argv = sys.argv[1:], sys.argv[:1]   # serve.py reads its port from argv

import librosa  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import facts  # noqa: E402
import listen  # noqa: E402
import serve  # noqa: E402
import style  # noqa: E402

OUT = ROOT / "docs" / "images"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, PALE = "#257de0", "#f47230", "#00b894", "#b6d5f8"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 12, "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.axisbelow": True,
                     "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "savefig.facecolor": "white"})
serve.load_lines_full_jobs()
SONGS = {j["result"]["title"]: j["result"] for j in serve.JOBS.values()}


def stems(title, *names, sr=22050, **kw):
    """The sum of these separated parts of a prebuilt song (all but voice and drums when none is named)."""
    urls = SONGS[title]["stems"]
    y = [librosa.load(ROOT / urls[n].lstrip("/"), sr=sr, mono=True, **kw)[0] for n in names or set(urls) - {"vocals", "drums"}]
    return sum(v[:min(map(len, y))] for v in y)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=170, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def drone_measures(title):
    """What style.hear_texture measures: (title, bass share, voice share, stays, texture)."""
    y = {k: stems(title, k) for k in SONGS[title]["stems"]}
    n = min(map(len, y.values()))
    y = {k: v[:n] for k, v in y.items()}
    mix, rest = sum(y.values()), sum(v for k, v in y.items() if k not in ("vocals", "drums"))
    level = lambda v: float(style._rms(v) / style._rms(mix))
    bass, voice, held = level(y["bass"]), level(y["vocals"]), max(style.stays(rest, 22050), style.stays(mix, 22050))
    return title, bass, voice, held, style.texture_of(bass, voice, level(rest), held)


def drone():
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(drone_measures, [t for t in SONGS if "Jenny" not in t]))   # its file is named by its parts
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    ax.add_patch(plt.Rectangle((-0.03, style.PEDAL), 0.28, 1.05 - style.PEDAL, color=PALE, alpha=0.35, lw=0))
    ax.text(-0.02, 1.03, "one note never leaves,\nand hardly any bass", va="top", color=MUTED, fontsize=10)
    side = {"La Llorona": (-9, 0, "right"), "Fly Me To The Moon": (0, 13, "center"), "B.Y.O.B.": (0, -14, "center"), "Sanson Ki Mala": (-9, 0, "right")}
    for title, bass, voice, held, kind in rows:
        print(f"  {title}: bass {bass:.2f} voice {voice:.2f} stays {held:.2f} {kind}", flush=True)
        yes = kind == "drone"
        dx, dy, ha = side.get(title, (9, 0, "left"))
        ax.plot(bass, held, "o", ms=10, color=BLUE if yes else "white", mec="white" if yes else MUTED, mew=2)
        ax.annotate(title + (f" (voice {voice:.2f})" if yes and bass >= 0.25 else ""), (bass, held), (dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=10, weight="bold" if yes else "normal", color=INK if yes else MUTED)
    ax.set_xlim(-0.03, max(r[1] for r in rows) + 0.12)
    ax.set_ylim(0, 1.05)
    ax.grid(color=GRID, lw=1)
    ax.set_xlabel("bass, as a share of the whole sound")
    ax.set_ylabel("how loud the most faithful note stays")
    dot = lambda **k: plt.Line2D([], [], ls="", marker="o", ms=10, **k)
    ax.legend([dot(color=BLUE), dot(color="white", mec=MUTED, mew=2)], ["called a drone song", "not"], ncols=2, loc="lower left")
    ax.set_title("What makes a drone song")
    save(fig, "drone")


def tuned_drum():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True, layout="constrained")
    for ax, title, what in zip(axes, ("Sanson Ki Mala", "No Surprises"), ("tabla in the bass stem", "a bass guitar")):
        tuned = SONGS[title]["tuning_cents"] / 100
        line = listen.lowest_line(stems(title, "bass"), 22050)
        p, w = np.nan_to_num(line["pitch"]), line["loud"] * np.isfinite(line["pitch"])
        z = (w * np.exp(2j * np.pi * (p - tuned))).sum() / w.sum()   # as in listen.is_drum
        off = ((p - tuned + 0.5) % 1 - 0.5) * 100
        h, edges = np.histogram(off, 20, (-50, 50), weights=w / w.sum() * 100)
        ax.bar(edges[:-1] + 2.5, h, 4.2, color=BLUE)
        ax.axhline(5, color=MUTED, lw=1.5, ls=(0, (6, 4)))
        ax.text(50, 7.4, "spread evenly = 5%", ha="right", va="bottom", color=MUTED, fontsize=10)
        ax.set_title(f"{title}: {what}\n|z| = {abs(z):.2f}, real part {f'{z.real:.2f}'.replace('-', '−')}, so {'a drum' if listen.is_drum(line, tuned) else 'a bass'}")
        ax.set_xlabel("cents away from the nearest semitone")
        ax.grid(axis="y", color=GRID, lw=1)
    axes[0].set_ylabel("share of the sound (%)")
    save(fig, "tuned-drum")


def write_tune():
    title, a, seconds = "La Llorona", 56.0, 9.0
    with tempfile.TemporaryDirectory() as d:
        sf.write(f"{d}/v.wav", stems(title, "vocals", sr=44100, offset=a, duration=seconds), 44100)
        s = listen.follow(f"{d}/v.wav")
    t = np.arange(len(s["pitch"])) / 100
    fig, (ax, low) = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True, height_ratios=[4, 1], layout="constrained")
    notes = listen.write_tune(s["pitch"], s["onset"], s["loud"])
    for i, n in enumerate(notes):
        ax.barh(n["p"], n["d"] - 0.02, 0.7, n["t"] + 0.01, color=PALE, label="written notes" if not i else None)
    ax.plot(t, s["pitch"], color=BLUE, lw=2, solid_capstyle="round", label="the voice, nothing rounded")
    ps = [n["p"] for n in notes]
    ticks = range(min(ps) - 1, max(ps) + 2, 2)
    ax.set_yticks(ticks, [librosa.midi_to_note(p, unicode=True) for p in ticks])
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_title(f"{title}, {a:.0f} s: one voice, kept as a curve and written as notes")
    slip = int(np.nanargmax(s["pitch"]))
    ax.annotate("under 60 ms: too short to be a note", (t[slip], s["pitch"][slip]), (12, -4), textcoords="offset points", va="center", color=MUTED, fontsize=10)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.01), ncols=2)
    low.fill_between(t, s["onset"], color=ORANGE, alpha=0.12, lw=0)
    low.plot(t, s["onset"], color=ORANGE, lw=1.5)
    low.set_title("how strongly a new sound starts: high makes moving to another note cheap", weight="normal", fontsize=11)
    low.set_yticks([0, 1])
    low.set_xlabel("seconds")
    low.set_xlim(0, seconds)
    save(fig, "write-tune")


def bass():
    title = "No Surprises"
    C, fps = listen.low_sound(stems(title, offset=60, duration=60), 22050)
    C = listen_smooth(C, fps).max(1)
    def moment(t):   # how much louder its own octave or twelfth is than the note that is picked
        k = listen.lowest_in(C[:, t], C.max() * 0.1)
        top = int(C[:, t].argmax())
        return (C[top, t] / C[k, t] if k is not None and k < 20 and top - k in (12, 19, 24) else 0, t, k)
    _, t, k = max(map(moment, range(0, C.shape[1], 5)), key=lambda m: m[0])
    c = C[:, t] / C[:, t].max()
    full = c + 0.5 * (np.r_[c[12:], np.zeros(12)] + np.r_[c[19:], np.zeros(19)])   # as in listen.lowest_in
    x = np.arange(len(c)) + listen.LOWEST
    fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
    ax.bar(x, c, 0.62, color=PALE, label="loudness of each note")
    ax.plot(x, full, color=BLUE, lw=2, label="with half its octave and twelfth added")
    ax.axhline(0.7 * full.max(), color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.text(77.5, 0.7 * full.max() + 0.02, "70% of the highest", ha="right", va="bottom", color=MUTED, fontsize=10)
    ax.plot(x[k], full[k], "o", ms=10, color=BLUE, mec="white", mew=2)
    name = lambda p: librosa.midi_to_note(p, unicode=True)
    ax.annotate(f"picked: {name(x[k])}", (x[k], full[k]), (0, 12), textcoords="offset points", ha="center", weight="bold")
    ax.set_xticks(x[::4], [name(p) for p in x[::4]])
    ax.set_ylim(0, full.max() * 1.18)
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_title(f"{title}, {60 + t / fps:.1f} s: the loudest note is {name(x[c.argmax()])}, the bass is {name(x[k])}")
    ax.set_xlim(x[0] - 1, 78)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncols=2)
    save(fig, "bass")


def listen_smooth(C, fps):
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d(C, max(int(0.12 * fps), 1), axis=2)   # as in listen.lowest_line


def flow():
    title, a, b = "La Llorona", 44, 70
    r = SONGS[title]
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    line = lambda c: (np.arange(len(c["pitch"])) / c["fps"], np.array([np.nan if p is None else p for p in c["pitch"]], float) - r["tuning_cents"] / 100)
    for key, colour, label in (("vocal_line", AQUA, "the singer"), ("flow", BLUE, "the flow guide (made up)")):
        t, p = line(r[key])
        on = (t >= a) & (t <= b)
        ax.plot(t[on], p[on], color=colour, lw=2, label=label)
    lo, hi = ax.get_ylim()
    for i, c in enumerate(c for c in r["chords"] if c["t"] < b and c["t"] + c["d"] > a):
        x0, x1 = max(a, c["t"]), min(b, c["t"] + c["d"])
        ax.axvspan(x0, x1, color=PALE, alpha=0.35 if i % 2 else 0, lw=0)
        if x1 - x0 > 0.8:
            ax.text((x0 + x1) / 2, hi + 0.6, c["name"], ha="center", weight="bold")
    ax.set_ylim(lo, hi + 2)
    ax.set_xlim(a, b)
    ticks = range(int(np.ceil(lo)), int(hi) + 1, 2)
    ax.set_yticks(ticks, [librosa.midi_to_note(p, unicode=True) for p in ticks])
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_xlabel("seconds")
    ax.set_title(f"{title}: the flow guide slides from chord to chord and agrees with the tune")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncols=2)
    save(fig, "flow")


def form():
    title = "No Surprises"
    r = SONGS[title]
    mix = next((ROOT / r["stems"]["vocals"].lstrip("/")).parents[i] / "mix.wav" for i in range(4) if ((ROOT / r["stems"]["vocals"].lstrip("/")).parents[i] / "mix.wav").exists())
    X, at, _ = facts._bar_features(mix, r["downbeats"])
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.6, 5.6), layout="constrained")
    im = ax.imshow(np.clip(X @ X.T, 0, 1), cmap=BLUES, vmin=0, vmax=1, interpolation="nearest")
    cuts = [int(np.searchsorted(at, s["t"] - 0.1)) for s in r["sections"]] + [len(at)]
    for i, (s, x0, x1) in enumerate(zip(r["sections"], cuts, cuts[1:])):
        ax.text((x0 + x1) / 2 - 0.5, -2, s["label"], ha="center", weight="bold")
        if i:
            ax.axvline(x0 - 0.5, color=ORANGE, lw=1.5)
            ax.axhline(x0 - 0.5, color=ORANGE, lw=1.5)
    ax.set_xlabel("bar")
    ax.set_ylabel("bar")
    ax.set_title(f"{title}: which bars sound alike, and the parts found", pad=26)
    ax.spines[:].set_visible(False)
    fig.colorbar(im, shrink=0.6, label="alike", ticks=[0, 0.5, 1], format="%g").outline.set_visible(False)
    save(fig, "form")


METRICS = {"beat_f": "beats", "downbeat_f": "first beats of bars", "meter_correct": "meter", "chord_majmin": "chords, major or minor",
           "chord_sevenths": "chords with sevenths", "bass_note_f1": "bass notes", "melody_note_f1": "melody notes", "all_note_f1": "every note",
           "instrument_note_f1": "every note, right instrument", "section_boundary_hit": "where parts change", "sama_f": "sama (first beat of the tala)",
           "tala_top1": "tala", "raga_top3": "raga in the top 3"}


def same_songs():
    """{style: {metric: (before, after, recordings)}}, only from recordings that both reports measured."""
    def load(name):
        rows = json.loads((ROOT / "tests" / "reports" / name).read_text())
        return {(m[1], x["metric"]): x["value"] for x in rows if (m := re.search(r"\[(.*)\]", x["test"]))}
    a, b, out = load("baseline-before-ds.json"), load("after-benchmark.json"), defaultdict(lambda: defaultdict(list))
    for song, metric in sorted(set(a) & set(b)):
        out[song.split("|")[0]][metric].append((a[song, metric], b[song, metric]))
    return {s: {m: (*np.mean(v, axis=0), len(v)) for m, v in ms.items()} for s, ms in out.items()}


def accuracy():
    data = same_songs()
    names = {"western": "Western pop and rock", "jazzpop": "Jazz", "classical": "Western classical", "indian-classical": "Indian classical"}
    rows = {s: [(METRICS[m], *data[s][m]) for m in METRICS if m in data[s]] for s in names}
    fig, axes = plt.subplots(4, 1, figsize=(9, 10.4), sharex=True, height_ratios=[len(v) + 0.8 for v in rows.values()], layout="constrained")
    for ax, (s, items) in zip(axes, rows.items()):
        for i, (label, before, after, n) in enumerate(items):
            ax.plot([before, after], [i, i], color=PALE, lw=4, solid_capstyle="round", zorder=1)
            ax.plot(before, i, "o", ms=9, color="white", mec=MUTED, mew=2, zorder=2)
            ax.plot(after, i, "o", ms=10, color=BLUE, mec="white", mew=1.5, zorder=3)
            ax.text(1.06, i, f"{after:.2f}", va="center", weight="bold")
            ax.text(1.16, i, f"was {before:.2f}, n = {n}", va="center", color=MUTED, fontsize=10)
        ax.set_yticks(range(len(items)), [x[0] for x in items])
        ax.set_ylim(len(items) - 0.4, -0.6)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.grid(axis="x", color=GRID, lw=1)
        ax.spines["left"].set_visible(False)
        ax.set_title(names[s])
    dot = lambda **k: plt.Line2D([], [], ls="", marker="o", **k)
    axes[0].legend([dot(ms=9, color="white", mec=MUTED, mew=2), dot(ms=10, color=BLUE)], ["before", "after"], ncols=2, loc="lower right", bbox_to_anchor=(1, 1))
    axes[-1].set_xlabel("score, 1 is perfect. The same recordings before and after; n = how many")
    save(fig, "accuracy")


FIGURES = {f.__name__.replace("_", "-"): f for f in (drone, tuned_drum, write_tune, bass, flow, form, accuracy)}


def draw(name):
    FIGURES[name]()
    return name


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    names = WANTED or list(FIGURES)
    with ProcessPoolExecutor(3) as pool:   # shortcut: 3 at once keeps the audio in memory well under 16 GB
        for done in pool.map(draw, [n for n in names if n != "drone"]):
            print("drew", done, flush=True)
    if "drone" in names:   # last and from here: it measures three songs at once itself
        print("drew", draw("drone"), flush=True)
