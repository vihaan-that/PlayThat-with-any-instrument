"""Does what was written down sound like the song? No labels needed: play the five parts back as plain tones, and
compare the spectrum with the recording's (tuning kept, so a flat recording stays flat).

    .venv/bin/pytest --ignore=.env tests/test_psd_fidelity.py              made-up sounds, seconds
    .venv/bin/pytest --ignore=.env tests/test_psd_fidelity.py -m real      every song in jobs/six-check, about a minute

Real music never matches plain tones fully (drums, reverb, distortion), so a score means something only next to the
same parts played a tritone off: that is the bar each score has to clear."""
import json
from pathlib import Path

import numpy as np
import pytest

import facts
import listen
import pipeline

ROOT = Path(__file__).parent.parent
SR, HOP, BINS = 22050, 2048, 216          # 36 bins to the octave, C1 to C7, 93 ms a frame
SONGS = sorted((ROOT / "jobs" / "six-check").glob("*.json"))


def picture(y, harmonic=False):
    import librosa
    y = librosa.effects.harmonic(np.asarray(y, np.float32)) if harmonic else np.asarray(y, np.float32)
    return np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C1"), n_bins=BINS, bins_per_octave=36))


def tones(notes, n, shift=0.0):
    """Notes [{t, d, p}] as tones with soft 2nd and 3rd harmonics; `shift` in semitones."""
    y = np.zeros(n)
    for x in notes:
        a, b = max(int(x["t"] * SR), 0), min(int((x["t"] + x["d"]) * SR), n)
        if b - a < 64:
            continue
        w = 2 * np.pi * 440 * 2 ** ((x["p"] + shift - 69) / 12) * np.arange(b - a) / SR
        edge = np.minimum(1, np.minimum(np.arange(b - a), np.arange(b - a)[::-1]) / 220)
        y[a:b] += edge * (np.sin(w) + 0.4 * np.sin(2 * w) + 0.15 * np.sin(3 * w)) * x.get("a", 0.7) * 0.3
    return y


def parts(res, n, wrong=0):
    """{bass, vocal, chord} as sound, at the recording's own tuning. `wrong` moves them by that many semitones."""
    shift = res.get("tuning_cents", 0) / 100 + wrong
    start = res["vocal_line"]["t"]
    at = lambda notes: [{**x, "t": x["t"] - start} for x in notes]
    chord = [{"t": c["t"], "d": c["d"], "p": 48 + (root + i) % 12 + 12 * o} for c in res["chords"] if c["name"] != "N"
             for root, tones_ in [pipeline.chord_tones(c["name"])] for i in tones_ for o in (0, 1)]
    curve = np.repeat([np.nan if p is None else p + wrong for p in res["vocal_line"]["pitch"]], 4)
    sung = listen.hum({"pitch": curve, "loud": np.isfinite(curve) * 0.5}, SR)[:n] if len(curve) else np.zeros(n)
    return {"bass": tones(at(res["layers"].get("bass", {}).get("notes", [])), n, shift),
            "vocal": np.pad(sung, (0, n - len(sung))), "chord": tones(at(chord), n, shift)}


def cosine(real, made, lo=0, hi=BINS, fold=False):
    """(how alike the two spectra are in the frames where the made one sounds, share of the loud frames it covers)"""
    A, B = real[lo:hi], made[lo:hi]
    if fold:                                                 # pitch classes: a chord may be played in any octave
        A, B = (np.stack([X[k::36].sum(0) for k in range(36)]) for X in (A, B))
    n = min(A.shape[1], B.shape[1])
    A, B = (np.log1p(20 * X[:, :n] / (np.percentile(X, 99.5) + 1e-9)) for X in (A, B))
    on, loud = B.sum(0) > 0.05 * B.sum(0).max(), A.sum(0) > 0.2 * np.percentile(A.sum(0), 95)
    if not (on & loud).any():
        return 0.0, 0.0
    same = (A * B).sum(0) / (np.linalg.norm(A, axis=0) * np.linalg.norm(B, axis=0) + 1e-9)
    return float(same[on & loud].mean()), float((on & loud).sum() / loud.sum())


def fidelity(mix, vocals, res, wrong=0, low=None):
    """The four scores of a result against its recording, and the two pictures for the plot. `low` = what the bass is
    compared with, when that is not the whole recording."""
    bins = lambda hz: int(round(36 * np.log2(hz / 32.703)))
    song, voice, made = picture(mix, True), picture(vocals, True), parts(res, len(mix), wrong)
    P = {k: picture(v) for k, v in made.items()}
    whole = picture(sum(made.values()))
    level = np.sqrt((song ** 2).sum(0))
    quiet = level < 0.05 * np.percentile(level, 95)
    n = min(len(quiet), whole.shape[1])
    energy = (whole[:, :n] ** 2).sum(0)
    out = {}
    for k, real, lo, hi, fold in (("bass", song if low is None else picture(low, True), 0, bins(200), False), ("vocal", voice, 0, BINS, False),
                                  ("chord", song, bins(130), bins(2000), True)):
        out[f"{k}_psd_cos"], out[f"{k}_cover"] = cosine(real, P[k], lo, hi, fold)
    out["silence_fp"] = float(energy[quiet[:n]].sum() / (energy.sum() + 1e-9))
    return out, song, whole


def plot(song, made, path, title):
    """Blue = in the recording but not written down, red = written down but not in the recording. Under 95 KB."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = min(song.shape[1], made.shape[1])
    shade = lambda X: np.clip(1 + 20 * np.log10(X[:, :n] / (np.percentile(X, 99.8) + 1e-9) + 1e-6) / 40, 0, 1)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.imshow(shade(song) - shade(made), origin="lower", aspect="auto", cmap="RdBu", vmin=-1, vmax=1,
              extent=(0, n * HOP / SR, 0, BINS))
    ax.set_yticks(range(0, BINS, 36), [f"C{i + 1}" for i in range(6)])
    ax.set_xlabel("seconds")
    ax.set_title(f"{title}: blue = missed, red = not in the recording")
    path.parent.mkdir(parents=True, exist_ok=True)
    for quality in (80, 60, 40, 25):
        fig.savefig(path, dpi=100, bbox_inches="tight", pil_kwargs={"quality": quality})
        if path.stat().st_size < 95_000:
            break
    plt.close(fig)


# ------------------------------------------------------------------------------ made-up sounds
def _song(cents=-36.0):
    """Eight seconds in C minor, 36 cents flat, with a silent half-second at the end, and its true transcription."""
    names = ["Cm", "Ab", "Eb", "Bb"]
    chords = [{"t": 2.0 * i, "d": 2.0 if i < 3 else 1.5, "name": c} for i, c in enumerate(names)]
    bass = [{"t": c["t"], "d": c["d"], "p": p} for c, p in zip(chords, (36, 32, 39, 34))]
    tune = np.repeat([72, 75, 79, 77, 75, 74, 70, 72], 25).astype(float) + cents / 100
    tune[188:] = np.nan
    res = {"tuning_cents": cents, "key": "C minor", "chords": chords, "layers": {"bass": {"notes": bass}},
           "vocal_line": {"fps": 25, "t": 0.0, "pitch": [None if np.isnan(p) else p for p in tune]}}
    p = parts(res, SR * 8)
    return p["vocal"] + p["bass"] + p["chord"], p["vocal"], res


@pytest.mark.unit
def test_a_true_transcription_matches_and_each_mistake_shows_in_its_own_score():
    import copy
    mix, voice, res = _song()
    good, *_ = fidelity(mix, voice, res)
    assert good["vocal_psd_cos"] > 0.9 and good["chord_psd_cos"] > 0.8 and good["bass_psd_cos"] > 0.7
    assert good["silence_fp"] < 0.02 and min(good[k] for k in ("bass_cover", "vocal_cover", "chord_cover")) > 0.9

    def broken(change):
        bad = copy.deepcopy(res)
        change(bad)
        return fidelity(mix, voice, bad)[0]
    octave = broken(lambda r: [n.update(p=n["p"] + 12) for n in r["layers"]["bass"]["notes"]])
    assert octave["bass_psd_cos"] < good["bass_psd_cos"] - 0.1 and octave["chord_psd_cos"] == good["chord_psd_cos"]
    chord = broken(lambda r: [c.update(name="F#") for c in r["chords"]])
    assert chord["chord_psd_cos"] < good["chord_psd_cos"] - 0.2
    tuned = broken(lambda r: r.update(tuning_cents=36))                        # sharp instead of flat
    assert tuned["chord_psd_cos"] < good["chord_psd_cos"] - 0.1
    late = broken(lambda r: r["layers"]["bass"]["notes"].append({"t": 7.55, "d": 0.45, "p": 36}))
    assert late["silence_fp"] > good["silence_fp"] + 0.005


@pytest.mark.unit
def test_the_plot_stays_small(tmp_path):
    noise = np.random.default_rng(0).random((BINS, 640))
    plot(noise, noise[:, ::-1], tmp_path / "p.jpg", "noise")
    assert 5_000 < (tmp_path / "p.jpg").stat().st_size < 95_000


# ------------------------------------------------------------------------------ real songs
@pytest.mark.real
@pytest.mark.parametrize("path", SONGS or [None], ids=lambda p: p.stem if p else "none")
def test_the_song_played_back(path, scores):
    if path is None:
        pytest.skip("no results in jobs/six-check: run the app on a song and save its result there as <name>.json")
    import librosa
    res = json.loads(path.read_text())
    find = lambda k: str(ROOT / res["stems"][k].lstrip("/"))
    stems = {k: librosa.load(find(k), sr=SR, mono=True)[0] for k in res["stems"]}
    n = min(map(len, stems.values()))
    mix = sum(v[:n] for v in stems.values())
    # Sanson Ki Mala: below 200 Hz the recording is mostly tabla, which the app leaves out of the bass on purpose
    low = sum(stems[k][:n] for k in ("guitar", "piano", "other")) if res["layers"].get("bass", {}).get("drum") else None
    got, song, made = fidelity(mix, stems["vocals"][:n], res, low=low)
    off, *_ = fidelity(mix, stems["vocals"][:n], res, wrong=6, low=low)
    plot(song, made, ROOT / "tests" / "reports" / "plots" / f"psd_diff_{path.stem}.jpg", path.stem.replace("_", " "))
    for k, v in got.items():
        scores(k, v)
    print(f"\nPSD {path.stem:16s}" + " | ".join(f"{k} {got[k + '_psd_cos']:.2f} (a tritone off {off[k + '_psd_cos']:.2f}), "
          f"covers {got[k + '_cover']:.0%}" for k in ("bass", "vocal", "chord")) + f" | in silence {got['silence_fp']:.1%}")
    assert got["silence_fp"] < 0.05
    for k in ("bass", "vocal", "chord"):
        assert got[k + "_cover"] > 0, f"nothing written down for {k}"
        assert got[k + "_psd_cos"] > off[k + "_psd_cos"], f"{k}: the wrong notes match the recording better"
