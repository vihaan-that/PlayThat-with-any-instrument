"""Module 1 of the ear: pulse and song map.

It works in the order a musician does: feel the beat, keep a steady count, hear the big blocks
(facts.sections), then notice the round that repeats inside each block.

    listen(wav) -> {tempo, pulse, beats, downbeats, sections}

A section with loop_bars=6, times=5 is "6 bars, played five times": it only needs learning once.
"""
from __future__ import annotations

import numpy as np

import facts

SR, HOP, STEPS = 22050, 512, 4   # STEPS = slices per bar, so the order of the chords inside a bar counts


# ------------------------------------------------------------------------------ pulse
def pulse(beats, downbeats) -> dict:
    """What you would say after clapping along: the speed, how steady it is, and where you lost it."""
    b = np.asarray(beats, float)
    if len(b) < 4:
        return {"bpm": 0.0, "alt_bpm": [], "steady": 0.0, "bar_beats": 4, "doubtful": []}
    gap = np.diff(b)
    mid = float(np.median(gap))
    # each gap against its neighbourhood: a song that slowly speeds up is still a steady clap
    local = np.array([np.median(gap[max(0, i - 4):i + 5]) for i in range(len(gap))])
    off = np.abs(gap - local) > 0.15 * local
    d = np.asarray(downbeats, float)
    counts = np.array([np.sum((b >= x - mid / 4) & (b < y - mid / 4)) for x, y in zip(d[:-1], d[1:])], int)
    bar_beats = int(np.bincount(counts).argmax()) if len(counts) else 4
    doubtful = [float(t) for t in b[:-1][off]] + [float(t) for t, c in zip(d[:-1], counts) if c != bar_beats]
    bpm = 60 / float(np.mean(gap[np.abs(gap - mid) < 0.15 * mid]))   # one gap is only heard to 1/50 s
    return {"bpm": round(bpm, 1), "alt_bpm": [round(bpm / 2, 1), round(bpm * 2, 1)],
            "steady": round(float(1 - off.mean()), 2), "bar_beats": bar_beats,
            "doubtful": sorted({round(t, 2) for t in doubtful})}


def one_speed(beats, bars):
    """Keep one count through the song: where the clapping drops to half speed or jumps to double,
    go back to the speed used for most of the song. Any other change of tempo is left alone.
    -> (beats, bars, whether it flipped)"""
    b, d = np.asarray(beats, float), np.asarray(bars, float)
    if len(b) < 16 or len(d) < 4:
        return b, d, False
    gap = np.diff(b)
    local = np.array([np.median(gap[max(0, i - 4):i + 5]) for i in range(len(gap))])
    order = np.argsort(local)
    usual = float(local[order][np.searchsorted(np.cumsum(gap[order]), gap.sum() / 2)])   # by time, not by count
    ratio = local / usual
    slow, fast = (ratio > 1.8) & (ratio < 2.2), (ratio > 0.45) & (ratio < 0.56)
    if slow.sum() + fast.sum() < 8:
        return b, d, False
    bar_of = np.searchsorted(d, b + usual / 8) - 1      # which bar each beat is in, and its place there
    place = np.arange(len(b)) - np.searchsorted(b, d[np.maximum(bar_of, 0)] - usual / 8)
    keep = ~(np.append(fast, fast[-1]) & (place % 2 == 1))
    b2 = np.sort(np.r_[b[keep], (b[:-1] + gap / 2)[slow]])
    count_in = lambda x, y: int(np.sum((b2 >= x - usual / 4) & (b2 < y - usual / 4)))
    sizes = [count_in(x, y) for x, y in zip(d[:-1], d[1:])]
    usual_bar = int(np.bincount(sizes, weights=np.diff(d)).argmax())   # by time again
    d2, i = [], 0
    while i < len(d):
        d2.append(d[i])
        n = sizes[i] if i < len(sizes) else 0
        if n == 2 * usual_bar:                         # one slow bar is two bars at the usual speed
            d2.append(b2[np.searchsorted(b2, d[i] - usual / 4) + usual_bar])
        elif 2 * n == usual_bar and i + 1 < len(sizes) and sizes[i + 1] == n:
            i += 1                                     # two fast bars are one
        i += 1
    return b2, np.array(d2), True


def keep_clapping(beats, start: float, seconds: float, memory: int = 8) -> list[float]:
    """The mute test: having heard only the beats before `start`, where would you clap next?"""
    b = np.asarray(beats, float)
    b = b[b < start][-memory:]
    if len(b) < 2:
        return []
    step, first = np.polyfit(np.arange(len(b)), b, 1)
    k = np.arange(len(b), len(b) + int(seconds / step) + 2)
    return [float(t) for t in first + step * k if start <= t < start + seconds]


# ------------------------------------------------------------------------------ hearing each bar
def hear_bars(wav, downbeats):
    """-> (notes [bars x STEPS x 12], bar times incl. the end)"""
    import librosa
    y, _ = librosa.load(str(wav), sr=SR, mono=True)
    dur = len(y) / SR
    t = [float(x) for x in downbeats if 0 <= x < dur]
    if len(t) < 2:
        return np.zeros((0, STEPS, 12)), np.array(t + [dur])
    if dur - t[-1] < 0.5 * float(np.median(np.diff(t))):   # a last scrap of a bar is not a bar
        t = t[:-1]
    t = np.array(t + [min(dur, t[-1] + float(np.median(np.diff(t))))])
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP)
    fr = lambda s: int(round(s * SR / HOP))

    def mean(X, a, b):
        i = min(fr(a), X.shape[1] - 1)
        return X[:, i:max(i + 1, fr(b))].mean(1)
    N = np.array([[mean(chroma, a + (b - a) * s / STEPS, a + (b - a) * (s + 1) / STEPS) for s in range(STEPS)]
                  for a, b in zip(t[:-1], t[1:])])
    return N, t


def alike(N) -> np.ndarray:
    """Bar-by-bar likeness 0..1: the same notes in the same order."""
    X = (N - N.mean(axis=(0, 1))).reshape(len(N), -1)   # what every bar shares (the key) is not a clue
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    return np.clip(X @ X.T, 0, 1)


# ------------------------------------------------------------------------------ the tune
def write_tune(pitch, onset, loud, change=10.0, new_sound=1.2, shortest=6) -> list[dict]:
    """Follow one voice and write down its notes. 10 ms steps: `pitch` in midi (nan = silent),
    `onset` = how strongly a new sound starts, `loud` 0..1.
    Like a listener, it stays on a note through slides and wobble, and moves on only when the new
    pitch holds; moving is easier where a new syllable starts.
    The three settings were tuned on 8 solo singers (tests/test_unit_listen.py)."""
    pitch, onset = np.asarray(pitch, float), np.asarray(onset, float)
    sung = np.isfinite(pitch) & (np.asarray(loud) > 0.05)
    if not sung.any():
        return []
    tuning = np.angle(np.exp(2j * np.pi * pitch[sung]).sum()) / (2 * np.pi)   # singers drift off concert pitch
    x = np.where(sung, pitch - tuning, 0)
    steps = np.arange(int(x[sung].min()) - 1, int(x[sung].max()) + 2)
    K, T = len(steps), len(x)                            # state K = silence
    miss = np.empty((T, K + 1))
    miss[:, :K] = np.where(sung[:, None], np.minimum(np.abs(x[:, None] - steps), 2.0), 1.2)
    miss[:, K] = np.where(sung, 1.2, 0)
    cost, came = miss[0].copy(), np.zeros((T, K + 1), int)
    for t in range(1, T):
        j = int(cost.argmin())
        move = cost[j] + change / (1 + 3 * onset[t])
        came[t] = np.where(move < cost, j, np.arange(K + 1))
        cost = np.minimum(cost, move) + miss[t]
    path = np.empty(T, int)
    path[-1] = cost.argmin()
    for t in range(T - 1, 0, -1):
        path[t - 1] = came[t, path[t]]
    from scipy.signal import find_peaks
    again = set(find_peaks(onset, height=new_sound, distance=8)[0])   # the same note, sung again
    notes, a = [], 0
    for t in range(1, T + 1):
        if t == T or path[t] != path[t - 1] or (t in again and t - a >= shortest):
            if path[a] < K and t - a >= shortest:
                notes.append({"t": round(a / 100, 3), "d": round((t - a) / 100, 3),
                              "p": int(round(steps[path[a]] + tuning))})
            a = t
    return notes


BASS_LOW, ONE_NOTE = 30, 0.7   # Hz; share of the sound: keeps 79% of labelled guitar solos, 31% of strumming


def alone(y, sr, f0) -> np.ndarray:
    """0..1 per 10 ms: how much of the sound belongs to the followed pitch and its overtones.
    Low means other notes are sounding too, so one line cannot be the whole story."""
    import librosa
    P = np.abs(librosa.stft(y, n_fft=2048, hop_length=sr // 100)) ** 2
    bin_hz, top = sr / 2048, int(4000 * 2048 / sr)
    share = np.zeros(min(len(f0), P.shape[1]))
    for t in np.flatnonzero(f0[:len(share)] > 0):
        at = np.rint(np.arange(1, int(4000 / f0[t]) + 1) * f0[t] / bin_hz).astype(int)
        near = np.unique(np.clip(at[:, None] + np.arange(-1, 2), 0, top))
        share[t] = P[near, t].sum() / (P[:top + 1, t].sum() + 1e-9)
    return np.convolve(share, np.ones(25) / 25, "same")


def follow(voice, low=60) -> dict:
    """One sung or played line as a signal, nothing rounded to a note: every 10 ms its `pitch` in
    midi (nan = silent), `loud`ness 0..1, `onset`, how strongly a new sound starts, and `clear`,
    whether it is the only note sounding (for guitar, keys and the like: breath and echo make a
    lone singer fail it). `low` = lowest pitch in Hz (BASS_LOW for a bass)."""
    import librosa
    import indian
    y, sr = librosa.load(str(voice), sr=16000, mono=True)
    _, f0 = indian._fallback_pitch(voice, low)
    share = alone(y, sr, f0)
    S = np.log1p(100 * librosa.feature.melspectrogram(y=y, sr=sr, hop_length=160, n_fft=512, n_mels=64))
    onset = np.r_[0, 0, np.maximum(S[:, 2:] - S[:, :-2], 0).mean(0)]
    loud = librosa.feature.rms(y=y, frame_length=512, hop_length=160)[0]
    n = min(len(f0), len(onset), len(loud), len(share))
    norm = lambda v: v[:n] / (np.percentile(v, 95) + 1e-9)
    pitch = np.where(f0[:n] > 0, 69 + 12 * np.log2(np.maximum(f0[:n], 1) / 440), np.nan)
    return {"pitch": np.where(norm(loud) > 0.05, pitch, np.nan), "loud": np.minimum(norm(loud), 1.5), "onset": norm(onset),
            "clear": share[:n] > ONE_NOTE}


def tune(voice) -> list[dict]:
    """The notes of one sung or played line, from a recording of that line alone."""
    s = follow(voice)
    return write_tune(s["pitch"], s["onset"], s["loud"])


def hum(line: dict, sr: int = 44100) -> np.ndarray:
    """Sing a followed line back as one unbroken tone, with its slides and swells."""
    p, loud = np.asarray(line["pitch"], float), np.asarray(line["loud"], float)
    on = np.isfinite(p)
    if not on.any():
        return np.zeros(len(p) * sr // 100)
    at, i = np.arange(len(p) * sr // 100) * 100 / sr, np.arange(len(p))
    phase = 2 * np.pi * np.cumsum(440 * 2 ** ((np.interp(at, i[on], p[on]) - 69) / 12)) / sr
    soft = np.convolve(np.where(on, loud, 0), np.ones(3) / 3, "same")   # 30 ms fades, so no clicks
    return np.interp(at, i, soft) * (np.sin(phase) + 0.4 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)) / 1.55


def pad(held, n: int, sr: int, tuning=0.0) -> np.ndarray:
    """`n` samples of soft held notes, `held` = [(start, seconds, [midi, ...])]. After the strike a note settles at half
    its level and swells a little every 6 s; it never dies away, however long the chord."""
    y, tail = np.zeros(n), int(0.06 * sr)
    for t, d, notes in held:
        a = max(int(t * sr), 0)
        b = min(n, int((t + d) * sr) + tail)                     # rings into the next chord, so no gap between them
        if b <= a:
            continue
        x = np.arange(b - a) / sr
        env = np.minimum(1, x / 0.04) * np.minimum(1, (b - a - 1 - np.arange(b - a)) / tail)
        env *= (0.5 + 0.5 * np.exp(-0.8 * x)) * (1 + 0.15 * np.sin(2 * np.pi * x / 6))
        for p in notes:
            f = 2 * np.pi * 440 * 2 ** ((p + tuning - 69) / 12) * x
            y[a:b] += env * (np.sin(f) + 0.3 * np.sin(2 * f) + 0.1 * np.sin(3 * f)) / len(notes)
    return y


# ------------------------------------------------------------------------------ the bass
# "Bass" here is the underlying tone, whoever plays it: a bass guitar, a left hand, a drone.
LOWEST, HIGHEST = 26, 60   # midi D1 to middle C: above that it is no bass, whoever plays


def low_sound(y, sr):
    """(picture [66 notes x 3 x time] of the sound from LOWEST up, frames per second)"""
    import librosa
    z = librosa.resample(np.asarray(y, np.float32), orig_sr=sr, target_sr=11025)
    C = np.abs(librosa.cqt(z, sr=11025, hop_length=256, fmin=librosa.midi_to_hz(LOWEST - 1 / 3), n_bins=198,
                           bins_per_octave=36, filter_scale=0.7))
    return C.reshape(66, 3, -1), 11025 / 256


def lowest_in(c, loud, strong=0.7, overtones=0.5) -> int | None:
    """The lowest held note in one moment of `low_sound` (loudest of each note's 3 bins), as an index.
    `strong` and `overtones` were tuned on 6 bands, 4 piano and 3 guitar recordings."""
    if c.max() <= loud:
        return None
    c = c / c.max()
    c = np.where(np.logical_and.accumulate(np.r_[c[:-1] >= c[1:], False]), 0, c)   # falling away from the edge: rumble
    full = c + overtones * (np.r_[c[12:], np.zeros(12)] + np.r_[c[19:], np.zeros(19)])
    peak = (c >= np.r_[0, c[:-1]]) & (c >= np.r_[c[1:], 0]) & (c > 0.08) & (full > strong * full.max())
    return int(np.flatnonzero(peak)[0]) if peak.any() else None


def is_drum(line, tuned=0.0, strong=True) -> bool:
    """Is the voice in the bass stem (its lowest_line) a tuned drum? A bass plays the song's own semitones (`tuned` =
    how many semitones the recording is off concert pitch); a tabla or mridangam rings and slides between them. So does
    a loose walking bass now and then, but a `strong` drum also stays within a few semitones.
    Right on 8 tabla and mridangam songs and 17 with a bass; Fly Me To The Moon and the 8 drums set the numbers."""
    p, w = np.nan_to_num(line["pitch"]), np.asarray(line["loud"]) * np.isfinite(line["pitch"])
    if not w.sum():
        return False
    z = (w * np.exp(2j * np.pi * (p - tuned))).sum() / w.sum()       # 1 = every note on a semitone, 0 = anywhere
    if z.real >= 0.18 or abs(z) >= 0.6:
        return False
    notes = np.bincount(np.round(p).astype(int), weights=w)
    return not strong or bool(np.convolve(notes, np.ones(5)).max() >= 0.75 * w.sum())


def drum_below(bass, rest, sr, tuned=0.0, has_bass=True) -> bool:
    """`is_drum` for a song: from its bass stem, or, when no bass is there, from the lowest line of the `rest`, where a
    mridangam leaks but a lone guitar's low strings sit on the semitones. Judging the noise in an empty bass stem called
    6 lone guitars a drum; this way 4 of 4 tablas and mridangams and none of 18 other songs."""
    return is_drum(lowest_line(bass if has_bass else rest, sr), tuned, has_bass)


def lowest_tones(y, sr, beats) -> np.ndarray:
    """The lowest held note in each beat, in midi (nan = none). `y` = the music without drums or voice."""
    C, fps = low_sound(y, sr)
    C = C.max(1)
    at = (np.asarray(beats, float) * fps).astype(int)
    out = np.full(max(len(at) - 1, 0), np.nan)
    for i, (a, b) in enumerate(zip(at[:-1], at[1:])):
        c = C[:, a:max(b, a + 1)]
        k = lowest_in(c.mean(1), C.max() * 0.02) if c.shape[1] else None
        if k is not None:
            out[i] = LOWEST + k
    return out


def lowest_line(y, sr) -> dict:
    """The same tone as an unbroken signal: `pitch` in midi, slides kept (nan = none), and `loud`ness
    0..1, `fps` times a second."""
    from scipy.ndimage import median_filter, uniform_filter1d
    C, fps = low_sound(y, sr)
    C = uniform_filter1d(C, max(int(0.12 * fps), 1), axis=2)     # a tone, not a click
    top, flat = C.max(1), C.reshape(198, -1)
    pitch, loud = np.full(C.shape[2], np.nan), np.zeros(C.shape[2])
    for t in range(C.shape[2]):
        k = lowest_in(top[:, t], top.max() * 0.02)
        if k is None or LOWEST + k > HIGHEST:
            continue
        i = 3 * k + int(C[k, :, t].argmax())
        l, m, r = np.log(flat[[max(i - 1, 0), i, min(i + 1, 197)], t] + 1e-9)
        lean = 0.5 * (l - r) / (l - 2 * m + r) if l - 2 * m + r < 0 else 0.0   # the peak between two bins
        pitch[t], loud[t] = LOWEST + (i - 1 + np.clip(lean, -0.5, 0.5)) / 3, flat[i, t]
    held = np.where(np.isfinite(pitch), pitch, 0)
    held = median_filter(held, 9)                                # drop flickers under 0.1 s
    return {"pitch": np.where(held > 0, held, np.nan), "loud": np.minimum(loud / (np.percentile(loud, 95) + 1e-9), 1), "fps": fps}


def lead_line(y, sr) -> dict:
    """The one line that stands out in the music without voice and drums, whatever plays it: `pitch` in midi
    (nan = none) and `loud`ness 0..1, `fps` times a second. For the stretches where nobody sings.
    shortcut: the right note 0.59 of the time on 5 piano songs and 0.55 on 1 band; a trained melody model would beat it."""
    import librosa
    z = librosa.effects.harmonic(librosa.resample(np.asarray(y, np.float32), orig_sr=sr, target_sr=11025))
    low, n = 55, 34                                              # G3..E6
    C = np.abs(librosa.cqt(z, sr=11025, hop_length=512, fmin=librosa.midi_to_hz(low), n_bins=n + 12, bins_per_octave=12,
                           tuning=float(librosa.estimate_tuning(y=z, sr=11025))))
    own = C[:n]
    clear = own + 0.5 * C[12:]                                   # a note brings its octave with it
    fits = np.sqrt(clear / (clear.max(0) + 1e-9)) + 0.02 * np.arange(n)[:, None]     # a tune sits on top
    path = cheapest_path(fits.T, np.full(C.shape[1], 0.6))
    loud = own[path, np.arange(len(path))]
    top = np.percentile(loud, 95) + 1e-9
    return {"pitch": np.where(loud > 0.1 * top, low + path, np.nan), "loud": np.minimum(loud / top, 1), "fps": 11025 / 512}


ONE_VOICE = 0.6     # share of a stretch with one note alone: Nagumomu's held violin line 0.63-1.0, five pop songs 0.22-0.35, a picked guitar 0.51


def nobody_sings(sung) -> np.ndarray:
    """Yes/no for each 10 ms of the singer's pitch: a breath between two lines is still the singer's."""
    voiced, at = np.flatnonzero(np.isfinite(sung)) / 100, np.arange(len(sung)) / 100
    i = np.searchsorted(voiced, at)
    since, until = at - np.r_[-9, voiced][i], np.r_[voiced, 9 + len(sung) / 100][i] - at
    return (since > 0.75) & (until > 0.25) & (since + until > 1.5)


def phrases(on, loud, gap=0.24, least=0.4, longest=10.0) -> list[dict]:
    """The phrases of a tune [{t, d}], whoever carries it: `on` = it sounds, `loud` = how loudly, 100 a second. A rest of
    `gap` seconds ends a phrase. Echo can hide the rests, so one longer than `longest` is cut at its deepest dip too, if
    the sound there drops below a third of its usual level."""
    from scipy.ndimage import uniform_filter1d
    edge = np.flatnonzero(np.diff(np.r_[0, np.asarray(on, bool).astype(int), 0]))
    runs: list[list[int]] = []
    for a, b in zip(edge[::2], edge[1::2]):
        if runs and a - runs[-1][1] < gap * 100:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    soft, todo, out = uniform_filter1d(np.asarray(loud, float), 15), [r for r in runs if r[1] - r[0] >= least * 100], []
    while todo:
        a, b = todo.pop()
        if b - a > longest * 100:
            k = a + 200 + int(soft[a + 200:b - 200].argmin())
            if soft[k] < np.median(soft[a:b]) / 3:
                todo += [[a, k], [k, b]]
                continue
        out.append({"t": round(a / 100, 2), "d": round((b - a) / 100, 2)})
    return sorted(out, key=lambda x: x["t"])


def played_line(y, free, sr, tuning=0.0) -> tuple[dict, list[dict]]:
    """The tune of the instruments `y` where nobody sings (`free`, 100 yes/no a second), as an unbroken line
    {pitch, loud, fps} and as notes. A stretch with one clear voice is followed like a singer, slides and all (0.93 of
    the notes right on a solo part, `lead_line` 0.55); where several notes sound together that fails (0.03) and
    `lead_line` answers."""
    import tempfile
    import soundfile as sf
    from scipy.ndimage import median_filter
    with tempfile.TemporaryDirectory() as d:
        sf.write(f"{d}/y.wav", y, sr)
        one = follow(f"{d}/y.wav")
    several, n = lead_line(y, sr), min(len(one["pitch"]), len(free))
    at = np.minimum((np.arange(n) / 100 * several["fps"]).astype(int), len(several["pitch"]) - 1)
    pitch, loud, solo = several["pitch"][at], several["loud"][at], np.zeros(n, bool)
    p = one["pitch"][:n]
    on = np.isfinite(p)
    if on.any():                                                 # a drum hit makes the tracker slip an octave: back beside the 6 s around it
        near = median_filter(np.interp(np.arange(n), np.flatnonzero(on), p[on]), 601)
        p = p + 12 * np.where(np.abs(near - p) > 9, np.round((near - p) / 12), 0)
    free = np.asarray(free[:n], bool)
    edge = np.flatnonzero(np.diff(np.r_[0, free.astype(int), 0]))
    for a, b in zip(edge[::2], edge[1::2]):
        solo[a:b] = one["clear"][a:b].mean() >= ONE_VOICE
    pitch = np.where(free, np.where(solo, p, pitch), np.nan)
    loud = np.where(solo, np.minimum(one["loud"][:n], 1), loud)
    line = {"pitch": pitch, "loud": loud, "fps": 100}
    notes = as_notes({**line, "pitch": np.where(solo, np.nan, pitch)}, tuning)
    if solo.any():
        # no `onset`: drum hits leak into this sound and would chop a held note. shortcut: a note played twice is written once
        notes += write_tune(np.where(solo, pitch, np.nan) - tuning, np.zeros(n), loud)
    return line, sorted(notes, key=lambda x: x["t"])


def as_notes(line, tuning=0.0, shortest=0.12, steady=False) -> list[dict]:
    """A followed line written as notes [{t, d, p, a}]; `tuning` = semitones the recording is off concert pitch.
    `steady` keeps only long notes that sit still on a semitone, for a song whose drum leaks into every stem: Nagumomu
    is left with its F# drone. It would cost a real bass a fifth of its notes."""
    p, fps = np.asarray(line["pitch"], float), line["fps"]
    key = np.where(np.isfinite(p), np.round(np.nan_to_num(p) - tuning), -1).astype(int)
    out, i = [], 0
    while i < len(key):
        j = i
        while j < len(key) and key[j] == key[i]:
            j += 1
        off = p[i:j] - tuning - key[i]
        if key[i] >= 0 and (j - i) / fps >= (0.35 if steady else shortest) and not (
                steady and (abs(np.median(off)) > 0.2 or np.std(off) > 0.1)):
            out.append({"t": round(i / fps, 3), "d": round((j - i) / fps, 3), "p": int(key[i]),
                        "a": round(float(np.mean(line["loud"][i:j])), 2)})
        i = j
    return out


def ground(tones, beats, bars, sections) -> list[dict]:
    """The bass pattern that repeats under each part: every round votes on every beat.
    -> per section {label, pattern: midi or None per beat of one round, rounds, agree 0..1}"""
    tones, beats, bars = np.asarray(tones, float), np.asarray(beats, float), np.asarray(bars, float)
    per = int(np.bincount(np.diff(np.searchsorted(beats, bars - 0.02))).argmax()) if len(bars) > 1 else 4
    first = np.searchsorted(beats, bars - 0.02)              # first beat of each bar

    def rounds(x):
        n, got = x["loop_bars"], []
        for k in range(x["times"]):
            row = []
            for b in range(x["bar"] - 1 + k * n, x["bar"] - 1 + (k + 1) * n):
                v = tones[first[b]:first[b] + per] if b < len(first) else []
                row += list(v) + [np.nan] * (per - len(v))
            got.append(row)
        return got
    pool = {}
    for x in sections:                                       # a part that comes back is more rounds of it
        pool.setdefault((x["label"], x["loop_bars"]), []).extend(rounds(x))
    out = []
    for x in sections:
        R = np.array(pool[(x["label"], x["loop_bars"])], float)
        pattern, votes = [], []
        for v in R.T:
            v = v[np.isfinite(v)].astype(int)
            if len(v) * 2 < len(R):
                pattern.append(None)
                continue
            name = np.bincount(v % 12).argmax()              # agree on the note first, then its octave
            pattern.append(int(np.bincount(v[v % 12 == name]).argmax()))
            votes.append(np.mean(v % 12 == name))
        out.append({"label": x["label"], "pattern": pattern, "rounds": len(R), "beats_per_bar": per,
                    "agree": round(float(np.mean(votes)), 2) if votes and len(R) > 1 else None})
    return out


def always_there(y, sr) -> list[int]:
    """Pitch classes that hardly ever go quiet, strongest first: a drone stays when everything else stops.
    It ranks, it does not judge: a song without a drone still gets an order."""
    import librosa
    z, hop, low, n = librosa.resample(np.asarray(y, np.float32), orig_sr=sr, target_sr=11025), 512, 36, 48
    C = librosa.amplitude_to_db(np.abs(librosa.cqt(z, sr=11025, hop_length=hop, fmin=librosa.midi_to_hz(low - 1 / 3),
                                                   n_bins=3 * n, bins_per_octave=36)))
    k = min(3 * 11025 // hop, C.shape[1])                    # 3 s at a time, so a breath is not a silence
    C = C[:, :C.shape[1] // k * k].reshape(3 * n, -1, k).mean(2)
    floor = np.percentile(C, 10, axis=1)
    around = np.array([np.median(floor[max(0, i - 9):i + 10]) for i in range(len(floor))])
    stays = np.maximum(floor - around, 0).reshape(-1, 36).sum(0).reshape(12, 3).max(1)   # low is a C
    return [int(c) for c in np.argsort(-stays, kind="stable")]


# ------------------------------------------------------------------------------ the chords
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def cheapest_path(fits, cost) -> np.ndarray:
    """The chord of each beat: what fits best, paying `cost[t]` for every change at beat t."""
    n, kinds = fits.shape
    best, came = fits[0].copy(), np.zeros((n, kinds), int)
    for t in range(1, n):
        j = int(best.argmax())
        came[t] = np.where(best[j] - cost[t] > best, j, np.arange(kinds))
        best = np.maximum(best, best[j] - cost[t]) + fits[t]
    path = [int(best.argmax())]
    for t in range(n - 1, 0, -1):
        path.append(int(came[t, path[-1]]))
    return np.array(path[::-1])


def round_beats(beats, bars, sections) -> list[np.ndarray]:
    """For each part heard three times or more: its beats as [rounds x beats of one round]."""
    found: dict = {}
    bars = [*bars, beats[-1]] if len(bars) and beats[-1] > bars[-1] + 0.1 else bars       # the last bar ends with the song
    for s in sections or []:
        for k in range(s["times"]):
            i = s["bar"] - 1 + k * s["loop_bars"]
            if i + s["loop_bars"] < len(bars):
                first, end = (int(np.abs(beats - bars[j]).argmin()) for j in (i, i + s["loop_bars"]))      # beat times may be rounded
                on = np.arange(first, end)
                found.setdefault((s["label"], s["loop_bars"], len(on)), []).append(on)
    return [np.array(v) for (_, _, size), v in found.items() if len(v) > 2 and size]


def harmony_jumps(y, sr) -> tuple[np.ndarray, float, np.ndarray]:
    """(chroma 12 x n, its frames a second, times): what notes sound, drums taken out, and the moments they change most:
    1 - cosine of the 0.6 s before and after, peaks 0.8 s apart or more that stand out by 0.06, none in silence."""
    import librosa
    from scipy.signal import find_peaks
    hop = sr // 10 // 64 * 64                                    # about 10 frames a second
    C = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(np.asarray(y, np.float32)), sr=sr, hop_length=hop)
    level = librosa.feature.rms(y=y, frame_length=4096, hop_length=hop)[0]
    fps, n = sr / hop, min(C.shape[1], len(level))
    k, C = int(round(0.6 * fps)), C[:, :n]
    if n <= 2 * k:
        return C, fps, np.zeros(0)
    total = np.cumsum(np.pad(C, ((0, 0), (1, 0))), axis=1)
    mean = total[:, k:] - total[:, :-k]                          # mean[:, i] = frames i .. i + k
    before, after = mean[:, :-k], mean[:, k:]
    d = np.zeros(n)
    d[k:k + before.shape[1]] = 1 - (before * after).sum(0) / (np.linalg.norm(before, axis=0) * np.linalg.norm(after, axis=0) + 1e-9)
    d[level[:n] < 0.1 * np.median(level)] = 0
    return C, fps, find_peaks(d, distance=int(round(0.8 * fps)), prominence=0.06)[0] / fps


def chords_over_bass(y, sr, beats, bars, tones, first_guess=None, sections=None) -> list[dict]:
    """[{t, d, name, sure 0..1}], major or minor, listening the way Craig Wright teaches harmony: follow
    the bass, and expect a new chord when the bass moves or on the strong beat, not anywhere else.
    `y` = the music without drums or voice; `tones` = lowest_tones; `first_guess` = [(start, end, name)]
    from the trained chord model, which is weighed against what is heard; `sections` = song_map, so that a
    part played many times is judged on all its rounds. The weights were tuned on 13
    recordings with known chords: 0.89 right, 0.86 on a collection left out, 0.83 for the model alone."""
    import librosa
    import chords as trained
    b = np.asarray(beats, float)
    n = len(b) - 1
    if n < 1:
        return []
    C = np.abs(librosa.cqt(librosa.resample(np.asarray(y, np.float32), orig_sr=sr, target_sr=22050), sr=22050,
                           hop_length=512, fmin=librosa.midi_to_hz(48), n_bins=48))
    at = (b * 22050 / 512).astype(int)
    heard = np.array([C[:, i:max(j, i + 1)].mean(1).reshape(4, 12).sum(0) if i < C.shape[1] else np.zeros(12)
                      for i, j in zip(at[:-1], at[1:])])
    quiet = heard.max(1) < 0.03 * heard.max()
    heard = np.log1p(5 * heard / (np.median(heard.max(1)) + 1e-9))
    unit = lambda M: (M - M.mean(1, keepdims=True)) / (np.linalg.norm(M - M.mean(1, keepdims=True), axis=1, keepdims=True) + 1e-9)
    shape = np.zeros((24, 12))
    for r in range(12):
        shape[r, [r, (r + 4) % 12, (r + 7) % 12]] = shape[r + 12, [r, (r + 3) % 12, (r + 7) % 12]] = 1
    fits = unit(heard) @ unit(shape).T
    low = np.array([int(t) % 12 if np.isfinite(t) else -1 for t in np.asarray(tones, float)[:n]] + [-1] * (n - len(tones)))
    if (low >= 0).any() and np.bincount(low[low >= 0]).max() > 0.75 * n:
        low[:] = -1        # a bass that never leaves one note is a drone: it says where home is, not which chord
    known = low >= 0
    fits[known] += (0.15 if first_guess else 0.3) * shape[:, low[known]].T      # the bass belongs to the chord
    if first_guess:
        mid = (b[:-1] + b[1:]) / 2
        for start, end, name in first_guess:
            if name in ("N", "X"):
                continue
            root, kind, _ = trained._split_name(name)
            minor = (kind.startswith("m") and not kind.startswith("maj")) or kind.startswith("dim")
            fits[(mid >= start) & (mid < end), root + 12 * minor] += 0.5
    else:
        fits[np.flatnonzero(known), low[known]] += 0.15
        fits[np.flatnonzero(known), low[known] + 12] += 0.15
    # evidence is per beat, so a change must cost less where a beat lasts longer, or slow songs lose real changes
    strong = np.array([np.min(np.abs(np.asarray(bars) - t)) < 0.06 for t in b[:-1]]) if len(bars) else np.zeros(n, bool)
    cost = 2.0 * min(1, 0.5 / float(np.median(np.diff(b)))) * np.where(np.r_[False, low[1:] != low[:-1]], 0.2, 1) * np.where(strong, 0.2, 1)
    path = cheapest_path(fits, cost)
    for on in round_beats(b, bars, sections):
        usual = np.array([np.bincount(p).argmax() for p in path[on].T])
        if (path[on] == usual).mean() >= 0.6:      # the same chords each round: weigh all rounds together, decide once
            path[on] = cheapest_path(fits[on].mean(0), cost[on].mean(0) / len(on))
    path = np.where(quiet, -1, path)
    out, i = [], 0
    while i < n:
        j = i
        while j < n and path[j] == path[i]:
            j += 1
        if path[i] >= 0:
            f = fits[i:j].mean(0)
            lead = f[path[i]] - np.max(np.delete(f, path[i]))                  # how far ahead of the runner-up
            out.append({"t": round(float(b[i]), 3), "d": round(float(b[j] - b[i]), 3),
                        "name": NOTE_NAMES[path[i] % 12] + ("m" if path[i] > 11 else ""),
                        "sure": round(float(np.clip(lead / 0.5, 0, 1)), 2)})
        i = j
    return out


# ------------------------------------------------------------------------------ the map
def find_loop(notes, a: int, b: int) -> tuple[int, int]:
    """(round length in bars, times played) for bars [a, b); (b - a, 1) when nothing repeats.
    One bar may be left over at the end: songs often hang on a last note."""
    n = b - a
    same = {p: float(np.mean(np.diag(notes[a:b, a:b], p))) for p in range(2, n // 2 + 1)}
    if not same or max(same.values()) < 0.5:
        return n, 1
    top = max(same.values())
    for p in sorted(same):                              # the shortest round that is as good as the best
        if n % p <= 1 and same[p] >= 0.9 * top:
            return p, n // p
    return n, 1


def really_the_same(notes, spans, labels) -> list[str]:
    """Big blocks are matched by overall sound. Check each match by its notes: when a "repeat" has
    no more in common with the original than any two bars of the song do, give it its own letter."""
    if len(notes) < 2:
        return labels
    anyhow = float(np.median(notes[~np.eye(len(notes), dtype=bool)]))
    first, out = [], []
    for (a, b), lab in zip(spans, labels):
        def like(q):
            m = min(b - a, q[1] - q[0])
            return max(float(np.mean([notes[a + s + i, q[0] + i] for i in range(m - s)])) for s in (0, 1) if m > s)
        match = [i for i, (l, q) in enumerate(first) if l == lab and like(q) > anyhow + 0.15 * (1 - anyhow)]
        if not match:
            first.append((lab, (a, b)))
        out.append(chr(ord("A") + min(match[0] if match else len(first) - 1, 25)))
    return out


def look_closer(blocks, notes, feats, bar_at, longest: int = 24):
    """A long block with no round in it is usually several parts lumped together: listen again to
    just that stretch, where small differences stand out. -> [(first bar, end bar, label, conf)]"""
    out = []
    for n, x in enumerate(blocks):
        a, b = bar_at(x["t"]), bar_at(x["t"] + x["d"])
        lab = x["label"]
        if b - a < longest or b > len(feats) or find_loop(notes, a, b)[1] > 1:
            out.append((a, b, lab, x["conf"]))
            continue
        F = feats[a:b]
        got, conf = facts.cluster_bars((F - F.mean(0)) / (F.std(0) + 1e-9))
        for i, j, c in facts.segments_of(facts.first_appearance(facts.merge_short(got, facts.shortest_part(len(feats))))):
            out.append((a + i, a + j, f"{n}{c}", round(conf, 2)))
    return out


def by_layer(stems, starts) -> np.ndarray:
    """Bars x features with every layer heard on its own, so a bass that never moves cannot make all bars
    alike: the notes of the voice, the other instruments and the bass, and how loud each layer is."""
    import librosa
    y = {k: librosa.load(str(stems[k]), sr=SR)[0] for k in ("vocals", "guitar", "piano", "other", "bass", "drums")}
    n = min(map(len, y.values()))
    y = {k: v[:n] for k, v in y.items()}
    group = {"voice": (y["vocals"], 1.5), "others": (y["guitar"] + y["piano"] + y["other"], 1.0),
             "bass": (y["bass"], 0.5), "drums": (y["drums"], 0.0)}
    fr = np.append(librosa.time_to_frames(starts, sr=SR, hop_length=HOP), n // HOP)
    per_bar = lambda X: np.array([X[:, a:max(b, a + 1)].mean(1) for a, b in zip(fr[:-1], fr[1:])])
    notes, loud = [], []
    for v, weight in group.values():
        r = per_bar(librosa.feature.rms(y=v, hop_length=HOP))
        db = 20 * np.log10(r / (r.max() + 1e-9) + 10 ** -1.5)
        loud.append((db - db.mean()) / (db.std() + 1e-9))
        if weight:
            c = per_bar(librosa.feature.chroma_cqt(y=v, sr=SR, hop_length=HOP, norm=None))
            c = np.sqrt(c / (c.max(1, keepdims=True) + 1e-9)) * np.clip((db + 25) / 25, 0, 1)     # a silent layer has no notes
            c = c - c.mean(0)
            notes.append(weight * c / np.sqrt((c ** 2).sum(1).mean() + 1e-9))
    return np.hstack(notes + loud)


def split_giant(pieces, X, longest: int = 24):
    """One part that fills more than half the song is a failure to hear the parts: cut it by its layers.
    (Only then: used everywhere, layers found 0.47 of the labelled part changes against 0.66.)"""
    out = []
    for k, (a, b, lab, conf) in enumerate(pieces):
        if b - a <= 0.5 * len(X) or b - a < longest:
            out.append((a, b, lab, conf))
            continue
        got, conf = facts.cluster_bars(X[a:b] - X[a:b].mean(0))
        cut = facts.segments_of(facts.first_appearance(facts.merge_short(got, facts.shortest_part(len(X)))))
        out += [(a + i, a + j, f"{k}{c}", round(conf, 2)) for i, j, c in cut]
    return out


def same_each_round(chords, beats, bars, sections) -> list[dict]:
    """A part that comes round again has the same chords each time: where at least two thirds of three or
    more rounds agree on a beat, the odd ones out were misheard and take the majority's chord."""
    from collections import Counter
    beats = np.asarray(beats, float)
    if len(beats) < 2:
        return chords
    names = [next((c["name"] for c in chords if c["t"] - 0.02 <= t < c["t"] + c["d"] - 0.02), None) for t in beats]
    had = list(names)
    for s in sections:
        first, p = s["bar"] - 1, s["loop_bars"]
        grid = [[np.flatnonzero((beats >= a - 0.02) & (beats < b - 0.02)) for a, b in zip(bars[i:i + p], bars[i + 1:i + p + 1])]
                for i in range(first, first + p * s["times"], p)]
        grid = [g for g in grid if len(g) == p]
        for bar in zip(*grid):
            for spot in zip(*bar):
                name, n = Counter(had[i] for i in spot).most_common(1)[0]
                if len(spot) > 2 and n >= 2 / 3 * len(spot):
                    for i in spot:
                        names[i] = name
    if names == had:
        return chords
    ends = np.append(beats[1:], max([beats[-1]] + [c["t"] + c["d"] for c in chords]))
    out = [c for c in chords if c["t"] < beats[0] - 0.02]              # before the first beat: as heard
    for t, end, name in zip(beats, ends, names):
        if name and out and out[-1]["name"] == name and abs(out[-1]["t"] + out[-1]["d"] - t) < 0.03:
            out[-1] = {**out[-1], "d": round(float(end) - out[-1]["t"], 3)}
        elif name:
            out.append({"t": round(float(t), 3), "d": round(float(end - t), 3), "name": name})
    return out


def song_map(wav, downbeats, stems=None) -> list[dict]:
    """`stems` ({name: path}, optional) are listened to one by one when a single part swallows the song."""
    blocks = facts.sections(wav, list(downbeats))
    N, t = hear_bars(wav, downbeats)
    if len(N) < 2:
        return [{**x, "bar": 1, "bars": len(N), "loop_bars": len(N), "times": 1} for x in blocks]
    notes = alike(N)
    bar_at = lambda s: int(np.argmin(np.abs(t - s)))
    pieces = look_closer(blocks, notes, facts._bar_features(wav, downbeats)[0], bar_at)
    if stems and max(b - a for a, b, _, _ in pieces) > 0.5 * len(N):
        pieces = split_giant(pieces, by_layer(stems, t[:-1]))
    spans = [(a, b) for a, b, _, _ in pieces]
    letters = really_the_same(notes, spans, [lab.rstrip(facts.PRIME) for _, _, lab, _ in pieces])
    seen, out = set(), []
    for i, ((a, b, lab, conf), letter) in enumerate(zip(pieces, letters)):
        p, k = find_loop(notes, a, b)
        start = 0.0 if i == 0 else float(t[a])
        out.append({"t": round(start, 3), "d": round(float(t[b]) - start, 3), "label": letter, "conf": conf,
                    "varied": letter in seen and lab.endswith(facts.PRIME), "bar": a + 1, "bars": b - a,
                    "loop_bars": p, "times": k})
        seen.add(letter)
    return out


def how_sure(act, beats, downbeats, fps) -> tuple[float, float]:
    """(beat, "one") 0..1: how strongly the model really heard a hit where we clap."""
    def heard(track, times):
        return float(np.mean([track[max(0, int(t * fps) - 2):int(t * fps) + 3].max(initial=0) for t in times])) if len(times) else 0.0
    return round(heard(act.sum(axis=1), beats), 2), round(heard(act[:, 1], downbeats), 2)


def count(beats, bars, act, fps):
    """The steadiest believable count -> (beats, bars, pulse)."""
    p = pulse(beats, bars)
    if act is not None and p["doubtful"]:   # lost count somewhere: count again, steadily, in 3 or 4
        # min_bpm and steadiness were tuned on all 27 labelled recordings (tests/test_unit_listen.py)
        again = facts.redecode(act, fps, (3, 4) if p["bar_beats"] < 5 else facts.METER_CHOICES, min_bpm=70.0, steadiness=300)
        if again is not None and len(again[1]) >= 2:
            beats, bars = again[0], again[1]
            p = pulse(beats, bars)
    beats, bars, flipped = one_speed(beats, bars)
    if flipped:
        p = pulse(beats, bars)
    p["sure"], p["sure_one"] = how_sure(act, beats, bars, fps) if act is not None else (0.0, 0.0)
    p["unsure"] = min(p["sure"], p["sure_one"]) < 0.9 or flipped   # a flip means both speeds felt right
    return beats, bars, p


def listen(wav) -> dict:
    """Hear one song through: the pulse, then the map. Times are seconds from the start of `wav`."""
    import pipeline
    beats, bars, p = count(*pipeline.beat_times(wav, with_activations=True), pipeline.BEAT_FPS)
    return {"tempo": p["bpm"], "pulse": p, "beats": [round(float(b), 3) for b in beats],
            "downbeats": [round(float(b), 3) for b in bars], "sections": song_map(wav, bars)}


# ------------------------------------------------------------------------------ one song, start to finish
def sung_line(voice, mix, sr) -> dict:
    """`follow`, keeping only what is loud enough against the band to be the singer, not leftovers."""
    import tempfile
    import librosa
    import soundfile as sf
    from scipy.ndimage import uniform_filter1d
    mix = librosa.util.fix_length(np.asarray(mix), size=len(voice))      # separation can change the length slightly
    with tempfile.TemporaryDirectory() as d:
        sf.write(f"{d}/voice.wav", voice, sr)
        line = follow(f"{d}/voice.wav")
    level = lambda y: uniform_filter1d(librosa.feature.rms(y=librosa.resample(y, orig_sr=sr, target_sr=16000),
                                                           frame_length=1024, hop_length=160)[0], 9)
    share, n = level(voice) / (level(mix) + 1e-6), len(line["pitch"])
    share = np.pad(share, (0, max(0, n - len(share))))[:n]
    keep = np.isfinite(line["pitch"]) & (line["loud"] > 0.1) & (share > 0.1)
    edge = np.diff(np.r_[0, keep.astype(int), 0])
    for a, b in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)):
        if b - a < 10:
            keep[a:b] = False
    return {**line, "pitch": np.where(keep, line["pitch"], np.nan)}


def chart(chords, beats, bars, sections) -> list[dict]:
    """Each part written once: [{label, rounds, bars: [[chord per beat]], agree}]. Every round of the part
    votes on each beat; `agree` is how often the rounds matched the vote (None when heard only once)."""
    from collections import Counter
    beats = np.asarray(beats, float)
    at = lambda t: next((c["name"] for c in chords if c["t"] - 0.02 <= t < c["t"] + c["d"] - 0.02), "-")
    rounds: dict = {}
    for s in sections:
        for k in range(s["times"]):
            i = s["bar"] - 1 + k * s["loop_bars"]
            span = [[at(t) for t in beats[(beats >= a - 0.02) & (beats < b - 0.02)]]
                    for a, b in zip(bars[i:i + s["loop_bars"]], bars[i + 1:i + s["loop_bars"] + 1])]
            if len(span) == s["loop_bars"]:
                rounds.setdefault(s["label"], {}).setdefault(len(span), []).append(span)
    out = []
    for label, by_length in rounds.items():
        same = max(by_length.values(), key=lambda v: len(v) * len(v[0]))       # the length that covers most of the song
        voted, hits, total = [], 0, 0
        for bar in zip(*same):
            row = []
            for beat in range(Counter(map(len, bar)).most_common(1)[0][0]):
                heard = [b[beat] for b in bar if beat < len(b)]
                name, n = Counter(heard).most_common(1)[0]
                row.append(name)
                hits, total = hits + n, total + len(heard)
            voted.append(row)
        out.append({"label": label, "rounds": len(same), "bars": voted,
                    "agree": round(hits / total, 2) if len(same) > 1 and total else None})
    return out


def transcribe(wav, voice=None, rest=None, bass=None) -> dict:
    """The whole method, one question per listen, each answer helping the next:
    1 where is the beat, 2 what comes back, 3 what does the voice do, 4 what is the lowest tone,
    5 when that moves, what is the chord, 6 write each part once.
    A song over a drone also gets `raga`: Sa, the notes and the lines that return.
    `voice`, `rest` (everything but voice and drums) and `bass` are mono 44.1 kHz; separated here when not given."""
    import tempfile
    from pathlib import Path
    import librosa
    import chords as trained
    import style
    sr = 44100
    if voice is None or rest is None:
        import pipeline
        with tempfile.TemporaryDirectory() as d:
            stems = pipeline.separate(Path(wav), Path(d))
            load = lambda k: librosa.load(stems[k], sr=sr)[0]
            voice, bass = load("vocals"), load("bass")
            rest = sum(load(k) for k in ("bass", "guitar", "piano", "other"))
            kind = style.hear_texture(stems)
    else:
        kind = {"texture": "harmonic", "has_bass": bass is not None}
    mix = librosa.load(wav, sr=sr)[0]
    song = listen(wav)
    voice_line = sung_line(voice, mix, sr)
    out = {**song, **kind, "melody": voice_line, "always_there": always_there(mix, sr)[0], "chords": [], "chart": []}
    import indian
    if kind["texture"] == "drone":
        out["raga"] = indian.hear(voice_line["pitch"], rest, sr)
    end = len(mix) / sr
    beats = song["beats"] + ([end] if song["beats"] and song["beats"][-1] < end - 0.2 else [])
    segs = trained._btc_segments(Path(wav))
    names = trained.follow_bass(rest, sr, segs, beats, song["downbeats"], sections=song["sections"])
    for a, b, name in zip(beats, beats[1:], names):
        if name != "N" and out["chords"] and out["chords"][-1]["name"] == name and abs(sum(map(out["chords"][-1].get, "td")) - a) < 0.02:
            out["chords"][-1]["d"] = round(b - out["chords"][-1]["t"], 3)
        elif name != "N":
            out["chords"].append({"t": round(a, 3), "d": round(b - a, 3), "name": name})
    out["chords"] = same_each_round(out["chords"], song["beats"], song["downbeats"], song["sections"])
    own = lowest_line(rest if bass is None else bass, sr)
    drum = bass is not None and is_drum(own, trained.tuning(rest, sr) / 100, kind["has_bass"])
    out["bass"] = own if bass is None or kind["has_bass"] and not drum else lowest_line(rest - bass if drum else rest, sr)
    tune = [{"t": a, "d": d, "p": c / 100} for a, d, c in indian.held_notes(voice_line["pitch"] * 100)]
    out["chords"] = trained.home_chord(out["chords"], tune, rest, sr)
    out["key"], _ = facts.estimate_key([], out["chords"])
    for c in out["chords"]:
        c["name"] = facts.spell_chord(c["name"], out["key"])
    out["chart"] = chart(out["chords"], song["beats"], song["downbeats"], song["sections"])
    return out
