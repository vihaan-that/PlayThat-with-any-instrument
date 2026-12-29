# PlayThat *(any song, any instrument)*

**Drop in a song. See its five layers on the real sound. Hear it, understand it, play it, sing it, make it yours.**

PlayThat is a local, privacy-first music learning workbench. Give it a video or audio file (or link) and it separates the instruments, extracts the song's musical facts with a hybrid **neural perception + digital signal processing (DSP)** pipeline, and renders them over the actual Constant-Q spectrogram glow — across Western pop/rock/metal/jazz, folk, hip-hop, Latin, Punjabi, Qawwali, and Carnatic/Hindustani music.

Every song produces the same **five layers**, whoever plays them:

| Layer | What it is |
|---|---|
| **Vocals** | Continuous singer pitch curve (`vocal_line`, 25 Hz) with every slide, vibrato, and gamaka kept — never emptied for rap or ornament. |
| **Melody** | Written tune notes (`layers.melody`) plus the instruments' lead line where nobody sings (`layers.lead`, `lead_line`), annotated with scale degrees counted from home (`1`, `♭3`, `5`). |
| **Bass** | Bass player when present, or else the lowest steady melodic voice (`layers.bass`); tuned drums (tabla/mridangam) are detected and excluded. |
| **Chords** | Three honest labels: **heard** (instruments move), **home** (one chord or bare drone), and **suggested** (dashed gold — inferred from notes and tune, never mixed silently into `chords`). **Combined** keeps every moving recorded chord and lays suggestions only into stretches held for 2+ bars. |
| **Harmony** | Roman numerals counted from home, plus **flowing harmony** (`flow`) — a synthesized slow-gliding guide voice sliding smoothly between chords and tune over a held home (Sa) and fifth (Pa). |

On top of those five layers, PlayThat builds five learning stages:

| Stage | What you get |
|---|---|
| **Hear it** | A Craig Wright (*Yale MUSI 112*) *Listening Guide* synced to playback, plus the interactive **Five Layers spectral line view** (green voice glow, blue instrument glow, zoom, layer toggles, Heard / Combined / Suggested chords, phrase ticks). |
| **Understand it** | Active-listening units (instruments → rhythm → melody → harmony → bass → form → texture), auto-generated exercises, conducting / kriya drills, and cross-song comparisons. |
| **Play it** | Instrument-aware arrangements for keyboard (two-hand cover), guitar (chords, strums, tab), bansuri (sargam + half-hole fingering), harmonica (Richter tab with bends), or voice — with automatic transposition, capo, and harmonica position fitting. |
| **Sing it** | Backing track (all stems except vocals), guide-voice slider, spectral scrolling pitch lane with optional flowing harmony drone, karaoke words, loop & slow-down. |
| **Make it yours** | Interactive multitrack timeline (pitch or scale-degree view), non-destructive overrides (chords, meter, lyrics, section textures, reharmonisation, continuous difficulty 0–100), and multitrack MIDI + stems zip export. |

Everything runs **locally** (Apple Silicon, PyTorch MPS + CPU). No cloud, no account.

> Status: active research prototype. Rhythmic skeleton, tuning, key/home, chords, vocal/lead curves, and form are usable across genres; exact polyphonic note F1 on dense mixes and Carnatic raga top-3 are still works in progress. See [Measured accuracy & known weak spots](#measured-accuracy--known-weak-spots).

---

## Contents

1. [Quick start](#quick-start)
2. [Architecture](#architecture)
3. [How the DSP works (deep dive)](#how-the-dsp-works-deep-dive)
   - [Why neural models + DSP together](#1-why-neural-models--dsp-together)
   - [STFT vs. Constant-Q Transform (CQT)](#2-stft-vs-constant-q-transform-cqt)
   - [Tuning & concert-pitch calibration](#3-tuning--concert-pitch-calibration)
   - [Drone detection & tuned-drum rejection](#4-drone-detection--tuned-drum-rejection)
   - [Continuous vocal pitch & Viterbi note writing](#5-continuous-vocal-pitch--viterbi-note-writing)
   - [Solo vs. polyphonic lead detection](#6-solo-vs-polyphonic-lead-detection)
   - [Sub-bin bass tracking & overtone reinforcement](#7-sub-bin-bass-tracking--overtone-reinforcement)
   - [Phrases, harmony jumps, suggested & flowing harmony](#8-phrases-harmony-jumps-suggested--flowing-harmony)
   - [Chords over drones, power chords, slash bass & loop consensus](#9-chords-over-drones-power-chords-slash-bass--loop-consensus)
   - [Beat stabilization, compound meter & Laplacian form](#10-beat-stabilization-compound-meter--laplacian-form)
   - [Indian classical svaras & gamakas](#11-indian-classical-svaras--gamakas)
   - [Stereo soundstage & mono loss](#12-stereo-soundstage--mono-loss)
   - [Label-free verification: PSD fidelity](#13-label-free-verification-psd-fidelity)
4. [Pipeline & data flow](#pipeline--data-flow)
5. [The result contract (`result-v2`)](#the-result-contract-result-v2)
6. [Standalone learning & inspection tools](#standalone-learning--inspection-tools)
7. [Testing & evaluation](#testing--evaluation)
8. [Measured accuracy & known weak spots](#measured-accuracy--known-weak-spots)
9. [Repository map](#repository-map)
10. [Licences & data](#licences--data)

---

## Quick start

Requirements: macOS on Apple Silicon (developed on M5, 16 GB RAM), Python 3.11, `ffmpeg`, and [Deno](https://deno.com) for JS module tests.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt   # torch, librosa, demucs, beat-this, mlx-whisper, torchfcpe, madmom, …
.venv/bin/python serve.py                         # → http://localhost:8000
```

Open:
- <http://localhost:8000> — main **PlayThat** learning app (`piano-coach.html`) with the spectral Five Layers view
- <http://localhost:8000/ear.html> — focused beat-counting & song-map drill
- <http://localhost:8000/student.html> — Wright-style one-question-per-listen guided study

Optional Indian-music extras (`compiam` + `Essentia`, pinned to older numpy/torch) live in a separate venv invoked as a subprocess:

```bash
python3.11 -m venv .venv-iam && .venv-iam/bin/pip install compiam essentia
```

Without `.venv-iam`, PlayThat falls back to key root for Sa and `torchfcpe` for pitch, and reports no tala.

Headless CLI transcription:

```bash
.venv/bin/python pipeline.py song input.mp4 [start_s] [end_s]
```

---

## Architecture

One local Python server runs heavy GPU/CPU jobs serially (16 GB memory budget; models load one at a time and free cache between stages). Every interactive decision — spectral rendering, arranging, instrument fitting, notation, difficulty scoring, lessons, sing-along — runs instantaneously in dependency-free browser JS modules tested with Deno.

```mermaid
flowchart LR
    subgraph Browser["Browser — piano-coach.html (spectral UI)"]
        direction TB
        UI["Main app<br/>drop song · stages · spectral viewer · keyboard"]
        subgraph Pure["Pure JS modules (Deno-tested)"]
            SP["spectral.js<br/>5-layer CQT glow &amp; line canvas"]
            SC["song-core.js<br/>normalizeResult · overrides · MIDI"]
            AR["arrange.js<br/>two-stage piano cover engine"]
            IN["instruments.js<br/>profiles · fit() · tab · sargam"]
            DF["difficulty.js<br/>0–100 measured difficulty"]
            LE["lesson.js<br/>listening guide · units · exercises"]
            TL["timeline.js<br/>layers · degrees · edits"]
        end
        subgraph Views["Stage views"]
            LU["lesson-ui.js"]
            SA["singalong.js<br/>Web Audio stems · pitch lane · karaoke"]
            ST["studio-ui.js<br/>play-it-on · fit · notation"]
        end
        UI --> Views --> Pure
        UI --> SP
    end

    subgraph Server["serve.py — ThreadingHTTPServer :8000"]
        API["/api/transcribe · /api/job(s)<br/>/api/job/pause|resume|cancel<br/>/api/meter · /api/lyrics · /api/glow<br/>/api/export · /api/fetch"]
        Q["Serial GPU_LOCK queue<br/>pause / resume / cancel"]
        STAT["HTTP Range static files<br/>(seekable audio/video/stems)"]
        API --> Q
    end

    subgraph Pipe["Hybrid Neural + DSP Pipeline (.venv, MPS + CPU)"]
        PL["pipeline.py<br/>orchestration"]
        LI["listen.py<br/>pulse · form · pitch curves · bass · lead · phrases"]
        CH["chords.py<br/>tuning · BTC · suggested · combined · flowing"]
        FA["facts.py<br/>meter · key · spelling · roman · Laplacian form"]
        STYP["style.py<br/>texture · drone stays · vocal types · style"]
        LY["lyrics.py<br/>mlx-whisper · MMS forced align · romanise"]
        IND["indian.py<br/>Sa · svaras · gamakas · raga · tala"]
        PL --> LI & CH & FA & STYP & LY & IND
    end

    IAM[".venv-iam / iam_worker.py<br/>compiam + Essentia subprocess"]
    DISK[("jobs/&lt;id&gt;/<br/>mix.wav · sep/ stems<br/>glow_*.png · job.json")]

    Browser -- "HTTP / JSON / PNG" --> Server
    Q --> PL
    IND -. subprocess .-> IAM
    PL --> DISK
    STAT --> DISK
```

**Core design invariants**

- **Never hide facts behind a genre label.** Drone songs, rapped verses, and distorted riffs still receive the same five layers; labels describe *how* something sounds, never delete its pitch or chords.
- **Separate heard from guessed.** `chords` holds only `source: "heard"` or `"home"`. Guesses live in `suggested_chords` (dashed gold) and `combined_chords` (filled only where one chord holds ≥ 2 bars). `flow` is explicitly labeled synthesized.
- **Never re-transcribe for an edit.** Meter, chord, section, lyric, and style edits apply non-destructively via overrides or targeted endpoints (`/api/meter`, `/api/lyrics`).
- **Low confidence stays humble.** Fallible facts carry `conf` (0–1); below 0.6 lessons say *"probably …"* and never quiz on them.

---

## How the DSP works (deep dive)

### 1. Why neural models + DSP together

Learned models excel at messy pattern recognition that rules cannot write down:
- **Demucs `htdemucs_6s`** separates a mix into `vocals`, `bass`, `drums`, `guitar`, `piano`, and `other`.
- **Beat This!** tracks expressive beats and downbeats.
- **BTC** (Bidirectional Transformer for Chords, 170 classes) names chords directly from audio.
- **MuScriptor / Basic Pitch / Transkun** transcribe multi-instrument and solo-piano notes.
- **torchfcpe** tracks continuous vocal fundamental frequency (`f0`) at 10 ms resolution.
- **mlx-whisper / MMS** transcribes and force-aligns lyrics.

Left alone, however, neural models make systematic musical mistakes: they lose accuracy on sharp-tuned recordings, hallucinate major thirds over bare drones, treat tabla/mridangam as bass guitar, fragment vibrato into micro-notes, emit half/double-time beat flips, and provide no principled way to measure audio fidelity without ground-truth labels. **PlayThat's DSP layer solves each of these mathematically and transparently.**

```mermaid
flowchart LR
    MIX["Raw mix + stems"] --> TU["Tuning (cents)<br/>resample to A4=440 Hz"]
    TU --> TEX["Texture &amp; Drone<br/>CQT stays() · RMS ratios"]
    TEX --> DRU["Tuned-drum check<br/>circular phasor z"]
    TU --> VOC["Vocal curve (100→25 Hz)<br/>FCPE + Viterbi write_tune"]
    TU --> LEAD["Lead line<br/>harmonic share alone() + CQT DP"]
    TU --> BASS["Bass line<br/>11 kHz CQT + overtones + parabolic peak"]
    TEX --> CH["Chords<br/>BTC + bass-guided DP + home 3rd + loop vote"]
    VOC & LEAD --> PH["Phrases &amp; jumps<br/>rest ≥ 0.24 s · RMS dip · chroma delta"]
    PH & CH --> HARM["Suggested · Combined · Flow<br/>DP voice leading + 1 s Hanning glide"]
```

---

### 2. STFT vs. Constant-Q Transform (CQT)

Different musical questions need different frequency grids:

- **Constant-Q Transform (`librosa.cqt`, 36 bins/octave = 3 bins/semitone, 33.3¢/bin)** has **logarithmically spaced** frequency bins — constant ratio `Q = f / Δf`. Every octave occupies the exact same number of bins, so chords, overtones (+12, +19 semitones), and pitch slides keep a **fixed geometric shape** regardless of register. PlayThat uses CQT for:
  - the **spectral glow background** (`LO=24` C1 to `HI=84` C6, `183` bins, log-dB compressed via `clip(1 + dB / 38, 0, 1)^1.4`, alpha-blended green for vocals and blue for instruments),
  - **bass tracking** (D1–C4, 198 bins),
  - **chromagram** (folded mod 12 semitones) for drone detection, chords, key, and song form,
  - **PSD fidelity scoring** (C1–C7, 216 bins).
- **Short-Time Fourier Transform (`stft`)** has **linear Hz spacing**. Because harmonic partials `k · f0` are evenly spaced in linear Hz, STFT is ideal for:
  - **monophonic harmonic-share detection** (`listen.alone`),
  - **spectral flatness** (distinguishing distorted guitar/screams from clean tones in `style.py`),
  - **onset flux** (positive log-mel frame differences).

---

### 3. Tuning & concert-pitch calibration

Real recordings are rarely at exact `A4 = 440 Hz` — vintage tape transfers, Indian ensembles, and live sessions often sit ±20 to ±45 cents off.

- `chords.tuning(y, sr)` calls `librosa.estimate_tuning(..., resolution=0.01)` to estimate the offset in **cents** (`-50 … +50`).
- **Measured impact:** on 8 labelled clips, shifting audio **35 cents sharp** dropped the BTC chord model from **0.92 → 0.76** accuracy (35¢ flat did far less damage).
- `chords.in_tune(mix, stems, cents, out)` resamples the audio by ratio `k = 2^(cents / 1200)` so concert-pitch models hear `A4 = 440 Hz`. Beat/chord timestamps are scaled back by `k` to match the original clock.
- Original tuning is **always preserved** in `tuning_cents` and baked into `tonic_hz = 440 · 2^((48 + tonic_pc − 69 + cents/100) / 12)` so playback, flowing harmony, and the dashed `home (Sa)` line match the recording exactly.

---

### 4. Drone detection & tuned-drum rejection

**Drone detection (`style.stays`)**
A drone (tanpura, shruti box, harmonium, pedal tone) never stops sounding, whereas chord tones come and go. PlayThat computes unnormalised CQT chroma averaged over 1-second blocks, drops silent blocks (< 10% median energy), normalises each second by its loudest pitch class, and takes the **20th percentile over time** for each pitch class:
```text
stays = max_pc  percentile_20_t( C[pc, t] / max_pc' C[pc', t] )
```
In a steady drone, at least one pitch class stays near 1.0 even in the quietest fifth of the song (`PEDAL = 0.5`).

**Tuned-drum rejection (`listen.is_drum`, `listen.drum_below`)**
Separators often put tabla, mridangam, or low tom into the `bass` stem. A bass guitar hits discrete **semitone pitches**; a ringing tuned drum slides continuously between semitones and stays inside a narrow pitch band.

To separate them mathematically, PlayThat computes the **weighted circular mean phasor** of pitch mod 1 semitone (relative to the recording's tuning):
```text
z = sum( w_t · exp(2πi · (p_t − tuning)) ) / sum( w_t )
```
- Tuned bass lines cluster at phase `0` (`z.real` high, `|z|` close to `1`).
- Tuned drums smear around the unit circle (`z.real < 0.18` and `|z| < 0.6`) and typically stay inside a 5-semitone window (≥ 75% of weighted frames).
- When `drum_below` triggers, the bass stem is flagged `"drum": true`, excluded from slash-bass chords (eliminating hallucinations like `Eb/F` on *Sanson Ki Mala*), and `layers.bass` falls back to the lowest steady melodic voice in the remaining instruments.

---

### 5. Continuous vocal pitch & Viterbi note writing

Learners need **both** the continuous expressive contour (slides, scoops, gamakas) **and** clean discrete notes they can sing or play.

- **`vocal_line`**: `listen.sung_line` produces a continuous pitch trajectory (100 Hz internal → downsampled by `nanmean` in 4-frame windows to 25 Hz MIDI floats, `null` when unvoiced).
- **`write_tune` (dynamic-programming note segmentation)**: Given 10 ms frames of continuous pitch `x[t]` (after subtracting the singer's circular-mean tuning drift!), onset strength `onset[t]`, and loudness `loud[t]`, PlayThat runs a **Viterbi decoder** over discrete MIDI states plus a `silence` state:
  - Emission cost: `min(|x[t] − MIDI|, 2.0)` (capped so brief glitches do not blow up the path), or `1.2` for silence mismatch.
  - Transition cost to change pitch:
    ```text
    move_cost(t) = change / (1 + 3 · onset[t])
    ```
    When a singer slides or uses vibrato *without* a new syllable (`onset ≈ 0`), staying on the current note is cheaper than jumping. At a crisp new syllable (`onset` high), the cost drops sharply so even small repeated or stepwise notes separate cleanly.
  - Same-pitch re-articulations split at local peaks of `onset` (`find_peaks`, height ≥ `new_sound`, spacing ≥ 80 ms), discarding fragments shorter than `60 ms`.

---

### 6. Solo vs. polyphonic lead detection

Where nobody sings (`nobody_sings` requires a gap > 0.75 s after the previous voiced frame and > 0.25 s before the next, with total silence > 1.5 s so normal breaths stay the singer's), `listen.played_line` extracts the instruments' lead tune using **two strategies**:

1. **Harmonic-share test (`listen.alone`)**: For each voiced `f0` frame, sum STFT power within `±1` bin of integer harmonics `1·f0, 2·f0, …, ≤ 4 kHz`, divide by total power below 4 kHz, and smooth with a 250 ms moving average.
   - Above `0.7` (`ONE_NOTE`), a single monophonic instrument dominates (solo violin, flute, guitar lead — keeps 79% of labelled guitar solos vs 31% of strumming).
   - Over a whole instrumental stretch, if mean clarity ≥ `0.6` (`ONE_VOICE`), PlayThat follows it with the continuous `f0` tracker + octave-slip repair (6-second median neighbourhood snaps >9-semitone drum-leak flips back by ±12). On solo parts this raised accuracy from **0.55 → 0.93**.
2. **Polyphonic fallback (`listen.lead_line`)**: When multiple notes sound together, monophonic `f0` trackers fail (0.03). PlayThat takes `librosa.effects.harmonic` on the instruments, computes a tuning-aligned CQT over `G3–E6` plus an extra octave above, reinforces each note with its octave (`clear = C[n] + 0.5 · C[n+12]`), adds a mild top-voice bias (`+0.02 · n`), and decodes the smoothest top melody via DP (`cheapest_path`).

---

### 7. Sub-bin bass tracking & overtone reinforcement

Bass notes are notoriously hard because low frequencies have long wavelengths, room rumble, and weak fundamentals (missing-fundamental effect on small speakers). `listen.low_sound` / `lowest_in` / `lowest_line` solve all three:

1. **Downsample to 11,025 Hz** and compute a 36-bin/octave CQT (`D1` MIDI 26 → `C4` MIDI 60, `hop=256`, `filter_scale=0.7` for tighter time resolution).
2. **120 ms boxcar smoothing** (`uniform_filter1d`) suppresses kick-drum clicks and pluck transients while preserving held pitches.
3. **Sub-bass rumble masking**: Bins decaying monotonically from the bottom edge (`C[:-1] >= C[1:]`) are zeroed out so low-end rumble is never mistaken for a peak.
4. **Overtone reinforcement**:
   ```text
   full[k] = c[k] + 0.5 · (c[k + 12] + c[k + 19])
   ```
   Adding the octave (`+12` semitones) and twelfth (`+19`, 3rd harmonic) lets PlayThat lock onto the true fundamental even when the speaker or mix suppresses it. The *lowest* local peak exceeding 8% of max and 70% of `full.max()` wins.
5. **Parabolic (quadratic) log-magnitude interpolation**: Across the 3 sub-semitone bins `(l, m, r)` around the winning peak, the sub-bin offset is:
   ```text
   lean = 0.5 · (l − r) / (l − 2m + r),   clamped to [-0.5, +0.5]
   ```
   giving continuous pitch with slides preserved (~11¢ resolution or better), followed by a 9-frame median filter to remove flickers < 100 ms.

---

### 8. Phrases, harmony jumps, suggested & flowing harmony

- **Phrase segmentation (`listen.phrases`)**: Finds contiguous runs where either vocals or lead sound; gaps shorter than `0.24 s` merge across consonants. Because reverb/echo can swallow breaths, any phrase longer than `10 s` is split recursively at its deepest smoothed RMS dip (if it falls below `1/3` of the phrase's median loudness). Phrase starts render as small green ticks along the top of the spectral canvas.
- **Suggested chords (`chords.suggested`)**: Strictly kept *separate* from heard chords. Cuts the song at bar boundaries, phrase starts (snapped to a beat within 0.35 s), and detected **harmony jumps** (`listen.harmony_jumps`). Scores all 24 major/minor triads per segment against sounding chroma + tune pitch weighting, penalizes semitone clashes ("rub") and opposite-third clashes against the tune, and runs a DP path (`cheapest_path`). Long static runs over 3–4 bars split on phrase/2-bar boundaries so learners hear meaningful movement.
  - Honest benchmark: on 5 POP909 songs with real chords hidden, simple note-counting matched **25%** (1 chord/bar) to **30%** (2/bar), vs **20%** always holding the home chord; in published studies even the best harmonisers agree with humans only ~38% while sounding comparably musical.
- **Combined chords (`chords.combined`)**: Keeps *every* moving chord heard in the recording untouched, and lays `suggested_chords` only into stretches where one chord (or `N`) stands still for **2+ bars** — always preserving the first bar as originally heard.
- **Flowing harmony (`chords.flowing`)**: Synthesizes a smooth, always-active guide voice in `A3–A#4` to sing over alongside a held home (Sa) and fifth (Pa) drone. At 25 Hz, it Gaussian-smooths the melody context (`σ = 0.75 s`), scores each candidate MIDI pitch by **consonance intervals** with the surrounding tune plus a `+1.2` bonus for chord tones (and `-0.3` penalty on Sa/Pa so it adds harmonic colour instead of doubling the drone), runs Viterbi DP with step-size movement cost `0.35·|Δp| + 1.5·(Δp≠0)`, and smooths transitions with a **1-second Hanning glide window**.

---

### 9. Chords over drones, power chords, slash bass & loop consensus

First-hand measurement corrected an earlier mistake in this project (full report: [`reports/Drone songs chords and signal processing.md`](reports/Drone%20songs%20chords%20and%20signal%20processing.md)):

| Drone loudness vs band | BTC model alone | App (no home rule) | App + home rule | App + drone subtracted |
|---|---|---|---|---|
| None | 88.9% | 91.8% | 91.8% | 88.5% |
| 0.7× | 88.9% | 91.8% | **92.3%** | 89.8% |
| 1.5× | 87.4% | 89.5% | **90.7%** | 90.3% |

- **Subtracting the drone hurts** at every level, and notch-filtering the drone's frequencies would also erase the singer's own Sa and Pa. So PlayThat **keeps chords on drone songs**.
- **Choosing the 3rd from the singer (`home_chord`)**: When instruments only hold root + fifth (e.g. F# + C#), BTC defaults to major. On *Nagumomu*, the singer spends **13.6%** of held time on the minor 3rd vs **3.1%** on the major → `F#m` (whereas *Raghuvamsa Sudha* is 3.5% vs 12.3% → `F#`). If neither 3rd dominates, it outputs `X5` (no 3rd).
- **Bass-guided harmony (`chords.follow_bass` + `listen.chords_over_bass`)**: Picks root and major/minor using the bass-stem foundation (0.76 vs 0.72 BTC raw on 11 labelled recordings), keeping BTC's 7th/sus/dim colour when held for ≥ 50% (`HELD_SEVENTH`) of the chord.
- **Power chords**: If the 3rd's chroma energy in the guitar/other stem is `< 0.25 × mean(root, 5th)`, downgrade to `X5`. For distortion-heavy riff songs, `riff_chords` reads chords beat-by-beat from transcribed guitar hits.
- **Slash bass**: Adds `/<bass>` when the bass stem holds a non-root consonant chord tone (2nd, 3rd, 5th, 7th) for ≥ 60% of the chord's beats — disabled when `has_bass=False` or `"drum": true`.
- **Fallback templates**: Without BTC, scores 9 chord qualities × 12 roots with **simplicity priors** (`-0.06` 7ths, `-0.08` sus/dim, `-0.10` aug) and Viterbi self-transition `0.85`.
- **Loop consensus (`listen.same_each_round`, `listen.ground`)**: Across repeated instances of section `A`/`B`, every round votes beat-by-beat on chords and bass notes, reporting agreement percentage in the chart.

---

### 10. Beat stabilization, compound meter & Laplacian form

- **Tempo continuity (`listen.one_speed`)**: Fixes half-time and double-time beat flips by finding the time-weighted median inter-beat gap and folding/inserting beats where local ratio sits near `0.5×` or `2×`. `facts.comfortable_speed` keeps 4/4 tapping between 75 and 160 bpm.
- **Meter & DBN re-decode (`facts.estimate_meter`, `facts.redecode`)**: Counts beats per bar; when counts deviate from clean 3 or 4 (IQR > 0.5), `madmom`'s `DBNDownBeatTrackingProcessor` re-decodes Beat This! activations across `{3..9}`.
- **Compound meter (`facts.is_compound`)**: Maps each onset to its fractional beat phase `[0, 1)` and compares hits near **triplets (`1/3`, `2/3`)** against **duple subdivisions (`1/4`, `1/2`, `3/4`)** to distinguish `6/8`, `9/8`, `12/8` from `2/4`, `3/4`, `4/4`.
- **Form (`facts.cluster_bars`, `listen.song_map`)**: Builds bar-synchronous features (`12` chroma + `13` MFCC, standardised), blends recurrence affinity `R` with sequential continuity `R_path`, and runs **McFee & Ellis (2014) Laplacian spectral segmentation** (`k = 2…5` chosen by largest eigengap). Short runs are merged (`shortest_part = max(4, round(bars / 24))`), repeats that diverge past the 75th percentile of within-label distances receive a prime (`A′`), and `listen.find_loop` finds the repeating bar cycle inside each section.

---

### 11. Indian classical svaras & gamakas

`indian.py` uses the **16-name Carnatic svara system** measured in cents above Sa (`0…1100¢`):
- **Stable-note segmentation**: Greedy split into stretches staying within `±30¢` of a local anchor for `≥ 80 ms`; snaps to the nearest allowed svara.
- **Transition classification**:
  - **Glide (`jaru`)**: Span `≥ 100¢` and monotonic (`≥ 85%` of frame diffs share direction).
  - **Kampita (oscillation)**: Hysteresis cycle counter requiring `≥ 2` full cycles with peak-to-peak excursion `≥ 50¢`.
  - **Grace (`anusvara`)**: Short transition below glide/kampita thresholds.
- **Raga & tala**: Matches held svaras and transitions against `ragas.json` (arohana/avarohana tables) and uses `.venv-iam` (`compiam` + `Essentia`) when installed for tonic/raga/tala/sama; Hindustani/Punjabi/Urdu songs rename Adi/Rupaka to **Keherwa / Dadra**.

---

### 12. Stereo soundstage & mono loss

PlayThat's own analysis loads mono; only Demucs hears stereo. Mid/side measurements over 90 s per song (`research_notes/Drone songs chords and signal processing/measurements_on_this_project.md`):

| Recording (90 s) | Stereo width | Mono energy loss per note (median / worst) | Mono vs L / R chord agreement |
|---|---|---|---|
| *Iron Man* | Very wide | −1.5 / −3.2 dB | 90% / 75% |
| *B.Y.O.B.* | Wide | −0.9 / −2.2 dB | 83% / 85% |
| *Sanson Ki Mala* | Wide | −0.7 / −1.6 dB | 77% / 82% |
| *The Fruits* | Wide | −0.6 / −1.3 dB | 91% / 87% |
| *La Llorona* | Wide | −0.5 / −0.9 dB | 95% / 94% |
| *Lonely Day* | Wide | −0.3 / −1.0 dB | 95% / 98% |

*Nee Choopule*, *Raghuvamsa Sudha*, *Nagumomu*, *Fly Me To The Moon*, and the Saraga Malkauns copy are effectively mono — stereo methods cannot help those files. Stereo chord tests remain unproven until tested against stereo ground truth.

---

### 13. Label-free verification: PSD fidelity

For real songs without sheet-music annotations, `tests/test_psd_fidelity.py` verifies transcriptions directly in the audio domain:

1. Synthesize `bass`, `vocal_line`, and `chords` back into soft harmonic tones (`sin + 0.4·sin(2ω) + 0.15·sin(3ω)`) **at the recording's own `tuning_cents`**.
2. Compute log-compressed 36-bin/octave CQT spectra (`C1–C7`, 93 ms hop) for both the harmonic recording and the synthesized parts.
3. Compute **cosine similarity** and **coverage** per active frame:
   - **Bass**: below `200 Hz` (compared against non-drum instruments if `"drum": true`).
   - **Vocal**: full band vs the isolated `vocals` stem.
   - **Chord**: `130–2000 Hz`, folded into `36` pitch-class bins (octave-invariant).
   - **`silence_fp`**: fraction of synthesized energy falling inside silent recording frames (< 5% of 95th-percentile RMS).
4. **Tritone control**: Every score must beat the *exact same transcription shifted +6 semitones* (a tritone off), and `silence_fp < 5%`.
5. Outputs compact `RdBu` difference spectrograms (`tests/reports/plots/psd_diff_*.jpg`, blue = missed in recording, red = hallucinated).

---

## Pipeline & data flow

```mermaid
flowchart TD
    A["Input video / audio"] --> B["1 · ffmpeg → mix.wav<br/>(optional start/end clip)"]
    B --> C["2 · Demucs htdemucs_6s<br/>vocals · bass · drums · guitar · piano · other"]
    C --> D["3 · style.hear_texture<br/>drone stays() · bass RMS"]
    B --> E["4 · chords.tuning → in_tune()<br/>Beat This! + one_speed + BTC"]
    C --> F["5 · MuScriptor (or Basic Pitch / Transkun)<br/>coverage retry if vocal/bass &lt; 0.7"]
    C --> G["6 · listen.sung_line + write_tune<br/>vocal_line (25 Hz) · layers.melody"]
    C --> H["7 · listen.played_line + phrases<br/>lead_line · layers.lead · breath ticks"]
    C --> I["8 · listen.lowest_line + is_drum<br/>layers.bass (or lowest steady voice)"]
    E & G & H --> J["9 · chords.follow_bass · home_chord<br/>suggested · combined · flowing"]
    C --> K["10 · lyrics.py (mlx-whisper large-v3-turbo)<br/>word timestamps + romanisation"]
    B & E --> L["11 · facts.estimate_meter · key · sections<br/>(Laplacian + loop consensus)"]
    K & D & J --> M["12 · style.guess_style · vocal_types<br/>+ indian.py (Sa, svaras, gamakas, raga, tala)"]
    M --> N["result.json (contract v2) + cached glow PNGs"]
```

When you open a song in `piano-coach.html`, the browser runs:
1. `SongCore.normalizeResult` + `applyOverrides` (non-destructive)
2. `SpectralView.mount` (five-layer CQT glow canvas via `/api/glow` or fallback grid)
3. `LessonUI.mount` (*Hear it* / *Understand it*)
4. `StudioUI.mount` + `Arrange.cover` + `Instruments.fit` + `Difficulty.score` (*Play it*)
5. `SingAlong.mount` (Web Audio stems, pitch lane, flowing harmony pad, karaoke) (*Sing it*)
6. `Timeline.mount` + MIDI/stem zip export (*Make it yours*)

---

## The result contract (`result-v2`)

Full schema: [`docs/superpowers/contracts/result-v2.md`](docs/superpowers/contracts/result-v2.md). Key points:
- All times are absolute seconds in the original recording. Notes are `{t, d, p, a, h?}`.
- Core v2 additions: `tuning_cents`, `tonic_hz`, `chords[]` (`source: "heard"|"home"`, `roman`), `suggested_chords[]` (`source: "suggested"`), `combined_chords[]`, `flow` (`{fps, t, home, pitch}`), `vocal_line`, `lead_line`, `phrases[]`, `layers.lead`, `layers.bass.drum`, per-note `deg`.
- All readers tolerate missing keys (old jobs still open cleanly).
- Unit tests run against the hand-made 24-bar fixture `tests/fixtures/song_aba.json`.

---

## Standalone learning & inspection tools

| Tool | Purpose |
|---|---|
| `piano-coach.html` | Full PlayThat app — theory drills, sticky keyboard, 5-stage song workbench, integrated **Five Layers spectral viewer**. |
| `ear.html` | Focused ear-training page for beat counting, mute-for-2-bars clap test, tap tempo, and manual song-part editing. |
| `student.html` + `student.js` | Guided one-question-per-listen active study following Yale MUSI 112 (first listen → beat → melody contour draw → bass → drone → changes → form → listen again). |
| `tools/inspect_audio.py` | Renders compact (< 95 KB) multi-panel diagnostic JPEGs (waveform/RMS, log-f CQT spectrogram, chromagram, melody/bass f0 contours, optional `result.json` overlays) + JSON stats. |
| `jobs/lines-full/make.py` | Batch builder for multi-song spectral comparison pages with pre-rendered stem/synthesis audio (`m`, `b`, `mb`, `f`, `mf`, `c`, `x`, `g`, `vc`, `vx`, `vg`, `s`). |

---

## Testing & evaluation

```bash
.venv/bin/python -m pytest --ignore=.env -q                       # Python unit tests (fast, no GPU)
.venv/bin/deno test --allow-read tests/                           # JS pure module tests (incl. spectral.js)
.venv/bin/python -m pytest --ignore=.env -m slow -q               # Synthetic songs with exact ground truth
.venv/bin/python -m pytest --ignore=.env tests/test_psd_fidelity.py -m real   # Label-free PSD checks
.venv/bin/python -m pytest --ignore=.env -m real -q               # Annotated real datasets (needs tests/data/)
```

---

## Measured accuracy & known weak spots

Comparison of cached annotated dataset baseline (`tests/reports/baseline-before-ds.json`) vs post-fix cross-genre benchmark (`tests/reports/after-benchmark.json`, smaller subset `n` shown in brackets where updated):

| Style | Metric | Before | After |
|---|---|---|---|
| **western** | beat F | 0.87 (14) | **0.99** (2) |
| **western** | downbeat F | 0.52 (14) | **0.98** (2) |
| **western** | meter correct | 0.57 (14) | **1.00** (2) |
| **western** | chords maj/min | 0.71 (14) | **0.98** (2) |
| **western** | chords sevenths | 0.65 (14) | **0.77** (2) |
| **western** | bass note F1 | 0.11 (7) | **0.85** (2) |
| **western** | melody note F1 | 0.04 (13) | **0.44** (2) |
| **western** | lyrics WER *(lower better)* | 0.40 (11) | **0.06** (2) |
| **jazzpop** | chords maj/min | 0.64 (2) | **0.94** (1) |
| **jazzpop** | chords sevenths | 0.34 (2) | **0.40** (1) |
| **classical** | downbeat F / meter | 0.00 / 0.00 (6) | **0.81 / 1.00** (1) |
| **indian-classical** | tonic error ¢ *(lower better)* | 600 (5) | **207** (6) |
| **indian-classical** | tala top-1 | 0.00 (5) | **0.50** (6) |
| **indian-classical** | raga top-3 | 0.00 (5) | **0.33** (6) |
| **indian-classical** | sama F | 0.26 (5) | **0.39** (5) |
| **indian-classical** | section boundaries | 0.83 (3) | **0.83** (3) |

**Current known weak spots**
- Whole-song home key on a few tracks (*Iron Man*, *reincarnated*)
- *Rocky Road To Dublin* meter still reported `4/4` instead of `9/8` slip jig
- *Nagumomu* bass silent in sections `B1/C/B2`
- *Jenny & Screech* part 1 after 2:00 had elevated `silence_fp` (9.7%)
- Dense polyphonic `instrument_note_f1` remains low (0.00–0.26); exact note-for-note transcription is not yet reliable on full band mixes — which is why PlayThat focuses on the five musical layers and two-stage lead-sheet arranging.

---

## Repository map

| Path | Role |
|---|---|
| `serve.py` | Local HTTP server, serial job queue, pause/resume/cancel, HTTP Range static files, cached `/api/glow` CQT spectrograms, `/api/meter`, `/api/lyrics`, `/api/export`, `/api/fetch`. |
| `pipeline.py` | Orchestration: ffmpeg, Demucs, MuScriptor/Basic Pitch/Transkun, coverage retries, `add_lines`, `add_harmony`, `add_indian`, `apply_meter`. |
| `listen.py` | Ear DSP: `pulse`, `one_speed`, `write_tune`, `alone`, `follow`, `hum`, `pad`, `low_sound`/`lowest_in`/`lowest_line`, `is_drum`/`drum_below`, `lead_line`, `played_line`, `phrases`, `harmony_jumps`, `chords_over_bass`, `same_each_round`, `song_map`. |
| `chords.py` | Concert-pitch calibration (`tuning`, `in_tune`), BTC chord recognition, `follow_bass`, `home_chord`, power/slash rules, `suggested`, `combined`, `flowing`, librosa fallback. |
| `facts.py` | Meter & DBN re-decode, compound detection, Krumhansl key, enharmonic spelling, Roman numerals & degrees, `home_hz`, Laplacian spectral segmentation. |
| `style.py` | Drone `stays()`, `texture_of`, `has_bass`, vocal type classifier (`sung`/`rap`/`scream`/`none`), cross-genre style guess. |
| `lyrics.py` | `mlx-whisper` word timestamps, MMS forced alignment of pasted lyrics, romanisation. |
| `indian.py`, `iam_worker.py`, `ragas.json` | 16-name svara quantisation, glide/kampita/grace gamakas, raga table & matching, tala subprocess worker. |
| `cover_style.py` | Reference piano-cover style statistics (Transkun → preset). |
| `piano-coach.html` | Main single-page learning interface with the spectral Five Layers design. |
| `spectral.js` | Reusable Five Layers spectral canvas module (CQT glow, curves, notes, degrees, phrases, Heard/Combined/Suggested chords, zoom, playhead). |
| `song-core.js` | Result normalisation, overrides, Roman numerals, scale degrees, MIDI writer. |
| `arrange.js` | Two-stage lead-sheet → piano cover engine (genre textures, reharm, pedal, difficulty arc). |
| `instruments.js` | Profiles, `fit()` search (shift/capo/harmonica position), notation (staff/sargam/tab/beatbox). |
| `difficulty.js` | Measured 0–100 difficulty per instrument. |
| `lesson.js`, `lesson-ui.js` | Craig Wright Listening Guide, units, exercises, conducting/kriya patterns, cross-song compare. |
| `singalong.js` | Sing-along panel: backing track stems, guide slider, spectral pitch lane, flowing harmony pad, karaoke. |
| `timeline.js`, `studio-ui.js` | Interactive studio timeline and play-it-on/fit/difficulty/notation controls. |
| `ear.html`, `student.html`, `student.js` | Standalone beat/form drill and guided active-listening pages. |
| `tools/inspect_audio.py`, `tools/s2_search.py` | Multi-panel audio diagnostic plotter and literature search helper. |
| `tests/` | pytest unit/synthetic/real/PSD suites, Deno JS suites, manifest, baseline & after reports. |
| `reports/`, `research_notes/`, `docs/` | Drone-chords report, DSP/harmony/soundstage research notes, music-priors review, result contract. |

---

## Licences & data

- No song audio, stems, lyrics, or model weights are committed (`models/`, `jobs/`, `downloads/`, `tests/data/` are git-ignored). Analyse only music you have the right to use.
- Optional Indian-music extras **compiam** and **Essentia** are AGPL-3.0.
- Evaluation datasets retain their own licences (several are CC BY-NC-SA) and are used locally only.
- Craig Wright's Yale *Listening to Music* (MUSI 112) course is referenced for pedagogical structure; lesson text is generated locally from templates and the song's facts.
