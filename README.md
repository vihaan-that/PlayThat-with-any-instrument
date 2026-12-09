# PlayThat *(with any instrument)*

**Drop in a song. Learn it, play it, sing it, make it yours — on whatever instrument you have.**

PlayThat is a local web app for music learners. You give it a video or audio file of a song and it
works out the song's facts — beat, bars, meter, key, chords (as names *and* as I–IV–V), the vocal
melody, the bass line, every instrument part, sections (A / B / A′), the words with timings, the
style, and, for Indian music, Sa, svaras, gamakas, raga suggestions and tala. Then it turns those
facts into:

| Stage | What you get |
|---|---|
| **Hear it** | A *Listening Guide* in sync with playback, in the style of Craig Wright's Yale course *Listening to Music* (MUSI 112): what to listen for, and when. |
| **Understand it** | Lesson units in Wright's order (instruments → rhythm → melody → harmony → bass → form → texture), auto-generated listening exercises, conducting/kriya drills, cross-song comparisons. |
| **Play it** | An arrangement fitted to *your* instrument: keyboard (two-hand cover), guitar (chords/strums/tab), bansuri (sargam + fingering), harmonica (Richter tab with bends), or voice. Transposition, capo and harmonica position are chosen for you and can be overridden. |
| **Sing it** | Sing-along: backing track (all stems but vocals), guide-voice slider, scrolling pitch lane, karaoke words, loop & slow-down. |
| **Make it yours** | Studio: an instrument-layer timeline with scale-degree view, chord edits, per-section texture, reharmonisation, a continuous difficulty slider, and multitrack MIDI + stem export for any DAW. |

Everything runs **on your machine** (Apple Silicon, PyTorch MPS). No cloud, no account.

> Status: research prototype under active development. See [How good is it?](#how-good-is-it) for
> honest measured scores — the app is strong on beats, bars, meter and chords; melody/instrument
> note transcription on dense mixes and Carnatic raga/tala are still weak.

---

## Contents

1. [Quick start](#quick-start)
2. [Application architecture](#application-architecture)
3. [Process: what happens when you drop a song](#process-what-happens-when-you-drop-a-song)
4. [Data flow](#data-flow)
5. [The result contract](#the-result-contract)
6. [Music priors and research](#music-priors-and-research) (full write-up: [`docs/research-music-priors.md`](docs/research-music-priors.md))
7. [Testing and evaluation](#testing-and-evaluation)
8. [How good is it?](#how-good-is-it)
9. [Repository map](#repository-map)
10. [Licences and data](#licences-and-data)

---

## Quick start

Requirements: macOS on Apple Silicon (developed on an M5 with 16 GB), Python 3.11, `ffmpeg`, and
optionally [Deno](https://deno.com) for the page-logic tests.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt   # torch, librosa, demucs, beat-this, mlx-whisper, …
.venv/bin/python serve.py                         # → http://localhost:8000
```

Open <http://localhost:8000>, drop a video or audio file (or paste a link), and wait a few minutes.
Models download on first use into `models/` (git-ignored).

Optional Indian-music extras (compiam + Essentia, which pin old numpy/torch) live in a second venv
that the main app calls as a subprocess:

```bash
python3.11 -m venv .venv-iam && .venv-iam/bin/pip install compiam essentia
```

Without it PlayThat falls back to a Krumhansl key root for Sa and torchfcpe for pitch, and reports
no tala.

Command-line run without the page:

```bash
.venv/bin/python pipeline.py song input.mp4 [start_s] [end_s]
```

---

## Application architecture

One Python server does all slow work, one job at a time; the page does everything that must feel
instant (arranging, fitting, notation, difficulty, lessons) in pure JavaScript modules that are
unit-tested with Deno against saved results.

```mermaid
flowchart LR
    subgraph Browser["Browser — piano-coach.html (single page)"]
        direction TB
        UI["Main page<br/>drop a song · stages · player · keyboard"]
        subgraph Pure["Pure JS modules (Deno-tested)"]
            SC["song-core.js<br/>normalizeResult · applyOverrides<br/>Roman numerals · MIDI writer"]
            AR["arrange.js<br/>two-stage piano cover engine"]
            IN["instruments.js<br/>profiles · fit() · tab · sargam · beatbox"]
            DF["difficulty.js<br/>0–100 measured difficulty"]
            LE["lesson.js<br/>listening guide · units · exercises · compare"]
            TL["timeline.js<br/>layers · scale-degree view · edits"]
        end
        subgraph Views["UI modules"]
            LU["lesson-ui.js"]
            SA["singalong.js<br/>Web Audio stems · pitch lane · karaoke"]
            ST["studio-ui.js<br/>play-it-on · fit · difficulty · notation"]
        end
        UI --> Views --> Pure
    end

    subgraph Server["serve.py — ThreadingHTTPServer :8000"]
        direction TB
        API["/api/transcribe · /api/job · /api/jobs<br/>/api/job/pause|resume|cancel<br/>/api/meter · /api/lyrics · /api/export · /api/fetch"]
        Q["Job runner<br/>GPU_LOCK: one heavy job at a time<br/>Control: pause / resume / cancel"]
        STAT["Static files with HTTP Range<br/>(seekable video + stems)"]
        API --> Q
    end

    subgraph Pipe["Analysis (Python, .venv, torch MPS)"]
        direction TB
        PL["pipeline.py<br/>orchestrates stages"]
        CH["chords.py<br/>BTC + power / slash rules"]
        FA["facts.py<br/>meter · key · sections"]
        STY["style.py<br/>style · vocal type per section"]
        LY["lyrics.py<br/>Whisper · MMS forced align"]
        IND["indian.py<br/>Sa · svaras · gamakas · raga · tala"]
        CS["cover_style.py<br/>learn a style from a reference cover"]
        PL --> CH & FA & STY & LY & IND
    end

    IAM[".venv-iam / iam_worker.py<br/>compiam + Essentia<br/>(subprocess → JSON)"]
    DISK[("jobs/&lt;id&gt;/<br/>mix.wav · sep/ stems<br/>result.json · overrides")]

    Browser -- "HTTP / JSON" --> Server
    Q --> PL
    IND -. subprocess .-> IAM
    PL --> DISK
    STAT --> DISK
```

**Design rules that shape the architecture**

- **Memory is tight (16 GB, MuScriptor-large alone ≈ 2.6 GB).** Models load one at a time, Whisper
  is freed after use, the GPU cache is emptied between stages, and only one server ever runs.
- **Never re-transcribe for an edit.** Every automatic fact has an override; overrides re-run only
  what depends on them (e.g. `/api/meter` rebuilds bars, chord re-strikes and the cover, not the notes).
- **Never teach a wrong fact with confidence.** Every fallible fact carries `conf`; below 0.6 the
  lesson says "probably …" and exercises never quiz on it.
- **The learner sees no expert setup.** Mode, engine and range are folded under *More options*.

---

## Process: what happens when you drop a song

```mermaid
sequenceDiagram
    actor L as Learner
    participant P as Page
    participant S as serve.py
    participant R as pipeline.run
    participant D as jobs/{id}/

    L->>P: drop video / paste link
    P->>S: POST /api/transcribe (file, mode=song)
    S->>S: create job, take GPU_LOCK
    S-->>P: {id}
    loop every ~1 s
        P->>S: GET /api/job?id=
        S-->>P: {stage, pct}
    end
    S->>R: run(src, work, mode, progress, control)
    R->>D: mix.wav, stems, result.json
    R-->>S: result (contract v2)
    S-->>P: done + result
    P->>P: normalizeResult → applyOverrides
    P->>L: Hear → Understand → Play → Sing → Make it yours
    opt learner corrects a fact
        L->>P: e.g. meter = 9/8, or paste lyrics
        P->>S: POST /api/meter or /api/lyrics
        S-->>P: updated result (no re-transcription)
    end
    opt export
        P->>S: POST /api/export (MIDI bytes)
        S-->>L: zip: song.mid + stems + README
    end
```

### Pipeline stages (`pipeline.run`, mode `song`)

```mermaid
flowchart TD
    A["Input video/audio"] --> B["1 · ffmpeg → mix.wav<br/>(optional start/end range)"]
    B --> C["2 · Demucs htdemucs_6s<br/>vocals · bass · drums · guitar · piano · other"]
    B --> D["3 · MuScriptor (multi-instrument transcription)<br/>35 instrument groups → layers"]
    C --> E{"vocal / bass<br/>coverage &lt; 0.7?"}
    D --> E
    E -- yes --> F["re-transcribe the isolated stem<br/>keep the fuller result"]
    E -- no --> G
    F --> G["4 · mono_line + fit_range<br/>melody (RH) · bass (LH)"]
    D -. "model unavailable" .-> BP["fallback: Basic Pitch on stems<br/>+ Transkun if a real piano part"]
    BP --> G
    C --> W["5 · lyrics.py — mlx-whisper large-v3-turbo<br/>word timestamps, then model freed"]
    B --> H["6 · Beat This! → beats + downbeats"]
    C --> I["7 · chords.py — BTC 170-class on CPU<br/>+ power-chord + slash-bass rules<br/>→ snapped to bass attacks, re-struck each bar"]
    H --> I
    H --> J["8 · facts.estimate_meter<br/>median beats/bar → DBN re-decode {2..9}<br/>compound from onsets/beat"]
    H --> K["9 · facts.sections — bar-sync chroma+MFCC<br/>clustered → A / B / A′"]
    G & I --> M["10 · facts.estimate_key<br/>Krumhansl–Kessler profiles"]
    C --> N["11 · style.py — style guess +<br/>sung / rap / scream / none per section"]
    N --> O{"indian-film or<br/>indian-classical?"}
    O -- yes --> P2["12 · indian.py — Sa, svaras, gamakas,<br/>raga top-3, tala candidates"]
    O -- no --> Q
    P2 --> Q["13 · rebuild_accompaniment → result.json"]
    W & J & K & M --> Q
```

Other modes: **piano** (Transkun note-for-note on the mix) and **guitar** (Demucs guitar stem →
MuScriptor guitar groups, Basic Pitch fallback). Both share stages 6–13.

---

## Data flow

How the raw audio becomes the facts, and how the facts become everything the learner sees.

```mermaid
flowchart LR
    subgraph Audio
        MIX["mix.wav"]
        VOC["vocals.wav"]
        BAS["bass.wav"]
        DRM["drums.wav"]
        GTR["guitar / other.wav"]
    end

    subgraph Facts["result.json (contract v2)"]
        LAY["layers{melody, bass, &lt;group&gt;…}<br/>notes {t,d,p,a,h}"]
        BT["beats · downbeats · tempo · meter"]
        CHD["chords {t,d,name,bass,conf}"]
        KEY["key · key_confidence"]
        SEC["sections {t,d,label,vocal,conf}"]
        WRD["words · lines (+roman)"]
        STL["style · style_scores"]
        INDF["tonic_hz · svaras · raga_suggestions · tala_candidates"]
        STM["stems{…} URLs"]
    end

    MIX --> BT & LAY & SEC & CHD
    VOC --> LAY & WRD & SEC
    BAS --> LAY & CHD
    GTR --> CHD
    DRM --> BT
    LAY & CHD --> KEY
    VOC & GTR & CHD --> STL
    MIX & VOC --> INDF
    VOC & BAS & DRM & GTR --> STM

    OVR[("overrides<br/>(saved per song,<br/>original kept)")]

    subgraph Page["Page (pure functions of facts + overrides)"]
        N1["SongCore.normalizeResult<br/>+ applyOverrides"]
        GUIDE["Listening Guide · units · exercises"]
        FIT["Instruments.fit → shift / capo / position"]
        COV["Arrange.cover → RH/LH notes, pedal, reharms"]
        NOT["notation: staff · sargam · tab · chord boxes"]
        DIF["Difficulty.score 0–100"]
        SING["Sing-along: stems − vocals, pitch lane, words"]
        TLN["Timeline + MIDI/zip export"]
    end

    Facts --> N1
    OVR --> N1
    N1 --> GUIDE & FIT & SING & TLN
    FIT --> COV --> NOT
    COV --> DIF
    DIF -- "slider picks textures until score matches" --> COV
    COV --> TLN
    TLN -- "chord / section / meter edits" --> OVR
```

---

## The result contract

All modules talk through one JSON shape, documented in
[`docs/superpowers/contracts/result-v2.md`](docs/superpowers/contracts/result-v2.md). The essentials:

- All times are absolute seconds in the original video. Notes are `{t, d, p, a, h?}`.
- Every fact that can be wrong carries `conf` (0–1).
- Readers must go through `SongCore.normalizeResult` / `applyOverrides` and tolerate missing keys
  (old results only have `layers`, `chords`, `beats`, `tempo`).
- A hand-made 24-bar ABA fixture (`tests/fixtures/song_aba.json`) lets every page module be tested
  without running the pipeline.

---

## Music priors and research

PlayThat is deliberately **rule-based on top of learned perception**: neural models hear (separate,
transcribe, track beats, recognise chords); explicit music-theory priors decide (key, meter, chord
vocabulary, sections, arrangement, instrument fit). Priors are explainable, overridable and testable
— which is what a learner needs. The full, cited write-up is in
**[`docs/research-music-priors.md`](docs/research-music-priors.md)**. Summary:

| Area | Prior used | Where |
|---|---|---|
| Key | Krumhansl–Kessler major/minor tonal-hierarchy profiles, correlated with a duration-weighted pitch-class histogram (notes + chord tones) | `facts.py` |
| Chords | BTC large vocabulary (170 classes); **power chord** when the 3rd's chroma < 0.25 × mean(root, 5th); **slash bass** from the bass stem; fallback templates with a *simplicity prior* (extended chords must beat triads by 0.06–0.10) and a Viterbi self-transition of 0.85 | `chords.py` |
| Harmonic rhythm | Chords snap to real bass attacks and are re-struck on every downbeat | `pipeline.py` |
| Meter | Beats-per-bar = median downbeat spacing; ambiguous cases re-decoded by a DBN over {2…9}; compound vs simple from 3 vs 2 onsets per beat | `facts.py` |
| Form | Bar-synchronous chroma + MFCC, clustered (k = 2–5), short segments (< 4 bars) merged, labelled by first appearance A, B, A′ (Wright's convention, not "verse/chorus") | `facts.py` |
| Melody / bass | Monophonic line extraction, register fitting (melody median ≈ MIDI 70, bass ≈ 40), coverage check against the isolated stem (≥ 0.7) | `pipeline.py` |
| Style | Drone strength + low chord-change rate → Indian classical; absent 3rds + spectral flatness → metal; rap share > 50 % → hip-hop; > 30 % 7th/9th/6th chords → jazz-pop; compound meter → folk | `style.py` |
| Vocal type | Voiced-frame ratio + within-note pitch stability (cents) → sung / rap / scream / none | `style.py` |
| Carnatic | 16-name svara system in cents above Sa; stable segment ≥ 80 ms within ±30 ¢ snaps to a svara; glide ≥ 100 ¢; kampita = ≥ 2 oscillation cycles ≥ 50 ¢ p2p; ≈ 30-raga arohana/avarohana table with sources; tala = bar length → Adi 8 / Rupaka 3 / Misra Chapu 7 / Khanda Chapu 5 | `indian.py`, `ragas.json` |
| Piano cover | Two-stage lead-sheet → piano (PiCoGen/Etude); melody always on top; LH C2–C4; no close 3rds below C3; span ≤ 12 (≤ 14 at level 3); texture constant within a section; chorus thickening; Chopin-nocturne LH for the romantic-jazz family; ≤ 1 reharmonisation per 4 bars, at cadences only | `arrange.js` |
| Instrument fit | Search −11…+11 semitones × capo 0–7 × harmonica positions 1/2/3, scored by in-range share (hard), native-note share (natural bansuri holes, unbent harmonica notes, open guitar shapes) and closeness to the original key | `instruments.js` |
| Difficulty | Measured, not counted: notes/s per hand, polyphony, hand displacement, span; guitar changes/bar & fret movement; half-holes / bends per minute; leaps; vocal range | `difficulty.js` |
| Pedagogy | Craig Wright's active-listening order and tools (Listening Guide, Listening Exercises, conducting patterns, bass-first harmony, ostinato, cross-style comparison) | `lesson.js` |

Key literature findings that drove decisions:

- **Note-for-note transcription makes bad covers.** In PiCoGen2's listening test (52 listeners,
  1–5): transcription 1.48, Pop2Piano 2.71, two-stage lead-sheet → piano 3.48, human 4.30. Melody-chroma
  accuracy does *not* predict quality → PlayThat arranges from a lead sheet and does not optimise chroma.
- **Explicit structure helps** (Etude, ICASSP 2025: Extract → Structuralize → Decode) → PlayThat's
  facts are exactly the Extract + Structuralize stages.
- **No published method** was found for monophonic range transposition or harmonica tablature → both
  designed here from first principles and the Richter layout.
- **Svara form depends on context** (Carnatic svara-form studies) → gamakas are labelled, not hidden.
- **Visual pitch feedback helps learners; feedback should support, not grade** → the pitch lane and
  wording.

---

## Testing and evaluation

Tests were written **before** each module, and every module had to hold or beat the baseline.

```mermaid
flowchart LR
    U["unit (pytest + deno)<br/>&lt; 5 s · hand-written cases"] --> SY["synthetic (-m slow)<br/>songs rendered from a known score<br/>exact notes/chords/bars/sections"]
    SY --> RE["real (-m real)<br/>annotated datasets, one process per item,<br/>10-min hard limit, GPU freed between items"]
    RE --> RC["per-style report card<br/>tests/reports/*.md"]
    PG["page (deno test)<br/>arrange · instruments · difficulty ·<br/>lesson · timeline · singalong · studio"] --> CQ["cover quality rules<br/>playability · melody on top ·<br/>texture consistency · level ordering"]
```

```bash
.venv/bin/pytest -q                 # unit
.venv/bin/pytest -q -m slow         # synthetic songs
.venv/bin/pytest -q -m real         # real annotated recordings (needs tests/data/)
deno test tests/                    # page modules
```

Metrics are computed with `mir_eval`: note F1 (onset ±50 ms, pitch ±50 ¢), coverage, beat/downbeat
F-measure, chord accuracy (maj/min and sevenths), section boundary hit (±2 bars), lyrics WER, tonic
error in cents, raga top-3, tala top-1, sama F, and wall time per minute of audio.

Real test data (never committed, `tests/data/`): BabySlakh, Tiny AAM, GuitarSet, MedleyDB sample,
vocadito, JamendoLyrics, Saraga 1.5 Carnatic/Hindustani, POP909 (MIDI only), MusicNet.

---

## How good is it?

Latest real-data check, 35 of 50 recordings (`tests/reports/2026-12-08-integration.md`). **Bold** =
now, (brackets) = baseline before integration.

| Style | Strong | Weak |
|---|---|---|
| western | beat F **0.92** (0.86), downbeat F **0.81** (0.00), meter **0.89** (0.00), chords maj/min **0.72**, lyrics WER **0.39** (1.00), sections **0.51** (0.00) | melody note F1 **0.03**, bass note F1 **0.11** (0.77 — a regression to fix), instrument note F1 **0.05** |
| jazz-pop | beat F **0.99**, downbeat F **1.00**, chords maj/min **0.64** (0.45) | sevenths **0.34**, note F1 ≈ 0 |
| synth-pop | lyrics WER **0.54** (1.00) | — |
| indian-classical | section boundaries **0.83** | tonic error 600 ¢, raga top-3 0, tala top-1 0, sama F 0.26 |

Honest reading: the rhythmic and harmonic skeleton (beats, bars, meter, chords, sections, words) is
usable; exact note transcription on full mixes and Carnatic tonic/raga/tala need more work. The app
marks low-confidence facts as "probably …" so the lesson does not teach them as certain.

---

## Repository map

| Path | Role |
|---|---|
| `serve.py` | HTTP server, job queue, pause/resume/cancel, Range-enabled static files, export zip |
| `pipeline.py` | Orchestration: ffmpeg, Demucs, MuScriptor/Basic Pitch/Transkun, coverage retries, beats |
| `chords.py` | BTC chord recognition, power/slash rules, librosa fallback with simplicity prior |
| `facts.py` | Meter, Krumhansl key, sections (A/B/A′) |
| `style.py` | Style guess and per-section vocal type |
| `lyrics.py` | mlx-whisper transcription, MMS forced alignment of pasted lyrics, romanisation |
| `indian.py`, `iam_worker.py`, `ragas.json` | Sa, svaras, gamakas, raga suggestions, tala (compiam/Essentia in `.venv-iam`) |
| `cover_style.py` | Style statistics from a reference piano cover (Transkun → stats → preset) |
| `piano-coach.html` | The single-page app shell |
| `song-core.js` | Result normalisation, overrides, Roman numerals, MIDI |
| `arrange.js` | Piano cover engine (genre textures, levels, reharm, pedal) |
| `instruments.js` | Instrument profiles, fit, notation (staff/sargam/tab), harmonica table, beatbox |
| `difficulty.js` | Measured difficulty 0–100 per instrument |
| `lesson.js`, `lesson-ui.js` | Wright-style Listening Guide, units, exercises, conducting, compare |
| `singalong.js` | Sing-along panel |
| `timeline.js`, `studio-ui.js` | Studio timeline and play-it-on controls |
| `glossary.json` | Plain-language glossary pop-ups |
| `demo/` | Stand-alone demos of the lesson, sing-along, studio and timeline |
| `tests/` | pytest + Deno suites, dataset loaders, metrics, reports |
| `docs/superpowers/` | Design spec, implementation plan, research notes, result contract |
| `tools/s2_search.py` | Semantic Scholar lookup used for the literature review (reads `S2_API_KEY` from `.env`) |

---

## Licences and data

- No song audio, stems, lyrics or model weights are in this repository (`models/`, `jobs/`,
  `downloads/`, `tests/data/` are git-ignored). Analyse only music you have the right to use.
- Optional dependencies **compiam** and **Essentia** are AGPL-3.0; check what that means for you
  before distributing a build that includes them.
- Test datasets keep their own licences (several are CC BY-NC-SA) and are used for local
  evaluation only.
- Craig Wright's course is referenced for its teaching method; lesson text is generated from
  templates and the song's own facts, not copied from the course.
