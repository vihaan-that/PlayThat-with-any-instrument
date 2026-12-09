# Research: music priors in PlayThat

PlayThat splits the work in two:

- **Perception** — learned models that hear: source separation, note transcription, beat tracking,
  chord recognition, speech recognition, pitch tracking.
- **Priors** — explicit, documented music knowledge that decides what the perception *means*: which
  key, which meter, which chord vocabulary, where sections begin, how to arrange for two hands, how
  to fit a melody to a bansuri.

Why priors rather than one end-to-end model? For a learner the app has to be **explainable** ("this
is A minor because A, C and E dominate the melody"), **overridable** (every prior has a UI override
that re-runs only what depends on it), **testable** (each prior is a pure function with unit tests)
and **honest** (each prior emits a confidence; below 0.6 the lesson says "probably …"). The
literature also shows that the most "accurate" end-to-end output is not the most musical (see §7).

Every number below is in the code; file references point to where.

---

## 1 · Perception layer (what the priors sit on)

| Task | Model | Reference |
|---|---|---|
| Source separation | Demucs `htdemucs_6s` (vocals, drums, bass, guitar, piano, other) | Rouard, Massa & Défossez, *Hybrid Transformers for Music Source Separation*, ICASSP 2023 |
| Multi-instrument notes | MuScriptor (35 instrument groups) | — |
| Fallback notes | Basic Pitch | Bittner et al., *A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation*, ICASSP 2022 |
| Solo piano | Transkun | Yan, Cwitkowitz & Duan, *Skipping the Frame-Level: Event-Based Piano Transcription with Neural Semi-CRFs*, NeurIPS 2021 |
| Beats + downbeats | Beat This! | Foscarin, Schlüter & Widmer, *Beat this! Accurate beat tracking without DBN postprocessing*, ISMIR 2024 |
| Odd-meter re-decode | madmom DBN (CPJKU fork) | Böck, Krebs & Widmer, *Joint Beat and Downbeat Tracking with Recurrent Neural Networks*, ISMIR 2016 |
| Chords | BTC, large vocabulary (170 classes) | Park et al., *A Bi-Directional Transformer for Musical Chord Recognition*, ISMIR 2019 |
| Lyrics | mlx-whisper large-v3-turbo | Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision*, ICML 2023 |
| Lyric alignment | torchaudio MMS forced aligner | Pratap et al., *Scaling Speech Technology to 1,000+ Languages*, 2023 |
| Indian tonic | Essentia `TonicIndianArtMusic` | Salamon, Gulati & Serra, *A Multipitch Approach to Tonic Identification in Indian Classical Music*, ISMIR 2012 |
| Carnatic pitch / tala | compiam `FTAResNetCarnatic`, `BeatThisCarnatic` | Genís Plaja-Roglans et al., compiam (MTG) |
| Evaluation | mir_eval | Raffel et al., *mir_eval*, ISMIR 2014 |

---

## 2 · Tonal priors

### 2.1 Key — Krumhansl–Kessler profiles (`facts.estimate_key`)

The key is the major or minor profile that best correlates with a **duration-weighted pitch-class
histogram** of all transcribed notes plus the chord tones of the recognised chords.

```
major: 6.35 2.23 3.48 2.33 4.38 4.09 2.52 5.19 2.39 3.66 2.29 2.88
minor: 6.33 2.68 3.52 5.38 2.60 3.53 2.54 4.75 3.98 2.69 3.34 3.17
```

These are the probe-tone ratings from Krumhansl & Kessler (1982), *Tracing the dynamic changes in
perceived tonal organization in a spatial representation of musical keys*, Psychological Review 89;
see also Krumhansl (1990), *Cognitive Foundations of Musical Pitch*. They encode the tonal hierarchy
listeners perceive: tonic > dominant > mediant > other diatonic > chromatic. The winning correlation
(clipped to 0–1) is the key's confidence. Adding chord tones makes the estimate robust when the
melody transcription is sparse.

The same profiles give an Essentia-free **fallback Sa** for Indian music: the key root folded into
110–220 Hz (`indian.py`).

### 2.2 Roman numerals (`song-core.js`)

Chords are presented both as names and as scale degrees relative to the key (I, ii, IV, V7, ♭VII …),
because degree patterns transfer across songs and keys — the basis of the *Compare* cards ("these two
songs share I–V–vi–IV").

### 2.3 Scale-degree view (`timeline.js`)

Notes are coloured by degree 1–7 and out-of-key notes are highlighted, turning the key prior into
something the learner can see.

---

## 3 · Harmonic priors (`chords.py`)

| Prior | Rule | Why |
|---|---|---|
| **Vocabulary** | maj, min, dim, aug, 6, 7, maj7, m7, mMaj7, dim7, hdim7, sus2, sus4 (BTC) | Covers pop, jazz-pop (Laufey, Mitski) and film songs, which a major/minor-only model mislabels. |
| **Power chords** | If the 3rd's chroma on the guitar/other stem < 0.25 × mean(root, 5th) → label `X5` | Distorted metal guitar (System of a Down, Slipknot) plays root–5th dyads; calling them major or minor is a wrong fact. |
| **Slash bass** | The bass pitch class from the bass stem; if it is a chord tone other than the root → `C/E` | BTC has no inversions; bass motion is how Wright teaches harmony (Lecture 8). |
| **Simplicity prior** (fallback) | Template score bonus: triads 0, 7/maj7/m7 −0.06, sus/dim −0.08, aug −0.10 | An extended chord must explain the chroma clearly better than its triad before it is chosen (Occam). |
| **Bass weighting** (fallback) | +0.35 × normalised bass chroma at the chord root | Roots are usually in the bass. |
| **Chord persistence** (fallback) | Viterbi decoding with self-transition 0.85; "N" (no chord) when energy < 0.15 × median | Chords change far less often than frames; suppresses flicker. |
| **Harmonic rhythm** | Changes snap to real bass attacks within 0.6 s; held chords are re-struck on each downbeat | Changes land on attacks and usually on bar lines; the cover needs a chord per bar. |
| **Beginner simplification** | At difficulty level 1, extended chords → triads (`arrange.js`) | Same function, fewer notes. |

---

## 4 · Rhythmic priors (`facts.py`)

1. **Beats per bar** = median number of beats between consecutive downbeats (a beat up to a quarter
   beat before a downbeat belongs to the new bar).
2. **Ambiguity check**: if bar lengths disagree or are not 3/4, re-decode the beat activations with a
   DBN restricted to **{2, 3, 4, 5, 6, 7, 8, 9}** beats per bar — the meters actually present in the
   user's music (Irish 9/8, Carnatic Misra Chapu 7, Khanda Chapu 5).
3. **Compound vs simple** from onset subdivision: ~3 onsets per beat → compound (6/8, 9/8, 12/8),
   ~2 → simple.
4. Labels: (3, compound) → 9/8, (2, compound) → 6/8, (5, simple) → 5/4.
5. The user can override the meter; `/api/meter` rebuilds bars, chord re-strikes and the cover
   without re-transcribing.

**Tala** prior (`iam_worker.py`, `indian.py`): bar length in beats maps to the talas that commonly use
it — 8 → Adi, 3 → Rupaka, 7 → Misra Chapu, 5 → Khanda Chapu — and sama = downbeat. Conducting
exercises use Western patterns for 2/3/4 and kriya (claps, waves, finger counts) for talas.

---

## 5 · Form priors (`facts.sections`)

- Features: beat-synchronous chroma + MFCC, averaged **per bar** (sections start on bar lines).
- Segmentation: **Laplacian structural segmentation** — McFee & Ellis (2014), *Analyzing Song
  Structure with Spectral Clustering*, ISMIR. A recurrence (affinity) matrix is blended with a
  sequential path matrix, the number of clusters k ∈ [2, 5] is chosen by the largest eigengap, and
  the eigengap ratio is the confidence.
- Minimum section length **4 bars** (shorter runs merge into a neighbour) — phrases come in 4- and
  8-bar units in most popular music.
- Labels by first appearance — A, B, C …; a return that differs from the label's first instance by more than the 75th percentile of within-label bar distances gets a prime, A′.
  This is Wright's convention (*Listening to Music*, form lectures); naming "verse/chorus" is a
  non-goal because it is often wrong and teaches less.
- **Chorus prior** (cover engine): the label that repeats most with the highest energy is treated as
  the chorus and thickened.
- **Ostinato prior** (lesson): a 2–8-bar bass or chord loop repeated ≥ 3 times is taught as an
  ostinato (Wright Lecture 14: Pachelbel ↔ Vitamin C; also hip-hop loops, Tame Impala bass lines).

---

## 6 · Melodic and vocal priors

| Prior | Rule | Where |
|---|---|---|
| **One melody** | `mono_line`: one note at a time — on overlaps keep the louder note; notes < 90 ms dropped (80 ms for bass); repeated pitches split by < 60 ms merged | `pipeline.py` |
| **Register** | Melody shifted by octaves to a median near MIDI 70 (B♭4); bass near MIDI 40 (E2) | `fit_range` |
| **Coverage** | Share of voiced stretches in the stem that have notes; < 0.7 → re-transcribe the isolated stem | `coverage` |
| **Vocal type** | Voiced-frame ratio + within-note pitch spread (cents) + flatness → sung / rap / scream / none | `style.py` |
| **Rap/scream** | Such sections keep onset rhythm only (`vocal_rhythm`); the cover plays the riff/loop there | `style.split_rap_melody`, `arrange.js` |

### Style profile (`style.guess_style`)

Each heuristic yields a score in [0, 1] (0.5 = threshold reached); *western* is a fixed 0.5 baseline,
so nothing fires → western.

| Style | Evidence | Threshold |
|---|---|---|
| indian-classical | drone strength (constant Sa/Pa chroma) **and** low chord-change rate | drone 0.5, rate 0.1/s |
| indian-film | drone present but not classical | 0.45 × drone |
| metal | power-chord share **and** guitar spectral flatness (distortion) | 0.5 and 0.05 |
| hiphop | rap/scream share of vocal time | 0.5 |
| jazzpop | share of 7th/9th/6th chords | 0.3 |
| synthpop | synth_pad / synth_lead layers present | — |
| folk | compound meter | — |

The style selects the cover texture, the lesson variant and whether Indian analysis runs. It is
always overridable.

---

## 7 · Arrangement priors (`arrange.js`, `cover_style.py`)

### Evidence from the literature

| Finding | Source | Consequence |
|---|---|---|
| Listening test (52 listeners, 1–5): note-for-note transcription **1.48**, Pop2Piano **2.71**, lead sheet → piano **3.48**, human covers **4.30** | PiCoGen2, ISMIR 2024 (arXiv 2408.01551) | Arrange from a lead sheet, never from the raw transcription. |
| Melody-chroma accuracy does not track quality (Pop2Piano beat the humans on it) | PiCoGen2 | Not used as a target. |
| Two stages: lead sheet → piano | PiCoGen, ICMR 2024 (arXiv 2407.20883) | Same architecture. |
| Extract → Structuralize → Decode; explicit sections and beat grid improve fluency and control | Etude, ICASSP 2025 (arXiv 2509.16522) | Song facts = Extract + Structuralize. |
| Plan style per section, then retrieve real accompaniment patterns | Structure-Aware Piano Accompaniment via Style Planning … (arXiv 2602.15074) | Per-section texture templates. |
| Chord and texture are separable controls | Wang et al., chord–texture disentanglement, ISMIR 2020 (arXiv 2008.07122) | Chord edits keep the texture. |
| Lead sheet as a style-free content anchor | Unpaired Piano Accompaniment Style Transfer, APSIPA 2025 | Content/style split; *learn a style from a reference cover*. |
| Style from a reference audio example | Cross-Modal Bootstrapping for piano arrangement (arXiv 2608.03050) | `cover_style.py` statistics. |
| Phrase selection from POP909 | AccoMontage, ISMIR 2021 (arXiv 2108.11213) | POP909 used as the style-statistics reference in tests. |
| Pop2Piano drifts its LH pattern every few beats | PiCoGen2 analysis | LH texture held constant within a section. |

### Rules

- **Melody on top**, always (the "melody recognisable" test needs ≥ 90 % of melody notes as the top
  RH voice).
- **LH register** C2–C4; **no close-position 3rds below C3** (low thirds sound muddy — a standard
  voicing rule).
- **Hand span** ≤ 12 semitones (≤ 14 at level 3) for notes held together; pedalled arpeggios are
  exempt. ≤ max notes per hand; smooth voice leading.
- **Levels**: 1 = root or open 5th per bar; 2 = broken chord 1-5-8(-10) following the bass rhythm;
  3 = octave bass + chord with syncopation from real bass/strum onsets.
- **Energy arc**: verses lighter, choruses fuller, pre-choruses build; optional Birru-style growth
  (first statement simple, last chorus fullest).
- **Genre textures**: metal = octave roots, 8th chugs on guitar onsets, power-chord dyads; hip-hop =
  root on kick hits + the most-repeated pitched loop; synth-pop = real bass line + pad chords;
  jazz-pop = shells (root+7th / root+3rd) then rootless 3-7-9 voicings around C3–C4; folk = root on
  each dotted beat with grouped accents (3+3+3); Indian classical = Sa–Pa drone struck on sama,
  gamakas as grace notes/trills.
- **Romantic-jazz family** (the user's taste: Jacob Koller, Birru, yeju): Chopin-nocturne LH (bass on
  the beat, then 5–10–(3) upward across up to two octaves, pedalled); extended chords (add9, maj7,
  m9, 6/9) with guide tones (3rd/7th) in the middle register; pedal cleared at each harmony change.
- **Reharmonisation** (level ≥ 2): at most one substitution per 4 bars, only at cadences — secondary
  dominant, ii–V into a section start, passing diminished between chords a whole step apart, tritone
  substitution on V7. Each change is labelled in the timeline with why.

---

## 8 · Instrument priors (`instruments.js`)

| Instrument | Model | Native notes (cheaper) |
|---|---|---|
| Keyboard (Casio CTK-7300IN) | 61 keys C2–C7, pitch bend | all |
| Guitar | standard tuning EADGBE, capo 0–7 | open-chord shapes after the capo |
| Bansuri in C | Sa = C, default range G3–G5 (calibrated by mic) | natural holes = C major; half-holes C♯ D♯ F♯ G♯ A♯ cost more |
| Harmonica, 10-hole Richter in C | blow C E G C E G C E G C; draw D G B D F A B D F A | unbent notes; draw bends 1 (D♭), 2 (G♭, F), 3 (B♭, A, A♭), 4 (D♭), 6 (A♭); blow bends 8 (E♭), 9 (G♭), 10 (B, B♭); overblows off |
| Voice | range from mic test (default A2–E4 or A3–E5) | — |

**Fit** — `fit(melody, chords, target)` searches shifts −11…+11 (× capo 0–7 for guitar, × positions
for harmonica: 1st = C major, 2nd/cross harp = G Mixolydian/blues, 3rd = D Dorian) and ranks by:
share of melody in range (hard), share of native notes, share of open guitar shapes, and closeness to
the original key. Out-of-range notes are octave-folded and marked, never dropped.

The literature search found **no published method for monophonic range transposition** and **none
for harmonica tablature**; guitar has an HMM method that chooses transposition jointly with
fingering (*HMM-Based Automatic Arrangement for Guitars with Transposition*, 2014) and tab-cost work
(fret distance, string changes, open strings: GA tablature 2005, AutoTab). PlayThat's fit is designed
from those principles.

**Flutebox groove**: drum-stem hits → beatbox syllables (kick "B", snare "K"/"Pf", hi-hat "ts") under
the bansuri melody.

---

## 9 · Difficulty priors (`difficulty.js`)

Difficulty is **measured**, following *Designing a Music Difficulty Measure for Controllable
Automatic Piano Rearrangement* (APSIPA 2025), the fingering-cost model of Nakamura et al. (2015,
merged-output HMM piano reduction), and *Neural Band-to-Piano Score Arrangement with Stepless
Difficulty Control* (ICASSP 2023), which argues for a continuous knob.

Each part is normalised to 0–1 by a fixed cap, then combined into 0–100:

| Target | Parts (cap) |
|---|---|
| Keyboard | notes/s per hand (8), polyphony (4), hand displacement (24 st/s), span (16 st) |
| Guitar | chord changes per bar (1.5), notes/s (6), fret movement (5) |
| Bansuri | half-holes per minute (20), leaps (12 st), notes/s (4) |
| Harmonica | bends per minute (20), leaps, notes/s |
| Voice | range (24 st), leaps, notes/s (5) |

Presets: level 1 ≈ 20, level 2 ≈ 50, level 3 ≈ 80. The slider chooses textures until the measured
score matches; tests check the score rises monotonically with the slider.

---

## 10 · Carnatic priors (`indian.py`, `ragas.json`)

| Prior | Value |
|---|---|
| Svara system | 16 names, cents above Sa: S 0 · R1 100 · R2/G1 200 · R3/G2 300 · G3 400 · M1 500 · M2 600 · P 700 · D1 800 · D2/N1 900 · D3/N2 1000 · N3 1100 |
| Default names (no raga known) | S R1 R2 G2 G3 M1 M2 P D1 D2 N2 N3 |
| Stable svara | segment ≥ **80 ms** staying within **±30 ¢** → snapped to the nearest allowed svara |
| Glide (jaru) | monotonic movement ≥ **100 ¢** |
| Kampita | ≥ **2** oscillation cycles of ≥ **50 ¢** peak-to-peak |
| Grace | short transitional touch between stable svaras |
| Raga suggestion | cosine similarity of the 12-bin pitch-class histogram (relative to Sa), penalised by mass outside the raga, against ≈ 30 hand-built arohana/avarohana sets (Sankarabharanam = melakarta 29, Kalyani = 65, Kharaharapriya, Todi, Bhairavi, Mohanam, Hamsadhwani, Mayamalavagowla, Hindolam, Abheri, Kadanakutuhalam, Sri …), each with its source; top 3 shown as "probably", confirmed by the user, then used to filter svaras |
| Tala | bar length → Adi 8 / Rupaka 3 / Misra Chapu 7 / Khanda Chapu 5; sama = downbeat |

Why not classify the raga automatically? Open raga models cover about ten ragas and none of the
user's. Why label gamakas instead of hiding them? Svara-form studies show a svara's realised shape
depends on its context (*Svara-forms in Carnatic Music*, ICASSPW 2025; *Svara-forms and
coarticulation … deep clustering*, DLfM 2024), so nearest-svara snapping is a simplification and the
ornament is part of the note. Gamakas are shown as hints and never required at level ≤ 1.

---

## 11 · Pedagogical priors (`lesson.js`)

Craig Wright, *Listening to Music* (Cengage) and Open Yale Courses MUSI 112 (2008):

| Wright's tool | In PlayThat |
|---|---|
| Listening Guide (timed chart beside the recording) | Generated per song, synced to playback; rows = time, section, what to listen for |
| Listening Exercises (questions at timed moments) | Auto-generated **only from facts with conf ≥ 0.6**, answers checked against the facts |
| Conducting meter patterns (Lecture 3) | Animated 2/3/4 patterns, 5/7/9 as groupings, kriya for talas; tap/clap alignment |
| Elements in course order (Lectures 2–14) | Instruments → rhythm → melody → harmony → bass → form → texture → style |
| Bass line as the way to hear harmony (Lecture 8) | Harmony unit starts from the isolated bass stem |
| Ostinato (Lecture 14) | Detected loops taught as ostinato |
| Compare across styles | Compare cards from saved facts only (same meter, progression, ostinato, raga, form) |

Feedback wording follows *Beyond output metrics: reframing AI-assisted vocal pedagogy* (Frontiers
2026) — support ("you were 30 cents flat here"), not a grade; the pitch lane follows evidence that
visual pitch feedback helps pitch matching (*Effects of Visual and Auditory Feedback in Violin and
Singing Pitch Matching*, Frontiers 2021).

---

## 12 · How the priors are checked

| Prior | Test |
|---|---|
| Key, meter, sections, chord rules | `tests/test_unit_facts.py`, `test_unit_chords.py` (hand-written cases) and synthetic songs rendered from a known score |
| Style, vocal type | `tests/test_unit_style.py` |
| Svaras, gamakas, ragas | `tests/test_unit_indian.py` + Saraga Carnatic/Hindustani subsets |
| Cover rules | `tests/arrange.test.js`: playability, melody on top, texture constant per section, level ordering |
| Instrument fit, notation | `tests/instruments.test.js`, `instruments-real.test.js` |
| Difficulty monotonicity | `tests/difficulty.test.js` |
| Lessons never quiz on doubtful facts | `tests/lesson.test.js` |
| Cover style vs humans | `tests/test_unit_cover_style.py` — statistic distance to POP909 / reference covers, not note matching |

Measured results per style are in `tests/reports/`; see the README's *How good is it?*.

---

## Open problems

- Tonic for Carnatic recordings without `.venv-iam` (600 ¢ mean error with the Krumhansl fallback —
  i.e. usually a fifth or tritone off; the key-profile prior is the wrong prior for drone-based music).
- Raga and tala recognition from the hand-built table: 0 % top-3 on the first Saraga subset.
- Melody/bass note F1 on dense full mixes; the bass regression after integration (0.77 → 0.11).
- Sevenths on jazz-pop (0.34).

Further notes and the full source list used during the build:
[`docs/superpowers/research/2026-12-07-literature.md`](superpowers/research/2026-12-07-literature.md).
