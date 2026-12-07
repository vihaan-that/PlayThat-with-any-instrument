# Song lessons: learn, sing and re-make any song: design

Date: 2026-12-07 · Project: Piano Coach (`piano-coach.html`, `serve.py`, `pipeline.py`)

## Intent

The user is learning music, not a professional. They want to drop in a video of a song and learn
everything about it the way Craig Wright teaches in Yale's *Listening to Music* (MUSI 112):
listen element by element (rhythm, melody, harmony, bass, form, instruments). Then they want to
play it on piano, sing along with it, or make their own version.

What success looks like: they drop in a pop song, and minutes later they can
- read and hear its beat, key, melody, chords (as names and as I–IV–V), bass line and sections;
- play a piano arrangement: melody in the right hand, harmony in the left;
- sing along over the backing track with the words and a pitch guide;
- change the chords, key or left-hand style and export MIDI.

## Goals

1. **Correct song facts**:
   - the melody across the *whole* song (today it starts at 2:01 when the singing starts at 0:20);
   - a full bass line;
   - chords that are played on every bar;
   - bars and time signature;
   - sections;
   - the words with timings.
2. **A test suite first.** It measures those facts against songs whose answers are known. It
   records today's scores as the baseline, and every module must improve on them or hold them.
3. Four modules, built in this order to keep total time low, because pipeline test runs take
   minutes and page work can be tested instantly against saved results:
   1. **Song facts** (server, all slow work in one pass)
   2. **Sing-along** (page)
   3. **Song lesson** (page)
   4. **Studio**: piano cover engine + interactive timeline (page)

## Non-goals

- A full notation or score editor (MIDI export hands deep editing to GarageBand or MuseScore).
- Naming sections "verse" or "chorus". Sections are labelled A / B / A′, as Wright does.
- Real-time transcription.
- Songs with no clear beat or tonal centre.

## Anti-goals (fail even if it "works")

- A lesson that teaches wrong facts: a melody, chord or key that the tests show is wrong must not
  be presented with confidence. A low-confidence fact is shown as "probably …".
- Expert setup in front of the learner. Mode, engine and range stay available, but by default you
  drop a song and get everything.
- Slower than today for a 3-minute song by more than ~50% without telling the user why.
- Reproducing copyrighted lyrics outside the user's own local app.

## Constraints

- Apple M5, 16 GB RAM, which is already tight: MuScriptor-large uses 2.6 GB.
  - Load models one at a time.
  - Free Whisper after use.
  - Never run two servers.
- Everything stays local in `.venv` (Python 3.11, torch MPS). No cloud.
- No git repo in the project, so this doc can't be committed. Offer `git init` before building.
- Test songs: public-domain songs, in recordings whose YouTube licence is Creative Commons or
  public domain, checked from yt-dlp's `license` metadata before they are kept. They are used only
  for local testing and are cached in `tests/data/` (not shared).

## Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| **Extend the current page + pipeline**, moving the page's music logic into `song-core.js` (an ES module) so Deno can test it | Reuses the keyboard, mic and playback code. One-time cost to split out the logic | **Chosen** (Claude's call; the user handed over the how) |
| A new separate "song studio" app | Clean slate, but duplicates the keyboard, mic and player | Rejected |
| A notation editor in the page for "Your version" | Most flexible, but bigger than the other modules combined | Rejected: light edits + MIDI export |
| Sections from the "All-In-One" structure model (names verse/chorus) | Named sections, but hard to install on macOS (natten, madmom) | Rejected: librosa repetition analysis, labelled A/B |
| Lyrics: **mlx-whisper large-v3-turbo** vs openai-whisper vs faster-whisper | mlx is the fastest on Apple Silicon; openai-whisper has MPS gaps; faster-whisper is CPU-only | **mlx-whisper turbo** (user said yes to Whisper; engine is Claude's call) |

## Test suite (built first)

Layout: `tests/` with pytest (Python) and `deno test` (page logic). Markers keep the fast loop fast.

| Layer | What | Speed | Ground truth |
|---|---|---|---|
| **unit** | Pure functions: chord re-strikes per bar, coverage, mono_line, snap_chords, section labelling, Roman numerals, MIDI writer, lyric↔note alignment | < 5 s | Hand-written cases |
| **synthetic** (`-m slow`) | Songs rendered from a known score: sine/saw "voice" melody, bass, block-chord pad, drum clicks, form A B A, 60–90 s, several keys and tempos | ~1–2 min each | Exact notes, chords, bars and sections from the score |
| **real** (`-m real`) | 3–4 public-domain songs (e.g. *Amazing Grace*, *Twinkle Twinkle*, *Oh! Susanna*, *Scarborough Fair*) sung with accompaniment, fetched by yt-dlp, 60–120 s clips | ~2–4 min each | Hand-written expectations: key (or its relative), chord sequence as Roman numerals, melody contour, sections, public-domain lyrics |
| **page** | `song-core.js`, `arrange.js`: arrangement styles, transposition, Roman numerals, lesson text, MIDI bytes | < 2 s | Hand-written cases |
| **cover quality** | `arrange.js` on cached real results: **playability** (every chord within the span limit, ≤ max notes per hand, LH ≥ C2), **melody recognisable** (≥ 90% of melody notes present as the top RH voice, octave-free), **texture consistency** (the LH pattern doesn't change inside a section), **level ordering** (notes per bar rise with level) | < 5 s | Rules from the research |

Melody-chroma accuracy is *not* a target: the research shows it doesn't track how good a cover sounds.

Metrics (via `mir_eval`), with thresholds set from the baseline run and then raised:

| Fact | Metric |
|---|---|
| Melody | note F1 (onset ±50 ms, pitch ±50 cents, octave-free for real songs), and **coverage**: share of sung stretches that have melody notes (the bug: today ≈ 0.4 on the user's song) |
| Bass | note F1, coverage |
| Chords | beat-level root+quality accuracy; for real songs, Roman-numeral sequence match |
| Beats / bars | beat F-measure, downbeat F-measure, time signature |
| Sections | boundary hit-rate (±2 bars), label pattern (A B A) |
| Lyrics | word error rate against the public-domain text |
| Speed | wall time per minute of audio, so a slowdown shows up |

Real results are cached (`tests/data/<song>/result.json`), so the page tests and module 2–4
development reuse them without re-transcribing.

## Module design

### 1 · Song facts (pipeline)

- **Melody and bass coverage.** After the full-mix MuScriptor pass:
  - if coverage against the vocals stem is below 0.7, transcribe the vocals stem again with `["voice"]`;
  - if coverage against the bass stem is below 0.7, transcribe the bass stem again with the bass groups.
  - Keep whichever result is fuller. This is already drafted in `pipeline.py` and untested; a
    tuple-to-list fix for `BASSES` is still pending.
- **Bars.** Keep Beat This!'s downbeats (discarded today).
  - Output: `downbeats` and `meter` (3 or 4).
  - Chords snap to the bar where the evidence supports it.
- **Chords layer.** Re-strike each held chord every bar (drafted). Add `roman` per chord from the key.
- **Sections.** librosa recurrence matrix on beat-synchronous chroma combined with MFCC,
  segmented at bar boundaries and labelled by similarity: A, B, A′ …
  - Output: `sections: [{t, d, label}]`.
- **Lyrics.** mlx-whisper large-v3-turbo on the vocals stem with word timestamps.
  - Output: `words: [{t, d, w}]` and `lines`.
  - Unload the model afterwards.
  - Can be switched off.
- **Default flow for the learner.** Dropping a video starts "Full song" with every fact. Mode,
  range and engine move under "More options".

### 2 · Sing-along (page)

- **Backing track:** the stems except vocals, mixed in the browser with Web Audio. A guide-voice
  slider runs from 0 to 100%.
- **Display:** the melody as a scrolling pitch lane with karaoke-highlighted words.
- **Mic:** the existing mic pitch detection shows a live line; on-pitch notes turn green.
- **Controls:** loop a section, slow down (keeping pitch), transpose to your voice. The transposed
  version shifts the synth melody guide; the stems keep their pitch, with a warning.

### 3 · Song lesson (page)

A step-by-step "listening guide" generated from the facts, in Wright's order:

1. **Rhythm:** tap along, tempo and meter, hear the drums stem.
2. **Melody:** key and scale (play it), range (is it in your voice?), shape, phrases, highest note.
3. **Harmony:** chord list as names + Roman numerals, how often chords change (regular or
   irregular), the most common progression, and playing each chord.
4. **Bass:** hear the bass stem, and how the bass names the chord.
5. **Form:** section timeline A B A′ with "play section" buttons and how many times each comes back.
6. **Instruments:** what's in the mix, with each stem playable.

Each step has "listen for…" prompts and a piano exercise (play the scale, the chords, the melody
of section A). Text comes from templates filled in with the facts, not from an online AI.

### 4 · Studio: piano cover engine + interactive timeline (page)

*Added 2026-12-07 after the user asked for "everything on piano", more instruments, layers on the
scale, toggling instruments for complexity, and a timeline; revised after research (below).*

**Research that shapes it:**
- Pianists build a cover from a lead sheet (melody, chords, rhythm), then choose a texture. They do not copy guitar voicings, which forum advice calls dull.
- In PiCoGen2's listening test (52 listeners, 1–5), a note-for-note transcription scored **1.48**, Pop2Piano **2.71**, the two-stage lead-sheet → piano model **3.48**, and human covers **4.30**.
- Melody-chroma accuracy does not predict quality: Pop2Piano scored *above* the human covers on it. No published system controls difficulty.
- So: a **rule-based two-stage arranger** on top of Module 1's lead sheet. It is controllable and explainable, which is what a learner needs.

**Instrument layers:**
- Module 1 keeps every MuScriptor instrument group (35 groups, drums excluded), not just voice, bass, piano and guitar: `layers[<group>]`.
- Demucs stays at 6 audio stems for listening. Open models that separate further are weak, and the notes don't need them.

**Cover engine** (`arrange.js`, pure): `cover(res, {level, sources, sectionStyles?})`
- **RH:** the vocal melody, always the top voice.
  - Chorus sections (the label that repeats most with the highest energy) thicken it with an octave or a 3rd/6th below, at level ≥ 2.
- **LH:** chosen per section, constant across the section (fixes Pop2Piano's 4-beat drift):
  - level 1: root, or open fifth, on each bar;
  - level 2: broken chord 1-5-8(-10) following the bass rhythm;
  - level 3: octave bass + chord, with syncopation taken from the real bass/strum onsets.
- **Energy shape:** verses lighter, choruses fuller, pre-choruses build (density rises across the section).
- **Fills and intro/outro:** a hook taken from the instrument layer the user selects (e.g. a guitar riff, a synth lead). It is placed where the melody rests ≥ 1 bar, and the intro and outro play it an octave up.
- **Spacing rules:**
  - melody on top;
  - LH between C2 and C4;
  - no close-position 3rds below C3;
  - hand span ≤ 12 semitones (≤ 14 at level 3);
  - ≤ max notes per hand;
  - smooth voice-leading.
- **Sources:** instrument toggles choose which layers feed the groove and fills, so adding instruments adds complexity.

**Timeline** (canvas):
- One row per instrument layer plus the "Piano cover" row, with mute/solo, a source toggle for the cover, zoom and scroll, and click to play from a point.
- Bars, sections, chords (name + Roman numeral) and lyrics shown in line.
- **Scale view:** notes coloured by scale degree 1–7, with out-of-key notes highlighted. The y-axis switches between piano pitch and scale degree.
- Select bars to change the chord (picker with the key's chords first), set a section's style, or loop a section.
- Transpose the whole cover.

**Export:**
- "Open in a DAW": multitrack MIDI (one track per layer + RH/LH cover tracks), plus the stem WAVs, as a zip.
- Edits are saved per song, and the original stays intact.

**Plugin vs app:** stay a web app with DAW export. A VST/AU plugin means rewriting in C++/JUCE with
the models running in a separate program, and it can't host the lesson, sing-along or mic checks.

**Optional AI comparison (spike):** Pop2Piano (`sweetcocoa/pop2piano`, ~59M parameters, 21 arranger styles)
as a "listen to an AI cover" layer, for personal local use only, because no licence was found for its
code or weights. It needs an old Essentia version, which may not install on macOS arm64. This is a
throwaway spike first, kept only if it's worth it.

## Already settled

- Single-page app + local Python server, kept and extended.
- One job at a time. Pause / resume / cancel, and saved results (already built).
- yt-dlp for test songs. Whisper is wanted.

## Claude's calls (the user may override)

- Build order, test thresholds based on the baseline, the specific test songs (subject to the licence
  check), mlx-whisper turbo, A/B section labels, light editing + MIDI rather than a notation editor,
  and moving page logic into `song-core.js`.

## Revision 2: built for the user's actual music (2026-12-07)

The user's top songs span:
- Carnatic (M. S. Subbulakshmi: Nagumomu/Abheri, Raghuvamsa Sudha/Kadanakutuhalam, Endaro/Sri);
- Indian film (Rahman, G. V. Prakash; Malayalam/Telugu/Hindi/Punjabi) and Nusrat;
- metal/nu-metal (System of a Down most played, Slipknot, Linkin Park, Disturbed, Sabbath);
- psych/indie/jazz-pop (Tame Impala, Radiohead, Mitski, Laufey);
- hip-hop/electronic (Kendrick, Drake, Fred again..);
- Irish folk in 9/8 (Rocky Road to Dublin).

Devotional chants and stotrams are **out of scope** (the user said so). Three research reports
(chords and meters, Indian music, test data) shape the changes below. Their uncertain items are marked
"unverified" there and must be checked during building.

### Style profile (new fact)

`style: "western" | "metal" | "hiphop" | "jazzpop" | "synthpop" | "folk" | "indian-film" | "indian-classical"`,
guessed automatically and always overridable in the UI. Heuristics (builder tunes them on the test data):
- **indian-classical:** stable drone (strong constant Sa/Pa energy), low chord-change rate.
- **metal:** weak 3rds on the guitar stem (power chords) + high spectral flatness (distortion).
- **hiphop:** rap-vocal share > 50%.
- **jazzpop:** > 30% of chords are 7th, 9th or 6th.
- **synthpop:** synth_pad/synth_lead layers present.
- **folk:** compound meter.

The style picks the cover texture, the lesson variant and which analysis runs.

### Chords (replaces major/minor templates)

- **BTC large-vocabulary model:** 170 classes (maj, min, dim, aug, 6, 7, maj7, m7, mMaj7, dim7, hdim7, sus2, sus4), via the MIT HF wrapper `puar-playground/btc-chord`, run on **CPU** (faster than MPS per the wrapper).
- **Power chords:** when the 3rd's chroma on the guitar/other stem is < 0.25 × the mean of root and 5th, label the chord `X5`.
- **Slash bass:** the bass note comes from the bass stem (BTC has no inversions).
- **Fallback:** librosa templates extended with 5, sus2/4, 7, maj7, m7.
- **Beginner level:** the cover engine simplifies extended chords to triads.

### Meter

1. Beats from Beat This!.
2. Beats per bar = the median spacing of its downbeats.
3. If that is ambiguous or not 3/4, re-decode with madmom's DBN (CPJKU fork, already used by Beat This!) over the beat grid, restricted to candidates {2, 3, 4, 5, 6, 7, 8, 9}.
4. Compound vs simple from onset subdivision (3 vs 2 per beat).
5. The UI lets the user correct the meter (e.g. 9/8), which re-runs bar-level facts only.

### Vocal type per section

On the vocals stem, a pitch tracker (torchcrepe or torchfcpe, MIT) gives the voiced-frame ratio and pitch
stability. Each section is labelled `sung | rap | scream | none`. Rap and scream sections keep onsets
only, and the cover plays the riff or loop there instead of a melody.

### Genre cover textures (Module 4 engine)

| Style | LH | RH | Rap/scream sections |
|---|---|---|---|
| metal | riff or root in octaves; eighth-note chugs on guitar onsets; drop tunings moved up so the lowest note is ≥ E1 | power-chord 5th/octave dyads; melody if sung | riff dyads, no melody |
| hiphop | root/octave on kick hits | the most-repeated 1–4 bar pitched loop (inverted triads/broken chords) | loop only; hook melody on top in the chorus |
| synthpop | the real bass line, simplified rhythm | sustained pad chords (or broken 8ths for arpeggios) + melody on top | n/a |
| jazzpop | root+7th / root+3rd shells (level 1–2); root then rootless 3-7-9 around C3–C4 (level 3) | melody + one chord tone | n/a |
| folk / compound | root on each dotted beat, accents grouped (e.g. 3+3+3) | melody | n/a |
| western (default) | as in Module 4 (root → broken 1-5-8 → octave+chord) | melody, thickened in the chorus | as metal |
| indian-film | as western, using the film song's real chords | melody with gamakas rendered as grace notes | n/a |
| indian-classical | Sa–Pa drone (open 5th) struck on each tala cycle's sama, optional Sa–Ma | melody; gamakas → grace notes, kampita → trill, glides → quick neighbour turns (level 1 drops ornaments) | n/a |

### Indian mode (indian-film, indian-classical)

- **Tonic (Sa):** Essentia `TonicIndianArtMusic` for classical. For film songs, the key root, checked against the pitch histogram.
- **Pitch:** compiam `FTAResNetCarnatic` for classical, torchcrepe/FCPE for film. Converted to cents relative to Sa.
  - compiam pins numpy ≤ 1.26 and old torch, so it lives in a **separate venv `.venv-iam`**, called as a subprocess that returns JSON.
- **Svaras:** own quantiser. Stable segments (≥ 80 ms within ±30 cents) snap to the nearest allowed svara. Transitions are labelled as gamaka types (glide, kampita oscillation, grace).
- **Display:** Carnatic names (S R1 R2 R3 G1 G2 G3 M1 M2 P D1 D2 D3 N1 N2 N3) with octave dots, alongside Western note names for the detected Sa.
- **Raga:** not auto-classified, because open models cover about 10 ragas and none of the user's.
  - The app suggests a top 3 by matching the pitch-class histogram against a hand-built table of ≈ 30 common ragas, including Abheri, Kadanakutuhalam, Sri, Kalyani, Sankarabharanam, Todi, Bhairavi, Mohanam, Hamsadhwani, Kharaharapriya, Mayamalavagowla and Hindolam.
  - The user confirms the raga, which then filters the svaras.
- **Tala:** compiam master's `BeatThisCarnatic`/`TCNTracker` (in `.venv-iam`) gives beats and downbeats, so sama = downbeat.
  - The UI offers Adi (8), Rupaka (3), Misra Chapu (7), Khanda Chapu (5) for confirmation.
  - Hindustani and qawwali: no open tools, so plain beat tracking + a user-chosen cycle length.
- **Lesson variant:** raga (arohana/avarohana, played), Sa and drone, tala with kriya counting (claps, waves, finger counts), sangati/sections, svara-by-svara melody practice.
- **Licences:** compiam and Essentia are AGPL-3.0, which is fine for this private local app. Flag this before any public distribution.

### Lyrics (revises Module 1d)

- **Whisper:** mlx-whisper large-v3-turbo for English, Hindi, Tamil and Urdu songs. Whisper's own read-speech WER is 17–23% for Hindi, Tamil and Urdu, but ~100% for Telugu, Malayalam and Punjabi, and worse on singing.
- **Paste lyrics + align:** for any song, especially kritis and Telugu/Malayalam/Punjabi songs, the user pastes the words. The app aligns them to the vocals with torchaudio's MMS forced aligner (romanised text, many languages) instead of recognising them.
- **Romanisation:** native script is romanised with `indic-transliteration` (MIT) for singing along. Hindustani/Urdu songs are decoded as Devanagari, then romanised.

### Test data (extends the test suite)

Licences: NC terms are fine for private local testing. Nothing is redistributed. Stored in
`tests/data/` (≈ 20 GB).

| Need | Source (subset) | Size |
|---|---|---|
| per-instrument + bass notes | BabySlakh (5–8 tracks), CC BY | 0.9 GB |
| chords/beats/sections, multi-instrument | Tiny AAM (5), CC BY | 0.17 GB |
| real chords incl. 7ths, beats/downbeats | GuitarSet (6 excerpts: annotation + mono-mic zips), CC BY | 0.7 GB |
| melody f0 | MedleyDB_Sample, CC BY-SA | 0.4 GB |
| vocal notes + lyrics, 7 languages | vocadito | 0.06 GB |
| timed lyrics | JamendoLyrics (5 English), per-song CC | < 0.4 GB |
| Carnatic tonic/raga/tala/sama/pitch | Saraga 1.5 Carnatic (3: Adi, Rupaka, Misra Chapu), CC BY-NC-SA | 14.4 GB zip |
| Hindustani | Saraga 1.5 Hindustani (2), CC BY-NC-SA | 4.1 GB zip |
| piano-cover reference (MIDI only) | POP909 (5 songs), MIT: compares the cover engine's *style statistics* (notes per bar, LH register, melody-on-top share) against human arrangements | small |
| odd meters 5/7/9 | synthetic songs; optional CompMusic Carnatic Rhythm subset (Zenodo access request by the user) | n/a |
| genre spot-checks | public-domain/CC songs by style via yt-dlp + the user's own downloads (`-m user`, never committed) | n/a |

Per-style **report card**: the suite prints a table of the scores per style (western, metal, jazzpop,
indian-classical …), so the user can see where the app is strong or weak instead of assuming it is
"perfect".

## Revision 3: the user's cover taste (2026-12-07)

The user's example covers are all **jazz / romantic-classical piano arrangements**:
- Jacob Koller, *Advanced La La Land Suite*;
- Birru, *glimpse of us if chopin composed it*, *mia and sebastian's theme … 3am improvise*, *from the start - laufey*;
- yeju, *madwoman - laufey*.

So the default cover family for this user is **"romantic-jazz"**, added to the texture table:

| Element | Rule |
|---|---|
| LH figuration | Chopin-nocturne broken chords: bass note on the beat, then 5–10–(3) upward across up to 2 octaves, *pedalled*. The span rule applies to notes held down at once, not to pedalled arpeggios. |
| Harmony | Extended chords (add9, maj7, m9, 6/9), voiced with guide tones (3rd/7th) in the middle register; melody on top. |
| Reharmonisation (level ≥ 2, sparing) | At most one substitution per 4 bars, at cadences only. Options: secondary dominant before a target chord, ii–V into a section start, a passing diminished chord between chords a whole step apart, a tritone substitution on a V7. Each change is labelled in the timeline so the learner can see what was changed and why. |
| Pedal | Sustain pedal marks per harmony change (shown in the timeline/practice), cleared at each chord change. |
| Arc | Birru-style growing difficulty: first statement simple (level 1), repeats gain inner voices and wider arpeggios, last chorus fullest (octave melody, full LH). The user can also lock a single level. |

**Learn a style from a reference cover (new):** the user gives a piano cover they love (a YouTube
link or file).
- Transkun transcribes it to MIDI (solo piano is the case Transkun is best at).
- The app extracts **style statistics**:
  - notes per beat per hand;
  - LH register and span;
  - share of arpeggiated vs blocked LH;
  - typical LH figuration templates (relative to the chord, quantised to the beat);
  - chord extensions used;
  - pedal density.
- These become a named style preset that the cover engine follows for any song. POP909 and these
  reference covers are also the targets for the cover-style tests (statistic distance, not note matching).
- Downloads of reference covers are for personal local analysis only, and are confirmed with the
  user before downloading.

## Revision 4: the user's own instruments, maximum customisability (2026-12-07)

The user plays **one instrument at a time**, from:
- a **bansuri in C** (Sa = C; also used to flutebox);
- a **Casio CTK-7300IN** (61 keys, pitch-bend wheel, USB-MIDI);
- an **acoustic guitar**;
- a **10-hole diatonic harmonica in C** (Richter);
- **voice**.

They are not arranging for a band. They don't know Carnatic music and trust the app's defaults, but
want **every automatic choice overridable**. Research notes: `docs/superpowers/research/2026-12-07-literature.md`.

### Target instrument (new top-level choice)

"Play it on: Keyboard | Guitar | Bansuri | Harmonica | Voice". Each target is a profile in
`instruments.js`, with an editable range and settings saved per user:

| Target | Model (defaults, editable) | Arrangement | Notation | Practice feedback |
|---|---|---|---|---|
| Keyboard (CTK-7300IN) | 61 keys C2–C7; pitch bend available | the piano cover engine (all styles); range clamp to 61 keys | keys + staff; optional sargam | **Web MIDI from the Casio** (exact notes, timing, velocity); mic as fallback |
| Guitar | standard tuning; capo 0–7; open-chord shapes preferred | chords + strum pattern from the song's rhythm (level 1), arpeggiated fingerstyle pattern (level 2), melody + bass fingerstyle (level 3) | chord diagrams, strum arrows, tab | mic chord check (chroma vs the target chord); strum onset timing |
| Bansuri C | Sa = C. Range calibrated by the user with the mic ("play your lowest and highest note"), default G3–G5. Natural notes = C major; half-hole notes (C#, D#, F#, G#, A#) cost more | melody only; gamakas → meend/glide hints; optional **flutebox groove**: drum stem → beatbox syllables (kick "B", snare "K"/"Pf", hat "ts") shown under the melody | sargam with Sa = C + Western notes + a 6-hole fingering diagram (half-holes shaded) | mic pitch lane (mono pitch, ±cents) |
| Harmonica C (Richter) | blow 1–10 = C E G C E G C E G C; draw = D G B D F A B D F A; draw bends 1 (D♭), 2 (G♭, F), 3 (B♭, A, A♭), 4 (D♭), 6 (G♭); blow bends 8 (E♭), 9 (G♭), 10 (B, B♭); overblows off by default | melody only, in a chosen *position*: 1st (C major), 2nd/cross harp (G, blues/Mixolydian), 3rd (D minor/Dorian) | tab: `4` blow, `-4` draw, `-3'` / `-3''` bends | mic pitch lane |
| Voice | range from the mic test (default A2–E4 or A3–E5, user picks) | melody + lyrics | lyrics + pitch lane (sing-along module) | mic pitch lane |

### Fit the song to the instrument (transposition chooser)

- `fit(melody, chords, target) -> ranked [{shift, position?, capo?, score, why}]`.
- It searches −11…+11 semitones (and harmonica positions, and capo 0–7), scoring:
  - share of melody notes in range (hard);
  - share of native notes (bansuri: natural holes; harmonica: no bends < difficulty level);
  - guitar: share of chords that are open shapes after the capo;
  - closeness to the original key.
- It shows the top 3 with reasons ("+2: all notes in range, 3 half-holes"), and the user may pick any shift.
- Notes still out of range are octave-folded and marked, never silently dropped.
- This addresses a gap: the literature search found no published method for monophonic range transposition, and only an HMM method for guitar.

### Difficulty as a measure, not just a level

`difficulty(arrangement, target) -> {score 0–100, parts}`. Following the difficulty-measure literature:
- keyboard: notes/s per hand, polyphony, hand displacement and span (fingering-model style);
- guitar: chord changes/bar, barre count, stretch;
- bansuri/harmonica: half-holes or bends per minute, leaps, tempo;
- voice: range and leaps.

The level control becomes a **slider (0–100)** that picks textures until the measured difficulty
matches; the 3 named levels stay as presets. Tests check that the measured difficulty rises with the
slider.

### Maximum customisability (global rule)

Every automatic fact or choice has a visible override that only re-runs what depends on it, never the
transcription:
- style, meter, tempo/beat grid nudge, key/tonic, raga, tala;
- chords per bar, sections (split/merge/relabel), melody notes (add/delete/move in the timeline);
- vocal type per section, lyrics text and timing;
- target instrument range;
- transposition/position/capo;
- difficulty, texture per section, reharmonisation amount, arc on/off;
- notation system (Western / sargam / both / tab);
- practice tolerance (cents, timing).

Overrides are saved per song with the original kept, and "Reset to automatic" applies per item.

**Carnatic defaults** (the user relies on these):
- sargam shown with Western names;
- the raga picker preselects the top suggestion, labelled "probably";
- gamakas shown as hints, never required at level ≤ 1;
- one toggle hides all Indian-specific UI.

## Revision 5: Craig Wright's method is the backbone, not one panel (2026-12-07)

The user asked where the Craig Wright style was. Module 3 only had a text lesson in his element order. Wright's
teaching (Yale MUSI 112, and his *Listening to Music* textbook) is **active, guided listening before
anything else**, and these are its tools:

| Wright's tool | Source | In the app |
|---|---|---|
| **Listening Guide**: a timed chart beside the recording, pointing at what to hear and when | textbook (Listening Guides, "Active Listening Guide") | Generated for every song from the facts and shown in sync with playback. Rows = time, section (A/B/A′), what to listen for: instrument entering, chord-change rate, bass pattern, texture, dynamics, melody shape. Clicking a row jumps there. |
| **Listening Exercises**: questions at timed moments | textbook (Wright's own Listening Exercises) | Auto-generated from facts with confidence ≥ 0.6 only (anti-goal: never quiz on a doubtful fact). Questions: "How many beats in a bar? Conduct it." "Does the harmony change regularly here?" "Which instrument just entered?" "Is this section new or a return of A?" "Is the melody rising, falling or arched?" "Same bass pattern as at 0:45?" Answers are checked against the facts, with the right answer played back. |
| **Conducting meter patterns** | Lecture 3 (Rhythm: Fundamentals) | A conduct/tap exercise: the 2-, 3- and 4-beat patterns (5, 7 and 9 as groupings, and Carnatic kriya for talas), drawn as an animated conducting path. The user taps or claps (mic onset or keyboard). The app reports beat alignment and whether they found beat 1. |
| **Elements in course order** | Lectures 2–14 | Lesson units: Instruments/colour (L2) → Rhythm: beat & meter (L3–4) → Melody: scale, phrase, cadence (L5–6) → Harmony: chords & harmonic rhythm (L7) → Bass patterns (L8) → Form, including ostinato (L9–14) → Texture → Style review (L23). Each unit links to the matching Open Yale lecture for deeper watching. |
| **Bass line as the way to hear the harmony** | Lecture 8 (Bass Patterns: Blues and Rock) | The harmony unit always starts with the isolated bass stem: "hear the bass move, then name the chord". |
| **Ostinato** (Pachelbel ↔ Vitamin C) | Lecture 14 | Detects repeating bass or chord loops (a 2–8 bar cycle repeated ≥ 3×) and teaches them as ostinato. Hip-hop loops, SOAD riffs and Tame Impala bass lines are ideal examples. |
| **Compare across styles** | Wright mixes REM, Chopin and Ravel in one lecture | "Compare" cards link the current song to another analysed song in the user's library that shares a fact (same meter, same progression in Roman numerals, ostinato, same raga or scale, same form). Example: "Lonely Day and Nagumomu both …". The comparison comes only from saved facts, never invented. |
| **Hear → understand → play** | his whole approach (listen first) | Every unit ends with "Now play or sing it" on the user's instrument: the exercise notes are fitted to the chosen target (Revision 4), with practice feedback. |

The flow of the app becomes **Hear it (Listening Guide) → Understand it (units + exercises) → Play
or sing it (fitted arrangement) → Make it yours (Studio)**. The Studio and the sing-along stay as
destinations, reached from the lesson.

Indian classical songs use the same tools with their own vocabulary: the guide marks pallavi,
anupallavi and charanam where the sections allow it, conducting becomes kriya for the tala, and the
"harmony" unit becomes "drone and raga" (spec Revision 2). Wording stays in plain language for a
non-musician, with a glossary pop-up for every term (beat, meter, cadence, ostinato, raga, gamaka …).

## Revision 6 (2026-12-07)

The user doesn't need practice feedback. Drop the per-instrument practice feedback (the Revision 4 table's last column, and Revision 5's "with practice feedback"). Play it = show + play the fitted arrangement. The existing wait-mode practice stays as it is.

## Preferences to tune later

The user will adjust textures to their taste later. Their listening history (Spotify data export)
may set which textures and genres to build and tune first.

## Left to the builder

- Exact segmentation parameters, synth timbres for the synthetic songs, mir_eval tolerances within
  the ranges above, UI layout details, and the wording of the lesson templates.
