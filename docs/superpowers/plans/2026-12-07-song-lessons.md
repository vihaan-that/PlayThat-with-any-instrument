# Song Lessons Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Drop in a song video (Western, metal, hip-hop, jazz-pop, folk, Indian film or Carnatic) and get correct song facts. From those facts, provide a sing-along,
a Craig-Wright-style lesson (listening guide, units, exercises, conducting) as the backbone of the app, and an arrangement for the user's own instrument, all measured by a test suite that is
built first.

**Architecture:** Slow work (Demucs, MuScriptor, Beat This!, Whisper) runs once per song in
`pipeline.py`. It produces one result JSON, extended with key, meter, downbeats, sections and
words. The page's music logic moves to `song-core.js`, a plain script that sets
`globalThis.SongCore`. The page loads it, and Deno tests import it. The sing-along, lesson and
editor all work from a saved result, so they never re-transcribe.

**Tech Stack:**
- Python 3.11 `.venv`: torch MPS, demucs, muscriptor, beat_this, librosa, mir_eval (installed),
  pytest, mlx-whisper (to install).
- Page: vanilla JS and Web Audio. Tests: Deno (`.venv/bin/deno`).
- yt-dlp for test songs.

**Spec:** `docs/superpowers/specs/2026-12-07-song-lessons-design.md`

## Global Constraints

- 16 GB RAM: load one big model at a time, unload Whisper after use, never run two servers.
- Everything local in `.venv`, no cloud calls (apart from yt-dlp test fetches and the one-time model downloads).
- Test songs: keep a recording only if yt-dlp `license` contains "Creative Commons" or "Public Domain"; cache under `tests/data/` (gitignored, never published).
- Sections are labelled `A`, `B`, `C`…; a later repeat of a label that differs slightly gets `′` (e.g. `A′`).
- Low-confidence facts are shown as "probably …" (confidence < 0.6).
- A 3-minute song may take at most 1.5× the baseline wall time per audio minute.
- Melody/bass stem re-run trigger: coverage < 0.7.
- Lyrics model: `mlx-community/whisper-large-v3-turbo`.
- **Maximum customisability:** every automatic fact or choice has an override, stored per song in `overrides` (original kept), re-running only what depends on it (spec Revision 4). Never re-transcribe for an override.
- **No practice feedback/scoring features** (user decision, 2026-12-07): don't build pitch/chord grading. Keep the existing wait-mode practice as is. Listening-exercise answers in the lesson are content, not performance feedback.
- Output targets the user's instruments only: keyboard (Casio CTK-7300IN, 61 keys C2–C7), acoustic guitar, bansuri in C, harmonica in C (Richter), voice. One at a time.
- Research notes for implementers: `docs/superpowers/research/2026-12-07-literature.md`.
- Pytest markers: `unit` (default, < 5 s total), `slow` (synthetic), `real` (public-domain songs), `user` (the user's own downloaded song). Default run is `-m unit`.

## Review Focus

1. **Instrumental songs or sections with no vocals:** melody, lyrics and the sing-along must degrade to "no singing found", not crash or show empty karaoke. Test in Task 7 (`test_lyrics_none_on_silence`) and Task 10 (`singAlongModel` with no words).
2. **Songs in 3/4 time:** meter, chords-per-bar and the lesson's "count 1-2-3" must follow the meter. Test in Task 5 (synthetic `waltz_G_3_4`) and Task 3 (*Amazing Grace* expects meter 3).
3. **Results saved before this work:** they have no `key`/`sections`/`words`. The page must still open them and hide the missing lesson steps. Test in Task 9 (`normalizeResult` on the old shape).
4. **Transposing:** the sing-along shifts the guide pitch but not the stems. The editor transposes the MIDI and chord names, with correct sharps and flats for the new key. Test in Task 9 (`transposeChord("Bb", 2) === "C"`, `("F#m", 1) === "Gm"`).
5. **A short range (From/To) set on a long video:** all times stay absolute (video time) across sections, words and downbeats. Test in Task 5 (`test_facts_absolute_times` with `start=10`).

---

### Task 0: Repo and baseline snapshot

**Files:** Create `.gitignore`, `pipeline_draft.patch`

- [ ] **Step 1:** `git init`. `.gitignore` lists `.venv/ models/ jobs/ downloads/ tests/data/ __pycache__/ .pytest_cache/`.
- [ ] **Step 2:** Save the untested draft as a patch:
  `diff -u <scratchpad>/pipeline.py.bak2 pipeline.py > pipeline_draft.patch`. Then restore
  `pipeline.py` from `pipeline.py.bak2`, so the baseline measures today's behaviour. Scratchpad:
  `/private/tmp/claude-501/-Users-prathiba-Documents-music-analysis/a8ccd207-d544-4c7b-a845-8d3b89339fed/scratchpad`.
  If `.bak2` is gone, reverse the two hunks in the patch by hand: `coverage()` + the stem re-runs,
  and the re-strike in `chord_accompaniment`.
- [ ] **Step 3:** `uv pip install --python .venv/bin/python pytest`. Run `.venv/bin/python -m pytest --version`; expected: prints the version.
- [ ] **Step 4:** Commit: `chore: initial import (baseline pipeline) + draft patch`.

### Task 1: Test harness, metrics, unit tests for existing helpers

**Files:**
- Create: `pytest.ini`, `tests/conftest.py`, `tests/metrics.py`, `tests/test_unit_pipeline.py`

**Interfaces:**
- Produces, in `tests/metrics.py`:
  - `note_f1(ref: list[dict], est: list[dict], octave_free=False) -> float`: mir_eval transcription, onset ±0.05 s, pitch ±50 cents, offsets ignored. Notes are `{t, d, p}`.
  - `coverage_of(notes, active_windows: list[tuple[float, float]]) -> float`
  - `chord_accuracy(ref: list[dict], est: list[dict], hop=0.1) -> float`: share of time frames with matching root+quality. Chords are `{t, d, name}`; `"N"` frames are ignored.
  - `beat_f(ref: list[float], est: list[float]) -> float`: mir_eval beat F-measure.
  - `boundary_hit(ref: list[float], est: list[float], tol: float) -> float`
  - `wer(ref: str, hyp: str) -> float`
  - `roman(name: str, key: str) -> str`, e.g. `roman("G", "C major") == "V"` and `roman("Am", "C major") == "vi"`.
- `conftest.py`:
  - registers the markers;
  - `--update-baseline` option;
  - fixture `scores` collects `(test_id, metric, value)` into `tests/scores.json` at session end.

- [ ] **Step 1: Write the failing tests** in `tests/test_unit_pipeline.py`:
  - `test_metrics_perfect`: `note_f1(x, x) == 1.0`, `chord_accuracy(c, c) == 1.0`, `wer("a b", "a b") == 0`.
  - `test_roman`: the two examples above, plus `roman("Bb", "F major") == "IV"`.
  - `test_mono_line_keeps_highest_overlapping`, `test_cleanup_poly_merges_restrike_within_150ms` and `test_snap_chords_moves_to_onset_within_0_6s` pin the current behaviour of `pipeline.mono_line`, `cleanup_poly` and `snap_chords`, with hand-built notes.
- [ ] **Step 2:** `.venv/bin/python -m pytest -m unit -q`. Expected: FAIL (`tests.metrics` is missing).
- [ ] **Step 3:** Implement `tests/metrics.py` using `mir_eval.transcription.precision_recall_f1_overlap(offset_ratio=None)`, `mir_eval.beat.f_measure` and `mir_eval.chord`. Add `pytest.ini` with `markers` and `addopts = -m unit`.
- [ ] **Step 4:** Run the tests. Expected: all PASS in < 5 s.
- [ ] **Step 5:** Commit: `test: harness, metrics, unit tests for existing helpers`.

### Task 2: Synthetic songs with exact answers

**Files:** Create `tests/synth.py`, `tests/test_synthetic.py`

**Interfaces:**
- Produces:
  - `render(score: Score, path: Path) -> Truth` in `tests/synth.py`.
  - `Score`: `key`, `tempo`, `meter`, `form` such as `"ABA"`, and `sections: dict[label, list[chord names per bar]]`.
  - `Truth`: a dict with `bass`, `chords`, `beats`, `downbeats`, `sections [{t, label}]`, `meter` and `key`, all in seconds.
  - Fixture `synth_song(name)` renders the file to `tests/data/synth/<name>.wav` and caches it.
  - Fixture `pipeline_result(wav)` runs `pipeline.run(wav, workdir, "song")` once per session and caches `result.json` next to the wav.
- Sound:
  - bass: saw wave, root on every beat;
  - pad: a three-note chord per bar;
  - drums: noise-burst kick on beats 1 and 3 and hi-hat clicks;
  - A and B use different chords, register and drum pattern, so repetition analysis can split them.
- Melody is *not* tested here: Demucs does not treat a synth line as vocals. Real songs cover the melody.

- [ ] **Step 1: Write tests** (`@pytest.mark.slow`), one each for three scores:
  `pop_C_4_4` (C, 100 bpm, ABA: A=`C G Am F`×2, B=`F G C C`×2),
  `minor_A_4_4` (A minor, 120 bpm) and `waltz_G_3_4` (G, 3/4, 90 bpm). Each asserts against the
  current result and records the metric to `scores`:
  - bass `note_f1`
  - `chord_accuracy`
  - `beat_f`
  - downbeat `beat_f` (`result.get("downbeats", [])`)
  - meter (`result.get("meter")`)
  - section `boundary_hit` (tol = 1 bar)
  - wall time per audio minute

  Assertions are baseline-relative: `value >= baseline[test][metric] - 0.02`. A missing key
  records 0 and is allowed only when the baseline also has 0.
- [ ] **Step 2:** `.venv/bin/python -m pytest -m slow tests/test_synthetic.py --update-baseline -q`. Expected: runs (≈5 min) and writes `tests/baseline.json`.
- [ ] **Step 3:** Commit: `test: synthetic songs + baseline`.

### Task 3: Real public-domain songs (yt-dlp, licence-checked)

**Files:** Create `tests/real_songs.py`, `tests/fetch_songs.py`, `tests/test_real.py`

**Interfaces:**
- `SONGS: list[RealSong]`, each a dict with:
  - `id`, `query`
  - `clip: (start, end)` chosen after fetching, 60–120 s
  - `meter`
  - `romans_allowed: set[str]`
  - `lyrics_first_line: str`
- Fetcher:
  - `fetch(song) -> Path | None` in `tests/fetch_songs.py`.
  - Run `yt-dlp "ytsearch15:<query>" --dump-json --flat-playlist`, then a full `--dump-json` per
    candidate.
  - Take the first result whose `license` matches `/creative commons|public domain/i` and whose
    duration is between 60 and 420 s.
  - Download with the same format string as `serve.py` to `tests/data/real/<id>.mp4`.
  - Write `tests/data/real/<id>.json` with the URL, title, licence and uploader.
  - Return `None` if nothing qualifies, and the test then `skip`s with the reason.
- Songs:

| id | meter | romans_allowed | lyrics_first_line |
|---|---|---|---|
| `amazing_grace` | 3 | {I, IV, V} | `"amazing grace how sweet the sound that saved a wretch like me"` |
| `twinkle` | 4 | {I, IV, V} | `"twinkle twinkle little star how i wonder what you are"` |
| `oh_susanna` | 4 | {I, IV, V} | `"i come from alabama with my banjo on my knee"` |

- [ ] **Step 1: Write tests** (`@pytest.mark.real`). Per song, record and assert against the baseline:
  - share of bars whose chord's `roman(name, result_key)` is in `romans_allowed`;
  - meter match;
  - melody coverage (`coverage_of` melody against the vocals-stem active windows, using the same rule as `pipeline.coverage`);
  - lyrics `wer` on the first line (`result.get("words")`);
  - wall time.
- [ ] **Step 2:** `.venv/bin/python tests/fetch_songs.py`. Expected: prints, per song, the chosen title, licence and URL, or "none qualifying". Show the list to the user before the first download.
- [ ] **Step 3:** Add `@pytest.mark.user` `test_user_song` on `downloads/66avB2FwbT4.mp4` (skip if absent). It records melody and bass coverage: the reported bug, with baseline melody coverage ≈ 0.4.
- [ ] **Step 4:** `pytest -m "real or user" --update-baseline`. Expected: baseline entries written.
- [ ] **Step 5:** Commit: `test: real public-domain songs + user-song regression`.

### Task 3b: Annotated test datasets (spec "Test data")

**Files:** Create `tests/datasets.py`, `tests/test_datasets.py`. Data goes in `tests/data/ds/<name>/` (gitignored).

**Interfaces:**
- `tests/datasets.py`:
  - `fetch(name: str) -> Path`: idempotent. Downloads only the subset in the spec table, using `mirdata` (`slakh` version `baby`, `guitarset`, `vocadito`, `saraga_carnatic`, `saraga_hindustani`), Zenodo (Tiny AAM 6771120, MedleyDB_Sample 1438309), HF (`jamendolyrics/jamendolyrics`) and GitHub (POP909).
  - `items(name) -> list[Item]`, where `Item = {id, audio: Path, truth: dict}`. `truth` uses the result's own key names (`layers`/`notes`, `chords`, `beats`, `downbeats`, `meter`, `sections`, `words`, `tonic_hz`, `raga`, `tala`), so the metrics from Task 1 apply unchanged.
- Subsets:

| Dataset | Subset |
|---|---|
| BabySlakh | tracks 1–6 |
| Tiny AAM | 5 |
| GuitarSet | 6 (jazz/rock/funk × comp/solo) |
| vocadito | 8 |
| JamendoLyrics | 5 English songs |
| Saraga Carnatic | 3, by tala: Adi, Rupaka, Misra Chapu |
| Saraga Hindustani | 2 |
| POP909 | ids 001–005 |

- Install `mirdata` into `.venv` (Task 0 already installed pytest).

- [ ] **Step 1:** Unit test with a mocked network: `items()` on a fake mirdata track maps the annotations to the truth keys (beats → seconds, chords → `{t, d, name}` in Harte syntax).
- [ ] **Step 2:** Implement. Run `.venv/bin/python -m tests.datasets fetch-all`. Expected: prints each dataset, its licence string and its size, about 20 GB in total. Saraga's two zips dominate; tell the user before starting this download.
- [ ] **Step 3:** `tests/test_datasets.py` (`@pytest.mark.real`), parametrised over the items. It runs `pipeline.run` (cached) and records into `scores`:
  - melody/bass/instrument `note_f1`
  - `chord_accuracy` (majmin and sevenths via `mir_eval.chord`)
  - beat/downbeat F
  - meter
  - sections `boundary_hit`
  - lyrics WER
  - tonic error in cents
  - sama F

  `--update-baseline` stores the baseline.
- [ ] **Step 4:** `tests/report.py` prints the **report card**: rows = style (western, metal*, jazzpop, synthpop, folk, indian-film, indian-classical), columns = metrics, values = mean (n). Rows marked * come from the user's own songs only.
- [ ] **Step 5:** Commit: `test: annotated dataset subsets + per-style report card`.

### Task 4: Melody and bass coverage (Module 1a)

**Files:** Modify `pipeline.py` (`run` song branch, new `coverage`). Test: `tests/test_unit_pipeline.py`, `tests/test_real.py`

**Interfaces:**
- Produces: `coverage(notes: list[dict], stem: Path, win: float = 2.0) -> float`.
- Produces: `result["layers"][<group>]` for **every** MuScriptor group that has ≥ 8 notes (drums excluded), with label `"<Group name> (original part)"` and `instrument: <group>`. These replace today's merged `guitar`/`piano` layers, and `melody`/`bass` stay as they are.

- [ ] **Step 1: Failing unit tests.**
  - `test_all_groups_become_layers`: a fake `muscriptor()` returning `{violin: 10 notes, synth_lead: 9, flutes: 3, drums: 50}` gives layers `violin` and `synth_lead`, and no `flutes` (< 8) or `drums`.
  - `test_coverage_full_and_half`: a stem that is loud in 0–10 s and 20–30 s. Notes covering 0–10 s give 0.5; notes covering both stretches give 1.0.
  - `test_coverage_silent_stem_is_1`.
- [ ] **Step 2:** Run them. Expected: FAIL (no `coverage`).
- [ ] **Step 3:** `patch -p0 < pipeline_draft.patch` (coverage parts). Then fix
  `muscriptor(stems["bass"], BASSES, …)` to use `list(BASSES)`.
- [ ] **Step 4:** Unit PASS, then run `pytest -m user`. Expected: melody coverage ≥ 0.8 and bass coverage ≥ 0.8 on the user song. Raise those two thresholds in `baseline.json` to the new values minus 0.02.
- [ ] **Step 5:** Commit: `fix: re-transcribe vocals/bass stems when the mix pass misses them`.

### Task 5: Bars, meter, key, chords on every bar (Module 1b)

**Files:** Create `facts.py`. Modify `pipeline.py` (`beat_times`, `chords_and_beats`, `chord_accompaniment`, `run`). Test: `tests/test_unit_facts.py`

**Interfaces:**
- `beat_times(wav) -> tuple[np.ndarray, np.ndarray]` now returns `(beats, downbeats)`. The librosa fallback returns every 4th beat as the downbeat.
- New in `facts.py`:
  - `meter_from(beats, downbeats) -> int`: the median count of beats per bar, rounded to 3 or 4.
  - `estimate_key(notes: list[dict], chords: list[dict]) -> tuple[str, float]`: a Krumhansl profile on a duration-weighted pitch-class histogram, giving e.g. `("D minor", 0.81)`.
- `chord_accompaniment(chords, downbeats: list[float])`: re-strike on each downbeat inside the chord (the patch hunk, switched from `beats[per_bar-1::per_bar]` to downbeats).
- New result keys: `downbeats: list[float]`, `meter: int`, `key: str`, `key_confidence: float`. All times are absolute.

- [ ] **Step 1: Failing tests:**
  - `test_meter_from_waltz`: beats every 0.5 s, downbeats every 1.5 s → 3.
  - `test_restrike_every_bar`: one chord over 8 s with downbeats every 2 s gives 4 strikes × 3 notes.
  - `test_estimate_key_c_major_scale` → `"C major"`.
  - `test_facts_absolute_times`: `run(..., start=10)` on the synthetic `pop_C_4_4`; every downbeat is ≥ 10, and the first is within 10–12.4 s. Mark it `slow`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. `File2Beats.__call__` already returns `(beats, downbeats)`; keep both.
- [ ] **Step 4:** `pytest -m unit` passes, then `pytest -m slow`. Expected: downbeat F ≥ 0.8 on all three synthetic songs, `waltz_G_3_4` meter == 3, and chord accuracy not below baseline.
- [ ] **Step 5:** Commit: `feat: downbeats, meter, key; chords re-struck every bar`.

### Task 5b: Chord vocabulary: BTC + power chords + slash bass

**Files:** Create `chords.py`. Modify `pipeline.py` (`chords_and_beats` delegates to it). Test: `tests/test_unit_chords.py`

**Interfaces:**
- `recognise(mix: Path, stems: dict[str, Path] | None, beats, downbeats) -> list[dict]`, returning chords `{t, d, name, bass?, conf}`.
  - `name` is Harte-style, simplified to a display form: `C`, `Cm`, `C7`, `Cmaj7`, `Cm7`, `Csus4`, `C5`, `C/E`.
- Engine: `puar-playground/btc-chord` `model.predict(path, device="cpu")`. If that import fails, fall back to the existing librosa path with extended templates.
- Power chord: on the `guitar` stem (otherwise `other`), when the beat-synced chroma at the 3rd is < 0.25 × mean(root, 5th), the name becomes `<root>5`.
- Slash: when the bass-stem pitch class differs from the root for ≥ 60% of the chord's beats, add `/<bass>`.

- [ ] **Step 1:** Install the wrapper into `.venv` (follow its README; record the exact package/commit in `requirements-lock.txt`). Check its licence file says MIT.
- [ ] **Step 2: Failing tests:**
  - `test_power_chord_from_dyad_chroma`: synthetic chroma with energy on E and B only → `E5`.
  - `test_slash_bass`: a C chord over E bass → `C/E`.
  - `test_simplify_harte`: `"C:maj7"` → `"Cmaj7"`, `"A:min7"` → `"Am7"`, `"G:sus4"` → `"Gsus4"`.
  - `test_btc_fallback_when_missing`: monkeypatch the import to fail; the result still has chords.
- [ ] **Step 3:** Implement. Unit PASS. Then `pytest -m real -k "guitarset or aam"`: sevenths accuracy ≥ baseline + 0.05, majmin ≥ baseline.
- [ ] **Step 4:** Commit: `feat: large-vocabulary chords (BTC), power chords, slash bass`.

### Task 5c: Meter beyond 3/4 and 4/4

**Files:** Modify `facts.py` (`meter_from` becomes `estimate_meter`). Test: `tests/test_unit_facts.py`, `tests/test_synthetic.py`

**Interfaces:**
- `estimate_meter(beats, downbeats, onsets) -> {"beats_per_bar": int, "compound": bool, "label": str}`, e.g. `{"beats_per_bar": 3, "compound": True, "label": "9/8"}`.
- Re-decoding: `madmom.features.downbeats.DBNDownBeatTrackingProcessor(beats_per_bar=[k])` over the Beat This! beat activations, for k in {2, 3, 4, 5, 6, 7, 8, 9}, keeping the best log-probability. This runs only when the median downbeat spacing is not cleanly 3 or 4 (IQR > 0.5 beat).
- Compound: median onsets per beat ≈ 3 (from drums or note onsets).
- Result keys: `meter` (the dict above; `normalizeResult` in Task 9 accepts an int too), `downbeats`.
- `POST /api/meter?id=&label=9/8` re-computes downbeats, bars, chord re-strikes and the cover without re-transcribing. Add it to `serve.py`.

- [ ] **Step 1:** Add synthetic scores `odd_D_5_4` (5/4, 110 bpm), `odd_E_7_8` (7/8 as 2+2+3) and `jig_G_9_8` (9/8, triplet subdivision) to Task 2's set.
- [ ] **Step 2: Failing tests:**
  - `test_compound_from_triplet_onsets` → compound True.
  - `test_meter_label` → `(3, True)` gives "9/8", `(5, False)` gives "5/4", `(2, True)` gives "6/8".
  - `pytest -m slow -k "odd or jig"`: meter correct on all three, downbeat F ≥ 0.7.
- [ ] **Step 3:** Implement (madmom from the CPJKU fork that Beat This! uses; record the version in `requirements-lock.txt`). Then PASS.
- [ ] **Step 4:** Commit: `feat: odd and compound meters with user override`.

### Task 6: Sections (Module 1c)

**Files:** Modify `facts.py`, `pipeline.py` (`run`). Test: `tests/test_unit_facts.py`, `tests/test_synthetic.py`

**Interfaces:**
- `sections(wav: Path, downbeats: list[float], min_bars: int = 4) -> list[dict]` returns `[{t, d, label}]`.
- Approach:
  1. Bar-synchronous features: chroma_cqt + 13 MFCC, standardised.
  2. `librosa.segment.recurrence_matrix(mode="affinity", width=2)`.
  3. Spectral clustering with k chosen from 2–5 by eigengap (the Laplacian segmentation recipe, McFee & Ellis 2014).
  4. Merge segments shorter than `min_bars`.
  5. Label clusters by first appearance: A, B, C. A repeat whose mean bar distance to the first instance exceeds the 75th percentile of within-label distances gets `′`.
- Result key: `sections` (absolute times).

- [ ] **Step 1: Failing tests.**
  - `test_labels_first_appearance`: the clusters `[2, 2, 0, 0, 2]` map to `A A B B A`.
  - `test_merge_short_segments`.
  - In `test_synthetic`: section `boundary_hit ≥ 0.66` and label pattern `== "ABA"` (ignoring `′`) for `pop_C_4_4`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** The unit and slow tests PASS.
- [ ] **Step 5:** Commit: `feat: song sections A/B/A′`.

### Task 6b: Vocal type per section + style profile

**Files:** Create `style.py`. Modify `pipeline.py` (`run`). Test: `tests/test_unit_style.py`

**Interfaces:**
- `vocal_types(vocals: Path, sections) -> list[str]`, one of `sung|rap|scream|none` per section.
  - torchfcpe (or torchcrepe) f0 at 10 ms on the vocals stem.
  - `none`: vocals RMS < 0.1 × mix.
  - `sung`: voiced ratio ≥ 0.5 and median within-note pitch std ≤ 60 cents.
  - `scream`: spectral flatness of the vocals > 0.3 with voiced ratio < 0.5.
  - `rap`: everything else.
- `guess_style(res, stems) -> {"style": str, "scores": dict}`, using the heuristics in the spec. Ties go to `western`.
- Result keys: `sections[i].vocal`, `style`, `style_scores`.
- Melody notes inside `rap`/`scream` sections are moved to `layers.vocal_rhythm`, keeping onsets only, and removed from `melody`.
- The UI gets a "Style" select (Auto + the 8 styles), which reruns the cover and lesson only.

- [ ] **Step 1: Failing tests** with synthetic signals:
  - a steady 220 Hz sine gives `sung`;
  - noise bursts with speech-like envelopes give `rap`;
  - silence gives `none`;
  - `guess_style` with 40% 7th chords gives `jazzpop`;
  - with 80% power chords + high flatness gives `metal`;
  - with a drone + 0.05 changes/bar gives `indian-classical`.
- [ ] **Step 2:** Implement. PASS. Then `-m user`: on the user's own songs (if present in `downloads/`), print style guesses for a manual sanity check.
- [ ] **Step 3:** Commit: `feat: vocal type per section and style profile`.

### Task 7: Lyrics with Whisper (Module 1d)

**Files:** Create `lyrics.py`. Modify `pipeline.py` (`run`, new `lyrics` flag), `serve.py` (pass `lyrics=q.get("lyrics","1")=="1"`). Test: `tests/test_unit_lyrics.py`, `tests/test_real.py`

**Interfaces:**
- `transcribe_words(vocals: Path, offset: float) -> dict | None` returns `{"words": [{t, d, w}], "lines": [{t, d, text}], "language": str}`.
  - Uses `mlx_whisper.transcribe(path, path_or_hf_repo="mlx-community/whisper-large-v3-turbo", word_timestamps=True, condition_on_previous_text=False)`.
  - Lines are Whisper segments.
  - Returns `None` when the vocals RMS is < 0.02 × the mix RMS, or when no words are found.
  - Afterwards: `del` the model, `gc.collect()`, `mx.clear_cache()`.
- `run(..., lyrics: bool = True)`. Result keys: `words` and `lines` when found.
- Progress stage: `"Writing down the words (Whisper)"` at 0.78.

- [ ] **Step 1:** `uv pip install --python .venv/bin/python mlx-whisper`. Check: `.venv/bin/python -c "import mlx_whisper"`.
- [ ] **Step 2: Failing tests.**
  - `test_lyrics_none_on_silence` (2 s of zeros → `None`, no model load: patch `mlx_whisper.transcribe` to raise if it's called).
  - `test_lines_offset_applied` (with a fake transcribe result and `offset=10`, all `t` are ≥ 10).
- [ ] **Step 3:** Implement. Run unit, then `pytest -m real`. Expected: first-line WER ≤ 0.35 on each fetched song, and wall time ≤ 1.5× baseline.
- [ ] **Step 4:** Commit: `feat: timed lyrics from the vocals stem (mlx-whisper)`.

### Task 7b: Paste-and-align lyrics + romanisation

**Files:** Modify `lyrics.py`, `serve.py` (`POST /api/lyrics?id=` with a text body). Test: `tests/test_unit_lyrics.py`

**Interfaces:**
- `align_words(vocals: Path, text: str, lang: str | None, offset: float) -> dict`: same output as `transcribe_words`.
  - Uses `torchaudio.pipelines.MMS_FA` + uroman romanisation for the alignment tokens; displayed words stay as the user typed them.
- `romanise(text, lang) -> str`: `indic_transliteration` script → IAST "readable"; Urdu decoded via Devanagari when Whisper returns Urdu script for a Hindustani song.
- Result: `words[i].roman` added when the script is not Latin.

- [ ] **Step 1:** Install `indic-transliteration` and `uroman`. Check that `torchaudio.pipelines.MMS_FA` loads (≈ 1.2 GB download on first use; tell the user).
- [ ] **Step 2: Failing tests:**
  - `romanise("नमस्ते", "hi")` gives `"namaste"` (lowercase, no diacritics in readable mode);
  - `align_words` on a synthetic TTS-free fixture (3 tone bursts) with text "a b c" gives 3 words in order with increasing `t`;
  - `-m real -k jamendo`: aligned-word onset error has median < 0.3 s.
- [ ] **Step 3:** Implement. PASS.
- [ ] **Step 4:** Commit: `feat: paste lyrics and align them; romanised Indian lyrics`.

### Task 7c: Indian mode analysis (tonic, svaras, raga suggestions, tala)

**Files:**
- Create: `indian.py` (main venv), `iam_worker.py` (runs inside `.venv-iam`), `ragas.json` (≈ 30 ragas: arohana/avarohana in svara names).
- Test: `tests/test_unit_indian.py`

**Interfaces:**
- `.venv-iam`: Python 3.11 with `compiam` from git master + `essentia` + the `[torch]` extra.
  - Called as `.venv-iam/bin/python iam_worker.py <op> <wav> > out.json`, with op ∈ `tonic|pitch|tala`.
  - Run with `-I` and a fixed cwd outside `tests/data`.
- `indian.analyse(mix, vocals, style) -> dict`. Result keys:
  - `tonic_hz`
  - `svaras: [{t, d, svara, octave, cents, gamaka}]`, where `gamaka` ∈ `none|glide|kampita|grace`
  - `raga_suggestions: [{name, score}] × 3`
  - `tala_candidates`
  - downbeats replaced by sama when the style is classical
- `quantise(cents_track, allowed: list[str]) -> svaras`: stable ≥ 80 ms within ±30 cents → svara. Oscillation ≥ 2 cycles of ≥ 50 cents → kampita. Monotonic slide > 100 cents in < 250 ms → glide. Notes < 80 ms → grace.
- `suggest_ragas(pitch_class_hist, ragas.json) -> top3`: cosine similarity on 12-bin presence, penalising out-of-raga energy.
- Film style: tonic = key root, pitch from torchfcpe, no raga suggestions.

- [ ] **Step 1:** Create `.venv-iam` with uv. Check that `iam_worker.py tonic` on a Saraga track runs and prints JSON. If compiam master fails to install on arm64, stop and report; plan B is Essentia-only tonic + torchfcpe pitch + Beat This! with a user-chosen tala.
- [ ] **Step 2: Failing tests:**
  - `quantise` on a synthetic cents track (steady 0 → 200 → 400 cents) gives `S R2 G3`;
  - a 6 Hz ±80-cent oscillation gives `kampita`;
  - `suggest_ragas` with Mohanam's pitch classes (S R2 G3 P D2) gives Mohanam in the top 3;
  - `ragas.json` contains Abheri, Kadanakutuhalam and Sri.
- [ ] **Step 3:** Implement. Unit PASS. Then `-m real -k saraga`:
  - tonic error is within 50 cents on ≥ 4/5 tracks;
  - the correct raga is in the top 3 on ≥ 3/5 (report-only at first);
  - sama F is recorded.
- [ ] **Step 4:** Commit: `feat: Indian mode (tonic, svaras with gamakas, raga suggestions, tala)`.

### Task 8: Learner-first default flow (Module 1e)

**Files:** Modify `piano-coach.html` (`trRow`/`trRow2` markup, `Song.load`).

- [ ] **Step 1:**
  - Wrap mode, engine, isolate and From/To in `<details id="trMore"><summary>More options</summary>`. Defaults: mode `song`, engine `hq`.
  - Add a checkbox `trLyrics` (checked), sent as `lyrics=1|0`.
  - Make `Transcribe` the only visible control after a file is loaded.
- [ ] **Step 2: Verify in the browser** (port 8000, the single server).
  - Load `tests/data/real/twinkle.mp4`. Only the Transcribe button and "More options" show.
  - A run produces a result with `key`, `meter`, `downbeats`, `sections` and `words`.
  - Check in the console: `Object.keys(Song.result)`.
- [ ] **Step 3:** Commit: `feat: drop a song → everything, expert options folded away`.

### Task 9: `song-core.js` extraction + page tests

**Files:** Create `song-core.js`, `tests/song-core.test.js`. Modify `piano-coach.html` (add `<script src="song-core.js">` before the main script, and call `SongCore.*`).

**Interfaces** (all pure, no DOM), in `globalThis.SongCore`:
- `normalizeResult(res) -> res`: fills `key` (estimated from notes if missing), `meter` (4), `downbeats` (every 4th beat), `sections` (`[]`), `words` (`[]`), and `lyrics:false` when there are no words. Opens old saved results.
- `roman(chordName, key) -> string`, the same as `tests/metrics.roman`.
- `transposeChord(name, semis, key?) -> string`: spells notes with flats in flat keys.
- `bars(res) -> [{t, d, chord, roman}]`: one entry per downbeat.
- `leftHand(bars, style: "block"|"bass-chord"|"broken", meter) -> notes`
- `arrangement(res, {style, transpose, chordEdits: {barIndex: name}}) -> notes`: melody (RH) + left hand.
- `toMidi(notes, tempo, meter) -> Uint8Array`: format 1, two tracks (h:'r' RH and h:'l' LH), 480 PPQ.
- `singAlongModel(res, transpose) -> {notes, words, lines}`: the melody transposed, with each word attached to the nearest melody note within 0.3 s.
- `applyOverrides(res, overrides) -> res`: a pure merge. `overrides` holds `{style, meter, key, tonic_hz, raga, tala, chords: {bar: name}, sections: [...], melodyEdits: [{op: "add"|"del"|"move", ...}], vocal: {sectionIdx: type}, words, instrument: {target, range, shift, position, capo}, cover: {difficulty, textures, reharm, arc}, notation, tolerance}`. The result is marked `res.overridden = [keys]`. Every later module reads facts only through `applyOverrides`.

- [ ] **Step 1: Failing Deno tests:**
  - `roman` cases from Task 1;
  - `transposeChord("Bb", 2) === "C"`, `("F#m", 1) === "Gm"`, `("C", -1, "F major") === "B"`;
  - `normalizeResult` on the old shape `{layers, chords, beats}` gives `meter === 4` and `sections.length === 0`;
  - `leftHand` "bass-chord" in 4/4 gives a bass note on beat 1 and the chord on beats 2–4;
  - `leftHand` "block" in 3/4 gives one strike per bar;
  - `toMidi` bytes start with `MThd` and contain 2 `MTrk`, and parsing the header gives format 1;
  - `singAlongModel` with no words gives `words.length === 0` and does not throw.
  - `applyOverrides`: a chord override on bar 3 changes `bars(res)[3].chord` only; an empty overrides object is the identity; `overridden` lists the applied keys.
- [ ] **Step 2:** `.venv/bin/deno test tests/song-core.test.js`. Expected: FAIL.
- [ ] **Step 3:** Implement. Move the page's existing `chordAt`, key estimation and phrase helpers that these need into `song-core.js`, and have the page call them (no behaviour change).
- [ ] **Step 4:** Deno PASS. Browser smoke test: open a saved job, and the Part menu, playback and phrases work as before.
- [ ] **Step 5:** Commit: `refactor: song-core.js with tests (roman, transpose, LH styles, MIDI)`.

### Task 10: Sing-along (Module 2)

**Files:** Modify `piano-coach.html` (new panel `#sing` inside `songWork`, `SingAlong` object).

- [ ] **Step 1:** Add the controls:
  - backing = every stem except vocals, played together through Web Audio `MediaElementSource`s into one gain;
  - `guideVol` slider for the vocals stem (0–100%, default 30);
  - section loop select (from `sections`);
  - speed 0.75/1 (`preservesPitch`);
  - `transpose` −5…+5, which shifts the synth guide and the target line only. When it isn't 0, show the note "the recording keeps its key".
- [ ] **Step 2:** Add the canvas pitch lane:
  - target notes from `singAlongModel`, scrolling with the stem time;
  - live mic pitch (the existing `Mic` loop: the strongest candidate when RMS is above the threshold) drawn as a line;
  - a target note turns green when the mic is within ±50 cents for > 40% of its length;
  - the lyric line under the lane, with the current word highlighted.
- [ ] **Step 3:** With no words, hide the lyric line and show "No words found (instrumental?)". With no stems (piano mode), hide the panel.
- [ ] **Step 4: Verify in the browser** with the cached `twinkle` result. Words highlight in time (±0.3 s by ear), the guide volume works, and a section loop repeats. The `SongCore` tests still pass.
- [ ] **Step 5:** Commit: `feat: sing-along (backing track, guide voice, pitch lane, karaoke words)`.

### Task 11: Craig Wright lesson engine: Listening Guide, units, exercises (Module 3, spec Revision 5)

**Files:**
- Create: `lesson.js` (`globalThis.Lesson`, pure), `glossary.json` (term → plain-language definition, ≥ 40 terms incl. beat, meter, downbeat, tempo, phrase, cadence, chord, harmonic rhythm, bass line, ostinato, texture, timbre, form, verse/chorus, A/B, raga, tala, gamaka, sruti, kriya), `tests/lesson.test.js`.
- Modify: `piano-coach.html`. The Song breakdown tab gets 4 stages: **Hear it → Understand it → Play it → Make it yours**.

**Interfaces:**
- `Lesson.guide(res) -> [{t, d, section, events: [string]}]`, one row per section, or per 4–8 bars in long sections. Events are generated only from facts with `conf ≥ 0.6`:
  - instrument entries and exits (layer onsets / stem RMS rising above 0.1 × mix);
  - chord-change rate (changes per bar, "regular" if CV < 0.3);
  - bass pattern repeats (bar-level bass pitch-class sequence equal to an earlier one);
  - ostinato start;
  - texture (number of active layers: "thin" ≤ 2, "full" ≥ 4);
  - dynamics (section RMS relative to the song: softer/louder);
  - melody shape (rising, falling or arch, from the first and last thirds);
  - vocal type change (sung → rap).
- `Lesson.units(res) -> Unit[]`, in Wright's order:
  `instruments, rhythm, melody, harmony, bass, form, texture, review`
  (classical Indian: `instruments, sruti, tala, raga, melody, form, review`).
  - `Unit = {id, title, lecture: {n, title, url}, html, listen: [{stem?, from, to, prompt}], exercises: Exercise[], play: {kind, notes}}`.
  - Lecture links: Open Yale MUSI 112, L2 instruments, L3–4 rhythm, L5–6 melody, L7 harmony, L8 bass, L9–11/L14 form/ostinato.
- `Lesson.exercises(res) -> Exercise[]`.
  - `Exercise = {id, t, kind: "meter"|"regular-harmony"|"instrument-entry"|"new-or-return"|"melody-shape"|"same-bass"|"conduct", question, choices, answer, explain}`.
  - Never generated from a fact with `conf < 0.6`.
- `Lesson.ostinato(res) -> [{t, d, bars, kind: "bass"|"chords", repeats}]`: a 2–8 bar cycle repeated ≥ 3 times.
- `Lesson.compare(res, library: res[]) -> [{otherId, title, shared: "meter"|"progression"|"ostinato"|"raga"|"scale"|"form", text}]`. Uses saved facts only; returns `[]` when the library is empty.
- Conduct exercise (UI):
  - patterns for 2, 3 and 4, and groupings for 5 (3+2), 7 (2+2+3) and 9 (3+3+3), or kriya for Adi, Rupaka and Misra Chapu;
  - an animated conducting path;
  - taps from the keyboard space bar, Casio MIDI or mic onsets;
  - scoring = median tap error vs beats, and whether taps land on downbeats.

- [ ] **Step 1: Failing Deno tests** (fixtures: a cached real result + a hand-made ABA result):
  - `guide` rows cover the whole song with no gaps, and every event string references a fact present in `res`.
  - With a fact's `conf` 0.5, no guide event or exercise uses it.
  - `units` order is exactly as above for western, and the Indian order for `indian-classical`; each has a lecture URL on `oyc.yale.edu`.
  - `exercises` on the ABA fixture include `new-or-return` at the start of the second A with answer "return of A", and `meter` with answer 4.
  - `ostinato` on a fixture with a 4-bar bass loop ×4 gives one ostinato, `bars` 4, `repeats` 4; it returns nothing for non-repeating bass.
  - `compare` with a library song sharing the I–V–vi–IV progression mentions that progression; an empty library gives `[]`.
  - Every exercise `explain` and guide event uses only words that are plain English or defined in `glossary.json` (a test scans for musical terms not in the glossary).
- [ ] **Step 2:** Run `.venv/bin/deno test tests/lesson.test.js`: FAIL. Implement. PASS.
- [ ] **Step 3: UI.**
  - **Hear it:** the Listening Guide table scrolls with playback; the current row is highlighted; click to jump; stem solo buttons per row.
  - **Understand it:** unit cards with "Listen for…" clips, exercises (multiple choice; the answer plays the moment back), glossary pop-ups and the lecture link.
  - **Play it:** each unit's `play` notes go through `Instruments.arrange`/`fit` for the chosen target and are shown/played. No new practice scoring (the user doesn't want feedback); the existing mic/MIDI wait-mode stays unchanged.
  - **Make it yours** opens the Studio.
- [ ] **Step 4: Browser check.**
  - On the user's song: the guide follows playback; at least 5 exercises appear and give feedback; the conduct exercise scores taps; lecture links open.
  - On `amazing_grace`: 3-beat conducting.
  - On a Saraga track: kriya counting for its tala.
- [ ] **Step 5:** Commit: `feat: Craig Wright lesson engine (listening guide, units, exercises, conducting, ostinato, comparisons)`.

### Task 11b: Lesson variants by style

**Files:** Modify `lesson.js`, `tests/song-core.test.js`.

- [ ] **Step 1: Failing tests:**
  - style `indian-classical` gives step ids `["sruti", "raga", "tala", "melody", "form"]`:
    - `sruti`: Sa + drone;
    - `raga`: arohana/avarohana, played, with svaras shown alongside Western notes;
    - `tala`: kriya counting for Adi = clap, finger 1–3, clap, wave, clap, wave;
  - `metal`'s harmony step mentions power chords and the riff;
  - `hiphop`'s melody step says "rapped — the loop carries the tune" when > 50% of sections are rap;
  - `jazzpop`'s harmony step lists the 7th chords with guide tones.
- [ ] **Step 2:** Implement. PASS. Browser check on one song per style available locally.
- [ ] **Step 3:** Commit: `feat: style-aware lessons (Carnatic, metal, hip-hop, jazz-pop)`.

### Task 12: Piano cover engine (Module 4a)

**Files:** Create `arrange.js` (`globalThis.Arrange`, pure), `tests/arrange.test.js`. Load it in `piano-coach.html` after `song-core.js`.

**Interfaces:**
- Consumes: `SongCore.bars`, `normalizeResult`, `transposeChord`, and result keys `layers`, `sections`, `downbeats`, `meter`, `key`.
- Produces: `Arrange.cover(res, opts) -> {notes, sectionStyles}`. Notes are `{t, d, p, a, h:'r'|'l', role:'melody'|'harmony'|'bass'|'fill'}`.
  - `opts = {level: 1|2|3, sources: string[]` (layer keys feeding groove/fills, default `["bass"]`)`, sectionStyles?: {label: "root"|"fifths"|"broken"|"octave-chord"}, transpose: 0, chordEdits: {}, maxPerHand: 3}`.
- `Arrange.chorusLabel(res) -> string|null`: the most repeated label with the highest mean RMS (from `energy` per section if present, otherwise note density).
- `Arrange.check(notes, opts) -> {playable: bool, problems: string[]}`: the spacing rules.

**Rules (values from the spec):**
- **Melody:** the vocal melody is RH and always the top voice.
  - Chorus at level ≥ 2: add an octave below (level 3) or a 3rd/6th below that is in the chord (level 2).
- **LH per section,** constant inside the section:
  - level 1: `root` (or `fifths`);
  - level 2: `broken` 1-5-8(-10), rhythm from the onsets of the `sources` layers in that bar, snapped to the 8th-note grid;
  - level 3: `octave-chord`, with syncopation from the bass onsets.
- **Energy:** verse velocity 0.5, chorus 0.75. A section directly before the chorus ramps its density from level − 1 up to level.
- **Fills:**
  - In bars where the melody rests ≥ 1 bar, copy notes from the first selected non-bass source in that bar, moved into RH range C4–C6.
  - Intro: the first fill-able hook, one octave up. Outro: the same hook.
- **Spacing:**
  - LH between C2 and C4;
  - no two LH notes a 3rd apart below C3;
  - span ≤ 12 semitones per hand (≤ 14 at level 3);
  - ≤ `maxPerHand` simultaneous notes;
  - voice-leading: pick the inversion with the smallest total movement.

- [ ] **Step 1: Failing Deno tests** (fixture: a cached real result, or a small hand-made result with sections A B A and a chorus B):
  - `playable at all levels`: `check(cover(res, {level: l}).notes).playable` for l = 1, 2, 3.
  - `melody on top`: ≥ 90% of melody notes appear as the highest RH note at their onset (octave-free).
  - `texture constant per section`: `sectionStyles` gives one style per section label.
  - `levels add notes`: mean notes per bar is strictly increasing over levels 1, 2, 3.
  - `sources change groove`: with `sources:["bass"]` vs `["bass","acoustic_guitar"]`, the LH onsets differ in ≥ 1 bar where the guitar plays.
  - `chord edit applies`: `chordEdits {0:"Am"}` → bar 0 LH pitch classes ⊆ {A, C, E}.
  - `no vocals`: a result without a melody gives an LH-only cover plus RH fills, and no throw.
- [ ] **Step 2:** `.venv/bin/deno test tests/`. Expected: FAIL. Then implement and run again: PASS.
- [ ] **Step 3:** In the browser, add "Piano cover" as the default Part: the Part menu lists `Piano cover (level 1/2/3)`. Listen on `twinkle` and the user's song (chorus fuller than verse, melody audible on top).
- [ ] **Step 4:** Commit: `feat: rule-based piano cover engine (lead sheet → two hands)`.

### Task 12b: Genre and Indian cover textures

**Files:** Modify `arrange.js`, `tests/arrange.test.js`.

**Interfaces:** `cover(res, opts)` reads `res.style` (or `opts.style`) and applies the spec's texture table. `sectionStyles` defaults come from the style.

- [ ] **Step 1: Failing tests,** one fixture per style:
  - metal: LH has octave pairs (p, p+12) on ≥ 80% of strikes; RH dyads are 5ths; no melody notes in `scream` sections.
  - hiphop: the RH repeats a 1–4 bar loop (bar-to-bar pitch-set similarity ≥ 0.8) in rap sections.
  - jazzpop level 1: LH dyads are root+3rd or root+7th; level 3: the LH has a rootless voicing with the 3rd and 7th between C3 and C4.
  - folk 9/8: LH strikes fall on dotted beats.
  - indian-classical: LH = Sa+Pa (pitch classes of `tonic_hz` and +7) on each sama; level 1 has no grace notes; level 3 renders kampita as a trill (≥ 4 alternating notes).
  - Every style passes `Arrange.check` (playable).
- [ ] **Step 2:** Implement. PASS.
- [ ] **Step 3:** Browser listen-through, one song per style, recording notes in `docs/superpowers/listening-log.md`. User preference tuning comes later (spec "Preferences to tune later").
- [ ] **Step 4:** Commit: `feat: style-specific cover textures incl. Carnatic drone and gamaka ornaments`.

### Task 12c: Romantic-jazz texture + style learned from reference covers

**Files:** Create `cover_style.py` (server), `tests/test_unit_cover_style.py`. Modify `arrange.js`, `tests/arrange.test.js`, `serve.py` (`POST /api/style?url=|file` → job → preset JSON saved in `styles/<name>.json`).

**Interfaces:**
- `cover_style.learn(midi_notes, beats, chords) -> Preset`.
  - `Preset = {name, notes_per_beat: {r, l}, lh_low, lh_span, arpeggio_share, lh_templates: [[{beat_frac, chord_tone, octave}]], extensions: {add9, maj7, m9, "6/9": share}, pedal_per_bar}`.
  - Beats come from Beat This! on the cover audio, chords from Task 5b, notes from Transkun.
  - `lh_templates`: per bar, LH onsets as (beat fraction, chord-tone index, octave offset), clustered (k-medoids, k ≤ 6).
- `Arrange.cover(res, {style: "romantic-jazz" | {preset}, arc: true|false, reharm: 0|1|2})`.
  - Romantic-jazz rules come from spec Revision 3.
  - `reharm` caps substitutions at 1 per 4 bars, at cadences only. Each is marked with `role: "reharm"` and `why` text.
  - `arc` raises the level per repeat of a section label (first time 1 → last time 3).
  - Pedal events are emitted as `{t, type: "pedal", on|off}`.
- `Arrange.check`: the span rule counts only notes held down at once (onset within 30 ms); pedalled arpeggios are allowed up to 24 semitones.

- [ ] **Step 1: Failing tests:**
  - romantic-jazz LH: in ≥ 70% of bars, the first LH note is the bass and later LH notes rise across ≥ 12 semitones; there is a pedal off+on at each chord change.
  - `reharm: 1` gives ≤ 1 `reharm` per 4 bars, each before a cadence, each with non-empty `why`; `reharm: 0` gives none.
  - `arc` with form A A′ A″ gives mean notes/bar strictly rising.
  - `learn()` on a synthetic MIDI with an Alberti bass gives a top template of root-5-3-5 in eighths, with `arpeggio_share` > 0.8.
  - A preset applied via `cover()` gives an `arpeggio_share` within 0.15 of the preset's.
  - Style distance to the POP909 piano tracks is recorded (report-only).
- [ ] **Step 2:** Implement. PASS.
- [ ] **Step 3: With the user's confirmation first,** fetch the 5 example covers (Koller *La La Land*, Birru ×3, yeju *Madwoman*) with yt-dlp into `tests/data/covers/` (local only). Learn presets `birru`, `koller` and `yeju`, and print their statistics. Apply `birru` to the user's Laufey song if present, and to `twinkle`; log a listen-through in `docs/superpowers/listening-log.md`.
- [ ] **Step 4:** Commit: `feat: romantic-jazz covers, reharmonisation, growing arc, style presets learned from reference covers`.

### Task 12d: Instrument targets, fit-to-instrument, notation

**Files:** Create `instruments.js` (`globalThis.Instruments`, pure), `tests/instruments.test.js`. Modify `piano-coach.html` ("Play it on" select + notation views).

**Interfaces:**
- `Instruments.profiles`: `keyboard | guitar | bansuri | harmonica | voice`, with the defaults in spec Revision 4 (Richter layout and bends verbatim, bansuri Sa = C and default G3–G5, keyboard 36–96).
- `Instruments.fit(melody, chords, target, opts) -> [{shift, position?, capo?, score, why}]`, top 3. Scoring and search space as in the spec.
- `Instruments.arrange(res, target, opts) -> {notes, chords?, strum?, beatbox?}`:
  - keyboard: delegates to `Arrange.cover`, clamped to the range;
  - guitar: chord shapes + strum pattern from the guitar/rhythm onsets (level 1), arpeggio pattern (2), melody + bass (3);
  - bansuri/harmonica/voice: the melody only (+ beatbox for bansuri when `opts.flutebox`).
- `Instruments.notate(note, target, opts)`:
  - bansuri: `{sargam: "S"|"r"|…, octave, holes: [0|0.5|1 ×6]}`;
  - harmonica: `{hole: 4, action: "blow"|"draw", bend: 0|1|2|3}` → text `"-3''"`;
  - guitar: `{string, fret}` (lowest-cost fingering: fret distance + string changes, preferring open strings);
  - keyboard: `{name, staffPos}`.
- `Instruments.beatbox(drumOnsets) -> [{t, syl: "B"|"K"|"Pf"|"ts"}]`: kick/snare/hat by the spectral centroid of the drum-stem onset.

- [ ] **Step 1: Failing Deno tests:**
  - harmonica (C Richter; blow 1–10 = 60 64 67 72 76 79 84 88 91 96, draw = 62 67 71 74 77 81 83 86 89 93): `notate(60) → "1"`, `notate(62) → "-1"`, `notate(67) → "-2"` or `"3"` (both accepted), `notate(71) → "-3"`, `notate(70) → "-3'"`, `notate(69) → "-3''"`, `notate(68) → "-3'''"`, `notate(61) → "-1'"`, `notate(66) → "-2'"`, `notate(65) → "-2''"`, `notate(87) → "8'"`, `notate(84) → "7"`. A pitch with no blow, draw or bend option (e.g. 75, E♭5) gives `{playable: false, why: "needs overblow"}`.
  - bansuri: with Sa = C, `notate(62) → sargam "R"` with 1 more hole open than S; C♯ → half-hole.
  - `fit` on a melody in E major for the C harmonica: the top result is shift −4 (to C) or 2nd position (shift +3 to G), with `why` mentioning bends.
  - `fit` keeps 100% in range when one is possible; otherwise it marks octave-folded notes.
  - guitar: a G–Em–C–D song at capo 0 gives open shapes for all chords; for an F–Dm–B♭–C song, the top result is capo 3 with D–Bm–G–A shapes, or the original with a reason.
  - `beatbox`: a low-centroid onset → `"B"`, a high one → `"ts"`.
- [ ] **Step 2:** Implement. PASS.
- [ ] **Step 3: Browser check:**
  - Switch "Play it on" through all 5 on the user's song; each shows its notation.
  - The fit list shows reasons.
  - Changing the shift re-renders without a server call.
- [ ] **Step 4:** Commit: `feat: play it on keyboard/guitar/bansuri/harmonica/voice with fit and notation`.

### Task 12e: Difficulty measure + slider

**Files:** Create `difficulty.js`, `tests/difficulty.test.js`. Modify `arrange.js`, `instruments.js` (accept `difficulty: 0..100`).

**Interfaces:**
- `Difficulty.score(notes, target) -> {score: 0..100, parts}`, with the parts per target as in the spec. Each part is normalised by fixed caps: keyboard notes/s per hand cap 8, polyphony cap 4, displacement cap 24 semitones/s; harmonica bends/min cap 20; bansuri half-holes/min cap 20.
- Arranging with `difficulty: d` picks the texture or level combination whose score is closest to d. The named levels 1/2/3 map to d = 20/50/80.

- [ ] **Step 1: Failing tests:**
  - `score` is monotonic over a hand-made easy < medium < hard trio, for each target;
  - arranging the same song at d = 10, 40, 70, 95 gives strictly increasing measured scores;
  - `score` of an empty arrangement is 0.
- [ ] **Step 2:** Implement. PASS. Replace the level select with a slider + presets in the UI.
- [ ] **Step 3:** Commit: `feat: measured difficulty and a difficulty slider`.

### Task 13: Interactive timeline + scale view (Module 4b)

**Files:** Create `timeline.js` (`globalThis.Timeline`, canvas UI). Modify `piano-coach.html` (`#studio` panel; it replaces the static roll when the Studio is open).

**Interfaces:**
- `Timeline.mount(canvas, res, cover, handlers)`.
- `handlers = {onSeek(t), onToggleMute(layer), onToggleSolo(layer), onToggleSource(layer), onSelectBars([i, j]), onChordEdit(i, name), onSectionStyle(label, style)}`.
- `Timeline.setView("pitch"|"degree")`, `Timeline.setPlayhead(t)`.
- Pure helper (in `song-core.js`, Deno-tested): `scaleDegree(p, key) -> {deg: 1..7 | null, inKey: bool}`, e.g. in "C major": `scaleDegree(64) -> {deg: 3, inKey: true}` and `scaleDegree(66) -> {deg: null, inKey: false}`.

- [ ] **Step 1:** Deno-test `scaleDegree` (the cases above + "A minor": `scaleDegree(69) -> deg 1`). FAIL, then implement, then PASS.
- [ ] **Step 2:** Rows:
  - one per layer (label, mute, solo, "use in cover" checkbox) + the "Piano cover" row;
  - top strips for sections, bars, chords (name + Roman) and lyrics.
  - Wheel = zoom, drag = scroll, click = seek + play.
  - Note colour = scale degree, with out-of-key notes outlined in red.
  - The view toggle switches the y-axis between pitch and degree.
- [ ] **Step 3:**
  - Selecting bars opens a chord picker (diatonic chords first, then all 24) and a section-style select. Changes re-run `Arrange.cover` and redraw within 100 ms on the user's song.
  - Mute/solo apply to stem playback and the synth.
  - Edits are saved in `localStorage['pianoCoachEdits:' + songName]`.
- [ ] **Step 4: Verify in the browser** on the user's song:
  - toggling guitar as a source changes the LH;
  - level 1 → 3 visibly thickens;
  - a chord edit plays back changed;
  - edits survive a reload.
- [ ] **Step 5:** Commit: `feat: studio timeline with layers, scale-degree view, edits`.

### Task 14: "Open in a DAW" export (Module 4c)

**Files:** Modify `song-core.js` (`toMidi` → `toMultitrackMidi`), `serve.py` (`GET /api/export?id=` streams a zip), `piano-coach.html` (button).

**Interfaces:**
- `SongCore.toMultitrackMidi(tracks: {name, notes, program}[], tempo, meter) -> Uint8Array`: format 1, 480 PPQ, a tempo/meter track + one track per layer + "Cover RH" and "Cover LH".
- `/api/export?id=<job>&midi=<base64 from page>` returns `application/zip` with `song.mid`, `stems/*.wav` and `README.txt` (BPM, key, meter).

- [ ] **Step 1:** Deno test: 3 tracks in gives an `MThd` with track count 4 (+ the tempo track); every track ends with an end-of-track event.
- [ ] **Step 2:** Pytest unit test: `/api/export` on a fake job dir with 2 stems gives a zip containing `song.mid`, `stems/bass.wav`, `stems/vocals.wav` and `README.txt`.
- [ ] **Step 3:** Implement and run both: PASS.
- [ ] **Step 4:** Verify by opening the zip's MIDI with `mido` (the track count matches) and importing it into GarageBand (the tracks line up with the stems at bar 1).
- [ ] **Step 5:** Commit: `feat: export multitrack MIDI + stems for DAWs`.

### Task 15 (optional spike, throwaway): Pop2Piano comparison

- [ ] Try `uv pip install --python .venv/bin/python "essentia==2.1b6.dev1034"`. If no wheel exists for macOS arm64, stop and report.
- [ ] Generate a cover of the `twinkle` clip with `composer1`…`composer3`, add it as a read-only `ai_cover` layer, and listen side by side.
- [ ] Report to the user. Keeping it is a new request (no licence was found for the weights, so it stays private and local).

### Final regression

- [ ] `pytest -m unit`, `pytest -m "slow or real or user"` (no metric below baseline − 0.02), and `deno test tests/` all pass.
