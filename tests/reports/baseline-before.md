# Pre-Fix Baseline Benchmark Report (`baseline-before`)

Captured by `teamwork_test_writer` (M1) before M2a–M2d pipeline fixes.

---

## 1. Unit & JS Test Suites

| Suite | Command | Result | Timing |
|---|---|---|---|
| Python unit (`-m unit`) | `.venv/bin/pytest --ignore=.env -q` (`BypassSandbox: true`) | **148 passed, 98 deselected**, 1 warning (`pkg_resources`), exit 0 | **10.03s** |
| Deno JS (`tests/*.test.js`) | `.venv/bin/deno test --allow-read tests/` | **118 passed, 0 failed**, exit 0 | **0.84s** |

---

## 2. Annotated Public Datasets (`tests/data/ds/` — 50 items, cached `2026-12-08`)

Snapshot saved to `tests/reports/baseline-before-ds.json` (278 metric records across all 50 items in `tests/datasets.py`).

| style | melody_note_f1 | bass_note_f1 | instrument_note_f1 | all_note_f1 | chord_majmin | chord_sevenths | beat_f | downbeat_f | meter_correct | section_boundary_hit | lyrics_wer | tonic_cents_err | sama_f | raga_top3 | tala_top1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| western | 0.04 (13) | 0.11 (7) | 0.12 (16) | 0.30 (24) | 0.71 (14) | 0.65 (14) | 0.87 (14) | 0.52 (14) | 0.57 (14) | 0.51 (5) | 0.39 (11) | - | - | - | - |
| classical | - | - | 0.51 (10) | 0.57 (10) | - | - | 0.69 (6) | 0.00 (6) | 0.00 (6) | - | - | - | - | - | - |
| metal* | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| jazzpop | - | - | 0.00 (2) | 0.52 (2) | 0.64 (2) | 0.34 (2) | 0.99 (2) | 1.00 (2) | 0.50 (2) | - | - | - | - | - | - |
| synthpop | - | - | - | - | - | - | - | - | - | - | 0.54 (2) | - | - | - | - |
| folk | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| hiphop | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| indian-film | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| indian-classical | - | - | - | - | - | - | - | 0.16 (5) | - | 0.83 (3) | - | 600 (5) | 0.26 (5) | 0.00 (5) | 0.00 (5) |

*Note: `lyrics_wer`, `tonic_cents_err`, and `tempo_err_pct` are lower-is-better.*

---

## 3. Synthetic (`-m slow`) & Cross-Genre (`test_cross_genre.py`) Live Execution Status

- **`tests/cross_genre_manifest.json`**: Finalized with **35 tracks** covering all **13 genres** in `downloads/library/library.json` (24 from `downloads/library/` + 11 newly downloaded in `downloads/cross_genre/`), validated by `test_cross_genre_manifest_schema` (passing in the 148-test unit run).
- **Pre-fix synthetic snapshot (`tests/scores.json`, `2026-12-08`)**: `chord_accuracy=1.0`, `beat_f=0.995..1.0`, `downbeat_f=0.980..1.0`, `meter_correct=1.0`, `section_boundary_hit=1.0`, `bass_note_f1=0.373..0.468`, `seconds_per_audio_minute=49.5..74.9`.
- **Live `-m slow` and `test_cross_genre.py -m "real or user"` runs**:
  - Attempted `TEST_SCORES_PATH=tests/reports/baseline-before-synth.json .venv/bin/pytest --ignore=.env -q -m slow` (`BypassSandbox: true`); the unsandboxed permission prompt timed out after 60s waiting for interactive approval.
  - Because Seatbelt sandbox aborts `mlx.core` / GPU model runs, live execution of `-m slow` and `tests/test_cross_genre.py -m "real or user"` (to populate `tests/reports/baseline-before-synth.json` and `tests/reports/baseline-before-cg.json`) awaits user approval for unsandboxed execution:
    ```zsh
    TEST_SCORES_PATH=tests/reports/baseline-before-synth.json .venv/bin/pytest --ignore=.env -q -m slow
    TEST_SCORES_PATH=tests/reports/baseline-before-cg.json .venv/bin/pytest --ignore=.env tests/test_cross_genre.py -m "real or user"
    ```
