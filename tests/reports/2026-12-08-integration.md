# Real-data check after integration (2026-12-08), 35/50 recordings

Mean per style: **now** (baseline before integration). Higher is better except lyrics_wer and tonic_cents_err.

## western
- all_note_f1: **0.15** (0.03), n=19
- bass_note_f1: **0.11** (0.77), n=7
- beat_f: **0.92** (0.86), n=9
- chord_majmin: **0.72** (0.74), n=9
- chord_sevenths: **0.66** (0.74), n=9
- downbeat_f: **0.81** (0.00), n=9
- instrument_note_f1: **0.05** (0.00), n=11
- lyrics_wer: **0.39** (1.00), n=11
- melody_note_f1: **0.03** (0.04), n=8
- meter_correct: **0.89** (0.00), n=9
- section_boundary_hit: **0.51** (0.00), n=5

## jazzpop
- all_note_f1: **0.00** (0.00), n=2
- beat_f: **0.99** (0.86), n=2
- chord_majmin: **0.64** (0.45), n=2
- chord_sevenths: **0.34** (0.45), n=2
- downbeat_f: **1.00** (0.00), n=2
- instrument_note_f1: **0.00** (0.00), n=2
- meter_correct: **0.50** (0.00), n=2

## synthpop
- lyrics_wer: **0.54** (1.00), n=2

## indian-classical
- downbeat_f: **0.16** (0.00), n=5
- raga_top3: **0.00** (0.00), n=5
- sama_f: **0.26** (0.00), n=5
- section_boundary_hit: **0.83** (0.00), n=3
- tala_top1: **0.00** (0.00), n=5
- tonic_cents_err: **600.00** (600.00), n=5

Timed out / skipped: 0. Not yet run: 15 (continue later).