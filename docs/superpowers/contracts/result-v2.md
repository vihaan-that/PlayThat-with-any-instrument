# Song result contract v2 (shared by pipeline, page modules and tests)

All times are **absolute seconds in the original video**. Notes are `{t, d, p, a, h?}`: start,
duration, MIDI pitch, amplitude 0–1, hand `"r"`/`"l"`. Every fact that can be wrong carries `conf`
(0–1). Modules must read results through `SongCore.normalizeResult` / `applyOverrides` and must
tolerate any key below being absent: old saved results only have `layers`, `chords`, `beats` and
`tempo`.

```jsonc
{
  "version": 2,
  "mode": "song" | "piano" | "guitar",
  "engine": "MuScriptor-large + Demucs",
  "tempo": 100.0,
  "beats": [0.30, 0.90, ...],
  "downbeats": [0.30, 2.70, ...],
  "meter": {"beats_per_bar": 4, "compound": false, "label": "4/4", "conf": 0.9},   // int accepted for old results
  "key": "C major", "key_confidence": 0.82,
  "chords": [{"t": 0.30, "d": 2.40, "name": "C", "bass": "E"?, "conf": 0.8}],     // names: C Cm C7 Cmaj7 Cm7 Csus2 Csus4 Cdim Caug C5 C/E, N = no chord
  "sections": [{"t": 0.30, "d": 19.2, "label": "A", "vocal": "sung"|"rap"|"scream"|"none", "conf": 0.7}],
  "layers": {
    "melody":  {"label": "Vocal melody", "notes": [...]},
    "bass":    {"label": "Bass line", "notes": [...]},
    "<group>": {"label": "Violin (original part)", "instrument": "violin", "notes": [...]},  // any MuScriptor group with ≥ 8 notes
    "vocal_rhythm": {"label": "Rapped words (rhythm only)", "notes": [...]}
  },
  "stems": {"vocals": "/jobs/<id>/sep/.../vocals.wav", "bass": "...", "drums": "...", "guitar": "...", "piano": "...", "other": "..."},
  "words": [{"t": 12.1, "d": 0.4, "w": "hello", "roman"?: "..."}],
  "lines": [{"t": 12.1, "d": 3.0, "text": "hello from the other side"}],
  "style": "western"|"metal"|"hiphop"|"jazzpop"|"synthpop"|"folk"|"indian-film"|"indian-classical",
  "style_scores": {"metal": 0.1, ...},
  "tonic_hz": 261.6,
  "svaras": [{"t": 1.0, "d": 0.3, "svara": "R2", "octave": 0, "cents": 200, "gamaka": "none"|"glide"|"kampita"|"grace"}],
  "raga_suggestions": [{"name": "Mohanam", "score": 0.81}],
  "tala_candidates": [{"name": "Adi", "beats": 8, "score": 0.7}],
  "default": "arrangement",
  "overrides": { /* see SongCore.applyOverrides; never written by the pipeline */ }
}
```

Fixture for unit tests: `tests/fixtures/song_aba.json`. This is a hand-made 24-bar ABA song in C major at 100 bpm with every key above filled. Modules test against it, not against real song data.
