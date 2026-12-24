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
  "tuning_cents": -27,       // how far the recording is off concert pitch
  "chords": [{"t": 0.30, "d": 2.40, "name": "C", "bass": "E"?, "conf": 0.8, "roman": "I", "source": "heard"|"home"}],
                             // home: the one chord of a song that hardly leaves it (a drone); heard: the instruments play it. roman counts from home: bIII, V7. names: C Cm C7 Cmaj7 Cm7 Csus2 Csus4 Cdim Caug C5 C/E, N = no chord
  "suggested_chords": [{"t", "d", "name", "roman", "source": "suggested"}],   // NOT in the recording: guessed from the notes that sound and the tune, where only home was recognised. Show only when asked, always marked "suggested". A song whose chords move gets them only where one holds for 2 bars or more
  "combined_chords": [...],  // chords, with suggested_chords laid in where one chord holds for 2 bars or more (its first bar stays as recorded). `source` says which is which
  "flow": {"fps": 25, "t": 0.0, "home": 54, "pitch": [57.0, ...]},   // made up, not heard: a slow gliding voice to sing over, midi at concert pitch (add tuning_cents), never silent. Play it with home and home + 7 held
  "vocal_line": {"fps": 25, "t": 0.0, "pitch": [60.12, null, ...]},   // the singer's pitch in midi, true octave, slides kept; null = silent. Never emptied for rap or gamaka
  "phrases": [{"t": 1.0, "d": 4.3}],   // the tune between two breaths (a rest of 0.24 s, or a deep dip in a long one). Suggested chords start with them, or where the harmony jumps
  "lead_line": {"fps": 25, "t": 0.0, "pitch": [...]},   // the same for the instruments' tune where nobody sings; missing when they have none
  "sections": [{"t": 0.30, "d": 19.2, "label": "A", "vocal": "sung"|"rap"|"scream"|"none", "conf": 0.7}],
  "layers": {
    "melody":  {"label": "Vocal melody", "notes": [...]},
    "bass":    {"label": "Bass line", "notes": [...]},
    "<group>": {"label": "Violin (original part)", "instrument": "violin", "notes": [...]},  // any MuScriptor group with ≥ 8 notes
    // layers.melody.octave: octaves the sung line was moved up for the keyboard; the singer's pitch is p - 12 * octave
    "lead":    {"label": "Lead line where nobody sings", "notes": [...]},     // the instruments' tune; melody + lead = one line through the song. Both carry "deg": "1", "b3", "5"
    // layers.bass is there for every song: the bass player, or else the lowest steady voice ("drum": true = the bass stem held a tuned drum, left out)
    "vocal_rhythm": {"label": "Rapped words (rhythm only)", "notes": [...]}
  },
  "stems": {"vocals": "/jobs/<id>/sep/.../vocals.wav", "bass": "...", "drums": "...", "guitar": "...", "piano": "...", "other": "..."},
  "words": [{"t": 12.1, "d": 0.4, "w": "hello", "roman"?: "..."}],
  "lines": [{"t": 12.1, "d": 3.0, "text": "hello from the other side"}],
  "texture": "harmonic"|"riff"|"rhythm"|"drone",   // a hint: like style, it never takes a layer away
  "has_bass": true,          // a hint: the bass stem is loud enough to write the bass from
  "style": "western"|"metal"|"hiphop"|"jazzpop"|"synthpop"|"folk"|"indian-film"|"indian-classical",
  "style_scores": {"metal": 0.1, ...},
  "tonic_hz": 130.8,         // home (Sa) of every song, C3 to B3, at the recording's own tuning
  "svaras": [{"t": 1.0, "d": 0.3, "svara": "R2", "octave": 0, "cents": 200, "gamaka": "none"|"glide"|"kampita"|"grace"}],
  "raga_suggestions": [{"name": "Mohanam", "score": 0.81}],
  "tala_candidates": [{"name": "Adi", "beats": 8, "score": 0.7}],
  "default": "arrangement",
  "overrides": { /* see SongCore.applyOverrides; never written by the pipeline */ }
}
```

Fixture for unit tests: `tests/fixtures/song_aba.json`. This is a hand-made 24-bar ABA song in C major at 100 bpm with every key above filled. Modules test against it, not against real song data.
