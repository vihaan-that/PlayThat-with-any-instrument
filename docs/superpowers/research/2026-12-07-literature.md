# Research notes for the build (2026-12-07)

Sources:
- Semantic Scholar searches (`tools/s2_search.py`, key in `.env`);
- three web-research reports summarised in the spec (Revision 2);
- the Pop2Piano / PiCoGen paper read-through (spec, Module 4).

Mark anything taken from here as "from the literature" in code comments, and check claims before relying on them.

## Piano covers and arrangement

| Paper | What to take |
|---|---|
| PiCoGen2 (ISMIR 2024, arXiv 2408.01551) | Listening test: human 4.30, PiCoGen2 3.48, Pop2Piano 2.71, note-for-note transcription 1.48. Melody-chroma accuracy does not track quality. |
| PiCoGen (ICMR 2024, arXiv 2407.20883) | Two stages, lead sheet → piano. Matches our architecture. |
| **Etude** (ICASSP 2025, arXiv 2509.16522) | Three stages, Extract → strucTUralize → DEcode. Explicit structure (sections, beat grid) improves fluency and allows control. Our Module 1 facts = their Extract + Structuralize. |
| **Learning Music Style for Piano Arrangement Through Cross-Modal Bootstrapping** (arXiv 2608.03050, 2026) | Lead sheet + a *reference audio example* → piano in that style. Same goal as our "learn a style from a reference cover". Read it for which style statistics matter. |
| Transformer-Based Unpaired Piano Accompaniment Style Transfer (APSIPA 2025) | Lead sheet as a style-free content anchor; arranger-specific style. Backs the content/style split in `arrange.js`. |
| Structure-Aware Piano Accompaniment via Style Planning and Dataset-Aligned Pattern Retrieval (arXiv 2602.15074, 2026) | Plan the style per section, then *retrieve* real accompaniment patterns from a dataset. This is our template approach. POP909 LH patterns could be the retrieval pool. |
| AccoMontage (ISMIR 2021, arXiv 2108.11213) | Phrase selection from POP909 + chord/texture style transfer. Open source (check the licence). A candidate LH-pattern source. |
| Chord–texture disentanglement (ISMIR 2020, arXiv 2008.07122) | Chord and texture as separate controls. Supports chord edits that keep the texture. |
| Compose & Embellish (ICASSP 2022, arXiv 2209.08212) | Lead sheet first, embellish second. |

## Difficulty and playability

| Paper | What to take |
|---|---|
| Neural Band-to-Piano Score Arrangement with Stepless Difficulty Control (ICASSP 2023) | A continuous difficulty knob, rather than 3 fixed levels. |
| Designing a Music Difficulty Measure for Controllable Automatic Piano Rearrangement (APSIPA 2025) | Base the arrangement's difficulty score on a measure, not on note count alone. |
| Difficulty-Controlled Simplification of Piano Scores (arXiv 2511.16228) | Simplification pairs ordered by estimated difficulty. Use for tests. |
| Difficulty-Aware Score Generation for Sight-Reading (arXiv 2509.16913) | Difficulty prediction as an auxiliary target. |
| Automatic Piano Reduction … Merged-Output HMM (Nakamura 2015) | Fingering-model playability: hand displacement and span costs. |

## Other instruments

| Paper | What to take |
|---|---|
| HMM-Based Automatic Arrangement for Guitars with Transposition (2014) | Choose a transposition (capo/key) jointly with playable fingerings. |
| A Genetic Algorithm for Playable Guitar Tablature (2005); AutoTab (2014, 2025) | Tab cost = fret distance, string changes, open strings. |
| TART (arXiv 2510.02597 / 2609.11904) | Audio → guitar tab with techniques. Future option for transcribing the user's own playing. |
| Monophonic instrument range transposition | **Nothing found.** Design our own: a key-shift search scored by range fit and native-note share. |
| Harmonica tablature | **Nothing found.** Build from the standard Richter layout. |

## Carnatic

| Paper | What to take |
|---|---|
| Svara-forms in Carnatic Music (ICASSPW 2025); Svara-forms and coarticulation … deep clustering (DLfM 2024) | A svara's form depends on context. Snapping to the nearest svara is a simplification; label gamakas rather than hide them. |
| A Rāga-Independent Encoder for Svara Representation (DLfM 2026) | Future: a learned svara classifier. |
| Comparative Analysis of TCN and Bi-LSTM for Carnatic Transcription (2026) | Confirms gamakas and talas break Western tools. |

## Practice feedback

| Paper | What to take |
|---|---|
| Effects of Visual and Auditory Feedback in Violin and Singing Pitch Matching (Frontiers 2021) | Visual pitch feedback helps learners. Supports the pitch lane. |
| Beyond output metrics: reframing AI-assisted vocal pedagogy (Frontiers 2026) | Present feedback as support ("you were 30 cents flat here"), not as a grade. |
