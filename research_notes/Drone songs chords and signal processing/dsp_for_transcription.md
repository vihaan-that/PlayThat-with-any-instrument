# DSP techniques that help music transcription when neural models are already in use (drone songs, chords, sung melody)

Researched 2026-12-24. How to read these notes:

- **"Measured"** = a number from a paper. **"Local test"** = the figures given in the assignment (template chord step: 87% clean, 30% with a drone, 76% when the constant bass stops voting; CQT shrinking +3 loud, −2 quiet). **"Inference"** = my reasoning, not a published result.
- **"(excerpt only)"** = I saw the abstract or a search excerpt, not the full paper.
- Scores from different papers use different songs and must not be compared with each other. Example: the same BTC design scores 71.8, 65.7 and 66.3 on "sevenths" in three papers cited below.

## Which techniques should be tried first, and how can each be proved or disproved?

### Takeaway
No published method was found that removes a tanpura or other drone and then measures chord accuracy. The best-supported approach is to let the drone stay in the audio and stop it from *deciding* the chord, then to combine evidence from repeated sections. For missed sevenths, the strongest measured gain comes from better BTC weights, not from DSP.

### Cited Findings

**Ranking (benefit for this tool ÷ cost). "Benefit" is an inference; the evidence column is measured.**

| Rank | Technique | Best measured evidence | Expected benefit here | Cost | Main damage |
|---|---|---|---|---|---|
| 0 (not DSP) | Swap BTC weights for the "BTC (CL)" checkpoint | Sevenths 65.9→69.4, tetrads 63.4→67.0 against the same model trained normally ([paper](https://arxiv.org/html/2602.19778)); MIT weights in the [repo](https://github.com/ptnghia-j/ChordMini) | High for sevenths, unknown for drones | Low (new weight file, no new package) | Unknown on Indian or metal songs |
| 1 | Pedal-aware chord decision: detect the constant pitch, remove its root vote, explain it as a separate layer | Local test 30→76%; letting a sustained bass override chords made results worse in a 2025 system ([Chang et al.](https://www.arxiv.org/pdf/2509.18700)); explaining away bass overtones gave +9 to +12 points on chords with a foreign bass ([Mauch & Dixon 2010](https://zenodo.org/records/1416598/files/MauchD10.pdf)) | High on drone songs | Low | Can hide a true tonic pedal chord |
| 2 | Average chord evidence over repeated sections (on model probabilities) | +2.3 to +2.5 points, better on 74% of songs ([Mauch 2009](https://zenodo.org/records/1414844/files/MauchND09.pdf)); +1.8 to +2.8 after Viterbi ([Cho & Bello 2011](https://archives.ismir.net/ismir2011/paper/000032.pdf)). Both pre-date neural models | High for consistency, small for accuracy | Low to medium | Erases real variations |
| 3 | Pitch curve → steady notes + glides + oscillations, instead of rounding every frame | F1 steady 0.83, meend 0.72, andolan 0.65 on studio alap ([Miryala et al. 2013](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/musictranscription.pdf)) | High for singers | Medium | Real gamaka can be over-simplified |
| 4 | Loudness gate for leakage, plus voting across stem mixes | Best-of-three mixes: MIREX +0.8 to +1.2, sevenths +0.7 to +6.7 ([Chang et al.](https://www.arxiv.org/pdf/2509.18700)); separated vocals raised CREPE false voicing 23%→54% ([Logan-Stillings](https://zenodo.org/record/5554724/files/2021-Logan-Stillings.pdf)) | Medium; fixes "chords from leakage" | Low (2–3× BTC run time) | Can silence soft real chords |
| 5 | Local whitening + NNLS + log compression for the *template and bass* steps only | Whitening +4 to +5 points over simple background subtraction; NNLS +1.0 to +2.0 more ([Mauch & Dixon 2010](https://zenodo.org/records/1416598/files/MauchD10.pdf)) | Medium for the template step, none expected inside BTC | Low to medium | Major sevenths slightly worse |
| 6 | Three-way versus two-way beat division test for 6/8, 9/8 | No usable accuracy figure found | Medium for jigs, slip jigs | Low | False "compound" on swing or shuffle |
| 7 | Rhythm-density similarity matrix for sections of drone music | 89 of 90 boundaries, 10 false alarms, 6 concerts, ±12.5 s ([Vinutha et al. 2016](https://archives.ismir.net/ismir2016/paper/000151.pdf)) | Medium for long Indian pieces | Low | Coarse timing |
| 8 | Spectral subtraction / percentile background on the CQT | Local test only: +3 loud, −2 quiet | Low | Already built | Removes the sung or played tonic |
| 9 | Notch or comb filter | One unvalidated use | Very low | Low | Deletes Sa/Pa and their overtones for every source |
| 10 | Long-window harmonic/percussive split, REPET, robust PCA | About 4 dB voice gain, but fails on flat, held singing ([Tachibana 2014](https://tachi-hi.github.io/research/pdf/tachibanaTASLP201401.pdf)) | Low; Demucs already covers this | Medium | Steady sung notes go to the "drone" side |
| 11 | Wavelet or synchrosqueezed denoising | None found | None shown | High | Unknown |

**Top 5: how to build each one, and the test that would settle it**

*All number thresholds in this block are starting guesses unless a source is given.*

**1. Pedal-aware chord decision**
- Build:
  1. Find Sa and the drone from the *untouched* mix first. Use pitch-salience peaks counted without loudness weighting, which is what the CompMusic method does because the drone is usually quieter than the voice ([Salamon et al. 2012](https://archives.ismir.net/ismir2012/paper/000499.pdf)).
  2. In 30 s windows, mark a pitch class as a pedal if it is among the strongest peaks on more than about 80% of beats.
  3. Remove that pitch class from the bass/root vote.
  4. For each candidate chord, fit the beat's chroma as *a × chord template + g × drone profile* with both weights ≥ 0 (SciPy's non-negative least squares, two columns) and score the leftover error. Take the drone profile, with its overtones, from drone-only moments or the song's low percentile.
  5. Keep *g* close to the song's typical level. Extra tonic energy above that level then still counts as a sung or played tonic.
  6. Display as "Gm over a C drone", not as "C".
- Test: clips with known chords, plus a synthetic drone at −12, −6, 0 and +6 dB. Use three drones: tonic only, tonic + fifth, and a note outside the key. Use two sounds: a pure bass note and a tanpura-like buzzing pluck. Compare baseline, no bass vote, no bass vote + drone column, CQT shrinking, and shrinking + no bass vote. Score chords that contain the drone note separately from chords that do not. **Run BTC itself through the same clips**, because the local test only measured the template step.
- Keep it if: at least +3 points over "no bass vote" at 0 dB and above, no more than 1 point lost with no drone, and recall of the true tonic chord does not fall.

**2. Repetition averaging on chord probabilities**
- Build: average BTC's log-probabilities per beat. Build a beat-by-beat correlation matrix and smooth it along the diagonals with a 5-beat median filter. Accept repeats 12–128 beats long, in multiples of 4 beats, where 90% of the diagonal is above 0.6. These settings are from [Mauch 2009](https://zenodo.org/records/1414844/files/MauchND09.pdf). Combine instances with a median or trimmed mean, then smooth with Viterbi. Subtract the song's average chroma before building the matrix, otherwise a drone makes every beat look alike (inference).
- Test: songs with known chords and at least two repeats. Compare none, mean and median. Measure accuracy, the share of beats where repeats agree, and how many *real* variations were wiped out.
- Keep it if: agreement rises and accuracy does not fall. A gain on top of BTC is unproven, so treat "no loss" as success.

**3. Steady-note and ornament split for sung melody**
- Build: convert pitch to cents from Sa. Fold back short jumps of about 1200 cents that return within ~150 ms. Fit straight lines between turning points. Call a piece *steady* if it stays within about ±35 cents for ≥100–150 ms, a *glide* if it moves one way between two steady notes, and an *oscillation* if turning points alternate. Fast, narrow oscillation (vibrato) becomes one note at its centre. Keep two layers: the real curve and a simplified note line with an ornament mark.
- Test: (a) synthetic singing from known notes with added vibrato, slides and slow oscillation; (b) a few real phrases marked by hand. Compare with plain nearest-semitone rounding. Count spurious notes, and score note onset, pitch and offset.
- Keep it if: spurious notes fall sharply and note F-score rises. Published reference points: 0.75 for held-note boundaries at 100 ms ([Gulati et al. 2014](https://www.iiia.csic.es/media/filer_public/f0/dc/f0dcc86a-55be-4cfb-8dd9-02aac68f6f13/5238.pdf)), 0.83 for steady frames ([Miryala et al. 2013](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/musictranscription.pdf)).

**4. Leakage gate and stem-mix voting**
- Build: per beat, compare harmonic-stem loudness with the full mix and with the vocal stem. Below a floor, output "no chord / unsure". An absolute floor of −57 dB RMS was used for "no chord" by [Cho & Bello 2011](https://archives.ismir.net/ismir2011/paper/000032.pdf); the relative floor must be tuned. Run BTC on the full mix, the mix without drums, and the mix without drums and vocals, and average the log-probabilities. On flagged drone songs only, add a mix with the bass stem turned down. Apply the same loudness gate to the sung-pitch tracker.
- Test: join known-chord clips with vocal-only and silent passages, run through Demucs so the leakage is real. Measure false chords per minute there, and accuracy everywhere else.
- Keep it if: false chords drop by more than half and accuracy on real chords drops by less than 0.5 points.

**5. Whitening + NNLS front end (template and bass steps only)**
- Build: spectrogram with 3 bins per semitone after tuning correction. Subtract an octave-wide running average across frequency, drop negatives, divide by the running standard deviation. Explain each frame with 84 note profiles whose overtones fall off as s^(k−1), s from 0.9 (low notes) to 0.6 (high notes). Then fold into separate bass and treble chroma, median per beat. Recipe from [Mauch & Dixon 2010](https://zenodo.org/records/1416598/files/MauchD10.pdf).
- Test: 2×2×2 on the same clips (whitening on/off, NNLS on/off, drone on/off), scoring triads, sevenths and inversions separately.
- Keep it if: template accuracy rises by ≥2 points without a drone and ≥5 with one. Do not feed it to BTC, which was trained on log-scaled, normalised CQT ([BTC paper](https://ar5iv.labs.arxiv.org/html/1907.02698)).

### Inferences
- The published result closest to the drone problem is chord inversions. Both are "chord plus a bass note that is not the root". In 2010 the same major chord scored about 40 points lower when inverted, and the authors blamed the bass note's overtones ([Mauch & Dixon 2010](https://zenodo.org/records/1416598/files/MauchD10.pdf)). This supports modelling the drone as an extra note over erasing it.
- CQT shrinking probably adds little because the error is made at the decision step (the bass picks the root), not in the spectrum. The jump from 30% to 76% by changing only the vote fits this.
- The first experiment should be to find out how much BTC itself collapses with a drone. If it holds up better than the template step, technique 1 is needed only where the template step overrides BTC.

### Gaps
- No paper was found that tests chord recognition with a controlled drone, so every drone gain above except the local test is an inference.
- Read directly in the paper text: [Mauch 2009](https://zenodo.org/records/1414844/files/MauchND09.pdf), [Cho & Bello 2011](https://archives.ismir.net/ismir2011/paper/000032.pdf), [Mauch & Dixon 2010](https://zenodo.org/records/1416598/files/MauchD10.pdf), [Chang 2025](https://www.arxiv.org/pdf/2509.18700), [Mitoma & Furuya 2025](http://www.apsipa.org/proceedings/2025/papers/APSIPA2025_P307.pdf), [Salamon 2012](https://archives.ismir.net/ismir2012/paper/000499.pdf), [Prabhu 2025](https://arxiv.org/pdf/2509.11241), [Morais 2024](https://www.arxiv.org/pdf/2502.12972), [Tachibana 2014](https://tachi-hi.github.io/research/pdf/tachibanaTASLP201401.pdf), [Miryala 2013](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/musictranscription.pdf), [Gulati 2014 (nyas)](https://www.iiia.csic.es/media/filer_public/f0/dc/f0dcc86a-55be-4cfb-8dd9-02aac68f6f13/5238.pdf), [Vinutha 2016](https://archives.ismir.net/ismir2016/paper/000151.pdf), [Babacan](https://arxiv.org/pdf/1912.12609), [Logan-Stillings 2021](https://zenodo.org/record/5554724/files/2021-Logan-Stillings.pdf). Numbers from other sources were extracted from web pages by a reading tool, or seen only as excerpts where marked.
- Could not be opened: Mauch's thesis, Cho & Bello's 2014 journal comparison, the TISMIR Carnatic pitch and dhrupad papers, the Irish metre paper, the City University paper, and Parra's reverb thesis.
- The 2026 chord papers are preprints using the authors' own test splits. Re-test their weights on the project's known-chord clips before switching.

## Removing or discounting a steady drone: what is known to work, and what does it damage?

### Takeaway
Published Indian-music work treats the drone as useful evidence for finding Sa, not as noise to remove. I found no evaluated tanpura-removal method; the general-purpose tools that could do it also remove steady sung notes, including a genuine Sa.

### Cited Findings

**Drone-aware work that exists**
- Tonic finding counts the top five salience peaks per frame between 110 and 370 Hz, unweighted by loudness, then a small decision tree picks Sa from the intervals. Accuracy 93% on 364 three-minute excerpts: Hindustani 98%, Carnatic 90%. Carnatic errors came partly from quiet tanpuras. Typical mistakes were choosing Pa or Ma — [Salamon, Gulati & Serra, ISMIR 2012](https://archives.ismir.net/ismir2012/paper/000499.pdf)
- A later comparison on six datasets found multi-pitch + machine learning best in most cases, about 90% on average (excerpt only) — [Gulati et al., JNMR 2014](https://repositori.upf.edu/items/573ae738-e42e-441a-9323-cd37b1de0d83)
- Pitch-histogram methods reported 90–100% for Carnatic, and 85% for Hindustani when the raga's two main notes are known (excerpt only) — [Bellur et al. 2012](https://repositori.upf.edu/items/16f2e245-f7fa-4128-a083-bad394d56e63)
- Tanpura-only frames can be found by the irregularity (entropy) of the pitch tracker's output: F1 about 0.96 on 12 studio alap recordings. The authors skipped source separation because the voice masks the tanpura — [Miryala et al., ISMIR 2013](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/musictranscription.pdf)
- A Carnatic separation study keeps tanpura inside a "violin + tanpura" stem; it does not isolate the drone (excerpt only) — [SCNet fine-tuning paper, 2025](https://zenodo.org/records/17304796)
- A title-and-abstract search for tanpura/tambura/drone + separation/removal/suppression + music + audio returned six works. Only one was relevant, a Carnatic *vocal* separation thesis — [OpenAlex query](https://api.openalex.org/?oql=get%20works%20with%20(audio%20AND%20(cancellation%20OR%20removal%20OR%20separation%20OR%20suppression)%20AND%20(drone%20OR%20tambura%20OR%20tanpura)%20AND%20(melody%20OR%20music%20OR%20singing%20OR%20vocal))%20in%20the%20title%20or%20abstract), [thesis](https://zenodo.org/records/8380379/files/Adithi-Shankar-Master-Thesis-2023.pdf)

**A sustained bass also breaks modern neural pipelines**
- A 2025 system let bass-stem evidence correct a neural chord model. Correction changed little or lowered scores: MIREX +0.04, −0.01 and −0.08 on three datasets. The authors traced the harm to songs with "sustained bass notes", where moving chords were replaced by one static chord — [Chang et al. 2025](https://www.arxiv.org/pdf/2509.18700)

**Technique by technique**

| Technique | Measured result | Tested on drones? | Damage |
|---|---|---|---|
| Notch / band-stop | Used once as pre-processing for vocal grading; success checked by looking at the spectrogram ([Agarwal 2025](https://arxiv.org/pdf/2509.00106)) | Yes, no measurement | Removes that frequency for every source |
| Running average across *frequency* (whitening) | +4.5 to +5.2 points over plain background subtraction, MIREX metric ([Mauch & Dixon 2010](https://zenodo.org/records/1416598/files/MauchD10.pdf)) | No | Does not target a drone: a steady peak still stands out |
| Median or percentile over *time* | None found in print; local test +3 / −2 | Local only | Any long-held note, including Sa |
| Two-stage harmonic/percussive split (8 ms and 512 ms windows) | About 4 dB voice gain at −5 to +5 dB mixes; helps pitch tracking most when the voice is quiet ([Tachibana et al. 2014](https://tachi-hi.github.io/research/pdf/tachibanaTASLP201401.pdf)) | Works best with "very stationary" backing | **Fails when the singer holds a flat note** |
| REPET (repeating background) | Full-song version improved on earlier repetition methods (excerpt only) ([Rafii & Pardo 2012](https://zenodo.org/records/1417631/files/RafiiP12.pdf)) | No | Repeated melody phrases can go to the background (inference) |
| Robust PCA | +1.0 to +1.4 dB over two older methods on short karaoke clips (excerpt only) ([Huang et al. 2012](https://www.mit.edu/~paris/pubs/huang-icassp2012.pdf)); harder on full tracks (excerpt only) ([Papadopoulos & Ellis 2014](https://www.ee.columbia.edu/~dpwe/pubs/PapaE14-rpca.pdf)) | No | Same risk for steady singing (inference) |
| NMF / NNLS with fixed note templates | +9 to +12 points on inversions and augmented chords ([Mauch & Dixon 2010](https://zenodo.org/records/1416598/files/MauchD10.pdf)) | No, but closest analogue | Major sevenths down by less than 3 points |
| Per-channel energy normalisation (PCEN, already in librosa) | Designed to cancel steady background and keep sudden events; its full-strength setting (α = 1) gives the best cancellation ([Lostanlen et al. 2019](https://par.nsf.gov/servlets/purl/10313542)) | No (bird calls, city noise) | A held chord is also "steady background" |
| Synchrosqueezing / wavelets | Used as features for choir transcription; no comparison figures seen (excerpt only) ([Su et al. 2016](https://archives.ismir.net/ismir2016/paper/000104.pdf)) | No | Unknown |

- Demucs vocals from Hindustani recordings leak mainly sarangi and some tabla — [GaMaDHaNi paper, 2024](https://ar5iv.labs.arxiv.org/html/2408.12658)

### Inferences
- **Order matters.** Find Sa, the raga and the tala from the untouched audio, and only then discount the drone for chords. The drone is the best clue to Sa.
- **Telling a drone Sa from a sung Sa:** the drone has near-constant loudness and pitch over minutes. A sung Sa appears in the vocal stem, starts and stops, and wobbles by a few cents. Use the vocal stem's pitch curve for the melody, never a drone-subtracted mix.
- PCEN and spectral-flux-style chroma suit *detecting when something changes* (chord boundaries under a drone). They do not suit *naming* a chord that is being held.
- Notch and comb filters are a poor fit for tanpura. It is rich in overtones ([Miryala et al. 2013](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/musictranscription.pdf)), so a comb wide enough to remove it cuts through many notes of the raga.

### Gaps
- No chord or melody accuracy was found after tanpura removal by any method, and no head-to-head of notch, REPET, RPCA, NMF and median filtering on tanpura.
- One search for bagpipe, hurdy-gurdy or ison (Byzantine drone) transcription with drone handling found nothing usable.
- Sinusoidal modelling is used inside tonic finding, but I found no test of it for drone removal.

## Chroma and chord front ends: what gains were measured, do they survive on top of Transformers, and which open models are best?

### Takeaway
Classic front-end steps gave clear gains for template and early statistical systems. On top of neural models the same ideas give 0 to 1 point, except that choosing between stem mixes and fixing the bass/root logic can matter more. For sevenths, better-trained weights beat any DSP step I found.

### Cited Findings

**Gains with classic (non-neural) chord systems**

| Step | Before → after | Source |
|---|---|---|
| Repeated-section averaging, automatic beats and sections, 125 Beatles songs | 63.4 → 65.9 (four chord types); 70.7 → 73.0 (MIREX). Manual sections gave only 66.4 / 73.7 | [Mauch et al. 2009](https://zenodo.org/records/1414844/files/MauchND09.pdf) |
| Repetition smoothing (recurrence plot), template + Viterbi, 249 songs | 72.0 → 74.8 (plain chroma); 75.4 → 77.9 (log-compressed CRP chroma) | [Cho & Bello 2011](https://archives.ismir.net/ismir2011/paper/000032.pdf) |
| Moving-average or median filter *before* Viterbi | −0.4 to +0.6, so almost nothing | [Cho & Bello 2011](https://archives.ismir.net/ismir2011/paper/000032.pdf) |
| Log compression + timbre removal (CRP) instead of plain chroma | +3.3 with Viterbi (72.0 → 75.4) | [Cho & Bello 2011](https://archives.ismir.net/ismir2011/paper/000032.pdf) |
| Whitening on top of background subtraction | 74.5 → 79.0 (MIREX); 58.1 → 61.3 (all chord types), 210 songs | [Mauch & Dixon 2010](https://zenodo.org/records/1416598/files/MauchD10.pdf) |
| NNLS note fitting on top of whitening | 79.0 → 80.0 (MIREX); 61.3 → 63.3 (all types) | [Mauch & Dixon 2010](https://zenodo.org/records/1416598/files/MauchD10.pdf) |
| Weighted, log-compressed chroma vs plain, then *learned* chroma | 69.2 → 73.0 → 78.8 (major/minor) | [Korzeniowski & Widmer 2016](https://ar5iv.labs.arxiv.org/html/1612.05065) |

- The section-averaging method can also spread an error: in one song the last, major chord was averaged into earlier minor ones. The authors suggest trying the median — [Mauch et al. 2009](https://zenodo.org/records/1414844/files/MauchND09.pdf)
- Plain chroma lets loud melody and bass notes dominate the frame; log compression reduces this — [Cho & Bello 2011](https://archives.ismir.net/ismir2011/paper/000032.pdf)

**Do they still help on top of neural models?**
- *HMM smoothing on a neural model:* accuracy unchanged at 60.0, but chord changes per song fell from 167 to 102 (true value 104). It makes the chart readable rather than more correct — [Edinburgh thesis, 2025](https://arxiv.org/html/2512.22621v1)
- *Beat-synchronous averaging:* 62.3–62.8 against 62.5 frame by frame, so no accuracy cost or gain; averaging over two beats hurt (56.4) — [Edinburgh thesis, 2025](https://arxiv.org/html/2512.22621v1)
- *CRF decoder on BTC:* no clear gain, and sevenths fell from 71.8 to 70.7 — [BTC paper, 2019](https://ar5iv.labs.arxiv.org/html/1907.02698)
- *Remixing stems before BTC:* doubling "other" gave triads +0.15, a tuned remix +0.20. **Doubling bass lowered triads by 0.46 and doubling vocals by 0.77** — [Mitoma & Furuya, APSIPA 2025](http://www.apsipa.org/proceedings/2025/papers/APSIPA2025_P307.pdf)
- *Choosing the best of three mixes* (full, no drums, no drums or vocals), with GPT-4o as the chooser. Sevenths: +1.4 on 15 idol songs, +0.7 on 192 pop songs, +6.7 on 20 chorus-only clips. No significance test is mentioned — [Chang et al. 2025](https://www.arxiv.org/pdf/2509.18700)
- *Aligning chords to Beat This! sixteenths* helped slightly on two datasets and hurt where chords change quickly — [Chang et al. 2025](https://www.arxiv.org/pdf/2509.18700)

**Why sevenths are missed**
- Most mistakes of one recent neural model were a missing seventh. Recall on some rare types was near zero. Re-weighting the training loss doubled major-seventh recall, to only 0.34 — [Edinburgh thesis, 2025](https://arxiv.org/html/2512.22621v1)
- Two open models (BTC and the 2019 large-vocabulary model) both scored below 60% on four-note chords in 15 multi-singer pop songs — [IdolSongsJp, 2025](https://arxiv.org/pdf/2507.01349)

**Open chord models (each score valid only within its own row)**

| Model | Sevenths / tetrads | Open? | Size and Mac fit |
|---|---|---|---|
| BTC, original (2019) | 71.8 / 65.5 on its own 5-fold test ([paper](https://ar5iv.labs.arxiv.org/html/1907.02698)) | [MIT](https://github.com/jayg996/BTC-ISMIR19) | 3.03M parameters ([Phan et al.](https://arxiv.org/html/2602.19778)) |
| **BTC (CL)** (2026) | **69.4 / 67.0**, against 65.9 / 63.4 for normal training and 66.3 / 63.7 for the teacher ([Phan et al.](https://arxiv.org/html/2602.19778)) | [MIT, weights in repo](https://github.com/ptnghia-j/ChordMini) | Same design and size as BTC |
| ChordNet 2E1D (2026) | 68.2 / 65.5, same test ([Phan et al.](https://arxiv.org/html/2602.19778)) | [MIT, weights in repo](https://github.com/ptnghia-j/ChordMini) | 2.2M parameters |
| **consonance-ACE** (ISMIR 2025) | 66.0 / 60.8 against BTC 65.7 / 60.0; **with inversions counted, 64.4 / 59.4 against 60.8 / 56.2** ([paper](https://arxiv.org/html/2509.01588v1)) | [MIT, one checkpoint included](https://github.com/andreamust/consonance-ACE) | Size not stated; optional Beat This! sync |
| Segment-level encoder-decoder (2026) | 78.6 / 73.2 against BTC 71.8 / 65.5 ([paper](https://arxiv.org/html/2604.24386)) | Code linked; weights unclear | Not stated |
| Large-vocabulary CNN-LSTM (2019) | 72.6 / 63.2 on 192 songs ([Chang et al.](https://www.arxiv.org/pdf/2509.18700)) | [MIT, weights included](https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition) | 301 chord types; Mac speed not stated |

### Inferences
- **consonance-ACE is the most interesting model for drones.** It outputs root, bass and chord notes separately ([paper](https://arxiv.org/html/2509.01588v1)), so a constant bass can be ignored without touching root and notes. Its largest gains over BTC are on inversions (+3.2 to +5.3), the drone-like case. It has not been tested on drones.
- Models of 2–3 million parameters are small enough that 16 GB should not be the limit. Demucs is likely to need more. No page I read confirms Apple GPU (MPS) support for any chord model, so assume CPU until tested.
- Hand-made chroma cannot be expected to beat BTC. Its useful jobs are drone detection, bass, a second opinion for confidence, and comparing repeated sections.
- Turning bass *down* on flagged drone songs is worth one experiment, because turning it up hurt BTC. Changes in that study were all under 1 point, so expect a small effect without a drone.

### Gaps
- No study was found that adds repetition averaging, whitening or NNLS to a Transformer chord model.
- No isolated chord gain was found for tuning estimation, harmonic summation or CENS, nor a separate-bass-chroma ablation (the likely source, [Mauch's thesis](https://webspace.eecs.qmul.ac.uk/s.e.dixon/phd/MatthiasMauch-PhD-Thesis.pdf), could not be opened).
- No MIREX result page after 2020 was checked.

## Sung melody for learners: how accurate are the trackers, and how can a pitch curve become notes?

### Takeaway
Pitch tracking is mostly solved on clean singing (95–98% within half a semitone) and weaker with noise, reverb and leakage. Turning ornaments into notes is not solved: even strong neural systems get only about 0.6 F-score when note endings count.

### Cited Findings

**Tracker accuracy (raw pitch accuracy, %; [FCPE paper, 2025](https://arxiv.org/html/2509.15140v1))**

| Tracker | Size | MIR-1K clean | Vocadito clean | TONAS clean | TONAS, real noise at 0 dB |
|---|---|---|---|---|---|
| FCPE (used now) | 10.6M | 96.8 | 95.8 | 96.0 | 76.8 |
| RMVPE | 90.4M | 97.8 | 95.8 | 95.6 | **86.6** |
| CREPE | 22.2M | 97.9 | 97.4 | 95.2 | 76.4 |
| PESTO | 0.13M | 98.5 | 95.5 | 91.3 | 73.3 |

- FCPE is the fastest (real-time factor 0.006 on an RTX 4090, against 0.033 for RMVPE and 0.48 for CREPE). The paper reports no reverb test, no pYIN and no octave-error score — [FCPE paper](https://arxiv.org/html/2509.15140v1)
- RMVPE works directly on the full mix: 89.3% on MIR-ST500, against 83.0% for the next best model run on Spleeter-separated vocals — [RMVPE, 2023](https://arxiv.org/html/2306.15412v1)
- PESTO trained on clean voice fell to 50% with accompaniment as loud as the voice; training with accompaniment raised that to about 83% — [PESTO, 2023](https://ar5iv.labs.arxiv.org/html/2309.02265)

**Separated vocals**
- On MedleyDB vocals separated with Open-Unmix (an older tool): CREPE 88.5%, pYIN 73.2%, Melodia 71.9%. Ignoring octave gives 89.3, 76.1 and 80.4, so octave errors are small for CREPE and large for Melodia — [Logan-Stillings thesis, 2021](https://zenodo.org/record/5554724/files/2021-Logan-Stillings.pdf)
- False voicing (pitch reported where nobody sings) rose for CREPE from 23.4% on clean vocals to 54.5% on separated vocals, blamed on artefacts and leftover noise — [Logan-Stillings thesis, 2021](https://zenodo.org/record/5554724/files/2021-Logan-Stillings.pdf)
- **Conflict:** another study found accuracy "drops considerably" on separated vocals against clean ones for CREPE, pYIN and Deep Salience (excerpt only) — [City, University of London paper](https://openaccess.city.ac.uk/id/eprint/23669/1/1570532918.pdf). The thesis above shows higher pitch accuracy on separated than on clean vocals and one octave-ignoring score below the octave-strict score, which should be impossible. Trust its voicing trend more than its exact values.

**Reverb**
- Even light reverb (0.1 s) raised gross errors for a tuned YIN from 0.9% to about 7%. All classic trackers tested gained a further 3–6 points of error from 0.1 to 0.5 s. Fine pitch shape survived better (9–13 cents worse) — [Babacan et al.](https://arxiv.org/pdf/1912.12609)
- A tracker with de-reverberation added gained about 2% in reverberant singing (excerpt only) — [Parra thesis, 2013](https://zenodo.org/records/1181812/files/Hector-Parra-Master-Thesis-2013.pdf)

**From curve to notes**
- Best neural note transcription on Chinese pop: F-score 0.80 for onset + pitch, but 0.625 when the ending must also match — [Mel-RoFormer, 2024](https://arxiv.org/html/2409.04702v1)
- Hindustani alap, line fitting between turning points: 84.7% of frames right, against 77–78% for two standard classifiers. F1: steady 0.83, meend 0.72, sparsh (short glide) 0.65, andolan 0.65. Twelve clean studio recordings, about 30 minutes — [Miryala et al., 2013](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/musictranscription.pdf)
- Held structural notes (nyas) in Hindustani alap: boundary F-score 0.749 at 100 ms, against 0.453 for generic line segmentation and 0.184 for random — [Gulati et al., 2014](https://www.iiia.csic.es/media/filer_public/f0/dc/f0dcc86a-55be-4cfb-8dd9-02aac68f6f13/5238.pdf)

**Carnatic svara and gamaka**
- A "state-based" transcription splits the curve into constant-pitch notes and turning points, then snaps each to a target pitch. It needs Sa and the raga as input and works better on clean recordings, ideally with only tambura — [CompMusic tutorial](https://mtg.github.io/IAM-tutorial-ismir22/melodic_analysis/melodic-transcription.html). It was judged by expert listening, with no note-accuracy score found (excerpt only) — [IIT Madras](https://www.iitm.ac.in/happenings/events/automatic-descriptive-transcription-carnatic-music)
- Naming a svara from its pitch curve reached F1 84.9% when the neighbouring melody was included, 78.3% without. Naming its ornamented form reached 67.7%. Data: 2,077 expert labels, two performances, one raga — [Nuttall et al., CMMR 2025](https://zenodo.org/records/17497901)
- Trackers trained on Carnatic synthetic data beat older rule-based ones on Indian recordings; numbers not visible (excerpt only) — [Plaja-Roglans et al., TISMIR 2023](https://doi.org/10.5334/tismir.137)

### Inferences
- FCPE is a fair default. For noisy, reverberant or ornamented songs, RMVPE is the better second opinion. Where the two disagree by an octave or more than half a semitone, mark the note unsure.
- The larger error on separated vocals looks like *false notes in gaps*, not wrong pitch. A loudness gate on the vocal stem is the cheapest fix.
- The same svara is sung as different curves depending on its neighbours, so nearest-semitone rounding will be wrong for gamaka-heavy songs. Show svaras as approximate and always keep the curve visible.

### Gaps
- No study was found on *simplifying* gamaka or meend for beginners, and no learner test of simplified against full transcription.
- No reverb test was found for FCPE, RMVPE, CREPE or PESTO on singing.
- No test of any tracker on Demucs htdemucs vocals over a tanpura was found.

## Rhythm: how can 6/8, 9/8 and Indian talas be detected on top of a neural beat tracker?

### Takeaway
Off-the-shelf neural trackers are unreliable for bar lines outside common Western metres. Beat This! scored only 27.6 on Carnatic downbeats before retraining. No accuracy figure specific to 6/8 or 9/8 was found.

### Cited Findings

**Carnatic talas, F-score ([Prabhu, UPF thesis 2025](https://arxiv.org/pdf/2509.11241))**

| System | Beat | Sama (cycle start) |
|---|---|---|
| Older Bayesian bar-pointer model (particle filter) | 82.5 | 57.4 |
| Beat This!, as downloaded | 71.3 | **27.6** |
| Beat This!, fine-tuned on Carnatic | **90.3** | **66.8** |
| Small convolutional model trained on Carnatic only | 84.6 | 63.9 |

- Sama score by tala for fine-tuned Beat This!: rupaka 81.6, misra chapu 72.8, khanda chapu 61.1, adi 49.3. Adi is hard because performers vary the grouping inside the cycle — [Prabhu 2025](https://arxiv.org/pdf/2509.11241)
- Beat This! has about 20M parameters, or 2M in a small version ([paper](https://arxiv.org/html/2407.21658v1)). MIT licence for code and weights, checkpoints 78 MB and 8 MB, CPU supported ([repo](https://github.com/CPJKU/beat_this)). I found no results by time signature in the paper.

**Compound and rare metres**
- In four common research datasets (1,283 tracks), only 41 tracks were outside 4/4, 3/4 and 2/4. The authors left the other metres for future work — [Morais et al. 2024](https://www.arxiv.org/pdf/2502.12972)
- Their added 2/4 and 3/4 training data improved average downbeat F-score by 8 points for the Bayesian model and not at all for the neural one. A listed error is taking the loudest beat for beat 1 — [Morais et al. 2024](https://www.arxiv.org/pdf/2502.12972)
- Comparing bar-length pieces of the audio with each other, without needing drums, was proposed for time signature in 2007 (excerpt only) — [Gainza & Coyle](https://arrow.dit.ie/argart/4)
- An Irish-music method infers metre from repetition and covers jigs (6/8), slides (12/8) and slip jigs (9/8). Its abstract claims "high accuracy"; I could not open the figures — [Beauguitte et al. 2018](https://core.ac.uk/download/301311609.pdf)
- A 2,800-track metre dataset labels only 3, 4, 5 or 7, so it does not separate 6/8 from 3/4. Four-way accuracy was 80–86% (excerpt only) — [dataset](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10700346/), [thesis](https://bip.polsl.pl/nadania_dr/jeremiah-oluwagbemi-abimbola/jeremiah-abimbola-phd_thesis)

### Inferences
- **Cheap test for compound metre.** Between each pair of beats, measure onset strength at 1/3 and 2/3 against 1/2. If thirds win clearly and steadily, the beat is divided in three. Then compare groups of 2, 3 and 4 beats by how well bars match each other: thirds + groups of 2 = 6/8, thirds + groups of 3 = 9/8.
- Also test that the tracker did not lock to the quaver or to a two-against-three pulse: repeat with the beat period × 2/3, × 1.5, × 2 and × 3, and keep the best-scoring reading. Swing and shuffle also divide in three, so report "swung 4/4 or 12/8" where they tie.
- For talas, do not use Beat This! downbeats as the sama. Offer the known cycle lengths, score each by self-similarity at that lag, let the user confirm the tala, and show the sama as unsure.

### Gaps
- No beat-tracker accuracy was found for 6/8 or 9/8. The project must measure this itself; synthetic jigs and slip jigs plus a few hand-tapped recordings would do.
- Hindustani tala figures were not retrieved.

## Song structure: what works best now, do stems help, and what about songs over a constant drone?

### Takeaway
SongFormer has the best reported boundaries, and All-In-One is the practical choice on Apple Silicon. Separated stems help. For drone music, rhythm density is a better cue than harmony.

### Cited Findings

**Boundary score within ±0.5 s (HR.5F) and section-label accuracy ([SongFormer paper, 2025](https://arxiv.org/html/2510.02797))**

| System | Harmonix songs | Chinese songs | Label accuracy (Harmonix) |
|---|---|---|---|
| SongFormer | **0.696–0.703** | **0.675–0.690** | 0.795–0.807 |
| LinkSeg | 0.630 | 0.518 | 0.780 |
| All-In-One | 0.596 | 0.563 | 0.740 |
| Gemini 2.5 Pro | 0.423 | 0.412 | 0.748 |

- These are the SongFormer authors' own tests. All-In-One's own paper reports 0.660 on Harmonix under a different split — [All-In-One, 2023](https://ar5iv.labs.arxiv.org/html/2307.16425)
- **Stems help.** The same small network improved from 0.594 to 0.619 on boundaries and 0.694 to 0.738 on section grouping with separated stems. For All-In-One, removing stems "drastically decreases" all four tasks (values only in a figure) — [All-In-One, 2023](https://ar5iv.labs.arxiv.org/html/2307.16425)
- All-In-One has only about 300K parameters, plus Demucs — [All-In-One, 2023](https://ar5iv.labs.arxiv.org/html/2307.16425)
- An Apple Silicon version took 6.0 s for one file, against 75 s for the original. One run on an M4 Max with 128 GB, reported by its author; needs macOS 14+, Python 3.10+, MIT licence — [all-in-one-mlx](https://pypi.org/project/all-in-one-mlx/)
- SongFormer runs two large audio encoders over windows of up to 420 s ([paper](https://arxiv.org/html/2510.02797)). It was timed only on an NVIDIA L40; Mac use is not mentioned ([repo](https://github.com/ASLP-lab/SongFormer)).

**Drone-based music**
- Sitar and sarod sections found from a rhythm-periodicity similarity matrix: 89 of 90 boundaries, 10 false alarms, six concerts, ±12.5 s — [Vinutha et al., ISMIR 2016](https://archives.ismir.net/ismir2016/paper/000151.pdf)
- For dhrupad alap, researchers combined rhythmic, melodic and timbral cues; a CNN was less robust when recordings differed from its training data (excerpt only) — [Rao et al., TISMIR 2020](https://doi.org/10.5334/tismir.64)

### Inferences
- A constant drone puts the same strong pitch classes in every frame, so a chroma similarity matrix looks uniform. Subtract the song's average chroma, use the non-bass stems, or switch to onset density, loudness, vocal activity and timbre.
- On a 16 GB Mac, running All-In-One on existing Demucs stems is realistic, but it was trained on Western pop section names. For alap/jor/gat or kriti sections, use rhythm-density novelty and neutral labels (A, B, C).

### Gaps
- No structure test on drone-heavy *songs* (folk, metal, ambient) was found, and none on Carnatic song sections.
- No 16 GB memory figures were found for SongFormer or All-In-One, and the licences of SongFormer's encoder weights were not checked.

## What does a learner of singing and transcription need to see or hear, according to studies?

### Takeaway
Live pitch display helps beginners when it also says right or wrong, but it can distract during singing and may not last once removed. More repetitions help people write melodies down. I found no study on contour against notes, slowed playback, or showing uncertainty.

### Cited Findings
- Twenty minutes of training with visual feedback (plus hearing the target) improved singing accuracy more than hearing oneself alone or a control task, most clearly on four-note melodies — [Berglin, Pfordresher & Demorest, Psychology of Music 2022](https://doi.org/10.1177/03057356211026730) (abstract)
- According to PubMed, in 47 beginners only the group with live visual feedback *and* right/wrong results kept the skill in a later transfer test — [Frontiers in Psychology 2021, DOI 10.3389/fpsyg.2021.684693](https://doi.org/10.3389/fpsyg.2021.684693)
- The same article's review (retrieved from PubMed) gives mixed evidence:
  - Live display without right/wrong information did not help.
  - Beginners gain more than advanced singers.
  - Accuracy often gets worse *while* the display is on.
  - A 10-week study found no significant difference from a control group.
  - Users said the display takes visual attention.
  — [DOI 10.3389/fpsyg.2021.684693](https://doi.org/10.3389/fpsyg.2021.684693)
- Six hearings gave better written melodies than three, for pitch and rhythm; melodies with more leaps were harder (17 first-year music students) — [Cornelius & Brown 2019](https://doi.org/10.1177/1321103x18821194) (abstract)
- Having to sing a melody before writing it lowered scores among 44 music students; only 18% sang every melody correctly — [Buonviri, Journal of Research in Music Education 2018](https://doi.org/10.1177/0022429418801333) (abstract)

### Inferences
- Show the curve with a clear in-tune/high/low result, give a score after each phrase, and include a "display off" pass to check that the skill remains.
- Make looping short phrases the main action. Order phrases from stepwise to leaping.
- For transcription practice, let the learner write first and sing second.

### Gaps
- No controlled study was found on slowed playback for learning by ear, on contour against note display, or on showing machine uncertainty to music learners. Treat these as design choices to test with the user.
