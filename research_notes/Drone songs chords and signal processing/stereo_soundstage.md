# Stereo field ("soundstage") as evidence for automatic music transcription

Reading guide. **[M]** = measured result. **[C]** = convention, textbook rule or practitioner opinion. **[V]** = vendor or forum claim, weak. Items under "Inferences" are this researcher's reasoning, not sourced fact. Code sketches are untested outlines: no code was run for these notes.

Terms used once here: *mid* M = (L+R)/2; *side* S = (L−R)/2; *side/mid ratio* = side power divided by mid power; *stem* = one separated instrument track; *SDR* = signal-to-distortion ratio in dB, higher is better; *F1* = balance of precision and recall, higher is better.

## Which stereo techniques are worth testing, ranked by expected benefit?

### Takeaway
No published work was found that feeds left/right, mid/side or stereo chroma to a chord recogniser, a beat tracker or a sung-melody tracker and reports the accuracy change. The strongest neighbouring evidence favours (1) running the existing recogniser on several stereo "views" and combining the answers, (2) splitting two same-type instruments by pan position inside a stem, and (3) a downmix that cannot cancel. The best direct stereo-versus-mono transcription test found (piano) was a null result.

### Cited Findings
- [M] **Multi-view (L, R, M, S) helps recognition without retraining.** A predominant-instrument recogniser trained on mono was run separately on left, right, mid and side, and the labels were merged. Micro F1 rose from 0.378 to 0.451 (+7.3 points, 19.3% relative) on about 3,000 commercial stereo excerpts. Recall rose (25.8% to 36.7%) while precision fell (70.8% to 58.2%) — [Bosch et al., ISMIR 2012](https://ismir2012.ismir.net/event/papers/559_ISMIR_2012.pdf)
- [M] **On top of source separation the same trick added very little.** With tuned models trained on separated stems plus the mix, F1 was 0.497; adding the L/R/M/S views gave 0.503 (+0.6 points) — [Bosch et al., ISMIR 2012](https://ismir2012.ismir.net/event/papers/559_ISMIR_2012.pdf)
- [M] **Pan information helps most when two sources sound alike.** A neural separator told the pan angle of each source gained about 3.0 dB and 2.6 dB SDR on two simultaneous guitars (9.5 to 12.5 and 10.5 to 13.1 dB improvement over the mix), but only 0.2 dB on piano in the same mix — [SpaIn-Net, arXiv 2202.07523](https://arxiv.org/pdf/2202.07523)
- [M] **Modelling pan position cut multi-pitch errors.** On stereo mixtures made from Bach10 recordings, mean total error was 41.9% when panning was ignored and 31.1% when it was used on the same mixtures. It fell further to 28.6% with wider panning — [Hansen et al., IEEE/ACM TASLP 2019](https://vbn.aau.dk/ws/files/293132384/Estimation_of_Fundamental_Frequencies_in_Stereophonic_Music_Mixtures.pdf)
- [M] **Null or negative result for solo piano.** On the MAPS piano set, mono matrix factorisation scored F1 0.601–0.609; three stereo models scored 0.598–0.600, 0.555–0.563 and 0.478–0.539. The authors conclude the multi-channel models "do not improve transcription quality" — [Marmoret, Bertin and Cohen, arXiv 2107.11250](https://arxiv.org/pdf/2107.11250)

### Inferences

**Ranking for this tool (Demucs already in place).** "Confidence" means confidence that a real gain will show up.

| # | Technique | Helps | Expected gain | Confidence | Nearest evidence |
|---|---|---|---|---|---|
| 1 | Phase-safe downmix for the chord features | Chords on wide or phasey mixes | Zero on most songs, possibly large on a few | Medium that it never hurts much; low on average gain | Mechanism only; no accuracy study found |
| 2 | Split guitar/other stem by pan before note transcription | Two guitars or keys playing *different* parts | Largest on affected songs | Medium | SpaIn-Net, Hansen et al. |
| 3 | Run the chord model on M, L and R and average the probabilities | Chords | Small after separation | Low–medium | Bosch et al. (+7.3, but only +0.6 after separation) |
| 4 | Keep only centred, in-phase energy of the vocal stem before pitch tracking | Lead melody when doubles and harmonies are wide | Small to moderate on modern pop | Low–medium | Durrieu et al. (separation only, see below) |
| 5 | Pan histogram over time as an extra section-boundary feature | Sections | Unknown | Low | Barry et al. 2007, abstract only |
| 6 | Coherence mask to turn down ambience and reverb | Melody, chords in wet mixes | Small | Low | Mono dereverberation study, small gain for tempo only |
| 7 | Side-only signal as "karaoke" accompaniment | Chords | Likely none: it also deletes bass and kick | Low | None found |
| 8 | ADRess, DUET or ICA *instead of* Demucs | — | Expect worse | High that it is not worth it | See the separator section |

**Technique 1: phase-safe downmix.** Compute the constant-Q spectrum of each channel, then average *power*, not waveforms. Nothing can cancel. Side effect: a hard-panned part rises 3 dB relative to centred parts, so wide guitars, keys and pads gain on the centred vocal, kick and bass.

```python
C      = librosa.cqt(y_stereo, sr=sr, hop_length=hop, n_bins=n, bins_per_octave=b)  # (2, bins, frames)
C_safe = np.sqrt((np.abs(C) ** 2).mean(axis=0))          # replaces abs(cqt(mean of L and R))
C_mono = np.abs(C.mean(axis=0))                          # what is used today (the CQT is linear)
loss_db = 10*np.log10((C_mono**2).sum() / (C_safe**2).sum() + 1e-12)   # 0 dB = nothing lost
feature = np.log(C_safe + 1e-6)                          # same log step the BTC code uses
```
*Experiment:* run BTC with both features on every chord-labelled song. Plot the change in chord score against `loss_db`. **Proved** if songs with loss worse than about −1.5 dB improve and the rest stay within ±0.5 points. **Disproved** if there is no relation between loss and gain. Keep the old path when `loss_db` is near 0.

**Technique 2: split a stem by pan position.** First try the free version: transcribe the left and right channels of the Demucs guitar stem separately. Only if that leaks, use the soft mask below. The three weights add up to 1, so no energy is invented.

```python
L, R = librosa.stft(stem, n_fft=4096, hop_length=1024)   # stem shape (2, samples)
PL, PR = np.abs(L)**2, np.abs(R)**2
p = (PR - PL) / (PR + PL + 1e-12)                        # -1 = left only, 0 = centre, +1 = right only
left   = librosa.istft(np.clip(-p, 0, 1) * L, hop_length=1024)
right  = librosa.istft(np.clip( p, 0, 1) * R, hop_length=1024)
centre = librosa.istft((1 - np.abs(p)) * (L + R) / 2, hop_length=1024)
```
*Experiment:* take two solo guitar parts with known notes, pan them at ±100%, ±50% and ±20%, add bass, drums and voice, pass the mix through htdemucs_6s, and compare note F1 for (a) mono stem, (b) raw L and R channels, (c) masked streams. **Disproved** if (b) and (c) do not beat (a) by at least 2 points at ±50%. Double-tracked rhythm guitars normally play the *same* part, so no chord gain should be expected there; the benefit is for different parts.

**Technique 3: multi-view chord voting.** Run BTC on M, L and R (three passes) and average the per-frame class probabilities. Weight each view by its share of energy so that a near-silent channel cannot vote.

```python
views = {"M": y.mean(0), "L": y[0], "R": y[1]}
w = np.array([np.sqrt((v**2).mean()) for v in views.values()]); w /= w.sum()
probs = sum(wi * chord_probs(v) for wi, v in zip(w, views.values()))   # frames x classes
```
*Experiment:* same songs as technique 1, scored separately for early-stereo, modern-wide and near-mono groups. Compare against running BTC three times on small pitch- or time-shifted mono copies, to prove that any gain comes from stereo and not merely from averaging three guesses. **Disproved** if the control does equally well.

**Technique 4: centre-only vocal.** The quantity `2·Re(L·conj(R)) / (|L|²+|R|²)` equals 1 for centred in-phase sound, about 0 for one-sided sound and −1 for opposite polarity. It is the same as (mid power − side power) / (mid power + side power).

```python
c    = 2*np.real(L*np.conj(R)) / (np.abs(L)**2 + np.abs(R)**2 + 1e-12)
lead = librosa.istft(np.clip(c, 0, 1)**2 * (L + R)/2, hop_length=1024)  # L, R = STFT of the vocal stem
```
*Experiment:* on songs with audible wide harmonies, compare torchfcpe pitch accuracy and false-voicing rate against hand-checked melody for the mono vocal stem and `lead`. Include songs with an off-centre lead as a trap: the method must be switched off there. **Disproved** if raw pitch accuracy falls anywhere by more than it rises on the harmony songs.

**Technique 5: pan histogram for sections.** For each beat, build an energy-weighted histogram of `p` (5 pan bins × 3 frequency bands = 15 numbers). Append it, scaled, to the existing section features.

```python
band_of = np.digitize(freqs, [250, 2500]); pan_of = np.clip(((p + 1) * 2.5).astype(int), 0, 4)
H = np.stack([[(P * (pan_of == k))[band_of == b].sum(0) for k in range(5)] for b in range(3)])  # 3x5xframes
H = librosa.util.sync(H.reshape(15, -1), beat_frames); H /= H.sum(0, keepdims=True) + 1e-12     # P = PL + PR
```
*Experiment:* boundary F1 at ±3 s with and without the 15 extra numbers. Repeat with the histogram shuffled between songs as a control. **Disproved** if real and shuffled versions score alike.

**Technique 6: ambience mask.** Smooth the cross-spectrum over about 10 frames, take inter-channel coherence, and turn down low-coherence bins with a floor (0.05–0.2) rather than muting them.

```python
sm  = lambda X: scipy.ndimage.uniform_filter1d(X, 11, axis=-1)
X   = L*np.conj(R)
coh = np.hypot(sm(X.real), sm(X.imag)) / np.sqrt(sm(np.abs(L)**2)*sm(np.abs(R)**2) + 1e-12)
g   = np.clip((coh - 0.15) / 0.5, 0.1, 1.0)              # keep direct sound, duck ambience
```
Trap: a hard-panned part has almost nothing in the other channel except reverb, so its coherence is also low and it would be wrongly ducked. Apply the mask only to bins where |p| is small.
*Experiment:* chord score and pitch accuracy on the wettest third of songs. **Disproved** if there is no gain there.

**What probably is not worth it:** stereo processing for beats (kick and snare are centred, so the mono sum already favours them) and for bass (already centred, and Demucs already isolates it). For bass, simply use the mid of the bass stem, which costs nothing.

### Gaps
- No stereo-versus-mono experiment was found for chord recognition, beat or downbeat tracking, bass-line transcription, sung melody accuracy, or drum transcription. Several differently worded searches returned nothing. Absence from these searches is not proof that none exists.
- All gain thresholds above (−1.5 dB, 2 points, and so on) are proposed starting values, not published ones.

## Where do instruments normally sit in the stereo field, how did it change by era, and how reliable is "centre = lead vocal and bass"?

### Takeaway
Measured mixes confirm that bass, lead vocal, kick and snare are strongly central and that the rest of the drum kit is wide. The rule is a good default for pop and rock after about 1972. It fails for 1960s "instruments left, voice right" stereo, for jazz, and for modern wide vocals.

### Cited Findings
- [M] In eight songs, each mixed by eight engineers, the mean side/mid power ratio was: bass 0.009, lead vocal 0.022, kick 0.036, snare 0.036, rest of the drum kit 0.242, whole mix 0.101 — [De Man et al., ISMIR 2014, Table 2](https://archives.ismir.net/ismir2014/paper/000293.pdf). (The printed text appears to swap the names "side" and "mid"; the numbers only make sense with the usual definition.)
- [M] In the same study, the amount of panning rises with frequency from about 50 Hz to 400 Hz and is then roughly constant. Non-pop/rock songs had significantly higher left/right imbalance and side/mid ratio (p < 10⁻⁶) — [De Man et al., ISMIR 2014](https://archives.ismir.net/ismir2014/paper/000293.pdf)
- [C] The mixing literature summarised there says low-frequency sources, lead vocal and snare should be central — [De Man et al., ISMIR 2014](https://archives.ismir.net/ismir2014/paper/000293.pdf). An automatic-panning paper likewise fixes sources below a nominal 200 Hz at centre, spreads higher-frequency sources wider, and says a centred lead vocal is "most common" — [Mansbridge et al., AES 133](https://joshreiss.github.io/documents/2012/MansbridgeFinnReiss-AES133-Autonomoussystemformultitrackstereopositioning.pdf)
- [C] A survey of lead/accompaniment separation says the lead is "very often mixed in the center" while other instruments are often to the sides — [Rafii et al., arXiv 1804.08300](https://arxiv.org/pdf/1804.08300)
- [C, V] Metal practice: rhythm guitars hard left and right as separate performances; bass lows, kick, snare and lead vocal dead centre; vocal doubles about 10–15% off centre; harmonies about 40–60% or wider; pads and strings wide — [Nail The Mix](https://www.nailthemix.com/panning). Sound on Sound also calls wide-panned double-tracked rhythm guitars a "well‑established metal trope" — [Sound on Sound](https://www.soundonsound.com/node/4931609)
- **Era.** Producers in the mid-1960s used many different layouts; a standard one, the "diagonal mix", had become normal by 1972 — [Moore and Dockwray, abstract](https://openresearch.surrey.ac.uk/esploro/outputs/journalArticle/Configuring-the-sound-box-1965-1972/99514289602346)
- **Clear counter-example.** The Beatles' "I Saw Her Standing There" (1963) has drums, bass and lead guitar hard left, and vocals and rhythm guitar hard right — [Mitic and Rossholm, DAFx25](https://dafx25.dii.univpm.it/wp-content/uploads/2025/09/DAFx25_paper_26.pdf)
- [M] Panning features alone separated 1960s garage from 1990s grunge with up to 84.2% accuracy (56.4% by always guessing the larger class), and acoustic from electric jazz with up to 99.7% (51.3% by guessing) — [Tzanetakis et al., ISMIR 2007](https://archives.ismir.net/ismir2007/paper/000441.pdf)
- **Conflict.** A later paper says panning features have shown low correlation with genre and decade, so genre or date is not a reliable stand-in for panning — [Mitic and Rossholm, DAFx25](https://dafx25.dii.univpm.it/wp-content/uploads/2025/09/DAFx25_paper_26.pdf). Both can be true: two hand-picked styles can separate well while genre and decade in general do not.
- [C] Acoustic jazz tends to have pronounced, steady panning of solo instruments such as saxophone and trumpet — [Tzanetakis et al., ISMIR 2007](https://archives.ismir.net/ismir2007/paper/000441.pdf)
- [M] In 331 chart collaborations (2010–2019), vocal width was annotated on a five-step scale from narrow centre (W1) to spread across the stage (W5). Men's voices were more often narrow and centred, women's more often wide. More reverberant voices also tended to be wider — [CoSoD, arXiv 2307.05588](https://arxiv.org/pdf/2307.05588)
- **Reverb.** The same paper notes that the reverberated parts of a voice are generally panned across the stereo stage — [CoSoD, arXiv 2307.05588](https://arxiv.org/pdf/2307.05588)
- [V] **Indian film stereo.** Forum collectors name *Jal Bin Machhli Nritya Bin Bijli* (1971) as the first stereo Hindi film album, *Sholay* (1975) as another early one, and *Hum Kisise Kum Nahin* (1977) as stereo on side A and mono on side B. Another post gives 1967 for the first Indian (non-film) stereo recording — [HiFiVision forum](https://hifivision.com/goto/post?id=570704)
- **Carnatic.** The Sanidha studio set recorded the voice with one microphone, and violin, mridangam and ghatam with two each — [Sanidha, arXiv 2501.06959](https://arxiv.org/html/2501.06959v1). This describes one modern dataset, not commercial releases.

### Inferences
- In decibels, De Man's ratios are roughly: bass −20 dB, lead vocal −17 dB, kick and snare −14 dB, whole mix −10 dB, cymbals and toms −6 dB. A song whose *whole mix* is below about −20 dB is effectively mono.
- "Centre = lead vocal and bass" is one-directional. Lead and bass are usually centred, but kick, snare and anything mono are also centred. A centre extract is therefore "vocal + bass + kick + snare", not "vocal".
- Working reliability guess (not measured): high for post-1972 pop, rock, metal and hip-hop; low for 1960s stereo; irrelevant for mono Indian film; unknown for Carnatic live recordings.
- Decide from the audio itself, not from genre or year.

### Gaps
- No study was found that reports what percentage of commercial songs have a centred lead vocal. The claim rests on convention plus De Man's eight songs.
- No measured panning data were found for keys, strings, Indian film orchestras or Carnatic releases.
- Moore and Dockwray's full text was not read, so the exact definition of the "diagonal mix" is not given here.
- A search summary mentioned "electronically reprocessed for stereo" Indian LPs (fake stereo made from mono), but it could not be tied to a page that was opened. If true, such records would show low correlation without any real panning.

## How do the main stereo methods work, in plain terms?

### Takeaway
Nearly all of them compare the left and right channels in each small time-frequency cell and ask "how loud on each side, and how in step?" They differ mainly in how they turn that into a mask. All of them assume one instrument dominates each cell, and that is where they break in dense music.

### Cited Findings
- **Mid/side.** Mid is the same thing as the mono sum, so it holds the whole mix with a bias to the centre. Side holds everything except the exact centre. A part panned hard left appears equally in both — [Sound on Sound](https://www.soundonsound.com/sound-advice/q-why-would-element-mix-be-audible-both-mid-and-sides-channels)
- **Panning index (Avendano; Avendano and Jot).** Similarity ψ = 2|L·R*| / (|L|²+|R|²) is 1 for a centred source and 0 for a hard-panned one. A second comparison of the channels gives the direction, producing a map from −1 to +1 for every frequency and moment — [Tzanetakis et al., ISMIR 2007, following Avendano 2003](https://archives.ismir.net/ismir2007/paper/000441.pdf)
- **ADRess (Barry et al.).** One channel is scaled by many gain values and subtracted from the other. At the gain matching a source's pan, that source cancels. The depth of the "hole" tells how much of the source was there. Typical settings: 4096-point FFT, 1024 hop — [Barry, Lawlor and Coyle, DAFx 2004](https://mural.maynoothuniversity.ie/696/1/ELE-Bob8.pdf)
- **ADRess limits, from its authors.** It relies on level-only panning and works less well on binaural, mid-side or stereo-pair recordings. When two sources share a frequency, the hole drifts to a position where there is no source. Sources at the same pan position cannot be told apart — [Barry, Lawlor and Coyle, DAFx 2004](https://mural.maynoothuniversity.ie/696/1/ELE-Bob8.pdf)
- **DUET.** It clusters cells by the level and delay difference between channels. ADRess's authors say its restrictions make it unsuitable for music — [Barry et al., DAFx 2004](https://mural.maynoothuniversity.ie/696/1/ELE-Bob8.pdf). A DUET-derived method for music thresholds a histogram of level ratios instead — [Rafii et al., arXiv 1804.08300](https://arxiv.org/pdf/1804.08300)
- **ICA.** It finds statistically independent signals but needs at least as many channels as sources, so two channels allow only two sources — [Barry et al., DAFx 2004](https://mural.maynoothuniversity.ie/696/1/ELE-Bob8.pdf). Sofianos et al. combined it with a modified ADRess to pull out centred vocals — [Rafii et al., arXiv 1804.08300](https://arxiv.org/pdf/1804.08300)
- **Phase clustering with PCA.** The cosine and sine of the left-right phase difference are reduced to one number by PCA, then grouped with a Gaussian mixture. On reverberant speech it reached only 1.1 dB SDR — [Seetharaman et al., arXiv 1811.02130](https://arxiv.org/pdf/1811.02130)
- **Spatial covariance and multichannel factorisation.** These model each source's spectrum and its spatial signature together. They cost more computation because of matrix inversions — [Rafii et al., arXiv 1804.08300](https://arxiv.org/pdf/1804.08300)
- **PROJET.** It projects the stereo signal onto many directions, some of which cancel or enhance given sources, to avoid the artefacts of ADRess and DUET's on/off masks — [Fitzgerald, Liutkus and Badeau, project page](https://members.loria.fr/ALiutkus/projet/) (seen in search results only)
- **Direct/ambient split by coherence (Avendano and Jot).** Reverb and ambience are out of step between channels. Coherence is measured per cell with running averages (forgetting factor 0.90), and cells below a soft threshold of 0.15 are treated as ambience, with a gain floor of 0.05 to limit artefacts — [US patent 7567845](https://patents.google.com/patent/US7567845)

### Inferences
- The published direction formula (ψ_left − ψ_right, "positive = left") appears to give the opposite sign when worked through with |L| > |R|. Use `sign(|R|−|L|)` directly and test it with a signal known to be on one side.
- For this tool, the simple level balance `p` plus the in-phase measure `c` carry the same information as the panning index and the coherence test for a small fraction of the code. ADRess adds a search over gains without adding information for level-panned music.
- PCA or ICA over a whole song gives one direction for the loudest source. That is a useful check for an off-centre lead, not a separator.

### Gaps
- Avendano's 2003 paper itself was unreachable (server error); its formulas are quoted through Tzanetakis et al.
- The mapping-curve formula in the ambience patent was garbled in the retrieved text; only the parameter values are reported.

## What is the evidence that stereo improves chroma, chords, multi-pitch, melody, bass, beats or sections?

### Takeaway
There is measured support for multi-pitch estimation of *panned ensembles*, for lead-voice *separation* and for instrument recognition. There is a measured null for solo piano. For chroma, chords, bass, beats and downbeats nothing was found, and for sections only an abstract without numbers.

### Cited Findings

**Summary table**

| Task | Stereo evidence found | Data | Numbers |
|---|---|---|---|
| Multi-pitch, panned instruments | Yes, positive | Bach10, synthetic pan | Error 41.9% → 31.1% |
| Multi-pitch, solo piano | Yes, no gain | MAPS (one real piano) | F1 0.601–0.609 mono, 0.598–0.600 best stereo |
| Lead separation (not pitch accuracy) | Yes, positive | 13 synthetic mixtures | Lead SDR 5.8 → 8.2 dB |
| Instrument recognition | Yes, positive | ~3,000 commercial excerpts | F1 0.378 → 0.451 |
| Sections | Method published | Not known | None seen |
| Chroma, chords, bass, beats | None found | — | — |

- [M] **Multi-pitch, ensembles.** Bach10 results as above. Caveats: panning was applied artificially, the number of notes sounding was given to the system, and it is a pre-deep-learning method — [Hansen et al., TASLP 2019](https://vbn.aau.dk/ws/files/293132384/Estimation_of_Fundamental_Frequencies_in_Stereophonic_Music_Mixtures.pdf)
- [M] **Multi-pitch, trumpet and horn chords.** With pan positions known in advance, the gross error was 0.058 against 0.448 and 0.373 for two mono methods. On single-channel piano the same method was *worse* than the mono competitor (0.406 against 0.201) — [Hansen et al., ICASSP 2017](https://vbn.aau.dk/ws/files/410583672/ICASSP2017_mwh_170916_0803.pdf)
- [M] **Solo piano.** Stereo models did not help; the authors note that MAPS stereo comes from two room microphones, which their models do not fit — [Marmoret et al., arXiv 2107.11250](https://arxiv.org/pdf/2107.11250)
- [M] **Lead voice.** Modelling both channels jointly raised lead SDR from 5.8 to 8.2 dB and accompaniment SDR from 6.9 to 9.3 dB, compared with running the mono version on each channel. No melody pitch accuracy was reported for the comparison — [Durrieu et al., EUSIPCO 2009](https://new.eurasip.org/Proceedings/Eusipco/Eusipco2009/contents/papers/1569192178.pdf)
- **Centre extraction for melody exists in a patent.** Sony's melody-line method first extracts the centre of a stereo signal by comparing level and phase per band. The portion read contains no accuracy figures — [US patent 8618401](https://patents.google.com/patent/US8618401B2/en)
- [M] **Instrument recognition.** Bosch et al. as above. They also cite Burred: 86.7% with stereo separation against 79.8% with mono separation, on mixtures of two instruments — [Bosch et al., ISMIR 2012](https://ismir2012.ismir.net/event/papers/559_ISMIR_2012.pdf)
- [M] **Simply giving both channels to a feature extractor added nothing.** Concatenated left and right MFCCs classified "almost identical" to mono MFCCs, while explicit *panning* features did much better — [Tzanetakis et al., ISMIR 2007](https://archives.ismir.net/ismir2007/paper/000441.pdf)
- **Sections, stereo.** Barry, Gainza and Coyle (2007) segment songs from a time-by-pan-position map reduced with PCA, assuming each section type has its own energy spread across the stereo field — [TU Dublin repository, abstract](https://arrow.tudublin.ie/argcon/44/)
- [M] **Sections, multitrack.** Analysing separate tracks rather than the mix gave a "significant and quantifiable" gain in boundary accuracy — [Hargreaves, Klapuri and Sandler 2012, abstract](https://manuscript.isc.ac/Inventory/49/1558342.htm). This supports "more views help sections", not stereo as such.
- [M] **Beats, dereverberation (mono method).** On 113 live phone recordings, dereverberating before *tempo estimation* moved "correct" from 58% to 60%. Tracking beats on the dereverberated signal gave no gain. The authors call the improvement too small for strong conclusions — [Mahkonen et al., DAFx 2013](https://homepages.tuni.fi/tuomas.virtanen/papers/Mahkonen_DAFX2013.pdf)

**What the current tools discard**
- librosa's `to_mono` averages the channels — [librosa docs](https://librosa.org/doc/0.11.0/generated/librosa.to_mono.html)
- BTC's published code loads audio with `mono=True`, then takes a constant-Q transform and `log(|CQT| + 1e-6)` — [BTC source](https://raw.githubusercontent.com/jayg996/BTC-ISMIR19/master/utils/mir_eval_modules.py)
- Beat This! averages the channels (`signal.mean(1)`) — [Beat This! source](https://raw.githubusercontent.com/CPJKU/beat_this/main/beat_this/inference.py)
- torchfcpe's README example calls `librosa.to_mono` first — [FCPE README](https://raw.githubusercontent.com/CNChTu/FCPE/main/README.md)
- Essentia's MonoLoader offers `left`, `right` or `mix`, with `mix` as default — [Essentia docs](https://essentia.upf.edu/reference/std_MonoLoader.html)
- librosa keeps channels as the leading dimension, for example a stereo STFT is (channels, frequencies, frames), and most functions accept stereo unchanged — [librosa multichannel docs](https://librosa.org/doc/0.11.0/multichannel.html)

### Inferences
- The pattern across studies: stereo helps when different instruments sit at different pan positions *and* would otherwise be confused. It does not help when one instrument fills the stereo field (solo piano, a tanpura and voice recital, room microphones).
- The MFCC result warns against the lazy option of stacking L and R features. The useful information is the *difference* between channels, or separate decisions per channel.
- Because the models here are pretrained on mono, any stereo gain must come from choosing or combining mono views, not from new input channels. Technique 1 changes only one line of the BTC feature path.
- The outcome for chords is genuinely open, so a small in-house test would be new information.

### Gaps
- No chord or chroma study with stereo input was found, despite targeted searches including 2025–2026 papers.
- Barry et al.'s results could not be read (the repository refused the download). The dataset and scores are unknown.
- The FCPE and Beat This! behaviour was read from their public repositories; the versions installed locally were not checked.

## With Demucs or RoFormer in place, does classical stereo processing still add anything?

### Takeaway
As a replacement, no. As a *second step inside a stem*, there is good reason to test it: Demucs keeps the pan positions of its stems almost intact, and pan is the one cue that can split two similar guitars. Direct evidence for that exact combination was not found.

### Cited Findings
- [M] **Demucs stems keep their panning.** On standard stereo test tracks the median left/right level error was 0.08 dB and the timing error 0 µs for Demucs (htdemucs_ft). On binaural (headphone-style) material errors were larger, and bass and "other" were worst — [arXiv 2507.00155](https://arxiv.org/html/2507.00155v1)
- [M] **Two same-type guitars defeat a normal separator.** Without pan information, interference scores for the two guitars were negative (−2.3 and −3.2 dB SIR), meaning interference was stronger than the wanted guitar. With pan angles they improved by 7.1 and 7.7 dB. A model trained on exact angles still gained 2.6 and 2.4 dB SDR when test angles were off by up to 8° — [SpaIn-Net, arXiv 2202.07523](https://arxiv.org/pdf/2202.07523). Caveats: synthetic MIDI-rendered audio, level-only panning, a specially trained network, and no transcription score.
- [M] **After separation, extra stereo views added little** in instrument recognition (F1 0.497 to 0.503) — [Bosch et al., ISMIR 2012](https://ismir2012.ismir.net/event/papers/559_ISMIR_2012.pdf)
- [M] **Stereo input to a neural vocal remover did not raise quality scores.** The stereo and mono versions did not differ significantly in SI-SDR. The stereo one was more even between channels (asymmetry 1.10 against 1.81 dB) — [Borrelli et al. (Apple), arXiv 2401.12068](https://arxiv.org/pdf/2401.12068)
- [M] **Classical methods trail the ideal.** On one SiSEC 2008 song (voice and guitar), entries scored between 3.6 and 9.7 dB for the singer, against 10.1 dB for a perfect on/off mask. The entry by Cobos, whose published methods are pan-based, scored 6.4 dB — [Durrieu et al., EUSIPCO 2009, Table 2](https://new.eurasip.org/Proceedings/Eusipco/Eusipco2009/contents/papers/1569192178.pdf)
- [V] **Lead against backing vocals** is still hard for neural "karaoke" models: one table shows lead-vocal SDR of 6.3–7.9 dB and back-vocal SDR of only 1.9 dB. It says nothing about dependence on pan position — [MVSEP](https://mvsep.com/algorithms/19?lang=en). Newer models are listed with lead or overall SDR up to about 10.8 — [MVSEP news](https://mvsep.com/news)
- **Six-stem caveat.** Demucs's authors call htdemucs_6s experimental: guitar is "okay", piano has much bleeding and many artefacts — [Demucs README](https://github.com/adefossez/demucs)
- [M] **Separated stems are not neutral for rhythm.** Across four separators, drum onset timing survived well (onset F1 0.89–0.93 for modern models), but attack and dynamics were distorted in model-specific ways — [arXiv 2609.04224](https://arxiv.org/pdf/2609.04224) (single-author preprint)
- [V] Forum users report that lead/rhythm guitar splitting in commercial editors works only when the parts are panned apart — [Steinberg forum](https://forums.steinberg.net/t/how-can-you-separate-these-two-guitars/1039876) (seen in search results only)

### Inferences
- The strongest candidate is Technique 2 (pan split of the guitar or "other" stem). Demucs removes the centred vocal, bass and drums, which removes most of the overlap that makes pan methods fail. The two approaches cover each other's weakness.
- For leaked vocals in the "other" stem: the leak is probably centred, so lowering centred bins would reduce it. It would also remove any centred keyboard. Test only if vocal leakage is a proven cause of wrong chords.
- For lead against harmony vocals, the centre-only mask (Technique 4) costs almost nothing and can be tried before adding another model.

### Gaps
- No study was found that applies a pan mask to the output of Demucs, BS-RoFormer or Mel-Band RoFormer and measures separation or transcription.
- No evidence was found on whether BS-RoFormer or Mel-Band RoFormer preserve pan positions as well as Demucs does; the test above covered Demucs, Open-Unmix and Spleeter.
- Carnatic material: nothing was found on using stereo cues for separation or transcription.

## What are the failure modes, and how much is lost when L and R are summed?

### Takeaway
In the one set of measured mixes found (eight songs), the mono sum would discard about a tenth of the energy, mostly from the widest parts such as cymbals. A minority of tracks lose much more. The loss is uneven across notes, so it matters for chords even when the average looks small. Joint-stereo coding at ordinary bitrates looks like a minor risk to chroma and a larger one to fine pan or phase analysis.

### Cited Findings
- [V, M] **How common mono trouble is.** A vendor's analysis of tracks sent to its checking tool found mono-compatibility problems in 17% of mixes and 12% of masters, and phase problems in 16% and 15% — [RoEx](https://www.roexaudio.com/blog/what-roex-learned-from-7-million-tracks). The users chose to submit these tracks, no threshold is published, and they are not a random sample of commercial releases.
- [C] The most common cause it names is heavy widening of bass-heavy parts — [RoEx](https://www.roexaudio.com/blog/what-roex-learned-from-7-million-tracks)
- **Why cancellation is note-selective.** Summing strongly related but time-shifted signals produces comb filtering, which is regularly spaced notches in the spectrum. Methods that suppress the shared part or align phase before mixing have been published to prevent it — [Adami, Habets and Herre, ICASSP 2014, abstract](https://cris.fau.de/publications/212155203)
- **Double-tracked guitars.** A mixing columnist warns that wide-panned layers and microphones can collapse in mono, and advises checking and flipping polarity — [Sound on Sound](https://www.soundonsound.com/node/4931609)
- **Mono input to Demucs.** The single channel is copied to both sides — [Demucs source](https://raw.githubusercontent.com/adefossez/demucs/main/demucs/audio.py)
- **"Mono" releases may not be exactly mono.** A 1957 Miles Davis mono recording showed small non-zero panning values because a decorrelation effect had been added in mastering — [Mitic and Rossholm, DAFx25](https://dafx25.dii.univpm.it/wp-content/uploads/2025/09/DAFx25_paper_26.pdf)
- [M] **Lossy coding and chroma.** Across 400 tracks and MP3 rates of 64–320 kbps (joint stereo), codec and bitrate had "virtually no effect" on chroma — [Urbano et al., ISMIR 2014](https://archives.ismir.net/ismir2014/paper/000326.pdf). AAC was not tested.
- [M] **Lossy coding and spatial accuracy.** In AAC, both mid/side and intensity stereo generally gave worse spatial fidelity than coding the channels separately, except mid/side at 32–40 kbps. Intensity stereo was worse than mid/side up to 192 kbps — [Watcharasupat and Lerch, arXiv 2306.08053](https://arxiv.org/pdf/2306.08053)
- **What intensity stereo removes.** It keeps the level of each channel but not the phase, and is generally limited to higher frequencies, for example above 2 kHz — [Wikipedia, Joint encoding](https://en.wikipedia.org/wiki/Joint_encoding) (secondary source, from search results)
- **HE-AAC v2 "parametric stereo"** transmits a mono signal and rebuilds an approximate stereo image from 2–3 kbit/s of side data — [Wikipedia, Parametric stereo](https://en.wikipedia.org/wiki/Parametric_stereo). Fraunhofer lists it for 24–32 kbit/s, and plain AAC-LC at 128–192 kbit/s for stereo — [Fraunhofer white paper](https://www.iis.fraunhofer.DE/content/dam/iis/de/doc/ame/wp/FraunhoferIIS_White-Paper_AAC-Broadcast-CableTV.pdf) (both from search results)
- [M] **Reverberation breaks phase clustering.** Phase-based separation fell to 1.1 dB SDR on reverberant data — [Seetharaman et al., arXiv 1811.02130](https://arxiv.org/pdf/1811.02130)

### Inferences

**Arithmetic for the loss** (derivation, not from a source). Total stereo power is mid power plus side power, and the mono sum keeps only the mid. With side/mid ratio *r*, the share thrown away is r/(1+r). If the channels are equally loud with correlation ρ, the share is (1−ρ)/2.

| Case | Share of energy discarded | Level change |
|---|---|---|
| Centred source | 0% | 0 dB |
| Bass (De Man, r = 0.009) | 0.9% | −0.04 dB |
| Lead vocal (r = 0.022) | 2.2% | −0.1 dB |
| Whole mix (r = 0.101) | 9% | −0.4 dB |
| Drum kit without kick and snare (r = 0.242) | 19% | −0.9 dB |
| Hard-panned source, or two unrelated channels (ρ = 0) | 50% | −3 dB |
| Opposite polarity (ρ = −1) | 100% | silence |

- A copy delayed by *d* seconds cancels at 1/(2d), 3/(2d), 5/(2d) Hz and so on. A 10 ms widening delay kills 50, 150, 250 Hz and so on, while neighbouring notes survive. That can remove a chord tone from the chroma while the average loss still looks mild. **Measure loss per pitch, not only overall.**
- Two *different* takes of the same guitar part have no fixed phase relation, so they do not cancel systematically. They lose about 3 dB relative to centred parts and beat unevenly. Real cancellation risk comes from artificial wideners, chorus and delayed copies.
- Mono and near-mono recordings: every technique here must detect them and switch itself off. Amplifying the side signal of a mono transfer only amplifies tape noise and codec residue.
- Wide stereo reverb pulls the pan estimate toward the centre and lowers coherence, so masks should be soft and have a floor.
- Early hard-panned stereo is the case where "centre = vocal" is most wrong and where a plain L/R split is most powerful.
- Avoid phase-based features above about 2 kHz on compressed sources; level-based ones are safer. Reject pan analysis altogether on very low-bitrate HE-AAC v2.

### Gaps
- No published measurement was found of how much chroma or chord accuracy is lost through mono summing.
- No study was found on how AAC joint stereo affects pan-based separation or transcription. The codec sources above measure audio fidelity, not music-analysis accuracy.
- Which AAC type the user's files contain was not checked.

## Which cheap measurements tell us that stereo processing is worth trying on a given song?

### Takeaway
Three numbers suffice for a gate: channel correlation (is it mono?), side/mid ratio per band (is anything wide?) and per-pitch downmix loss (does the mono sum hurt the notes?). Only the mono-detection threshold is published; the others need calibrating on the user's own songs.

### Cited Findings
- **False stereo.** Essentia already provides `FalseStereoDetector`: Pearson correlation between channels per frame, default threshold 0.9995, ignoring frames below −70 dB — [Essentia docs](https://essentia.upf.edu/reference/std_FalseStereoDetector.html)
- **Pan histogram.** Essentia's `Panning` algorithm gives an energy-weighted pan histogram (512 bins) compressed to 20 coefficients — [Essentia docs](https://essentia.upf.edu/reference/std_Panning.html)
- [M] **Which pan summary is best.** Among four published features compared on seven tracks, the simple one from Tzanetakis et al. (average and variation of panning in bands 0–250, 250–2500 and above 2500 Hz) had the least bias and the best separation of tracks. Its drawbacks: it ignores left against right and reacts to decorrelation effects — [Mitic and Rossholm, DAFx25](https://dafx25.dii.univpm.it/wp-content/uploads/2025/09/DAFx25_paper_26.pdf)
- [M] **Trap with song-average histograms.** A track with rapid extreme panning looked almost mono because left and right averaged out. Variation over time must be kept — [Mitic and Rossholm, DAFx25](https://dafx25.dii.univpm.it/wp-content/uploads/2025/09/DAFx25_paper_26.pdf)
- The Tzanetakis features make it "trivial" to detect mono recordings directly converted to stereo — [Tzanetakis et al., ISMIR 2007](https://archives.ismir.net/ismir2007/paper/000441.pdf)
- [M] **Reference values** for side/mid ratio: whole mix 0.101 ± 0.049 (about −10 dB) — [De Man et al., ISMIR 2014](https://archives.ismir.net/ismir2014/paper/000293.pdf)
- [M] **Predicting success is hard.** A confidence score built from how cleanly the spatial clusters separate correlated only modestly with the true separation quality (r = 0.36, on two-speaker speech mixtures) — [Seetharaman et al., arXiv 1811.02130](https://arxiv.org/pdf/1811.02130)

### Inferences

**Proposed gate** (starting values chosen by this researcher, except the 0.9995).

| Measurement | Reading | Action |
|---|---|---|
| Correlation per frame | Above 0.9995 on nearly all non-silent frames | Mono: skip all stereo steps |
| Side/mid, whole song | Below −20 dB | Near-mono: skip |
| Per-pitch downmix loss, 60–2000 Hz | Worse than −1.5 dB overall, or −4 dB in any pitch class | Use the phase-safe downmix |
| Side/mid of the vocal stem | Above −13 dB | Try the centre-only vocal; first check that the lead really is centred |
| Pan histogram of the guitar/other stem | Two clear peaks on opposite sides, each with more than about 15% of the energy | Split by pan before transcribing |
| Low band (below 250 Hz) balance | Bass clearly on one side | Early hard-panned stereo: turn off every "centre = vocal" rule and use L and R separately |

```python
def stereo_report(y, sr):                                 # y: (2, samples)
    if y.ndim == 1: return {"mono": True}
    L, R = librosa.stft(y, n_fft=4096, hop_length=1024)
    f = librosa.fft_frequencies(sr=sr, n_fft=4096)
    M2, S2 = np.abs(L + R)**2 / 4, np.abs(L - R)**2 / 4
    out = {"corr": float(np.corrcoef(y)[0, 1])}
    for name, lo, hi in [("low", 30, 250), ("mid", 250, 2500), ("high", 2500, 16000)]:
        b = (f >= lo) & (f < hi)
        out["side_mid_db_" + name] = 10*np.log10((S2[b].sum() + 1e-12) / (M2[b].sum() + 1e-12))
    P = np.abs(L)**2 + np.abs(R)**2
    p = (np.abs(R)**2 - np.abs(L)**2) / (P + 1e-12)
    out["pan_hist"] = np.histogram(p, bins=21, range=(-1, 1), weights=P)[0] / (P.sum() + 1e-12)
    return out
```
- *Experiment for the gate:* run the report over the whole library first. That costs minutes and shows how many songs could possibly benefit. **If fewer than about one song in ten passes any gate, stop there.**
- Then test whether each number predicts the gain from its technique (rank correlation across songs). A gate that does not predict gain should be dropped.
- Score all experiments per song, paired against the current pipeline, and report near-mono, early-stereo and modern-wide groups separately. An overall average would hide a gain that exists only on a few songs.
- Cost: each spectral step is trivial beside Demucs. Multi-view chord voting triples the chord model's time but not its memory.

### Gaps
- No published thresholds were found for side/mid ratio, coherence or pan-histogram shape that predict when stereo processing helps any music-analysis task.
- No catalogue statistics were found on how many commercial tracks are near-mono.
