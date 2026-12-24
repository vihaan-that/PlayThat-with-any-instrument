# Give drone songs their chords back

**A song with a drone should have chords. Removing them was a mistake.** A drone is a note, usually Sa and often Pa, that never stops sounding. It tells you where home is, but it does not stop chords from moving above it. On this app's own songs, **five of the nine on the "no chords" list have chords that move**, according to the chord model (a program that learned chords from labelled songs). The drone barely confuses that model, and filtering the drone out made results worse. The code now keeps chords for drone songs. The first full run of the app, on a minute of Nagumomu, showed one more fault, now fixed: it said "no chord" for most of that minute although the drone was sounding. One decision is yours: when only a drone sounds, should the app suggest chords that fit the tune?

Below, **measured here** means your songs and this code, **published** means a study measured it, and **custom or opinion** means teaching practice, theory or judgement.

## What the app owes you for every song

The app is for learning to sing and to transcribe. Please check this list, because the rest depends on it. Every song should give you:

- the beat and the song's parts
- the sung line and home (Sa)
- the bass, if someone plays one
- chords to sing over, drone or not

For the chords, the app should also say which of three things you are seeing:

| Label | Meaning |
|---|---|
| Chords heard | The instruments change chord |
| Home chord only | The music stays on one chord or a bare drone |
| Suggested | Nobody plays these; they fit the tune |

Music theory supports this: a 2025 article says you can hear the held note as separate from the chords or as part of them ([Source](https://www.mtosmt.org/issues/mto.25.31.4/mto.25.31.4.hudson_wang.php)). In one published test case, "With or Without You" holds one note throughout, yet human charts still give it four moving chords ([Source](https://archives.ismir.net/ismir2015/paper/000294.pdf)). That is one song, and its held note is high, unlike a tanpura's.

There is a fair objection, from custom and opinion. Carnatic concerts normally use a drone without chords, and one scholar argues that heavily ornamented ragas resist harmony altogether ([Source](https://journal.iftawm.org/previous/2023-volume-11-no-1/morris/)). That is a reason to label chords honestly, not to hide them from a learner.

## What went wrong, and why

The task file said never to name Western chords on drone songs, and listed nine. You had already asked for the Telugu songs both ways, as drone and as chords. The assistant building the app followed the file without checking it against your goal. These mistakes were the assistant's, not yours:

- **Chords were switched off** in two places whenever a drone was detected, and the Indian lesson had no harmony page.
- **Three automated tests locked this in**, so the tests passed while the app was wrong.
- **Fixes went into a demo page** but were reported as fixed in the app.
- **You were given a wrong number.** You were told a drone cuts chord accuracy from 87% to 30%, and that a fix brings it back to 76%. That was measured with the main chord model switched off. It does not describe your app. One research note still leaned on it; this report does not.
- **Rules were tuned on one or a few songs**, where the labelled clips could not show a gain.
- **Checks ran beside a heavy job** after you asked not to overload the Mac.
- **The first repair went too far.** It also gave drone songs a bass line. Only Sanson Ki Mala changed, and its "bass" was the tabla, so that part was undone.

Here is the corrected test. A real drone was mixed into eight clips with known chords. The table shows how often major and minor chords were named correctly.

| Drone loudness against the band | Chord model alone | App without the home-note rule | App with the rule | Rule, plus drone subtracted |
|---|---|---|---|---|
| None | 88.9% | 91.8% | 91.8% | 88.5% |
| 0.7 times | 88.9% | 91.8% | 92.3% | 89.8% |
| 1.5 times | 87.4% | 89.5% | 90.7% | 90.3% |

The home-note rule says a bass that never moves marks home but does not name the chord. It helps by 1.2 points at most, which eight clips cannot prove.

## Which of your drone songs have moving chords

These are the chord model's answers on about 60 seconds of each song, measured here.

| Result | Songs |
|---|---|
| Chords move | Sanson Ki Mala, Challa, Na De Dil Pardesi Nu, Tumhe Dillagi, Vasudeva, Nee Choopule |
| Borderline | Krishna Nee, Nera Nammiti |
| Almost always one chord | Raghuvamsa Sudha, Nagumomu, Pavamana, Rocky Road To Dublin, Raag Chandrakauns |
| Mostly or entirely "no chord" | Endaro, Jugni |

A moving label does not prove that someone plays chords. In Vasudeva the model may be following the voice and violin. There is no answer key for these songs.

Sanson has some outside support. The model hears Cm, Eb, Ab and Bb, and an unrated online chart uses the same four shapes three semitones lower, plus two others ([Source](https://www.guitartabsexplorer.com/nusrat-fateh-ali-khan/sanson-ki-mala-crd)). Our own test file lists its home as F#, which is in none of those chords. That label is probably the tabla again, but it needs checking by ear.

## The soundstage helps some songs, not the Carnatic ones

The soundstage is where sounds sit between left and right. All the app's own analysis first mixes both sides into one channel (mono). Only the tool that separates the instruments hears stereo. Mixing down can weaken sounds at the sides. Loss is in dB, a loudness unit where −3 dB means half the energy is gone.

| Song (90 seconds each) | Width | Loss per note: typical / worst | Chords from mono match left / right |
|---|---|---|---|
| Iron Man | Very wide | −1.5 / −3.2 dB | 90% / 75% |
| B.Y.O.B. | Wide | −0.9 / −2.2 dB | 83% / 85% |
| Sanson Ki Mala | Wide | −0.7 / −1.6 dB | 77% / 82% |
| The Fruits | Wide | −0.6 / −1.3 dB | 91% / 87% |
| La Llorona | Wide | −0.5 / −0.9 dB | 95% / 94% |
| Lonely Day | Wide | −0.3 / −1.0 dB | 95% / 98% |

Rocky Road is also wide, and Reincarnated is nearly centred; neither has loss figures. **Nee Choopule, Raghuvamsa Sudha, Nagumomu, Fly Me To The Moon and a Malkauns recording are effectively mono**, so stereo methods cannot help those copies.

The chord comparison used 60 seconds per song. **Stereo could matter for about three songs: Iron Man, B.Y.O.B. and Sanson.** We cannot say whether left, right or mono is correct, because every clip we have with known chords is mono.

Positions also vary. The B.Y.O.B. guitar is stronger at the sides than in the centre, and part of La Llorona's backing sits hard left. Published mixes usually centre the lead voice, in a study of only eight songs ([Source](https://archives.ismir.net/ismir2014/paper/000293.pdf)). That holds for La Llorona, Lonely Day, Reincarnated and Rocky Road, but not for Sanson.

## Which signal-processing ideas are worth it

Signal processing means doing arithmetic on the sound itself.

| Idea | Verdict | Evidence |
|---|---|---|
| Let the drone mark home, not name chords | Keep; already in | Weak here: up to 1.2 points on 8 clips. Published: letting the bass correct chords gave almost no gain and hurt songs with sustained bass ([Source](https://www.arxiv.org/pdf/2509.18700)) |
| Let the sung notes choose major or minor | Keep; already in | Measured on three songs, explained below |
| Let repeated sections vote on the chord | Keep; already in | Moderate: about 2.5 points on 125 songs, with older methods ([Source](https://zenodo.org/records/1414844/files/MauchND09.pdf)) |
| Ignore faint leftovers in the separated voice | Do it | Moderate: in one thesis, false notes rose from 23% to 54% on separated voices. It used an older tool and some figures conflict, so trust the direction only ([Source](https://zenodo.org/record/5554724/files/2021-Logan-Stillings.pdf)) |
| Split the sung line into steady notes, slides and swings | Do more | Moderate: scored 0.83 out of 1 for steady notes and 0.72 for long slides, on 12 clean recordings ([Source](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/musictranscription.pdf)) |
| Test whether beats divide in three | Fix it | Measured here: Rocky Road is in 9/8, but the app says 4/4 |
| Use left and right separately | Small test only | No published chord test found. Extra stereo views after separation added 0.6 points in an instrument-naming study ([Source](https://ismir2012.ismir.net/event/papers/559_ISMIR_2012.pdf)) |
| Subtract the drone | No | Measured here: worse at every level |
| Cut out the drone's frequencies | No | Judgement: this also cuts the singer's own Sa and Pa |

The major-or-minor fix came from Nagumomu, which the app called F# major. The third is the note that makes a chord major or minor, and the instruments there hold only F# and C#, so the model guessed. We suspected the drone's overtones (the higher tones inside every note), but measurement did not support that. The singer decides it: 13.6% of held time is on the minor third and 3.1% on the major, so it is F# minor. Raghuvamsa Sudha is the reverse, at 3.5% and 12.3%. When neither is clear, as in Rocky Road, the new rule leaves the third out.

## What is fixed, and what is not

| Fixed in the code, not yet committed | Still open |
|---|---|
| Drone songs keep their chords | In the full app run on a minute of Sanson, Cm, Eb, Ab and Bb came back with stray D, Gb and Gbm chords. Leaving the tabla out of the chord step did not remove them |
| Over the whole song, Nagumomu now comes out as F# minor, with chords for 99% of it | In that run the app put Sanson's Sa on G, while the whole-song page puts it on C |
| Tabla and near-silent bass no longer invent chords such as Eb/F or F#/A# | The 14-clip real-audio test with the new code |
| The tune picks major, minor or neither for one-chord songs | Rocky Road's 9/8; song parts still use the older method |
| The Indian lesson has a harmony page, with its own text for one-chord songs | The app still named Nagumomu's key F# major in that run; in that minute neither third is really sung |
| In one-chord songs, home carries on where the model says "no chord" but the drone still sounds | The three labels (heard, home only, suggested) are not shown yet |
| 191 Python and 119 JavaScript unit tests pass | The voice clean-up exists in newer code that the app does not use yet |

The app also still assumes that a drone song has no bass player. That was right for Sanson, but it would hide a real bass. Suggested chords and stereo are not built.

## The plan, and your one decision

1. Settle Sanson's home note and its stray chords, run the full app on Rocky Road, then repeat the 14-clip test. You check the results by ear, including Sanson's home note.
2. Show the three labels above next to the chords, and take the key of a drone song from Sa.
3. Improve the sung line: ignore leftovers, and separate steady notes from slides.
4. Fix 9/8, and move the better song-parts method into the app.
5. Add suggested chords, if you say yes.
6. Test stereo last, on a stereo clip with chords checked by hand. Drop it if nothing improves.

**Your decision: when only a drone sounds, should the app show suggested chords, clearly marked?** I recommend yes, starting with the home chord and offering more as an option. If you say no, those songs show the home chord only.

Suggestions are partly taste. On five songs here, simple note-counting matched the original chord 25% of the time with one chord per bar, and 30% with two. Always holding the home chord scored 20%. In a published comparison the best method matched only 38%, yet listeners rated it about as highly as human choices overall ([Source](https://arxiv.org/pdf/2001.02360)).

Ragas also need care. For Raghuvamsa Sudha, note-counting offers F#, B and Abm. Specialist guidance for its raga accepts the equivalent of Abm but calls the equivalent of B unsuitable ([Source](https://en.wikipedia.org/wiki/Melharmony)).

**Limits.** The drone test used eight clips, one drone and mostly synthetic music. Song results cover 60 to 90 seconds each. We found no published chord accuracy for Indian or drone music. Even experts agree on only about 73% of major and minor labels ([Source](https://pure.uva.nl/ws/files/62264010/Annotator_subjectivity_in_harmony_annotations_of_popular_music.pdf)), so your ear remains the final check.
