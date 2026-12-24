"""Unit tests for tests/datasets.py: annotation -> contract-truth mapping with mocked mirdata tracks, Zenodo zip listings
and network. No downloads, no models."""
import io
import json
import zipfile
from types import SimpleNamespace as NS

import numpy as np
import pretty_midi
import pytest

from tests import datasets as ds

pytestmark = pytest.mark.unit


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "DATA", tmp_path)
    return tmp_path


def manifest(root, name, **kw):
    (root / name).mkdir(parents=True, exist_ok=True)
    (root / name / "manifest.json").write_text(json.dumps(kw))


def notes(iv, hz):
    return NS(intervals=np.array(iv, float), pitches=np.array(hz, float))


def test_to_harte():
    assert ds.to_harte("C") == "C:maj"
    assert ds.to_harte("Am7") == "A:min7"
    assert ds.to_harte("A#min") == "A#:min"
    assert ds.to_harte("C#maj") == "C#:maj"
    assert ds.to_harte("G7/B") == "G:7"
    assert ds.to_harte("Csus4") == "C:sus4"
    assert ds.to_harte("D:min7") == "D:min7"
    assert ds.to_harte("N") == "N"


def test_babyslakh_maps_stems_to_layers(root):
    manifest(root, "babyslakh", ids=["Track00001"])
    t = root / "babyslakh/babyslakh_16k/Track00001"
    (t / "MIDI").mkdir(parents=True)
    (t / "metadata.yaml").write_text(
        "stems:\n"
        "  S00: {inst_class: Piano, is_drum: false, midi_program_name: Acoustic Grand Piano, program_num: 0}\n"
        "  S01: {inst_class: Bass, is_drum: false, midi_program_name: Electric Bass, program_num: 33}\n"
        "  S02: {inst_class: Drums, is_drum: true, midi_program_name: Drums, program_num: 128}\n")
    _midi(t / "MIDI/S00.mid", [("p", [(0, 0.5, 69), (0.5, 1, 60)])])
    _midi(t / "MIDI/S01.mid", [("b", [(0, 1, 40)])])
    _midi(t / "MIDI/S02.mid", [("d", [(0, 1, 36)])])
    (it,) = ds.items("babyslakh")
    assert it["id"] == "Track00001" and it["audio"] == t / "mix.wav" and it["style"] == "western"
    L = it["truth"]["layers"]
    assert set(L) == {"piano", "bass"}
    assert [n["p"] for n in L["piano"]["notes"]] == [69, 60]
    assert L["bass"]["notes"][0]["p"] == 28 and L["bass"]["notes"][0]["d"] == 1.0


def test_guitarset_maps_chords_beats_meter(root, monkeypatch):
    manifest(root, "guitarset", ids=["00_Jazz1-130-D_comp"])
    t = NS(audio_mic_path="/x/a_mic.wav", style="Jazz", tempo=130.0,
           beats=NS(times=np.array([0.5, 1.0, 1.5, 2.0, 2.5]), positions=np.array([1, 2, 3, 4, 1])),
           notes_all=notes([[0.5, 1.0]], [55.0]),   # midi, unlike the other sets
           leadsheet_chords=NS(intervals=np.array([[0.0, 2.0], [2.0, 4.0]]), labels=["D:min7", "G:7"]))
    monkeypatch.setattr(ds, "_mirdata", lambda n, v=None: NS(track=lambda i: t))
    (it,) = ds.items("guitarset")
    tr = it["truth"]
    assert tr["chords"] == [{"t": 0.0, "d": 2.0, "name": "D:min7"}, {"t": 2.0, "d": 2.0, "name": "G:7"}]
    assert tr["beats"] == [0.5, 1.0, 1.5, 2.0, 2.5] and tr["downbeats"] == [0.5, 2.5]
    assert tr["meter"] == {"beats_per_bar": 4, "compound": False, "label": "4/4"}
    assert tr["layers"]["guitar"]["notes"][0]["p"] == 55
    assert it["style"] == "jazzpop"


def test_vocadito_notes_and_lyrics(root):
    manifest(root, "vocadito", ids=["vocadito_3"])
    a = root / "vocadito/Annotations"
    (a / "Notes").mkdir(parents=True)
    (a / "Lyrics").mkdir()
    (a / "Notes/vocadito_3_notesA1.csv").write_text("1.0,220.0,0.5\n2.0,0,0.5\n")
    (a / "Lyrics/vocadito_3_lyrics.txt").write_text("Hello World\nagain\n")
    (it,) = ds.items("vocadito")
    assert it["audio"] == root / "vocadito/Audio/vocadito_3.wav"
    assert it["truth"]["lyrics"] == "hello world again"
    assert it["truth"]["layers"]["melody"]["notes"] == [{"t": 1.0, "d": 0.5, "p": 57, "a": 0.8}]


def _saraga_song(root, name, folder, raga, tala, keys, sections):
    d = root / name / "saraga1.5" / "concert" / folder
    d.mkdir(parents=True)
    (d / f"{folder}.ctonic.txt").write_text("196.5\n")
    (d / f"{folder}.sama-manual.txt").write_text("1.0\n6.0\n11.0\n")
    (d / f"{folder}.json").write_text(json.dumps({keys[0]: [{"name": raga}], keys[1]: [{"name": tala}]}))
    if sections:
        (d / f"{folder}.sections-manual-p.txt").write_text("0.0\t1\t5.0\tPallavi\n5.0,2,7.0,Anupallavi\n")


def test_saraga_carnatic_and_hindustani(root):
    manifest(root, "saraga_carnatic", ids=["Song A"], dirs={"Song A": "saraga1.5/concert/Song A"})
    manifest(root, "saraga_hindustani", ids=["Raag B"])   # no "dirs": found by folder name
    _saraga_song(root, "saraga_carnatic", "Song A", "Mohanam", "\u0100di", ("raaga", "taala"), True)
    _saraga_song(root, "saraga_hindustani", "Raag B", "Malkauns", "Teentaal", ("raags", "taals"), False)
    (c,) = ds.items("saraga_carnatic")
    assert c["truth"]["tonic_hz"] == 196.5 and c["truth"]["raga"] == "mohanam" and c["truth"]["tala"] == "Adi"
    assert c["truth"]["sama"] == [1.0, 6.0, 11.0] and c["truth"]["downbeats"] == [1.0, 6.0, 11.0]
    assert c["truth"]["sections"][1] == {"t": 5.0, "d": 7.0, "label": "Anupallavi"}
    assert c["style"] == "indian-classical" and c["audio"].name == "Song A.mp3.mp3"
    (h,) = ds.items("saraga_hindustani")
    assert h["truth"]["raga"] == "malkauns" and h["truth"]["tala"] == "Teentaal" and "sections" not in h["truth"]


def test_tinyaam_manifest_rebuilt_from_disk(root):
    (root / "tinyaam/audio-mixes-mp3").mkdir(parents=True)
    for i in ("0080", "0001"):
        (root / f"tinyaam/audio-mixes-mp3/{i}_mix.mp3").write_bytes(b"")
    assert ds._rebuild_manifest("tinyaam") == {"ids": ["0001", "0080"]}
    assert ds._manifest("tinyaam") == {"ids": ["0001", "0080"]}


def test_all_items_survives_a_broken_dataset(root, monkeypatch, capsys):
    monkeypatch.setattr(ds, "ALL", ["babyslakh", "vocadito"])
    monkeypatch.setitem(ds._ITEMS, "babyslakh", lambda: 1 / 0)
    manifest(root, "babyslakh", ids=["x"])
    manifest(root, "vocadito", ids=[])
    monkeypatch.setitem(ds._ITEMS, "vocadito", lambda: [{"id": "ok"}])
    assert ds.all_items() == [{"id": "ok"}]
    assert "babyslakh" in capsys.readouterr().err


def test_jamendolyrics_words(root):
    manifest(root, "jamendolyrics", ids=["A_-_B"], meta={"A_-_B": {
        "genre": "Pop", "words": [{"start": 1.0, "end": 1.4, "text": "Lay", "line_end": False}, {"start": 1.5, "end": 2.0, "text": "Awake", "line_end": True}],
        "lines": [{"start": 1.0, "end": 2.0, "text": "Lay Awake"}]}})
    (it,) = ds.items("jamendolyrics")
    assert it["truth"]["words"][0] == {"t": 1.0, "d": 0.4, "w": "Lay"}
    assert it["truth"]["lyrics"] == "lay awake" and it["style"] == "synthpop"
    assert str(it["audio"]).endswith("jamendolyrics/A_-_B.mp3")


ARFF_BEAT = "@RELATION 'b'\n@ATTRIBUTE 'a' NUMERIC\n@DATA\n0.0,1,1,'A#min'\n0.5,1,2,'A#min'\n1.0,2,1,'C#maj'\n1.5,2,2,'C#maj'\n"
ARFF_SEG = "@RELATION 's'\n@DATA\n0.0,'A',120,'A#min','[Piano]','[x]'\n2.0,'B',120,'C#maj','[Piano]','[x]'\n4.0,'end',0,'','[]','[]'\n"


def _midi(path, programs_notes):
    pm = pretty_midi.PrettyMIDI()
    for name, notes_ in programs_notes:
        ins = pretty_midi.Instrument(program=0, name=name)
        for s, e, p in notes_:
            ins.notes.append(pretty_midi.Note(velocity=80, pitch=p, start=s, end=e))
        pm.instruments.append(ins)
    path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))


def test_tinyaam(root):
    manifest(root, "tinyaam", ids=["0001"])
    (root / "tinyaam/annotations").mkdir(parents=True)
    (root / "tinyaam/annotations/0001_beatinfo.arff").write_text(ARFF_BEAT)
    (root / "tinyaam/annotations/0001_segments.arff").write_text(ARFF_SEG)
    _midi(root / "tinyaam/midis/0001_Piano.mid", [("p", [(0, 1, 60)])])
    _midi(root / "tinyaam/midis/0001_ElectricBass.mid", [("b", [(0, 1, 40)])])
    _midi(root / "tinyaam/midis/0001_Drums.mid", [("d", [(0, 1, 36)])])
    (it,) = ds.items("tinyaam")
    tr = it["truth"]
    assert tr["chords"] == [{"t": 0.0, "d": 1.0, "name": "A#:min"}, {"t": 1.0, "d": 1.0, "name": "C#:maj"}]
    assert tr["beats"] == [0.0, 0.5, 1.0, 1.5] and tr["downbeats"] == [0.0, 1.0]
    assert tr["meter"]["beats_per_bar"] == 2
    assert tr["sections"] == [{"t": 0.0, "d": 2.0, "label": "A"}, {"t": 2.0, "d": 2.0, "label": "B"}]
    assert set(tr["layers"]) == {"piano", "bass"} and tr["key"] == "A# minor"
    assert str(it["audio"]).endswith("audio-mixes-mp3/0001_mix.mp3")


def test_pop909(root):
    manifest(root, "pop909", ids=["001"])
    d = root / "pop909/001"
    _midi(d / "001.mid", [("MELODY", [(0, 1, 72)]), ("PIANO", [(0, 1, 48)])])
    (d / "chord_midi.txt").write_text("0.0\t2.0\tC:maj\n2.0\t4.0\tN\n")
    (d / "beat_midi.txt").write_text("".join(f"{0.5 * i}\t{int(i % 2 == 0)}\t{int(i % 4 == 0)}\n" for i in range(9)))
    (it,) = ds.items("pop909")
    tr = it["truth"]
    assert set(tr["layers"]) == {"melody", "piano"}
    assert tr["chords"][0] == {"t": 0.0, "d": 2.0, "name": "C:maj"}
    assert tr["downbeats"] == [0.0, 2.0, 4.0] and len(tr["beats"]) == 9
    assert tr["meter"]["beats_per_bar"] == 4


def _labels(rows):
    return "start_time,end_time,instrument,note,start_beat,end_beat,note_value\n" + "".join(
        f"{int(a * 44100)},{int(b * 44100)},{i},{n},{sb},0.25,Quarter\n" for a, b, i, n, sb in rows)


def test_musicnet_truth_three_four_and_six_eight():
    # one unit = 0.5 s; 3/4: 2 bars of 3 quarters (positions 0..5)
    rows = [(0.5 * k, 0.5 * k + 0.4, 41, 60 + k, float(k)) for k in range(6)] + [(0.0, 1.0, 43, 40, 0.0)]
    t = ds.musicnet_truth(_labels(rows), "3/4")
    assert t["meter"] == {"beats_per_bar": 3, "compound": False, "label": "3/4"}
    assert t["beats"] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5] and t["downbeats"] == [0.0, 1.5]
    assert set(t["layers"]) == {"violin", "cello"} and t["layers"]["violin"]["notes"][1]["p"] == 61
    # a pick-up: the first note is beat 3, so the first downbeat is the second note
    late = ds.musicnet_truth(_labels([(a, b, i, p, q + 2) for a, b, i, p, q in rows]), "3/4")
    assert late["beats"][0] == 0.0 and late["downbeats"] == [0.5, 2.0]
    # 6/8 counts eighths: a beat is three of them (1.5 s), a bar six
    t = ds.musicnet_truth(_labels(rows), "6/8")
    assert t["meter"] == {"beats_per_bar": 2, "compound": True, "label": "6/8"}
    assert t["beats"] == [0.0, 1.5] and t["downbeats"] == [0.0]
    assert ds.parse_ts("12/8")["beats_per_bar"] == 4 and ds.parse_ts("4/4")["beats_per_bar"] == 4


def test_musicnet_items(root):
    manifest(root, "musicnet", ids=["2106"])
    rows = [(0.5 * k, 0.5 * k + 0.4, 41, 60 + k, 1.0 + k) for k in range(6)]
    (root / "musicnet").mkdir(exist_ok=True)
    (root / "musicnet/2106.csv").write_text(_labels(rows))
    (it,) = ds.items("musicnet")
    assert it["truth"]["ensemble"] == "String Quartet" and it["truth"]["meter"]["beats_per_bar"] == 3
    assert it["style"] == "classical"


def test_maestro_pick_and_items(root):
    rows = [{"canonical_composer": c, "canonical_title": "t", "year": "2008", "duration": str(d),
             "audio_filename": f"2008/{c}{d}.wav", "midi_filename": f"2008/{c}{d}.midi", "split": "train"}
            for c, d in [("A", 20), ("A", 70), ("B", 65), ("B", 80), ("C", 90), ("D", 100), ("E", 110)]]
    pick = ds.maestro_pick(rows, 4)
    assert [(r["canonical_composer"], r["duration"]) for r in pick] == [("B", "65"), ("A", "70"), ("C", "90"), ("D", "100")]
    manifest(root, "maestro", ids=["2008/A70"])
    _midi(root / "maestro/2008/A70.midi", [("Piano", [(0, 1, 60), (1, 2, 64)])])
    (it,) = ds.items("maestro")
    assert it["mode"] == "piano" and len(it["truth"]["layers"]["piano"]["notes"]) == 2


def test_items_empty_when_not_fetched(root):
    assert ds.items("musicnet") == []


# ------------------------------------------------------------ mocked network / Zenodo listings
def _zip_bytes(files: dict[str, bytes]) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for n, d in files.items():
            z.writestr(n, d)
    return b.getvalue()


def fake_http(monkeypatch, blobs: dict[str, bytes]):
    """Serve `blobs` (url -> bytes) for _open (with Range) and _size."""
    calls = []

    def _open(url, start=None, end=None):
        calls.append((url, start, end))
        b = blobs[url]
        return io.BytesIO(b if start is None else b[start:end + 1])

    monkeypatch.setattr(ds, "_open", _open)
    monkeypatch.setattr(ds, "_size", lambda url: len(blobs[url]))
    monkeypatch.setattr(ds, "_probe", lambda url: (len(blobs[url]), url))
    monkeypatch.setattr(ds, "WHOLE_FILE_MAX", 0)  # unit tests exercise the Range path, never the disk cache
    return calls


def test_remote_zip_reads_members_by_range(monkeypatch):
    url = "https://example.org/a.zip"
    data = _zip_bytes({"a/x.txt": b"hello", "a/big.bin": bytes(300_000)})
    calls = fake_http(monkeypatch, {url: data})
    z = ds.remote_zip(url)
    assert z.read("a/x.txt") == b"hello"
    assert all(c[1] is not None for c in calls)  # ranges only, never a whole-file GET


def test_plan_tinyaam_selects_five(monkeypatch):
    url = ds.SPECS["tinyaam"]["urls"][0]
    files = {}
    for i in ["0001", "0080", "0192", "0620", "0758", "0989"]:
        files[f"audio-mixes-mp3/{i}_mix.mp3"] = b"m" * 100
        files[f"annotations/{i}_beatinfo.arff"] = b"b"
        files[f"midis/{i}_Piano.mid"] = b"p"
        files[f"audio-multitracks-mp3/{i}_Piano.mp3"] = b"x" * 1000
    fake_http(monkeypatch, {url: _zip_bytes(files)})
    p = ds.plan("tinyaam")
    assert p["manifest"]["ids"] == ["0001", "0080", "0192", "0620", "0758"]
    assert not any("multitracks" in j["src"] or "0989" in j["src"] for j in p["jobs"])


def test_plan_saraga_carnatic_picks_by_tala(monkeypatch):
    url = ds.SPECS["saraga_carnatic"]["urls"][0]
    files = {}
    def track(concert, song, tala, size):
        d = f"saraga1.5_carnatic/{concert}/{song}/{song}"
        files[d + ".mp3.mp3"] = b"a" * size
        files[d + ".multitrack-violin.mp3"] = b"v" * 500
        files[d + ".ctonic.txt"] = b"200.0"
        files[d + ".sama-manual.txt"] = b"1.0"
        files[d + ".json"] = json.dumps({"taala": [{"name": tala}]}).encode()
    track("c1", "S1", "Ādi", 900)
    track("c1", "S2", "Ādi", 400)      # smaller Adi wins
    track("c2", "S3", "Rūpaka", 500)
    track("c2", "S4", "Miśra Chāpu", 600)
    track("c3", "S5", "Khanda Chapu", 100)
    fake_http(monkeypatch, {url: _zip_bytes(files)})
    p = ds.plan("saraga_carnatic")
    assert p["manifest"]["ids"] == ["S2", "S3", "S4"]
    assert not any("multitrack" in j["src"] for j in p["jobs"])
    assert {j["dest"].rpartition("/")[2] for j in p["jobs"]} >= {"S2.mp3.mp3", "S2.json", "S4.ctonic.txt"}


def test_plan_saraga_missing_tala_is_an_error(monkeypatch):
    url = ds.SPECS["saraga_carnatic"]["urls"][0]
    d = "saraga1.5_carnatic/c/S/S"
    fake_http(monkeypatch, {url: _zip_bytes({d + ".mp3.mp3": b"a", d + ".json": b'{"taala":[{"name":"Adi"}]}',
                                             d + ".ctonic.txt": b"1", d + ".sama-manual.txt": b"1"})})
    with pytest.raises(ValueError, match="Rupaka"):
        ds.plan("saraga_carnatic")


def test_plan_musicnet_and_dry_run_sizes(monkeypatch):
    sizes = {u: n for u, n in [(ds._MN.format("musicnet.tar.gz"), 11_000_000_000), (ds._MN.format("musicnet_midis.tar.gz"), 2_600_000),
                               (ds._MN.format("musicnet_metadata.csv"), 43_000)]}
    monkeypatch.setattr(ds, "_size", lambda u: sizes[u])
    p = ds.plan("musicnet")
    assert p["max"] and p["bytes"] == 11_002_643_000 and p["manifest"]["ids"] == ["2106", "2167", "2298", "2303", "2416", "2628"]
    pick = p["jobs"][0]["pick"]
    assert pick("musicnet/test_data/2106.wav") == "2106.wav"
    assert pick("musicnet/train_labels/2167.csv") == "2167.csv"
    assert pick("musicnet/train_data/1727.wav") is None
    assert p["jobs"][1]["pick"]("musicnet_midis/Beethoven/2416_lvbsext3.mid") == "midi/2416.mid"


def test_meters_cover_three_four_and_six_eight():
    assert "3/4" in [v[1] for v in ds.MUSICNET_IDS.values()] and "6/8" in [v[1] for v in ds.MUSICNET_IDS.values()]
    assert len({v[0] for v in ds.MUSICNET_IDS.values()}) == 6


def test_fetch_is_idempotent_and_never_touches_network_when_done(root, monkeypatch):
    url = "https://h/x.bin"
    plans = []
    def fake_plan(name):
        plans.append(name)
        return {"jobs": [{"kind": "http", "url": url, "dest": "x.bin", "size": 3}], "manifest": {"ids": ["x"]}, "bytes": 3, "max": False}
    monkeypatch.setattr(ds, "plan", fake_plan)
    fake_http(monkeypatch, {url: b"abc"})
    ds.fetch("vocadito")
    assert (root / "vocadito/x.bin").read_bytes() == b"abc"
    monkeypatch.setattr(ds, "_open", lambda *a, **k: pytest.fail("network used on second fetch"))
    ds.fetch("vocadito")
    assert plans == ["vocadito"]


def test_tar_stream_stops_when_needed_members_are_seen(root, monkeypatch):
    import tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for n, d in [("musicnet/train_labels/2167.csv", b"L"), ("musicnet/train_data/2167.wav", b"W"), ("musicnet/train_data/1727.wav", b"X"),
                     ("musicnet/test_data/2106.wav", b"Z")]:
            ti = tarfile.TarInfo(n)
            ti.size = len(d)
            tf.addfile(ti, io.BytesIO(d))
    fake_http(monkeypatch, {"u": buf.getvalue()})
    pick = lambda m: {"musicnet/train_labels/2167.csv": "2167.csv", "musicnet/train_data/2167.wav": "2167.wav"}.get(m)
    ds._run_tar({"url": "u", "pick": pick, "need": {"2167.csv", "2167.wav"}}, root)
    assert (root / "2167.wav").read_bytes() == b"W" and (root / "2167.csv").read_bytes() == b"L"
    assert not (root / "1727.wav").exists()


def test_print_table(capsys):
    ds.print_table([{"name": "n", "licence": "L", "url": "U", "subset": "s", "ids": ["a"], "bytes": 2_500_000_000, "max": True}])
    out = capsys.readouterr().out
    assert "| n | L | U | s: a | <= 2.50 GB |" in out


# ------------------------------------------------------------ scoring + report card
def test_score_item_perfect_and_wrong():
    from tests.test_datasets import score_item, tonic_cents
    truth = {"layers": {"melody": {"notes": [{"t": 0, "d": 1, "p": 60, "a": .8}]}, "bass": {"notes": [{"t": 0, "d": 1, "p": 40, "a": .8}]}},
             "chords": [{"t": 0, "d": 2, "name": "C:maj"}, {"t": 2, "d": 2, "name": "A:min7"}],
             "beats": [0.0, 0.5, 1.0, 1.5], "downbeats": [0.0], "meter": {"beats_per_bar": 4, "compound": False, "label": "4/4"},
             "sections": [{"t": 0, "d": 2, "label": "A"}, {"t": 2, "d": 2, "label": "B"}], "lyrics": "Hello, world",
             "tonic_hz": 200.0, "sama": [0.0, 2.0], "raga": "mohanam", "tala": "Adi"}
    result = {"layers": {"melody": {"notes": truth["layers"]["melody"]["notes"]}, "bass": {"notes": truth["layers"]["bass"]["notes"]}},
              "chords": [{"t": 0, "d": 2, "name": "C"}, {"t": 2, "d": 2, "name": "Am7"}], "beats": truth["beats"],
              "downbeats": [0.0, 2.0], "meter": 4, "sections": [{"t": 2.1, "d": 2, "label": "B"}],
              "words": [{"t": 0, "d": 1, "w": "hello"}, {"t": 1, "d": 1, "w": "world"}], "tonic_hz": 400.0,
              "raga_suggestions": [{"name": "Mohanam", "score": .9}], "tala_candidates": [{"name": "Adi", "beats": 8}]}
    s = {k: v[0] for k, v in score_item(truth, result).items()}
    assert s["melody_note_f1"] == s["bass_note_f1"] == s["all_note_f1"] == 1.0
    assert s["chord_majmin"] == 1.0 and s["chord_sevenths"] == 1.0
    assert s["beat_f"] == 1.0 and s["downbeat_f"] > 0.0 and s["meter_correct"] == 1.0
    assert s["section_boundary_hit"] == 1.0 and s["lyrics_wer"] == 0.0
    assert s["tonic_cents_err"] == 0.0 and s["sama_f"] > 0 and s["raga_top3"] == 1.0 and s["tala_top1"] == 1.0
    assert tonic_cents(200, 200 * 2 ** (50 / 1200)) == pytest.approx(50)
    bad = {k: v[0] for k, v in score_item(truth, {}).items()}
    assert bad["melody_note_f1"] == 0.0 and bad["chord_majmin"] == 0.0 and bad["lyrics_wer"] == 1.0 and bad["tonic_cents_err"] == 600.0


def test_chord_scores_distinguish_sevenths_from_majmin():
    from tests.test_datasets import chord_scores
    ref = [{"t": 0, "d": 2, "name": "A:min7"}]
    s = chord_scores(ref, [{"t": 0, "d": 2, "name": "Am"}])
    assert s["chord_majmin"] == 1.0 and s["chord_sevenths"] == 0.0


def test_report_card_aggregates_by_style():
    from tests import report
    recs = [{"test": "tests/test_datasets.py::test_dataset_item[western|tinyaam|0001]", "metric": "beat_f", "value": 0.8},
            {"test": "tests/test_datasets.py::test_dataset_item[western|guitarset|x]", "metric": "beat_f", "value": 0.6},
            {"test": "tests/test_datasets.py::test_dataset_item[indian-classical|saraga_carnatic|S]", "metric": "tonic_cents_err", "value": 30.0},
            {"test": "tests/test_synthetic.py::test_synthetic_song[pop]", "metric": "beat_f", "value": 1.0}]
    agg = report.aggregate(recs)
    assert agg["western"]["beat_f"] == (pytest.approx(0.7), 2)
    text = report.render(agg)
    assert "metal*" in text and "0.70 (2)" in text and "30 (1)" in text
    assert report.style_of("tests/test_synthetic.py::test_synthetic_song[pop]") is None
