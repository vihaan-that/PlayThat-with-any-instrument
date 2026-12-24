"""Annotated dataset subsets (real audio with human or aligned labels) for the `real` test layer.

    python -m tests.datasets --dry-run            # licence, URL, subset and download size of every dataset (metadata only)
    python -m tests.datasets fetch NAME           # download one subset into tests/data/ds/NAME (idempotent)
    python -m tests.datasets fetch-all            # all of them (about 12 GB, see --dry-run; ask before running)
    python -m tests.datasets items NAME           # print the items

`items(name)` returns a list of Item = {id, audio, truth, style, mode, dataset}. `truth` uses the result contract's own key
names (docs/superpowers/contracts/result-v2.md) so tests/metrics.py applies unchanged:
  layers {name: {label, notes:[{t,d,p,a}]}}, chords [{t,d,name}] (Harte), beats, downbeats (seconds), meter
  {beats_per_bar, compound, label}, sections [{t,d,label}], words [{t,d,w}], lyrics (text), tonic_hz, raga, tala,
  sama (seconds).

Only subsets are downloaded. Zip archives are read with HTTP Range requests (central directory first, then just the
members we want); tar.gz archives (BabySlakh, MusicNet) can only be streamed, so those download up to the whole file
(MusicNet stops as soon as its six recordings have passed). Nothing here runs at import time.
"""
from __future__ import annotations

import csv
import http.client
import hashlib
import io
import json
import math
import re
import sys
import tarfile
import unicodedata
import urllib.request
import zipfile
from pathlib import Path
from typing import TypedDict

import numpy as np

HERE = Path(__file__).parent
DATA = HERE / "data" / "ds"
_UA = {"User-Agent": "piano-coach-tests/1.0"}


class Item(TypedDict):
    id: str
    audio: Path
    truth: dict
    style: str
    mode: str      # pipeline.run mode
    dataset: str


# ------------------------------------------------------------------ network helpers (patched in unit tests)
def _open(url: str, start: int | None = None, end: int | None = None):
    h = dict(_UA)
    if start is not None:
        h["Range"] = f"bytes={start}-{end}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120)


def _get(url: str) -> bytes:
    with _open(url) as r:
        return r.read()


def _probe(url: str) -> tuple[int, str]:
    """(total size, final URL after redirects) from a 1-byte range request (HEAD isn't honoured everywhere).
    Later range reads go straight to the final URL: Zenodo's /record/ links redirect, costing a round trip each."""
    with _open(url, 0, 0) as r:
        cr = r.headers.get("Content-Range")
        return (int(cr.split("/")[1]) if cr else int(r.headers["Content-Length"])), r.geturl()


def _size(url: str) -> int:
    return _probe(url)[0]


class HttpFile(io.RawIOBase):
    """Read-only seekable file over HTTP Range requests (enough for zipfile)."""

    def __init__(self, url: str):
        self.size, self.url = _probe(url)
        self.pos = 0
        self.fetched = 0
        self._buf_start, self._buf = 0, b""
        self._last_end = -1

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        lo, hi = self._buf_start, self._buf_start + len(self._buf)
        if not (lo <= self.pos and self.pos + n <= hi):
            sequential = self.pos == self._last_end
            want = max(n, (8 << 20) if sequential else (2 << 20))  # few big reads: each request costs seconds
            end = min(self.size, self.pos + want)
            for attempt in range(4):  # hosts occasionally cut a range short
                try:
                    with _open(self.url, self.pos, end - 1) as r:
                        self._buf = r.read()
                    break
                except (OSError, http.client.HTTPException):
                    if attempt == 3:
                        raise
            self._buf_start = self.pos
            self.fetched += len(self._buf)
            if self.fetched >> 24 != (self.fetched - len(self._buf)) >> 24:  # progress every 16 MB
                print(f"  … {self.fetched >> 20} MB fetched from {self.url.rsplit('/', 1)[-1][:40]}", flush=True)
        i = self.pos - self._buf_start
        out = self._buf[i:i + n]
        self.pos += len(out)
        self._last_end = self.pos
        return out

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


WHOLE_FILE_MAX = 200 << 20   # smaller archives: one streamed download beats many slow Range requests


def remote_zip(url: str) -> zipfile.ZipFile:
    """Small archives are downloaded whole (Zenodo serves ~0.8 MB/s per stream but takes 2-14 s per
    request); big ones are read member by member with Range requests."""
    f = HttpFile(url)
    if f.size > WHOLE_FILE_MAX:
        return zipfile.ZipFile(f)
    cache = DATA / "_zips" / (hashlib.sha1(url.encode()).hexdigest()[:16] + ".zip")
    if not (cache.exists() and cache.stat().st_size == f.size):
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".part")
        with _open(f.url) as r, open(tmp, "wb") as out:
            got = 0
            while chunk := r.read(1 << 20):
                out.write(chunk)
                got += len(chunk)
                if got % (16 << 20) < (1 << 20):
                    print(f"  … {got >> 20}/{f.size >> 20} MB {cache.name}", flush=True)
        tmp.rename(cache)
    return zipfile.ZipFile(cache)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()).strip()


def _live(z: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    return {i.filename: i for i in z.infolist() if not i.filename.startswith("__MACOSX") and not i.is_dir()
            and not i.filename.endswith(".DS_Store")}


# ------------------------------------------------------------------ annotation helpers
def hz_to_midi(hz) -> int:
    return int(round(69 + 12 * math.log2(float(hz) / 440.0)))


def notes_from_arrays(intervals, pitches_hz) -> list[dict]:
    out = [{"t": round(float(a), 4), "d": round(max(float(b) - float(a), 0.01), 4), "p": hz_to_midi(p), "a": 0.8}
           for (a, b), p in zip(intervals, pitches_hz) if float(p) > 0]
    return sorted(out, key=lambda n: (n["t"], n["p"]))


def notes_from_pm(pm_instruments) -> list[dict]:
    out = [{"t": round(float(n.start), 4), "d": round(float(max(n.end - n.start, 0.01)), 4), "p": int(n.pitch),
            "a": round(n.velocity / 127, 3)} for ins in pm_instruments for n in ins.notes]
    return sorted(out, key=lambda n: (n["t"], n["p"]))


_HARTE_QUAL = {"": "maj", "maj": "maj", "min": "min", "m": "min", "-": "min", "M": "maj"}


def to_harte(name: str) -> str:
    """Short chord names (C, Am, G7, Cmaj7, Dm7, Bdim, Csus4, C/E) and 'A#min' style -> Harte ('A:min7')."""
    name = name.strip()
    if name in ("N", "X", "") or ":" in name:
        return "N" if name in ("X", "") else name
    name = name.split("/")[0]
    m = re.match(r"^([A-G][#b]?)(.*)$", name)
    if not m:
        return "N"
    root, q = m.groups()
    q = {"m": "min", "m7": "min7", "m6": "min6", "m9": "min9", "M7": "maj7", "mmaj7": "minmaj7", "+": "aug",
         "o": "dim", "°": "dim", "ø": "hdim7", "m7b5": "hdim7"}.get(q, q)
    return f"{root}:{_HARTE_QUAL.get(q, q)}"


def chords_from_labels(intervals, labels) -> list[dict]:
    return [{"t": round(float(a), 4), "d": round(float(b) - float(a), 4), "name": to_harte(str(n))}
            for (a, b), n in zip(intervals, labels)]


def meter_dict(beats_per_bar: int, compound: bool = False, denominator: int | None = None) -> dict:
    den = denominator or (8 if compound else 4)
    num = beats_per_bar * (3 if compound else 1)
    return {"beats_per_bar": int(beats_per_bar), "compound": compound, "label": f"{num}/{den}"}


def _sections(starts, labels, end=None) -> list[dict]:
    out = []
    for i, (t, lab) in enumerate(zip(starts, labels)):
        nxt = starts[i + 1] if i + 1 < len(starts) else end
        out.append({"t": round(float(t), 4), "d": round(float(nxt - t), 4) if nxt is not None else 0.0, "label": str(lab)})
    return out


# ------------------------------------------------------------------ manifests
def _dir(name: str) -> Path:
    return DATA / name


def _manifest(name: str) -> dict | None:
    try:
        return json.loads((_dir(name) / "manifest.json").read_text())
    except (OSError, ValueError):
        return None


def _write_manifest(name: str, m: dict):
    _dir(name).mkdir(parents=True, exist_ok=True)
    (_dir(name) / "manifest.json").write_text(json.dumps(m, indent=1))


# ================================================================== planners (metadata-only network use)
# A job is {"kind": "zip"|"http"|"tar", "url", ..., "size": bytes}. A plan is
# {"jobs": [...], "manifest": {...}, "bytes": exact-or-upper-bound, "max": bool}.
def _zip_job(url, src, dest, size):
    return {"kind": "zip", "url": url, "src": src, "dest": dest, "size": size}


def _plan_vocadito():
    url = SPECS["vocadito"]["urls"][0]
    z = remote_zip(url)
    live = _live(z)
    ids = [f"vocadito_{i}" for i in range(1, 9)]
    jobs = []
    for i in ids:
        for name, info in live.items():
            if re.search(rf"/{i}(\.|_)", "/" + name):
                jobs.append(_zip_job(url, name, name, info.compress_size))
    return {"jobs": jobs, "manifest": {"ids": ids}}


def _plan_guitarset():
    ann_url, mic_url = SPECS["guitarset"]["urls"]
    ann = _live(remote_zip(ann_url))
    mic = _live(remote_zip(mic_url))
    jobs, ids = [], []
    for style in ("Jazz", "Rock", "Funk"):
        comps = sorted(n[:-5] for n in ann if re.match(rf"^00_{style}\d+-\d+-[A-G]b?#?_comp\.jams$", n))
        if not comps:
            raise ValueError(f"guitarset: no player-00 {style} comp track in annotation.zip")
        for tid in (comps[0], comps[0][:-4] + "solo"):
            ids.append(tid)
            jobs.append(_zip_job(ann_url, f"{tid}.jams", f"annotation/{tid}.jams", ann[f"{tid}.jams"].compress_size))
            jobs.append(_zip_job(mic_url, f"{tid}_mic.wav", f"audio_mono-mic/{tid}_mic.wav", mic[f"{tid}_mic.wav"].compress_size))
    return {"jobs": jobs, "manifest": {"ids": ids}}


def _plan_tinyaam():
    url = SPECS["tinyaam"]["urls"][0]
    live = _live(remote_zip(url))
    ids = sorted(re.match(r"audio-mixes-mp3/(\d+)_mix\.mp3", n).group(1) for n in live
                 if re.match(r"audio-mixes-mp3/(\d+)_mix\.mp3", n))[:5]
    jobs = [_zip_job(url, n, n, i.compress_size) for n, i in live.items()
            if any(re.match(rf"(audio-mixes-mp3|annotations|midis)/{t}_", n) for t in ids)]
    return {"jobs": jobs, "manifest": {"ids": ids}}


_TALA_TARGETS = {"Adi": r"^adi$|^aadi$", "Rupaka": r"^rupaka$|^rupakam$", "Misra Chapu": r"^misra ?(chapu|capu)$|^misrachapu$"}
_SARAGA_KEEP = (".mp3.mp3", ".json", ".ctonic.txt", ".sama-manual.txt", ".sections-manual-p.txt", ".tempo-manual.txt")


def _saraga_tracks(z, live):
    """{track dir: {suffix: ZipInfo}} for tracks that have a json + mix."""
    tracks: dict[str, dict] = {}
    for n, i in live.items():
        d, _, f = n.rpartition("/")
        for s in _SARAGA_KEEP:
            if f.endswith(s) and f == f"{d.rpartition('/')[2]}{s}":
                tracks.setdefault(d, {})[s] = i
    return {d: t for d, t in tracks.items() if ".mp3.mp3" in t and ".json" in t}


def _plan_saraga(name):
    url = SPECS[name]["urls"][0]
    z = remote_zip(url)
    tr = _saraga_tracks(z, _live(z))
    key_t, key_r = ("taala", "raaga") if name == "saraga_carnatic" else ("taals", "raags")

    def meta(d):
        return json.loads(z.read(tr[d][".json"].filename))

    def pick(cand):  # smallest mix first (Hindustani mixes run to 70 MB)
        return sorted(cand, key=lambda d: tr[d][".mp3.mp3"].compress_size)

    chosen: list[tuple[str, str]] = []
    seen: set[str] = set()
    if name == "saraga_carnatic":
        best: dict[str, str] = {}
        for d in sorted(tr):
            if ".sama-manual.txt" not in tr[d] or ".ctonic.txt" not in tr[d]:
                continue
            for t in meta(d).get(key_t, []):
                tn = _norm(t.get("name", ""))
                seen.add(tn)
                for want, rx in _TALA_TARGETS.items():
                    if re.search(rx, tn) and (want not in best or tr[d][".mp3.mp3"].compress_size < tr[best[want]][".mp3.mp3"].compress_size):
                        best[want] = d
        missing = [w for w in _TALA_TARGETS if w not in best]
        if missing:
            raise ValueError(f"saraga_carnatic: no track for tala {missing}; talas seen: {sorted(seen)}")
        chosen = [(best[w], w) for w in _TALA_TARGETS]
    else:
        for d in pick(tr):
            if ".sama-manual.txt" in tr[d] and ".ctonic.txt" in tr[d]:
                m = meta(d)
                if m.get(key_t) and m.get(key_r):
                    chosen.append((d, ""))
            if len(chosen) == 2:
                break
    jobs, ids = [], []
    for d, _ in chosen:
        ids.append(d.rpartition("/")[2])
        for s, info in tr[d].items():
            jobs.append(_zip_job(url, info.filename, info.filename, info.compress_size))
    return {"jobs": jobs, "manifest": {"ids": ids, "dirs": {d.rpartition("/")[2]: d for d, _ in chosen}}}


_HF = "https://huggingface.co/datasets/jamendolyrics/jamendolyrics"


def _plan_jamendo():
    meta_url = f"{_HF}/resolve/main/subsets/en/metadata.jsonl"
    rows = [json.loads(l) for l in _get(meta_url).decode().splitlines() if l.strip()]
    rows = [r for r in rows if not r.get("lyric_overlap") and not r.get("non_lexical")][:5]
    tree = {t["path"]: t.get("size", 0) for t in json.loads(_get(f"https://huggingface.co/api/datasets/jamendolyrics/jamendolyrics/tree/main/subsets/en/mp3"))}
    jobs = []
    for r in rows:
        mp3 = f"subsets/en/mp3/{r['name']}.mp3"
        jobs.append({"kind": "http", "url": f"{_HF}/resolve/main/{mp3}", "dest": f"{r['name']}.mp3", "size": tree.get(mp3, 0)})
    keep = ("name", "artist", "title", "genre", "license_type", "language", "text", "lines", "words")
    manifest = {"ids": [r["name"] for r in rows], "meta": {r["name"]: {k: r.get(k) for k in keep} for r in rows}}
    return {"jobs": jobs, "manifest": manifest, "bytes_extra": 0}


_POP = "https://raw.githubusercontent.com/music-x-lab/POP909-Dataset/master/POP909"


def _plan_pop909():
    ids = [f"{i:03d}" for i in range(1, 6)]
    jobs = []
    for i in ids:
        for f in (f"{i}.mid", "beat_midi.txt", "chord_midi.txt"):
            jobs.append({"kind": "http", "url": f"{_POP}/{i}/{f}", "dest": f"{i}/{f}", "size": 0})
    return {"jobs": jobs, "manifest": {"ids": ids}, "post": "pop909"}


MUSICNET_IDS = {   # id -> (ensemble, time signature from the score MIDI)
    2106: ("String Quartet", "3/4"), 2416: ("Pairs Clarinet-Horn-Bassoon", "3/4"), 2298: ("Solo Cello", "12/8"),
    2167: ("Piano Quartet", "6/8"), 2303: ("Solo Piano", "4/4"), 2628: ("Accompanied Violin", "3/4"),
}
_MN = "https://zenodo.org/api/records/5120004/files/{}/content"


def _plan_musicnet():
    tar_url, midi_url, meta_url = (_MN.format(f) for f in ("musicnet.tar.gz", "musicnet_midis.tar.gz", "musicnet_metadata.csv"))
    ids = sorted(MUSICNET_IDS)
    need = {f"{i}.wav" for i in ids} | {f"{i}.csv" for i in ids}

    def pick(member: str):
        m = re.match(r"^musicnet/(?:train|test)_(?:data|labels)/(\d+)\.(wav|csv)$", member)
        return f"{m.group(1)}.{m.group(2)}" if m and int(m.group(1)) in MUSICNET_IDS else None

    def pick_midi(member: str):
        m = re.match(r"^musicnet_midis/[^/]+/(\d+)_[^/]+\.mid$", member)
        return f"midi/{m.group(1)}.mid" if m and int(m.group(1)) in MUSICNET_IDS else None

    jobs = [{"kind": "tar", "url": tar_url, "pick": pick, "need": need, "size": _size(tar_url)},
            {"kind": "tar", "url": midi_url, "pick": pick_midi, "need": {f"midi/{i}.mid" for i in ids}, "size": _size(midi_url)},
            {"kind": "http", "url": meta_url, "dest": "metadata.csv", "size": _size(meta_url)}]
    return {"jobs": jobs, "manifest": {"ids": [str(i) for i in ids]}, "max": True}


_MAESTRO = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/"


def maestro_pick(rows: list[dict], n=4, min_dur=60.0) -> list[dict]:
    """The n shortest performances of at least min_dur seconds, one per composer."""
    out, seen = [], set()
    for r in sorted(rows, key=lambda r: float(r["duration"])):
        if float(r["duration"]) >= min_dur and r["canonical_composer"] not in seen:
            out.append(r)
            seen.add(r["canonical_composer"])
        if len(out) == n:
            break
    return out


def _plan_maestro():
    zurl = _MAESTRO + "maestro-v3.0.0.zip"
    rows = list(csv.DictReader(io.StringIO(_get(_MAESTRO + "maestro-v3.0.0.csv").decode())))
    pick = maestro_pick(rows)
    live = _live(remote_zip(zurl))
    jobs, ids = [], []
    for r in pick:
        for f in (r["audio_filename"], r["midi_filename"]):
            src = "maestro-v3.0.0/" + f
            jobs.append(_zip_job(zurl, src, f, live[src].compress_size))
        ids.append(Path(r["audio_filename"]).with_suffix("").as_posix())
    meta = {Path(r["audio_filename"]).with_suffix("").as_posix(): {k: r[k] for k in ("canonical_composer", "canonical_title", "year", "duration")} for r in pick}
    return {"jobs": jobs, "manifest": {"ids": ids, "meta": meta}}


def _plan_slakh():
    url = SPECS["babyslakh"]["urls"][0]
    ids = [f"Track{i:05d}" for i in range(1, 7)]

    def pick(member: str):
        m = re.match(r"^(?:\./)?(babyslakh_16k/(Track\d{5})/.+)$", member)
        if m and m.group(2) in ids and "/stems/" not in member and not member.endswith("/"):
            return m.group(1)
        return None

    return {"jobs": [{"kind": "tar", "url": url, "pick": pick, "need": None, "size": _size(url)}],
            "manifest": {"ids": ids}, "max": True}


SPECS: dict[str, dict] = {
    "babyslakh": dict(title="BabySlakh (mirdata slakh 'baby')", licence="CC BY 4.0", subset="tracks 1-6",
                      urls=["https://zenodo.org/record/4603870/files/babyslakh_16k.tar.gz?download=1"],
                      plan=_plan_slakh, style="western"),
    "tinyaam": dict(title="Tiny AAM (Zenodo 6771120)", licence="CC BY 4.0", subset="5 songs",
                    urls=["https://zenodo.org/api/records/6771120/files/tinyAAM.zip/content"],
                    plan=_plan_tinyaam, style="western"),
    "guitarset": dict(title="GuitarSet (mirdata guitarset)", licence="CC BY 4.0 (Zenodo; mirdata says MIT)",
                      subset="6 (jazz/rock/funk x comp/solo, player 00, mic audio)",
                      urls=["https://zenodo.org/record/3371780/files/annotation.zip?download=1",
                            "https://zenodo.org/record/3371780/files/audio_mono-mic.zip?download=1"],
                      plan=_plan_guitarset, style="western"),
    "vocadito": dict(title="vocadito (mirdata vocadito)", licence="CC BY 4.0", subset="8 (vocadito_1..8)",
                     urls=["https://zenodo.org/record/5578807/files/vocadito.zip?download=1"],
                     plan=_plan_vocadito, style="western"),
    "jamendolyrics": dict(title="JamendoLyrics (HF jamendolyrics/jamendolyrics)", licence="MIT (code/annotations); audio per song CC BY/BY-SA/BY-ND/BY-NC*",
                          subset="5 English songs", urls=[f"{_HF}/resolve/main/subsets/en/metadata.jsonl"],
                          plan=_plan_jamendo, style="western"),
    "saraga_carnatic": dict(title="Saraga 1.5 Carnatic (mirdata saraga_carnatic)", licence="CC BY-NC-SA 4.0",
                            subset="3, by tala: Adi, Rupaka, Misra Chapu (smallest mix of each)",
                            urls=["https://zenodo.org/record/4301737/files/saraga1.5_carnatic.zip?download=1"],
                            plan=lambda: _plan_saraga("saraga_carnatic"), style="indian-classical"),
    "saraga_hindustani": dict(title="Saraga 1.5 Hindustani (mirdata saraga_hindustani)", licence="CC BY-NC-SA 4.0",
                              subset="2 (smallest mixes with raag + taal + sama)",
                              urls=["https://zenodo.org/record/4301737/files/saraga1.5_hindustani.zip?download=1"],
                              plan=lambda: _plan_saraga("saraga_hindustani"), style="indian-classical"),
    "pop909": dict(title="POP909 (GitHub music-x-lab/POP909-Dataset)", licence="MIT (repo); MIDI only, audio is rendered locally",
                   subset="ids 001-005", urls=[_POP + "/<id>/"], plan=_plan_pop909, style="western"),
    "musicnet": dict(title="MusicNet (Zenodo 5120004)", licence="CC BY 4.0", subset="6 recordings, 6 ensembles (3/4 x3, 6/8, 12/8, 4/4)",
                     urls=["https://zenodo.org/api/records/5120004/files/musicnet.tar.gz/content"],
                     plan=_plan_musicnet, style="classical"),
    "maestro": dict(title="MAESTRO v3.0.0", licence="CC BY-NC-SA 4.0 (non-commercial)", subset="4 shortest performances >= 60 s, distinct composers",
                    urls=[_MAESTRO + "maestro-v3.0.0.zip"], plan=_plan_maestro, style="classical"),
}
FETCH_ONLY = {"medleydb_sample": dict(title="MedleyDB Sample (Zenodo 1438309)", licence="CC BY-SA 4.0", subset="whole archive (no subset in spec)",
                                      urls=["https://zenodo.org/api/records/1438309/files/MedleyDB_Sample.tar.gz/content"])}
ALL = list(SPECS)


def plan(name: str) -> dict:
    """Network (metadata only): select the subset and size it. -> {jobs, manifest, bytes, max}."""
    p = SPECS[name]["plan"]()
    p["bytes"] = sum(j["size"] for j in p["jobs"])
    p.setdefault("max", False)
    return p


# ================================================================== fetch
def _write(dest: Path, chunks):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with open(tmp, "wb") as f:
        for c in chunks:
            f.write(c)
    tmp.replace(dest)


def _copy(src, n=1 << 20):
    while True:
        b = src.read(n)
        if not b:
            return
        yield b


def local_tar(url: str) -> Path:
    """Where a fully downloaded copy of a tar.gz may sit. Big tar.gz sets (MusicNet, 11 GB) can't be
    range-read, and a dropped stream restarts from zero, so download them first with a resumable tool:
        curl -L -C - -o <this path> <url>"""
    return DATA / "_tars" / (url.rstrip("/").split("/files/")[-1].split("/")[0])


def _run_tar(job, root: Path):
    todo = {}
    local = local_tar(job["url"])
    src = open(local, "rb") if local.exists() and not local.with_suffix(local.suffix + ".part").exists() else _open(job["url"])
    with src as r, tarfile.open(fileobj=r, mode="r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            dest = job["pick"](m.name)
            if dest is None:
                continue
            out = root / dest
            if not out.exists():
                _write(out, _copy(tf.extractfile(m)))
            todo[dest] = True
            if job["need"] is not None and job["need"] <= set(todo):
                break


def fetch(name: str) -> Path:
    """Download the subset of `name` into tests/data/ds/<name>. Idempotent: no network if everything is already there."""
    root = _dir(name)
    m = _manifest(name)
    if m and all((root / f).exists() for f in m.get("files", [])) and m.get("files"):
        return root
    p = plan(name)
    root.mkdir(parents=True, exist_ok=True)
    zips: dict[str, zipfile.ZipFile] = {}
    files = []
    for j in p["jobs"]:
        if j["kind"] == "tar":
            _run_tar(j, root)
            continue
        out = root / j["dest"]
        files.append(j["dest"])
        if out.exists():
            continue
        if j["kind"] == "zip":
            z = zips.setdefault(j["url"], remote_zip(j["url"]))
            with z.open(j["src"]) as f:
                _write(out, _copy(f))
        else:
            with _open(j["url"]) as f:
                _write(out, _copy(f))
    if p.get("post") == "pop909":
        for i in p["manifest"]["ids"]:
            files.append(f"{i}/{i}.wav")
            render_midi(root / i / f"{i}.mid", root / i / f"{i}.wav")
    if name == "musicnet":
        for i in p["manifest"]["ids"]:
            files += [f"{i}.wav", f"{i}.csv", f"midi/{i}.mid"]
    if name == "babyslakh":
        for i in p["manifest"]["ids"]:
            files.append(f"babyslakh_16k/{i}/metadata.yaml")
    man = dict(p["manifest"], files=files)
    _write_manifest(name, man)
    return root


def fetch_all() -> list[Path]:
    return [fetch(n) for n in ALL]


def render_midi(mid: Path, wav: Path, sr=22050):
    """POP909 ships MIDI only: render it (FluidSynth if pretty_midi can find it, else its built-in sine synth)."""
    import pretty_midi
    import soundfile as sf
    pm = pretty_midi.PrettyMIDI(str(mid))
    try:
        audio = pm.fluidsynth(fs=sr)
    except Exception:
        audio = pm.synthesize(fs=sr)
    audio = audio / max(1e-9, float(np.abs(audio).max())) * 0.8
    sf.write(str(wav), audio.astype(np.float32), sr)


# ================================================================== items
def _mirdata(name: str, version: str | None = None):
    import mirdata
    kw = {"version": version} if version else {}
    return mirdata.initialize(name, data_home=str(_dir(name)), **kw)


def _ids(name: str) -> list[str]:
    m = _manifest(name)
    return list(m["ids"]) if m else []


def _item(name, id_, audio, truth, mode="song", style=None) -> Item:
    return {"id": id_, "audio": Path(audio), "truth": truth, "style": style or SPECS[name]["style"],
            "mode": mode, "dataset": name}


_BASS_PROGRAMS = range(32, 40)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _yaml(path: Path) -> dict:
    import yaml
    return yaml.safe_load(path.read_text()) or {}


def items_babyslakh() -> list[Item]:
    """Parsed directly (mirdata wants metadata the stem-filtered extraction skips): Track*/metadata.yaml, MIDI/S*.mid, mix.wav."""
    import pretty_midi
    root = _dir("babyslakh") / "babyslakh_16k"
    out = []
    for tid in _ids("babyslakh"):
        tdir = root / tid
        stems = (_yaml(tdir / "metadata.yaml").get("stems") or {})
        layers: dict[str, dict] = {}
        for sid, st in sorted(stems.items()):
            mid = tdir / "MIDI" / f"{sid}.mid"
            if st.get("is_drum") or not mid.exists():
                continue
            prog = int(st.get("program_num", 0))
            inst = str(st.get("inst_class") or st.get("midi_program_name") or sid)
            key = "bass" if (inst.lower() == "bass" or prog in _BASS_PROGRAMS) else _slug(inst)
            lay = layers.setdefault(key, {"label": st.get("midi_program_name") or inst, "instrument": _slug(inst), "notes": []})
            notes = notes_from_pm(_load_pm(mid).instruments)
            if key == "bass":   # Slakh's bass MIDI is written an octave above what its sampler sounds
                notes = [{**n, "p": n["p"] - 12} for n in notes]
            lay["notes"] += notes
            lay["notes"].sort(key=lambda n: (n["t"], n["p"]))
        out.append(_item("babyslakh", tid, tdir / "mix.wav", {"layers": layers}))
    return out


def _load_pm(path):
    """pretty_midi load that survives corrupt key-signature metas (e.g. '10 sharps'): reset them to C major, same length."""
    import pretty_midi
    try:
        return pretty_midi.PrettyMIDI(str(path))
    except Exception:
        raw = re.sub(rb"\xff\x59\x02[\x00-\xff]{2}", b"\xff\x59\x02\x00\x00", Path(path).read_bytes())
        return pretty_midi.PrettyMIDI(io.BytesIO(raw))


def _arff_rows(text: str) -> list[list[str]]:
    return [next(csv.reader([l], quotechar="'")) for l in text.splitlines()
            if l.strip() and not l.lstrip().startswith(("@", "%"))]


def items_tinyaam() -> list[Item]:
    import pretty_midi
    root, out = _dir("tinyaam"), []
    for i in _ids("tinyaam"):
        beat = _arff_rows((root / f"annotations/{i}_beatinfo.arff").read_text())
        seg = _arff_rows((root / f"annotations/{i}_segments.arff").read_text())
        beats = [round(float(r[0]), 4) for r in beat]
        downbeats = [round(float(r[0]), 4) for r in beat if int(r[2]) == 1]
        bpb = max(int(r[2]) for r in beat)
        chords: list[dict] = []
        for k, r in enumerate(beat):
            t = float(r[0])
            end = float(beat[k + 1][0]) if k + 1 < len(beat) else t + (t - float(beat[k - 1][0]) if k else 0.5)
            nm = to_harte(r[3])
            if chords and chords[-1]["name"] == nm:
                chords[-1]["d"] = round(end - chords[-1]["t"], 4)
            else:
                chords.append({"t": round(t, 4), "d": round(end - t, 4), "name": nm})
        rows = [r for r in seg if r[1] != "end"]
        end_t = float(next((r[0] for r in seg if r[1] == "end"), rows[-1][0]))
        layers: dict[str, dict] = {}
        for mid in sorted((root / "midis").glob(f"{i}_*.mid")):
            inst = mid.stem.split("_", 1)[1]
            if inst.lower().startswith("drum"):
                continue
            pm = _load_pm(mid)
            key = "bass" if "bass" in inst.lower() else _slug(inst)
            layers[key] = {"label": inst, "instrument": _slug(inst), "notes": notes_from_pm(pm.instruments)}
        key = rows[0][3] if rows else ""
        truth = {"layers": layers, "chords": chords, "beats": beats, "downbeats": downbeats,
                 "meter": meter_dict(bpb), "tempo": float(rows[0][2]) if rows else None,
                 "sections": _sections([float(r[0]) for r in rows], [r[1] for r in rows], end_t),
                 "key": re.sub(r"^([A-G][#b]?)(min|maj)$", lambda m: f"{m.group(1)} {'minor' if m.group(2) == 'min' else 'major'}", key)}
        out.append(_item("tinyaam", i, root / f"audio-mixes-mp3/{i}_mix.mp3", truth))
    return out


_GS_STYLE = {"Jazz": "jazzpop", "Bossa Nova": "jazzpop", "Rock": "western", "Funk": "western", "Singer-Songwriter": "folk"}


def items_guitarset() -> list[Item]:
    ds = _mirdata("guitarset")
    out = []
    for tid in _ids("guitarset"):
        t = ds.track(tid)
        pos = np.asarray(t.beats.positions, dtype=int)
        times = np.asarray(t.beats.times, dtype=float)
        bpb = int(pos.max()) if len(pos) else 4
        truth = {"layers": {"guitar": {"label": "Guitar", "instrument": "guitar",
                                       "notes": notes_from_arrays(t.notes_all.intervals, 440 * 2 ** ((np.asarray(t.notes_all.pitches) - 69) / 12))}},   # GuitarSet pitches are midi
                 "chords": chords_from_labels(t.leadsheet_chords.intervals, t.leadsheet_chords.labels),
                 "beats": [round(float(x), 4) for x in times],
                 "downbeats": [round(float(x), 4) for x, p in zip(times, pos) if p == 1],
                 "meter": meter_dict(bpb), "tempo": float(t.tempo)}
        out.append(_item("guitarset", tid, t.audio_mic_path, truth, style=_GS_STYLE.get(t.style, "western")))
    return out


def items_vocadito() -> list[Item]:
    """Parsed directly: Annotations/Notes/<id>_notesA1.csv (onset s, pitch Hz, duration s), Lyrics/<id>_lyrics.txt."""
    root, out = _dir("vocadito"), []
    for tid in _ids("vocadito"):
        notes = []
        for r in csv.reader((root / f"Annotations/Notes/{tid}_notesA1.csv").read_text().splitlines()):
            if len(r) >= 3 and float(r[1]) > 0:
                notes.append({"t": round(float(r[0]), 4), "d": round(max(float(r[2]), 0.01), 4), "p": hz_to_midi(r[1]), "a": 0.8})
        lyr = root / f"Annotations/Lyrics/{tid}_lyrics.txt"
        text = lyr.read_text(errors="replace") if lyr.exists() else ""
        truth = {"layers": {"melody": {"label": "Vocal melody", "notes": sorted(notes, key=lambda n: (n["t"], n["p"]))}},
                 "lyrics": " ".join(text.lower().split())}
        out.append(_item("vocadito", tid, root / f"Audio/{tid}.wav", truth))
    return out


_JAM_STYLE = {"pop": "synthpop", "electro": "synthpop", "electronic": "synthpop", "jazz": "jazzpop", "folk": "folk",
              "hip-hop": "hiphop", "hiphop": "hiphop", "rap": "hiphop", "metal": "metal", "rock": "western"}


def items_jamendolyrics() -> list[Item]:
    m, out = _manifest("jamendolyrics") or {"ids": [], "meta": {}}, []
    for i in m["ids"]:
        r = m["meta"][i]
        words = [{"t": round(float(w["start"]), 4), "d": round(float(w["end"]) - float(w["start"]), 4), "w": w["text"]}
                 for w in r["words"]]
        truth = {"words": words, "lyrics": " ".join(" ".join(w["w"] for w in words).lower().split()),
                 "lines": [{"t": l["start"], "d": l["end"] - l["start"], "text": l["text"]} for l in r["lines"]]}
        out.append(_item("jamendolyrics", i, _dir("jamendolyrics") / f"{i}.mp3", truth,
                         style=_JAM_STYLE.get(str(r.get("genre", "")).lower(), "western")))
    return out


def _tala_name(s: str) -> str:
    n = _norm(s)
    return "Misra Chapu" if re.match(r"^misra ?(chapu|capu)$", n) else n.title()


def _floats(path: Path) -> list[float]:
    return [float(l.split()[0]) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def _saraga_items(name: str) -> list[Item]:
    """Parsed directly from <dir>/<song>.{ctonic,sama-manual,sections-manual-p}.txt, .json (raaga/taala) and .mp3.mp3."""
    m = _manifest(name) or {}
    out = []
    for tid in m.get("ids", []):
        rel = (m.get("dirs") or {}).get(tid)
        d = _dir(name) / rel if rel else next(x for x in _dir(name).rglob(tid) if x.is_dir())
        base = str(d / tid)
        md = json.loads(Path(base + ".json").read_text()) if Path(base + ".json").exists() else {}
        talas = md.get("taala") or md.get("taals") or []
        ragas = md.get("raaga") or md.get("raags") or []
        sama = [round(x, 4) for x in _floats(Path(base + ".sama-manual.txt"))]
        tonic = _floats(Path(base + ".ctonic.txt"))
        truth = {"tonic_hz": tonic[0] if tonic else None, "sama": sama, "downbeats": sama,
                 "raga": _norm(ragas[0]["name"]) if ragas else None,
                 "tala": _tala_name(talas[0]["name"]) if talas else None}
        sec = Path(base + ".sections-manual-p.txt")
        if sec.exists():   # time, index, duration, label (tab or comma separated)
            rows = [re.split(r"[\t,]", l.strip(), maxsplit=3) for l in sec.read_text().splitlines() if l.strip()]
            truth["sections"] = [{"t": round(float(r[0]), 4), "d": round(float(r[2]), 4), "label": r[3]} for r in rows if len(r) == 4]
        out.append(_item(name, tid, base + ".mp3.mp3", truth))
    return out


def items_saraga_carnatic(): return _saraga_items("saraga_carnatic")
def items_saraga_hindustani(): return _saraga_items("saraga_hindustani")


def items_pop909() -> list[Item]:
    import pretty_midi
    root, out = _dir("pop909"), []
    for i in _ids("pop909"):
        d = root / i
        pm = pretty_midi.PrettyMIDI(str(d / f"{i}.mid"))
        layers = {}
        for ins in pm.instruments:
            key = _slug(ins.name or f"track{len(layers)}")
            layers[key] = {"label": ins.name or key, "notes": notes_from_pm([ins])}
        chords = [{"t": round(float(a), 4), "d": round(float(b) - float(a), 4), "name": to_harte(n)}
                  for a, b, n in (l.split() for l in (d / "chord_midi.txt").read_text().splitlines() if l.strip())]
        rows = [l.split() for l in (d / "beat_midi.txt").read_text().splitlines() if l.strip()]
        beats = [round(float(r[0]), 4) for r in rows]
        downbeats = [round(float(r[0]), 4) for r in rows if float(r[2]) == 1.0]
        gaps = np.diff([k for k, r in enumerate(rows) if float(r[2]) == 1.0])
        bpb = int(np.median(gaps)) if len(gaps) else 4
        out.append(_item("pop909", i, d / f"{i}.wav", {"layers": layers, "chords": chords, "beats": beats,
                                                        "downbeats": downbeats, "meter": meter_dict(bpb)}))
    return out


_MN_INSTR = {1: "piano", 7: "harpsichord", 41: "violin", 42: "viola", 43: "cello", 44: "contrabass", 61: "horn",
             69: "oboe", 71: "bassoon", 72: "clarinet", 74: "flute"}


def parse_ts(label: str) -> dict:
    """'6/8' -> meter dict (compound: beats are dotted quarters), '3/4', '12/8'."""
    n, d = (int(x) for x in label.split("/"))
    if d == 8 and n % 3 == 0 and n >= 6:
        return meter_dict(n // 3, True, 8)
    return meter_dict(n, False, d)


def musicnet_truth(labels_csv: str, ts: str, sr=44100) -> dict:
    """Labels: start_time/end_time in samples; start_beat counts the time signature's own unit (quarters in
    3/4, eighths in 6/8) from 0 = the first downbeat, so a pick-up starts late in bar 1 (same as the reference MIDI)."""
    rows = list(csv.DictReader(io.StringIO(labels_csv)))
    layers: dict[str, dict] = {}
    pos: dict[float, list[float]] = {}
    for r in rows:
        name = _MN_INSTR.get(int(r["instrument"]), f"program_{r['instrument']}")
        lay = layers.setdefault(name, {"label": name.title(), "instrument": name, "notes": []})
        t0, t1 = int(r["start_time"]) / sr, int(r["end_time"]) / sr
        lay["notes"].append({"t": round(t0, 4), "d": round(t1 - t0, 4), "p": int(r["note"]), "a": 0.8})
        pos.setdefault(round(float(r["start_beat"]), 3), []).append(t0)
    for lay in layers.values():
        lay["notes"].sort(key=lambda n: (n["t"], n["p"]))
    meter = parse_ts(ts)
    bar = int(ts.split("/")[0])
    xs = np.array(sorted(pos))
    beats, downbeats = [], []
    if len(xs) > 1:
        ts_med = np.array([float(np.median(pos[x])) for x in xs])
        for q in range(int(np.ceil(xs[0])), int(xs[-1]) + 1):
            if q % (3 if meter["compound"] else 1) == 0:
                beats.append(round(float(np.interp(q, xs, ts_med)), 4))
                if q % bar == 0:
                    downbeats.append(beats[-1])
    return {"layers": layers, "beats": beats, "downbeats": downbeats, "meter": meter}


def items_musicnet() -> list[Item]:
    root, out = _dir("musicnet"), []
    for i in _ids("musicnet"):
        ens, ts = MUSICNET_IDS[int(i)]
        truth = musicnet_truth((root / f"{i}.csv").read_text(), ts)
        truth["ensemble"] = ens
        out.append(_item("musicnet", i, root / f"{i}.wav", truth))
    return out


def items_maestro() -> list[Item]:
    import pretty_midi
    m, out = _manifest("maestro") or {"ids": []}, []
    root = _dir("maestro")
    for i in m["ids"]:
        pm = pretty_midi.PrettyMIDI(str(root / f"{i}.midi"))
        truth = {"layers": {"piano": {"label": "Piano", "instrument": "piano", "notes": notes_from_pm(pm.instruments)}}}
        out.append(_item("maestro", i, root / f"{i}.wav", truth, mode="piano"))
    return out


_ITEMS = {"babyslakh": items_babyslakh, "tinyaam": items_tinyaam, "guitarset": items_guitarset, "vocadito": items_vocadito,
          "jamendolyrics": items_jamendolyrics, "saraga_carnatic": items_saraga_carnatic,
          "saraga_hindustani": items_saraga_hindustani, "pop909": items_pop909, "musicnet": items_musicnet,
          "maestro": items_maestro}


def _rebuild_manifest(name: str) -> dict | None:
    """tinyaam: manifest.json missing on disk -> rebuild the id list from the mixes."""
    if name != "tinyaam":
        return None
    ids = sorted(p.name.split("_")[0] for p in (_dir(name) / "audio-mixes-mp3").glob("*_mix.mp3"))
    if not ids:
        return None
    m = {"ids": ids}
    _write_manifest(name, m)
    return m


def items(name: str) -> list[Item]:
    """Items of an already fetched dataset ([] if not fetched)."""
    if not _manifest(name) and not _rebuild_manifest(name):
        return []
    return _ITEMS[name]()


def all_items() -> list[Item]:
    out = []
    for n in ALL:
        try:
            out += items(n)
        except Exception as e:   # one broken dataset must not make the whole suite unavailable
            print(f"WARNING: dataset {n} unavailable: {type(e).__name__}: {e}", file=sys.stderr)
    return out


# ================================================================== CLI
def _mb(n: int) -> str:
    return f"{n / 1e6:,.1f} MB" if n < 1e9 else f"{n / 1e9:,.2f} GB"


def dry_run(names=None) -> list[dict]:
    rows = []
    for n in names or ALL:
        s = SPECS[n]
        p = plan(n)
        rows.append({"name": n, "licence": s["licence"], "url": s["urls"][0], "subset": s["subset"],
                     "files": len(p["jobs"]), "bytes": p["bytes"], "max": p["max"], "ids": p["manifest"]["ids"]})
    return rows


def print_table(rows):
    print("| dataset | licence | URL | subset | planned download |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['name']} | {r['licence']} | {r['url']} | {r['subset']}: {', '.join(map(str, r['ids']))} | "
              f"{'<= ' if r['max'] else ''}{_mb(r['bytes'])} |")
    tot = sum(r["bytes"] for r in rows)
    print(f"\ntotal planned download (upper bound): {_mb(tot)}")
    for n, s in FETCH_ONLY.items():
        print(f"fetch-only, not in fetch-all: {n}  {s['licence']}  {s['urls'][0]}")


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    dry = "--dry-run" in a
    a = [x for x in a if x != "--dry-run"]
    cmd = a[0] if a else ("dry-run" if dry else "")
    names = a[1:] or None
    if cmd in ("dry-run", "fetch-all", "fetch") and dry:
        print_table(dry_run(names if cmd != "dry-run" else names))
    elif cmd == "fetch-all":
        for p in fetch_all():
            print("fetched", p)
    elif cmd == "fetch" and names:
        print(fetch(names[0]))
    elif cmd == "items" and names:
        for it in items(names[0]):
            print(it["id"], it["audio"], sorted(it["truth"]))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
