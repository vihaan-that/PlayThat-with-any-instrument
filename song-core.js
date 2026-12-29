// song-core.js: pure helpers for Piano Coach song lessons (no DOM, no imports).
// Sets globalThis.SongCore. Data contract: docs/superpowers/contracts/result-v2.md
(function () {
  "use strict";

  // ------------------------------------------------------------ pitch / chord names
  const LETTER = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
  const SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];
  const mod12 = (n) => ((n % 12) + 12) % 12;

  function pcOf(name) {
    const m = /^([A-Ga-g])([#b♯♭]*)/.exec(String(name || "").trim());
    if (!m) return null;
    let pc = LETTER[m[1].toUpperCase()];
    for (const ch of m[2]) pc += ch === "#" || ch === "♯" ? 1 : -1;
    return mod12(pc);
  }

  function parseKey(key) {
    const parts = String(key || "").trim().split(/\s+/);
    const tonic = pcOf(parts[0]);
    if (tonic === null) return null;
    return { tonic, minor: /^min/i.test(parts[1] || "") };
  }

  const HARTE = { maj: "", min: "m", min7: "m7", maj7: "maj7", hdim7: "m7b5", min6: "m6", maj6: "6", min9: "m9", maj9: "maj9" };
  const CHORD_RE = /^([A-G][#b]?)(.*?)(?:\/[^/]+)?$/;

  // Port of tests/metrics.py parse_chord -> {root, kind, ext} | null
  function parseChord(name) {
    name = String(name == null ? "" : name).trim();
    if (name === "N" || name === "X" || name === "") return null;
    if (name.includes(":")) {
      const i = name.indexOf(":");
      let q = name.slice(i + 1).split("/")[0];
      name = name.slice(0, i) + (q in HARTE ? HARTE[q] : q);
    }
    const m = CHORD_RE.exec(name);
    if (!m) return null;
    const root = pcOf(m[1]), s = m[2];
    const st = (...p) => p.some((x) => s.startsWith(x));
    if (st("maj", "M")) return { root, kind: "maj", ext: "maj" + s.replace(/^[majM]+/, "") };
    if (st("m7b5", "ø")) return { root, kind: "dim", ext: "ø7" };
    if (st("dim", "°")) return { root, kind: "dim", ext: s.includes("7") ? "7" : "" };
    if (st("min", "m")) return { root, kind: "min", ext: s.startsWith("min") ? s.slice(3) : s.slice(1) };
    if (st("sus")) return { root, kind: "sus", ext: s };
    if (st("5")) return { root, kind: "pow", ext: "5" };
    return { root, kind: "maj", ext: s };
  }

  const ROM_MAJ = ["I", "bII", "II", "bIII", "III", "IV", "bV", "V", "bVI", "VI", "bVII", "VII"];
  const ROM_MIN = ["I", "bII", "II", "III", "#III", "IV", "bV", "V", "VI", "#VI", "VII", "#VII"];

  function roman(name, key) {
    const k = parseKey(key);
    const p = parseChord(name);
    if (!p) return "N";
    if (!k) return String(name);
    let deg = (k.minor ? ROM_MIN : ROM_MAJ)[mod12(p.root - k.tonic)];
    if (p.kind === "min" || p.kind === "dim") deg = deg.toLowerCase();
    return deg + (p.kind === "dim" && p.ext !== "ø7" ? "°" : "") + p.ext;
  }

  const FLAT_MAJOR = new Set([5, 10, 3, 8, 1, 6]);   // F Bb Eb Ab Db Gb
  const FLAT_MINOR = new Set([2, 7, 0, 5, 10, 3]);   // Dm Gm Cm Fm Bbm Ebm
  const keyUsesFlats = (k) => !!k && (k.minor ? FLAT_MINOR : FLAT_MAJOR).has(k.tonic);

  function transposeKey(key, semis) {
    const k = parseKey(key);
    if (!k) return key;
    const names = keyUsesFlats({ tonic: mod12(k.tonic + semis), minor: k.minor }) ? FLAT_NAMES : SHARP_NAMES;
    return names[mod12(k.tonic + semis)] + (k.minor ? " minor" : " major");
  }

  // Spell notes with flats when the (transposed) key is a flat key. Without a key,
  // flats are used only if the input name itself uses a flat root.
  function transposeChord(name, semis, key) {
    name = String(name == null ? "" : name);
    const m = /^([A-G][#b]?)(.*?)(?:\/([A-G][#b]?))?$/.exec(name.trim());
    if (!m || !semis && !key) return name;
    let flats;
    const k = parseKey(key);
    if (k) flats = keyUsesFlats({ tonic: mod12(k.tonic + semis), minor: k.minor });
    else flats = m[1].includes("b");
    const names = flats ? FLAT_NAMES : SHARP_NAMES;
    const sp = (n) => names[mod12(pcOf(n) + semis)];
    return sp(m[1]) + m[2] + (m[3] ? "/" + sp(m[3]) : "");
  }

  const MAJOR_DEG = { 0: 1, 2: 2, 4: 3, 5: 4, 7: 5, 9: 6, 11: 7 };
  const MINOR_DEG = { 0: 1, 2: 2, 3: 3, 5: 4, 7: 5, 8: 6, 10: 7 };
  function scaleDegree(p, key) {
    const k = parseKey(key) || { tonic: 0, minor: false };
    const d = (k.minor ? MINOR_DEG : MAJOR_DEG)[mod12(p - k.tonic)];
    return d ? { deg: d, inKey: true } : { deg: null, inKey: false };
  }

  // ------------------------------------------------------------ key estimation
  const KK_MAJ = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
  const KK_MIN = [6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];
  const KEY_MAJ = FLAT_NAMES, KEY_MIN = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"];

  function corr(a, b) {
    const n = a.length, ma = a.reduce((x, y) => x + y, 0) / n, mb = b.reduce((x, y) => x + y, 0) / n;
    let s = 0, va = 0, vb = 0;
    for (let i = 0; i < n; i++) { s += (a[i] - ma) * (b[i] - mb); va += (a[i] - ma) ** 2; vb += (b[i] - mb) ** 2; }
    return va && vb ? s / Math.sqrt(va * vb) : 0;
  }

  function estimateKey(notes) {
    const h = new Array(12).fill(0);
    for (const n of notes || []) h[mod12(n.p)] += Math.max(n.d || 0, 0.05);
    if (!h.some((x) => x > 0)) return { key: "C major", conf: 0 };
    let best = null;
    for (let t = 0; t < 12; t++) {
      const rot = h.map((_, i) => h[mod12(i + t)]);
      for (const minor of [false, true]) {
        const r = corr(rot, minor ? KK_MIN : KK_MAJ);
        if (!best || r > best.r) best = { r, t, minor };
      }
    }
    return { key: (best.minor ? KEY_MIN : KEY_MAJ)[best.t] + (best.minor ? " minor" : " major"), conf: Math.max(0, best.r) };
  }

  // ------------------------------------------------------------ normalize
  const bpbOf = (meter) => {
    const v = meter && typeof meter === "object" ? meter.beats_per_bar : meter;
    return Number.isFinite(+v) && +v > 0 ? Math.round(+v) : 4;
  };

  function meterObj(meter) {
    if (meter && typeof meter === "object") {
      const bpb = bpbOf(meter);
      return { compound: false, label: meter.compound ? `${bpb * 3}/8` : `${bpb}/4`, conf: 1, ...meter, beats_per_bar: bpb };
    }
    const bpb = bpbOf(meter);
    return { beats_per_bar: bpb, compound: false, label: `${bpb}/4`, conf: 1 };
  }

  function downbeatsFrom(beats, bpb, start) {
    const out = [];
    for (let i = start || 0; i < beats.length; i += bpb) out.push(beats[i]);
    return out;
  }

  const clone = (o) => (typeof structuredClone === "function" ? structuredClone(o) : JSON.parse(JSON.stringify(o)));

  // Returns a new object; never mutates the input. Opens old saved results.
  function normalizeResult(res) {
    const r = clone(res || {});
    r.layers = r.layers || {};
    r.chords = r.chords || [];
    r.beats = r.beats || [];
    r.meter = meterObj(r.meter);
    if (!Array.isArray(r.downbeats) || !r.downbeats.length) r.downbeats = downbeatsFrom(r.beats, r.meter.beats_per_bar);
    if (!r.key) {
      const e = estimateKey([...((r.layers.melody || {}).notes || []), ...((r.layers.bass || {}).notes || [])]);
      r.key = e.key;
      if (r.key_confidence == null) r.key_confidence = e.conf;
    }
    r.sections = r.sections || [];
    r.words = r.words || [];
    r.lines = r.lines || [];
    if (r.lyrics == null) r.lyrics = r.words.length > 0;
    return r;
  }

  // ------------------------------------------------------------ bars
  // Chord sounding at time t (50 ms tolerance either side of a boundary).
  function chordAt(chords, t) {
    return (chords || []).find((c) => c.t <= t + 0.05 && t + 0.05 < c.t + c.d) || null;
  }

  function bars(res) {
    const r = normalizeResult(res);
    const db = r.downbeats, bpb = r.meter.beats_per_bar;
    const out = [];
    for (let i = 0; i < db.length; i++) {
      let d;
      if (i + 1 < db.length) d = db[i + 1] - db[i];
      else if (i > 0) d = db[i] - db[i - 1];
      else d = r.tempo ? (bpb * 60) / r.tempo : 2;
      const c = chordAt(r.chords, db[i]);
      const chord = c ? c.name : "N";
      out.push({ t: db[i], d, chord, roman: roman(chord, r.key) });
    }
    return out;
  }

  // ------------------------------------------------------------ left hand
  const SEVENTH = { 7: 10, maj7: 11 };
  function chordTones(name) {
    const p = parseChord(name);
    if (!p) return null;
    let iv;
    if (p.kind === "min") iv = [0, 3, 7];
    else if (p.kind === "dim") iv = [0, 3, 6];
    else if (p.kind === "pow") iv = [0, 7];
    else if (p.kind === "sus") iv = p.ext.startsWith("sus2") ? [0, 2, 7] : [0, 5, 7];
    else if (p.ext.startsWith("aug")) iv = [0, 4, 8];
    else iv = [0, 4, 7];
    if (p.kind === "dim" && p.ext === "ø7") iv.push(10);
    else if (p.kind === "dim" && p.ext === "7") iv.push(9);
    else if (p.ext.startsWith("maj7")) iv.push(11);
    else if (/^(7|9|11|13)/.test(p.ext) || (p.kind === "min" && /^(7|9|11|13)/.test(p.ext))) iv.push(10);
    const bm = /\/([A-G][#b]?)\s*$/.exec(String(name));
    return { root: p.root, bass: bm ? pcOf(bm[1]) : p.root, iv };
  }

  const BASS_BASE = 36, CHORD_BASE = 48;   // C2, C3

  function leftHand(barList, style, meter) {
    const bpb = bpbOf(meter), out = [];
    const add = (t, d, p, a) => out.push({ t, d, p, a, h: "l" });
    for (const b of barList || []) {
      const ct = chordTones(b.chord);
      if (!ct) continue;
      const beat = b.d / bpb;
      const bassP = BASS_BASE + ct.bass;
      const chordP = ct.iv.map((i) => CHORD_BASE + ct.root + i);   // ascending from the root
      if (style === "block") {
        for (const p of chordP) add(b.t, b.d * 0.95, p, 0.55);
      } else if (style === "broken") {
        const seq = [chordP[0], chordP[2] != null ? chordP[2] : chordP[1] , chordP[1], chordP[2] != null ? chordP[2] : chordP[1]];
        const steps = bpb * 2, h = beat / 2;
        for (let s = 0; s < steps; s++) add(b.t + s * h, h * 0.95, s === 0 ? bassP : seq[s % 4], s === 0 ? 0.6 : 0.5);
      } else { // bass-chord (default)
        add(b.t, beat * 0.95, bassP, 0.6);
        for (let k = 1; k < bpb; k++) for (const p of chordP) add(b.t + k * beat, beat * 0.9, p, 0.5);
      }
    }
    return out;
  }

  // ------------------------------------------------------------ arrangement
  const melodyNotes = (r) => ((r.layers.melody || {}).notes || []);
  const byTime = (a, b) => a.t - b.t || a.p - b.p;

  function arrangement(res, opts) {
    opts = opts || {};
    // One cover engine: when arrange.js is loaded it owns the arrangement (legacy LH styles included).
    const A = globalThis.Arrange;
    if (A && typeof A.cover === "function") return A.cover(res, opts).notes;
    const tr = opts.transpose || 0;
    let r = normalizeResult(res);
    if (opts.chordEdits && Object.keys(opts.chordEdits).length) r = applyOverrides(r, { chords: opts.chordEdits });
    const bs = bars(r).map((b) => ({ ...b, chord: transposeChord(b.chord, tr, r.key) }));
    const rh = melodyNotes(r).map((n) => ({ ...n, p: n.p + tr, h: "r" }));
    const lh = leftHand(bs, opts.style || "bass-chord", r.meter);
    return [...rh, ...lh].sort(byTime);
  }

  // ------------------------------------------------------------ MIDI
  const PPQ = 480;
  function vlq(n) {
    const bytes = [n & 0x7f];
    while ((n >>= 7) > 0) bytes.unshift((n & 0x7f) | 0x80);
    return bytes;
  }
  const u32 = (n) => [(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255];
  const u16 = (n) => [(n >>> 8) & 255, n & 255];
  const ascii = (s) => Array.from(s, (c) => c.charCodeAt(0));

  function trackBytes(events) {
    // events: [{tick, order, bytes}] sorted by tick (offs before ons at the same tick)
    events.sort((a, b) => a.tick - b.tick || a.order - b.order);
    const body = [];
    let last = 0;
    for (const e of events) { body.push(...vlq(e.tick - last), ...e.bytes); last = e.tick; }
    body.push(0, 0xff, 0x2f, 0);
    return [...ascii("MTrk"), ...u32(body.length), ...body];
  }

  // tracks: [{name, notes:[{t,d,p,a}], program?, drums?, channel?}]. Format 1, 480 PPQ: a tempo/meter
  // track first, then one track per entry. Drums (drums:true or name "drums") go on channel 10 (index 9).
  // opts.t0: time (s) that maps to tick 0. opts.metaInFirst: no separate tempo track (legacy toMidi).
  function toMultitrackMidi(tracks, tempo, meter, opts) {
    opts = opts || {};
    const t0 = opts.t0 || 0;
    const bpm = tempo > 0 ? tempo : 100;
    const m = meterObj(meter);
    const tick = (s) => Math.max(0, Math.round(((s - t0) * bpm / 60) * PPQ));
    const nameEv = (name) => { const nm = ascii(name); return { tick: 0, order: 0, bytes: [0xff, 0x03, nm.length, ...nm] }; };
    const metaEv = () => {
      const us = Math.round(60000000 / bpm);
      const nn = m.compound ? m.beats_per_bar * 3 : m.beats_per_bar, dd = m.compound ? 3 : 2;
      return [
        { tick: 0, order: 0, bytes: [0xff, 0x51, 3, (us >> 16) & 255, (us >> 8) & 255, us & 255] },
        { tick: 0, order: 0, bytes: [0xff, 0x58, 4, nn, dd, m.compound ? 36 : 24, 8] },
      ];
    };
    let nextCh = 0;
    const out = [];
    if (!opts.metaInFirst) out.push(trackBytes([nameEv("Tempo"), ...metaEv()]));
    (tracks || []).forEach((t, i) => {
      const drums = !!t.drums || /^drums?$/i.test(t.name || "");
      let ch = t.channel;
      if (ch == null) {
        if (drums) ch = 9;
        else { if (nextCh === 9) nextCh++; ch = nextCh++ & 15; }
      }
      const ev = [nameEv(t.name || "Track " + (i + 1))];
      if (opts.metaInFirst && i === 0) ev.push(...metaEv());
      if (!drums) ev.push({ tick: 0, order: 0, bytes: [0xc0 | ch, Math.max(0, Math.min(127, t.program | 0))] });
      for (const n of t.notes || []) {
        const p = Math.max(0, Math.min(127, Math.round(n.p)));
        const v = Math.max(1, Math.min(127, Math.round((n.a == null ? 0.7 : n.a) * 127)));
        const on = tick(n.t), off = Math.max(on + 1, tick(n.t + n.d));
        ev.push({ tick: on, order: 1, bytes: [0x90 | ch, p, v] });
        ev.push({ tick: off, order: 0, bytes: [0x80 | ch, p, 0] });
      }
      out.push(trackBytes(ev));
    });
    return new Uint8Array([
      ...ascii("MThd"), ...u32(6), ...u16(1), ...u16(out.length), ...u16(PPQ), ...out.flat(),
    ]);
  }

  // Two-hand piano file (notes carry h: "r" | "l"); a thin wrapper over toMultitrackMidi.
  function toMidi(notes, tempo, meter, t0) {
    const hand = (h) => (notes || []).filter((n) => (n.h === "l" ? "l" : "r") === h);
    return toMultitrackMidi(
      [{ name: "Right hand", notes: hand("r"), program: 0, channel: 0 }, { name: "Left hand", notes: hand("l"), program: 0, channel: 1 }],
      tempo, meter, { t0, metaInFirst: true });
  }

  // ------------------------------------------------------------ sing-along
  function singAlongModel(res, transpose) {
    const r = normalizeResult(res), tr = transpose || 0;
    const notes = melodyNotes(r).map((n) => ({ ...n, p: n.p + tr }));
    const words = (r.words || []).map((w) => {
      let bi = -1, bd = 0.3 + 1e-9;
      notes.forEach((n, i) => { const d = Math.abs(n.t - w.t); if (d < bd) { bd = d; bi = i; } });
      return { ...w, note: bi >= 0 ? bi : null, p: bi >= 0 ? notes[bi].p : null };
    });
    return { notes, words, lines: r.lines || [] };
  }

  // ------------------------------------------------------------ overrides
  const SCALAR_KEYS = ["style", "key", "tonic_hz", "raga", "tala", "instrument", "cover", "notation", "tolerance"];
  const has = (v) => v !== undefined && v !== null && !(typeof v === "object" && !Array.isArray(v) && !Object.keys(v).length) && !(Array.isArray(v) && !v.length);

  function applyOverrides(res, overrides) {
    const ov = overrides === undefined ? (res || {}).overrides : overrides;
    if (!ov || typeof ov !== "object") return res;
    const keys = Object.keys(ov).filter((k) => has(ov[k]) &&
      (SCALAR_KEYS.includes(k) || ["meter", "chords", "sections", "melodyEdits", "vocal", "words"].includes(k)));
    if (!keys.length) return res;
    const r = normalizeResult(res);
    if (res && res.overrides !== undefined) r.overrides = clone(res.overrides);
    const done = [];

    if (has(ov.meter)) {
      const old = r.downbeats[0], beats = r.beats;
      r.meter = meterObj(ov.meter);
      let s = 0, bd = Infinity;
      beats.forEach((b, i) => { if (Math.abs(b - old) < bd) { bd = Math.abs(b - old); s = i; } });
      r.downbeats = downbeatsFrom(beats, r.meter.beats_per_bar, s);
      done.push("meter");
    }
    for (const k of SCALAR_KEYS) if (has(ov[k])) { r[k] = clone(ov[k]); done.push(k); }
    if (has(ov.sections)) { r.sections = clone(ov.sections); done.push("sections"); }
    if (has(ov.words)) { r.words = clone(ov.words); r.lyrics = r.words.length > 0; done.push("words"); }
    if (has(ov.chords)) {
      const bs = bars(r);
      for (const [idx, name] of Object.entries(ov.chords)) {
        const b = bs[+idx];
        if (!b) continue;
        const end = b.t + b.d, next = [];
        for (const c of r.chords) {
          const ce = c.t + c.d;
          if (ce <= b.t + 1e-6 || c.t >= end - 1e-6) { next.push(c); continue; }
          if (c.t < b.t - 1e-6) next.push({ ...c, d: b.t - c.t });
          if (ce > end + 1e-6) next.push({ ...c, t: end, d: ce - end });
        }
        next.push({ t: b.t, d: b.d, name, conf: 1 });
        r.chords = next.sort((a, c) => a.t - c.t);
      }
      done.push("chords");
    }
    if (has(ov.melodyEdits)) {
      const layer = r.layers.melody || (r.layers.melody = { label: "Vocal melody", notes: [] });
      const ns = layer.notes;
      const find = (e) => ns.findIndex((n) => n.p === e.p && Math.abs(n.t - e.t) < 0.05);
      for (const e of ov.melodyEdits) {
        if (e.op === "add") ns.push({ t: e.t, d: e.d == null ? 0.5 : e.d, p: e.p, a: e.a == null ? 0.8 : e.a, h: e.h || "r" });
        else if (e.op === "del") { const i = find(e); if (i >= 0) ns.splice(i, 1); }
        else if (e.op === "move") {
          const i = find(e);
          if (i >= 0) { if (e.t2 != null) ns[i].t = e.t2; if (e.p2 != null) ns[i].p = e.p2; if (e.d2 != null) ns[i].d = e.d2; }
        }
      }
      ns.sort(byTime);
      done.push("melodyEdits");
    }
    if (has(ov.vocal)) {
      for (const [i, type] of Object.entries(ov.vocal)) if (r.sections[+i]) r.sections[+i].vocal = type;
      done.push("vocal");
    }
    r.overridden = done;
    return r;
  }

  globalThis.SongCore = {
    normalizeResult, roman, transposeChord, transposeKey, scaleDegree, bars, chordAt, estimateKey,
    leftHand, arrangement, toMidi, toMultitrackMidi, singAlongModel, applyOverrides, parseChord, chordTones,
  };
})();
