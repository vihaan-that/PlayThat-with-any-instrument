// Instrument targets, fit-to-instrument and notation (spec Revision 4; no practice scoring, Revision 6).
// Sets globalThis.Instruments. Pure. Needs globalThis.SongCore and globalThis.Difficulty;
// the keyboard target delegates to globalThis.Arrange.cover(res, {level}) -> {notes, sectionStyles}.
(function () {
  "use strict";
  const mod12 = (n) => ((n % 12) + 12) % 12;
  const SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];
  const pitchOf = (n) => (typeof n === "number" ? n : n.p);
  const SC = () => globalThis.SongCore;
  const DF = () => globalThis.Difficulty;

  // ------------------------------------------------------------ harmonica (C Richter)
  const HARP = {
    blow: [60, 64, 67, 72, 76, 79, 84, 88, 91, 96],        // holes 1-10
    draw: [62, 67, 71, 74, 77, 81, 83, 86, 89, 93],
    drawBends: { 1: 1, 2: 2, 3: 3, 4: 1, 6: 1 },            // hole -> number of semitone bends
    blowBends: { 8: 1, 9: 1, 10: 2 },
  };
  // Spec Revision 4 lists the hole-6 draw bend as "G flat"; draw 6 is A (81) and its only
  // bend is a semitone down (A flat, 80), so that is what is generated here.

  function harmonicaTable(layout = HARP) {
    const out = [];
    for (let h = 1; h <= 10; h++) {
      out.push({ hole: h, action: "blow", bend: 0, p: layout.blow[h - 1] });
      out.push({ hole: h, action: "draw", bend: 0, p: layout.draw[h - 1] });
    }
    const add = (action, bends, base) => {
      for (const h of Object.keys(bends).map(Number)) {
        for (let b = 1; b <= bends[h]; b++) out.push({ hole: h, action, bend: b, p: base[h - 1] - b });
      }
    };
    add("draw", layout.drawBends, layout.draw);
    add("blow", layout.blowBends, layout.blow);
    // tidy order: draw bends then blow bends, each by hole
    const body = out.filter((e) => e.bend === 0), bends = out.filter((e) => e.bend > 0);
    bends.sort((a, b) => (a.action === b.action ? a.hole - b.hole || a.bend - b.bend : a.action === "draw" ? -1 : 1));
    return [...body, ...bends];
  }
  const HTABLE = harmonicaTable();
  const HRANGE = [60, 96];

  function harmonicaText(e) {
    return (e.action === "draw" ? "-" : "") + e.hole + "'".repeat(e.bend);
  }
  function notateHarmonica(p, opts) {
    p -= (opts && opts.hkey) || 0;
    const hits = HTABLE.filter((e) => e.p === p);
    if (!hits.length) return { playable: false, why: p < HRANGE[0] || p > HRANGE[1] ? "out of range" : "needs overblow" };
    // prefer no bend, then blow over draw, then the smaller bend
    hits.sort((a, b) => a.bend - b.bend || (a.action === "blow" ? -1 : 1));
    const e = hits[0];
    return { playable: true, p, hole: e.hole, action: e.action, bend: e.bend, text: harmonicaText(e) };
  }

  // ------------------------------------------------------------ bansuri (Sa = C)
  const SARGAM = ["S", "r", "R", "g", "G", "m", "M", "P", "d", "D", "n", "N"];
  const WEST = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  // 6 holes, index 0 = nearest the mouth. 1 open, 0 covered, 0.5 half-hole.
  // Holes open from the far end upwards: P (all covered), D, N, S, R, G, m (all open).
  // Komal/tivra notes are half-holes (M, the F#, is an approximation: partly covering the last hole).
  const BANSURI_HOLES = [
    [0, 0, 0, 1, 1, 1],       // S
    [0, 0, 0.5, 1, 1, 1],     // r
    [0, 0, 1, 1, 1, 1],       // R
    [0, 0.5, 1, 1, 1, 1],     // g
    [0, 1, 1, 1, 1, 1],       // G
    [1, 1, 1, 1, 1, 1],       // m
    [1, 1, 1, 1, 1, 0.5],     // M
    [0, 0, 0, 0, 0, 0],       // P
    [0, 0, 0, 0, 0, 0.5],     // d
    [0, 0, 0, 0, 0, 1],       // D
    [0, 0, 0, 0, 0.5, 1],     // n
    [0, 0, 0, 0, 1, 1],       // N
  ];
  function notateBansuri(p, opts) {
    const sa = opts && opts.sa != null ? opts.sa : profiles.bansuri.sa;
    const rel = p - 60 - sa, pc = mod12(rel), octave = Math.floor(rel / 12);
    const holes = BANSURI_HOLES[pc].slice();
    const sargam = SARGAM[pc];
    return {
      playable: true, p, sargam, octave, holes, halfHole: holes.includes(0.5), western: WEST[mod12(p)],
      text: sargam + (octave > 0 ? "'".repeat(octave) : octave < 0 ? ",".repeat(-octave) : ""),
    };
  }

  // ------------------------------------------------------------ keyboard
  const LETTER_IDX = { C: 0, D: 1, E: 2, F: 3, G: 4, A: 5, B: 6 };
  function notateKeyboard(p, opts) {
    const flats = !!(opts && opts.flats);
    const nm = (flats ? FLAT : SHARP)[mod12(p)], oct = Math.floor(p / 12) - 1;
    return { playable: true, p, name: nm + oct, text: nm + oct, staffPos: (oct - 4) * 7 + LETTER_IDX[nm[0]] };
  }

  // ------------------------------------------------------------ guitar
  const STRING_OPEN = { 6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64 };   // string 1 = high E
  const MAX_FRET = 19;

  function fingerings(p, capo, maxFret) {
    const out = [];
    for (const s of [1, 2, 3, 4, 5, 6]) {
      const fret = p - STRING_OPEN[s] - capo;
      if (fret >= 0 && fret <= maxFret - capo) out.push({ string: s, fret });
    }
    return out;
  }
  const fretCost = (f) => (f.fret === 0 ? 0 : 1 + 0.3 * f.fret);
  const moveCost = (prev, f) => (prev ? Math.abs(f.fret - prev.fret) + 0.7 * Math.abs(f.string - prev.string) : 0);

  function notateGuitar(p, opts) {
    const o = opts || {}, capo = o.capo || 0, prev = o.prev || null;
    const c = fingerings(p, capo, o.maxFret || MAX_FRET);
    if (!c.length) return { playable: false, why: "out of range" };
    let best = null;
    for (const f of c) {
      const cost = fretCost(f) + moveCost(prev, f);
      if (!best || cost < best.cost) best = { ...f, cost };
    }
    return { playable: true, p, string: best.string, fret: best.fret, text: `${best.string}:${best.fret}`, cost: best.cost };
  }

  // Lowest total cost over a sequence (fret distance + string changes, open strings preferred).
  function tab(seq, opts) {
    const o = opts || {}, capo = o.capo || 0;
    const ps = seq.map(pitchOf);
    const cands = ps.map((p) => fingerings(p, capo, o.maxFret || MAX_FRET));
    const best = [];   // best[i][k] = {cost, from}
    for (let i = 0; i < ps.length; i++) {
      best.push(cands[i].map((f, k) => {
        if (i === 0 || !best[i - 1].length) return { cost: fretCost(f), from: -1 };
        let m = null;
        cands[i - 1].forEach((g, j) => {
          const c = best[i - 1][j].cost + moveCost(g, f);
          if (!m || c < m.c) m = { c, j };
        });
        return { cost: m.c + fretCost(f), from: m.j };
      }));
    }
    const out = new Array(ps.length);
    let k = -1;
    for (let i = ps.length - 1; i >= 0; i--) {
      if (!cands[i].length) { out[i] = { playable: false, why: "out of range", p: ps[i] }; k = -1; continue; }
      if (k < 0 || k >= cands[i].length) {
        k = best[i].reduce((a, b, j) => (b.cost < best[i][a].cost ? j : a), 0);
      }
      out[i] = { playable: true, p: ps[i], string: cands[i][k].string, fret: cands[i][k].fret };
      k = best[i][k].from;
    }
    return out;
  }

  // Open chord shapes (shared with the difficulty measure)
  const chordInfo = (name) => DF().chordInfo(name);

  // ------------------------------------------------------------ profiles
  const profiles = {
    keyboard: { id: "keyboard", label: "Keyboard (Casio CTK-7300IN)", range: [36, 96], pitchBend: true },
    guitar: { id: "guitar", label: "Guitar", tuning: [40, 45, 50, 55, 59, 64], capo: 0, maxCapo: 7, frets: MAX_FRET, range: [40, 83] },
    bansuri: { id: "bansuri", label: "Bansuri (C)", sa: 0, range: [55, 79] },
    harmonica: { id: "harmonica", label: "Harmonica (C Richter)", key: 0, range: HRANGE, layout: HARP, overblows: false,
      positions: { 1: "1st (C major)", 2: "2nd (G, cross harp)", 3: "3rd (D minor)" } },
    voice: { id: "voice", label: "Voice", range: [45, 64], presets: { low: [45, 64], high: [57, 76] } },
  };

  function notate(note, target, opts) {
    const p = pitchOf(note);
    switch (target) {
      case "keyboard": return notateKeyboard(p, opts);
      case "guitar": return notateGuitar(p, opts);
      case "bansuri": return notateBansuri(p, opts);
      case "harmonica": return notateHarmonica(p, opts);
      case "voice": { const n = notateKeyboard(p, opts); return { ...n, text: n.name }; }
      default: throw new Error("unknown target " + target);
    }
  }

  // ------------------------------------------------------------ range folding
  // Out-of-range notes are folded by octaves and marked, never dropped.
  function foldToRange(items, range) {
    const [lo, hi] = range;
    return items.map((it) => {
      const isNum = typeof it === "number", p0 = pitchOf(it);
      let p = p0;
      if (hi - lo >= 11) { while (p < lo) p += 12; while (p > hi) p -= 12; }
      else p = Math.min(hi, Math.max(lo, p));
      const base = isNum ? {} : it;
      return p === p0 ? { ...base, p, folded: false } : { ...base, p, folded: true, origP: p0 };
    });
  }

  // ------------------------------------------------------------ fit
  const KEYRE = /^([A-Ga-g])([#b♯♭]?)\s*(m(?:in(?:or)?)?\b)?/;
  function keyInfo(key) {
    const m = KEYRE.exec(String(key || "C major").trim());
    if (!m) return { tonic: 0, minor: false };
    const base = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 }[m[1].toUpperCase()];
    const acc = m[2] === "#" || m[2] === "♯" ? 1 : m[2] ? -1 : 0;
    return { tonic: mod12(base + acc), minor: /min/i.test(key) || !!m[3] };
  }
  const signed = (n) => (n > 0 ? "+" + n : String(n));
  function closeness(T) {
    const m = mod12(T), sp = m <= 6 ? m : m - 12;
    return { sp, oct: (T - sp) / 12, pen: 0.6 * Math.abs(sp) + 0.2 * Math.abs((T - sp) / 12) };
  }

  // classify one pitch for a single-line target: {ok, folded, p}
  function placeNote(p, target, range) {
    if (target === "harmonica") {
      for (const off of [0, 12, -12, 24, -24]) {
        const x = notateHarmonica(p + off);
        if (x.playable) return { ok: true, folded: off !== 0, p: p + off, bend: x.bend };
      }
      return { ok: false, folded: true, p: foldToRange([p], range)[0].p };
    }
    if (p >= range[0] && p <= range[1]) return { ok: true, folded: false, p };
    return { ok: false, folded: true, p: foldToRange([p], range)[0].p };
  }

  function fitMono(ps, target, opts) {
    const prof = profiles[target], range = opts.range || prof.range;
    const key = opts.key || SC().estimateKey(ps.map((p) => ({ p, d: 1 }))).key;
    const kinfo = keyInfo(key), sa = opts.sa != null ? opts.sa : prof.sa || 0;
    const n = ps.length || 1;
    const byPc = new Map();
    for (let T = -24; T <= 24; T++) {
      let inRange = 0, folded = 0, native = 0, half = 0, bends = 0, unplayable = 0;
      for (const p0 of ps) {
        const pl = placeNote(p0 + T, target, range);
        if (pl.ok && !pl.folded) inRange++;
        else if (pl.ok) { folded++; }
        else { unplayable++; folded++; }
        if (target === "bansuri") { if (NATURAL.has(mod12(pl.p - sa))) native++; else half++; }
        if (target === "harmonica" && pl.ok && pl.bend > 0) bends++;
      }
      const share = ps.length ? inRange / n : 1;
      let score;
      if (target === "bansuri") score = 70 * share + 30 * (ps.length ? native / n : 1);
      else if (target === "harmonica") score = 70 * share + 30 * (1 - bends / n);
      else score = 100 * share;
      const c = closeness(T);
      score -= c.pen;
      const e = { shift: c.sp, octave: c.oct, total: T, score, inRange: share, folded, half, bends, unplayable };
      const pc = mod12(T), cur = byPc.get(pc);
      if (!cur || e.score > cur.score + 1e-9) byPc.set(pc, e);
    }
    const out = [...byPc.values()].sort((a, b) => b.score - a.score || Math.abs(a.shift) - Math.abs(b.shift));
    return out.slice(0, 3).map((e) => {
      const parts = [];
      if (!e.folded) parts.push(target === "harmonica" ? "all notes playable" : "all notes in range");
      else parts.push(`${e.folded} note${e.folded > 1 ? "s" : ""} octave-folded${e.unplayable ? ` (${e.unplayable} need overblow)` : ""}`);
      if (target === "bansuri") parts.push(`${e.half} half-hole note${e.half === 1 ? "" : "s"}`);
      if (target === "harmonica") {
        parts.push(`${e.bends} bend${e.bends === 1 ? "" : "s"}`);
        const tonic = mod12(kinfo.tonic + e.total), pos = profiles.harmonica.positions[{ 0: 1, 7: 2, 2: 3 }[tonic]];
        if (pos) parts.push(pos);
      }
      const oct = e.octave ? ` (${signed(e.octave)} octave${Math.abs(e.octave) > 1 ? "s" : ""})` : "";
      return {
        shift: e.shift, octave: e.octave, total: e.total, score: Math.round(e.score * 10) / 10,
        inRange: e.inRange, folded: e.folded, why: `${signed(e.shift)}${oct}: ${parts.join(", ")}`,
        ...(target === "bansuri" ? { halfHoles: e.half } : {}),
        ...(target === "harmonica" ? { bends: e.bends, position: (() => {
          const k = { 0: 1, 7: 2, 2: 3 }[mod12(kinfo.tonic + e.total)]; return k || null; })() } : {}),
      };
    });
  }
  const NATURAL = new Set([0, 2, 4, 5, 7, 9, 11]);

  function fitGuitar(chords, opts) {
    const names = (chords || []).filter((c) => c && c.name && c.name !== "N");
    const total = names.reduce((s, c) => s + (c.d || 1), 0) || 1;
    const out = [];
    for (let T = -11; T <= 11; T++) {
      for (let capo = 0; capo <= profiles.guitar.maxCapo; capo++) {
        let open = 0;
        const shapes = [];
        for (const c of names) {
          const sh = SC().transposeChord(c.name, T - capo);
          const info = chordInfo(sh);
          if (info && info.open) open += c.d || 1;
          if (!shapes.includes(sh)) shapes.push(sh);
        }
        const openShare = names.length ? open / total : 1;
        const pen = 15 * Math.abs(T) + capo;
        out.push({ shift: T, capo, shapes, openShare, score: 100 * openShare - pen });
      }
    }
    out.sort((a, b) => b.score - a.score || Math.abs(a.shift) - Math.abs(b.shift) || a.capo - b.capo);
    return out.slice(0, 3).map((e) => {
      const nOpen = e.shapes.filter((s) => { const i = chordInfo(s); return i && i.open; }).length;
      const how = e.capo ? `capo ${e.capo}` : "no capo";
      const key = e.shift ? `, ${signed(e.shift)} semitones from the original key` : ", original key";
      return {
        shift: e.shift, capo: e.capo, shapes: e.shapes, openShare: e.openShare,
        score: Math.round(e.score * 10) / 10,
        why: `${how}: ${e.shapes.join(" ")} shapes, ${nOpen} of ${e.shapes.length} open${key}`,
      };
    });
  }

  // fit(melody, chords, target, opts) -> top 3 [{shift, position?, capo?, score, why}]
  function fit(melody, chords, target, opts) {
    const o = opts || {};
    if (target === "guitar") return fitGuitar(chords, o);
    const ps = (melody || []).map(pitchOf);
    return fitMono(ps, target, o);
  }

  // ------------------------------------------------------------ beatbox (flutebox)
  // Drum-stem onset -> syllable by spectral centroid in Hz (given as input numbers).
  const GM_CENTROID = { 35: 100, 36: 100, 38: 1200, 40: 1200, 37: 1800, 39: 2000, 42: 7000, 44: 7000, 46: 6000, 49: 5000, 51: 6000 };
  function beatbox(onsets, opts) {
    const th = Object.assign({ kick: 500, snare: 1500, clap: 3500 }, (opts && opts.thresholds) || {});
    return (onsets || []).map((o) => {
      let c = o.centroid;
      if (c == null && o.p != null) c = GM_CENTROID[o.p] != null ? GM_CENTROID[o.p] : 1500;
      const syl = c < th.kick ? "B" : c < th.snare ? "K" : c < th.clap ? "Pf" : "ts";
      return { t: o.t, syl };
    });
  }

  // ------------------------------------------------------------ arrange
  const LEVEL_D = () => DF().levelToScore;
  const pickClosest = (cands, d) => {
    let best = null;
    for (const c of cands) {
      const dist = Math.abs(c.score - d);
      if (!best || dist < best.dist - 1e-9) best = { c, dist };
    }
    return best && best.c;
  };

  function moveNotes(notes, total, range) {
    return notes.map((n) => ({ ...n, p: n.p + total })).map((n) => {
      const f = foldToRange([n.p], range)[0];
      return f.folded ? { ...n, p: f.p, folded: true, origP: n.p } : n;
    });
  }
  function melodyOf(r) {
    return ((r.layers.melody || {}).notes || []).map((n) => ({ ...n }));
  }
  function totalShift(res, target, opts, notes) {
    if (typeof opts.shift === "number") return opts.shift + 12 * (opts.octave || 0);
    if (target === "keyboard") return 0;
    const best = fit(notes, SC().normalizeResult(res).chords, target, { key: res.key, range: opts.range })[0];
    return best ? best.total : 0;
  }

  // keyboard: Arrange.cover per level, plus thinner texture variants, clamped to the range
  function leadOnly(notes) {
    if (notes.some((n) => n.role === "melody")) return notes.filter((n) => n.role === "melody");
    const rh = notes.filter((n) => n.h !== "l");
    const top = new Map();
    for (const n of rh) { const k = n.t.toFixed(2); if (!top.has(k) || n.p > top.get(k).p) top.set(k, n); }
    return [...top.values()];
  }
  const VARIANTS = {
    full: (a) => a,
    rh: (a) => a.filter((n) => n.h !== "l"),
    lead: leadOnly,
    // harder: every note doubled an octave away (right hand up, left hand down)
    octaves: (a) => [...a, ...a.map((n) => ({ ...n, p: n.p + (n.h === "l" ? -12 : 12), doubled: true }))],
  };
  function keyboardCandidates(res, opts) {
    const o = opts || {}, range = o.range || profiles.keyboard.range, total = (o.shift || 0) + 12 * (o.octave || 0);
    const out = [], seen = new Set();
    for (const level of [1, 2, 3]) {
      const base = globalThis.Arrange.cover(res, { ...o, level });
      for (const [variant, f] of Object.entries(VARIANTS)) {
        const notes = moveNotes(f(base.notes), total, range);
        if (!notes.length) continue;
        const score = DF().score(notes, "keyboard").score;
        const key = score + "/" + notes.length;
        if (seen.has(key)) continue;   // same texture reached twice
        seen.add(key);
        out.push({ level, variant, score, notes, sectionStyles: base.sectionStyles });
      }
    }
    return out;
  }

  // ---- guitar
  const toneSets = { maj: [0, 4, 7], min: [0, 3, 7], dim: [0, 3, 6], sus: [0, 5, 7], pow: [0, 7] };
  function voicing(name) {
    const c = SC().parseChord(name);
    if (!c) return [];
    let tones = (toneSets[c.kind] || toneSets.maj).slice();
    if (c.kind === "sus" && c.ext.includes("sus2")) tones = [0, 2, 7];
    if (c.ext === "7") tones.push(c.kind === "dim" ? 9 : 10);
    else if (c.ext === "ø7") tones.push(10);
    else if (c.ext === "maj7") tones.push(11);
    let root = 40 + mod12(c.root - 40);   // lowest root on or above E2 (<= 51)
    const out = [root];
    for (const t of tones.slice(1)) out.push(root + t);
    out.push(root + 12, root + 12 + (tones[1] || 4));
    return out.filter((p) => p <= 76);
  }
  function barSlots(bpb) { return 2 * bpb; }
  function strumPattern(r, barList, bpb) {
    const slots = barSlots(bpb);
    const g = Object.entries(r.layers).filter(([k, v]) => /guitar/i.test(k) || /guitar/i.test(v.instrument || ""));
    const onsets = g.flatMap(([, v]) => v.notes || []).map((n) => n.t);
    if (onsets.length && barList.length) {
      const hits = new Array(slots).fill(0);
      for (const b of barList) {
        const seen = new Set();
        for (const t of onsets) {
          if (t >= b.t - 0.02 && t < b.t + b.d - 0.02) seen.add(Math.min(slots - 1, Math.round(((t - b.t) / b.d) * slots)));
        }
        for (const s of seen) hits[s]++;
      }
      const act = hits.map((h) => h / barList.length >= 0.4);
      if (act.some(Boolean)) { act[0] = true; return act; }
    }
    // default: D . D U . U D U  (down on beats, up on the "and" of the even beats)
    return Array.from({ length: slots }, (_, s) => s % 2 === 0 || (s % 4 === 3));
  }

  function guitarBuild(res, opts, level, simple) {
    const r = SC().normalizeResult(res), o = opts || {};
    const T = (o.shift || 0) + 12 * (o.octave || 0), capo = o.capo || 0, bpb = r.meter.beats_per_bar;
    const barList = SC().bars(r);
    const chords = r.chords.filter((c) => c.name !== "N").map((c) => {
      const shape = SC().transposeChord(c.name, T - capo), info = chordInfo(shape);
      return { t: c.t, d: c.d, name: SC().transposeChord(c.name, T), shape, open: !!(info && info.open) };
    });
    const chordAtBar = (t) => chords.find((c) => c.t <= t + 0.05 && t + 0.05 < c.t + c.d);
    const slots = barSlots(bpb);
    const out = { chords, notes: [], strum: [] };
    const barSec = barList.length ? barList[0].d : (bpb * 60) / (r.tempo || 100);
    out.barSec = barSec;
    let pat = strumPattern(r, barList, bpb);
    if (simple) pat = pat.map((on, s) => on && s % 2 === 0 && (s % 4 === 0));   // down-strums on beats 1,3 only
    if (level === 1) {
      for (const b of barList) {
        const c = chordAtBar(b.t);
        if (!c) continue;
        const v = voicing(c.name), step = b.d / slots;
        pat.forEach((on, s) => {
          if (!on) return;
          const dir = s % 2 === 0 ? "D" : "U", t = b.t + s * step;
          out.strum.push({ t, dir, d: step, chord: c.shape });
          v.forEach((p, i) => out.notes.push({ t: t + i * 0.005, d: step * 1.8, p, a: dir === "D" ? 0.6 : 0.45, role: "strum" }));
        });
      }
    } else if (level === 2) {
      const idx = [0, 2, 3, 2, 1, 2, 3, 2];
      for (const b of barList) {
        const c = chordAtBar(b.t);
        if (!c) continue;
        const v = voicing(c.name), step = b.d / slots;
        for (let s = 0; s < slots; s++) out.notes.push({ t: b.t + s * step, d: step * 1.8, p: v[idx[s % 8] % v.length], a: s === 0 ? 0.65 : 0.5, role: "arp" });
      }
    } else {
      const range = [40 + capo, 83];
      const mel = moveNotes(melodyOf(r), T, range).map((n) => ({ ...n, role: "melody" }));
      const bass = [];
      for (const b of barList) {
        const c = chordAtBar(b.t);
        if (!c) continue;
        const root = voicing(c.name)[0];
        for (let k = 0; k < bpb; k += 2) bass.push({ t: b.t + (k * b.d) / bpb, d: (2 * b.d) / bpb, p: root, a: 0.6, role: "bass" });
      }
      for (const group of [mel, bass]) {
        const sorted = group.sort((a, b) => a.t - b.t);
        const tb = tab(sorted, { capo });
        sorted.forEach((n, i) => { if (tb[i].playable) { n.string = tb[i].string; n.fret = tb[i].fret; } });
      }
      out.notes = [...mel, ...bass].filter((n) => n.string != null).sort((a, b) => a.t - b.t);
    }
    // strums and arpeggios are shown as shapes; only level 3 (single notes) carries tab fingering
    return out;
  }
  function guitarCandidates(res, opts) {
    return [1, 2, 3].map((level) => {
      const a = guitarBuild(res, opts, level, false);
      return { level, score: DF().score(a, "guitar", { barSec: a.barSec }).score, ...a };
    });
  }

  // ---- bansuri / harmonica / voice: the melody only, thinned by level
  const MIN_GAP = { 1: 1.0, 2: 0.4, 3: 0 };
  function thin(notes, gap) {
    if (!gap) return notes;
    const out = [];
    for (const n of notes.slice().sort((a, b) => a.t - b.t)) {
      const last = out[out.length - 1];
      if (last && n.t - last.t < gap) { last.d = Math.max(last.d, n.t + n.d - last.t); continue; }
      out.push({ ...n });
    }
    return out;
  }
  function snapNative(notes, target, sa) {
    if (target === "voice") return notes;
    return notes.map((n) => {
      const bad = target === "bansuri" ? !NATURAL.has(mod12(n.p - sa)) : (notateHarmonica(n.p).bend > 0 || notateHarmonica(n.p).playable === false);
      if (!bad) return n;
      for (const dp of [-1, 1, -2, 2]) {
        const q = n.p + dp, ok = target === "bansuri" ? NATURAL.has(mod12(q - sa)) : (notateHarmonica(q).playable && notateHarmonica(q).bend === 0);
        if (ok) return { ...n, p: q, snapped: true };
      }
      return n;
    });
  }
  function monoCandidates(res, target, opts) {
    const o = opts || {}, prof = profiles[target], range = o.range || prof.range;
    const raw = melodyOf(SC().normalizeResult(res));
    const total = totalShift(res, target, o, raw);
    let moved;
    if (target === "harmonica") {
      moved = raw.map((n) => {
        const pl = placeNote(n.p + total, target, range);
        return pl.folded ? { ...n, p: pl.p, folded: true, origP: n.p + total } : { ...n, p: n.p + total };
      });
    } else moved = moveNotes(raw, total, range);
    const sa = o.sa != null ? o.sa : prof.sa || 0;
    return [1, 2, 3].map((level) => {
      let notes = thin(moved, MIN_GAP[level]);
      if (level < 3) notes = snapNative(notes, target, sa);
      return { level, notes, shift: total, score: DF().score(notes, target, { sa }).score };
    });
  }

  function candidates(res, target, opts) {
    if (target === "keyboard") return keyboardCandidates(res, opts);
    if (target === "guitar") return guitarCandidates(res, opts);
    return monoCandidates(res, target, opts);
  }

  // arrange(res, target, opts) -> {notes, chords?, strum?, beatbox?, score, level}
  // opts.difficulty (0..100) picks the candidate whose measured score is closest;
  // opts.level (1|2|3) is the named preset (20/50/80) used when no difficulty is given.
  function arrange(res, target, opts) {
    const o = opts || {};
    if (!profiles[target]) throw new Error("unknown target " + target);
    let pick;
    if (typeof o.difficulty === "number" && target === "keyboard") {
      pick = pickClosest(candidates(res, target, o), o.difficulty);
    } else if (typeof o.difficulty === "number") {
      // the instrument's own levels, in order of difficulty: d maps to the nearest preset (20/50/80)
      const level = DF().scoreToLevel(o.difficulty);
      pick = candidates(res, target, o).find((c) => c.level === level);
    } else if (target === "keyboard") {
      const level = o.level || 2;
      const range = o.range || profiles.keyboard.range, total = (o.shift || 0) + 12 * (o.octave || 0);
      const base = globalThis.Arrange.cover(res, { ...o, level });
      const notes = moveNotes(base.notes, total, range);
      pick = { level, notes, sectionStyles: base.sectionStyles, score: DF().score(notes, "keyboard").score };
    } else if (target === "guitar") {
      const level = o.level || 1, a = guitarBuild(res, o, level, false);
      pick = { level, ...a, score: DF().score(a, "guitar", { barSec: a.barSec }).score };
    } else {
      const c = monoCandidates(res, target, o);
      pick = c[(o.level || 3) - 1];
    }
    const out = { ...pick };
    if (target === "bansuri" && o.flutebox) {
      out.beatbox = beatbox(o.drumOnsets || (res && res.drum_onsets) || []);
    }
    return out;
  }

  globalThis.Instruments = {
    profiles, fit, arrange, candidates, notate, tab, beatbox, foldToRange, harmonicaTable,
  };
})();
