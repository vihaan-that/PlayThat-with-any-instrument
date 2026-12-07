// arrange.js: rule-based piano cover engine (lead sheet -> two hands). Pure: no DOM, no imports.
// Loads after song-core.js and sets globalThis.Arrange.
//
// From the literature (docs/superpowers/research/2026-12-07-literature.md): pianists build covers from
// the lead sheet (melody, chords, rhythm) and choose a texture per section; note-for-note transcription
// scored worst in PiCoGen2's listening test (1.48 vs 4.30 for human covers). So the melody is kept, the
// rest is re-made from chords with one texture per section (spec Module 4, Revisions 2 and 3).
//
//   cover(res, opts) -> {notes, sectionStyles, sections, pedal, reharms, style, level}
//   check(notes, opts) -> {playable, problems}
//   chorusLabel(res) -> label | null
//   stats(notes, res, pedal?) -> style statistics (same definitions as cover_style.py)
(function () {
  "use strict";

  const S = globalThis.SongCore;
  if (!S) throw new Error("arrange.js: load song-core.js first");

  // ------------------------------------------------------------------ constants
  const C2 = 36, C3 = 48, C4 = 60, C6 = 84;
  const SIMUL = 0.03;                    // onsets within 30 ms are "held down at once"
  const VEL_VERSE = 0.5, VEL_CHORUS = 0.75;
  const PEDAL_SPAN = 24;                 // pedalled arpeggios may cover two octaves
  const LH_NO_CHORD = new Set(["drone"]);   // textures that do not need a chord (Sa-Pa drone)
  const LEGACY_LH = new Set(["block", "broken", "bass-chord"]);   // SongCore.leftHand styles

  const mod12 = (n) => ((n % 12) + 12) % 12;
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  const byTime = (a, b) => a.t - b.t || a.p - b.p;
  const span = (ns) => (ns.length ? Math.max(...ns.map((n) => n.p)) - Math.min(...ns.map((n) => n.p)) : 0);
  const median = (xs) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[(s.length - 1) >> 1] : 0; };

  const LETTER = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
  function pcOf(name) {
    const m = /^([A-G])([#b]?)/.exec(String(name || "").trim());
    return m ? mod12(LETTER[m[1]] + (m[2] === "#" ? 1 : m[2] === "b" ? -1 : 0)) : null;
  }
  function keyInfo(key) {
    const parts = String(key || "C major").trim().split(/\s+/);
    return { tonic: pcOf(parts[0]) ?? 0, minor: /^min/i.test(parts[1] || "") };
  }
  const SHARPS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const FLATS = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];
  function speller(key) {
    const k = keyInfo(key);
    const flat = (k.minor ? [2, 7, 0, 5, 10, 3] : [5, 10, 3, 8, 1, 6]).includes(k.tonic);
    return (pc) => (flat ? FLATS : SHARPS)[mod12(pc)];
  }

  // ------------------------------------------------------------------ chords
  // Intervals above the root: third/fifth/seventh/sixth (null when absent), ninth flag.
  function chordInfo(name) {
    const p = S.parseChord(name);
    if (!p) return null;
    const e = p.ext || "";
    const third = p.kind === "min" || p.kind === "dim" ? 3 : p.kind === "pow" ? null
      : p.kind === "sus" ? (/^sus2/.test(e) ? 2 : 5) : 4;
    const fifth = p.kind === "dim" ? 6 : /aug|\+/.test(e) ? 8 : 7;
    let seventh = null;
    if (p.kind === "dim") seventh = e === "ø7" ? 10 : e === "7" ? 9 : null;
    else if (/^maj(7|9|11|13)/.test(e)) seventh = 11;
    else if (/^(7|9|11|13)/.test(e)) seventh = 10;
    const sixth = /^6/.test(e) ? 9 : null;
    const ninth = /9|11|13/.test(e) || /6\/9/.test(name);
    const bm = /\/([A-G][#b]?)\s*$/.exec(String(name));
    return { name: String(name), root: p.root, bass: bm ? pcOf(bm[1]) : p.root, kind: p.kind, third, fifth, seventh, sixth, ninth };
  }
  const intervals = (ci) => [0, ci.third, ci.fifth, ci.seventh ?? ci.sixth, ci.ninth ? 14 : null].filter((x) => x != null);
  const triadPcs = (ci) => [0, ci.third, ci.fifth].filter((x) => x != null).map((i) => mod12(ci.root + i));
  const chordPcs = (ci) => new Set(intervals(ci).map((i) => mod12(ci.root + i)));
  const guidePcs = (ci) => [ci.third, ci.seventh ?? ci.sixth].filter((x) => x != null).map((i) => mod12(ci.root + i));

  // Romantic / jazz colour: add9, maj7, m9, 6/9 (spec Revision 3), weighted by the preset's shares.
  const ROMANTIC_EXT = { add9: 0.25, maj7: 0.35, m9: 0.3, "6/9": 0.1 };
  function extend(ci, mode, key, prefs) {
    if (!ci || !mode || ci.seventh != null || ci.sixth != null || ci.ninth) return ci;
    const k = keyInfo(key), sp = speller(key), deg = mod12(ci.root - k.tonic), x = { ...ci };
    const nm = (suffix) => { x.name = sp(ci.root) + suffix; return x; };
    if (ci.kind === "maj") {
      if (deg === 7) {   // V stays dominant
         x.seventh = 10; if (mode === "romantic") x.ninth = true; return nm(x.ninth ? "9" : "7"); }
      if (mode === "jazz") { x.seventh = 11; return nm("maj7"); }
      const p = { ...ROMANTIC_EXT, ...(prefs || {}) };
      if (deg === 0 && p["6/9"] > 0 && p["6/9"] >= Math.min(p.maj7, p.add9)) { x.sixth = 9; x.ninth = true; return nm("6/9"); }
      if (p.add9 > p.maj7) { x.ninth = true; return nm("add9"); }
      x.seventh = 11; return nm("maj7");
    }
    if (ci.kind === "min") {
      const p = { ...ROMANTIC_EXT, ...(prefs || {}) };
      x.seventh = 10;
      if (mode === "jazz" || p.m9 > 0) { x.ninth = true; return nm("m9"); }
      return nm("m7");
    }
    if (ci.kind === "dim" && mode === "jazz") { x.seventh = 10; return nm("m7b5"); }
    return ci;
  }

  // ------------------------------------------------------------------ voicing + spacing helpers
  // Every placement of the pitch classes inside [lo, hi] (one note each) with span <= maxSpan.
  function placements(pcs, lo, hi, maxSpan) {
    const opts = pcs.map((pc) => { const a = []; for (let p = lo; p <= hi; p++) if (mod12(p) === mod12(pc)) a.push(p); return a; });
    if (!opts.length || opts.some((a) => !a.length)) return [];
    const out = [];
    (function rec(i, acc) {
      if (i === opts.length) {
        const s = [...acc].sort((a, b) => a - b);
        if (s[s.length - 1] - s[0] <= maxSpan && new Set(s).size === s.length) out.push(s);
        return;
      }
      for (const p of opts[i]) { acc.push(p); rec(i + 1, acc); acc.pop(); }
    })(0, []);
    return out;
  }
  const movement = (a, b) => a.reduce((s, p) => s + Math.min(...b.map((q) => Math.abs(p - q))), 0);

  // Voice-leading: the inversion with the smallest total movement from the previous voicing
  // (or the most central, compact one when there is none).
  function voiceLead(pcs, prev, lo, hi, maxSpan = 12) {
    const c = placements([...new Set(pcs.map(mod12))], lo, hi, maxSpan);
    if (!c.length) return [];
    const mid = (lo + hi) / 2;
    const cost = (v) => (prev && prev.length ? movement(v, prev) * 10 : Math.abs(v.reduce((s, p) => s + p, 0) / v.length - mid) * 10) + (v[v.length - 1] - v[0]);
    return c.reduce((best, v) => (cost(v) < cost(best) ? v : best));
  }
  // The pitch with class pc in [lo, hi] nearest to target.
  function nearest(pc, target, lo, hi) {
    let best = null;
    for (let p = lo; p <= hi; p++) if (mod12(p) === mod12(pc) && (best == null || Math.abs(p - target) < Math.abs(best - target))) best = p;
    return best;
  }
  const lowestIn = (pc, lo) => lo + mod12(pc - lo);

  // Onset groups per hand: notes within SIMUL of the group's first onset.
  function onsetGroups(ns) {
    const out = [];
    for (const n of [...ns].sort(byTime)) {
      if (out.length && n.t - out[out.length - 1][0].t <= SIMUL) out[out.length - 1].push(n);
      else out.push([n]);
    }
    return out;
  }
  const isMelody = (n) => n.role === "melody";
  const pedalEvents = (notes, pedal) => [...(pedal || []), ...(notes || []).filter((n) => n && n.type === "pedal")].sort((a, b) => a.t - b.t);
  function pedalSegments(events) {
    const segs = [];
    let on = null;
    for (const e of events) {
      if (e.on && on == null) on = e.t;
      else if (!e.on && on != null) { segs.push([on, e.t]); on = null; }
    }
    if (on != null) segs.push([on, Infinity]);
    return segs;
  }

  // ------------------------------------------------------------------ check (spacing rules)
  function check(notes, opts) {
    opts = opts || {};
    const level = opts.level || 2, maxPer = opts.maxPerHand || 3, lim = level >= 3 ? 14 : 12;
    const ns = (notes || []).filter((n) => n && n.type !== "pedal" && Number.isFinite(n.p));
    const problems = [];
    const at = (t) => `t=${t.toFixed(2)}`;
    const lh = ns.filter((n) => n.h === "l"), rh = ns.filter((n) => n.h !== "l");
    for (const n of lh) if (n.p < C2 || n.p > C4) problems.push(`${at(n.t)} LH note ${n.p} out of range C2-C4`);
    for (const [name, hs] of [["LH", lh], ["RH", rh]]) {
      for (const g of onsetGroups(hs)) {
        const t = g[0].t;
        if (g.length > maxPer) problems.push(`${at(t)} ${name} ${g.length} notes > ${maxPer} per hand`);
        if (span(g) > lim) problems.push(`${at(t)} ${name} span ${span(g)} > ${lim}`);
        if (name === "LH") {
          const ps = g.map((n) => n.p).sort((a, b) => a - b);
          for (let i = 0; i < ps.length; i++) for (let j = i + 1; j < ps.length; j++)
            if (ps[i] < C3 && [3, 4].includes(ps[j] - ps[i])) problems.push(`${at(t)} LH 3rd ${ps[i]}-${ps[j]} below C3`);
        } else {
          const mel = g.filter(isMelody);
          if (mel.length) {
            const top = Math.max(...mel.map((n) => n.p));
            if (g.some((n) => !isMelody(n) && n.p > top)) problems.push(`${at(t)} melody not on top`);
          }
        }
      }
    }
    for (const g of onsetGroups(lh)) {
      const r = rh.filter((n) => Math.abs(n.t - g[0].t) <= SIMUL);
      if (r.length && Math.max(...g.map((n) => n.p)) >= Math.min(...r.map((n) => n.p))) problems.push(`${at(g[0].t)} hands cross`);
    }
    for (const [a, b] of pedalSegments(pedalEvents(notes, opts.pedal))) {
      const inSeg = lh.filter((n) => n.t >= a - 1e-6 && n.t < b - 1e-6);
      if (span(inSeg) > PEDAL_SPAN) problems.push(`${at(a)} pedalled LH arpeggio span ${span(inSeg)} > ${PEDAL_SPAN}`);
    }
    return { playable: problems.length === 0, problems };
  }

  // Make generated notes satisfy check(): fold the LH into C2-C4, drop inner/added notes that break
  // the per-hand count, span, low-3rd, melody-on-top and hand-crossing rules. Melody notes are kept.
  function enforce(notes, opts) {
    const lim = opts.level >= 3 ? 14 : 12, max = opts.maxPerHand;
    let ns = notes.filter((n) => n.p >= 21 && n.p <= 108);
    for (const n of ns) if (n.h === "l") { while (n.p < C2) n.p += 12; while (n.p > C4) n.p -= 12; }
    const out = [];
    for (const h of ["l", "r"]) for (const g0 of onsetGroups(ns.filter((n) => n.h === h))) {
      const seen = new Map();
      for (const n of g0) { const o = seen.get(n.p); if (!o || (isMelody(n) && !isMelody(o))) seen.set(n.p, n); }
      let g = [...seen.values()].sort((a, b) => a.p - b.p);
      if (h === "l") {
        let again = true;
        while (again) {
          again = false;
          for (let i = 0; i < g.length && !again; i++) for (let j = i + 1; j < g.length && !again; j++)
            if (g[i].p < C3 && [3, 4].includes(g[j].p - g[i].p)) { g.splice(j, 1); again = true; }
        }
        while (g.length > 1 && (g.length > max || span(g) > lim)) g.pop();
      } else {
        const mel = g.filter(isMelody);
        if (mel.length) { const top = Math.max(...mel.map((n) => n.p)); g = g.filter((n) => isMelody(n) || n.p < top); }
        while (g.length > max || span(g) > lim) {
          const i = g.findIndex((n) => !isMelody(n));
          if (i < 0) break;
          g.splice(i, 1);
        }
      }
      out.push(...g);
    }
    // hands must not cross (or share a key) at the same onset
    const drop = new Set();
    const lhs = out.filter((n) => n.h === "l"), rhs = out.filter((n) => n.h === "r");
    for (const g of onsetGroups(lhs)) {
      const r = rhs.filter((n) => Math.abs(n.t - g[0].t) <= SIMUL && !drop.has(n));
      let l = g.filter((n) => !drop.has(n)).sort((a, b) => a.p - b.p);
      while (r.length && l.length) {
        const rMin = Math.min(...r.map((n) => n.p)), lMax = l[l.length - 1].p;
        if (lMax < rMin) break;
        const low = r.filter((n) => !isMelody(n) && n.p <= lMax).sort((a, b) => a.p - b.p)[0];
        if (low) { drop.add(low); r.splice(r.indexOf(low), 1); continue; }
        const top = l[l.length - 1];
        if (l.length > 1 || top.p - 12 < C2) { drop.add(top); l.pop(); continue; }
        top.p -= 12;
      }
    }
    return out.filter((n) => !drop.has(n)).sort(byTime);
  }

  // ------------------------------------------------------------------ sections, chorus, levels
  const baseLabel = (label) => String(label == null ? "A" : label).replace(/[′″‴'"]+$|\d+$/g, "").trim() || String(label);

  function chorusLabel(res) {
    const r = S.normalizeResult(res);
    const secs = r.sections || [];
    if (!secs.length) return null;
    const by = new Map();
    for (const s of secs) { const b = baseLabel(s.label); if (!by.has(b)) by.set(b, []); by.get(b).push(s); }
    const maxCount = Math.max(...[...by.values()].map((v) => v.length));
    if (maxCount < 2) return null;
    const allNotes = Object.values(r.layers || {}).flatMap((l) => (l && l.notes) || []);
    const energy = (s) => Number.isFinite(s.energy) ? s.energy
      : allNotes.filter((n) => n.t >= s.t - 1e-6 && n.t < s.t + s.d - 1e-6).length / Math.max(s.d, 1e-6);
    const useEnergy = secs.every((s) => Number.isFinite(s.energy));
    let best = null, bestE = -Infinity;
    for (const [label, ss] of by) {
      if (ss.length !== maxCount) continue;
      const e = ss.reduce((a, s) => a + (useEnergy ? s.energy : energy(s)), 0) / ss.length;
      if (e > bestE + 1e-9) { best = label; bestE = e; }
    }
    return best;
  }

  // ------------------------------------------------------------------ styles
  // Spec "Revision 2 → Genre cover textures" + "Revision 3" (romantic-jazz).
  const WESTERN_LH = ["root", "broken", "octave-chord"];
  const STYLES = {
    western: { lh: WESTERN_LH, rh: "western", rap: "riff" },
    metal: { lh: ["power-octaves", "power-octaves", "power-octaves"], rh: "metal", rap: "riff", sources: /guitar/ },
    hiphop: { lh: ["kick-root", "kick-root", "kick-octave"], rh: "loop", rap: "loop" },
    synthpop: { lh: ["bass-line", "bass-line", "bass-line"], rh: "pad", rap: "riff" },
    jazzpop: { lh: ["shell", "shell", "rootless"], rh: "jazz", rap: "riff", ext: "jazz" },
    folk: { lh: ["dotted-root", "dotted-root-fifth", "dotted-open"], rh: "melody", rap: "riff" },
    "indian-film": { lh: WESTERN_LH, rh: "grace", rap: "riff" },
    "indian-classical": { lh: ["drone", "drone", "drone"], rh: "gamaka", rap: "riff" },
    "romantic-jazz": { lh: ["nocturne", "nocturne", "nocturne"], rh: "romantic", rap: "riff", ext: "romantic", pedal: true, arc: true },
  };
  function resolveStyle(style) {
    if (style && typeof style === "object") {
      return { ...STYLES["romantic-jazz"], name: style.name || "preset", lh: ["template", "template", "template"],
        preset: style, pedal: (style.pedal_per_bar || 0) >= 0.25, arc: false, prefs: style.extensions };
    }
    const name = STYLES[style] ? style : "western";
    return { ...STYLES[name], name };
  }

  // ------------------------------------------------------------------ LH textures (one function each)
  // Each takes a harmonic unit u = {t, d, beats, beatOffset, ci, level, bar} and the context c,
  // and returns [{t, d, p, role}]. Pitches are absolute MIDI.
  const beatLen = (u) => u.d / u.beats;
  const note = (t, d, p, role) => ({ t, d: Math.max(d, 0.05), p, role });
  const beatTimes = (u, every = 1) => { const out = []; for (let k = 0; k < u.beats; k += every) out.push(u.t + k * beatLen(u)); return out; };
  // Onsets of the selected source layers in the unit, snapped to the 8th grid (default: every beat).
  function sourceOnsets(u, c, fallback) {
    const g = beatLen(u) / (c.compound ? 3 : 2), slots = Math.round(u.d / g), set = new Set();
    for (const n of c.srcNotes) {
      if (n.t < u.t - g / 2 || n.t >= u.t + u.d - g / 2) continue;
      set.add(clamp(Math.round((n.t - u.t) / g), 0, slots - 1));
    }
    const ts = [...set].sort((a, b) => a - b).map((k) => u.t + k * g);
    return ts.length ? ts : (fallback || beatTimes(u));
  }
  const untilNext = (ts, i, u) => (i + 1 < ts.length ? ts[i + 1] : u.t + u.d) - ts[i];
  function bassOf(u, c, hi = 47) {
    const p = nearest(u.ci.bass, c.prevBass ?? 41, C2, hi);
    c.prevBass = p;
    return p;
  }
  // Pitch of interval iv above the root, placed relative to a bass note B (handles slash chords).
  const above = (ci, B, iv) => B + mod12(ci.root + iv - ci.bass) + 12 * Math.floor(iv / 12);

  const LH = {
    root(u, c) { return [note(u.t, u.d * 0.95, bassOf(u, c, 52), "bass")]; },
    fifths(u, c) {
      const B = bassOf(u, c, 52);
      return [note(u.t, u.d * 0.95, B, "bass"), note(u.t, u.d * 0.95, above(u.ci, B, u.ci.fifth), "harmony")];
    },
    // 1-5-8(-10) following the sources' rhythm.
    broken(u, c) {
      const B = bassOf(u, c), ts = sourceOnsets(u, c);
      const seq = [0, u.ci.fifth, 12, 12 + (u.ci.third ?? 7)].map((iv) => above(u.ci, B, iv)).filter((p) => p <= C4);
      return ts.map((t, i) => note(t, untilNext(ts, i, u) * 0.95, seq[i % seq.length], i % seq.length ? "harmony" : "bass"));
    },
    // Octave bass on the downbeat, voice-led chords on the other (syncopated) source onsets.
    "octave-chord"(u, c) {
      const B = bassOf(u, c), out = [note(u.t, beatLen(u) * 0.95, B, "bass"), note(u.t, beatLen(u) * 0.95, B + 12, "bass")];
      let ts = sourceOnsets(u, c).filter((t) => t > u.t + 1e-6);
      if (!ts.length) ts = [u.t + beatLen(u)];
      const v = voiceLead(triadPcs(u.ci), c.prevChord, C3, C4);
      c.prevChord = v;
      ts.forEach((t, i) => v.forEach((p) => out.push(note(t, untilNext(ts, i, u) * 0.9, p, "harmony"))));
      return out;
    },
    // metal: root in octaves; level 1 half notes, level 2 beats, level 3 8th chugs on the guitar onsets.
    "power-octaves"(u, c) {
      const B = bassOf(u, c);
      const ts = u.level >= 3 ? sourceOnsets(u, c) : beatTimes(u, u.level >= 2 ? 1 : Math.max(1, Math.floor(u.beats / 2)));
      return ts.flatMap((t, i) => { const d = untilNext(ts, i, u) * 0.8; return [note(t, d, B, "bass"), note(t, d, B + 12, "bass")]; });
    },
    // hiphop: root on the kick (bass) hits; level 1 only the downbeat.
    "kick-root"(u, c) {
      const B = bassOf(u, c), ts = u.level >= 2 ? sourceOnsets(u, c) : [u.t];
      return ts.map((t, i) => note(t, untilNext(ts, i, u) * 0.9, B, "bass"));
    },
    "kick-octave"(u, c) {
      const B = bassOf(u, c), ts = sourceOnsets(u, c);
      return ts.flatMap((t, i) => [note(t, untilNext(ts, i, u) * 0.9, B, "bass"), note(t, untilNext(ts, i, u) * 0.9, B + 12, "bass")]);
    },
    // synthpop: the real bass line with a simplified rhythm.
    "bass-line"(u, c) {
      const ns = c.bassNotes.filter((n) => n.t >= u.t - 0.05 && n.t < u.t + u.d - 0.05);
      const pitchAt = (t) => {
        const n = ns.filter((x) => x.t <= t + 0.05).pop() || ns[0];
        return n ? nearest(n.p, c.prevBass ?? 43, C2, 52) : bassOf(u, c, 52);
      };
      const ts = u.level >= 3 ? sourceOnsets(u, c, beatTimes(u)) : u.level >= 2 ? beatTimes(u) : [u.t];
      const out = ts.map((t, i) => { const p = pitchAt(t); c.prevBass = p; return note(t, untilNext(ts, i, u) * 0.9, p, "bass"); });
      if (u.level >= 3 && out[0].p + 12 <= C4) out.push(note(out[0].t, out[0].d, out[0].p + 12, "bass"));
      return out;
    },
    // jazzpop levels 1-2: root+7th (or root+3rd) shells.
    shell(u, c) {
      const ci = u.ci, B = bassOf(u, c);
      let pair;
      if (ci.seventh != null) pair = [B, above(ci, B, ci.seventh)];
      else if (ci.third != null) { const R = lowestIn(ci.root, C3); pair = R + ci.third <= C4 ? [R, R + ci.third] : [B, above(ci, B, ci.fifth)]; }
      else pair = [B, above(ci, B, ci.fifth)];
      const ts = u.level >= 2 ? beatTimes(u, Math.max(1, Math.floor(u.beats / 2))) : [u.t];
      return ts.flatMap((t, i) => [note(t, untilNext(ts, i, u) * 0.95, pair[0], "bass"), note(t, untilNext(ts, i, u) * 0.95, pair[1], "harmony")]);
    },
    // jazzpop level 3: root, then rootless 3-7-9 voicings between C3 and C4.
    rootless(u, c) {
      const ci = u.ci, B = bassOf(u, c), out = [note(u.t, beatLen(u) * 0.95, B, "bass")];
      const pcs = [ci.third ?? ci.fifth, ci.seventh ?? ci.sixth ?? ci.fifth, ci.ninth || ci.seventh != null ? 14 : ci.fifth].map((iv) => mod12(ci.root + iv));
      const v = voiceLead(pcs, c.prevChord, C3, C4);
      c.prevChord = v;
      let ts = sourceOnsets(u, c).filter((t) => t > u.t + 1e-6);
      if (!ts.length) ts = [u.t + beatLen(u)];
      ts.forEach((t, i) => v.forEach((p) => out.push(note(t, untilNext(ts, i, u) * 0.9, p, "harmony"))));
      return out;
    },
    // folk / compound: root on each (dotted) beat, accent on the group start.
    "dotted-root"(u, c) {
      const B = bassOf(u, c), ts = beatTimes(u);
      return ts.map((t, i) => ({ ...note(t, untilNext(ts, i, u) * 0.9, B, "bass"), accent: i === 0 }));
    },
    "dotted-root-fifth"(u, c) {
      const B = bassOf(u, c), ts = beatTimes(u);
      return ts.map((t, i) => ({ ...note(t, untilNext(ts, i, u) * 0.9, i ? above(u.ci, B, u.ci.fifth) : B, i ? "harmony" : "bass"), accent: i === 0 }));
    },
    "dotted-open"(u, c) {
      const B = bassOf(u, c), ts = beatTimes(u), F = above(u.ci, B, u.ci.fifth);
      return ts.flatMap((t, i) => {
        const d = untilNext(ts, i, u) * 0.9;
        return i === 0 ? [{ ...note(t, d, B, "bass"), accent: true }, { ...note(t, d, F, "harmony"), accent: true }]
          : [note(t, d, i % 2 ? B + 12 : F, "harmony")];
      });
    },
    // indian-classical: Sa-Pa (or Sa-Ma) open 5th on each sama; tanpura plucks at levels 2-3.
    drone(u, c) {
      const out = [];
      if (u.beatOffset === 0 && c.isSama(u.bar)) {
        const cycle = c.samaCycle(u.bar);
        out.push(note(u.t, cycle * 0.98, c.sa, "bass"), note(u.t, cycle * 0.98, c.sa + c.droneIv, "harmony"));
      }
      if (u.level >= 2) {
        const pluck = [c.sa + c.droneIv, c.sa + 12, c.sa + 12, c.sa];
        const step = u.level >= 3 ? 1 : Math.max(1, Math.floor(u.beats / 4));
        let k = 0;
        for (let b = step; b < u.beats; b += step) out.push(note(u.t + b * beatLen(u), beatLen(u) * step * 0.95, pluck[k++ % 4], "harmony"));
      }
      return out;
    },
    // romantic-jazz: Chopin-nocturne broken chord: bass on the beat, then 5-10-(3) upward, pedalled.
    nocturne(u, c) {
      const ci = u.ci, B = lowestIn(ci.bass, C2), top = Math.min(C4, B + (u.level >= 3 ? PEDAL_SPAN : 16));
      const ivs = [0, ci.fifth, 12, ci.ninth ? 14 : 12, 12 + (ci.third ?? ci.fifth), 12 + (ci.seventh ?? ci.sixth ?? 12), 12 + ci.fifth, 24];
      const lad = [...new Set(ivs.map((iv) => above(ci, B, iv)))].filter((p) => p <= top).sort((a, b) => a - b);
      const sub = u.level >= 2 ? (c.compound ? 3 : 2) : 1, slots = Math.max(1, Math.round(u.beats * sub)), g = u.d / slots;
      const idx = arpIndices(slots, lad.length, u.level >= 2);
      return idx.map((k, i) => note(u.t + i * g, u.t + u.d - (u.t + i * g), lad[k], k ? "harmony" : "bass"));
    },
    // style preset learned from a reference cover (cover_style.py): LH templates in (beat, chord tone, octave).
    template(u, c) {
      const pr = c.preset, arp = c.wantsArp(u.bar);
      const pool = (pr.lh_templates || []).filter((tp) => Array.isArray(tp) && tp.length && templateIsArp(tp) === arp);
      if (!pool.length) return arp ? LH.nocturne(u, c) : LH["template-block"](u, c);
      const ci = u.ci, low = clamp(pr.lh_low || 43, C2, 55);
      let ref = low - mod12(low - ci.root);
      if (ref < C2) ref += 12;
      const offs = [0, ci.third ?? (ci.kind === "pow" ? 7 : 4), ci.fifth, ci.seventh ?? ci.sixth ?? (ci.third === 3 ? 10 : 11)];
      const bl = beatLen(u), ents = pool[0].filter((e) => e.beat_frac >= u.beatOffset - 1e-6 && e.beat_frac < u.beatOffset + u.beats - 1e-6);
      const ts = [...new Set(ents.map((e) => e.beat_frac))].sort((a, b) => a - b);
      const out = [];
      for (const e of ents) {
        let p = ref + offs[clamp(e.chord_tone | 0, 0, 3)] + 12 * Math.max(0, e.octave | 0);
        while (p > C4 && p - 12 >= C2) p -= 12;
        const i = ts.indexOf(e.beat_frac), t = u.t + (e.beat_frac - u.beatOffset) * bl;
        const next = i + 1 < ts.length ? u.t + (ts[i + 1] - u.beatOffset) * bl : u.t + u.d;
        out.push(note(t, (next - t) * 0.95, p, e.chord_tone === 0 && e.octave === 0 ? "bass" : "harmony"));
      }
      return out;
    },
    "template-block"(u, c) {
      const B = bassOf(u, c), F = above(u.ci, B, u.ci.fifth);
      return beatTimes(u, Math.max(1, Math.floor(u.beats / 2))).flatMap((t, i, ts) => {
        const d = untilNext(ts, i, u) * 0.95;
        return [note(t, d, B, "bass"), note(t, d, F, "harmony"), note(t, d, B + 12, "harmony")];
      });
    },
    // SongCore's original left hands, still selectable per section.
    block(u, c) { return legacyLH(u, c, "block"); },
    "bass-chord"(u, c) { return legacyLH(u, c, "bass-chord"); },
  };
  function legacyLH(u, c, style) {
    return S.leftHand([{ t: u.t, d: u.d, chord: u.ci.name }], style, Math.max(1, Math.round(u.beats)))
      .map((n) => note(n.t, n.d, n.p, "harmony"));
  }
  // Up the ladder, then (bounce) back down and up again; without bounce it climbs and holds near the top.
  function arpIndices(slots, n, bounce) {
    const out = [];
    let k = 0, dir = 1;
    for (let i = 0; i < slots; i++) {
      out.push(k);
      if (n <= 1) continue;
      if (!bounce) { k = k + 1 < n ? k + 1 : Math.max(1, n - 2); continue; }
      if (k + dir >= n || k + dir < 1) dir = -dir;
      k += dir;
    }
    return out;
  }
  // Same arpeggio test as cover_style.py: >= 3 onset groups, >= 3 distinct tones, >= 60% single notes.
  function templateIsArp(tp) {
    const g = new Map();
    for (const e of tp) g.set(e.beat_frac, (g.get(e.beat_frac) || 0) + 1);
    const tones = new Set(tp.map((e) => `${e.chord_tone}:${e.octave}`));
    return g.size >= 3 && tones.size >= 3 && [...g.values()].filter((x) => x === 1).length / g.size >= 0.6;
  }
  function isArpBar(lh) {
    const g = onsetGroups(lh);
    if (g.length < 3 || new Set(lh.map((n) => n.p)).size < 3) return false;
    return g.filter((x) => x.length === 1).length / g.length >= 0.6;
  }

  // ------------------------------------------------------------------ reharmonisation (spec Revision 3)
  // At most one substitution per 4 bars, at cadences only (the bar before a section start or before a
  // phrase's last bar), at level >= 2. reharm 1: secondary dominant, ii-V into a section start;
  // reharm 2 also: tritone substitution on a V7, passing diminished between chords a whole step apart.
  function pickSub(prev, target, i, kind, amount, key) {
    const pv = chordInfo(prev.chord), tg = chordInfo(target.chord);
    if (!pv || !tg) return null;
    const sp = speller(key), bar = i + 1;
    if (amount >= 2 && pv.root === mod12(tg.root + 7) && pv.third === 4) {
      const x = sp(tg.root + 1) + "7";
      return [{ from: 0, chord: x, why: `Tritone substitution: ${x} replaces ${pv.name} (same 3rd and 7th) and slides down a half step into ${tg.name} at bar ${bar}.` }];
    }
    if (amount >= 2 && mod12(tg.root - pv.root) === 2) {
      const x = sp(pv.root + 1) + "dim7";
      return [{ from: 0.5, chord: x, why: `Passing diminished: ${x} fills the whole step from ${pv.name} to ${tg.name} with a chromatic bass (bar ${bar}).` }];
    }
    const V = sp(tg.root + 7) + "7";
    if (kind === "start") {
      const ii = sp(tg.root + 2) + (tg.third === 3 ? "m7b5" : "m7");
      return [{ from: 0, chord: ii, why: `ii-V: ${ii} then ${V} lead into the new section on ${tg.name} (bar ${bar}).` },
        { from: 0.5, chord: V, why: `ii-V: ${ii} then ${V} lead into the new section on ${tg.name} (bar ${bar}).` }];
    }
    if (pv.root === mod12(tg.root + 7)) return null;   // already its dominant
    return [{ from: 0.5, chord: V, why: `Secondary dominant: ${V} is the V7 of ${tg.name}, pulling into the cadence at bar ${bar}.` }];
  }

  function buildUnits(bars, ctx) {
    const chosen = new Map();
    if (ctx.reharm > 0) {
      const ok = (p) => p >= 0 && bars[p].level >= 2 && [...chosen.keys()].every((q) => Math.abs(q - p) >= 4);
      const targets = [
        ...bars.filter((b) => b.i > 0 && b.pos === 0).map((b) => [b.i, "start"]),
        ...bars.filter((b) => b.pos % 4 === 3).map((b) => [b.i, "phrase"]),
      ];
      for (const [i, kind] of targets) {
        if (!ok(i - 1)) continue;
        const sub = pickSub(bars[i - 1], bars[i], i, kind, ctx.reharm, ctx.key);
        if (sub) chosen.set(i - 1, sub);
      }
    }
    const units = [], reharms = [];
    for (const b of bars) {
      const sub = chosen.get(b.i), bpb = ctx.bpb, half = Math.ceil(bpb / 2);
      const mk = (beatOffset, beats, chord, rh) => ({
        t: b.t + (beatOffset / bpb) * b.d, d: (beats / bpb) * b.d, beats, beatOffset, bar: b.i, level: b.level,
        ci: extend(chordInfo(chord), ctx.style.ext, ctx.key, ctx.style.prefs), reharm: rh || null,
      });
      if (!sub || bpb < 2) { units.push(mk(0, bpb, b.chord)); continue; }
      const segs = sub.length === 2 ? sub : sub[0].from === 0 ? [sub[0]] : [{ from: 0, chord: b.chord }, sub[0]];
      for (const s of segs) {
        const off = s.from ? half : 0, beats = segs.length === 1 ? bpb : s.from ? bpb - half : half;
        const u = mk(off, beats, s.chord, s.why ? { why: s.why, from: b.chord, to: s.chord } : null);
        units.push(u);
      }
      const subs = segs.filter((s) => s.why);
      const first = units.find((x) => x.bar === b.i && x.reharm);
      reharms.push({ bar: b.i, t: first.t, d: b.t + b.d - first.t, from: b.chord, to: subs.map((s) => s.chord).join(" "), why: subs[0].why });
    }
    return { units, reharms };
  }

  // ------------------------------------------------------------------ RH
  const onBeat = (t, u) => { const x = (t - u.t) / beatLen(u); return Math.abs(x - Math.round(x)) < 0.1; };
  // Highest pitch below p (by min..max semitones) whose pitch class is in pcs.
  function belowIn(p, pcs, minIv, maxIv, floor = 55) {
    for (let iv = minIv; iv <= maxIv; iv++) if (pcs.has(mod12(p - iv)) && p - iv >= floor) return p - iv;
    return null;
  }

  function melodyRH(m, u, c, mode, level, chorus) {
    const out = [{ ...m, role: "melody" }];
    const ci = u && u.ci;
    const add = (p) => { if (p != null) out.push({ t: m.t, d: m.d, p, role: u.reharm ? "reharm" : "harmony" }); };
    if (!ci) return out;
    if (mode === "western" && chorus && level >= 2) add(level >= 3 ? m.p - 12 : belowIn(m.p, new Set(triadPcs(ci)), 3, 9));
    else if (mode === "metal" && level >= 2) add(m.p - 7);
    else if (mode === "jazz" && level >= 2 && onBeat(m.t, u)) add(belowIn(m.p, chordPcs(ci), 3, 9));
    else if (mode === "romantic" && level >= 2 && onBeat(m.t, u)) {
      if (level >= 3) { add(m.p - 12); add(belowIn(m.p, new Set(guidePcs(ci)), 3, 11, m.p - 11)); }
      else add(belowIn(m.p, new Set(guidePcs(ci)), 3, 9));
    }
    return out;
  }

  // Gamakas (svaras[].gamaka) as ornaments: grace notes, kampita trills, glide turns. Level 1: none.
  function ornament(m, gamaka, level, mode, scale) {
    if (level < 2 || !gamaka || gamaka === "none") return [m];
    const up = m.p + ([1, 2, 3, 4].find((k) => scale.has(mod12(m.p + k))) || 2);
    const down = m.p - ([1, 2, 3, 4].find((k) => scale.has(mod12(m.p - k))) || 2);
    const g = Math.min(0.08, m.d / 4);
    if (mode === "gamaka" && gamaka === "kampita" && level >= 3) {
      const n = Math.max(4, 2 * Math.floor(m.d / 0.2)), step = m.d / n;
      return Array.from({ length: n }, (_, i) => ({ ...m, t: m.t + i * step, d: step * 0.95, p: i % 2 ? up : m.p, orn: "trill" }));
    }
    if (mode === "gamaka" && gamaka === "glide" && m.d > 0.3) {
      const s = 0.06, seq = [up, m.p, down];
      return [...seq.map((p, i) => ({ ...m, t: m.t + i * s, d: s * 0.95, p, orn: "turn" })), { ...m, t: m.t + 3 * s, d: m.d - 3 * s }];
    }
    return [{ ...m, d: g * 0.95, p: up, orn: "grace" }, { ...m, t: m.t + g, d: m.d - g }];
  }

  // Power dyads (root + 5th) in C4-C5 for rap/scream sections (metal, western).
  function riffRH(u, c) {
    if (!u.ci) return [];
    const R = lowestIn(u.ci.root, C4);
    const ts = u.level >= 3 ? sourceOnsets(u, { ...c, srcNotes: c.fillNotes.length ? c.fillNotes : c.srcNotes })
      : beatTimes(u, u.level >= 2 ? 1 : Math.max(1, Math.floor(u.beats / 2)));
    return ts.flatMap((t, i) => { const d = untilNext(ts, i, u) * 0.85; return [note(t, d, R, "harmony"), note(t, d, R + 7, "harmony")]; });
  }

  // hiphop: the most-repeated 1-4 bar chord loop, voiced once (inverted triads in C4-C5) and repeated.
  function findLoop(bars) {
    const ch = bars.map((b) => b.chord);
    if (!ch.length) return { L: 1, pattern: [] };
    let best = { L: 1, score: -1 };
    for (let L = 1; L <= 4; L++) {
      let same = 0, tot = 0;
      for (let i = 0; i + L < ch.length; i++) { tot++; if (ch[i] === ch[i + L]) same++; }
      const score = tot ? same / tot : 0;
      if (score > best.score + 0.05) best = { L, score };
    }
    const pattern = [];
    for (let k = 0; k < best.L; k++) {
      const cnt = new Map();
      for (let i = k; i < ch.length; i += best.L) cnt.set(ch[i], (cnt.get(ch[i]) || 0) + 1);
      pattern.push([...cnt.entries()].sort((a, b) => b[1] - a[1])[0][0]);
    }
    return { L: best.L, pattern };
  }
  function loopRH(u, c, chord, below) {
    const ci = chordInfo(chord);
    if (!ci) return [];
    if (!c.loopVoicing.has(chord)) { const v = voiceLead(triadPcs(ci), c.prevLoop, C4, 72); c.loopVoicing.set(chord, v); c.prevLoop = v; }
    const v = c.loopVoicing.get(chord).filter((p) => below == null || p < below);
    if (!v.length) return [];
    if (u.level >= 3) {
      const g = beatLen(u) / (c.compound ? 3 : 2), n = Math.round(u.d / g);
      return Array.from({ length: n }, (_, i) => note(u.t + i * g, g * 0.95, v[i % v.length], "harmony"));
    }
    const ts = u.level >= 2 ? beatTimes(u, Math.max(1, Math.floor(u.beats / 2))) : [u.t];
    return ts.flatMap((t, i) => v.map((p) => note(t, untilNext(ts, i, u) * 0.95, p, "harmony")));
  }

  // synthpop: sustained pad chord tones under the melody.
  function padRH(u, c, mel) {
    if (!u.ci || u.level < 2) return [];
    const mMin = mel.length ? Math.min(...mel.map((n) => n.p)) : 73;
    const lo = Math.max(53, mMin - 12), hi = mMin - 1;
    const pcs = [u.ci.third ?? u.ci.fifth, u.ci.fifth].map((iv) => mod12(u.ci.root + iv));
    const v = voiceLead(pcs, c.prevPad, lo, hi);
    if (!v.length) return [];
    c.prevPad = v;
    const ts = u.level >= 3 ? beatTimes(u, Math.max(1, Math.floor(u.beats / 2))) : [u.t];
    return ts.flatMap((t, i) => v.map((p) => note(t, untilNext(ts, i, u) * 0.95, p, "harmony")));
  }

  // ------------------------------------------------------------------ fills (melody rests >= 1 bar)
  function placeFill(ns, octaveUp) {
    if (!ns.length) return [];
    const lo = Math.min(...ns.map((n) => n.p));
    const shift = 12 * Math.ceil((C4 - lo) / 12);
    return ns.map((n) => {
      let p = n.p + shift;
      while (p > C6) p -= 12;
      return { ...n, p: p + (octaveUp ? 12 : 0) };
    });
  }

  // ------------------------------------------------------------------ cover
  function legacyCover(res, opts) {
    const tr = opts.transpose || 0;
    let r = S.normalizeResult(res);
    if (opts.chordEdits && Object.keys(opts.chordEdits).length) r = S.applyOverrides(r, { chords: opts.chordEdits });
    const bs = S.bars(r).map((b) => ({ ...b, chord: S.transposeChord(b.chord, tr, r.key) }));
    const rh = ((r.layers.melody || {}).notes || []).map((n) => ({ ...n, p: n.p + tr, h: "r", role: "melody" }));
    const lh = S.leftHand(bs, opts.style, r.meter).map((n) => ({ ...n, role: "harmony" }));
    return { notes: [...rh, ...lh].sort(byTime), sectionStyles: {}, sections: [], pedal: [], reharms: [], style: opts.style, level: null };
  }

  function cover(res, opts) {
    opts = opts || {};
    if (LEGACY_LH.has(opts.style)) return legacyCover(res, opts);
    let r = S.normalizeResult(res);
    if (opts.chordEdits && Object.keys(opts.chordEdits).length) r = S.applyOverrides(r, { chords: opts.chordEdits });
    const style = resolveStyle(opts.style != null ? opts.style : r.style);
    const tr = opts.transpose | 0;
    const key = tr ? S.transposeKey(r.key, tr) : r.key;
    const bpb = r.meter.beats_per_bar, compound = !!r.meter.compound;
    const pr = style.preset;
    const prLevel = pr ? (pr.notes_per_beat && pr.notes_per_beat.r >= 2 ? 3 : pr.notes_per_beat && pr.notes_per_beat.r >= 1 ? 2 : 1) : 2;
    const level = clamp(Math.round(opts.level || prLevel), 1, 3);
    const arc = opts.arc != null ? !!opts.arc : !!style.arc && opts.level == null;
    const maxPerHand = opts.maxPerHand || 3;
    const empty = { notes: [], sectionStyles: {}, sections: [], pedal: [], reharms: [], style: style.name, level };

    const bars = S.bars(r).map((b, i) => ({ ...b, i, chord: tr ? S.transposeChord(b.chord, tr, r.key) : b.chord }));
    if (!bars.length) return empty;
    const end = bars[bars.length - 1].t + bars[bars.length - 1].d;
    const layer = (k) => (((r.layers[k] || {}).notes) || []).map((n) => ({ ...n, p: n.p + tr }));

    // melody, moved by octaves so it sits in the right hand (median >= C4)
    let melody = layer("melody").sort(byTime);
    const mMed = median(melody.map((n) => n.p));
    let mShift = 0;
    while (melody.length && mMed + mShift < C4) mShift += 12;
    if (mShift) melody = melody.map((n) => ({ ...n, p: n.p + mShift }));

    // sources: layers feeding the groove and fills
    const keys = Object.keys(r.layers);
    let sources = Array.isArray(opts.sources) ? opts.sources : ["bass", ...(style.sources ? keys.filter((k) => style.sources.test(k)) : [])];
    sources = sources.filter((k) => r.layers[k] && k !== "melody");
    const srcNotes = sources.flatMap(layer).sort(byTime);
    const fillKey = sources.find((k) => k !== "bass" && layer(k).length) ||
      keys.find((k) => !["melody", "bass", "vocal_rhythm"].includes(k) && layer(k).length);
    const fillNotes = fillKey ? layer(fillKey).sort(byTime) : [];

    // sections -> bars: chorus, pre-chorus ramp, level (arc), velocity, texture
    let secs = (r.sections || []).filter((s) => Number.isFinite(s.t)).sort((a, b) => a.t - b.t)
      .map((s) => ({ ...s, label: s.label == null ? "A" : String(s.label) }));
    if (!secs.length) secs = [{ t: bars[0].t, d: end - bars[0].t, label: "A", vocal: melody.length ? "sung" : "none" }];
    const chorus = chorusLabel(r);
    const counts = new Map(), seen = new Map();
    for (const s of secs) counts.set(baseLabel(s.label), (counts.get(baseLabel(s.label)) || 0) + 1);
    const sectionStyles = {};
    secs.forEach((s, k) => {
      const b = baseLabel(s.label), n = counts.get(b), occ = seen.get(b) || 0;
      seen.set(b, occ + 1);
      s.chorus = chorus != null && b === chorus;
      s.level = arc && n > 1 ? Math.round(1 + (2 * occ) / (n - 1)) : level;
      const want = opts.sectionStyles && opts.sectionStyles[s.label];
      s.style = LH[want] ? want : style.lh[s.level - 1];
      if (!(s.label in sectionStyles)) sectionStyles[s.label] = s.style;
      s.k = k;
    });
    secs.forEach((s, k) => { s.pre = !s.chorus && !!secs[k + 1] && secs[k + 1].chorus; });
    const secOf = (t) => { let s = secs[0]; for (const x of secs) if (x.t <= t + 0.05) s = x; return s; };
    const secBars = new Map();
    for (const b of bars) {
      const s = secOf(b.t);
      if (!secBars.has(s)) secBars.set(s, []);
      secBars.get(s).push(b);
      b.sec = s;
    }
    for (const [s, bs] of secBars) bs.forEach((b, j) => {
      b.pos = j;
      b.level = s.level;
      b.vel = s.chorus ? VEL_CHORUS : s.pre ? VEL_VERSE + ((VEL_CHORUS - VEL_VERSE) * j) / bs.length : VEL_VERSE;
      // the pre-chorus ramp thins the LH; pedalled/preset textures keep their own density
      b.thin = s.pre && s.level >= 2 && j < bs.length / 2 && !style.pedal && !style.preset;
    });

    // context shared by the textures
    const tonicHz = Number(r.tonic_hz);
    const saPc = tonicHz > 0 ? mod12(Math.round(69 + 12 * Math.log2(tonicHz / 440))) : keyInfo(key).tonic;
    const saT = mod12(saPc + (tonicHz > 0 ? tr : 0));   // a key-derived Sa is already transposed
    const melPcs = new Set(melody.map((n) => mod12(n.p)));
    const tala = (r.tala_candidates || [])[0];
    const samaEvery = tala && tala.beats > bpb && tala.beats % bpb === 0 ? tala.beats / bpb : 1;
    const share = pr ? clamp(Number(pr.arpeggio_share) || 0, 0, 1) : 0;
    const ctx = {
      bpb, compound, key, style, preset: pr, reharm: clamp(opts.reharm | 0, 0, 2),
      srcNotes, fillNotes, bassNotes: layer("bass").sort(byTime),
      prevBass: null, prevChord: null, prevLoop: null, prevPad: null, loopVoicing: new Map(),
      sa: lowestIn(saT, C2),
      droneIv: !melPcs.size || melPcs.has(mod12(saT + 7)) || !melPcs.has(mod12(saT + 5)) ? 7 : 5,   // Sa-Ma when the raga has no Pa
      isSama: (i) => i % samaEvery === 0,
      samaCycle: (i) => bars.slice(i, i + samaEvery).reduce((a, b) => a + b.d, 0),
      wantsArp: (i) => Math.floor((i + 1) * share + 1e-9) > Math.floor(i * share + 1e-9),
    };

    const { units, reharms } = buildUnits(bars, ctx);
    const unitAt = (t) => { let u = units[0]; for (const x of units) if (x.t <= t + 0.02) u = x; return u; };
    const out = [];
    const push = (n, h, a, u) => {
      const role = u && u.reharm && n.role !== "melody" ? "reharm" : n.role;
      const x = { t: n.t, d: n.d, p: n.p, a: clamp(a, 0.05, 1), h, role };
      if (role === "reharm") x.why = u.reharm.why;
      if (n.orn) x.orn = n.orn;
      out.push(x);
    };

    // LH: one texture per section, density thinned in the first half of a pre-chorus
    for (const u of units) {
      const b = bars[u.bar];
      if (!u.ci && !LH_NO_CHORD.has(b.sec.style)) continue;
      let ns = LH[b.sec.style](u, ctx);
      if (b.thin) {
        const kept = ns.filter((n) => { const x = (n.t - b.t) / (b.d / bpb); return Math.abs(x - Math.round(x)) < 0.05 && Math.round(x) % 2 === 0; });
        if (kept.length) ns = kept;
      }
      for (const n of ns) push(n, "l", n.accent ? b.vel + 0.15 : b.vel, u);
    }

    // RH: melody (+ per-style harmony) in sung sections; riff/loop in rap and scream sections
    const loop = findLoop(bars.filter((b) => ["rap", "scream"].includes(b.sec.vocal)));
    const svaras = r.svaras || [];
    const gamakaOf = (m) => {
      const s = svaras.find((x) => Math.abs(x.t - m.t) <= 0.08) || svaras.find((x) => x.t <= m.t && m.t < x.t + x.d);
      return s ? s.gamaka : null;
    };
    const rhBars = new Set();
    for (const b of bars) {
      const rap = ["rap", "scream"].includes(b.sec.vocal);
      const bu = units.filter((u) => u.bar === b.i);
      const mel = melody.filter((m) => m.t >= b.t - 0.02 && m.t < b.t + b.d - 0.02);
      if (rap) {
        for (const u of bu) {
          const ns = style.rap === "loop" ? loopRH(u, ctx, loop.pattern[b.pos % loop.L] || b.chord) : riffRH(u, ctx);
          for (const n of ns) push(n, "r", b.vel, u);
          if (ns.length) rhBars.add(b.i);
        }
        continue;
      }
      for (const m of mel) {
        const u = unitAt(m.t);
        let ms = [m];
        if (style.rh === "gamaka" || style.rh === "grace") ms = ornament(m, gamakaOf(m), b.level, style.rh, melPcs);
        for (const x of ms) {
          if (x.orn) { push({ ...x, role: "melody" }, "r", b.vel + 0.1, u); continue; }
          for (const n of melodyRH(x, u, ctx, style.rh, b.level, b.sec.chorus)) push(n, "r", n.role === "melody" ? b.vel + 0.1 : b.vel, u);
        }
      }
      if (style.rh === "loop" && mel.length) {
        const top = Math.min(...mel.map((m) => m.p));
        for (const u of bu) for (const n of loopRH(u, ctx, u.ci ? u.ci.name : b.chord, top)) push(n, "r", b.vel - 0.1, u);
      }
      if (style.rh === "pad") for (const u of bu) for (const n of padRH(u, ctx, mel)) push(n, "r", b.vel - 0.1, u);
    }

    // fills where the melody rests >= 1 bar; intro/outro play the first hook an octave up
    const sounding = (b) => melody.some((m) => m.t < b.t + b.d - 0.05 && m.t + m.d > b.t + 0.05);
    const restBars = bars.filter((b) => !rhBars.has(b.i) && !sounding(b) && !["rap", "scream"].includes(b.sec.vocal));
    const inBar = (b) => fillNotes.filter((n) => n.t >= b.t - 0.02 && n.t < b.t + b.d - 0.02);
    const hookBar = restBars.find((b) => inBar(b).length);
    const hook = hookBar ? inBar(hookBar).map((n) => ({ ...n, f: (n.t - hookBar.t) / hookBar.d, fd: n.d / hookBar.d })) : [];
    const first = melody.length ? melody[0].t : Infinity, last = melody.length ? Math.max(...melody.map((m) => m.t + m.d)) : -Infinity;
    for (const b of restBars) {
      const edge = melody.length && (b.t + b.d <= first + 0.05 || b.t >= last - 0.05);
      let ns = edge && hook.length ? placeFill(hook.map((n) => ({ ...n, t: b.t + n.f * b.d, d: n.fd * b.d })), true) : placeFill(inBar(b), false);
      if (!ns.length && b.chord !== "N" && chordInfo(b.chord)) {
        const v = voiceLead(triadPcs(chordInfo(b.chord)), null, C4, 72);
        ns = v.map((p, k) => ({ t: b.t + (k * b.d) / Math.max(bpb, v.length), d: b.d / Math.max(bpb, v.length), p }));
      }
      for (const n of ns) push({ t: n.t, d: Math.min(n.d, b.t + b.d - n.t), p: n.p, role: "fill" }, "r", b.vel, unitAt(n.t));
    }

    // pedal: cleared at each chord change (and each bar's new bass)
    const pedal = [];
    if (style.pedal) {
      let lastOn = false;
      for (const u of units) {
        const b = bars[u.bar];
        if (lastOn) pedal.push({ t: u.t, type: "pedal", on: false });
        lastOn = !!u.ci;
        if (u.ci) pedal.push({ t: u.t + Math.min(0.1, b.d / bpb / 4), type: "pedal", on: true });
      }
      if (lastOn) pedal.push({ t: end, type: "pedal", on: false });
    }

    const notes = enforce(out, { level, maxPerHand });
    return {
      notes, sectionStyles, pedal, reharms, style: style.name, level,
      sections: secs.map((s) => ({ t: s.t, d: s.d, label: s.label, style: s.style, level: s.level, chorus: s.chorus, vocal: s.vocal || "sung" })),
    };
  }

  // ------------------------------------------------------------------ stats (as cover_style.py)
  function stats(notes, res, pedal) {
    const r = S.normalizeResult(res);
    const db = r.downbeats, bpb = r.meter.beats_per_bar;
    const ns = (notes || []).filter((n) => n && n.type !== "pedal");
    const nb = Math.max(db.length, 1);
    const barOf = (t) => { let i = 0; while (i + 1 < db.length && db[i + 1] <= t + 1e-6) i++; return i; };
    const perBar = Array.from({ length: nb }, () => []);
    for (const n of ns) if (n.h === "l") perBar[barOf(n.t)].push(n);
    const used = perBar.filter((b) => b.length);
    const beats = nb * bpb;
    const offs = pedalEvents(notes, pedal).filter((e) => !e.on).length;
    return {
      notes_per_beat: { r: ns.filter((n) => n.h !== "l").length / beats, l: ns.filter((n) => n.h === "l").length / beats },
      lh_low: used.length ? median(used.map((b) => Math.min(...b.map((n) => n.p)))) : 0,
      lh_span: used.length ? median(used.map(span)) : 0,
      arpeggio_share: used.length ? used.filter(isArpBar).length / used.length : 0,
      pedal_per_bar: offs / nb,
    };
  }

  globalThis.Arrange = {
    cover, check, chorusLabel, stats, chordInfo, voiceLead,
    styles: Object.keys(STYLES), textures: Object.keys(LH),
  };
})();
