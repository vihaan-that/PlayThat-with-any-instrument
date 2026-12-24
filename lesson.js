// lesson.js: Craig Wright style lesson engine for Piano Coach (pure, no DOM).
// Plain script: sets globalThis.Lesson. Load after song-core.js.
// Spec: docs/superpowers/specs/2026-12-07-song-lessons-design.md (Revisions 2 and 5).
// Rule: nothing is stated or quizzed from a fact with conf < 0.6.
(function () {
  "use strict";
  const SC = globalThis.SongCore;
  if (!SC) throw new Error("lesson.js needs song-core.js to be loaded first");

  const OK = 0.6;
  const okc = (c) => c == null || c >= OK;          // missing conf (old results) counts as usable
  const pad2 = (n) => String(n).padStart(2, "0");
  const mmss = (t) => `${Math.floor(Math.max(0, t) / 60)}:${pad2(Math.floor(Math.max(0, t) % 60))}`;
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];
  const midiName = (p) => NOTE_NAMES[((p % 12) + 12) % 12] + (Math.floor(p / 12) - 1);
  const mean = (a) => a.reduce((x, y) => x + y, 0) / (a.length || 1);
  const median = (a) => {
    if (!a.length) return null;
    const s = [...a].sort((x, y) => x - y), m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  };
  const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

  // ------------------------------------------------------------------ lectures
  // Open Yale Courses, MUSI 112 (Craig Wright). Official lecture titles; L5 is not confirmed.
  const LECTURE_TOPICS = {
    2: "Introduction to Instruments and Musical Genres", 3: "Rhythm: Fundamentals", 4: "Rhythm: Jazz, Pop and Classical",
    5: "Melody: Notes, Scales, Nature's Way", 6: "Melody: Mozart and Wagner", 7: "Harmony: Chords and How to Build Them",
    8: "Bass Patterns: Blues and Rock", 9: "Sonata-Allegro Form: Mozart and Beethoven", 10: "Sonata-Allegro and Theme and Variations",
    11: "Form: Rondo, Sonata-Allegro and Theme and Variations (cont.)",
    14: "Ostinato Form in the Music of Purcell, Pachelbel, Elton John and Vitamin C", 23: "Review of Musical Style",
  };
  const lecture = (n) => ({ n, title: LECTURE_TOPICS[n] || `Lecture ${n}`, url: `https://oyc.yale.edu/music/musi-112/lecture-${n}`, verified: n !== 5 });

  // ------------------------------------------------------------------ conducting data (pure data for the UI)
  const P = {
    down: { dir: "down", x: 0.5, y: 0.9 }, up: { dir: "up", x: 0.5, y: 0.1 },
    left: { dir: "left", x: 0.2, y: 0.55 }, right: { dir: "right", x: 0.8, y: 0.55 },
  };
  const BASIC = { 1: ["down"], 2: ["down", "up"], 3: ["down", "right", "up"], 4: ["down", "left", "right", "up"] };
  const GROUPS = { 2: [2], 3: [3], 4: [4], 5: [3, 2], 7: [2, 2, 3], 9: [3, 3, 3] };

  function conducting(n) {
    n = Math.round(+n) || 4;
    let groups = GROUPS[n];
    if (!groups) {                                        // fallback: threes, then a two
      groups = []; let left = n;
      while (left > 4) { groups.push(3); left -= 3; }
      if (left > 0) groups.push(left);
    }
    const pattern = []; let beat = 1;
    groups.forEach((g, gi) => {
      (BASIC[g] || BASIC[4]).forEach((d, i) => {
        pattern.push({ beat: beat++, ...P[d], group: gi, strong: i === 0, downbeat: gi === 0 && i === 0 });
      });
    });
    return { beats: n, groups, label: groups.join("+"), pattern };
  }
  const CONDUCTING = {};
  for (const n of [2, 3, 4, 5, 7, 9]) CONDUCTING[n] = conducting(n);

  // Kriya: the hand actions a Carnatic musician uses to keep the tala. beat numbers start at 1.
  const act = (beat, action, count) => (count ? { beat, action, count } : { beat, action });
  const KRIYA = {
    Adi: {
      name: "Adi", beats: 8, source: "Standard Carnatic teaching: clap, little, ring and middle finger, clap, wave, clap, wave.",
      text: "Clap, then the little finger, ring finger and middle finger, clap, wave, clap, wave.",
      kriya: [act(1, "clap"), { ...act(2, "finger", 1), finger: "little" }, { ...act(3, "finger", 2), finger: "ring" }, { ...act(4, "finger", 3), finger: "middle" }, act(5, "clap"), act(6, "wave"), act(7, "clap"), act(8, "wave")],
    },
    Rupaka: {
      name: "Rupaka", beats: 3, source: "Coordinator-supplied from sources: three counts, clap, clap, wave.",
      text: "Three counts: clap, clap, wave.",
      kriya: [act(1, "clap"), act(2, "clap"), act(3, "wave")],
    },
    "Misra Chapu": {
      name: "Misra Chapu", beats: 7, source: "Coordinator-supplied from sources: 7 counts grouped 3+2+2, claps on counts 1, 4 and 6, the others silent.",
      text: "Seven counts in 3+2+2: clap on 1, 4 and 6. The other counts are silent.",
      kriya: [act(1, "clap"), act(2, "silent"), act(3, "silent"), act(4, "clap"), act(5, "silent"), act(6, "clap"), act(7, "silent")],
    },
  };
  const kriya = (name) => KRIYA[Object.keys(KRIYA).find((k) => k.toLowerCase() === String(name || "").toLowerCase())] || null;

  // Score taps (seconds) against beats (seconds). A tap belongs to its nearest beat if within 250 ms.
  // foundDownbeat: the first tap that matches a beat lands on a downbeat, or most taps are on downbeats.
  function scoreTaps(taps, beats, downbeats) {
    const bs = [...(beats || [])].sort((a, b) => a - b);
    const isDown = (b) => (downbeats || []).some((d) => Math.abs(d - b) < 0.02);
    const out = { medianErrorMs: null, foundDownbeat: false, matched: 0, downbeatShare: 0 };
    if (!bs.length || !(taps || []).length) return out;
    const errs = [], ons = [];
    for (const t of [...taps].sort((a, b) => a - b)) {
      let best = bs[0];
      for (const b of bs) if (Math.abs(b - t) < Math.abs(best - t)) best = b;
      const e = Math.abs(best - t);
      errs.push(e * 1000);
      if (e <= 0.25) ons.push(isDown(best));
    }
    out.medianErrorMs = median(errs);
    out.matched = ons.length;
    out.downbeatShare = ons.length ? ons.filter(Boolean).length / ons.length : 0;
    out.foundDownbeat = ons.length > 0 && (ons[0] === true || out.downbeatShare >= 0.6);
    return out;
  }

  // ------------------------------------------------------------------ prepare
  function prep(res) { return SC.normalizeResult(SC.applyOverrides(res)); }

  function styleOf(r) {
    const st = r.style || "western", sc = r.style_scores;
    if (r.overridden && r.overridden.includes("style")) return st;
    if (sc && sc[st] != null && sc[st] < OK) return "western";
    return st;
  }

  const prettyLabel = (l) => String(l || "").replace(/\s*\(.*?\)\s*/g, " ").trim().toLowerCase();
  function layerList(r) {
    const out = [];
    for (const [key, L] of Object.entries(r.layers || {})) {
      const notes = (L && L.notes) || [];
      if (!notes.length || !okc(L.conf)) continue;
      out.push({ key, name: prettyLabel(L.label || key), notes });
    }
    return out;
  }
  const stemFor = (r, key) => {
    const s = r.stems || {};
    const want = key === "melody" ? "vocals" : key === "bass" ? "bass" : /guitar/.test(key) ? "guitar" : /piano|keys/.test(key) ? "piano" : null;
    return want && s[want] ? want : undefined;
  };

  // bar signatures --------------------------------------------------------
  function barSigBass(notes, bar) {
    const ps = notes.filter((n) => n.t >= bar.t - 0.05 && n.t < bar.t + bar.d - 0.05).map((n) => ((n.p % 12) + 12) % 12);
    return ps.length ? ps.join(",") : null;
  }
  function barSigChord(r, bar) {
    const c = SC.chordAt(r.chords, bar.t);
    return c && c.name !== "N" && okc(c.conf) ? c.name : null;
  }

  // ------------------------------------------------------------------ ostinato
  function runs(sigs, kind, bars) {
    const n = sigs.length, cand = [];
    for (let L = 2; L <= 8; L++) {
      for (let s = 0; s + 3 * L <= n; s++) {
        const base = sigs.slice(s, s + L);
        if (base.some((x) => !x) || new Set(base).size < 2) continue;
        let prim = true;
        for (let q = 1; q < L; q++) if (L % q === 0 && base.every((x, i) => x === base[i % q])) { prim = false; break; }
        if (!prim) continue;
        let k = 1;
        while (s + (k + 1) * L <= n && sigs.slice(s + k * L, s + (k + 1) * L).every((x, i) => x === base[i])) k++;
        if (k >= 3) cand.push({ s, L, k });
      }
    }
    cand.sort((a, b) => b.k * b.L - a.k * a.L || a.s - b.s || a.L - b.L);
    const taken = [], out = [];
    for (const c of cand) {
      const e = c.s + c.k * c.L;
      if (taken.some(([a, b]) => c.s < b && e > a)) continue;
      taken.push([c.s, e]);
      const last = bars[e - 1];
      out.push({ t: bars[c.s].t, d: last.t + last.d - bars[c.s].t, bars: c.L, kind, repeats: c.k, s: c.s, e });
    }
    return out.sort((a, b) => a.s - b.s);
  }

  function findOstinatos(r, barList) {
    const bars = barList || SC.bars(r);
    if (bars.length < 6) return [];
    const bass = layerList(r).find((l) => l.key === "bass");
    const out = bass ? runs(bars.map((b) => barSigBass(bass.notes, b)), "bass", bars) : [];
    for (const o of runs(bars.map((b) => barSigChord(r, b)), "chords", bars)) {
      if (!out.some((x) => o.s < x.e && o.e > x.s)) out.push(o);
    }
    return out.sort((a, b) => a.s - b.s);
  }
  function ostinato(res) {
    return findOstinatos(prep(res)).map(({ t, d, bars, kind, repeats }) => ({ t, d, bars, kind, repeats }));
  }

  // ------------------------------------------------------------------ analysis shared by guide, exercises, units
  function planRows(r, bars) {
    const ends = [r.sections.length ? Math.max(...r.sections.map((s) => s.t + s.d)) : 0, bars.length ? bars[bars.length - 1].t + bars[bars.length - 1].d : 0, r.beats.length ? r.beats[r.beats.length - 1] : 0];
    const songEnd = Math.max(...ends, 1);
    const secs = r.sections.length ? [...r.sections].sort((a, b) => a.t - b.t) : [{ t: 0, d: songEnd, label: "Song", conf: 1 }];
    const rows = [];
    secs.forEach((s, si) => {
      const idx = [];
      bars.forEach((b, i) => { if (b.t >= s.t - 0.05 && b.t < s.t + s.d - 0.05) idx.push(i); });
      const chunks = Math.max(1, Math.ceil(idx.length / 8)), size = Math.max(1, Math.ceil(idx.length / chunks));
      for (let c = 0; c < chunks; c++) {
        const part = idx.slice(c * size, (c + 1) * size);
        rows.push({ t: c === 0 ? s.t : bars[part[0]].t, sIdx: si, label: s.label, firstOfSection: c === 0, barIdx: part });
      }
    });
    rows[0].t = 0;
    rows.forEach((row, i) => { row.d = (i + 1 < rows.length ? rows[i + 1].t : songEnd) - row.t; });
    return { rows, secs, songEnd };
  }

  function shapeOf(ps) {
    if (ps.length < 6) return null;
    const k = Math.floor(ps.length / 3), a = mean(ps.slice(0, k)), b = mean(ps.slice(k, ps.length - k)), c = mean(ps.slice(ps.length - k));
    if (b - Math.max(a, c) >= 2) return "arch";
    if (c - a >= 2) return "rising";
    if (a - c >= 2) return "falling";
    return null;
  }

  function build(r) {
    const bars = SC.bars(r);
    const { rows, secs } = planRows(r, bars);
    const layers = layerList(r);
    const bass = layers.find((l) => l.key === "bass");
    const ost = findOstinatos(r, bars);
    const inWin = (n, row) => n.t >= row.t - 0.05 && n.t < row.t + row.d - 0.05;
    const allAmp = layers.flatMap((l) => l.notes.map((n) => n.a == null ? 0.7 : n.a));
    const songRms = Math.sqrt(mean(allAmp.map((a) => a * a))) || 1;

    rows.forEach((row, ri) => {
      const t0 = row.t, t1 = row.t + row.d, nBars = Math.max(1, row.barIdx.length);
      row.active = layers.filter((l) => l.notes.filter((n) => inWin(n, row)).length >= 2).map((l) => l.key);
      // chord rate
      const cs = r.chords.filter((c) => c.name !== "N" && c.t < t1 - 0.05 && c.t + c.d > t0 + 0.05);
      row.chordRate = null;
      if (cs.length >= 2 && cs.every((c) => okc(c.conf))) {
        const durs = cs.map((c) => Math.min(c.t + c.d, t1) - Math.max(c.t, t0));
        const m = mean(durs), cv = m ? Math.sqrt(mean(durs.map((d) => (d - m) ** 2))) / m : 1;
        row.chordRate = { perBar: cs.length / nBars, regular: cv < 0.3, n: cs.length };
      }
      // bass signature
      row.bassSig = null;
      if (bass && row.barIdx.length) {
        const sigs = row.barIdx.map((i) => barSigBass(bass.notes, bars[i]));
        if (sigs.some(Boolean)) row.bassSig = sigs.map((s) => s || "-").join("|");
      }
      // melody shape
      const mel = layers.find((l) => l.key === "melody");
      row.shape = mel ? shapeOf(mel.notes.filter((n) => inWin(n, row)).map((n) => n.p)) : null;
      // loudness
      const amps = layers.flatMap((l) => l.notes.filter((n) => inWin(n, row)).map((n) => n.a == null ? 0.7 : n.a));
      const ratio = amps.length ? Math.sqrt(mean(amps.map((a) => a * a))) / songRms : 1;
      row.loud = ratio > 1.2 ? "louder" : ratio < 0.8 ? "softer" : "even";
      row.tex = row.active.length && row.active.length <= 2 ? "thin" : row.active.length >= 4 ? "full" : "mid";
      row.prev = ri ? rows[ri - 1] : null;
    });
    return { r, bars, rows, secs, layers, ost, bass };
  }

  // ------------------------------------------------------------------ guide
  function secLabel(r, label, style) {
    if (style !== "indian-classical") return label;
    const order = [];
    r.sections.forEach((s) => { if (!order.includes(s.label)) order.push(s.label); });
    const names = ["pallavi", "anupallavi", "charanam"], i = order.indexOf(label);
    return i >= 0 && i < 3 && order.length >= 2 ? `${names[i]} (${label})` : label;
  }

  function guideRows(b) {
    const { r, rows, secs, layers, ost } = b, style = styleOf(r);
    return rows.map((row, ri) => {
      const ev = [], facts = [];
      const add = (text, fact) => { ev.push(text); facts.push(fact); };
      const sec = secs[row.sIdx];
      // section start: new or return
      if (row.firstOfSection && ri > 0 && okc(sec.conf)) {
        const prior = secs.slice(0, row.sIdx).find((s) => s.label === sec.label && okc(s.conf));
        if (prior) add(`${sec.label} returns: the music from ${mmss(prior.t)} comes back.`, { type: "section", idx: row.sIdx, ref: secs.indexOf(prior) });
        else add(`A new part begins (${sec.label}).`, { type: "section", idx: row.sIdx });
        // vocal change
        const pv = secs[row.sIdx - 1];
        const V = { sung: "singing", rap: "rapping", scream: "screaming" };
        if (pv && okc(pv.conf) && V[pv.vocal] && V[sec.vocal] && pv.vocal !== sec.vocal) {
          add(pv.vocal === "sung" && sec.vocal === "rap" ? "The singing turns into rapping." :
            pv.vocal === "rap" && sec.vocal === "sung" ? "The rapping turns back into singing." :
            `The voice changes from ${V[pv.vocal]} to ${V[sec.vocal]}.`, { type: "vocal", idx: row.sIdx });
        }
      }
      // entries and exits
      const prevActive = row.prev ? row.prev.active : [];
      for (const key of row.active) {
        const l = layers.find((x) => x.key === key);
        if (!row.prev) add(`The ${l.name} is playing from the start.`, { type: "layer", key, t: row.t });
        else if (!prevActive.includes(key)) add(`The ${l.name} comes in.`, { type: "layer", key, t: row.t });
      }
      for (const key of prevActive) {
        if (!row.active.includes(key)) {
          const l = layers.find((x) => x.key === key);
          add(`The ${l.name} drops out.`, { type: "layer", key, t: row.t });
        }
      }
      // chord change rate
      if (row.chordRate) {
        const { perBar, regular } = row.chordRate;
        const rate = perBar >= 1.5 ? `about ${Math.round(perBar)} times in every bar` : perBar >= 0.85 ? "about once in every bar" : `about once every ${Math.round(1 / perBar)} bars`;
        add(`The chords change ${rate}, at a ${regular ? "regular (steady)" : "irregular (uneven)"} pace.`, { type: "chord-rate", t: row.t, perBar, regular });
      }
      // bass repeats
      if (row.bassSig) {
        const same = rows.slice(0, ri).find((x) => x.bassSig === row.bassSig);
        if (same) add(`The bass line plays the same pattern as at ${mmss(same.t)}.`, { type: "bass", t: row.t, ref: same.t });
      }
      // ostinato start
      for (const o of ost) {
        if (o.t >= row.t - 0.05 && o.t < row.t + row.d - 0.05) {
          add(`A repeating ${o.kind === "bass" ? "bass pattern" : "chord pattern"} (an ostinato) starts: ${o.bars} bars, played ${o.repeats} times.`, { type: "ostinato", t: o.t, kind: o.kind });
        }
      }
      // texture, dynamics (only when they change)
      if (row.tex !== "mid" && (!row.prev || row.prev.tex !== row.tex)) {
        add(row.tex === "thin" ? `Thin texture: only ${row.active.length} layers play.` : `Full texture: ${row.active.length} layers play together.`, { type: "texture", t: row.t, n: row.active.length });
      }
      if (row.loud !== "even" && (!row.prev || row.prev.loud !== row.loud)) {
        add(`This part is ${row.loud} than the song overall.`, { type: "dynamics", t: row.t, loud: row.loud });
      }
      // melody shape
      if (row.shape) {
        add(row.shape === "arch" ? "The tune rises and then falls (an arch)." : row.shape === "rising" ? "The tune rises." : "The tune falls.", { type: "melody-shape", t: row.t, shape: row.shape });
      }
      return { t: row.t, d: row.d, section: secLabel(r, row.label, style), events: ev, facts };
    });
  }
  function guide(res) { return guideRows(build(prep(res))); }

  // ------------------------------------------------------------------ exercises
  function exerciseList(b) {
    const { r, rows, secs, layers } = b, out = [];
    const style = styleOf(r);
    const mk = (o) => out.push({ choices: [], ...o, from: o.from ?? o.t, to: o.to ?? o.t + 8 });
    const bpb = r.meter.beats_per_bar;
    const bar0 = b.bars[0] ? b.bars[0].t : 0, barD = b.bars[0] ? b.bars[0].d : 2;

    if (r.downbeats.length && okc(r.meter.conf)) {
      const ch = [2, 3, 4, 5, 6].filter((x) => x !== bpb).slice(0, 3).concat(bpb).sort((x, y) => x - y);
      mk({
        id: "meter", t: bar0, from: bar0, to: bar0 + barD * 2, kind: "meter",
        question: "Listen and count along. How many beats are in each bar?", choices: ch, answer: bpb,
        explain: `Count the beats and start again whenever you hear the strong one (the downbeat). Here the count goes up to ${bpb}, so the meter is ${bpb} beats to the bar (${r.meter.label}).`,
        fact: { type: "meter", conf: r.meter.conf },
      });
      const tala = style === "indian-classical" ? (r.tala_candidates || []).filter((c) => okc(c.score) && c.score != null).sort((x, y) => y.score - x.score)[0] : null;
      const kr = tala && kriya(tala.name);
      mk({
        id: "conduct", t: bar0, from: bar0, to: bar0 + barD * 4, kind: "conduct",
        question: kr ? `Keep the ${kr.name} tala with your hands: ${kr.text}` : "Tap along with the beat. Make your first tap land on beat 1 of each bar.",
        answer: kr ? { tala: kr.name, beats: kr.beats, kriya: kr.kriya } : { beats: bpb, pattern: conducting(bpb) },
        explain: kr ? "Each hand action marks one beat of the tala cycle. Beat 1 is the clap." : `Conduct ${bpb} beats to the bar: the first beat gets the biggest movement.`,
        fact: { type: kr ? "tala" : "meter" },
      });
    }

    // new or return
    secs.forEach((s, i) => {
      if (i === 0 || !okc(s.conf)) return;
      const earlier = secs.slice(0, i);
      if (!earlier.every((e) => okc(e.conf))) return;
      const prior = earlier.find((e) => e.label === s.label);
      const labels = [...new Set(earlier.map((e) => e.label))];
      const answer = prior ? `return of ${s.label}` : "new section";
      mk({
        id: `new-or-return-${i}`, t: s.t, from: s.t, to: s.t + Math.min(s.d, 12), kind: "new-or-return",
        question: `A new part starts at ${mmss(s.t)}. Is it a new section or a return of an earlier one?`,
        choices: ["new section", ...labels.map((l) => `return of ${l}`)], answer,
        explain: prior
          ? `The music here matches the part that began at ${mmss(prior.t)}, so it is a return of ${s.label}. Songs often use a form like A B A: a part, a contrast, then the first part again.`
          : `Nothing earlier in the song sounds like this, so it is a new section. A new part usually brings contrast, as in A B A form.`,
        fact: { type: "section", idx: i },
      });
    });

    // regular harmony
    const rh = rows.filter((x) => x.chordRate);
    for (const want of [true, false]) {
      const row = rh.find((x) => x.chordRate.regular === want);
      if (!row) continue;
      mk({
        id: `regular-harmony-${want ? "yes" : "no"}`, t: row.t, from: row.t, to: row.t + Math.min(row.d, 12), kind: "regular-harmony",
        question: "Does the harmony change at a steady pace here?", choices: ["yes, steady", "no, uneven"], answer: want ? "yes, steady" : "no, uneven",
        explain: want
          ? "The chords change after equal stretches of time. This steady pace of chord changes is called the harmonic rhythm."
          : "The chords stay for different lengths of time, so the harmonic rhythm is uneven here.",
        fact: { type: "chord-rate", t: row.t },
      });
    }

    // instrument entry
    if (layers.length >= 2) {
      outer: for (const row of rows) {
        if (!row.prev) continue;
        for (const key of row.active) {
          if (row.prev.active.includes(key)) continue;
          const l = layers.find((x) => x.key === key);
          const on = l.notes.find((n) => n.t >= row.t - 0.05);
          const t = on ? on.t : row.t;
          mk({
            id: "instrument-entry", t, from: Math.max(0, t - 4), to: t + 4, kind: "instrument-entry",
            question: `Something new joins around ${mmss(t)}. Which layer just entered?`,
            choices: layers.slice(0, 5).map((x) => x.name), answer: l.name,
            explain: `The ${l.name} starts playing here. Hearing when each layer enters shows how the song is built up.`,
            fact: { type: "layer", key, t },
          });
          break outer;
        }
      }
    }

    // melody shape
    const seenShapes = new Set();
    for (const row of rows) {
      if (!row.shape || seenShapes.has(row.shape) || seenShapes.size >= 2) continue;
      seenShapes.add(row.shape);
      mk({
        id: `melody-shape-${row.shape}`, t: row.t, from: row.t, to: row.t + Math.min(row.d, 12), kind: "melody-shape",
        question: "Is the tune rising, falling, or arched (up then down) here?", choices: ["rising", "falling", "arch"], answer: row.shape,
        explain: row.shape === "arch" ? "The notes climb to a high point in the middle and then come back down."
          : row.shape === "rising" ? "The notes at the end sit higher than the notes at the start."
            : "The notes at the end sit lower than the notes at the start.",
        fact: { type: "melody-shape", t: row.t },
      });
    }

    // same bass
    const r0 = rows.find((x) => x.bassSig);
    if (r0) {
      const rest = rows.filter((x) => x !== r0 && x.t > r0.t && x.bassSig);
      for (const same of [true, false]) {
        const row = rest.find((x) => (x.bassSig === r0.bassSig) === same);
        if (!row) continue;
        mk({
          id: `same-bass-${same ? "yes" : "no"}`, t: row.t, from: row.t, to: row.t + Math.min(row.d, 12), kind: "same-bass",
          question: `Is the bass line here the same as at ${mmss(r0.t)}?`, choices: ["same", "different"], answer: same ? "same" : "different",
          explain: same ? "The bass plays the same notes in the same order as before. The bass line is the easiest way to hear that the chords are repeating."
            : "The bass plays different notes this time, which tells you the chords have changed too.",
          fact: { type: "bass", t: row.t },
        });
      }
    }
    return out.sort((a, b) => a.t - b.t);
  }
  function exercises(res) { return exerciseList(build(prep(res))); }

  // ------------------------------------------------------------------ progressions (for compare)
  function progressions(r) {
    const seq = [];
    for (const c of r.chords) {
      if (c.name === "N" || !okc(c.conf)) { seq.push(null); continue; }
      const rm = SC.roman(c.name, r.key);
      if (seq.length && seq[seq.length - 1] === rm) continue;
      seq.push(rm);
    }
    const out = [];
    for (let i = 0; i + 4 <= seq.length; i++) {
      const g = seq.slice(i, i + 4);
      if (g.some((x) => !x) || new Set(g).size < 3) continue;
      let best = null;
      for (let k = 0; k < 4; k++) { const rot = g.slice(k).concat(g.slice(0, k)).join("-"); if (best === null || rot < best) best = rot; }
      out.push({ show: g.join("–"), canon: best });
    }
    return out;
  }
  const keyFactOk = (r) => !!r.key && okc(r.key_confidence);

  // ------------------------------------------------------------------ compare
  function compare(res, library) {
    if (!Array.isArray(library) || !library.length) return [];
    const a = prep(res), ba = { r: a, bars: SC.bars(a) };
    const ostA = findOstinatos(a, ba.bars), progA = progressions(a);
    const formA = a.sections.length >= 3 && a.sections.every((s) => okc(s.conf)) ? a.sections.map((s) => s.label).join(" ") : null;
    const ragaA = (a.raga ? { name: a.raga, score: 1 } : [...(a.raga_suggestions || [])].sort((x, y) => y.score - x.score)[0]);
    const out = [];
    library.forEach((lib, i) => {
      let b;
      try { b = prep(lib); } catch (e) { return; }
      const otherId = lib.id ?? lib.job_id ?? lib.name ?? i;
      const title = lib.title || lib.name || lib.id || `Song ${i + 1}`;
      const add = (shared, text) => out.push({ otherId, title, shared, text });
      if (okc(a.meter.conf) && okc(b.meter.conf) && a.downbeats.length && b.downbeats.length
        && a.meter.beats_per_bar === b.meter.beats_per_bar && !!a.meter.compound === !!b.meter.compound) {
        add("meter", `Both songs count ${a.meter.beats_per_bar} beats to the bar (${a.meter.label}), so you can conduct them the same way.`);
      }
      const pb = progressions(b), hit = progA.find((p) => pb.some((q) => q.canon === p.canon));
      if (hit) add("progression", `Both songs go round the chord pattern ${hit.show} (chord numbers relative to the key).`);
      const ostB = findOstinatos(b);
      if (ostA.length && ostB.length) {
        const k = ostA[0].kind === ostB[0].kind ? (ostA[0].kind === "bass" ? "bass pattern" : "chord pattern") : "repeating pattern";
        add("ostinato", `Both songs are built on a repeating ${k} (an ostinato).`);
      }
      const ragaB = (b.raga ? { name: b.raga, score: 1 } : [...(b.raga_suggestions || [])].sort((x, y) => y.score - x.score)[0]);
      if (ragaA && ragaB && okc(ragaA.score) && okc(ragaB.score) && ragaA.score >= OK && ragaB.score >= OK && ragaA.name === ragaB.name) {
        add("raga", `Both songs are in the raga ${ragaA.name}, so they draw on the same set of notes.`);
      }
      if (keyFactOk(a) && keyFactOk(b) && a.key === b.key && !(a.style === "indian-classical")) {
        add("scale", `Both songs use the ${a.key} scale, so the same notes belong to both.`);
      }
      const formB = b.sections.length >= 3 && b.sections.every((s) => okc(s.conf)) ? b.sections.map((s) => s.label).join(" ") : null;
      if (formA && formB && formA === formB) add("form", `Both songs have the form ${formA}.`);
    });
    return out;
  }

  // ------------------------------------------------------------------ ragas and talas
  const SV = { S: 0, R1: 1, R2: 2, R3: 3, G1: 2, G2: 3, G3: 4, M1: 5, M2: 6, P: 7, D1: 8, D2: 9, D3: 10, N1: 9, N2: 10, N3: 11 };
  const sv = (s) => s.split(" ");
  const RAGAS = {
    Mohanam: { aro: sv("S R2 G3 P D2 S"), ava: sv("S D2 P G3 R2 S") },
    Shankarabharanam: { aro: sv("S R2 G3 M1 P D2 N3 S"), ava: sv("S N3 D2 P M1 G3 R2 S") },
    Kalyani: { aro: sv("S R2 G3 M2 P D2 N3 S"), ava: sv("S N3 D2 P M2 G3 R2 S") },
    Kharaharapriya: { aro: sv("S R2 G2 M1 P D2 N2 S"), ava: sv("S N2 D2 P M1 G2 R2 S") },
    Hindolam: { aro: sv("S G2 M1 D1 N2 S"), ava: sv("S N2 D1 M1 G2 S") },
    Hamsadhwani: { aro: sv("S R2 G3 P N3 S"), ava: sv("S N3 P G3 R2 S") },
    Abhogi: { aro: sv("S R2 G2 M1 D2 S"), ava: sv("S D2 M1 G2 R2 S") },
    Mayamalavagowla: { aro: sv("S R1 G3 M1 P D1 N3 S"), ava: sv("S N3 D1 P M1 G3 R1 S") },
    Bhairavi: { aro: sv("S R2 G2 M1 P D1 N2 S"), ava: sv("S N2 D1 P M1 G2 R2 S") },
    Kambhoji: { aro: sv("S R2 G3 M1 P D2 S"), ava: sv("S N2 D2 P M1 G3 R2 S") },
    Sriranjani: { aro: sv("S R2 G2 M1 D2 N2 S"), ava: sv("S N2 D2 M1 G2 R2 S") },
  };

  // ------------------------------------------------------------------ units
  const WESTERN_ORDER = ["instruments", "rhythm", "melody", "harmony", "bass", "form", "texture", "review"];
  const INDIAN_ORDER = ["instruments", "sruti", "tala", "raga", "melody", "harmony", "form", "review"];

  const LECT = {
    instruments: lecture(2), rhythm: lecture(3), melody: lecture(5), harmony: lecture(7), bass: lecture(8),
    form: lecture(9), texture: lecture(4), review: lecture(23),
    sruti: lecture(5), tala: lecture(3), raga: lecture(6),
  };
  const TITLES = {
    instruments: "Instruments and sound colour", rhythm: "Rhythm: beat and meter", melody: "Melody", harmony: "Harmony: the bass moves, the chords follow",
    bass: "The bass line", form: "Form, repetition and ostinato", texture: "Texture", review: "Putting it together",
    sruti: "Sruti: the drone and Sa", raga: "Raga: the notes of the tune", tala: "Tala: counting the cycle",
  };
  const EX_KINDS = {
    instruments: ["instrument-entry"], rhythm: ["meter", "conduct"], melody: ["melody-shape"], harmony: ["regular-harmony"],
    bass: ["same-bass"], form: ["new-or-return"], tala: ["meter", "conduct"],
  };

  const clipFrom = (b, t, nBars) => { const bar = b.bars[0], d = bar ? bar.d : 2; return { from: t, to: t + d * nBars }; };
  const notesIn = (notes, from, to) => notes.filter((n) => n.t >= from - 0.05 && n.t < to).map((n) => ({ ...n }));
  const firstBarsRange = (b, n) => {
    const bs = b.bars.slice(0, n);
    return bs.length ? { from: bs[0].t, to: bs[bs.length - 1].t + bs[bs.length - 1].d } : { from: 0, to: 12 };
  };
  const pitchName = (r, p) => (/b/.test(String(r.key).slice(1, 2)) ? FLAT_NAMES : NOTE_NAMES)[((p % 12) + 12) % 12];

  const paragraph = (...s) => s.filter(Boolean).map((x) => `<p>${x}</p>`).join("");

  function chordFacts(b) {
    const { r } = b;
    const good = r.chords.filter((c) => c.name !== "N" && okc(c.conf));
    const names = [...new Set(good.map((c) => c.name))];
    return { good, names };
  }

  function unitBuilders(b, ex, style) {
    const { r, rows, layers, ost } = b;
    const U = {};
    const first = firstBarsRange(b, 8);
    const melLayer = layers.find((l) => l.key === "melody"), bassLayer = layers.find((l) => l.key === "bass");
    const tala = (() => {
      if (r.tala) return kriya(r.tala);
      const c = [...(r.tala_candidates || [])].sort((x, y) => y.score - x.score)[0];
      return c && c.score >= OK ? kriya(c.name) : null;
    })();

    U.instruments = () => {
      const entries = [];
      rows.forEach((row) => {
        if (!row.prev) return;
        for (const key of row.active) if (!row.prev.active.includes(key)) entries.push({ key, t: row.t, name: layers.find((l) => l.key === key).name });
      });
      const names = layers.map((l) => l.name);
      return {
        html: paragraph(
          "Start by listening only for sound colour (timbre): what makes each instrument sound different from the others.",
          names.length ? `The analysis found ${names.length} layers in this song: ${esc(names.join(", "))}.` : "",
          ...entries.slice(0, 3).map((e) => `Listen for the ${esc(e.name)} coming in at ${mmss(e.t)}.`)),
        listen: entries.length
          ? entries.slice(0, 3).map((e) => ({ stem: stemFor(r, e.key), from: Math.max(0, e.t - 2), to: e.t + 6, prompt: `What changes when the ${e.name} comes in?` }))
          : [{ ...first, prompt: "Count how many different sounds you can pick out." }],
        play: { kind: "melody", notes: melLayer ? notesIn(melLayer.notes, first.from, first.to) : [] },
      };
    };

    U.rhythm = () => {
      const bpb = r.meter.beats_per_bar, haveMeter = okc(r.meter.conf) && r.downbeats.length;
      const pulse = [];
      if (haveMeter) b.bars.slice(0, 8).forEach((bar) => { for (let k = 0; k < bpb; k++) pulse.push({ t: bar.t + (k * bar.d) / bpb, d: bar.d / bpb * 0.5, p: k === 0 ? 67 : 60, a: k === 0 ? 0.9 : 0.5, h: "r" }); });
      return {
        html: paragraph(
          r.tempo ? `The tempo is about ${Math.round(r.tempo)} beats a minute.` : "",
          haveMeter ? `Count along: the strong beat (the downbeat) comes every ${bpb} beats, so the meter is ${bpb} beats to the bar (${esc(r.meter.label)}). ${r.meter.compound ? "Each beat splits into three." : ""}` : "The analysis is not sure about the meter, so try counting 1-2-3-4 and see what feels natural.",
          haveMeter ? `To feel it in your body, conduct it: ${CONDUCTING[bpb] ? CONDUCTING[bpb].groups.join("+") : conducting(bpb).label} beats, biggest movement on the downbeat.` : ""),
        listen: [{ ...first, prompt: "Tap the beat, then find beat 1 of the bar." }],
        play: { kind: "beats", notes: pulse },
      };
    };

    U.melody = () => {
      const notes = melLayer ? melLayer.notes : [];
      const rapped = (() => {
        const sc = r.sections.filter((s) => okc(s.conf));
        return sc.length > 0 && sc.filter((s) => s.vocal === "rap").length / sc.length > 0.5;
      })();
      const keyLine = keyFactOk(r) ? `The tune is built on the ${esc(r.key)} scale.` : "";
      let lines;
      if (style === "hiphop" && rapped) {
        lines = paragraph("This song is rapped — the loop carries the tune.", "Listen to the rhythm of the words, and then to the repeating loop underneath: the loop is what you could hum back.");
      } else {
        const lo = notes.length ? Math.min(...notes.map((n) => n.p)) : null, hi = notes.length ? Math.max(...notes.map((n) => n.p)) : null;
        const shapes = rows.filter((x) => x.shape).slice(0, 2).map((x) => `Around ${mmss(x.t)} the tune ${x.shape === "arch" ? "rises and then falls (an arch)" : x.shape === "rising" ? "rises" : "falls"}.`);
        lines = paragraph(
          keyLine, lo != null ? `The tune stays between ${midiName(lo)} and ${midiName(hi)}.` : "", ...shapes,
          "A phrase is one musical thought, like a sentence. It usually ends with a cadence, a small resting place.");
      }
      return {
        html: lines,
        listen: rows.filter((x) => x.shape).slice(0, 2).map((x) => ({ stem: stemFor(r, "melody"), from: x.t, to: x.t + Math.min(x.d, 10), prompt: "Follow the tune with your hand: up, down, or both?" })).concat(
          rows.some((x) => x.shape) ? [] : [{ stem: stemFor(r, "melody"), ...first, prompt: "Hum the tune back, then check where it goes up and down." }]),
        play: { kind: "melody", notes: notes.length ? notesIn(notes, first.from, first.to) : [] },
      };
    };

    U.harmony = () => {
      const { good, names } = chordFacts(b);
      const rom = [];
      for (const c of good) { const x = SC.roman(c.name, r.key); if (rom[rom.length - 1] !== x) rom.push(x); }
      const loop = rom.slice(0, 4).join("–");
      const parts = [
        r.texture === "drone"
          ? names.length > 1
            ? "The drone keeps sounding the home note while the chords change above it. Hum the home note, then play each chord: the ones that contain it feel settled, the others pull back to it."
            : "This song stays on one chord over its drone. Hold that chord and sing: the tune does the moving, away from home and back."
          : "Wright's trick: hear the harmony through the bass line. Play the bass on its own first and hear it move, then name the chord that sits on top.",
        names.length ? `The chords found here: ${esc(names.slice(0, 8).join(", "))}.` : "",
        rom.length >= 3 && keyFactOk(r) ? `As chord numbers (roman numerals) the first part goes ${loop}.` : "",
      ];
      if (style === "metal") {
        parts.push("Metal is often built on power chords: two-note chords made of the root and the fifth, played loud and tight. Listen for the riff, a short repeating figure the whole band locks onto.");
      }
      if (style === "jazzpop") {
        const sev = [...new Set(good.map((c) => c.name).filter((n) => { const p = SC.parseChord(n); return p && /^(m?7|maj7|m7|9|11|13|maj9)/.test(p.ext) || (p && p.ext === "ø7"); }))];
        const lines = sev.slice(0, 6).map((n) => {
          const p = SC.parseChord(n);
          const third = p.kind === "maj" ? 4 : 3, seventh = p.ext.startsWith("maj") ? 11 : 10;
          const flats = /^[A-G]b/.test(n);
          const nm = (x) => (flats ? FLAT_NAMES : NOTE_NAMES)[(p.root + x) % 12];
          return `${esc(n)} (guide tones ${nm(third)} and ${nm(seventh)})`;
        });
        parts.push(lines.length ? `Jazz-pop leans on seventh chords. In this song: ${lines.join("; ")}. A guide tone is the third or the seventh of the chord: the two notes that tell you which chord it is.` : "Jazz-pop leans on seventh chords, and the guide tones (the third and the seventh of each chord) show you which chord it is.");
      }
      const chordBars = b.bars.slice(0, 8).filter((bar) => { const c = SC.chordAt(r.chords, bar.t); return c && okc(c.conf); });
      return {
        html: paragraph(...parts),
        listen: [{ stem: stemFor(r, "bass") || (bassLayer ? undefined : stemFor(r, "melody")), ...first, prompt: r.texture === "drone" ? "Hum the home note. Does the chord above it ever change?" : "Listen to the bass alone, then name when the chord changes." }],
        play: { kind: "chords", notes: SC.leftHand(chordBars, "block", r.meter) },
      };
    };

    U.bass = () => {
      const repeats = rows.map((x, i) => ({ x, i })).filter(({ x, i }) => x.bassSig && rows.slice(0, i).some((y) => y.bassSig === x.bassSig));
      const o = ost.find((x) => x.kind === "bass");
      return {
        html: paragraph(
          bassLayer ? "The bass is the floor of the music. Its notes are usually the roots of the chords, so when the bass moves, the harmony moves." : "The analysis found no separate bass line in this song.",
          repeats.length ? `The bass plays the same pattern again at ${mmss(repeats[0].x.t)}.` : "",
          o ? `From ${mmss(o.t)} the bass repeats one ${o.bars}-bar loop ${o.repeats} times. A loop like that is called an ostinato.` : ""),
        listen: bassLayer ? [{ stem: stemFor(r, "bass"), ...(o ? { from: o.t, to: o.t + (o.d / o.repeats) * 2 } : first), prompt: "Hum the lowest line. Does it repeat?" }] : [],
        play: { kind: "bass", notes: bassLayer ? notesIn(bassLayer.notes, first.from, first.to) : [] },
      };
    };

    U.form = () => {
      const secs = r.sections.filter((s) => okc(s.conf));
      const all = r.sections.length === secs.length && secs.length > 0;
      return {
        html: paragraph(
          all ? `The parts of the song in order: ${esc(secs.map((s) => s.label).join(" "))}. Same letter means the same music coming back (form).` : "The analysis is not sure where the sections change, so listen for where the music seems to start something new.",
          ...ost.slice(0, 2).map((o) => `An ostinato starts at ${mmss(o.t)}: a ${o.bars}-bar ${o.kind === "bass" ? "bass" : "chord"} pattern repeated ${o.repeats} times.`),
          "Wright compares the repeating bass of an old Pachelbel piece with a modern pop song: the same idea, hundreds of years apart."),
        listen: (all ? secs.slice(0, 3) : []).map((s) => ({ from: s.t, to: s.t + Math.min(s.d, 10), prompt: `Section ${s.label}: is this new, or have you heard it before?` })),
        play: { kind: "melody", notes: melLayer ? notesIn(melLayer.notes, first.from, first.to) : [] },
      };
    };

    U.texture = () => {
      const lines = rows.filter((x) => x.firstOfSection).map((x) => `${esc(x.label)} (${mmss(x.t)}): ${x.active.length} layers, ${x.tex === "thin" ? "thin" : x.tex === "full" ? "full" : "medium"}.`);
      return {
        html: paragraph("Texture is how many layers play at once and how they fit together: a thin texture has one or two, a full texture has four or more.", ...lines),
        listen: rows.filter((x) => x.firstOfSection).slice(0, 3).map((x) => ({ from: x.t, to: x.t + Math.min(x.d, 10), prompt: "Count the layers you can hear." })),
        play: { kind: "melody", notes: melLayer ? notesIn(melLayer.notes, first.from, first.to) : [] },
      };
    };

    U.review = () => ({
      html: paragraph(
        "Listen to the whole song once more with the Listening Guide beside you. Tap the beat, follow the bass, and notice when parts return.",
        "Then compare it with another song you have analysed: do they share a meter, a chord pattern, or a repeating loop?"),
      listen: [{ from: 0, to: Math.min(30, rows.length ? rows[rows.length - 1].t + rows[rows.length - 1].d : 30), prompt: "Use the guide: what do you hear now that you missed the first time?" }],
      play: { kind: "melody", notes: melLayer ? notesIn(melLayer.notes, first.from, first.to) : [] },
    });

    // ---- Indian classical
    const sa = r.tonic_hz > 0 ? Math.round(69 + 12 * Math.log2(r.tonic_hz / 440)) : null;
    U.sruti = () => ({
      html: paragraph(
        "Sruti is the pitch of the drone, the steady background note that never changes. Everything in the music is heard against it.",
        sa != null ? `Sa, the home note, is about ${midiName(sa)} here (${Math.round(r.tonic_hz)} Hz). The drone sounds Sa and Pa, the fifth above it.` : "The analysis could not find Sa for this song, so choose a comfortable note and hold it as your own home note.",
        "Sing or hum the drone note first. Then listen for how the voice leaves it and comes back."),
      listen: [{ stem: stemFor(r, "bass") ? "bass" : undefined, ...first, prompt: "Hum the home note along with the drone." }],
      play: { kind: "drone", notes: sa != null ? [{ t: 0, d: 8, p: sa, a: 0.5, h: "l", svara: "Sa" }, { t: 0, d: 8, p: sa + 7, a: 0.4, h: "l", svara: "Pa" }, { t: 0, d: 8, p: sa - 12, a: 0.4, h: "l", svara: "Sa" }] : [] },
    });

    U.raga = () => {
      const given = r.raga ? { name: r.raga, score: 1 } : [...(r.raga_suggestions || [])].sort((x, y) => y.score - x.score)[0];
      const known = given && given.score >= OK ? given : null;
      const def = known && Object.keys(RAGAS).find((k) => k.toLowerCase() === String(known.name).toLowerCase());
      const notes = [], rows2 = [];
      if (def && sa != null) {
        const sequence = RAGAS[def].aro.concat(RAGAS[def].ava.slice(1));
        sequence.forEach((s, i) => {
          const topS = i === RAGAS[def].aro.length - 1;     // the upper Sa that ends the climb
          const pitch = sa + SV[s] + (topS ? 12 : 0);
          notes.push({ t: i * 0.6, d: 0.55, p: pitch, a: 0.7, h: "r", svara: s === "S" ? "Sa" : s, western: pitchName(r, pitch) });
          rows2.push(`${s === "S" ? "Sa" : s} = ${pitchName(r, pitch)}`);
        });
      }
      const gam = (r.svaras || []).filter((x) => x.gamaka && x.gamaka !== "none" && okc(x.conf)).length;
      return {
        html: paragraph(
          known ? `The best match for this song is the raga ${esc(known.name)}. A raga is a set of notes plus the way the tune moves between them.` : "The analysis is not sure which raga this is, so it will not name one.",
          def ? `Going up (arohana): ${esc(RAGAS[def].aro.join(" "))}. Going down (avarohana): ${esc(RAGAS[def].ava.join(" "))}.` : "",
          rows2.length ? `Svara next to the Western note name: ${esc(rows2.slice(0, RAGAS[def].aro.length).join(", "))}.` : "",
          gam ? `${gam} notes carry a gamaka, a slide or shake around the note. Listen for them.` : ""),
        listen: [{ stem: stemFor(r, "melody"), ...first, prompt: "Listen for the home note and the notes the tune likes to rest on." }],
        play: { kind: "scale", notes, svaras: notes.map((n) => ({ svara: n.svara, western: n.western })) },
      };
    };

    U.tala = () => ({
      html: paragraph(
        tala ? `The analysis suggests ${esc(tala.name)} tala: ${tala.beats} beats in one cycle.` : "The analysis is not sure of the tala, so just keep a steady count.",
        tala ? `Hand actions (kriya): ${esc(tala.text)}` : "",
        "Keep the cycle with your hands and listen for where the cycle starts again (beat 1 is the clap)."),
      listen: [{ ...first, prompt: "Keep the tala with your hands and find beat 1." }],
      play: { kind: "beats", notes: tala ? Array.from({ length: tala.beats * 2 }, (_, i) => ({ t: i * 0.5, d: 0.3, p: i % tala.beats === 0 ? 67 : 60, a: i % tala.beats === 0 ? 0.9 : 0.5, h: "r" })) : [] },
      kriya: tala,
    });
    return U;
  }

  function units(res) {
    const r = prep(res), b = build(r), style = styleOf(r), ex = exerciseList(b);
    const order = style === "indian-classical" ? INDIAN_ORDER : WESTERN_ORDER;
    const U = unitBuilders(b, ex, style);
    return order.map((id) => {
      const u = U[id]();
      const kinds = EX_KINDS[id] || [];
      return { id, title: TITLES[id], lecture: LECT[id], html: u.html, listen: u.listen, exercises: ex.filter((e) => kinds.includes(e.kind)), play: u.play, ...(u.kriya !== undefined ? { kriya: u.kriya } : {}) };
    });
  }

  globalThis.Lesson = {
    guide, units, exercises, ostinato, compare, scoreTaps, conducting, kriya,
    CONDUCTING, KRIYA, RAGAS, WESTERN_ORDER, INDIAN_ORDER, lecture,
  };
})();
