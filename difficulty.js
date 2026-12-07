// Difficulty as a measure (spec Revision 4): score(arrangement, target) -> {score 0..100, parts}.
// Sets globalThis.Difficulty. Pure. Each part is normalised to 0..1 by a fixed cap, so the
// parts are comparable and the score rises with the thing being measured.
// The bansuri and harmonica scores look pitches up through globalThis.Instruments.notate
// at call time (both files are loaded together by the page).
(function () {
  "use strict";
  const CAPS = {
    nps: 8,            // keyboard: notes per second per hand
    polyphony: 4,      // keyboard: simultaneous notes
    displacement: 24,  // keyboard: hand movement, semitones per second
    span: 16,          // keyboard: widest chord/hand span, semitones
    changesPerBar: 1.5, guitarNps: 6, fretMove: 5,
    halfHolesPerMin: 20, bendsPerMin: 20,
    leap: 12,          // mean absolute interval, semitones
    monoNps: 4, voiceNps: 5, voiceRange: 24,
  };
  const LEVEL_TO_SCORE = { 1: 20, 2: 50, 3: 80 };
  const NATURAL = new Set([0, 2, 4, 5, 7, 9, 11]);   // C major holes (Sa = C), shifted by opts.sa

  const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
  const mod12 = (n) => ((n % 12) + 12) % 12;
  const r4 = (x) => Math.round(x * 10000) / 10000;
  const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);

  function toNotes(arr) {
    if (Array.isArray(arr)) return arr;
    return (arr && arr.notes) || [];
  }
  function spanOf(notes) {
    if (!notes.length) return 0;
    const t0 = Math.min(...notes.map((n) => n.t));
    const t1 = Math.max(...notes.map((n) => n.t + (n.d || 0)));
    return Math.max(t1 - t0, 1);
  }
  const byTime = (a) => [...a].sort((x, y) => x.t - y.t || x.p - y.p);

  // onset groups (notes within 30 ms) -> [{t, lo, hi, mid}]
  function groups(notes) {
    const out = [];
    for (const n of byTime(notes)) {
      const g = out[out.length - 1];
      if (g && n.t - g.t < 0.03) { g.lo = Math.min(g.lo, n.p); g.hi = Math.max(g.hi, n.p); g.sum += n.p; g.n++; }
      else out.push({ t: n.t, lo: n.p, hi: n.p, sum: n.p, n: 1 });
    }
    for (const g of out) g.mid = g.sum / g.n;
    return out;
  }
  function maxOverlap(notes) {
    const ev = [];
    for (const n of notes) { ev.push([n.t, 1]); ev.push([n.t + Math.max(n.d || 0, 0.01), -1]); }
    ev.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    let cur = 0, best = 0;
    for (const [, d] of ev) { cur += d; best = Math.max(best, cur); }
    return best;
  }
  const handOf = (n) => (n.h === "l" || n.h === "r" ? n.h : n.p < 60 ? "l" : "r");

  function finish(parts, weights) {
    let s = 0;
    for (const k of Object.keys(weights)) { parts[k] = r4(clamp01(parts[k])); s += weights[k] * parts[k]; }
    return { score: Math.round(100 * s * 10) / 10, parts };
  }
  const zero = (weights) => finish(Object.fromEntries(Object.keys(weights).map((k) => [k, 0])), weights);

  // ------------------------------------------------------------ keyboard
  const W_KEY = { nps: 0.35, polyphony: 0.25, displacement: 0.25, span: 0.15 };
  function keyboard(notes) {
    if (!notes.length) return zero(W_KEY);
    const dur = spanOf(notes);
    const hands = { l: [], r: [] };
    for (const n of notes) hands[handOf(n)].push(n);
    let nps = 0, disp = 0, span = 0;
    for (const h of ["l", "r"]) {
      const ns = hands[h];
      if (!ns.length) continue;
      nps = Math.max(nps, ns.length / dur);
      const g = groups(ns);
      let moved = 0;
      for (let i = 1; i < g.length; i++) moved += Math.abs(g[i].mid - g[i - 1].mid);
      disp = Math.max(disp, moved / dur);
      for (const x of g) span = Math.max(span, x.hi - x.lo);
    }
    return finish({
      nps: nps / CAPS.nps, polyphony: maxOverlap(notes) / CAPS.polyphony,
      displacement: disp / CAPS.displacement, span: span / CAPS.span,
    }, W_KEY);
  }

  // ------------------------------------------------------------ guitar
  const OPEN = {
    maj: new Set([0, 9, 7, 4, 2]), min: new Set([9, 4, 2]),
    "7": new Set([0, 7, 9, 4, 2, 11]), maj7: new Set([0, 9, 2, 5, 7]), m7: new Set([9, 4, 2]),
    sus2: new Set([9, 2, 0, 7]), sus4: new Set([9, 2, 4, 0, 7]),
  };
  // chord name -> {open, barre, fret, ext}; power chords and unknown names count as open
  function chordInfo(name) {
    const S = globalThis.SongCore;
    const c = S && S.parseChord(name);
    if (!c) return null;
    const ext = c.ext || "";
    let key = null;
    if (c.kind === "maj") key = ext === "" || ext === "6" ? "maj" : ext === "7" ? "7" : ext === "maj7" ? "maj7" : null;
    else if (c.kind === "min") key = ext === "" ? "min" : ext === "7" ? "m7" : null;
    else if (c.kind === "sus") key = ext === "sus2" ? "sus2" : ext === "sus4" || ext === "sus" ? "sus4" : null;
    else if (c.kind === "pow") key = "pow";
    const open = key === "pow" || (key !== null && OPEN[key].has(c.root));
    const fret = Math.min(mod12(c.root - 4), mod12(c.root - 9));   // E-shape / A-shape barre position
    return { root: c.root, kind: c.kind, ext, open, barre: !open, fret };
  }

  const ROLE_W = { strum: 0.5, arp: 1, bass: 1, melody: 2.5 };
  // weight of each onset group = the heaviest role in it (unknown roles weigh 1)
  function groupsByRole(notes) {
    const out = [];
    let cur = null;
    for (const n of notes.slice().sort((a, b) => a.t - b.t)) {
      const w = ROLE_W[n.role] != null ? ROLE_W[n.role] : 1;
      if (cur && n.t - cur.t < 0.03) cur.w = Math.max(cur.w, w);
      else { cur = { t: n.t, w }; out.push(cur); }
    }
    return out.map((g) => g.w);
  }
  const W_GTR ={ changes: 0.25, barre: 0.2, stretch: 0.2, density: 0.25, position: 0.1 };
  function guitar(arr, opts) {
    const notes = toNotes(arr), chords = (arr && arr.chords) || [];
    if (!notes.length && !chords.length) return zero(W_GTR);
    const infos = chords.map((c) => chordInfo(c.name)).filter(Boolean);
    let changes = 0;
    for (let i = 1; i < chords.length; i++) if (chords[i].name !== chords[i - 1].name) changes++;
    let cdur = 0;
    if (chords.length) cdur = Math.max(chords[chords.length - 1].t + chords[chords.length - 1].d - chords[0].t, 1);
    const barSec = (opts && opts.barSec) || (arr && arr.barSec) || 2.4;
    const barre = infos.length ? infos.filter((x) => x.barre).length / infos.length : 0;
    const stretch = infos.length
      ? mean(infos.map((x) => (x.barre ? Math.min(1, 0.4 + x.fret / 8) : 0) + (x.ext && x.ext !== "" ? 0.25 : 0)))
      : 0;
    const ndur = spanOf(notes);
    // events per second, weighted by how hard the gesture is: a strum is easy, picking an arpeggio
    // is harder, a fretted melody over a bass line needs two independent voices (hardest)
    let load = 0;
    for (const g of groupsByRole(notes)) load += g;
    const density = notes.length ? load / ndur / CAPS.guitarNps : 0;
    // fretting-hand movement along a single-note line (notes carry {string, fret} from the tab)
    const line = byTime(notes.filter((n) => n.fret != null && n.role !== "bass"));
    const moves = [];
    for (let i = 1; i < line.length; i++) moves.push(Math.abs(line[i].fret - line[i - 1].fret) + 0.5 * Math.abs(line[i].string - line[i - 1].string));
    return finish({
      changes: cdur ? changes / (cdur / barSec) / CAPS.changesPerBar : 0,
      barre, stretch, density, position: mean(moves) / CAPS.fretMove,
    }, W_GTR);
  }

  // ------------------------------------------------------------ monophonic
  const mono = (notes) => byTime(notes);
  function leapOf(ns) {
    const d = [];
    for (let i = 1; i < ns.length; i++) d.push(Math.abs(ns[i].p - ns[i - 1].p));
    return mean(d) / CAPS.leap;
  }
  const W_BAN = { halfHoles: 0.45, leaps: 0.25, tempo: 0.3 };
  function bansuri(arr, opts) {
    const ns = mono(toNotes(arr));
    if (!ns.length) return zero(W_BAN);
    const sa = (opts && opts.sa) || 0, dur = spanOf(ns);
    const half = ns.filter((n) => !NATURAL.has(mod12(n.p - sa))).length;
    return finish({
      halfHoles: half / (dur / 60) / CAPS.halfHolesPerMin,
      leaps: leapOf(ns), tempo: ns.length / dur / CAPS.monoNps,
    }, W_BAN);
  }
  const W_HAR = { bends: 0.5, leaps: 0.2, tempo: 0.3 };
  function harmonica(arr) {
    const ns = mono(toNotes(arr));
    if (!ns.length) return zero(W_HAR);
    const I = globalThis.Instruments;
    const dur = spanOf(ns);
    const bends = ns.filter((n) => {
      const x = I.notate(n.p, "harmonica");
      return x.playable === false || x.bend > 0;
    }).length;
    return finish({
      bends: bends / (dur / 60) / CAPS.bendsPerMin,
      leaps: leapOf(ns), tempo: ns.length / dur / CAPS.monoNps,
    }, W_HAR);
  }
  const W_VOI = { range: 0.35, leaps: 0.2, tempo: 0.45 };
  function voice(arr) {
    const ns = mono(toNotes(arr));
    if (!ns.length) return zero(W_VOI);
    const ps = ns.map((n) => n.p), dur = spanOf(ns);
    return finish({
      range: (Math.max(...ps) - Math.min(...ps)) / CAPS.voiceRange,
      leaps: leapOf(ns), tempo: ns.length / dur / CAPS.voiceNps,
    }, W_VOI);
  }

  const TARGETS = { keyboard, guitar, bansuri, harmonica, voice };
  function score(arrangement, target, opts) {
    const f = TARGETS[target || "keyboard"];
    if (!f) throw new Error("unknown target " + target);
    return f(f === guitar ? arrangement : toNotes(arrangement), opts);
  }
  const scoreToLevel = (d) => (d < 35 ? 1 : d < 65 ? 2 : 3);

  globalThis.Difficulty = { score, caps: CAPS, levelToScore: LEVEL_TO_SCORE, scoreToLevel, chordInfo };
})();
