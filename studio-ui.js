// "Play it on / make it yours" controls (spec Revisions 3, 4, 6).
// Plain script: sets globalThis.StudioUI = { mount(container, res, {onChange, playNotes, songName}), _pure }.
// Needs SongCore, Arrange, Instruments, Difficulty. The original result is never mutated: every choice is an
// override (overrides.instrument / .cover / .notation), saved in localStorage "pianoCoachEdits:<songName>".
(function () {
  "use strict";
  const G = globalThis;
  const mod12 = (n) => ((n % 12) + 12) % 12;
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const has = (v) => v !== undefined && v !== null;

  const TARGETS = [
    ["keyboard", "Keyboard"], ["guitar", "Guitar"], ["bansuri", "Bansuri"],
    ["harmonica", "Harmonica"], ["voice", "Voice"],
  ];
  const STYLE_CHOICES = [
    ["", "auto (by the song's style)"], ["western", "western"], ["romantic-jazz", "romantic-jazz"], ["metal", "metal"],
    ["hiphop", "hiphop"], ["jazzpop", "jazzpop"], ["synthpop", "synthpop"], ["folk", "folk"], ["indian-film", "indian"],
  ];
  const PRESETS = [["Easy", 20], ["Medium", 50], ["Hard", 80]];
  const POSITION_TONIC = { 1: 0, 2: 7, 3: 2 };   // harp C: 1st = C, 2nd = G, 3rd = D

  // ======================================================================= pure: overrides <-> state
  function blankState() {
    return { target: "keyboard", fit: null, difficulty: null, flutebox: null, style: null, reharm: null, arc: null,
      sectionStyles: {}, sources: null, system: null, guitar: null };
  }
  // sparse: only what the user changed
  function stateToOverrides(s) {
    const out = {}, put = (g, k, v) => { (out[g] || (out[g] = {}))[k] = v; };
    if (s.target && s.target !== "keyboard") put("instrument", "target", s.target);
    if (has(s.fit)) put("instrument", "fit", { ...s.fit });
    if (has(s.difficulty)) put("instrument", "difficulty", s.difficulty);
    if (has(s.flutebox)) put("instrument", "flutebox", !!s.flutebox);
    if (has(s.style)) put("cover", "style", s.style);
    if (has(s.reharm)) put("cover", "reharm", s.reharm);
    if (has(s.arc)) put("cover", "arc", !!s.arc);
    if (s.sectionStyles && Object.keys(s.sectionStyles).length) put("cover", "sectionStyles", { ...s.sectionStyles });
    if (has(s.sources)) put("cover", "sources", s.sources.slice());
    if (has(s.system)) put("notation", "system", s.system);
    if (has(s.guitar)) put("notation", "guitar", s.guitar);
    return out;
  }
  function overridesToState(ov) {
    const s = blankState(), i = (ov && ov.instrument) || {}, c = (ov && ov.cover) || {}, n = (ov && ov.notation) || {};
    if (TARGETS.some((t) => t[0] === i.target)) s.target = i.target;
    if (i.fit && typeof i.fit === "object") s.fit = { ...i.fit };
    if (typeof i.difficulty === "number") s.difficulty = Math.max(0, Math.min(100, i.difficulty));
    if (has(i.flutebox)) s.flutebox = !!i.flutebox;
    if (typeof c.style === "string") s.style = c.style;
    if ([0, 1, 2].includes(c.reharm)) s.reharm = c.reharm;
    if (has(c.arc)) s.arc = !!c.arc;
    if (c.sectionStyles && typeof c.sectionStyles === "object") s.sectionStyles = { ...c.sectionStyles };
    if (Array.isArray(c.sources)) s.sources = c.sources.slice();
    if (typeof n.system === "string") s.system = n.system;
    if (typeof n.guitar === "string") s.guitar = n.guitar;
    return s;
  }
  // "group.key" -> a copy of overrides without exactly that key (the group goes when it empties)
  function resetKey(ov, path) {
    const [g, k] = path.split("."), out = {};
    for (const [gk, gv] of Object.entries(ov || {})) {
      if (gk !== g || !gv || typeof gv !== "object") { out[gk] = gv; continue; }
      const rest = {};
      for (const [kk, vv] of Object.entries(gv)) if (kk !== k) rest[kk] = vv;
      if (Object.keys(rest).length) out[gk] = rest;
    }
    return out;
  }
  const OVERRIDE_GROUPS = ["instrument", "cover", "notation"];
  function resetAll(ov) {   // only the studio's own groups; any other override stays
    const out = {};
    for (const [k, v] of Object.entries(ov || {})) if (!OVERRIDE_GROUPS.includes(k)) out[k] = v;
    return out;
  }
  function isSet(ov, path) {
    const [g, k] = path.split(".");
    return !!(ov && ov[g] && has(ov[g][k]));
  }

  // ======================================================================= pure: choosing the fit
  function sameFit(a, b) {
    return a && b && a.shift === b.shift && (a.octave || 0) === (b.octave || 0) && (a.capo || 0) === (b.capo || 0);
  }
  function fitToChoice(f) {
    const c = { shift: f.shift };
    if (f.octave) c.octave = f.octave;
    if (f.capo) c.capo = f.capo;
    if (f.position) c.position = f.position;
    return c;
  }
  // -> {choice, index (0..2, or -1 for a manual one), auto}
  function chooseFit(fits, fitOv) {
    if (!fits || !fits.length) return { choice: fitOv ? { ...fitOv } : { shift: 0 }, index: -1, auto: !fitOv };
    if (!fitOv) return { choice: fitToChoice(fits[0]), index: 0, auto: true };
    const i = fits.findIndex((f) => sameFit(fitToChoice(f), fitOv));
    return { choice: { ...fitOv }, index: i, auto: false };
  }
  // manual harmonica position: the shift (-6..+5) that puts the song's tonic on that position's key
  function positionShift(key, position) {
    const m = /^([A-Ga-g])([#b]?)/.exec(String(key || "C"));
    const base = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 }[m ? m[1].toUpperCase() : "C"];
    const tonic = mod12(base + (m && m[2] === "#" ? 1 : m && m[2] === "b" ? -1 : 0));
    const want = POSITION_TONIC[position];
    if (want == null) return 0;
    const d = mod12(want - tonic);
    return d > 6 ? d - 12 : d;
  }

  // ======================================================================= pure: state -> arrangement
  function drumOnsets(res) {
    const out = [];
    for (const [k, v] of Object.entries((res && res.layers) || {})) {
      if (/drum|perc/i.test(k) || /drum|perc/i.test(v.instrument || "")) for (const n of v.notes || []) out.push({ t: n.t, p: n.p });
    }
    return out.sort((a, b) => a.t - b.t);
  }
  function coverOpts(s) {
    const o = {};
    if (s.style) o.style = s.style;
    if (has(s.reharm)) o.reharm = s.reharm;
    if (has(s.arc)) o.arc = !!s.arc;
    if (s.sectionStyles && Object.keys(s.sectionStyles).length) o.sectionStyles = { ...s.sectionStyles };
    if (Array.isArray(s.sources)) o.sources = s.sources.slice();
    return o;
  }
  const customCover = (o) => Object.keys(o).length > 0;
  // options for Instruments.arrange
  function arrangeOptions(res, s, fitChoice) {
    const o = {};
    if (fitChoice) {
      o.shift = fitChoice.shift || 0;
      if (fitChoice.octave) o.octave = fitChoice.octave;
      if (fitChoice.capo) o.capo = fitChoice.capo;
    }
    if (s.target === "keyboard") {
      const c = coverOpts(s);
      Object.assign(o, c);
      if (has(s.difficulty)) {
        // a chosen texture/style fixes the cover; the slider then only picks the named level
        if (customCover(c)) o.level = G.Difficulty.scoreToLevel(s.difficulty);
        else o.difficulty = s.difficulty;
      }
    } else if (has(s.difficulty)) o.difficulty = s.difficulty;
    if (s.target === "bansuri" && s.flutebox) { o.flutebox = true; o.drumOnsets = drumOnsets(res); }
    return o;
  }
  function melodyOf(res) {
    return (((G.SongCore.normalizeResult(res).layers || {}).melody || {}).notes) || [];
  }
  function fitsFor(res, s) {
    const I = G.Instruments, r = G.SongCore.normalizeResult(res);
    try {
      return I.fit(s.target === "guitar" ? null : melodyOf(r), r.chords, s.target, { key: r.key }) || [];
    } catch (e) { return []; }
  }
  // everything the page shows, from the original result + the user's state
  function build(res0, s) {
    const res = G.SongCore.applyOverrides(res0) || res0;   // song-level edits only; never mutates res0
    const r = G.SongCore.normalizeResult(res);
    const fits = fitsFor(r, s), fc = chooseFit(fits, s.fit);
    const opts = arrangeOptions(r, s, fc.choice);
    const arr = G.Instruments.arrange(r, s.target, opts);
    let reharms = [], sectionStyles = arr.sectionStyles || {}, problems = [];
    if (s.target === "keyboard") {
      const cv = G.Arrange.cover(r, { ...coverOpts(s), level: arr.level || 2 });
      reharms = cv.reharms || [];
      sectionStyles = cv.sectionStyles || sectionStyles;
      try { problems = G.Arrange.check(arr.notes, { level: arr.level || 2 }).problems || []; } catch (e) { /* ignore */ }
    }
    return { res: r, fits, fit: fc, opts, arr, reharms, sectionStyles, problems, score: arr.score };
  }
  const sectionLabels = (res) => [...new Set(((res && res.sections) || []).map((x) => String(x.label)))];
  const sourceLayers = (res) => Object.keys((res && res.layers) || {}).filter((k) => k !== "melody");

  // ======================================================================= pure: notation
  const fmtMark = (n, text) => (n.folded ? text + "*" : text);
  const barOf = (bars, t) => {
    let i = 0;
    while (i + 1 < bars.length && bars[i + 1].t <= t + 0.02) i++;
    return i;
  };
  function groupByBar(notes, bars) {
    const out = bars.map(() => []);
    if (!bars.length) return out;
    for (const n of notes.slice().sort((a, b) => a.t - b.t)) out[barOf(bars, n.t)].push(n);
    return out;
  }
  const sargamOf = (p) => G.Instruments.notate(p, "bansuri").text;
  function noteText(p, system) {
    const w = G.Instruments.notate(p, "keyboard").name;
    if (system === "sargam") return sargamOf(p);
    if (system === "both") return w + "/" + sargamOf(p);
    return w;
  }
  function keyboardLines(notes, bars, system) {
    const per = groupByBar(notes.filter((n) => n.type !== "pedal"), bars);
    return per.map((ns, i) => {
      const byT = new Map();
      for (const n of ns) { const k = n.t.toFixed(2); (byT.get(k) || byT.set(k, []).get(k)).push(n); }
      const hand = (h) => [...byT.values()].map((g) => {
        const sel = g.filter((n) => (n.h === "l" ? "l" : "r") === h).sort((a, b) => a.p - b.p);
        return sel.length ? sel.map((n) => fmtMark(n, noteText(n.p, system))).join("+") : null;
      }).filter(Boolean).join(" ");
      return `Bar ${i + 1} (${bars[i].chord})  R: ${hand("r") || "-"}   L: ${hand("l") || "-"}`;
    });
  }
  function voiceTokens(notes, words, system) {
    return notes.slice().sort((a, b) => a.t - b.t).map((n) => {
      const w = (words || []).filter((x) => x.t >= n.t - 0.05 && x.t < n.t + n.d - 0.01).map((x) => x.w).join(" ");
      return { note: fmtMark(n, noteText(n.p, system || "western")), word: w, t: n.t };
    });
  }
  function voiceLines(notes, words, bars, system) {
    const toks = voiceTokens(notes, words, system);
    const per = bars.map(() => []);
    for (const k of toks) if (bars.length) per[barOf(bars, k.t)].push(k);
    return per.map((ks, i) => `Bar ${i + 1}  ` + ks.map((k) => k.note + (k.word ? ` "${k.word}"` : "")).join("  "));
  }
  // harmonica: tab tokens like 4, -4, -3'
  function harmonicaToken(n) {
    const x = G.Instruments.notate(n.p, "harmonica");
    return x.playable ? fmtMark(n, x.text) : "?";
  }
  function harmonicaTab(notes, bars) {
    const sorted = notes.slice().sort((a, b) => a.t - b.t);
    if (!bars || !bars.length) return sorted.map(harmonicaToken).join(" ");
    return groupByBar(sorted, bars).map((ns, i) => `Bar ${i + 1}  ` + ns.map(harmonicaToken).join(" ")).join("\n");
  }
  // bansuri: 6 holes, index 0 nearest the mouth; 1 open, 0 covered, 0.5 half
  function bansuriSvg(holes) {
    const cx = 14, ys = [14, 36, 58, 86, 108, 130];
    const parts = [`<svg class="hole-diagram" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 28 148" width="28" height="74" role="img" aria-label="${esc(holes.map((h) => (h === 1 ? "open" : h === 0 ? "covered" : "half")).join(" "))}">`,
      `<rect x="9" y="2" width="10" height="144" rx="5" fill="none" stroke="currentColor" stroke-width="1"/>`];
    holes.forEach((h, i) => {
      const y = ys[i], st = h === 1 ? "open" : h === 0 ? "covered" : "half";
      parts.push(`<circle data-state="${st}" cx="${cx}" cy="${y}" r="6" fill="${st === "covered" ? "currentColor" : "none"}" stroke="currentColor" stroke-width="1.2"/>`);
      if (st === "half") parts.push(`<path data-half="1" d="M${cx} ${y - 6}A6 6 0 0 0 ${cx} ${y + 6}Z" fill="currentColor" opacity="0.55"/>`);
    });
    parts.push("</svg>");
    return parts.join("");
  }
  function bansuriItems(notes) {
    return notes.slice().sort((a, b) => a.t - b.t).map((n) => {
      const x = G.Instruments.notate(n.p, "bansuri");
      return { t: n.t, sargam: x.text, western: x.western, holes: x.holes, half: x.halfHole, folded: !!n.folded };
    });
  }
  function bansuriLines(notes, bars, system) {
    const items = bansuriItems(notes), per = bars.map(() => []);
    for (const k of items) if (bars.length) per[barOf(bars, k.t)].push(k);
    const f = (k) => (system === "western" ? k.western : system === "sargam" ? k.sargam : `${k.sargam} (${k.western})`) + (k.folded ? "*" : "");
    return per.map((ks, i) => `Bar ${i + 1}  ` + ks.map(f).join("  "));
  }
  function beatboxLine(beats, bars) {
    if (!beats || !beats.length) return "";
    const per = bars.map(() => []);
    for (const b of beats) if (bars.length) per[barOf(bars, b.t)].push(b.syl);
    return per.map((s, i) => `Bar ${i + 1}  ` + (s.join(" ") || "-")).join("\n");
  }

  // guitar chord diagrams. frets for strings 6..1; -1 muted, 0 open
  const SHAPES = {
    C: "x32010", D: "xx0232", E: "022100", G: "320003", A: "x02220", Am: "x02210", Dm: "xx0231", Em: "022000",
    A7: "x02020", B7: "x21202", C7: "x32310", D7: "xx0212", E7: "020100", G7: "320001", Cmaj7: "x32000",
    Fmaj7: "xx3210", Am7: "x02010", Em7: "022030", Dm7: "xx0211", Asus2: "x02200", Asus4: "x02230", Dsus2: "xx0230",
    Dsus4: "xx0233", Esus4: "022200", F: "133211",
  };
  const fretsOf = (s) => (s.includes(",") ? s.split(",") : s.split("")).map((c) => (c === "x" ? -1 : +c));
  function shapeFrets(name) {
    const nm = String(name).split("/")[0];
    if (SHAPES[nm]) return fretsOf(SHAPES[nm]);
    const c = G.SongCore.parseChord(nm);
    if (!c || (c.ext && c.ext !== "") || !["maj", "min"].includes(c.kind)) return null;
    const f = mod12(c.root - 4);   // E-shape barre
    if (f === 0) return fretsOf(c.kind === "maj" ? SHAPES.E : SHAPES.Em);
    return c.kind === "maj" ? [f, f + 2, f + 2, f + 1, f, f] : [f, f + 2, f + 2, f, f, f];
  }
  function chordDiagramSvg(name) {
    const fr = shapeFrets(name);
    if (!fr) return `<svg class="chord-diagram" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 60 78" width="60" height="78"><text x="30" y="14" text-anchor="middle" font-size="11" fill="currentColor">${esc(name)}</text><text x="30" y="46" text-anchor="middle" font-size="9" fill="currentColor" opacity="0.6">no diagram</text></svg>`;
    const fretted = fr.filter((f) => f > 0), lo = fretted.length ? Math.min(...fretted) : 1;
    const base = Math.max(...fr) > 4 ? lo : 1;
    const x0 = 10, dx = 8, y0 = 24, dy = 11;
    const p = [`<svg class="chord-diagram" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 60 84" width="60" height="84" role="img" aria-label="${esc(name)} chord">`,
      `<text x="30" y="11" text-anchor="middle" font-size="11" font-weight="600" fill="currentColor">${esc(name)}</text>`];
    if (base > 1) p.push(`<text x="${x0 + 5 * dx + 4}" y="${y0 + 8}" font-size="7" fill="currentColor">${base}fr</text>`);
    for (let i = 0; i < 6; i++) p.push(`<line x1="${x0 + i * dx}" y1="${y0}" x2="${x0 + i * dx}" y2="${y0 + 4 * dy}" stroke="currentColor" stroke-width="0.8"/>`);
    for (let j = 0; j <= 4; j++) p.push(`<line x1="${x0}" y1="${y0 + j * dy}" x2="${x0 + 5 * dx}" y2="${y0 + j * dy}" stroke="currentColor" stroke-width="${j === 0 && base === 1 ? 2.2 : 0.8}"/>`);
    fr.forEach((f, i) => {
      const x = x0 + i * dx;
      if (f < 0) p.push(`<text x="${x}" y="${y0 - 4}" text-anchor="middle" font-size="8" fill="currentColor">x</text>`);
      else if (f === 0) p.push(`<circle cx="${x}" cy="${y0 - 6}" r="2.4" fill="none" stroke="currentColor" stroke-width="0.9"/>`);
      else p.push(`<circle data-fret="${f}" cx="${x}" cy="${y0 + (f - base + 0.5) * dy}" r="3.3" fill="currentColor"/>`);
    });
    p.push("</svg>");
    return p.join("");
  }
  function strumArrows(strum, bar, bpb) {
    const slots = 2 * (bpb || 4), cells = new Array(slots).fill("·");
    for (const s of strum || []) {
      if (s.t >= bar.t - 0.02 && s.t < bar.t + bar.d - 0.02) cells[Math.min(slots - 1, Math.round(((s.t - bar.t) / bar.d) * slots))] = s.dir === "D" ? "↓" : "↑";
    }
    return cells.join(" ");
  }
  function guitarTabText(notes, perLine) {
    const ns = notes.filter((n) => n.string != null).sort((a, b) => a.t - b.t), names = ["e", "B", "G", "D", "A", "E"];
    const out = [];
    for (let i = 0; i < ns.length; i += perLine || 16) {
      const chunk = ns.slice(i, i + (perLine || 16)), rows = names.map((nm) => nm + "|");
      for (const n of chunk) {
        const f = String(n.fret), w = Math.max(2, f.length + 1);
        rows.forEach((r, k) => { rows[k] = r + (k === n.string - 1 ? f.padEnd(w, "-") : "-".repeat(w)); });
      }
      out.push(rows.map((r) => r + "|").join("\n"));
    }
    return out.join("\n\n");
  }
  function guitarRows(arr, bars, bpb) {
    return bars.map((b, i) => {
      const c = (arr.chords || []).find((x) => x.t <= b.t + 0.05 && b.t + 0.05 < x.t + x.d);
      return { bar: i + 1, chord: c ? c.name : "-", shape: c ? c.shape : null, arrows: strumArrows(arr.strum, b, bpb) };
    });
  }
  function uniqueShapes(arr) {
    const seen = [];
    for (const c of arr.chords || []) if (c.shape && !seen.includes(c.shape)) seen.push(c.shape);
    return seen;
  }

  const midiFileName = (songName, target) =>
    (String(songName || "song").trim().replace(/[\\/:*?"<>|]+/g, "").replace(/\s+/g, "-") || "song") + "-" + target + ".mid";

  // ======================================================================= pure: whole notation as HTML
  function notationHtml(b, s) {
    const arr = b.arr, bars = G.SongCore.bars(b.res), bpb = b.res.meter.beats_per_bar, notes = arr.notes || [];
    const pre = (t) => `<pre class="notation">${esc(t)}</pre>`;
    const folded = notes.some((n) => n.folded) ? `<p class="hint">* octave-folded to fit the range, never dropped.</p>` : "";
    switch (s.target) {
      case "keyboard":
        return pre(keyboardLines(notes, bars, s.system || "western").join("\n")) + folded;
      case "voice": {
        const sys = s.system || "western";
        const toks = voiceTokens(notes, b.res.words, sys);
        const per = bars.map(() => []);
        for (const k of toks) if (bars.length) per[barOf(bars, k.t)].push(k);
        return `<div class="notation">` + per.map((ks, i) => `<div class="vbar"><span class="bn">Bar ${i + 1}</span>` + ks.map((k) =>
          `<span class="vt"><b>${esc(k.note)}</b><i>${esc(k.word)}</i></span>`).join("") + `</div>`).join("") + `</div>` + folded;
      }
      case "harmonica":
        return pre(harmonicaTab(notes, bars)) + `<p class="hint">Number = hole. A minus sign means draw, no sign means blow, and ' marks a bend (blow/draw semitones lower).</p>` + folded;
      case "bansuri": {
        const sys = s.system || "both", items = bansuriItems(notes);
        const per = bars.map(() => []);
        for (const k of items) if (bars.length) per[barOf(bars, k.t)].push(k);
        const cell = (k) => `<span class="bn-note${k.half ? " half" : ""}">${bansuriSvg(k.holes)}<b>${esc(sys === "western" ? k.western : k.sargam)}${k.folded ? "*" : ""}</b>${sys === "both" ? `<i>${esc(k.western)}</i>` : ""}</span>`;
        let h = `<div class="notation bansuri">` + per.map((ks, i) => `<div class="vbar"><span class="bn">Bar ${i + 1}</span>${ks.map(cell).join("")}</div>`).join("") + `</div>`;
        h += `<p class="hint">Sa = C. Holes: filled = covered, empty = open, half-shaded = half-hole. Mouth end on top.</p>`;
        if (s.flutebox) {
          const line = beatboxLine(arr.beatbox, bars);
          h += `<h4>Flutebox beat line (B kick, K snare, Pf clap, ts hat)</h4>` + (line ? pre(line) : `<p class="hint">No drum hits in this result, so there is no beat line.</p>`);
        }
        return h + folded;
      }
      case "guitar": {
        const mode = s.guitar || (arr.level >= 3 ? "tab" : "diagrams");
        if (mode === "tab" || arr.level >= 3) {
          const t = guitarTabText(notes, 14);
          return t ? pre(t) : `<p class="hint">No tab for this level; showing chords instead.</p>`;
        }
        const shapes = uniqueShapes(arr).map(chordDiagramSvg).join("");
        const rows = guitarRows(arr, bars, bpb);
        const how = arr.level === 2 ? "Fingerpick each shape from the low string up and back (8 per bar)." : "↓ down-strum, ↑ up-strum, · rest. Eight slots per bar.";
        return `<div class="diagrams">${shapes}</div>` + pre(rows.map((r) => `Bar ${String(r.bar).padStart(2)}  ${r.chord.padEnd(6)} ${arr.level === 2 ? "arpeggio" : r.arrows}`).join("\n")) + `<p class="hint">${esc(how)}${arr.chords && arr.chords.some((c) => !c.open) ? " Barre chords appear without the open-shape marks." : ""}</p>`;
      }
      default: return "";
    }
  }

  // ======================================================================= DOM
  // colours come from app.css: every page that shows the studio loads it
  const css = `
.studio{display:grid;grid-template-columns:minmax(17rem,24rem) minmax(0,1fr);gap:0 48px;align-items:start}
.studio .target{grid-column:1/-1;justify-self:start;margin-bottom:24px}
.studio h3{margin:28px 0 8px;font-size:15px}.studio .col>h3:first-child{margin-top:0}
.studio h4{margin:16px 0 6px;font-size:14px;font-weight:600}
.studio .row{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:8px 0}
.studio .row>label{flex:0 0 9rem}
.studio .reset{font:inherit;font-size:13px;cursor:pointer;color:var(--muted);background:none;border:0;padding:2px 4px;text-decoration:underline;text-underline-offset:3px}
.studio .reset:hover{color:var(--ink)}
.studio .fit{font:inherit;cursor:pointer;display:block;width:100%;text-align:left;margin:6px 0;padding:8px 12px;border:1px solid var(--line);border-radius:8px;background:none;color:inherit}
.studio .fit:hover{border-color:var(--line-strong)}.studio .fit.on{border-color:var(--ink);box-shadow:inset 0 0 0 1px var(--ink)}
.studio .hint{color:var(--muted);font-size:13px;margin:8px 0;max-width:68ch}
.studio .notation{max-height:min(38rem,70vh);overflow:auto;border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:14px 2px;margin:8px 0}
.studio pre.notation{font:13px/1.75 ui-monospace,Menlo,monospace;white-space:pre}
.studio .diagrams{display:flex;flex-wrap:wrap;gap:14px;margin:8px 0}
.studio .vbar{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-end;padding:8px 0}.studio .vbar+.vbar{border-top:1px solid var(--line)}
.studio .bn{min-width:3.6rem;color:var(--muted);font-size:13px}
.studio .bn-note,.studio .vt{display:inline-flex;flex-direction:column;align-items:center;min-width:2rem}
.studio .bn-note i,.studio .vt i{font-size:12px;color:var(--muted);font-style:normal}
.studio .chips{flex:1 1 12rem}.studio .chips label{display:block;padding:2px 0}
.studio ul.reharm{margin:8px 0;padding-left:1.2em}
.studio .score{font-weight:650;font-variant-numeric:tabular-nums}
.studio .warn{color:var(--bass)}
.studio .acts{margin:0 0 12px}
@media (max-width:860px){.studio{grid-template-columns:minmax(0,1fr)}.studio .col+.col>h3:first-child{margin-top:28px}}`;

  function mount(container, res, handlers) {
    const H = handlers || {}, songName = H.songName || "song", store = "pianoCoachEdits:" + songName;
    let overrides = {};
    try { overrides = JSON.parse(G.localStorage.getItem(store) || "{}") || {}; } catch (e) { overrides = {}; }
    let built = null, state = overridesToState(overrides);

    function save() {
      try {
        if (Object.keys(overrides).length) G.localStorage.setItem(store, JSON.stringify(overrides));
        else G.localStorage.removeItem(store);
      } catch (e) { /* storage unavailable: the page still works */ }
    }
    function commit(next) {   // next: new state
      state = next;
      overrides = { ...resetAll(overrides), ...stateToOverrides(state) };
      save();
      render();
    }
    const doReset = (path) => { overrides = resetKey(overrides, path); save(); state = overridesToState(overrides); render(); };
    const doResetAll = () => { overrides = resetAll(overrides); save(); state = overridesToState(overrides); render(); };

    const el = (tag, attrs, ...kids) => {
      const e = document.createElement(tag);
      for (const [k, v] of Object.entries(attrs || {})) {
        if (k === "class") e.className = v;
        else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
        else if (v === true) e.setAttribute(k, "");
        else if (v !== false && v != null) e.setAttribute(k, v);
      }
      for (const kid of kids.flat()) if (kid != null) e.append(kid.nodeType ? kid : document.createTextNode(kid));
      return e;
    };
    const resetBtn = (path, label) => isSet(overrides, path)
      ? el("button", { class: "reset", type: "button", title: "Back to automatic", onclick: () => doReset(path) }, "Reset" + (label ? " " + label : "")) : null;
    const rowOf = (label, ctl, path) => {
      const field = ctl.matches("select,input") ? ctl : ctl.querySelector("input[type=range]");
      if (field) field.setAttribute("aria-label", label);
      return el("div", { class: "row" }, el("label", {}, label), ctl, resetBtn(path));
    };
    const select = (opts, val, onchange) => {
      const s = el("select", { onchange: (e) => onchange(e.target.value) }, opts.map(([v, t]) => el("option", { value: v }, t)));
      s.value = String(val);
      return s;
    };

    function render() {
      try { built = build(res, state); } catch (e) {
        container.replaceChildren(el("p", { class: "warn" }, "This arrangement could not be made (" + e.message + "). Try another instrument or key shift."));
        return;
      }
      const b = built, t = state.target, root = el("div", { class: "col" }), sheet = el("div", { class: "col" });
      const target = el("div", { class: "seg target", role: "group", "aria-label": "Play it on" }, TARGETS.map(([v, label]) =>
        el("button", { type: "button", "aria-pressed": String(v === t), onclick: () => v !== t && commit({ ...state, target: v, fit: null, system: null, guitar: null }) }, label)));

      // fit list + manual
      root.append(el("h4", {}, t === "guitar" ? "Best capo and key shift" : "Best fits (key shift)"));
      b.fits.forEach((f, i) => root.append(el("button", { class: "fit" + (b.fit.index === i ? " on" : ""), type: "button",
        onclick: () => commit({ ...state, fit: i === 0 ? null : fitToChoice(f) }) }, f.why)));
      const cur = b.fit.choice;
      const num = (v, min, max, on) => el("input", { type: "number", value: v, min, max, style: "width:4.5rem", onchange: (e) => on(Math.max(min, Math.min(max, +e.target.value || 0))) });
      const manual = el("div", { class: "row" }, el("label", {}, "Manual"),
        el("span", {}, "shift "), num(cur.shift || 0, -11, 11, (v) => commit({ ...state, fit: { ...cur, shift: v, octave: undefined, position: undefined } })));
      if (t === "guitar") manual.append(el("span", {}, " capo "), num(cur.capo || 0, 0, 7, (v) => commit({ ...state, fit: { ...cur, capo: v } })));
      if (t === "harmonica") {
        manual.append(el("span", {}, " position "), select([["", "-"], ["1", "1st"], ["2", "2nd"], ["3", "3rd"]], cur.position || "",
          (v) => v && commit({ ...state, fit: { shift: positionShift(b.res.key, +v), position: +v } })));
      }
      const fitReset = resetBtn("instrument.fit");   // null when automatic (append(null) would print "null")
      if (fitReset) manual.append(fitReset);
      root.append(manual);
      if (b.fit.auto) root.append(el("p", { class: "hint" }, "Using the top fit automatically."));

      // difficulty
      root.append(el("h3", {}, "Difficulty"));
      const shown = state.difficulty != null ? state.difficulty : Math.round(b.score);
      const out = el("span", { class: "score" }, String(shown));
      const slider = el("input", { type: "range", min: 0, max: 100, value: shown, "aria-label": "Difficulty",
        oninput: (e) => { out.textContent = e.target.value; },
        onchange: (e) => commit({ ...state, difficulty: +e.target.value }) });
      root.append(rowOf("From 0 to 100", el("span", {}, slider, " ", out), "instrument.difficulty"));
      root.append(el("div", { class: "row" }, el("label", {}, "Presets"), PRESETS.map(([n, v]) =>
        el("button", { class: "btn", type: "button", onclick: () => commit({ ...state, difficulty: v }) }, n))));
      root.append(el("p", { class: "hint" }, "This arrangement measures ", el("span", { class: "score" }, String(Math.round(b.score))), " out of 100",
        state.difficulty == null ? ", picked automatically." : "."));

      // keyboard extras
      if (t === "keyboard") {
        root.append(el("h3", {}, "Keyboard cover"));
        root.append(rowOf("Cover style", select(STYLE_CHOICES, state.style || "", (v) => commit({ ...state, style: v || null })), "cover.style"));
        root.append(rowOf("Reharmonise", select([["0", "0 - none"], ["1", "1 - a little"], ["2", "2 - more"]], has(state.reharm) ? state.reharm : 0,
          (v) => commit({ ...state, reharm: +v })), "cover.reharm"));
        if (b.reharms.length) {
          root.append(el("ul", { class: "reharm" }, b.reharms.map((r) => el("li", {}, `Bar ${r.bar + 1}: ${r.from} to ${r.to}. ${r.why}`))));
        } else if ((state.reharm || 0) > 0) root.append(el("p", { class: "hint" }, "No substitutions fit this song at this level."));
        const arcOn = has(state.arc) ? state.arc : false;
        root.append(rowOf("Build up through the song", el("input", { type: "checkbox", checked: arcOn || null, onchange: (e) => commit({ ...state, arc: e.target.checked }) }), "cover.arc"));
        const secs = sectionLabels(b.res);
        if (secs.length) {
          const wrap = el("div", {});
          for (const lab of secs) {
            const val = state.sectionStyles[lab] || "";
            const sel = select([["", "auto (" + (b.sectionStyles[lab] || "by level") + ")"], ...(G.Arrange.textures || []).map((x) => [x, x])], val, (v) => {
              const ss = { ...state.sectionStyles };
              if (v) ss[lab] = v; else delete ss[lab];
              commit({ ...state, sectionStyles: ss });
            });
            wrap.append(el("div", { class: "row" }, el("label", {}, "Section " + lab + " texture"), sel,
              val ? el("button", { class: "reset", type: "button", onclick: () => { const ss = { ...state.sectionStyles }; delete ss[lab]; commit({ ...state, sectionStyles: ss }); } }, "Reset") : null));
          }
          root.append(wrap);
        }
        const layers = sourceLayers(b.res);
        if (layers.length) {
          const active = Array.isArray(state.sources) ? state.sources : ["bass", ...layers.filter((k) => /guitar|drum|perc|string|violin/i.test(k))].filter((k, i, a) => layers.includes(k) && a.indexOf(k) === i);
          const chips = el("div", { class: "chips" }, layers.map((k) => el("label", {}, el("input", { type: "checkbox", checked: active.includes(k) || null, onchange: (e) => {
            const next = e.target.checked ? [...new Set([...active, k])] : active.filter((x) => x !== k);
            commit({ ...state, sources: next });
          } }), " " + ((b.res.layers[k] || {}).label || k))));
          root.append(rowOf("Source layers", chips, "cover.sources"));
        }
        if (b.problems.length) root.append(el("p", { class: "warn" }, `Hard spots: ${b.problems.length} (for example ${b.problems[0]}).`));
      }

      // notation
      sheet.append(el("div", { class: "row acts" },
        el("button", { class: "btn primary", type: "button", onclick: () => H.playNotes && H.playNotes(b.arr.notes || []) }, "Play my version"),
        el("button", { class: "btn", type: "button", onclick: download }, "Download MIDI"),
        Object.keys(overrides).length ? el("button", { class: "reset", type: "button", onclick: doResetAll }, "Reset everything to automatic") : null));
      if (t === "guitar") sheet.append(rowOf("Show as", select([["", "auto (by level)"], ["diagrams", "chord diagrams"], ["tab", "tab"]], state.guitar || "", (v) => commit({ ...state, guitar: v || null })), "notation.guitar"));
      else if (t !== "harmonica") {
        const def = t === "bansuri" ? "both" : "western";
        sheet.append(rowOf("Note names", select([["", "auto (" + def + ")"], ["western", "Western"], ["sargam", "Sargam"], ["both", "Both"]], state.system || "", (v) => commit({ ...state, system: v || null })), "notation.system"));
      }
      if (t === "bansuri") sheet.append(rowOf("Flutebox beat line", el("input", { type: "checkbox", checked: state.flutebox || null, onchange: (e) => commit({ ...state, flutebox: e.target.checked }) }), "instrument.flutebox"));
      const nv = el("div", {});
      nv.innerHTML = notationHtml(b, state);
      sheet.append(nv);

      container.replaceChildren(el("style", {}, css), el("div", { class: "studio" }, target, root, sheet));
      if (H.onChange) H.onChange({ target: t, ...b.arr, overrides: JSON.parse(JSON.stringify(overrides)), fit: b.fit.choice, measured: b.score });
    }

    function download() {
      if (!built) return;
      const r = built.res, bytes = G.SongCore.toMidi(built.arr.notes || [], r.tempo, r.meter, (r.downbeats && r.downbeats[0]) || 0);
      const url = URL.createObjectURL(new Blob([bytes], { type: "audio/midi" }));
      const a = el("a", { href: url, download: midiFileName(songName, state.target) });
      document.body.append(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    }

    render();
    return { getOverrides: () => JSON.parse(JSON.stringify(overrides)), getArrangement: () => built, resetAll: doResetAll, reset: doReset };
  }

  G.StudioUI = {
    mount,
    _pure: {
      blankState, stateToOverrides, overridesToState, resetKey, resetAll, isSet, chooseFit, fitToChoice, positionShift,
      arrangeOptions, build, harmonicaTab, harmonicaToken, bansuriSvg, bansuriItems, bansuriLines, keyboardLines,
      voiceTokens, voiceLines, beatboxLine, chordDiagramSvg, shapeFrets, strumArrows, guitarTabText, guitarRows,
      midiFileName, notationHtml, drumOnsets,
    },
  };
})();
