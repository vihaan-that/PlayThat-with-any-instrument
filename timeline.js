// timeline.js: interactive multitrack timeline (canvas). Plain script; sets globalThis.Timeline.
// Load after theme.js and song-core.js (and arrange.js, for the section-style list).
//   mount(canvas, res, cover, handlers) / update(res, cover) / setView("pitch"|"degree") / setPlayhead(t)
//   handlers = {onSeek(t), onToggleMute(layer), onToggleSolo(layer), onToggleSource(layer),
//               onSelectBars([i, j]), onChordEdit(i, name), onSectionStyle(label, style)}
//   setLayerState({muted:[..], solo:[..], sources:[..]}) lets the host mirror its own state.
//   _pure holds the DOM-free helpers (tested in tests/timeline.test.js).
(function () {
  "use strict";
  const S = globalThis.SongCore;
  if (!S) throw new Error("timeline.js: load song-core.js first");

  // ------------------------------------------------------------------ pure helpers
  // Seven scale-degree colours; hues are spread and lightness is mid-range so they read on light and dark.
  const DEG_COLORS = {
    light: ["#d62728", "#e8730c", "#b8940a", "#2a9d3f", "#1a8fb5", "#3b5bdb", "#9c3fc4"],
    dark: ["#ff6b6b", "#ffa04d", "#e6c84a", "#5fd070", "#52c4ea", "#7b97ff", "#c98bf0"],
  };
  const OUT_OF_KEY = { light: "#9a9a9a", dark: "#8a8a8a" };
  const degreeColor = (deg, dark) => {
    const set = DEG_COLORS[dark ? "dark" : "light"];
    return deg >= 1 && deg <= 7 ? set[deg - 1] : OUT_OF_KEY[dark ? "dark" : "light"];
  };

  // view = {t0: seconds at x0, pps: pixels per second, x0: left pixel of the time area}
  const timeToX = (t, v) => v.x0 + (t - v.t0) * v.pps;
  const xToTime = (x, v) => v.t0 + (x - v.x0) / v.pps;
  // width = pixel width of the time area.
  const clampView = (v, dur, width) => {
    const pps = Math.min(400, Math.max(width / Math.max(dur, 1), v.pps));
    const span = width / pps;
    const t0 = Math.max(-0.5, Math.min(v.t0, Math.max(dur - span + 0.5, -0.5)));
    return { ...v, pps, t0 };
  };
  const zoomAt = (v, factor, x, dur, width) => {
    const t = xToTime(x, v);
    const nv = clampView({ ...v, pps: v.pps * factor }, dur, width);
    return clampView({ ...nv, t0: t - (x - v.x0) / nv.pps }, dur, width);
  };

  // First index with items[i].t >= t (items sorted by t).
  const lowerBound = (items, t) => {
    let lo = 0, hi = items.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (items[m].t < t) lo = m + 1; else hi = m; }
    return lo;
  };
  // Items overlapping [t0, t1]; maxD is the longest duration in the list.
  function visibleItems(items, t0, t1, maxD) {
    if (!items || !items.length) return [];
    const out = [];
    for (let i = lowerBound(items, t0 - (maxD || 0)); i < items.length && items[i].t <= t1; i++)
      if (items[i].t + (items[i].d || 0) >= t0) out.push(items[i]);
    return out;
  }
  const maxDur = (items) => (items || []).reduce((m, n) => Math.max(m, n.d || 0), 0);

  const tonicPc = (key) => {
    const m = /^([A-G])([#b]?)/.exec(String(key || "C"));
    if (!m) return 0;
    return (({ C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 })[m[1]] + (m[2] === "#" ? 1 : m[2] === "b" ? -1 : 0) + 12) % 12;
  };
  // Diatonic position: octave*7 + (degree-1); out-of-key notes sit half a step above the degree below.
  function degreePos(p, key) {
    const oct = Math.floor((p - tonicPc(key)) / 12);
    const d = S.scaleDegree(p, key);
    if (d.inKey) return oct * 7 + d.deg - 1;
    const below = S.scaleDegree(p - 1, key);
    return oct * 7 + (below.deg || 1) - 1 + 0.5;
  }

  const SHARPS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const FLATS = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];
  const FLAT_MAJ = [5, 10, 3, 8, 1, 6], FLAT_MIN = [2, 7, 0, 5, 10, 3];
  // Chord picker: the key's diatonic triads first, then the remaining major/minor triads (24 in all).
  function pickerContents(key) {
    const minor = /min/i.test(String(key));
    const tonic = tonicPc(key);
    const names = (minor ? FLAT_MIN : FLAT_MAJ).includes(tonic) ? FLATS : SHARPS;
    const scale = minor ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11];
    const kinds = minor ? ["m", "dim", "", "m", "m", "", ""] : ["", "m", "m", "", "", "m", "dim"];
    const diatonic = scale.map((s, i) => names[(tonic + s) % 12] + kinds[i]);
    const all = [];
    for (let s = 0; s < 12; s++) for (const q of ["", "m"]) all.push(names[(tonic + s) % 12] + q);
    const others = all.filter((c) => !diatonic.includes(c));
    return { diatonic, others, all: diatonic.concat(others) };
  }

  const barAt = (bars, t) => {
    for (let i = bars.length - 1; i >= 0; i--) if (bars[i].t <= t) return t < bars[i].t + bars[i].d ? i : -1;
    return -1;
  };
  const sectionAt = (sections, t) => (sections || []).find((s) => t >= s.t && t < s.t + s.d) || null;
  const pitchToY = (p, lo, hi, top, h) => top + h - ((p - lo + 0.5) / (hi - lo + 1)) * h;

  // Lyric strip layout: words never overlap. A word gets the room up to the next word's start (or the right
  // edge); a word that does not fit is shortened with "…", and one with no room for even "x…" is skipped.
  // measure(text) -> pixel width. Returns [{x, text}].
  function lyricLayout(words, v, right, measure, gap) {
    gap = gap == null ? 4 : gap;
    const out = [];
    let lastEnd = -Infinity;
    for (let i = 0; i < (words || []).length; i++) {
      const w = words[i], x = Math.max(timeToX(w.t, v), v.x0) + 1;
      if (x < lastEnd + gap) continue;
      const nx = i + 1 < words.length ? timeToX(words[i + 1].t, v) : right;
      const room = Math.min(right, Math.max(nx, x)) - x - gap;
      let text = String(w.w == null ? "" : w.w);
      if (!text) continue;
      if (measure(text) > room) {
        let k = text.length - 1;
        while (k > 0 && measure(text.slice(0, k) + "…") > room) k--;
        if (k < 1) continue;
        text = text.slice(0, k) + "…";
      }
      out.push({ x, text });
      lastEnd = x + measure(text);
    }
    return out;
  }

  const _pure = { DEG_COLORS, degreeColor, timeToX, xToTime, clampView, zoomAt, visibleItems, maxDur, lowerBound,
    degreePos, pickerContents, barAt, sectionAt, pitchToY, lyricLayout };

  // ------------------------------------------------------------------ UI
  const LABEL_W = 184, H_SEC = 22, H_BAR = 18, H_CHORD = 36, H_LYR = 22, ROW_H = 62, PAD = 6;
  const FONT = "system-ui, -apple-system, sans-serif";
  const PARTS = ["#f5c542", "#6db7f2", "#83d68c", "#f29a9a", "#c9a2f0", "#7fd6d0", "#f0a868", "#b7c96b"];   // as on the Listen picture
  const TOP_H = H_SEC + H_BAR + H_CHORD + H_LYR;
  let st = null;   // the single mounted instance

  const sorted = (a) => (a || []).slice().sort((x, y) => x.t - y.t);
  function rangeOf(notes) {
    if (!notes.length) return [48, 72];
    let lo = 127, hi = 0;
    for (const n of notes) { if (n.p < lo) lo = n.p; if (n.p > hi) hi = n.p; }
    return [lo, Math.max(hi, lo + 7)];
  }

  function setData(res, cover) {
    st.res = S.normalizeResult(res);
    st.cover = cover || { notes: [] };
    st.bars = S.bars(st.res);
    st.rows = Object.keys(st.res.layers).map((k) => ({ id: k, label: st.res.layers[k].label || k, notes: sorted(st.res.layers[k].notes) }));
    st.rows.push({ id: "__cover", label: "Piano cover", notes: sorted(st.cover.notes), cover: true });
    for (const r of st.rows) { r.maxD = maxDur(r.notes); r.range = rangeOf(r.notes); }
    const ends = [...st.rows.flatMap((r) => r.notes.slice(-8).map((n) => n.t + n.d)),
      ...st.res.chords.map((c) => c.t + c.d), ...st.bars.map((b) => b.t + b.d)];
    st.dur = Math.max(1, ...ends);
    st.words = sorted(st.res.words);
    st.wordsMaxD = maxDur(st.words);
    st.chordsMaxD = maxDur(st.res.chords);
    st.height = TOP_H + st.rows.length * ROW_H + 2;
    st.canvas.style.height = st.height + "px";
  }

  function mount(canvas, res, cover, handlers) {
    if (st) unmount();
    st = {
      canvas, ctx: canvas.getContext("2d"), h: handlers || {}, view: "pitch", playhead: 0,
      v: { t0: 0, pps: 40, x0: LABEL_W }, w: 0, dpr: 1, raf: 0, sel: null, pop: null,
      muted: new Set(), solo: new Set(), sources: new Set(["bass"]), hits: [], drag: null, off: [],
    };
    const parent = canvas.parentElement;
    if (parent && getComputedStyle(parent).position === "static") parent.style.position = "relative";
    setData(res, cover);
    st.v.pps = 0;   // clampView raises it to "whole song fits"
    bind();
    resize();
    return api;
  }

  function unmount() {
    if (!st) return;
    st.off.forEach((f) => f());
    cancelAnimationFrame(st.raf);
    if (st.pop) st.pop.remove();
    st = null;
  }

  function update(res, cover) {
    if (!st) return;
    setData(res, cover);
    resize();
    if (st.sel) {
      const n = st.bars.length;
      st.sel = st.sel[0] < n ? [st.sel[0], Math.min(st.sel[1], n - 1)] : null;
      if (st.pop) st.sel ? fillPopup() : closePopup();
    }
  }

  function setView(mode) { if (st) { st.view = mode === "degree" ? "degree" : "pitch"; redraw(); } }
  function setLayerState(s) {
    if (!st || !s) return;
    if (s.muted) st.muted = new Set(s.muted);
    if (s.solo) st.solo = new Set(s.solo);
    if (s.sources) st.sources = new Set(s.sources);
    redraw();
  }
  function setPlayhead(t) {
    if (!st) return;
    st.playhead = t;
    const x = timeToX(t, st.v);
    if (!st.drag && (x > st.w - 40 || x < st.v.x0)) st.v = clampView({ ...st.v, t0: t - 1 }, st.dur, st.w - LABEL_W);
    redraw();
  }

  // ---------------------------------------------------------------- drawing
  function redraw() {
    if (st && !st.raf) st.raf = requestAnimationFrame(() => { if (st) { st.raf = 0; draw(); } });
  }

  function resize() {
    if (!st) return;
    const c = st.canvas, dpr = globalThis.devicePixelRatio || 1;
    const w = Math.max(320, c.clientWidth || (c.parentElement && c.parentElement.clientWidth) || 800);
    st.w = w; st.dpr = dpr;
    c.width = Math.round(w * dpr); c.height = Math.round(st.height * dpr);
    st.v = clampView(st.v, st.dur, w - LABEL_W);
    redraw();
  }

  function draw() {
    const { ctx, w, v } = st;
    const dark = PlayTheme.dark(), col = PlayTheme.palette();
    const fg = col.ink, bg = col.canvas, line = col.line, sub = col.muted;
    ctx.setTransform(st.dpr, 0, 0, st.dpr, 0, 0);
    ctx.fillStyle = bg; ctx.fillRect(0, 0, w, st.height);
    st.hits = [];
    const t0 = xToTime(v.x0, v), t1 = xToTime(w, v);
    ctx.font = "12px " + FONT; ctx.textBaseline = "middle"; ctx.textAlign = "left";
    const cy = H_SEC + H_BAR, ly = cy + H_CHORD, key = st.res.key;

    // ---- time area (clipped)
    ctx.save();
    ctx.beginPath(); ctx.rect(v.x0, 0, w - v.x0, st.height); ctx.clip();
    const bars = st.bars;
    for (let i = 0; i < bars.length; i++) {
      const b = bars[i];
      if (b.t + b.d < t0 || b.t > t1) continue;
      const x = timeToX(b.t, v);
      if (st.sel && i >= st.sel[0] && i <= st.sel[1]) {
        ctx.fillStyle = fg; ctx.globalAlpha = 0.09;
        ctx.fillRect(x, 0, b.d * v.pps, st.height);
        ctx.globalAlpha = 1;
      }
      ctx.strokeStyle = line; ctx.beginPath(); ctx.moveTo(Math.round(x) + .5, H_SEC); ctx.lineTo(Math.round(x) + .5, st.height); ctx.stroke();
      if (b.d * v.pps > 22) { ctx.fillStyle = sub; ctx.fillText(String(i + 1), x + 3, H_SEC + H_BAR / 2); }
    }
    for (const s of st.res.sections) {
      if (s.t + s.d < t0 || s.t > t1) continue;
      const x = timeToX(s.t, v), wd = s.d * v.pps;
      ctx.fillStyle = PARTS[Math.max(0, String(s.label).charCodeAt(0) - 65) % PARTS.length]; ctx.fillRect(x, 0, wd - 1, H_SEC - 2);
      ctx.fillStyle = "#111";
      const sty = st.cover.sectionStyles && st.cover.sectionStyles[s.label];
      if (wd > 14) ctx.fillText(s.label + (sty && wd > 120 ? ", cover: " + sty : ""), Math.max(x, v.x0) + 6, H_SEC / 2);
    }
    for (const c of visibleItems(st.res.chords, t0, t1, st.chordsMaxD)) {
      const x = timeToX(c.t, v), wd = c.d * v.pps;
      const isSug = c.source === "suggested", isHome = c.source === "home";
      ctx.save();
      ctx.strokeStyle = isSug ? col.sug : fg;
      if (isSug) ctx.setLineDash([3, 3]);
      if (isSug || isHome) {
        ctx.globalAlpha = isSug ? 1 : 0.5;
        ctx.strokeRect(x + 1.5, cy + 1.5, Math.max(1, wd - 3), H_CHORD - 3);
      } else {
        ctx.fillStyle = fg; ctx.globalAlpha = 0.12;
        ctx.fillRect(x + 1, cy + 1, wd - 2, H_CHORD - 2);
      }
      ctx.restore();
      const tx = Math.max(x, v.x0) + 4;
      ctx.font = "600 13px " + FONT;
      if (c.name !== "N" && tx + ctx.measureText(c.name).width < x + wd - 1) {   // no room: zoom in to read it
        ctx.fillStyle = isSug ? col.sug : fg;
        ctx.fillText(c.name, tx, cy + 12);
        ctx.font = "11px " + FONT; ctx.fillStyle = isSug ? col.sug : sub;
        ctx.fillText(c.roman || S.roman(c.name, key), tx, cy + 26);
        ctx.font = "12px " + FONT;
      }
    }
    ctx.fillStyle = fg;
    for (const it of lyricLayout(visibleItems(st.words, t0, t1, st.wordsMaxD), v, w, (s) => ctx.measureText(s).width)) {
      ctx.fillText(it.text, it.x, ly + H_LYR / 2);
    }
    const anySolo = st.solo.size > 0;
    st.rows.forEach((r, ri) => {
      const top = TOP_H + ri * ROW_H, h = ROW_H - 2 * PAD, y0 = top + PAD;
      ctx.strokeStyle = line; ctx.beginPath(); ctx.moveTo(v.x0, top + .5); ctx.lineTo(w, top + .5); ctx.stroke();
      const silent = !r.cover && (st.muted.has(r.id) || (anySolo && !st.solo.has(r.id)));
      const [lo, hi] = r.range;
      const deg = st.view === "degree";
      const dlo = deg ? degreePos(lo, key) : 0, dhi = deg ? degreePos(hi, key) : 1;
      const nh = Math.max(3, Math.min(10, h / ((deg ? dhi - dlo : hi - lo) + 1)));
      const yOf = deg ? (p) => y0 + h - ((degreePos(p, key) - dlo + 0.5) / (dhi - dlo + 1)) * h
        : (p) => pitchToY(p, lo, hi, y0, h);
      ctx.globalAlpha = silent ? 0.25 : 1;
      for (const n of visibleItems(r.notes, t0, t1, r.maxD)) {
        const x = timeToX(n.t, v), wd = Math.max(2, n.d * v.pps - 1), y = yOf(n.p) - nh / 2;
        const sd = S.scaleDegree(n.p, key);
        ctx.fillStyle = degreeColor(sd.deg, dark); ctx.fillRect(x, y, wd, nh);
        if (!sd.inKey) { ctx.strokeStyle = col.now; ctx.lineWidth = 1.5; ctx.strokeRect(x + .5, y + .5, wd - 1, nh - 1); ctx.lineWidth = 1; }
      }
      ctx.globalAlpha = 1;
    });
    const px = timeToX(st.playhead, v);
    if (px >= v.x0 && px <= w) { ctx.strokeStyle = col.now; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, st.height); ctx.stroke(); ctx.lineWidth = 1; }
    ctx.restore();

    // ---- label column
    ctx.fillStyle = bg; ctx.fillRect(0, 0, v.x0, st.height);
    ctx.strokeStyle = line; ctx.beginPath(); ctx.moveTo(v.x0 - .5, 0); ctx.lineTo(v.x0 - .5, st.height); ctx.stroke();
    ctx.fillStyle = sub; ctx.font = "11px " + FONT;
    ctx.fillText("Parts", 12, H_SEC / 2); ctx.fillText("Bars", 12, H_SEC + H_BAR / 2);
    ctx.fillText("Chords", 12, cy + H_CHORD / 2); ctx.fillText("Lyrics", 12, ly + H_LYR / 2);
    ctx.font = "12px " + FONT;
    st.rows.forEach((r, ri) => {
      const top = TOP_H + ri * ROW_H;
      ctx.strokeStyle = line; ctx.beginPath(); ctx.moveTo(0, top + .5); ctx.lineTo(v.x0, top + .5); ctx.stroke();
      ctx.fillStyle = fg;
      let lab = r.label; while (lab.length > 3 && ctx.measureText(lab).width > LABEL_W - 20) lab = lab.slice(0, -2) + "…";
      ctx.fillText(lab, 12, top + 17);
      if (r.cover) {
        ctx.fillStyle = sub;
        ctx.fillText(st.cover.style ? st.cover.style + ", level " + (st.cover.level || "") : "", 12, top + 37);
        return;
      }
      const by = top + 31;
      const btn = (x, txt, on, kind) => {
        ctx.beginPath(); ctx.roundRect(x + .5, by + .5, 23, 19, 4);
        ctx.fillStyle = fg; if (on) ctx.fill();
        ctx.strokeStyle = on ? fg : line; ctx.stroke();
        ctx.fillStyle = on ? bg : fg; ctx.textAlign = "center"; ctx.fillText(txt, x + 12, by + 10); ctx.textAlign = "left";
        st.hits.push({ x, y: by, w: 24, h: 20, kind, layer: r.id });
      };
      btn(12, "M", st.muted.has(r.id), "mute"); btn(40, "S", st.solo.has(r.id), "solo");
      const cx = 74;
      ctx.strokeStyle = sub; ctx.strokeRect(cx + .5, by + 3.5, 13, 13);
      if (st.sources.has(r.id)) { ctx.fillStyle = fg; ctx.fillRect(cx + 3, by + 6, 8, 8); }
      ctx.fillStyle = sub; ctx.font = "11px " + FONT; ctx.fillText("in the cover", cx + 19, by + 10); ctx.font = "12px " + FONT;
      st.hits.push({ x: cx, y: by, w: 100, h: 20, kind: "source", layer: r.id });
    });
  }

  // ---------------------------------------------------------------- interaction
  function bind() {
    const c = st.canvas, off = st.off;
    const on = (el, ev, fn, opt) => { el.addEventListener(ev, fn, opt); off.push(() => el.removeEventListener(ev, fn, opt)); };
    const pos = (e) => { const r = c.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
    c.style.touchAction = "none";

    on(c, "wheel", (e) => {
      e.preventDefault();
      const p = pos(e), tw = st.w - LABEL_W;
      if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        st.v = clampView({ ...st.v, t0: st.v.t0 + (e.deltaX || e.deltaY) / st.v.pps }, st.dur, tw);
      } else st.v = zoomAt(st.v, Math.exp(-e.deltaY * 0.0015), Math.max(p.x, st.v.x0), st.dur, tw);
      redraw();
    }, { passive: false });
    on(c, "pointerdown", (e) => {
      const p = pos(e);
      st.drag = { x: p.x, t0: st.v.t0, moved: false, shift: e.shiftKey };
      try { c.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
    });
    on(c, "pointermove", (e) => {
      const d = st.drag;
      if (!d) return;
      const p = pos(e);
      if (Math.abs(p.x - d.x) > 4) d.moved = true;
      if (d.moved && d.x >= st.v.x0) {
        st.v = clampView({ ...st.v, t0: d.t0 - (p.x - d.x) / st.v.pps }, st.dur, st.w - LABEL_W);
        redraw();
      }
    });
    on(c, "pointerup", (e) => {
      const d = st.drag; st.drag = null;
      if (d && !d.moved) click(pos(e), d.shift);
    });
    on(c, "pointercancel", () => { st.drag = null; });
    on(globalThis, "keydown", (e) => { if (e.key === "Escape" && st && st.sel) { st.sel = null; closePopup(); redraw(); } });
    on(globalThis, "resize", resize);
    if (globalThis.ResizeObserver) {
      const ro = new ResizeObserver(() => { if (st && c.clientWidth && c.clientWidth !== st.w) resize(); });
      ro.observe(c); off.push(() => ro.disconnect());
    }
    off.push(PlayTheme.onChange(redraw));
  }

  function click(p, shift) {
    const h = st.h;
    if (p.x < st.v.x0) {
      const hit = st.hits.find((k) => p.x >= k.x && p.x <= k.x + k.w && p.y >= k.y && p.y <= k.y + k.h);
      if (!hit) return;
      const set = hit.kind === "mute" ? st.muted : hit.kind === "solo" ? st.solo : st.sources;
      if (set.has(hit.layer)) set.delete(hit.layer); else set.add(hit.layer);
      const fn = { mute: "onToggleMute", solo: "onToggleSolo", source: "onToggleSource" }[hit.kind];
      if (h[fn]) h[fn](hit.layer);
      redraw();
      return;
    }
    const t = xToTime(p.x, st.v);
    if (p.y >= H_SEC && p.y < cyEnd()) {          // bar and chord strips select bars
      const i = barAt(st.bars, t);
      if (i >= 0) {
        st.sel = shift && st.sel ? [Math.min(st.sel[0], i), Math.max(st.sel[1], i)] : [i, i];
        if (h.onSelectBars) h.onSelectBars(st.sel.slice());
        openPopup(p);
        redraw();
        return;
      }
    }
    if (h.onSeek) h.onSeek(Math.max(0, t));
  }
  const cyEnd = () => H_SEC + H_BAR + H_CHORD;

  // ---------------------------------------------------------------- chord picker + section style
  function openPopup(p) {
    closePopup();
    const pop = document.createElement("div");
    pop.className = "tl-pop";
    const cr = st.canvas.getBoundingClientRect(), pr = st.canvas.parentElement.getBoundingClientRect();
    pop.style.left = Math.max(4, Math.min(p.x + cr.left - pr.left, pr.width - 370)) + "px";
    pop.style.top = (cr.top - pr.top + TOP_H + 6) + "px";
    st.canvas.parentElement.appendChild(pop);
    st.pop = pop;
    fillPopup();
  }
  function closePopup() { if (st && st.pop) { st.pop.remove(); st.pop = null; } }

  function fillPopup() {
    const pop = st.pop, [a, b] = st.sel, key = st.res.key;
    pop.textContent = "";
    const mk = (tag, props, kids) => { const el = document.createElement(tag); Object.assign(el, props); (kids || []).forEach((k) => el.appendChild(k)); return el; };
    const cur = st.bars[a] ? st.bars[a].chord : "";
    const { diatonic, others } = pickerContents(key);
    const grp = (label, list) => mk("optgroup", { label }, list.map((c) => mk("option", { value: c, textContent: c + "  (" + S.roman(c, key) + ")" })));
    const chordSel = mk("select", { ariaLabel: "Chord" }, [mk("option", { value: "", textContent: "chord: " + cur }), grp("In " + key, diatonic), grp("Other chords", others)]);
    chordSel.onchange = () => {
      if (!chordSel.value) return;
      for (let i = a; i <= b; i++) if (st.h.onChordEdit) st.h.onChordEdit(i, chordSel.value);
    };
    const kids = [mk("b", { textContent: a === b ? "Bar " + (a + 1) : "Bars " + (a + 1) + "-" + (b + 1) }), chordSel];
    const sec = sectionAt(st.res.sections, st.bars[a] ? st.bars[a].t + 0.01 : 0);
    if (sec) {
      const cur2 = (st.cover.sectionStyles && st.cover.sectionStyles[sec.label]) || "";
      const styles = (globalThis.Arrange && globalThis.Arrange.textures) || [];
      const styleSel = mk("select", { ariaLabel: "Texture of this part" }, [mk("option", { value: "", textContent: "part " + sec.label + " texture: " + cur2 }), ...styles.map((s) => mk("option", { value: s, textContent: s }))]);
      styleSel.onchange = () => { if (styleSel.value && st.h.onSectionStyle) st.h.onSectionStyle(sec.label, styleSel.value); };
      kids.push(styleSel);
    }
    kids.push(mk("button", { textContent: "Close", type: "button", className: "btn", onclick: () => { st.sel = null; closePopup(); redraw(); } }));
    kids.forEach((k) => pop.appendChild(k));
  }

  const api = { mount, update, setView, setPlayhead, setLayerState, unmount, _pure };
  globalThis.Timeline = api;
})();
