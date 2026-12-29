// spectral.js: reusable Five Layers spectral line canvas for PlayThat.
// Plain script: sets globalThis.SpectralView = { mount, wash, _pure }.
// Load after theme.js and song-core.js. Renders the CQT spectral glow behind the five layers:
//   Vocals (continuous curve), Melody (+ lead line + scale degrees), Bass,
//   Chords (heard / home / suggested / combined), and Harmony (Roman numerals + flowing harmony).
(function () {
  "use strict";

  const NM = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"];
  const PC_PAL = ["#f5c542", "#6db7f2", "#83d68c", "#f29a9a", "#c9a2f0", "#7fd6d0", "#f0a868", "#b7c96b"];

  // ------------------------------------------------------------------ pure helpers
  const nice = (n) => String(n == null ? "" : n).replace(/#/g, "♯").replace(/([A-G]|^)b/g, "$1♭");
  const clock = (t) => {
    t = Math.max(0, Number(t) || 0);
    return Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
  };
  const midiToHz = (m) => 440 * Math.pow(2, (m - 69) / 12);

  function chordNotes(name) {
    const x = /^([A-G])([#b♯♭]?)([^/]*)/.exec(String(name || "").trim());
    if (!x) return "";
    const acc = x[2] === "#" || x[2] === "♯" ? 1 : x[2] === "b" || x[2] === "♭" ? -1 : 0;
    const k = "C D EF G A B".indexOf(x[1]) + acc + 12;
    const q = x[3] || "";
    const m = /^m(?!aj)|^dim|^°/.test(q);
    const v = q === "5" ? [0, 7] : [0, /sus2/.test(q) ? 2 : /sus4/.test(q) ? 5 : m ? 3 : 4, /dim|°/.test(q) ? 6 : /aug|\+/.test(q) ? 8 : 7];
    if (/maj7/.test(q)) v.push(11);
    else if (/7/.test(q)) v.push(10);
    const L = "CDEFGAB", P = [0, 2, 4, 5, 7, 9, 11], st = [0, 0, 1, 2, 2, 3, 4, 4, 4, 5, 6, 6];
    return v.map((i) => {
      const l = (L.indexOf(x[1]) + st[i]) % 7;
      const a = (k + i - P[l] + 18) % 12 - 6;
      return L[l] + (a > 0 ? "♯" : "♭").repeat(Math.abs(a));
    }).join(" ");
  }

  const tuningSemis = (res) => (Number(res && res.tuning_cents) || 0) / 100;

  function tonicPc(res) {
    if (res && res.key) {
      const m = /^([A-G])([#b♯♭]?)/.exec(String(res.key).trim());
      if (m) {
        const acc = m[2] === "#" || m[2] === "♯" ? 1 : m[2] === "b" || m[2] === "♭" ? -1 : 0;
        return ("C D EF G A B".indexOf(m[1]) + acc + 12) % 12;
      }
    }
    if (res && res.tonic_hz > 0) return ((Math.round(69 + 12 * Math.log2(res.tonic_hz / 440)) % 12) + 12) % 12;
    return 0;
  }

  function homeName(res) {
    if (res && res.key) return String(res.key).split(/\s+/)[0];
    return NM[tonicPc(res)];
  }

  const hasCurve = (line) => !!(line && Array.isArray(line.pitch) && line.pitch.some((v) => v != null && Number.isFinite(v)));
  const hasFlow = (res) => hasCurve(res && res.flow);
  const hasSuggested = (res) => !!(res && Array.isArray(res.suggested_chords) && res.suggested_chords.some((c) => c.name !== "N"));
  const hasCombined = (res) => !!(res && Array.isArray(res.combined_chords) && res.combined_chords.some((c) => c.name !== "N"));

  function chordListForView(res, mode) {
    if (!res) return [];
    if (mode === "suggested") return Array.isArray(res.suggested_chords) ? res.suggested_chords : [];
    if (mode === "combined") return Array.isArray(res.combined_chords) && res.combined_chords.length ? res.combined_chords : (res.chords || []);
    return Array.isArray(res.chords) ? res.chords : [];
  }

  function computeDuration(res) {
    if (!res) return 1;
    let mx = 0;
    const touch = (v) => { if (Number.isFinite(v) && v > mx) mx = v; };
    for (const arr of [res.chords, res.suggested_chords, res.combined_chords, res.sections, res.phrases]) {
      for (const x of arr || []) touch((x.t || 0) + (x.d || 0));
    }
    for (const l of Object.values(res.layers || {})) {
      for (const n of (l && l.notes) || []) touch((n.t || 0) + (n.d || 0));
    }
    for (const c of [res.vocal_line, res.lead_line, res.flow]) {
      if (c && Array.isArray(c.pitch) && c.fps > 0) touch((c.t || 0) + c.pitch.length / c.fps);
    }
    for (const b of res.beats || []) touch(b);
    for (const d of res.downbeats || []) touch(d);
    return Math.max(1, mx);
  }

  function pitchBounds(res) {
    let lo = 24, hi = 84;
    if (!res) return { lo, hi };
    const expand = (p) => {
      if (!Number.isFinite(p)) return;
      if (p < lo + 1) lo = Math.max(12, Math.floor(p - 2));
      if (p > hi - 1) hi = Math.min(108, Math.ceil(p + 2));
    };
    const melOff = Number(res.layers && res.layers.melody && res.layers.melody.octave) || 0;
    for (const [k, l] of Object.entries(res.layers || {})) {
      if (!["melody", "lead", "bass"].includes(k)) continue;
      for (const n of (l && l.notes) || []) expand(k === "melody" ? n.p - 12 * melOff : n.p);
    }
    for (const c of [res.vocal_line, res.lead_line]) {
      if (c && Array.isArray(c.pitch)) for (const p of c.pitch) if (p != null) expand(p);
    }
    return { lo, hi };
  }

  // Convert sparse note list [{t, d, p, a}] into a dense 25 fps curve when no vocal_line / bass curve exists.
  function notesToCurve(notes, T, fps, shift) {
    fps = fps || 25;
    shift = shift || 0;
    const n = Math.max(1, Math.ceil(T * fps) + 1);
    const pitch = new Array(n).fill(null);
    const loud = new Array(n).fill(0);
    for (const x of notes || []) {
      const a = Math.max(0, Math.floor((x.t || 0) * fps));
      const b = Math.min(n, Math.ceil(((x.t || 0) + (x.d || 0)) * fps));
      const lv = x.a != null ? Math.max(0.2, Math.min(1, x.a)) : 0.7;
      for (let i = a; i < b; i++) {
        if (pitch[i] == null || lv >= loud[i]) {
          pitch[i] = x.p + shift;
          loud[i] = lv;
        }
      }
    }
    return { fps, t: 0, pitch, loud };
  }

  function romanOf(c, res) {
    if (c && c.roman) return c.roman;
    const SC = globalThis.SongCore;
    if (SC && typeof SC.roman === "function") return SC.roman(c.name, res && res.key);
    return c && c.name ? c.name : "";
  }

  function degreeOf(n, res) {
    if (n && n.deg) return n.deg;
    const d = ((Math.round(n.p) - tonicPc(res)) % 12 + 12) % 12;
    return ["1", "b2", "2", "b3", "3", "4", "#4", "5", "b6", "6", "b7", "7"][d];
  }

  function chordSource(c) {
    if (c && c.source) return c.source;
    return "heard";
  }

  function formatFacts(res) {
    if (!res) return "";
    const bits = [];
    if (res.key) bits.push(nice(res.key));
    if (res.tonic_hz > 0) bits.push(`home ${nice(homeName(res))} = ${Math.round(res.tonic_hz * 10) / 10} Hz`);
    const off = Math.round(Number(res.tuning_cents) || 0);
    if (res.tuning_cents != null) bits.push(Math.abs(off) < 8 ? "in tune" : `tuned ${Math.abs(off)}¢ ${off < 0 ? "flat" : "sharp"}`);
    if (res.tempo > 0) bits.push(`${Math.round(res.tempo)} bpm`);
    if (res.meter && res.meter.label) bits.push(res.meter.label);
    const bass = res.layers && res.layers.bass;
    if (bass && bass.drum) bits.push("bass = lowest steady voice (low track is a drum)");
    else if (res.has_bass === false) bits.push("bass = lowest voice (no bass player)");
    else if (bass && bass.notes && bass.notes.length) bits.push("bass player heard");
    if (res.raga_suggestions && res.raga_suggestions.length) {
      bits.push("raga guesses: " + res.raga_suggestions.slice(0, 3).map((x) => x.name).join(", "));
    }
    if (res.tala_candidates && res.tala_candidates.length) {
      bits.push("tala guess: " + res.tala_candidates[0].name);
    }
    return bits.join(" · ");
  }

  // A returning part that is played differently gets a prime: A, B, A′
  const partName = (sec) => String((sec && sec.label) || "A") + (sec && sec.varied ? "′" : "");
  const partColor = (label) => PC_PAL[Math.max(0, String(label || "A").charCodeAt(0) - 65) % PC_PAL.length];

  // ------------------------------------------------------------------ DOM helpers
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  };
  const FONT = "system-ui, -apple-system, sans-serif";
  // what serve.py's /api/glow draws: CQT rows from C1 to C6 (3 per semitone), one column per 512 samples at 22.05 kHz
  const GLOW = { lo: 24, hi: 84, spf: 512 / 22050, voc: "rgb(30,170,95)", inst: "rgb(60,130,230)" };

  // With no recording to picture, draw what the written notes would leave on a spectrogram: each note and its overtones.
  function noteGlow(g, res, X, Y, W, H) {
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(W / 2)); c.height = Math.max(1, Math.round(H / 2));
    const o = c.getContext("2d");
    o.scale(0.5, 0.5);
    for (const [key, layer] of Object.entries((res && res.layers) || {})) {
      if (/drum|perc|chords|arrangement/i.test(key)) continue;
      const oct = key === "melody" ? 12 * (Number(layer.octave) || 0) : 0;
      o.fillStyle = key === "melody" ? GLOW.voc : GLOW.inst;
      for (const n of layer.notes || []) {
        const x = X(n.t), w = Math.max(2, X(n.t + n.d) - x);
        if (x > W || x + w < 0) continue;
        for (let k = 1; k <= 7; k++) {
          const p = n.p - oct + 12 * Math.log2(k), y = Y(p + 0.5), h = Math.max(2, Y(p - 0.5) - y);
          o.globalAlpha = (0.62 * (n.a == null ? 0.7 : n.a)) / Math.pow(k, 0.8);
          o.fillRect(x, y, w, h);
          o.globalAlpha *= 0.7;                       // the attack is brighter than the tail
          o.fillRect(x, y, Math.min(w, 5 + w * 0.12), h);
        }
      }
    }
    g.save();
    g.filter = "blur(2.5px)";
    g.drawImage(c, 0, 0, W, H);
    g.restore();
  }

  // The same picture as a quiet backdrop (the start page): `seconds` of `res` across the whole canvas.
  function wash(canvas, res, seconds) {
    const W = canvas.clientWidth, H = canvas.clientHeight, z = Math.min(devicePixelRatio || 1, 2);
    if (!W || !H) return;
    canvas.width = W * z; canvas.height = H * z;
    const g = canvas.getContext("2d");
    g.scale(z, z);
    noteGlow(g, res, (t) => (t / seconds) * W, (p) => H - ((p - 34) / 66) * H, W, H);
  }

  // ------------------------------------------------------------------ interactive mount
  // opts: glowVocUrl, glowInstUrl (PNG urls), glowStart (song time of their left edge), duration (s),
  //       chartHost (element for the chord chart), onSeek(t), onFlow(on)
  function mount(container, res, opts) {
    opts = opts || {};
    const LAYERS = [["v", "Vocals", "--voc", "The singer’s pitch, with every slide"], ["m", "Melody", "--mel", "The tune written as notes. Paler notes are the instruments’ lead line"],
      ["b", "Bass", "--bass", "The bass player, or else the lowest steady voice"], ["c", "Chords", "--ink", "Solid = heard, outlined = home, dashed gold = suggested"],
      ["h", "Harmony", "--flow", "Each chord counted from home, and the flowing guide voice"]];
    const state = {
      res, T: 1, bounds: pitchBounds(res), zoom: false, playhead: 0, playing: false, dead: false, chordMode: "heard",
      layers: { v: true, m: true, b: true, c: true, h: true }, voc: null, inst: null, flowOn: false, pad: null, chips: [], chip: null,
    };
    try {
      const saved = localStorage.getItem("playthatChordView");
      if (["heard", "combined", "suggested"].includes(saved)) state.chordMode = saved;
    } catch (_) { /* storage blocked */ }

    // ---- toolbar: the checkboxes are the legend
    const root = el("div", "sp-root"), bar = el("div", "sp-bar"), checks = {};
    const group = el("div", "sp-layers");
    group.setAttribute("role", "group"); group.setAttribute("aria-label", "Layers");
    LAYERS.forEach(([k, label, cv, why], i) => {
      const lb = el("label", "sp-chk"), cb = el("input"), dot = el("i", "sp-dot");
      cb.type = "checkbox"; cb.checked = true;
      cb.onchange = () => { state.layers[k] = cb.checked; paint(); };
      dot.style.background = `var(${cv})`;
      lb.title = `${why} (key ${i + 1})`;
      lb.append(cb, dot, label);
      group.appendChild(lb);
      checks[k] = cb;
    });
    const seg = el("div", "seg"), modeBtns = {};
    seg.setAttribute("role", "group"); seg.setAttribute("aria-label", "Which chords to show");
    [["heard", "Heard"], ["combined", "Combined"], ["suggested", "Suggested"]].forEach(([m, label]) => {
      const b = modeBtns[m] = el("button", m === "suggested" ? "is-sug" : "", label);
      b.type = "button";
      b.onclick = () => setChordMode(m);
      seg.appendChild(b);
    });
    const button = (cls, text, title, fn) => {
      const b = el("button", "btn " + cls, text);
      b.type = "button"; b.title = title; b.onclick = fn; b.setAttribute("aria-pressed", "false");
      return b;
    };
    const flowBtn = button("sp-flow", "♪ Flow guide", "A made-up voice that slides between the chords and the tune, over a held home and fifth", () => {
      setFlow(!state.flowOn);
      if (opts.onFlow) opts.onFlow(state.flowOn);
    });
    const zoomBtn = button("", "Zoom", "Zoom in and follow the song (key Z)", toggleZoom);
    const actions = el("div", "sp-actions");
    actions.append(flowBtn, zoomBtn);
    bar.append(group, seg, actions);

    // ---- the picture; the playhead is an element on top, so moving it never repaints the song
    const wrap = el("div", "sp-wrap"), sheet = el("div", "sp-sheet"), canvas = el("canvas", "sp-canvas"), now = el("i", "sp-now");
    canvas.setAttribute("role", "img");
    wrap.tabIndex = 0;
    wrap.setAttribute("role", "region"); wrap.setAttribute("aria-label", "Five layers on the sound");
    sheet.append(canvas, now); wrap.append(sheet);
    const noteEl = el("p", "sp-note");
    root.append(bar, wrap, noteEl);
    container.replaceChildren(root);
    const chartEl = opts.chartHost || root.appendChild(el("div"));
    chartEl.classList.add("sp-chart");

    // ---- the real sound: green voice, blue instruments
    function loadGlow(key, url) {
      if (state[key] && state[key].url === url) return;
      state[key] = null;
      if (!url) return;
      const g = state[key] = { url, img: new Image(), ok: false, failed: false };
      const done = (ok) => () => {
        if (state.dead || state[key] !== g) return;
        g.ok = ok; g.failed = !ok;
        updateNote(); paint();
      };
      g.img.onload = done(true); g.img.onerror = done(false);
      g.img.src = url;
    }

    // ---- flowing harmony: home and its fifth held, one voice sliding along res.flow; silent while the song is paused
    function setFlow(on) {
      state.flowOn = !!on && hasFlow(state.res);
      flowBtn.setAttribute("aria-pressed", String(state.flowOn));
      sound();
    }
    function sound() {
      const on = state.flowOn && state.playing;
      if (!state.pad) {
        if (!on) return;
        const ctx = new (globalThis.AudioContext || globalThis.webkitAudioContext)(), g = ctx.createGain();
        g.gain.value = 0; g.connect(ctx.destination);
        const osc = [0.45, 0.3, 0.55].map((level) => {
          const o = ctx.createOscillator(), og = ctx.createGain();
          o.type = "triangle"; og.gain.value = level; o.connect(og); og.connect(g); o.start();
          return o;
        });
        state.pad = { ctx, g, osc, on: false };
      }
      const { ctx, g, osc } = state.pad, at = ctx.currentTime;
      if (on) {
        if (ctx.state === "suspended") ctx.resume();
        const fl = state.res.flow, tu = tuningSemis(state.res);
        const i = Math.min(fl.pitch.length - 1, Math.max(0, Math.round((state.playhead - (fl.t || 0)) * fl.fps)));
        [fl.home, fl.home + 7, fl.pitch[i]].forEach((m, k) => {
          if (Number.isFinite(m)) osc[k].frequency.setTargetAtTime(midiToHz(m + tu), at, state.pad.on ? 0.05 : 0.001);
        });
      }
      if (on !== state.pad.on) g.gain.setTargetAtTime(on ? 0.16 : 0, at, 0.06);
      state.pad.on = on;
    }

    function toggleZoom() {
      const mid = (wrap.scrollLeft + wrap.clientWidth / 2) / Math.max(1, canvas.clientWidth);
      state.zoom = !state.zoom;
      zoomBtn.setAttribute("aria-pressed", String(state.zoom));
      paint();
      const at = state.playhead > 0 ? state.playhead / state.T : mid;
      wrap.scrollLeft = at * canvas.clientWidth - wrap.clientWidth / 2;
    }
    function seek(t) { movePlayhead(t); if (opts.onSeek) opts.onSeek(t); }
    canvas.onclick = (ev) => {
      const r = canvas.getBoundingClientRect();
      seek(Math.max(0, Math.min(state.T, ((ev.clientX - r.left) / Math.max(1, r.width)) * state.T)));
    };

    function setChordMode(mode) {
      state.chordMode = mode;
      try { localStorage.setItem("playthatChordView", mode); } catch (_) { /* storage blocked */ }
      updateModes(); renderChart(); paint();
    }
    // the saved choice stays; a song without suggestions just shows what was heard
    const shownMode = () => (state.chordMode === "suggested" && !hasSuggested(state.res)) || (state.chordMode === "combined" && !hasCombined(state.res)) ? "heard" : state.chordMode;
    function updateModes() {
      modeBtns.suggested.disabled = !hasSuggested(state.res);
      modeBtns.combined.disabled = !hasCombined(state.res);
      Object.entries(modeBtns).forEach(([m, b]) => b.setAttribute("aria-pressed", String(m === shownMode())));
      flowBtn.hidden = !hasFlow(state.res);
    }

    function updateNote() {
      const r = state.res, glows = [state.voc, state.inst].filter(Boolean), bits = [];
      bits.push(glows.some((g) => g.ok) ? "The glow is the real sound: green for the voice, blue for the instruments."
        : glows.some((g) => !g.failed) ? "Picturing the real sound. The first time takes a few seconds."
          : "There is no recording here, so the glow is drawn from the written notes.");
      if (r.phrases && r.phrases.length) bits.push("Small ticks mark where each phrase starts, after a breath.");
      const bass = r.layers && r.layers.bass;
      if (bass && bass.drum) bits.push("Bass is the lowest steady voice, as the low track is a drum.");
      else if (r.has_bass === false) bits.push("Bass is the lowest voice, as there is no bass player.");
      if (r.raga_suggestions && r.raga_suggestions.length && !r.raga) bits.push("Raga, my guess: " + r.raga_suggestions.slice(0, 3).map((x) => x.name).join(", ") + ".");
      if (r.tala_candidates && r.tala_candidates.length && !r.tala) bits.push("Tala, my guess: " + r.tala_candidates[0].name + ".");
      bits.push("Click the picture to play from there.");
      noteEl.textContent = bits.join(" ");
    }

    // ---- chord chart, grouped by part
    function renderChart() {
      const r = state.res, mode = shownMode();
      const list = chordListForView(r, mode).filter((c) => c && c.name && c.name !== "N");
      state.chips = []; state.chip = null;
      if (!list.length) { chartEl.replaceChildren(el("p", "muted", "No chords were found in this song.")); return; }
      chartEl.replaceChildren(el("p", "muted", {
        heard: "Solid chords are heard in the instruments. Outlined ones are the home chord.",
        combined: "Every chord that moves in the recording, with suggestions (dashed gold) where one chord stands still for two bars or more.",
        suggested: "My guesses, not in the recording: good for singing over, not proof of what is played.",
      }[mode]));
      const sections = r.sections && r.sections.length ? r.sections : [{ t: 0, d: state.T + 1, label: "" }];
      const put = (head, chords) => {
        if (!chords.length) return;
        if (head) chartEl.appendChild(el("h3", "sp-chart-h", head));
        const grid = chartEl.appendChild(el("div", "sp-chords"));
        for (const c of chords) {
          const src = chordSource(c), btn = el("button", "sp-chord is-" + src);
          btn.type = "button";
          btn.title = `${nice(c.name)} = ${chordNotes(c.name)}`;
          btn.setAttribute("aria-label", `${c.name}, ${src}, at ${clock(c.t)}`);
          btn.append(el("small", "", clock(c.t)), el("b", "", nice(c.name)), el("small", "", nice(romanOf(c, r))));
          btn.onclick = () => seek(c.t);
          grid.appendChild(btn);
          state.chips.push({ t: c.t, end: c.t + c.d, btn });
        }
      };
      put("", list.filter((c) => c.t < sections[0].t - 0.05));
      sections.forEach((sec, i) => {
        const end = i + 1 < sections.length ? sections[i + 1].t : Infinity;   // a chord between two parts belongs to the first
        put(sec.label && `Part ${partName(sec)}, ${clock(sec.t)}` + (sec.vocal && sec.vocal !== "sung" ? ` (${sec.vocal === "none" ? "no voice" : sec.vocal})` : ""),
          list.filter((c) => c.t >= sec.t - 0.05 && c.t < end - 0.05));
      });
      const used = [...new Set(list.map((c) => c.name))];
      chartEl.appendChild(el("p", "muted sp-chart-notes", "Notes in each chord: " + used.map((c) => nice(c) + " = " + chordNotes(c)).join(" · ")));
      markChord();
    }
    function markChord() {
      const t = state.playhead, hit = state.chips.find((c) => t >= c.t - 0.02 && t < c.end - 0.02) || null;
      if (hit === state.chip) return;
      if (state.chip) state.chip.btn.classList.remove("now");
      if (hit) hit.btn.classList.add("now");
      state.chip = hit;
    }

    // ---- painting (only when the song, size, layers or theme change)
    function paint() {
      if (state.dead) return;
      const viewW = wrap.clientWidth;
      if (!viewW) return;                                          // hidden view: the resize observer paints it when it shows
      const r = state.res, p = PlayTheme.palette(), { T, zoom } = state, { lo, hi } = state.bounds;
      const W = zoom ? Math.round(Math.max(viewW, Math.min(T * 40, 15000))) : viewW, z = zoom ? 1 : Math.min(devicePixelRatio || 1, 2);
      const rows = [state.layers.c && "c", state.layers.h && "h"].filter(Boolean);
      const B = 26 + rows.length * 22, H = Math.round(Math.max(280, Math.min(innerHeight * 0.44, 460))) + B;
      canvas.style.width = W + "px"; canvas.style.height = H + "px";
      canvas.width = Math.round(W * z); canvas.height = Math.round(H * z);
      const g = canvas.getContext("2d");
      g.setTransform(z, 0, 0, z, 0, 0);
      const tu = tuningSemis(r), home = tonicPc(r);
      const X = (t) => (t / T) * W, Y = (m) => H - ((m - lo + 0.5) / (hi - lo + 1)) * (H - B);

      g.save();
      g.beginPath(); g.rect(0, B, W, H - B); g.clip();
      const glows = [[state.inst, state.layers.b || state.layers.m], [state.voc, state.layers.v || state.layers.m]];
      if (glows.some(([gl]) => gl && gl.ok)) {
        const y = Y(GLOW.hi + 0.5), h = Y(GLOW.lo - 0.5) - y, x = X(opts.glowStart || 0);
        for (const [gl, on] of glows) if (gl && gl.ok && on) g.drawImage(gl.img, x, y, X(gl.img.width * GLOW.spf), h);
      } else noteGlow(g, r, X, Y, W, H);
      g.restore();

      for (const sec of r.sections || []) {
        const x = X(sec.t), w = Math.max(1, X(sec.d) - 1);
        g.fillStyle = partColor(sec.label);
        g.fillRect(x, 0, w, 20);
        const long = partName(sec) + ({ rap: " rap", scream: " scream", none: " no voice" }[sec.vocal] || "");
        g.font = "600 12px " + FONT; g.fillStyle = "#111";
        const text = w > g.measureText(long).width + 10 ? long : w > 16 ? partName(sec) : "";
        if (text) g.fillText(text, x + 6, 14.5);
      }

      rows.forEach((kind, i) => {
        const y = 24 + i * 22;
        let last = -999;
        g.font = "600 12px " + FONT;
        for (const c of chordListForView(r, shownMode())) {
          if (!c || !c.name || c.name === "N") continue;
          const src = chordSource(c), sug = src === "suggested", label = nice(kind === "c" ? c.name : romanOf(c, r));
          const x = X(c.t), w = Math.max(1, X(c.d) - 2);
          g.strokeStyle = g.fillStyle = sug ? p.sug : p.ink;
          g.setLineDash(sug ? [3, 3] : []);
          if (kind === "c") {
            if (src === "heard") { g.globalAlpha = 0.15; g.fillRect(x, y, w, 18); g.globalAlpha = 1; }
            else { g.lineWidth = 1; g.globalAlpha = sug ? 1 : 0.55; g.strokeRect(x + 0.5, y + 0.5, Math.max(w - 1, 1), 17); g.globalAlpha = 1; }
          }
          const tw = g.measureText(label).width;
          if (w > tw + 6 && x > last) { g.fillText(label, x + 5, y + 13.5); last = x + tw + 4; }
        }
        g.setLineDash([]);
      });

      g.fillStyle = p.voc;
      for (const ph of r.phrases || []) g.fillRect(X(ph.t), B - 6, 1.5, 6);

      g.save();
      g.beginPath(); g.rect(0, B, W, H - B); g.clip();
      g.font = "11px " + FONT;
      for (let m = lo; m <= hi; m++) {
        const pc = ((m % 12) + 12) % 12;
        if (pc !== 0 && pc !== 7) continue;
        g.strokeStyle = g.fillStyle = p.ink; g.lineWidth = 1;
        g.globalAlpha = pc ? 0.07 : 0.16;
        g.beginPath(); g.moveTo(0, Y(m)); g.lineTo(W, Y(m)); g.stroke();
        g.globalAlpha = 0.7;
        for (let x = 6; x < W; x += 900) g.fillText(NM[pc] + (Math.floor(m / 12) - 1), x, Y(m) - 3);
      }
      g.setLineDash([8, 6]); g.lineWidth = 1.4;
      for (let m = lo; m <= hi; m++) {
        if (((m % 12) + 12) % 12 !== home) continue;
        const y = Y(m + tu);
        g.globalAlpha = 0.6;
        g.beginPath(); g.moveTo(0, y); g.lineTo(W, y); g.stroke();
        g.globalAlpha = 0.95;
        for (let x = 40; x < W; x += 900) g.fillText("home " + nice(homeName(r)), x, y - 4);
      }
      g.setLineDash([]); g.globalAlpha = 1;

      const mel = (r.layers && r.layers.melody) || {}, down = 12 * (Number(mel.octave) || 0);
      if (state.layers.m) {
        g.fillStyle = p.mel; g.font = "600 11px " + FONT;
        for (const [notes, shift, alpha] of [[mel.notes, down, 0.85], [r.layers && r.layers.lead && r.layers.lead.notes, 0, 0.42]]) {
          for (const n of notes || []) {
            const x = X(n.t), w = Math.max(1.5, X(n.d) - 1), y = Y(n.p - shift + tu);
            g.globalAlpha = alpha;
            g.beginPath(); g.roundRect(x, y - 3.5, w, 7, 3); g.fill();
            if (zoom && w > 8) { g.globalAlpha = 1; g.fillText(nice(degreeOf(n, r)), x, y - 6); }
          }
        }
        g.globalAlpha = 1;
      }

      // unbroken lines: flow, lead, bass, voice. Without a measured line, the written notes stand in for it.
      g.lineCap = "round";
      const base = zoom ? 2.1 : 1.15;
      const curve = (c, color, on, shift, width) => {
        if (!on || !hasCurve(c) || !c.fps) return;
        g.strokeStyle = color;
        for (let i = 1; i < c.pitch.length; i++) {
          const a = c.pitch[i - 1], b = c.pitch[i];
          if (a == null || b == null || Math.abs(a - b) > 3) continue;
          g.lineWidth = c.loud ? width + (zoom ? 2.2 : 1.2) * (c.loud[i] || 0) : width + 0.5;
          g.beginPath();
          g.moveTo(X((c.t || 0) + (i - 1) / c.fps), Y(a + shift));
          g.lineTo(X((c.t || 0) + i / c.fps), Y(b + shift));
          g.stroke();
        }
      };
      const bassNotes = (r.layers && r.layers.bass && r.layers.bass.notes) || [];
      curve(r.flow, p.flow, state.layers.h, tu, base);
      curve(r.lead_line, p.mel, state.layers.m, 0, base);
      curve(hasCurve(r.bass_line) ? r.bass_line : notesToCurve(bassNotes, T, 25, tu), p.bass, state.layers.b, 0, base + 0.3);
      curve(hasCurve(r.vocal_line) ? r.vocal_line : notesToCurve(mel.notes, T, 25, tu - down), p.voc, state.layers.v, 0, base + 0.4);
      g.restore();
      movePlayhead(state.playhead);
    }

    function movePlayhead(t) {
      state.playhead = Math.max(0, Math.min(state.T, Number(t) || 0));
      now.style.transform = `translateX(${(state.playhead / state.T) * canvas.clientWidth}px)`;
      markChord();
    }

    function setSong(next) {
      state.res = next;
      state.T = Math.max(computeDuration(next), Number(opts.duration) || 0);
      state.bounds = pitchBounds(next);
      canvas.setAttribute("aria-label", `Vocals, melody, bass, chords and harmony, ${clock(state.T)} long`);
      loadGlow("voc", opts.glowVocUrl); loadGlow("inst", opts.glowInstUrl);
      if (!hasFlow(next)) setFlow(false);
      updateModes(); updateNote(); renderChart(); paint();
    }

    let width = 0;
    const sizes = new ResizeObserver(() => { if (wrap.clientWidth && wrap.clientWidth !== width) { width = wrap.clientWidth; paint(); } });
    sizes.observe(wrap);
    const offTheme = PlayTheme.onChange(paint);
    setSong(res);

    return {
      update(next, nextOpts) { opts = { ...opts, ...(nextOpts || {}) }; setSong(next); },
      setPlayhead(t, playing) {
        state.playing = !!playing;
        movePlayhead(t); sound();
        if (state.zoom && playing) {
          const x = (state.playhead / state.T) * canvas.clientWidth, a = wrap.scrollLeft, v = wrap.clientWidth;
          if (x < a || x > a + v * 0.8) wrap.scrollLeft = x - v * 0.2;
        }
      },
      setFlow, setChordMode, toggleZoom,
      toggleLayer(k) { state.layers[k] = checks[k].checked = !state.layers[k]; paint(); },
      destroy() {
        state.dead = true;
        if (state.pad) state.pad.ctx.close();
        sizes.disconnect(); offTheme();
        container.replaceChildren(); chartEl.replaceChildren();
      },
    };
  }

  globalThis.SpectralView = {
    mount, wash,
    _pure: {
      nice, clock, midiToHz, chordNotes, tuningSemis, tonicPc, homeName, partName, partColor,
      hasCurve, hasFlow, hasSuggested, hasCombined, chordListForView,
      computeDuration, pitchBounds, notesToCurve, romanOf, degreeOf, chordSource, formatFacts,
    },
  };
})();
