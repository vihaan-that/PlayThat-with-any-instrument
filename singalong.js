// Sing-along panel (Module 2). Sets globalThis.SingAlong = {mount, destroy, _pure}.
// mount(container, res, {stemOffset, bar, glow}) -> {play, stop, seek, time, playing, setSpeed, setLoop, destroy}
//   stemOffset = song time (s) at the stems' t=0 (the job's range start)
//   bar: false = no play/seek/section/speed controls here: the page drives the returned handle instead
//   glow: [urls] of /api/glow pictures, scrolled behind the lane
// Needs PlayTheme (theme.js) and SongCore (singAlongModel, normalizeResult); uses Instruments.fit if present.
// No practice scoring (spec Revision 6): the live mic pitch is drawn as a visual guide only.
(function () {
  "use strict";

  // ------------------------------------------------------------ pure helpers
  const midiToHz = (m) => 440 * Math.pow(2, (m - 69) / 12);
  // the three voices of the flowing harmony at song time t: home, its fifth, and the voice that slides
  const flowNotes = (flow, t, shift) => {
    const i = Math.min(flow.pitch.length - 1, Math.max(0, Math.round((t - flow.t) * flow.fps)));
    return [flow.home, flow.home + 7, flow.pitch[i]].map((p) => p + shift);
  };
  const hzToMidi = (hz) => 69 + 12 * Math.log2(hz / 440);

  // Index of the word being sung at time t: the last word that started at or before t, kept
  // lit until the next word starts, unless the gap after it exceeds `hold` seconds. -1 = none.
  function currentWordIndex(words, t, hold) {
    if (!words || !words.length) return -1;
    hold = hold == null ? 1.5 : hold;
    let lo = 0, hi = words.length - 1, ans = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (words[mid].t <= t) { ans = mid; lo = mid + 1; } else hi = mid - 1;
    }
    if (ans < 0) return -1;
    const w = words[ans];
    return t > w.t + Math.max(w.d || 0, hold) ? -1 : ans;
  }

  // MIDI pitch -> y pixel (higher pitch = smaller y), with a vertical pad.
  function laneY(p, lo, hi, height, pad) {
    pad = pad == null ? 8 : pad;
    const span = Math.max(1, hi - lo), usable = height - 2 * pad;
    return height - pad - ((p - lo) / span) * usable;
  }
  // Song time -> x pixel; the playhead sits at width*nowFrac, `win` seconds are visible.
  function laneX(t, now, width, nowFrac, win) {
    return width * nowFrac + ((t - now) / win) * width;
  }

  function rms(buf) {
    let s = 0;
    for (let i = 0; i < buf.length; i++) s += buf[i] * buf[i];
    return Math.sqrt(s / (buf.length || 1));
  }

  // YIN pitch detector. Returns frequency in Hz, or 0 when unvoiced.
  function yin(buf, sr, opts) {
    const o = opts || {}, thr = o.threshold || 0.12;
    const minHz = o.minHz || 70, maxHz = o.maxHz || 1100;
    const tauMax = Math.min(Math.floor(sr / minHz), buf.length >> 1);
    const tauMin = Math.max(2, Math.floor(sr / maxHz));
    const W = buf.length - tauMax;
    if (W < 16 || tauMax <= tauMin + 2) return 0;
    const d = new Float32Array(tauMax + 1), cm = new Float32Array(tauMax + 1);
    for (let tau = 1; tau <= tauMax; tau++) {
      let s = 0;
      for (let i = 0; i < W; i++) { const x = buf[i] - buf[i + tau]; s += x * x; }
      d[tau] = s;
    }
    cm[0] = 1;
    let run = 0;
    for (let tau = 1; tau <= tauMax; tau++) {
      run += d[tau];
      cm[tau] = run > 0 ? (d[tau] * tau) / run : 1;
    }
    let tau = -1;
    for (let t = tauMin; t < tauMax; t++) {
      if (cm[t] < thr) {
        while (t + 1 < tauMax && cm[t + 1] < cm[t]) t++;
        tau = t; break;
      }
    }
    if (tau < 0) return 0;
    let better = tau;
    if (tau > 1 && tau < tauMax) {
      const a = cm[tau - 1], b = cm[tau], c = cm[tau + 1], den = a - 2 * b + c;
      if (den !== 0) better = tau + (a - c) / (2 * den);
    }
    return sr / better;
  }

  function fmt(t) {
    t = Math.max(0, t || 0);
    return Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
  }

  function el(tag, props, kids) {
    const e = document.createElement(tag);
    Object.assign(e, props || {});
    (kids || []).forEach((k) => e.appendChild(typeof k === "string" ? document.createTextNode(k) : k));
    return e;
  }

  // ------------------------------------------------------------ panel
  let inst = null;

  function destroy() {
    if (!inst) return;
    const s = inst; inst = null;
    s.dead = true;
    cancelAnimationFrame(s.raf);
    s.offTheme();
    s.stems.forEach((m) => { try { m.el.pause(); m.el.removeAttribute("src"); m.el.load(); } catch (e) {} });
    if (s.micStream) s.micStream.getTracks().forEach((t) => t.stop());
    try { s.ctx && s.ctx.close(); } catch (e) {}
    if (s.root.parentNode) s.root.parentNode.removeChild(s.root);
  }

  function mount(container, res, opts) {
    destroy();
    opts = opts || {};
    const SC = globalThis.SongCore;
    const r = SC.normalizeResult(res);
    const stemUrls = Object.entries(r.stems || {}).filter(([, u]) => u);
    const hasStems = stemUrls.length > 0;
    const hasVocals = stemUrls.some(([k]) => k === "vocals");
    const sections = r.sections || [];
    const baseModel = SC.singAlongModel(res, 0);
    const hasWords = baseModel.words.length > 0;

    const s = inst = {
      dead: false, r, playing: false, t: 0, speed: 1, tr: 0, loop: null, guide: 30, synth: !hasStems,
      stems: [], model: baseModel, words: baseModel.words, ctx: null, master: null, clockWall: 0, clockT: 0,
      schedFrom: 0, mic: null, micStream: null, micHist: [], raf: 0,
    };
    s.end = Math.max(0, ...baseModel.notes.map((n) => n.t + n.d), ...baseModel.words.map((w) => w.t + w.d),
      ...sections.map((x) => x.t + x.d));

    // ---- DOM
    const root = s.root = el("div", { className: "sa" });
    const row = () => el("div", { className: "sa-row" });
    const lbl = (text, ctl) => el("label", {}, [text + " ", ctl]);
    const check = (text, ctl) => el("label", {}, [ctl, " " + text]);

    const bar = row();
    const playBtn = el("button", { type: "button", className: "btn", textContent: "Play" });
    const seek = el("input", { type: "range", min: 0, max: Math.max(1, Math.ceil(s.end)), step: 0.1, value: 0, ariaLabel: "Position in the song" });
    const timeTxt = el("span", { className: "num", textContent: "0:00" });
    const loopSel = el("select");
    loopSel.appendChild(el("option", { value: -1, textContent: "Whole song" }));
    sections.forEach((x, i) => loopSel.appendChild(el("option", { value: i, textContent: `Loop ${x.label || "section"} (${fmt(x.t)}-${fmt(x.t + x.d)})` })));
    const speedSel = el("select");
    [0.5, 0.75, 1].forEach((v) => speedSel.appendChild(el("option", { value: v, textContent: v + "×", selected: v === 1 })));
    bar.append(playBtn, seek, timeTxt, lbl("Section", loopSel), lbl("Speed", speedSel));

    const mix = row();
    const guideVol = el("input", { type: "range", min: 0, max: 100, value: 30, id: "guideVol" });
    const synthChk = el("input", { type: "checkbox", checked: s.synth });
    const micBtn = el("button", { type: "button", className: "btn", textContent: "Show my voice" });
    micBtn.title = "Draws your singing over the tune with the microphone. Just a picture: nothing is graded.";
    micBtn.setAttribute("aria-pressed", "false");
    const flow = res.flow && (res.flow.pitch || []).length ? res.flow : null;
    const flowChk = el("input", { type: "checkbox", id: "flowPad" });
    mix.append(micBtn);
    if (hasVocals) mix.append(lbl("Singer’s volume", guideVol));
    mix.append(check("Play the tune softly", synthChk));
    if (flow) mix.append(check("Flowing harmony", flowChk));
    const trSel = el("select");
    for (let i = -5; i <= 5; i++) trSel.appendChild(el("option", { value: i, textContent: (i > 0 ? "+" : "") + i, selected: i === 0 }));
    const trNote = el("span", { className: "muted", textContent: "The recording keeps its key." });
    trNote.hidden = true;
    const fitSel = el("select", { ariaLabel: "Fit to my voice" });
    [["", "Fit to my voice"], ["low", "Lower voice"], ["high", "Higher voice"]].forEach(([v, t]) => fitSel.appendChild(el("option", { value: v, textContent: t })));
    if (globalThis.Instruments && baseModel.notes.length) mix.append(fitSel);
    mix.append(lbl("Transpose", trSel), trNote);

    const status = el("p", { className: "sa-status muted" });
    status.setAttribute("role", "status");
    const canvas = el("canvas", { className: "sa-lane" });
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "The tune to sing, moving past the line that marks now");
    const lyric = el("div", { className: "sa-words" });
    const noWords = el("p", { className: "sa-words muted", textContent: "No words were found in this song. Hum along, or paste the lyrics in Studio." });
    if (opts.bar !== false) root.append(bar);
    root.append(canvas, hasWords ? lyric : noWords, mix, status);
    container.appendChild(root);

    // the glow pictures cover MIDI 24-84 at 3 rows a semitone, one column per 512 samples at 22.05 kHz (serve.py)
    const glows = (opts.glow || []).filter(Boolean).map((src) => el("img", { src }));
    let col = null;
    const readTheme = () => { col = PlayTheme.palette(); };
    s.offTheme = PlayTheme.onChange(readTheme);
    readTheme();

    const say = (m) => { status.textContent = m; };
    say(hasStems
      ? (hasVocals ? "The singer is turned down so you can take over. " : "") + "You sing with the recording’s own " + stemUrls.filter(([k]) => k !== "vocals").map(([k]) => k).join(", ") + "."
      : "This song has no separated backing track, so a soft synth plays the tune for you.");

    // ---- audio graph
    function ensureCtx() {
      if (s.ctx) return;
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      s.ctx = new AC();
      s.master = s.ctx.createGain(); s.master.connect(s.ctx.destination);
      s.synthGain = s.ctx.createGain(); s.synthGain.gain.value = 0.25; s.synthGain.connect(s.master);
      stemUrls.forEach(([name, url]) => {
        const a = new Audio(); a.crossOrigin = "anonymous"; a.preload = "auto"; a.src = url;
        a.preservesPitch = true; a.mozPreservesPitch = true; a.webkitPreservesPitch = true;
        const g = s.ctx.createGain();
        g.gain.value = name === "vocals" ? s.guide / 100 : 1;
        s.ctx.createMediaElementSource(a).connect(g); g.connect(s.master);
        a.addEventListener("error", () => say("Could not load stem: " + name));
        s.stems.push({ name, el: a, gain: g });
      });
    }
    // stems start at the transcribed range's start (opts.stemOffset, seconds); song times are absolute
    const off = Math.max(0, +opts.stemOffset || 0);
    const stemT = () => (s.stems.length ? s.stems[0].el.currentTime + off : null);
    const loopRange = () => s.loop;

    function seekTo(t) {
      s.t = Math.max(0, t);
      s.stems.forEach((m) => { try { m.el.currentTime = Math.max(0, s.t - off); } catch (e) {} });
      if (s.ctx) { s.clockWall = s.ctx.currentTime; s.clockT = s.t; }
      s.schedFrom = s.t;
      s.micHist = s.micHist.filter((h) => h.t <= s.t);
    }

    function stop() {
      s.playing = false;
      s.stems.forEach((m) => m.el.pause());
      playBtn.textContent = "Play";
    }

    async function start() {
      ensureCtx();
      if (s.ctx.state === "suspended") await s.ctx.resume();
      const lr = loopRange();
      if (lr && (s.t < lr[0] || s.t >= lr[1])) s.t = lr[0];
      if (s.end > 0 && s.t >= s.end) s.t = 0;
      seekTo(s.t);
      s.stems.forEach((m) => { m.el.playbackRate = s.speed; });
      // a stem that is slow to load joins late (tick() locks it to the first) instead of holding everyone up
      const all = Promise.all(s.stems.map((m) => m.el.play().catch(() => say("Could not play the " + m.name + "."))));
      await Promise.race([all, new Promise((r) => setTimeout(r, 1500))]);
      if (s.dead) return;
      s.clockWall = s.ctx.currentTime; s.clockT = s.t;
      s.playing = true; playBtn.textContent = "Pause";
    }

    // short synth notes, scheduled a little ahead; pitch includes the transpose
    function scheduleSynth() {
      if (!s.synth || !s.ctx) return;
      const ahead = 0.3 * s.speed, ctxNow = s.ctx.currentTime;
      const lr = loopRange(), limit = Math.min(s.t + ahead, lr ? lr[1] : Infinity);
      for (const n of s.model.notes) {
        if (n.t < s.schedFrom) continue;
        if (n.t >= limit) break;
        const when = Math.max(ctxNow, ctxNow + (n.t - s.t) / s.speed), dur = Math.max(0.08, n.d / s.speed);
        const o = s.ctx.createOscillator(), g = s.ctx.createGain();
        o.type = "triangle"; o.frequency.value = midiToHz(n.p);
        const v = 0.2 + 0.6 * (n.a == null ? 0.7 : n.a);
        g.gain.setValueAtTime(0.0001, when);
        g.gain.linearRampToValueAtTime(v, when + 0.02);
        g.gain.setValueAtTime(v, when + Math.max(0.02, dur - 0.06));
        g.gain.linearRampToValueAtTime(0.0001, when + dur);
        o.connect(g); g.connect(s.synthGain);
        o.start(when); o.stop(when + dur + 0.05);
      }
      s.schedFrom = Math.max(s.schedFrom, limit);
    }

    // flowing harmony: home and its fifth held, and one voice sliding along res.flow. Follows the recording's tuning.
    function playFlow() {
      if (!s.ctx || !flow) return;
      const now = s.ctx.currentTime, on = s.playing && flowChk.checked;
      if (!s.pad) {
        if (!on) return;
        const g = s.ctx.createGain(); g.gain.value = 0; g.connect(s.master);
        const osc = [0.5, 0.35, 0.6].map((v) => {
          const o = s.ctx.createOscillator(), og = s.ctx.createGain();
          o.type = "triangle"; og.gain.value = v; o.connect(og); og.connect(g); o.start();
          return o;
        });
        s.pad = { g, osc, on: false };
      }
      const p = flowNotes(flow, s.t, s.tr + (res.tuning_cents || 0) / 100);
      if (on) s.pad.osc.forEach((o, i) => o.frequency.setTargetAtTime(midiToHz(p[i]), now, s.pad.on ? 0.04 : 0.001));
      if (on !== s.pad.on) s.pad.g.gain.setTargetAtTime(on ? 0.12 : 0, now, 0.08);
      s.pad.on = on;
    }

    // ---- mic (visual guide only, started by the user's click)
    async function micToggle() {
      if (s.micStream) { micOff(); return; }
      try {
        ensureCtx();
        if (s.ctx.state === "suspended") await s.ctx.resume();
        const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
        if (s.dead) { stream.getTracks().forEach((t) => t.stop()); return; }
        s.micStream = stream;
        const src = s.ctx.createMediaStreamSource(stream);
        const an = s.ctx.createAnalyser(); an.fftSize = 2048;
        src.connect(an);
        s.mic = { an, src, buf: new Float32Array(an.fftSize) };
        micBtn.setAttribute("aria-pressed", "true");
        say("Listening. Headphones keep the backing track out of the microphone.");
      } catch (e) { say("The microphone is not available (" + ((e && e.message) || e) + "). Allow it in the browser’s site settings, then try again."); }
    }
    function micOff() {
      if (s.micStream) s.micStream.getTracks().forEach((t) => t.stop());
      try { s.mic && s.mic.src.disconnect(); } catch (e) {}
      s.micStream = null; s.mic = null; micBtn.setAttribute("aria-pressed", "false");
    }
    function pollMic() {
      if (!s.mic || !s.playing) return;
      s.mic.an.getFloatTimeDomainData(s.mic.buf);
      const hz = rms(s.mic.buf) > 0.015 ? yin(s.mic.buf, s.ctx.sampleRate) : 0;
      s.micHist.push({ t: s.t, m: hz > 0 ? hzToMidi(hz) : null });
      if (s.micHist.length > 600) s.micHist.splice(0, s.micHist.length - 600);
    }

    // transpose moves the target line and synth guide only
    function setTranspose(v) {
      s.tr = v;
      s.model = SC.singAlongModel(res, v);
      s.schedFrom = s.t;
      trNote.hidden = v === 0;
      trSel.value = v;
    }

    // ---- drawing
    const WIN = 8, NOW = 0.25;
    function draw() {
      const dpr = globalThis.devicePixelRatio || 1;
      const W = canvas.clientWidth, H = canvas.clientHeight;
      if (!W || !H) return;
      if (canvas.width !== Math.round(W * dpr)) { canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); }
      const g = canvas.getContext("2d");
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, W, H);
      const ps = s.model.notes.map((n) => n.p);
      let lo = ps.length ? Math.min(...ps) - 2 : 55, hi = ps.length ? Math.max(...ps) + 2 : 79;
      if (hi - lo < 12) { const c = (hi + lo) / 2; lo = c - 6; hi = c + 6; }
      const tu = (res.tuning_cents || 0) / 100;
      const pxs = 22050 / 512, up = laneY(84.5 + s.tr, lo, hi, H), down = laneY(23.5 + s.tr, lo, hi, H);
      g.globalAlpha = 0.8;
      for (const im of glows) if (im.complete && im.naturalWidth) {
        g.drawImage(im, laneX(off, s.t, W, NOW, WIN), up, (im.naturalWidth / pxs / WIN) * W, down - up);
      }
      g.globalAlpha = 1;
      const homePc = r.key ? ((["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"].indexOf(r.key.split(" ")[0].replace("Db","C#").replace("Eb","D#").replace("Gb","F#").replace("Ab","G#").replace("Bb","A#"))) + 12) % 12 : -1;
      g.lineWidth = 1;
      for (let p = Math.ceil(lo); p <= hi; p++) {
        const pc = ((p % 12) + 12) % 12;
        if ([1, 3, 6, 8, 10].includes(pc)) continue;
        const y = laneY(p, lo, hi, H);
        g.strokeStyle = pc === 0 ? "rgba(127,127,127,.28)" : "rgba(127,127,127,.12)";
        g.beginPath(); g.moveTo(0, y); g.lineTo(W, y); g.stroke();
      }
      if (homePc >= 0) {
        g.save(); g.setLineDash([8, 6]); g.strokeStyle = g.fillStyle = col.ink; g.globalAlpha = 0.6; g.lineWidth = 1.4; g.font = "11px system-ui, sans-serif";
        for (let p = Math.floor(lo); p <= Math.ceil(hi); p++) {
          if (((p % 12) + 12) % 12 !== homePc) continue;
          const y = laneY(p + s.tr + tu, lo, hi, H);
          g.beginPath(); g.moveTo(0, y); g.lineTo(W, y); g.stroke();
          g.fillText("home " + String(r.key).split(" ")[0].replace("#", "♯").replace(/b$/, "♭"), 8, y - 4);
        }
        g.restore();
      }
      // phrase ticks along the top edge
      if (Array.isArray(res.phrases)) {
        g.fillStyle = col.voc;
        for (const ph of res.phrases) {
          const x = laneX(ph.t, s.t, W, NOW, WIN);
          if (x >= -2 && x <= W + 2) g.fillRect(x, 0, 1.5, 8);
        }
      }
      // flowing harmony ribbon
      if (flow && flowChk.checked && Array.isArray(flow.pitch)) {
        g.strokeStyle = col.flow; g.lineWidth = 2.5; g.globalAlpha = 0.7; g.beginPath();
        let pen = false;
        const i0 = Math.max(0, Math.floor(((s.t - WIN * NOW) - (flow.t || 0)) * flow.fps));
        const i1 = Math.min(flow.pitch.length - 1, Math.ceil(((s.t + WIN * (1 - NOW)) - (flow.t || 0)) * flow.fps));
        for (let i = i0; i <= i1; i++) {
          const v = flow.pitch[i];
          if (v == null || !Number.isFinite(v)) { pen = false; continue; }
          const x = laneX((flow.t || 0) + i / flow.fps, s.t, W, NOW, WIN);
          const y = laneY(Math.min(hi, Math.max(lo, v + s.tr + tu)), lo, hi, H);
          if (pen) g.lineTo(x, y); else { g.moveTo(x, y); pen = true; }
        }
        g.stroke(); g.globalAlpha = 1;
      }
      const nh = Math.max(6, Math.min(16, ((H - 16) / (hi - lo)) * 0.7));
      s.model.notes.forEach((n) => {
        const x = laneX(n.t, s.t, W, NOW, WIN), w = Math.max(3, (n.d / WIN) * W);
        if (x + w < 0 || x > W) return;
        const active = s.t >= n.t && s.t < n.t + n.d;
        g.fillStyle = col.mel;
        g.globalAlpha = active ? 1 : 0.5;
        g.beginPath();
        const y = laneY(n.p, lo, hi, H) - nh / 2;
        if (g.roundRect) g.roundRect(x, y, w, nh, nh / 2); else g.rect(x, y, w, nh);
        g.fill();
        if (active) { g.strokeStyle = col.ink; g.lineWidth = 1.5; g.stroke(); }
      });
      g.globalAlpha = 1;
      // continuous target vocal line (emerald)
      if (res.vocal_line && Array.isArray(res.vocal_line.pitch)) {
        const vl = res.vocal_line;
        g.strokeStyle = col.voc; g.lineWidth = 2.6; g.lineJoin = "round"; g.beginPath();
        let pen = false, prev = null;
        const i0 = Math.max(0, Math.floor(((s.t - WIN * NOW) - (vl.t || 0)) * vl.fps));
        const i1 = Math.min(vl.pitch.length - 1, Math.ceil(((s.t + WIN * (1 - NOW)) - (vl.t || 0)) * vl.fps));
        for (let i = i0; i <= i1; i++) {
          const v = vl.pitch[i];
          if (v == null || !Number.isFinite(v) || (prev != null && Math.abs(v - prev) > 3)) { pen = false; prev = v; continue; }
          prev = v;
          const x = laneX((vl.t || 0) + i / vl.fps, s.t, W, NOW, WIN);
          const y = laneY(Math.min(hi, Math.max(lo, v + s.tr)), lo, hi, H);
          if (pen) g.lineTo(x, y); else { g.moveTo(x, y); pen = true; }
        }
        g.stroke();
      }
      // live mic line: a visual guide only, no grading
      g.strokeStyle = col.ink; g.lineWidth = 3; g.lineJoin = "round"; g.beginPath();
      let pen = false;
      for (const h of s.micHist) {
        if (h.m == null || h.t < s.t - WIN * NOW || h.t > s.t + 0.05) { pen = false; continue; }
        const x = laneX(h.t, s.t, W, NOW, WIN), y = laneY(Math.min(hi, Math.max(lo, h.m)), lo, hi, H);
        if (pen) g.lineTo(x, y); else { g.moveTo(x, y); pen = true; }
      }
      g.stroke();
      g.strokeStyle = col.now; g.lineWidth = 2;
      g.beginPath(); g.moveTo(W * NOW, 0); g.lineTo(W * NOW, H); g.stroke();
    }

    let wordEls = [], shownKey = null, lyA = 0;
    function drawLyrics(wi) {
      if (!hasWords) return;
      const w = s.words, ls = s.r.lines || [];
      let a, b, li = -1;
      for (let i = 0; i < ls.length; i++) if (s.t >= ls[i].t - 0.5 && s.t < ls[i].t + ls[i].d + 0.5) { li = i; break; }
      if (li >= 0) {
        a = Math.max(0, w.findIndex((x) => x.t >= ls[li].t - 0.05));
        b = w.findIndex((x, i) => i > a && x.t >= ls[li].t + ls[li].d - 0.05);
        if (b < 0) b = w.length;
      } else {
        const next = w.findIndex((x) => x.t > s.t);
        const c = Math.max(0, wi >= 0 ? wi : next >= 0 ? next : w.length - 1);
        a = Math.floor(c / 8) * 8; b = Math.min(w.length, a + 8);
      }
      const key = a + ":" + b;
      if (key !== shownKey) {
        shownKey = key; lyA = a; lyric.textContent = ""; wordEls = [];
        for (let i = a; i < b; i++) {
          const span = el("span", { className: "sa-word" });
          span.appendChild(el("span", { textContent: w[i].w }));
          if (w[i].roman) span.appendChild(el("small", { textContent: w[i].roman }));
          lyric.appendChild(span); wordEls[i - a] = span;
        }
      }
      wordEls.forEach((e, k) => {
        e.classList.toggle("now", lyA + k === wi);
        e.classList.toggle("sung", lyA + k < wi);
      });
    }

    function tick() {
      if (s.dead) return;
      if (s.playing) {
        const m = stemT();
        if (m != null) {
          s.t = m;
          for (let i = 1; i < s.stems.length; i++) {   // keep every stem locked to the first
            if (Math.abs(s.stems[i].el.currentTime + off - m) > 0.08) s.stems[i].el.currentTime = Math.max(0, m - off);
          }
        } else s.t = s.clockT + (s.ctx.currentTime - s.clockWall) * s.speed;
        const lr = loopRange();
        if (lr && s.t >= lr[1]) seekTo(lr[0]);
        else if (s.end > 0 && s.t >= s.end + 0.5) { stop(); seekTo(0); }
        scheduleSynth(); pollMic();
      }
      playFlow();
      seek.value = s.t; timeTxt.textContent = fmt(s.t);
      draw(); drawLyrics(currentWordIndex(s.words, s.t));
      s.raf = requestAnimationFrame(tick);
    }

    // ---- wiring
    playBtn.onclick = () => (s.playing ? stop() : start());
    seek.oninput = () => seekTo(+seek.value);
    function setLoop(range) {
      s.loop = range || null;
      if (s.loop && (s.t < s.loop[0] || s.t >= s.loop[1])) seekTo(s.loop[0]);
    }
    function setSpeed(v) {
      if (s.ctx) { s.clockT = s.t; s.clockWall = s.ctx.currentTime; }
      s.speed = v;
      s.stems.forEach((m) => { m.el.playbackRate = v; m.el.preservesPitch = true; });
    }
    loopSel.onchange = () => { const x = sections[+loopSel.value]; setLoop(x && [x.t, x.t + x.d]); };
    speedSel.onchange = () => setSpeed(+speedSel.value);
    trSel.onchange = () => setTranspose(+trSel.value);
    guideVol.oninput = () => {
      s.guide = +guideVol.value;
      const v = s.stems.find((m) => m.name === "vocals"); if (v) v.gain.gain.value = s.guide / 100;
    };
    synthChk.onchange = () => { s.synth = synthChk.checked; s.schedFrom = s.t; };
    micBtn.onclick = micToggle;
    fitSel.onchange = () => {
      const v = fitSel.value; if (!v) return;
      try {
        const I = globalThis.Instruments;
        const best = I.fit(baseModel.notes, r.chords, "voice", { key: r.key, range: I.profiles.voice.presets[v] })[0];
        const sh = Math.max(-5, Math.min(5, best ? best.shift : 0));
        setTranspose(sh);
        say(best ? "Fit: " + best.why + (sh !== best.shift ? " (limited to +/-5)" : "") : "No fit found.");
      } catch (e) { say("Fit unavailable."); }
      fitSel.value = "";
    };

    s.raf = requestAnimationFrame(tick);
    return { play: start, stop, seek: seekTo, setLoop, setSpeed, time: () => s.t, playing: () => s.playing, destroy };
  }

  globalThis.SingAlong = {
    mount, destroy,
    _pure: { currentWordIndex, flowNotes, laneY, laneX, yin, rms, hzToMidi, midiToHz },
  };
})();
