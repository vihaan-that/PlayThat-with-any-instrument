// app.js: the PlayThat studio (piano-coach.html). Plain script, loaded last.
// One song is open at a time. App.base is the saved result (never changed), App.ov the user's own corrections, and
// App.view = base + corrections: what every workspace shows. Nothing here ever transcribes a song a second time.
// Everything that makes the song move goes through T, the transport (recording, separated stems, synth or Sing).
(function () {
"use strict";

// ======================================================================
//  PURE HELPERS (tests/app.test.js)
// ======================================================================
const clock = t => `${Math.floor(Math.max(0, t) / 60)}:${String(Math.floor(Math.max(0, t) % 60)).padStart(2, '0')}`;
const pretty = name => String(name || 'song').replace(/\.[a-z0-9]{2,4}$/i, '');

// "9/8" -> {beats_per_bar: 3, compound: true, label} (same rule as facts.parse_meter_label)
function parseMeterLabel(label) {
  const m = /^\s*(\d+)\s*\/\s*(\d+)\s*$/.exec(label || '');
  if (!m) return null;
  const num = +m[1], den = +m[2];
  if (num < 1 || ![2, 4, 8, 16].includes(den)) return null;
  const compound = den === 8 && num % 3 === 0 && num > 3;
  return { beats_per_bar: compound ? num / 3 : num, compound, label: `${num}/${den}`, conf: 1 };
}

// What a key press does. ctx: {typing, slider, widget, song, view, piano}
//   typing = in a text field or menu; slider = on a range input; widget = keyboard focus is on a button or checkbox;
//   piano = the letters belong to the on-screen keyboard (Lab, or step-by-step practice)
function keyAction(key, ctx) {
  if (key === 'Escape') return 'close';
  if (ctx.typing) return null;
  if (key === ' ') return ctx.song && !ctx.widget ? 'toggle' : null;
  if (key === 'ArrowLeft' || key === 'ArrowRight') return ctx.song && !ctx.slider ? (key === 'ArrowLeft' ? 'back' : 'forward') : null;
  const k = key.toLowerCase();
  if (k === 'k') return ctx.piano ? null : 'keys';
  if (ctx.view !== 'listen' || !ctx.song) return null;
  if (k === 'z') return 'zoom';
  return /^[1-5]$/.test(k) ? 'layer:' + 'vmbch'[k - 1] : null;
}

// Which note of a practice step a played key counts for: itself, or with any octave allowed, one of the same name
// that is still missing (a step can hold the same note in both hands).
function matchNote(m, all, got, anyOctave) {
  if (all.includes(m) && !got.has(m)) return m;
  const same = anyOctave ? all.filter(p => (p - m) % 12 === 0) : all.filter(p => p === m);
  return same.find(p => !got.has(p)) ?? same[0];
}

// What can sound, by key: 'song' = the recording, 'stem:x' = a separated part of it, 'notes:x' = a written layer on the
// synth, 'chords' and 'flow' = the app's own backing. songKeys = the ones that make up the whole song.
const songKeys = (stems, layers, media) => media ? (stems.length ? stems.map(s => 'stem:' + s) : ['song']) : layers.map(k => 'notes:' + k);

// What sounds with the keys in `on` switched on; along = the parts that are off play quietly underneath.
// -> {media: volume of the recording, gains: {stem: 0..1} | null, notes: [[layer, gain]] for the synth, flow}
function hearPlan(on, along, stems, layers, media) {
  const under = along ? 0.3 : 0, whole = songKeys(stems, layers, media).every(k => on.has(k));
  return {
    // the recording stands in for "all parts on" and for "along": a browser opens only 6 connections to a server
    media: !media ? 0 : whole ? 1 : under,
    gains: media && stems.length && !whole ? Object.fromEntries(stems.filter(s => on.has('stem:' + s)).map(s => [s, 1 - under])) : null,
    notes: layers.map(k => [k, on.has('notes:' + k) ? 1 : media ? 0 : under]).filter(([, gain]) => gain),
    flow: on.has('flow'),
  };
}

// The one-click mixes: [label, keys]
function quickPicks(stems, layers, media, hasChords) {
  const real = media && stems.includes('vocals'), voice = real ? 'stem:vocals' : layers.includes('melody') ? 'notes:melody' : null;
  return [['Whole song', songKeys(stems, layers, media)],
    ...(hasChords && voice ? [['Vocals + chords' + (real ? '' : ' (notes)'), [voice, 'chords']]] : []), ['All off', []]];
}

// The facts in the top bar. soft = the app is not sure of it, mine = the user set it.
function factChips(v) {
  const P = globalThis.SpectralView._pure, mine = k => (v.overridden || []).includes(k), out = [];
  const add = (text, conf, key, what) => {
    const own = mine(key), soft = !own && conf != null && conf < 0.6;
    out.push({ text: (soft ? 'probably ' : '') + text, soft, mine: own,
      title: own ? `${what}, set by you` : soft ? `${what}: only ${Math.round(conf * 100)}% sure. Correct it in Studio` : what });
  };
  if (v.key) add(P.nice(v.key), v.key_confidence, 'key', 'Key');
  // after a change of key the measured pitch is no longer the home note's
  const homePc = v.tonic_hz > 0 ? ((Math.round(69 + 12 * Math.log2(v.tonic_hz / 440) - (v.tuning_cents || 0) / 100) % 12) + 12) % 12 : -1;
  if (homePc === P.tonicPc(v)) add(`home ${P.nice(P.homeName(v))} = ${v.tonic_hz.toFixed(1)} Hz`, null, 'tonic_hz', 'The home note (Sa)');
  if (v.tuning_cents != null) {
    const c = Math.round(v.tuning_cents);
    add(Math.abs(c) < 8 ? 'in tune' : `${Math.abs(c)}¢ ${c < 0 ? 'flat' : 'sharp'}`, null, '', 'The recording’s own tuning, against A = 440 Hz');
  }
  if (v.tempo) add(`${Math.round(v.tempo)} bpm`, null, '', 'Tempo');
  if (v.meter && v.meter.label) add(v.meter.label, v.meter.conf, 'meter', 'Meter');
  if (v.style) add(v.style, v.style_scores ? v.style_scores[v.style] : null, 'style', 'Style');
  if (v.raga) add(`raga ${v.raga}`, null, 'raga', 'Raga');
  return out;
}

// The chords as quiet notes: the bass note at C2 and the chord from C3.
function chordBed(chords) {
  return (chords || []).flatMap(c => {
    const x = globalThis.SongCore.chordTones(c.name);
    return x ? [36 + x.bass, ...x.iv.map(i => 48 + x.root + i)].map(p => ({ t: c.t, d: c.d, p, a: 0.5 })) : [];
  });
}

globalThis.PlayThat = { _pure: { chordBed, clock, pretty, parseMeterLabel, keyAction, matchNote, songKeys, hearPlan, quickPicks, factChips } };
if (typeof document === 'undefined') return;   // under test: the helpers are all there is

const $ = id => document.getElementById(id);
const esc = t => String(t).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const nice = SpectralView._pure.nice;
const ONLINE = location.protocol !== 'file:';
const press2 = (el, on) => el.setAttribute('aria-pressed', String(!!on));

// ======================================================================
//  MUSIC THEORY
// ======================================================================
const NAMES = ['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B'];
const FLATS = ['C','D♭','D','E♭','E','F','G♭','G','A♭','A','B♭','B'];
const FLAT_KEYS = new Set([5,10,3,8,1]); // F, Bb, Eb, Ab, Db prefer flats
const pc = m => ((m % 12) + 12) % 12;
const isBlack = m => [1,3,6,8,10].includes(pc(m));
const nameOf = (m, flats=false) => (flats ? FLATS : NAMES)[pc(m)];
const fullName = m => nameOf(m) + (Math.floor(m/12) - 1);

const SCALES = {
  'Major':            { steps:[0,2,4,5,7,9,11], formula:'W W H W W W H' },
  'Natural minor':    { steps:[0,2,3,5,7,8,10], formula:'W H W W H W W' },
  'Harmonic minor':   { steps:[0,2,3,5,7,8,11], formula:'W H W W H W+H H' },
  'Major pentatonic': { steps:[0,2,4,7,9],      formula:'1 2 3 5 6, no half steps, great for improvising' },
  'Minor pentatonic': { steps:[0,3,5,7,10],     formula:'1 ♭3 4 5 ♭7' },
  'Blues':            { steps:[0,3,5,6,7,10],   formula:'1 ♭3 4 ♭5 5 ♭7' },
};
const RH_FINGERING = { // major scales, right hand, one octave
  0:'1 2 3 1 2 3 4 5', 7:'1 2 3 1 2 3 4 5', 2:'1 2 3 1 2 3 4 5', 9:'1 2 3 1 2 3 4 5', 4:'1 2 3 1 2 3 4 5',
  5:'1 2 3 4 1 2 3 4', 11:'1 2 3 1 2 3 4 5', 10:'4 1 2 3 1 2 3 4', 3:'3 1 2 3 4 1 2 3',
  8:'3 4 1 2 3 1 2 3', 1:'2 3 1 2 3 4 1 2', 6:'2 3 4 1 2 3 1 2'
};
const CHORDS = {
  'Major':      { iv:[0,4,7],    sym:'',     why:'root + major 3rd (4 semitones) + perfect 5th (7): bright, stable' },
  'Minor':      { iv:[0,3,7],    sym:'m',    why:'root + minor 3rd (3) + perfect 5th (7): darker, sad' },
  'Diminished': { iv:[0,3,6],    sym:'°',    why:'two stacked minor 3rds: tense, wants to resolve' },
  'Augmented':  { iv:[0,4,8],    sym:'+',    why:'two stacked major 3rds: dreamy, unresolved' },
  'Sus2':       { iv:[0,2,7],    sym:'sus2', why:'3rd replaced by 2nd: open, neither major nor minor' },
  'Sus4':       { iv:[0,5,7],    sym:'sus4', why:'3rd replaced by 4th: suspended, wants to fall to the 3rd' },
  'Major 7':    { iv:[0,4,7,11], sym:'maj7', why:'major triad + major 7th: jazzy, lush' },
  'Minor 7':    { iv:[0,3,7,10], sym:'m7',   why:'minor triad + minor 7th: mellow, soulful' },
  'Dominant 7': { iv:[0,4,7,10], sym:'7',    why:'major triad + minor 7th: bluesy, pulls strongly to the I chord' },
};

// ======================================================================
//  SYNTH
// ======================================================================
let ctx;
function audio() { if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)(); if (ctx.state === 'suspended') ctx.resume(); return ctx; }
function tone(midi, when=0, dur=1.4, vel=0.8, dest=null) {
  const a = audio(), t = a.currentTime + when, f = 440 * 2 ** ((midi - 69) / 12);
  // don't let the microphone "hear" the app's own synth as your playing
  Mic.ignoreUntil = Math.max(Mic.ignoreUntil, performance.now() + (when + 0.45) * 1000);
  const out = a.createGain(), lp = a.createBiquadFilter();
  lp.type = 'lowpass'; lp.frequency.value = Math.min(9000, f * 6);
  out.gain.setValueAtTime(0, t);
  out.gain.linearRampToValueAtTime(0.28 * vel, t + 0.006);
  out.gain.exponentialRampToValueAtTime(0.08 * vel, t + 0.35);
  out.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  [[ 'triangle', 1, 1 ], [ 'sine', 2, 0.35 ], [ 'sine', 3, 0.12 ]].forEach(([type, mult, g]) => {
    const o = a.createOscillator(), og = a.createGain();
    o.type = type; o.frequency.value = f * mult; og.gain.value = g;
    o.connect(og).connect(lp); o.start(t); o.stop(t + dur + 0.05);
  });
  lp.connect(out).connect(dest || a.destination);
}
const playSeq = (midis, gap = 0.35) => midis.forEach((m, i) => { tone(m, i * gap); setTimeout(() => flash(m, 'down', 200), i * gap * 1000); });
const playChord = (midis, when = 0, dur = 1.6) => midis.forEach(m => tone(m, when, dur, 0.6));
const sounding = notes => (notes || []).filter(n => Number.isFinite(n.p) && n.type !== 'pedal').sort((a, b) => a.t - b.t);

// Plays a note list in time with the song: each frame it schedules what starts in the next moment.
function follower(level) {
  return {
    notes: [], from: null, bus: null,
    tick(t, playing, rate) {
      if (!playing || !this.notes.length) { if (this.bus) this.cut(); return; }
      const until = t + 0.35, a = audio();
      if (this.from == null || t < this.from - 0.6 || t > this.from + 1) this.from = t;   // started or jumped
      if (!this.bus) { this.bus = a.createGain(); this.bus.gain.value = level; this.bus.connect(a.destination); }
      let lo = 0, hi = this.notes.length;
      while (lo < hi) { const m = (lo + hi) >> 1; if (this.notes[m].t < this.from) lo = m + 1; else hi = m; }
      for (; lo < this.notes.length && this.notes[lo].t < until; lo++) {
        const n = this.notes[lo];
        tone(n.p, Math.max(0, (n.t - t) / rate), Math.min(2.5, Math.max(0.15, n.d / rate + 0.1)), (n.gain == null ? 1 : n.gain) * (0.25 + 0.45 * (n.a == null ? 0.7 : n.a)), this.bus);
      }
      this.from = Math.max(this.from, until);
    },
    cut() {
      if (this.bus) { const b = this.bus; b.gain.setTargetAtTime(0, audio().currentTime, 0.02); setTimeout(() => b.disconnect(), 300); }
      this.bus = null; this.from = null;
    },
  };
}
const LayerSynth = follower(1), CoverSynth = follower(0.8);

// The modules' "play these notes" buttons: notes on their own, away from the song.
const Synth = {
  bus: null, timer: 0,
  play(notes) {
    Synth.stop(); T.pause();
    const ns = sounding(notes);
    if (!ns.length) return;
    const a = audio(), bus = Synth.bus = a.createGain(); bus.connect(a.destination);
    const t0 = ns[0].t, start = a.currentTime + 0.08, last = ns.reduce((m, n) => Math.max(m, n.t + n.d), t0);
    let i = 0;
    const pump = () => {
      if (Synth.bus !== bus) return;
      const horizon = a.currentTime - start + t0 + 1.0;
      while (i < ns.length && ns[i].t <= horizon) {
        const n = ns[i++];
        tone(n.p, Math.max(0, start + (n.t - t0) - a.currentTime), Math.min(2.5, Math.max(0.15, n.d + 0.15)), 0.3 + 0.5 * (n.a == null ? 0.7 : n.a), bus);
      }
      Synth.timer = i < ns.length ? setTimeout(pump, 250) : setTimeout(() => Synth.stop(true), Math.max(0, (start + last - t0 + 1.5 - a.currentTime) * 1000));
    };
    pump();
    $('synthStop').hidden = false;
  },
  stop(finished) {
    clearTimeout(Synth.timer);
    if (Synth.bus) {
      const b = Synth.bus; Synth.bus = null;
      if (!finished) { b.gain.setTargetAtTime(0, audio().currentTime, 0.02); setTimeout(() => b.disconnect(), 300); } else b.disconnect();
    }
    $('synthStop').hidden = true;
  },
};
$('synthStop').onclick = () => Synth.stop();

// ======================================================================
//  THE KEYBOARD DRAWER
// ======================================================================
let LOW = 48, HIGH = 84;   // C3..C6; practising a song widens it
const piano = $('piano');
let keyEls = {};
function buildPiano(lo, hi) {
  if (lo === LOW && hi === HIGH && piano.children.length) return;
  LOW = lo; HIGH = hi; keyEls = {}; piano.innerHTML = '';
  const whites = []; for (let m = LOW; m <= HIGH; m++) if (!isBlack(m)) whites.push(m);
  const w = 100 / whites.length;
  let wi = 0;
  for (let m = LOW; m <= HIGH; m++) {
    const el = document.createElement('div');
    el.className = 'key ' + (isBlack(m) ? 'black' : 'white');
    if (isBlack(m)) { el.style.left = (wi * w - w * 0.3) + '%'; el.style.width = (w * 0.6) + '%'; }
    else { el.style.left = (wi * w) + '%'; el.style.width = w + '%'; wi++; }
    el.innerHTML = `<span class="lbl">${isBlack(m) ? '' : fullName(m).replace(/\d/,'') + (pc(m)===0 ? Math.floor(m/12)-1 : '')}</span>`;
    el.addEventListener('pointerdown', e => { e.preventDefault(); press(m); });
    piano.appendChild(el); keyEls[m] = el;
  }
  applyLabels();
}
function applyLabels() {
  const on = $('showLabels').checked;
  piano.querySelectorAll('.lbl').forEach(l => l.style.visibility = on ? 'visible' : 'hidden');
}
$('showLabels').onchange = applyLabels;
buildPiano(48, 84);

function setHighlight(midis, cls='hl') {
  Object.values(keyEls).forEach(el => el.classList.remove('hl', 'hl2', 'lh'));
  midis.forEach(m => keyEls[m] && keyEls[m].classList.add(cls));
}
function flash(m, cls, ms=350) {
  const el = keyEls[m]; if (!el) return;
  el.classList.add(cls); setTimeout(() => el.classList.remove(cls), ms);
}
function press(m, fromMic = false) {
  if (!fromMic) tone(m);
  flash(m, 'down', 150);
  const mode = activeMode(); if (mode && mode.onNote) mode.onNote(m, fromMic);
}
const KEYMAP = { a:0, w:1, s:2, e:3, d:4, f:5, t:6, g:7, y:8, h:9, u:10, j:11, k:12, o:13, l:14 };
let octave = 4; const held = new Set();
window.addEventListener('keyup', e => held.delete(e.key.toLowerCase()));
function pianoKey(k) {
  if (pianoOwnsKeys() && (k === 'z' || k === 'x')) { octave = Math.max(3, Math.min(5, octave + (k === 'x' ? 1 : -1))); $('octLbl').textContent = octave; return; }
  if (k in KEYMAP && !held.has(k)) { held.add(k); press((octave + 1) * 12 + KEYMAP[k]); }
}

let midiAsked = false;
function askForMidi() {   // only once the keyboard is wanted: some browsers ask for permission
  if (midiAsked) return; midiAsked = true;
  const say = t => { $('midiStatus').textContent = 'MIDI: ' + t; };
  if (!navigator.requestMIDIAccess) return say('not supported in this browser (try Chrome)');
  navigator.requestMIDIAccess().then(access => {
    const hook = () => {
      const ins = [...access.inputs.values()];
      say(ins.length ? ins.map(i => i.name).join(', ') : 'no piano connected');
      ins.forEach(i => i.onmidimessage = ev => { const [st, note, vel] = ev.data; if ((st & 0xf0) === 0x90 && vel > 0) press(note); });
    };
    hook(); access.onstatechange = hook;
  }).catch(() => say('permission denied'));
}

const drawerOpen = () => !$('drawer').hidden;
const pianoOwnsKeys = () => drawerOpen() && (App.tab === 'lab' || (App.tab === 'play' && $('practice').open));
function setDrawer(open) {
  $('drawer').hidden = !open;
  document.querySelectorAll('[data-keys]').forEach(b => press2(b, open));
  $('octHint').hidden = !pianoOwnsKeys();
  if (open) askForMidi(); else if (Mic.on) micOff();
}
document.querySelectorAll('[data-keys]').forEach(b => b.onclick = () => setDrawer(!drawerOpen()));

// ======================================================================
//  LAB: path, explore, note quiz, sight reading, scales, chords
// ======================================================================
const stats = JSON.parse(localStorage.getItem('pianoCoach') || '{"best":0,"readOk":0,"readBad":0}');
const save = () => { localStorage.setItem('pianoCoach', JSON.stringify(stats)); renderStats(); };
const renderStats = () => { $('stats').textContent = `So far: best quiz streak ${stats.best}, sight reading ${stats.readOk} right and ${stats.readBad} missed.`; };
renderStats();
const rand = arr => arr[Math.floor(Math.random() * arr.length)];
function fillRoots(sel) { NAMES.forEach((n, i) => sel.add(new Option(n === FLATS[i] ? n : `${n} / ${FLATS[i]}`, i))); }
const MODES = {};
const activeMode = () => App.tab === 'lab' ? MODES[App.lab] : App.tab === 'play' && $('practice').open ? MODES.song : null;

MODES.explore = {
  enter() { setHighlight([]); },
  onNote(m) {
    $('exploreName').textContent = isBlack(m) ? `${NAMES[pc(m)]} / ${FLATS[pc(m)]}  (octave ${Math.floor(m/12)-1})` : fullName(m);
    const tips = {
      0:'C: left of the 2 black keys. C4 is "middle C".', 2:'D: between the 2 black keys.', 4:'E: right of the 2 black keys. E→F is a half step with no black key between.',
      5:'F: left of the 3 black keys.', 7:'G: first gap inside the 3 black keys.', 9:'A: second gap inside the 3 black keys. A4 = 440 Hz tuning note.',
      11:'B: right of the 3 black keys. B→C is the other natural half step.'
    };
    $('exploreInfo').textContent = tips[pc(m)] || 'Black key: named as a sharp (♯, raised from the white key on its left) or flat (♭, lowered from the white key on its right).';
  }
};

MODES.quiz = {
  target: null, streak: 0,
  enter() { setHighlight([]); $('quizBest').textContent = stats.best; this.next(); },
  next() {
    const pool = $('quizSet').value === 'white' ? [0,2,4,5,7,9,11] : [...Array(12).keys()];
    let t; do { t = rand(pool); } while (t === this.target);
    this.target = t;
    $('quizTarget').textContent = isBlack(t) ? `${NAMES[t]} / ${FLATS[t]}` : NAMES[t];
  },
  onNote(m) {
    if (pc(m) === this.target) {
      this.streak++; flash(m, 'ok');
      if (this.streak > stats.best) { stats.best = this.streak; save(); }
      $('quizFeedback').innerHTML = '<span class="good">Correct.</span>';
      this.next();
    } else {
      this.streak = 0; flash(m, 'no');
      $('quizFeedback').innerHTML = `<span class="bad">That was ${nameOf(m)}.</span> Try again.`;
    }
    $('quizStreak').textContent = this.streak; $('quizBest').textContent = stats.best;
  }
};
$('quizSkip').onclick = () => { MODES.quiz.streak = 0; $('quizStreak').textContent = 0; MODES.quiz.next(); };
$('quizSet').onchange = () => MODES.quiz.next();

// sight reading: staff rendering
const LETTER = [0,0,1,1,2,3,3,4,4,5,5,6]; // pc -> diatonic letter index (naturals)
const dia = m => (Math.floor(m/12) - 1) * 7 + LETTER[pc(m)];
const NATURALS = (lo, hi) => { const r = []; for (let m = lo; m <= hi; m++) if (!isBlack(m)) r.push(m); return r; };
const CLEFS = {
  treble: { base: dia(64), range: NATURALS(60, 81), glyph: '𝄞', gy: 118, gs: 72 },  // bottom line E4; C4..A5
  bass:   { base: dia(43), range: NATURALS(48, 64), glyph: '𝄢', gy: 92,  gs: 52 },  // bottom line G2; C3..E4
};
MODES.read = {
  target: null, clef: 'treble', t0: 0, times: [], ok: 0, bad: 0,
  enter() { this.next(); },
  next() {
    const choice = $('readClef').value;
    this.clef = choice === 'both' ? rand(['treble', 'bass']) : choice;
    let t; do { t = rand(CLEFS[this.clef].range); } while (t === this.target);
    this.target = t; this.t0 = performance.now(); this.tries = 0;
    this.draw(); setHighlight($('readHint').checked ? [t] : [], 'hl2');
  },
  draw() {
    const c = CLEFS[this.clef], gap = 14, bottom = 120, svg = $('staff');
    let s = '';
    for (let i = 0; i < 5; i++) s += `<line x1="20" x2="380" y1="${bottom - i*gap}" y2="${bottom - i*gap}" stroke-width="1.3"/>`;
    s += `<text x="28" y="${c.gy}" font-size="${c.gs}" font-family="Bravura, 'Noto Music', 'Apple Symbols', serif">${c.glyph}</text>`;
    const off = dia(this.target) - c.base, y = bottom - off * gap / 2, x = 220;
    for (let l = -2; l >= off; l -= 2) s += `<line x1="${x-16}" x2="${x+16}" y1="${bottom - l*gap/2}" y2="${bottom - l*gap/2}" stroke-width="1.3"/>`;
    for (let l = 10; l <= off; l += 2) s += `<line x1="${x-16}" x2="${x+16}" y1="${bottom - l*gap/2}" y2="${bottom - l*gap/2}" stroke-width="1.3"/>`;
    s += `<ellipse cx="${x}" cy="${y}" rx="8.5" ry="6" transform="rotate(-20 ${x} ${y})" fill="currentColor"/>`;
    const up = off < 4; // stem up if below middle line
    s += up ? `<line x1="${x+7.5}" x2="${x+7.5}" y1="${y-2}" y2="${y-44}" stroke-width="1.5"/>`
            : `<line x1="${x-7.5}" x2="${x-7.5}" y1="${y+2}" y2="${y+44}" stroke-width="1.5"/>`;
    svg.innerHTML = s;
  },
  onNote(m) {
    if (m === this.target) {
      const dt = (performance.now() - this.t0) / 1000;
      this.times.push(dt); this.ok++; stats.readOk++; save(); flash(m, 'ok');
      const avg = this.times.slice(-10).reduce((a, b) => a + b, 0) / Math.min(10, this.times.length);
      $('readTime').textContent = avg.toFixed(1) + 's';
      $('readFeedback').innerHTML = `<span class="good">${fullName(m)} in ${dt.toFixed(1)}s</span>`;
      $('readOk').textContent = this.ok; this.next();
    } else {
      this.bad++; stats.readBad++; save(); flash(m, 'no');
      const hint = pc(m) === pc(this.target) ? 'Right letter, wrong octave!' : `You played ${fullName(m)}.`;
      $('readFeedback').innerHTML = `<span class="bad">${hint}</span>` + (++this.tries >= 2 ? ` It's <b>${fullName(this.target)}</b>.` : '');
      if (this.tries >= 2) setHighlight([this.target], 'hl2');
      $('readBad').textContent = this.bad;
    }
  }
};
$('readSkip').onclick = () => MODES.read.next();
$('readClef').onchange = () => MODES.read.next();
$('readHint').onchange = () => setHighlight($('readHint').checked ? [MODES.read.target] : [], 'hl2');

// scales
fillRoots($('scaleRoot')); Object.keys(SCALES).forEach(k => $('scaleType').add(new Option(k, k)));
MODES.scales = {
  practicing: false, idx: 0,
  notes() { const r = +$('scaleRoot').value, s = SCALES[$('scaleType').value]; return [...s.steps.map(i => 60 + r + i), 72 + r]; },
  enter() { this.render(); },
  render() {
    this.practicing = false;
    const r = +$('scaleRoot').value, type = $('scaleType').value, notes = this.notes(), flats = FLAT_KEYS.has(r) || type.includes('minor') || type === 'Blues';
    setHighlight(notes);
    $('scaleNotes').textContent = notes.map(m => nameOf(m, flats)).join('  ');
    $('scaleFormula').textContent = 'Pattern: ' + SCALES[type].formula;
    $('scaleFinger').innerHTML = type === 'Major'
      ? `Right-hand fingering: <b>${RH_FINGERING[r]}</b> (1 = thumb). Tuck the thumb under smoothly: don't twist the wrist.`
      : 'Fingering tip: keep the thumb on white keys where possible and tuck it under after finger 3 or 4.';
    $('scaleFeedback').textContent = '';
  },
  onNote(m) {
    if (!this.practicing) return;
    const notes = this.notes(), exp = notes[this.idx];
    if (pc(m) === pc(exp)) {
      flash(m, 'ok'); this.idx++;
      if (this.idx === notes.length) { $('scaleFeedback').innerHTML = '<span class="good">Scale complete! Now try it without looking at the highlights.</span>'; this.practicing = false; setHighlight(notes); }
      else { $('scaleFeedback').textContent = `Good. Next: ${nameOf(notes[this.idx])} (${this.idx}/${notes.length - 1})`; setHighlight([notes[this.idx]], 'hl2'); }
    } else {
      flash(m, 'no'); $('scaleFeedback').innerHTML = `<span class="bad">That was ${nameOf(m)}. The next one is ${nameOf(exp)}.</span>`;
    }
  }
};
['scaleRoot', 'scaleType'].forEach(id => $(id).onchange = () => MODES.scales.render());
$('scalePlay').onclick = () => { const n = MODES.scales.notes(); playSeq([...n, ...n.slice(0, -1).reverse()], 0.3); };
$('scalePractice').onclick = () => {
  const s = MODES.scales, n = s.notes(); s.practicing = true; s.idx = 0;
  setHighlight([n[0]], 'hl2'); $('scaleFeedback').textContent = `Play the scale going up, starting on ${nameOf(n[0])}.`;
};

// chords
fillRoots($('chordRoot')); fillRoots($('keyRoot')); Object.keys(CHORDS).forEach(k => $('chordType').add(new Option(k, k)));
const chordMidis = (root, type, base=60) => CHORDS[type].iv.map(i => base + root + i);
MODES.chords = {
  practicing: false, got: new Set(),
  enter() { this.render(); this.renderKey(); },
  render() {
    this.practicing = false;
    const r = +$('chordRoot').value, type = $('chordType').value, m = chordMidis(r, type), flats = FLAT_KEYS.has(r);
    setHighlight(m);
    $('chordName').textContent = `${nameOf(r, flats)}${CHORDS[type].sym}  =  ${m.map(x => nameOf(x, flats)).join(' – ')}`;
    $('chordInfo').textContent = CHORDS[type].why + '.';
    $('chordFeedback').textContent = '';
  },
  renderKey() {
    const r = +$('keyRoot').value, maj = SCALES.Major.steps, flats = FLAT_KEYS.has(r);
    const romans = ['I','ii','iii','IV','V','vi','vii°'], quals = ['Major','Minor','Minor','Major','Major','Minor','Diminished'];
    $('diatonic').innerHTML = romans.map((rn, i) => {
      const root = (r + maj[i]) % 12;
      return `<button class="btn" data-ch="${root}|${quals[i]}" type="button"><b>${rn}</b> ${nameOf(root, flats)}${CHORDS[quals[i]].sym}</button>`;
    }).join('');
    $('diatonic').querySelectorAll('[data-ch]').forEach(b => b.onclick = () => {
      const [root, q] = b.dataset.ch.split('|'); const m = chordMidis(+root, q);
      setHighlight(m); playChord(m);
    });
  },
  onNote(m) {
    if (!this.practicing) return;
    const r = +$('chordRoot').value, type = $('chordType').value, need = new Set(chordMidis(r, type).map(pc));
    if (need.has(pc(m))) {
      flash(m, 'ok'); this.got.add(pc(m));
      if (this.got.size === need.size) { $('chordFeedback').innerHTML = '<span class="good">You found every note! Now press them together.</span>'; this.practicing = false; setHighlight(chordMidis(r, type)); }
      else $('chordFeedback').textContent = `${this.got.size} of ${need.size} notes found…`;
    } else {
      flash(m, 'no'); $('chordFeedback').innerHTML = `<span class="bad">${nameOf(m)} isn't in this chord.</span>`;
    }
  }
};
['chordRoot', 'chordType'].forEach(id => $(id).onchange = () => MODES.chords.render());
$('keyRoot').onchange = () => MODES.chords.renderKey();
$('chordPlay').onclick = () => { const m = chordMidis(+$('chordRoot').value, $('chordType').value); playSeq(m, 0.25); playChord(m, m.length * 0.25 + 0.1); };
$('chordPractice').onclick = () => { MODES.chords.practicing = true; MODES.chords.got = new Set(); setHighlight([]); $('chordFeedback').textContent = 'Find each note of the chord on the keyboard (any octave).'; };
function playProg(degrees) {
  const r = +$('keyRoot').value, maj = SCALES.Major.steps;
  const q = { 0:'Major', 1:'Minor', 2:'Minor', 3:'Major', 4:'Major', 5:'Minor', 6:'Diminished' };
  degrees.forEach((d, i) => {
    const root = (r + maj[d]) % 12, m = chordMidis(root, q[d], root >= 7 ? 48 : 60);
    playChord([...m, (root >= 7 ? 36 : 48) + root], i * 1.1, 1.2);
    setTimeout(() => setHighlight(m), i * 1100);
  });
}
$('progPlay').onclick = () => playProg([0, 4, 5, 3]);
$('prog251').onclick = () => playProg([1, 4, 0]);

// ======================================================================
//  MICROPHONE NOTE DETECTION
//  Onset = sudden jump in loudness. ~110 ms after an onset we take an FFT
//  and score every piano note by the energy at its fundamental + first
//  harmonics. Local maxima above 30% of the strongest score = "heard".
// ======================================================================
const Mic = {
  an: null, stream: null, raf: null, freq: null, time: null, binHz: 0,
  floor: 0.002, env: 0, lastOnset: 0, pendingAt: 0, ignoreUntil: 0,
  calUntil: 0, calSum: 0, calN: 0, last: null,
  async start() {
    const a = audio();
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    this.attach(a.createMediaStreamSource(this.stream));
  },
  attach(src) { // any AudioNode works (used for self-tests too)
    const a = audio();
    this.an = a.createAnalyser(); this.an.fftSize = 8192; this.an.smoothingTimeConstant = 0;
    src.connect(this.an);
    this.freq = new Float32Array(this.an.frequencyBinCount);
    this.time = new Float32Array(this.an.fftSize);
    this.binHz = a.sampleRate / this.an.fftSize;
    this.calUntil = performance.now() + 900; this.calSum = 0; this.calN = 0;
    if (!this.raf) this.loop();
  },
  stop() {
    if (this.stream) this.stream.getTracks().forEach(t => t.stop());
    cancelAnimationFrame(this.raf); this.raf = null; this.an = null; this.stream = null;
    $('micMeter').firstChild.style.width = '0';
  },
  get on() { return !!this.an; },
  loop() {
    this.raf = requestAnimationFrame(() => this.loop());
    if (!this.an) return;
    this.an.getFloatTimeDomainData(this.time);
    let s = 0; const N = 1024;
    for (let i = this.time.length - N; i < this.time.length; i++) s += this.time[i] * this.time[i];
    const rms = Math.sqrt(s / N), now = performance.now();
    $('micMeter').firstChild.style.width = Math.min(100, rms * 600) + '%';
    if (now < this.calUntil) { // learn the room's background noise
      this.calSum += rms; this.calN++; this.floor = Math.max(0.0015, this.calSum / this.calN);
      $('micHeard').textContent = 'calibrating… stay quiet'; return;
    }
    const busy = now < this.ignoreUntil || T.playing();
    const thr = Math.max(this.floor * 3, 0.004);
    if (!busy && rms > thr && rms > this.env * 1.45 && now - this.lastOnset > 130) {
      this.lastOnset = now; this.pendingAt = now + 110;
    }
    this.env = Math.max(rms, this.env * 0.93);
    if (this.pendingAt && now >= this.pendingAt) { this.pendingAt = 0; if (!busy) this.analyze(); }
  },
  analyze() {
    this.an.getFloatFrequencyData(this.freq);
    const F = this.freq, bh = this.binHz;
    const peak = f => {
      const c = f / bh, hw = Math.floor(f * 0.029 / bh); // ± quarter-semitone
      let m = 0;
      for (let b = Math.round(c) - hw; b <= Math.round(c) + hw; b++)
        if (b > 0 && b < F.length) m = Math.max(m, 10 ** (F[b] / 20));
      return m;
    };
    const sc = {}; let max = 0;
    for (let m = 36; m <= 100; m++) {
      const f = 440 * 2 ** ((m - 69) / 12);
      sc[m] = peak(f) + 0.5 * peak(2 * f) + 0.33 * peak(3 * f);
      max = Math.max(max, sc[m]);
    }
    if (!max) return;
    const cands = [];
    for (let m = 36; m <= 100; m++)
      if (sc[m] >= 0.3 * max && sc[m] >= (sc[m-1] || 0) && sc[m] >= (sc[m+1] || 0)) cands.push(m);
    cands.sort((a, b) => sc[b] - sc[a]);
    const h = { sc, max, cands: cands.slice(0, 6) };
    this.last = h;
    $('micHeard').textContent = 'heard: ' + (h.cands.slice(0, 4).map(fullName).join(' ') || '–');
    const mode = activeMode();
    if (mode && mode.onMic) mode.onMic(h);
    else if (h.cands.length) press(h.cands[0], true);
  },
  // does this hearing contain note n?
  has(h, n, lenient) {
    if ((h.sc[n] || 0) >= 0.3 * h.max && h.cands.includes(n)) return true;
    if (lenient) return h.cands.some(c => pc(c) === pc(n));
    return (h.sc[n] || 0) >= 0.45 * h.max;
  }
};
function micOff() { Mic.stop(); press2($('micBtn'), false); $('micHeard').textContent = ''; }
$('micBtn').onclick = async () => {
  if (Mic.on) return micOff();
  try { await Mic.start(); press2($('micBtn'), true); }
  catch (e) { $('micHeard').textContent = `The microphone is blocked (${e.message}).` + (ONLINE ? '' : ' Run serve.py and open http://localhost:8000.'); }
};

// ======================================================================
//  THE SONG THAT IS OPEN
// ======================================================================
const SC = SongCore;
const App = {
  base: null, ov: {}, view: null, name: '', jobId: null, start: 0, quick: false, open: 0,
  tab: 'home', lab: 'path', hear: null, along: false, soloed: null,   // hear = the keys switched on, null = the whole song
  dirty: {}, lesson: null, spectral: null, lastArr: null, library: [], libCache: {}, tlMounted: false,
  mute: new Set(), solo: new Set(), ragas: null,
};
const hasSong = () => !!App.base || App.quick;
const hasV = v => v !== undefined && v !== null && v !== '' && !(Array.isArray(v) && !v.length) &&
  !(typeof v === 'object' && !Array.isArray(v) && !Object.keys(v).length);
const ovKey = () => 'pianoCoachEdits:' + App.name;
function loadOv() { try { return JSON.parse(localStorage.getItem(ovKey()) || '{}') || {}; } catch (e) { return {}; } }
function saveOv() {
  try { if (Object.keys(App.ov).length) localStorage.setItem(ovKey(), JSON.stringify(App.ov)); else localStorage.removeItem(ovKey()); }
  catch (e) { console.warn('overrides not saved', e); }
}

// the song as the user sees it
function computeView() {
  const ov = App.ov, auto = ov.auto || {};
  let base = App.base;
  // server-side edits (pasted lyrics, meter) also changed the saved result: "automatic" is the snapshot
  if (auto.words && !hasV(ov.words)) base = { ...base, words: auto.words, lines: auto.lines || [] };
  let eff = ov;
  const baseLabel = base.meter && typeof base.meter === 'object' ? base.meter.label : null;
  if (!hasV(ov.meter) && auto.meter && baseLabel !== auto.meter.label) eff = { ...ov, meter: auto.meter };
  const r = SC.normalizeResult(SC.applyOverrides(base, eff));
  if (hasV(ov.lines) && hasV(ov.words)) r.lines = ov.lines;
  delete r.overrides;
  r.id = App.jobId || 'current'; r.title = App.name;
  return r;
}

let toastTimer = 0;
function toast(text, act) {
  $('toastText').textContent = text; $('toast').hidden = false;
  $('toastGo').hidden = !act; $('toastGo').onclick = () => { $('toast').hidden = true; act(); };
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $('toast').hidden = true; }, act ? 20000 : 6000);
}
const failed = (where, e) => { console.error(where, e); return `<p class="page">This part could not be shown for this song (${esc(e && e.message || e)}). The other views still work.</p>`; };

// ======================================================================
//  TRANSPORT: one clock for every view. The recording drives it when there is one, SingAlong while singing,
//  and otherwise a plain clock that the synth follows (the demo, or a song whose recording is gone).
// ======================================================================
const media = $('media');
const T = {
  offset: 0,          // song time at the recording's first sample (not 0 when it is the job's trimmed mix.wav)
  hasMedia: false, sing: null, dur: 0, rate: 1, loop: null, loopAt: -1, stopAt: null,
  at: 0, wall: 0, running: false, lastT: -1, lastOn: null,
  stems: {}, gains: null,
  time() {
    if (T.sing) return T.sing.time();
    if (T.hasMedia) return (media.currentTime || 0) + T.offset;
    return T.running ? Math.min(T.dur, T.at + (performance.now() - T.wall) / 1000 * T.rate) : T.at;
  },
  playing: () => T.sing ? T.sing.playing() : T.hasMedia ? !media.paused : T.running,
  move(t) {
    t = Math.max(0, Math.min(T.dur || t, t));
    if (T.sing) T.sing.seek(t);
    else if (T.hasMedia) { try { media.currentTime = Math.max(0, t - T.offset); } catch (e) { /* not loaded yet */ } }
    else { T.at = t; T.wall = performance.now(); }
    LayerSynth.cut(); CoverSynth.cut(); T.syncStems(true);
  },
  seek(t) { T.stopAt = null; if (T.loop && (t < T.loop[0] || t >= T.loop[1])) T.setLoop(-1); T.move(t); },
  play(from, to) {
    Synth.stop(); audio();
    if (Song.timers && Song.timers.length) Song.stopPlay();
    if (from != null) T.seek(from); else if (T.time() >= T.dur - 0.2) T.move(T.loop ? T.loop[0] : 0);
    T.stopAt = to == null ? null : to;
    if (T.sing) return T.sing.play();
    if (T.hasMedia) { media.play().catch(e => { if (e.name !== 'AbortError') console.warn('play', e); }); return; }
    if (!T.running) { T.wall = performance.now(); T.running = true; }
  },
  pause() {
    if (T.sing) return T.sing.stop();
    if (T.hasMedia) return media.pause();
    T.at = T.time(); T.running = false;
  },
  toggle() { if (T.playing()) T.pause(); else T.play(); },
  setRate(r) {
    T.at = T.hasMedia ? T.at : T.time(); T.wall = performance.now(); T.rate = r;
    media.playbackRate = r; media.preservesPitch = true;
    if (T.sing) T.sing.setSpeed(r);
    LayerSynth.cut(); CoverSynth.cut(); T.syncStems(true);
  },
  setLoop(i) {   // a section number, or -1 for the whole song
    const s = App.view && App.view.sections[i];
    T.loop = s ? [s.t, s.t + s.d] : null; T.loopAt = s ? i : -1; T.stopAt = null;
    if (T.sing) T.sing.setLoop(T.loop);
    else if (s && (T.time() < s.t || T.time() >= s.t + s.d)) T.move(s.t);
    renderLoop();
  },

  // ---- separated stems, locked to the recording's clock
  stem(name) {
    if (T.stems[name]) return T.stems[name];
    const url = App.view && (App.view.stems || {})[name];
    if (!url) return null;
    const el = new Audio(); el.preload = 'auto'; el.src = url; el.preservesPitch = true;
    const a = audio(), gain = a.createGain();
    a.createMediaElementSource(el).connect(gain).connect(a.destination);
    return (T.stems[name] = { el, gain });
  },
  syncStems(force) {
    const g = T.sing ? {} : T.gains || {}, on = T.playing(), t = Math.max(0, T.time() - App.start);
    // keep only what sounds: each loaded stem holds one of the browser's 6 connections to the server
    for (const name of Object.keys(T.stems)) if (!(g[name] > 0)) T.freeStem(name);
    for (const [name, level] of Object.entries(g)) {
      if (level <= 0 || (!on && !T.stems[name])) continue;
      const s = T.stem(name); if (!s) continue;
      s.gain.gain.value = level;
      if (force || Math.abs(s.el.currentTime - t) > 0.08) { try { s.el.currentTime = t; } catch (e) { /* loading */ } }
      s.el.playbackRate = T.rate;
      if (on && s.el.paused) s.el.play().catch(() => {});
      if (!on && !s.el.paused) s.el.pause();
    }
  },
  freeStem(name) {   // removing the source also frees its connection
    const s = T.stems[name];
    s.el.pause(); s.el.removeAttribute('src'); s.el.load(); s.gain.disconnect();
    delete T.stems[name];
  },
  dropStems() { Object.keys(T.stems).forEach(T.freeStem); },
  reset() {
    T.pause(); T.sing = null; T.dropStems(); T.gains = null; T.loop = null; T.loopAt = -1; T.stopAt = null;
    media.removeAttribute('src'); media.load();
    Object.assign(T, { hasMedia: false, offset: 0, at: 0, running: false, dur: 0, lastT: -1, lastOn: null });
    LayerSynth.cut(); LayerSynth.notes = []; CoverSynth.cut();
    showVideo(false); $('videoBtn').hidden = true;
  },

  tick() {
    let t = T.time();
    const on = T.playing();
    if (on && T.stopAt != null && t >= T.stopAt) { T.pause(); T.stopAt = null; return; }
    if (on && T.loop && !T.sing && t >= T.loop[1]) { T.move(T.loop[0]); t = T.loop[0]; }
    if (on && !T.sing && !T.hasMedia && t >= T.dur) { T.pause(); T.move(0); return; }
    if (on) T.syncStems(false);
    LayerSynth.tick(t, on && !T.sing, T.rate);
    CoverSynth.tick(t, on && !T.sing && App.tab === 'studio' && $('tlCover').checked, T.rate);
    if (!on && t === T.lastT && on === T.lastOn) return;
    if (on !== T.lastOn) {
      $('play').firstChild.firstChild.setAttribute('href', on ? '#i-pause' : '#i-play');
      $('play').setAttribute('aria-label', on ? 'Pause' : 'Play');
      if (!on) T.syncStems(true);
    }
    T.lastT = t; T.lastOn = on;
    const now = `${clock(t)} / ${clock(T.dur)}`;
    if ($('clock').textContent !== now) $('clock').textContent = now;
    if (document.activeElement !== $('seek') || on) $('seek').value = t;
    $('seek').setAttribute('aria-valuetext', now);
    renderNowPart(t);
    if (App.tab === 'listen' && App.spectral) App.spectral.setPlayhead(t, on);
    if (App.tab === 'studio' && App.tlMounted) Timeline.setPlayhead(t);
    if (on && activeMode() === MODES.song) Song.follow(t);
  },
};
(function frame() { requestAnimationFrame(frame); if (hasSong()) T.tick(); })();
['play', 'pause', 'seeked'].forEach(ev => media.addEventListener(ev, () => { if (ev !== 'play') LayerSynth.cut(); T.syncStems(true); }));
media.addEventListener('ended', () => { if (!T.loop) T.move(0); });
media.addEventListener('loadedmetadata', () => {
  $('videoBtn').hidden = !media.videoWidth;
  media.playbackRate = T.rate;
  setDuration();
});
media.addEventListener('error', () => {
  if (!T.hasMedia || !media.getAttribute('src')) return;
  T.at = T.lastT > 0 ? T.lastT : 0; T.hasMedia = false; T.running = false; App.hear = null; $('videoBtn').hidden = true; showVideo(false);
  applySound(); renderAudition();
  $('mediaNote').textContent = 'This browser cannot play the recording, so you hear the written notes instead.';
});
function setDuration() {
  const was = T.dur, m = T.hasMedia && Number.isFinite(media.duration) ? media.duration + T.offset : 0;
  T.dur = Math.max(m, App.view ? SpectralView._pure.computeDuration(App.view) : 0, ...Song.notes.slice(-1).map(n => n.t + n.d));
  $('seek').max = T.dur; T.lastT = -1;
  if (App.view && Math.abs(was - T.dur) > 0.1) { renderMap(); if (App.tab === 'listen') renderSpectral(); }
}

$('play').onclick = () => T.toggle();
$('back').onclick = () => T.seek(T.time() - 5);
$('fwd').onclick = () => T.seek(T.time() + 5);
$('seek').oninput = () => T.seek(+$('seek').value);
$('speed').onchange = () => { T.setRate(+$('speed').value); $('speed').blur(); };
$('loop').onclick = () => {
  if (T.loop) return T.setLoop(-1);
  const t = T.time(), ss = App.view.sections, i = ss.findIndex(s => t < s.t + s.d);
  T.setLoop(i < 0 ? ss.length - 1 : i);
};
function showVideo(on) { $('videoPop').hidden = !on; press2($('videoBtn'), on); }
$('videoBtn').onclick = () => showVideo($('videoPop').hidden);
$('videoClose').onclick = () => { showVideo(false); $('videoBtn').focus(); };

// ---------- what you hear ----------
// layers worth playing as notes: not the drums, nor the made-up arrangement and chord tracks
const soundLayers = () => Object.keys((App.view || {}).layers || {}).filter(k => !/drum|perc|arrangement|chords/i.test(k) && App.view.layers[k].notes.length);
const stemNames = () => T.hasMedia ? Object.keys((App.view || {}).stems || {}) : [];
const wholeSong = () => new Set(songKeys(stemNames(), soundLayers(), T.hasMedia));
const heard = () => App.hear || wholeSong();
const planFor = (on, along) => hearPlan(on, along, stemNames(), soundLayers(), T.hasMedia);
const chordNotes = () => chordBed(SpectralView._pure.chordListForView(App.view, 'combined'));
function applySound() {
  if (!App.view) return;
  let p;
  if (App.tab === 'studio') p = mixPlan();
  else if (App.tab !== 'listen') p = planFor(wholeSong());
  else if (App.soloed) {
    const n = App.soloed;
    p = stemNames().includes(n) ? { media: 0, gains: { [n]: 1 }, notes: [], flow: false }
      : { media: 0, gains: null, notes: soundLayers().filter(k => LessonUI._pure.stemOf(k, {}) === n).map(k => [k, 1]), flow: false };
  } else p = planFor(heard(), App.along);
  const bed = App.tab === 'listen' && !App.soloed && heard().has('chords')
    ? chordNotes().map(n => ({ ...n, gain: 0.6 })) : [];
  media.muted = p.media === 0; media.volume = p.media === 1 && (bed.length || p.notes.length) ? 0.7 : p.media || 1;
  T.gains = p.gains;
  LayerSynth.cut();
  LayerSynth.notes = sounding(bed.concat(p.notes.flatMap(([k, gain]) => {
    const l = App.view.layers[k], down = k === 'melody' ? 12 * (+l.octave || 0) : 0;
    return l.notes.map(n => ({ ...n, p: n.p - down, gain }));
  })));
  if (App.spectral) App.spectral.setFlow(App.tab === 'listen' && p.flow);
  T.syncStems(true);
}
function hearPart(key, on) {
  App.hear = new Set(heard()); App.soloed = null;
  if (on) App.hear.add(key); else App.hear.delete(key);
  applySound(); markAudition();
}
const STEM_NAMES = { vocals: 'Vocals', bass: 'Bass', drums: 'Drums', guitar: 'Guitar', piano: 'Piano', other: 'Other instruments' };
const quickNow = () => quickPicks(stemNames(), soundLayers(), T.hasMedia, chordNotes().length > 0);
function renderAudition() {
  if (!App.view) { $('audition').innerHTML = ''; return; }
  const stems = stemNames(), order = Object.keys(STEM_NAMES).filter(s => stems.includes(s));
  const row = (label, buttons) => buttons.length ? `<div role="group" aria-label="${label}"><span class="muted">${label}</span>${buttons.join('')}</div>` : '';
  const part = ([key, label]) => `<button class="btn" type="button" data-part="${esc(key)}">${esc(label)}</button>`;
  $('audition').innerHTML = row('Hear', quickNow().map(([label], i) => `<button class="btn" type="button" data-quick="${i}">${label}</button>`)) +
    row('Real sound', (!T.hasMedia ? [] : order.length ? order.map(s => ['stem:' + s, STEM_NAMES[s]]) : [['song', 'Recording']]).map(part)) +
    row('Played by the app', [...(chordNotes().length ? [['chords', 'Chords']] : []), ...(SpectralView._pure.hasFlow(App.view) ? [['flow', 'Flow guide']] : []),
      ...soundLayers().map(k => ['notes:' + k, App.view.layers[k].label || k])].map(part)) +
    `<label id="alongLbl"><input type="checkbox" id="along"> Play the parts that are off quietly underneath</label>`;
  markAudition();
}
function markAudition() {   // in place, so a button keeps the keyboard focus while you switch it on and off
  const on = heard(), quick = quickNow();
  for (const b of $('audition').querySelectorAll('[data-part]')) press2(b, on.has(b.dataset.part));
  for (const b of $('audition').querySelectorAll('[data-quick]')) {
    const keys = (quick[b.dataset.quick] || [])[1];
    press2(b, keys && keys.length === on.size && keys.every(k => on.has(k)));
  }
  $('along').checked = App.along; $('alongLbl').hidden = [...wholeSong()].every(k => on.has(k));
}
$('audition').onclick = e => {
  const part = e.target.closest('[data-part]'), quick = e.target.closest('[data-quick]');
  if (part) hearPart(part.dataset.part, part.getAttribute('aria-pressed') !== 'true');
  if (!quick) return;
  const keys = quickNow()[quick.dataset.quick][1];
  App.hear = new Set(keys); App.soloed = null;
  applySound(); markAudition();
  if (keys.length && !T.playing()) T.play();
};
$('audition').onchange = e => { if (e.target.id === 'along') { App.along = e.target.checked; applySound(); } };

// ---------- the parts of the song ----------
function renderMap() {
  const P = SpectralView._pure, ss = App.view ? App.view.sections : [];
  $('map').hidden = $('loop').hidden = !ss.length;
  $('map').innerHTML = ss.map((s, i) => `<div class="part" style="--part:${P.partColor(s.label)};flex-grow:${Math.max(1, s.d)}"><i></i>
    <button type="button" class="jump" data-i="${i}" title="Play from ${clock(s.t)}">${esc(P.partName(s))}<small>${clock(s.t)}</small></button>
    <button type="button" class="again" data-loop="${i}" aria-label="Loop part ${esc(P.partName(s))} at ${clock(s.t)}" title="Loop this part" aria-pressed="false"><svg><use href="#i-loop"/></svg></button></div>`).join('');
  $('ticks').innerHTML = ss.map(s => `<i style="left:${s.t / T.dur * 100}%;width:calc(${s.d / T.dur * 100}% - 1px);background:${P.partColor(s.label)}"></i>`).join('');
  renderLoop();
}
function renderLoop() {
  press2($('loop'), T.loop);
  const s = T.loop && App.view.sections[T.loopAt];
  $('loopText').textContent = s ? `Looping ${SpectralView._pure.partName(s)}` : 'Loop';
  [...$('map').children].forEach((el, i) => { el.classList.toggle('looping', i === T.loopAt); press2(el.lastElementChild, i === T.loopAt); });
}
function renderNowPart(t) {
  const ss = App.view ? App.view.sections : [];
  [...$('map').children].forEach((el, i) => { el.firstChild.style.width = Math.max(0, Math.min(1, (t - ss[i].t) / ss[i].d)) * 100 + '%'; });
}
$('map').onclick = e => {
  const j = e.target.closest('[data-i]'), l = e.target.closest('[data-loop]');
  if (j) T.play(App.view.sections[+j.dataset.i].t);
  if (l) { const i = +l.dataset.loop; if (T.loopAt === i) T.setLoop(-1); else { T.setLoop(i); T.play(); } }
};

// ---------- open and close ----------
function openSong(res, meta) {
  closeSong();
  App.base = res; App.name = meta.name || 'song'; App.jobId = meta.id || null; App.start = +meta.start || 0;
  App.ov = loadOv();
  try { App.view = computeView(); } catch (e) { console.error(e); App.view = SC.normalizeResult(res); }
  App.dirty = { lesson: true, play: true };
  setDuration(); renderTitle(); renderMap(); renderAudition();
  $('studioHost').hidden = false;
  $('mediaNote').textContent = App.jobId ? '' : 'There is no recording with this song, so you hear its written notes.';
  if (App.jobId) attachMedia();
  if (!$('dropDialog').open || !App.jobId) go('listen'); else { $('dropDialog').close(); go('listen'); }
  loadLibrary(); renderSwitcher();
}
function closeSong() {
  App.open++;
  leaveSing();
  if (App.lesson) { try { App.lesson.destroy(); } catch (e) { console.warn(e); } App.lesson = null; }
  if (App.spectral) { App.spectral.destroy(); App.spectral = null; }
  if (App.tlMounted) { Timeline.unmount(); App.tlMounted = false; }
  Synth.stop(); Song.stopPlay(); T.reset();
  $('tlCover').checked = false; $('songPractice').hidden = true;
  Practice.sec = -1; Song.notes = []; Song.steps = []; Song.sections = []; Song.raw = null; Song.sel = 0;
  Object.assign(App, { base: null, view: null, quick: false, lastArr: null, mute: new Set(), solo: new Set(), hear: null, along: false, soloed: null, jobId: null, start: 0 });
}
// the in-browser engine has notes only: just the step-by-step practice
function showQuick(name, url) {
  closeSong();
  App.quick = true; App.name = name;
  if (url) { media.src = url; T.hasMedia = true; }
  $('studioHost').hidden = true; $('practice').open = true; $('mediaNote').textContent = '';
  renderTitle(); renderMap(); renderSwitcher();
}

async function attachMedia() {
  const mine = App.open;
  if (App.view && App.view.media) {
    const t = T.time();
    T.offset = 0; T.running = false; T.hasMedia = true;
    media.src = App.view.media;
    if (t > 0) T.move(t);
    applySound(); renderAudition();
    return;
  }
  const base = `/jobs/${App.jobId}/`, ext = (/\.[a-z0-9]{2,4}$/i.exec(App.name) || [])[0];
  const names = [...new Set([ext && 'input' + ext.toLowerCase(), 'input.mp4', 'input.webm', 'input.m4a', 'input.mov', 'input.mkv', 'input.mp3', 'input.wav', 'input.bin', 'mix.wav'].filter(Boolean))];
  for (const name of names) {
    try {
      const r = await fetch(base + name, { method: 'HEAD' });
      if (App.open !== mine) return;
      if (!r.ok) continue;
      const t = T.time();
      T.offset = name === 'mix.wav' ? App.start : 0; T.running = false; T.hasMedia = true;
      media.src = base + name;
      if (t > 0) T.move(t);
      applySound(); renderAudition();
      return;
    } catch (e) { /* try the next name */ }
  }
  if (App.open === mine) $('mediaNote').textContent = 'The recording of this song is no longer saved, so you hear its written notes. Drop the file again to hear the real sound.';
}

// other saved songs, for the lesson's Compare cards (saved facts only)
async function loadLibrary() {
  if (!ONLINE) return;
  const mine = App.open;
  try {
    const jobs = songsOf((await (await fetch('/api/jobs')).json()).jobs || []).filter(j => j.id !== App.jobId).slice(0, 15), lib = [];
    for (const j of jobs) {
      if (App.open !== mine) return;
      if (!App.libCache[j.id]) {
        const full = await (await fetch('/api/job?id=' + j.id)).json();
        if (!full.result) continue;
        const r = SC.normalizeResult(full.result); r.id = j.id; r.title = pretty(j.name);
        App.libCache[j.id] = r;
      }
      lib.push(App.libCache[j.id]);
    }
    if (App.open !== mine) return;
    App.library = lib;
    if (Lesson.compare(App.view, lib).length) { App.dirty.lesson = true; if (App.tab === 'listen' && !T.playing()) mountLesson(); }
  } catch (e) { console.warn('library not loaded', e); }
}

function renderTitle() {
  $('playing').hidden = !hasSong(); $('title').textContent = pretty(App.name); $('title').title = App.name;
  document.title = hasSong() ? `${pretty(App.name)} – PlayThat` : 'PlayThat';
  $('chips').innerHTML = App.view ? factChips(App.view).map(c => `<span class="${c.soft ? 'soft' : ''}${c.mine ? ' mine' : ''}" title="${esc(c.title)}">${esc(c.text)}</span>`).join('')
    : App.quick ? '<span>notes only, from the quick engine</span>' : '';
}

// ---------- Listen ----------
function renderSpectral() {
  if (!App.view) return;
  const id = App.jobId, glow = layer => `/api/glow?id=${encodeURIComponent(id)}&layer=${layer}`;
  const hasVocGlow = id && ONLINE && ((App.view.stems || {}).vocals || App.view.glow_voc);
  const opts = { duration: T.dur, glowStart: App.start, chartHost: $('chartHost'),
    glowVocUrl: hasVocGlow ? (App.view.glow_voc || glow('vocals')) : null,
    glowInstUrl: id && ONLINE ? (App.view.glow_rest || glow('rest')) : null,
    onSeek: t => T.play(t),
    onFlow: on => {
      hearPart('flow', on);
      if (on && !T.playing()) T.play();
    } };
  try {
    if (App.spectral) App.spectral.update(App.view, opts); else App.spectral = SpectralView.mount($('spectralHost'), App.view, opts);
    T.lastT = -1;
  } catch (e) { $('spectralHost').innerHTML = failed('spectral view', e); }
}
// clicking a time in the lesson plays from there
const lessonPlayer = {
  currentTime: () => T.time(), seek: t => T.play(t), play: (a, b) => T.play(a, b),
  soloStem(n) { App.soloed = n || null; applySound(); if (n && !T.playing()) T.play(); },
};
function mountLesson() {
  if (App.lesson) { try { App.lesson.destroy(); } catch (e) { console.warn(e); } App.lesson = null; }
  try { App.lesson = LessonUI.mount($('lessonHost'), App.view, { player: lessonPlayer, playNotes: Synth.play, library: App.library || [] }); }
  catch (e) { $('lessonHost').innerHTML = failed('lesson', e); }
  App.dirty.lesson = false;
}
$('lessonTabs').onclick = e => {
  const b = e.target.closest('button'); if (!b) return;
  for (const x of $('lessonTabs').children) press2(x, x === b);
  $('lessonHost').classList.toggle('only-hear', b.dataset.lesson === 'hear'); $('lessonHost').classList.toggle('only-und', b.dataset.lesson !== 'hear');
};

// ---------- Play ----------
function renderPlay() {
  App.dirty.play = false;
  saveOv();   // StudioUI reads the overrides from localStorage
  try { StudioUI.mount($('studioHost'), App.view, { songName: App.name, playNotes: Synth.play, onChange: onStudioChange }); }
  catch (e) { $('studioHost').innerHTML = failed('arrangement', e); }
  try { Song.applyResult(App.view); } catch (e) { console.error('practice', e); }
}
function onStudioChange(a) {
  App.ov = a.overrides || {};   // the studio saved them, keeping every key that is not its own
  App.lastArr = a;
  if (App.tab === 'play' && $('songLayer').value === '__mine' && Song.result) {
    Song.useLayer('__mine');
    if (Practice.sec >= 0) { Practice.sec = Math.min(Practice.sec, Song.sections.length - 1); Practice.idx = 0; if (Practice.sec >= 0) Practice.show(); }
  }
}
$('practice').addEventListener('toggle', () => {
  if (App.tab !== 'play') return;
  setDrawer($('practice').open);
  if ($('practice').open) MODES.song.enter(); else { setHighlight([]); Song.stopPlay(); }
});

// ---------- Sing ----------
function mountSing() {
  const t = T.time(), on = T.playing(), id = App.jobId;
  T.pause(); T.dropStems();   // SingAlong opens its own
  try {
    T.sing = SingAlong.mount($('singHost'), App.view, { bar: false, stemOffset: App.start,
      glow: id && ONLINE && ((App.view.stems || {}).vocals || App.view.glow_voc) ? [App.view.glow_voc || `/api/glow?id=${encodeURIComponent(id)}&layer=vocals`] : [] });
    T.sing.seek(t); T.sing.setSpeed(T.rate); T.sing.setLoop(T.loop);
    if (on) T.sing.play();
  } catch (e) { T.sing = null; $('singHost').innerHTML = failed('sing', e); }
}
function leaveSing() {
  if (!T.sing) return;
  const t = T.sing.time(), on = T.sing.playing();
  T.sing.stop(); T.sing.destroy(); T.sing = null; $('singHost').replaceChildren();
  T.move(t);
  if (on) T.play();
}

// ---------- arrangements ----------
// the user's arrangement for their chosen instrument (what StudioUI shows)
function myArrangement() {
  if (App.lastArr) return App.lastArr;
  if (!App.view) return null;
  try { const P = StudioUI._pure; return P.build(App.view, P.overridesToState(App.ov)).arr; }
  catch (e) { console.warn('arrangement failed', e); return null; }
}
// the keyboard cover in the song's own key (timeline "Piano cover" row, DAW export)
function coverInSongKey() {
  try {
    const P = StudioUI._pure, st = P.overridesToState(App.ov);
    st.target = 'keyboard'; st.fit = { shift: 0 };
    const b = P.build(App.view, st);
    return { notes: b.arr.notes || [], sectionStyles: b.sectionStyles || {}, level: b.arr.level,
      style: (App.ov.cover && App.ov.cover.style) || b.arr.style || App.view.style || 'western' };
  } catch (e) {
    console.warn('cover failed', e);
    try { return Arrange.cover(App.view, { ...(App.ov.cover || {}) }); } catch (e2) { return { notes: [], sectionStyles: {} }; }
  }
}
function coverSources() {
  const c = App.ov.cover || {}, layers = Object.keys(App.view.layers || {}).filter(k => k !== 'melody');
  if (Array.isArray(c.sources)) return c.sources.slice();
  return ['bass', ...layers.filter(k => /guitar|drum|perc|string|violin/i.test(k))].filter((k, i, a) => layers.includes(k) && a.indexOf(k) === i);
}
function setCover(key, value) {
  const c = { ...(App.ov.cover || {}) };
  if (hasV(value)) c[key] = value; else delete c[key];
  if (Object.keys(c).length) App.ov.cover = c; else delete App.ov.cover;
}

// ---------- Studio: timeline, song facts, export ----------
// what mute and solo leave sounding: the stems when the song was separated, otherwise the written notes
function mixPlan() {
  const whole = planFor(wholeSong()), audible = k => App.solo.size ? App.solo.has(k) : !App.mute.has(k);
  if (!App.mute.size && !App.solo.size) return whole;
  const stems = stemNames(), layers = Object.keys(App.view.layers || {});
  if (!stems.length) return { media: 0, gains: null, notes: soundLayers().filter(audible).map(k => [k, 1]), flow: false };
  return { media: 0, notes: [], flow: false, gains: Object.fromEntries(stems.map(s => {
    const ls = layers.filter(k => LessonUI._pure.stemOf(k, App.view.stems) === s);
    return [s, (App.solo.size ? ls.some(audible) : !ls.length || ls.some(audible)) ? 1 : 0];
  })) };
}
const flip = (set, k) => { if (!set.delete(k)) set.add(k); applySound(); };
const tlHandlers = {
  onSeek: t => T.seek(t),
  onToggleMute: l => flip(App.mute, l),
  onToggleSolo: l => flip(App.solo, l),
  onToggleSource(l) {
    const s = new Set(coverSources()); if (!s.delete(l)) s.add(l);
    setCover('sources', [...s]); songEdited(false);
  },
  onSelectBars() {},
  onChordEdit(i, name) { App.ov.chords = { ...(App.ov.chords || {}), [i]: name }; songEdited(); },
  onSectionStyle(label, style) { setCover('sectionStyles', { ...((App.ov.cover || {}).sectionStyles || {}), [label]: style }); songEdited(false); },
};
// after any edit: save, work out the view again (songLevel) and redraw what depends on it
function songEdited(songLevel = true) {
  saveOv();
  if (songLevel) {
    try { App.view = computeView(); } catch (e) { console.error(e); }
    renderTitle(); renderMap(); App.dirty.lesson = true;
  }
  App.dirty.play = true; App.lastArr = null;
  if (App.tab === 'studio') renderStudio();
}
function renderStudio() {
  const cover = coverInSongKey();
  CoverSynth.notes = sounding(cover.notes);
  try {
    if (!App.tlMounted) { Timeline.mount($('tlCanvas'), App.view, cover, tlHandlers); App.tlMounted = true; Timeline.setView($('tlView').value); }
    else Timeline.update(App.view, cover);
    Timeline.setLayerState({ muted: [...App.mute], solo: [...App.solo], sources: coverSources() });
    Timeline.setPlayhead(T.time());
  } catch (e) { console.error('timeline', e); toast('The timeline could not be drawn for this song.'); }
  try { renderFacts(); } catch (e) { $('factsHost').innerHTML = failed('facts', e); }
  try { renderDaw(); } catch (e) { $('dawHost').innerHTML = failed('export', e); }
}
$('tlView').onchange = () => { if (App.tlMounted) Timeline.setView($('tlView').value); $('tlView').blur(); };
$('tlCover').onchange = () => { audio(); CoverSynth.cut(); if ($('tlCover').checked && !T.playing()) T.play(); };

const STYLES = ['western', 'metal', 'hiphop', 'jazzpop', 'synthpop', 'folk', 'indian-film', 'indian-classical'];
const METERS = ['2/4', '3/4', '4/4', '5/4', '6/8', '7/8', '9/8', '12/8'];
const TALAS = [['Adi', 8], ['Rupaka', 3], ['Misra Chapu', 7], ['Khanda Chapu', 5]];
const isIndian = r => /^indian/.test(r.style || '') || hasV(r.raga_suggestions) || hasV(r.tala_candidates) || r.tonic_hz > 0;

function factsMsg(t) { const m = $('factsMsg'); if (m) m.innerHTML = t; }
function renderFacts() {
  const v = App.view, ov = App.ov, base = SC.normalizeResult(App.base), auto = ov.auto || {};
  const set = k => hasV(ov[k]);
  const reset = k => set(k) ? `<button class="link" type="button" data-reset="${k}">Reset to automatic</button>` : '';
  const opt = (val, text, cur) => `<option value="${esc(val)}"${String(cur) === String(val) ? ' selected' : ''}>${esc(text)}</option>`;
  const rows = [];
  // style
  rows.push(`<tr><th>Style</th><td><select data-ov="style">${opt('', `automatic (${base.style || 'western'})`, ov.style || '')}${STYLES.map(x => opt(x, x, ov.style || '')).join('')}</select> ${reset('style')}
    <div class="why">Picks the cover's texture and the lesson's vocabulary.</div></td></tr>`);
  // meter
  const autoMeter = (auto.meter || base.meter).label;
  const curMeter = set('meter') ? ov.meter.label : '';
  rows.push(`<tr><th>Meter</th><td><select data-ov="meter">${opt('', `automatic (${autoMeter})`, curMeter)}${METERS.map(x => opt(x, x, curMeter)).join('')}${curMeter && !METERS.includes(curMeter) ? opt(curMeter, curMeter, curMeter) : ''}</select>
    <input type="text" id="meterOther" placeholder="other, e.g. 11/8" style="width:9em"> ${reset('meter')}
    <div class="why">Beats in a bar. Changing it moves the bar lines, not the beats.</div></td></tr>`);
  // key
  const kp = /^([A-G][#b]?)\s+(major|minor)/i.exec(ov.key || '') || [], mode = (kp[2] || (/minor/.test(base.key) ? 'minor' : 'major')).toLowerCase();
  const names = ['C', 'C#', 'Db', 'D', 'Eb', 'E', 'F', 'F#', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B'];
  rows.push(`<tr><th>Key</th><td><select id="keyTonic">${opt('', `automatic (${nice(base.key)}${base.key_confidence != null ? ', ' + Math.round(base.key_confidence * 100) + '% sure' : ''})`, kp[1] || '')}${names.map(n => opt(n, n, kp[1] || '')).join('')}</select>
    <select id="keyMode">${opt('major', 'major', mode)}${opt('minor', 'minor', mode)}</select> ${reset('key')}
    <div class="why">The home note. Chord numbers (I, IV, V) and the scale-degree colours follow it.</div></td></tr>`);
  if (isIndian(v)) {
    // Sa
    const saMidi = hz => Math.round(69 + 12 * Math.log2(hz / 440));
    const autoSa = base.tonic_hz > 0 ? `${fullName(saMidi(base.tonic_hz))}, ${Math.round(base.tonic_hz)} Hz` : 'not found';
    const curSa = set('tonic_hz') ? saMidi(ov.tonic_hz) : '';
    const saOpts = []; for (let m = 45; m <= 60; m++) saOpts.push(opt(m, fullName(m), curSa));
    rows.push(`<tr><th>Sa (tonic)</th><td><select data-ov="tonic_hz">${opt('', `automatic (${autoSa})`, curSa)}${saOpts.join('')}</select> ${reset('tonic_hz')}
      <div class="why">The drone note the melody comes home to. A bansuri in C has Sa = C.</div></td></tr>`);
    // raga
    const sugg = [...(base.raga_suggestions || [])].sort((a, b) => b.score - a.score);
    const others = (App.ragas || []).map(r => r.name).filter(n => !sugg.some(s => s.name === n));
    rows.push(`<tr><th>Raga</th><td><select data-ov="raga">${opt('', sugg.length ? `automatic (probably ${sugg[0].name})` : 'automatic (not sure)', ov.raga || '')}
      ${sugg.length ? `<optgroup label="Suggested">${sugg.map(s => opt(s.name, `${s.name} (${Math.round(s.score * 100)}%)`, ov.raga || '')).join('')}</optgroup>` : ''}
      ${others.length ? `<optgroup label="Other ragas">${others.map(n => opt(n, n, ov.raga || '')).join('')}</optgroup>` : ''}</select> ${reset('raga')}</td></tr>`);
    // tala
    const tc = [...(base.tala_candidates || [])].sort((a, b) => b.score - a.score);
    rows.push(`<tr><th>Tala</th><td><select data-ov="tala">${opt('', tc.length ? `automatic (${tc[0].name}?)` : 'automatic', ov.tala || '')}${TALAS.map(([n, b]) => opt(n, `${n} (${b} beats)`, ov.tala || '')).join('')}</select> ${reset('tala')}</td></tr>`);
  }
  // sections
  const secs = set('sections') ? ov.sections : (base.sections || []);
  if (secs.length) {
    const vocal = ov.vocal || {};
    const VOC = ['sung', 'rap', 'scream', 'none'];
    rows.push(`<tr><th>Sections</th><td><table>${secs.map((x, i) => `<tr><td class="muted" style="width:5em">${clock(x.t)}</td>
      <td><input type="text" data-sec="${i}" value="${esc(x.label)}" style="width:6em" aria-label="Label of the section at ${clock(x.t)}"></td>
      <td><select data-voc="${i}" aria-label="Voice in this section">${opt('', `voice: automatic (${(base.sections[i] || x).vocal || '?'})`, vocal[i] || '')}${VOC.map(t => opt(t, t, vocal[i] || '')).join('')}</select></td></tr>`).join('')}</table>
      ${reset('sections')} ${set('vocal') ? '<button class="link" type="button" data-reset="vocal">Reset voice types</button>' : ''}
      <div class="why">Same letter = the same music coming back (A … B … A).</div></td></tr>`);
  }
  // chords
  const nChords = Object.keys(ov.chords || {}).length;
  rows.push(`<tr><th>Chords</th><td>${nChords ? `${nChords} bar${nChords > 1 ? 's' : ''} changed by you. ` : ''}<span class="muted">Change a chord by clicking the chords strip in the timeline above.</span> ${reset('chords')}</td></tr>`);
  // cover edits made in the timeline
  const cv = ov.cover || {};
  if (hasV(cv.sources) || hasV(cv.sectionStyles)) rows.push(`<tr><th>Cover parts</th><td>${hasV(cv.sectionStyles) ? 'Section textures: ' + esc(Object.entries(cv.sectionStyles).map(([k, x]) => k + ' = ' + x).join(', ')) + '. ' : ''}${hasV(cv.sources) ? 'Parts used: ' + esc(cv.sources.join(', ')) + '.' : ''}
    <button class="link" type="button" data-reset="coverparts">Reset to automatic</button></td></tr>`);
  // lyrics
  const canAlign = App.jobId && (v.stems || {}).vocals;
  rows.push(`<tr><th>Lyrics</th><td>${v.words.length ? `${v.words.length} words${set('words') ? ' (pasted by you)' : ' (heard automatically)'}.` : 'No words found.'} ${set('words') ? '<button class="link" type="button" data-reset="words">Reset to automatic</button>' : ''}
    ${canAlign ? `<details><summary>Paste the lyrics</summary>
      <p class="why">One line per sung line. Any language; romanised text aligns best. They are lined up with the singing (this takes a minute).</p>
      <textarea id="lyricsText" placeholder="Paste the words here"></textarea>
      <div class="row"><label>Language (optional) <input type="text" id="lyricsLang" placeholder="e.g. te, hi, en" style="width:7em"></label>
      <button class="btn primary" type="button" id="lyricsGo">Line them up with the singing</button></div></details>`
      : '<div class="why">Pasting lyrics needs a saved high-quality song with a separated voice.</div>'}</td></tr>`);
  const any = Object.keys(ov).some(k => k !== 'auto' && !['instrument', 'notation'].includes(k));
  $('factsHost').innerHTML = `<h2>Song facts</h2><p class="muted">Everything the app worked out by itself. Change anything that sounds wrong.</p>
    <table class="facts">${rows.join('')}</table>
    <div class="row">${any ? '<button class="btn" type="button" data-reset="all">Reset all song facts to automatic</button>' : ''}<span id="factsMsg" class="muted"></span></div>`;
  if (isIndian(v) && !App.ragas) fetch('ragas.json').then(r => r.json()).then(r => { App.ragas = r; if (App.tab === 'studio') renderFacts(); }).catch(() => { App.ragas = []; });
}
$('factsHost').addEventListener('change', e => {
  const t = e.target, ov = App.ov;
  if (t.dataset.ov === 'meter') { if (t.value) setMeter(t.value); else resetMeter(); return; }
  if (t.id === 'meterOther') { if (!t.value.trim()) return; if (!parseMeterLabel(t.value)) return factsMsg('<span class="bad">Write a meter like 7/8 or 5/4.</span>'); setMeter(t.value); return; }
  if (t.dataset.ov === 'tonic_hz') { if (t.value) ov.tonic_hz = +(440 * 2 ** ((+t.value - 69) / 12)).toFixed(2); else delete ov.tonic_hz; return songEdited(); }
  if (t.dataset.ov) { if (t.value) ov[t.dataset.ov] = t.value; else delete ov[t.dataset.ov]; return songEdited(); }
  if (t.id === 'keyTonic' || t.id === 'keyMode') {
    const tonic = $('keyTonic').value;
    if (tonic) ov.key = `${tonic} ${$('keyMode').value}`; else delete ov.key;
    return songEdited();
  }
  if (t.dataset.sec != null) {
    const secs = SC.normalizeResult(App.base).sections.map(x => ({ ...x }));
    const cur = hasV(ov.sections) ? ov.sections.map(x => ({ ...x })) : secs;
    const i = +t.dataset.sec; if (!cur[i]) return;
    cur[i].label = t.value.trim() || cur[i].label;
    if (cur.every((x, j) => secs[j] && x.label === secs[j].label && x.t === secs[j].t)) delete ov.sections; else ov.sections = cur;
    return songEdited();
  }
  if (t.dataset.voc != null) {
    const vocal = { ...(ov.vocal || {}) };
    if (t.value) vocal[t.dataset.voc] = t.value; else delete vocal[t.dataset.voc];
    if (Object.keys(vocal).length) ov.vocal = vocal; else delete ov.vocal;
    return songEdited();
  }
});
$('factsHost').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  const ov = App.ov, k = b.dataset.reset;
  if (b.id === 'lyricsGo') return pasteLyrics();
  if (!k) return;
  if (k === 'meter') return resetMeter();
  if (k === 'words') { delete ov.words; delete ov.lines; return songEdited(); }
  if (k === 'coverparts') { setCover('sources', null); setCover('sectionStyles', null); return songEdited(false); }
  if (k === 'all') {
    const hadMeter = hasV(ov.meter);
    for (const key of Object.keys(ov)) if (!['auto', 'instrument', 'notation'].includes(key)) delete ov[key];
    if (hadMeter) return resetMeter();
    return songEdited();
  }
  delete ov[k]; songEdited();
});

// meter: kept in the overrides (instant) and sent to the server, which re-strikes the saved
// result's chords and sections on the new bars (POST /api/meter)
function snapshotAuto(what) {
  const ov = App.ov, auto = ov.auto || (ov.auto = {});
  if (what === 'meter' && !auto.meter) auto.meter = SC.normalizeResult(App.base).meter;
  if (what === 'words' && !auto.words) { auto.words = App.base.words || []; auto.lines = App.base.lines || []; }
}
async function postMeter(label) {
  if (!App.jobId || !ONLINE) return;
  const id = App.jobId;
  try {
    const r = await fetch(`/api/meter?id=${encodeURIComponent(id)}&label=${encodeURIComponent(label)}`, { method: 'POST' });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    if (App.jobId !== id) return;
    App.base = j; songEdited();
    factsMsg(`Meter saved as ${esc(label)}.`);
  } catch (e) { factsMsg(`<span class="bad">The server could not save the meter (${esc(e.message)}); it still applies here.</span>`); }
}
function setMeter(label) {
  const m = parseMeterLabel(label); if (!m) return;
  snapshotAuto('meter');
  App.ov.meter = m; songEdited();
  postMeter(m.label);
}
function resetMeter() {
  const auto = (App.ov.auto || {}).meter;
  delete App.ov.meter; songEdited();
  if (auto) postMeter(auto.label);
}
async function pasteLyrics() {
  const text = ($('lyricsText').value || '').trim();
  if (!text) return factsMsg('<span class="bad">Paste the words first.</span>');
  const id = App.jobId, lang = ($('lyricsLang').value || '').trim();
  const btn = $('lyricsGo'); btn.disabled = true;
  factsMsg('Lining the words up with the singing. This takes about a minute.');
  try {
    const r = await fetch(`/api/lyrics?id=${encodeURIComponent(id)}${lang ? '&lang=' + encodeURIComponent(lang) : ''}`, { method: 'POST', body: text, headers: { 'Content-Type': 'text/plain; charset=utf-8' } });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    if (App.jobId !== id) return;
    snapshotAuto('words');
    App.ov.words = j.words || []; App.ov.lines = j.lines || [];
    App.base = j; songEdited();
    factsMsg(`${App.ov.words.length} words lined up. See them in Sing and in the timeline.`);
  } catch (e) { factsMsg(`<span class="bad">${esc(e.message)}</span>`); btn.disabled = false; }
}

// ---------- Open in a DAW: layers + the cover as multitrack MIDI, zipped with the stems ----------
const GM = [[/vocal|voice|melody|sing/i, 53], [/bass/i, 33], [/acoustic|guitar/i, 25], [/violin|fiddle/i, 40], [/cello/i, 42],
  [/string/i, 48], [/flute|bansuri/i, 73], [/sax/i, 65], [/trumpet|brass|horn/i, 56], [/organ/i, 19], [/synth|pad/i, 89], [/harmonica/i, 22]];
const gmOf = (...names) => { for (const n of names) for (const [re, p] of GM) if (re.test(n || '')) return p; return 0; };
const TARGET_GM = { keyboard: 0, guitar: 25, bansuri: 73, harmonica: 22, voice: 53 };
function renderDaw() {
  const v = App.view, layers = Object.entries(v.layers || {}).filter(([, l]) => (l.notes || []).length);
  const mine = myArrangement(), target = (App.ov.instrument || {}).target || 'keyboard';
  const shift = mine && mine.fit ? mine.fit.shift || 0 : 0;
  const box = (id, label, on, note) => `<label><input type="checkbox" data-track="${esc(id)}"${on ? ' checked' : ''}> ${esc(label)}${note ? ` <span class="muted">${esc(note)}</span>` : ''}</label>`;
  $('dawHost').innerHTML = `<h2>Open in a DAW</h2>
    <p class="muted">Download a zip with a multitrack MIDI file (one track per part) plus the separated audio, ready for GarageBand, Logic, Ableton, Reaper or any DAW. Bar 1 lines up with the audio files.</p>
    <div class="tracks">${layers.map(([k, l]) => box(k, l.label || k, !['arrangement', 'chords'].includes(k), `${l.notes.length} notes`)).join('')}
    ${box('__cover', 'Piano cover (right and left hand)', true, 'as in the timeline')}
    ${mine && (target !== 'keyboard' || shift) ? box('__mine', `My version for ${target}`, false, shift ? `moved ${shift > 0 ? '+' : ''}${shift} semitones, so it is in a different key from the other tracks` : '') : ''}</div>
    <div class="row"><button class="btn primary" type="button" id="dawGo">Download for a DAW</button><span id="dawMsg" class="muted"></span></div>`;
  $('dawGo').onclick = exportDaw;
}
async function exportDaw() {
  const v = App.view, on = new Set([...document.querySelectorAll('#dawHost [data-track]:checked')].map(x => x.dataset.track));
  const clean = ns => (ns || []).filter(n => Number.isFinite(n.p) && n.type !== 'pedal');
  const tracks = [];
  for (const [k, l] of Object.entries(v.layers || {})) {
    if (!on.has(k)) continue;
    const drums = /drum|perc/i.test(k) || /drum|perc/i.test(l.instrument || '');
    tracks.push({ name: l.label || k, notes: clean(l.notes), program: gmOf(l.instrument, k, l.label), drums });
  }
  if (on.has('__cover')) {
    const c = clean(coverInSongKey().notes);
    tracks.push({ name: 'Piano cover (right hand)', notes: c.filter(n => n.h !== 'l'), program: 0 });
    tracks.push({ name: 'Piano cover (left hand)', notes: c.filter(n => n.h === 'l'), program: 0 });
  }
  if (on.has('__mine')) {
    const a = myArrangement(), target = (App.ov.instrument || {}).target || 'keyboard';
    if (a) tracks.push({ name: 'My version (' + target + ')', notes: clean(a.notes), program: TARGET_GM[target] || 0 });
  }
  if (!tracks.length) return ($('dawMsg').textContent = 'Tick at least one part.');
  const bytes = SC.toMultitrackMidi(tracks, v.tempo, v.meter, { t0: App.start });
  const fname = (App.name || 'song').replace(/\.[a-z0-9]{2,4}$/i, '').replace(/[\\/:*?"<>|]+/g, '').trim().replace(/\s+/g, '-') || 'song';
  const save = (blob, name) => {
    const url = URL.createObjectURL(blob), a = document.createElement('a');
    a.href = url; a.download = name; document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  };
  if (!App.jobId || !ONLINE) {
    save(new Blob([bytes], { type: 'audio/midi' }), fname + '.mid');
    $('dawMsg').textContent = 'Saved the MIDI file (the separated audio needs a saved high-quality song).';
    return;
  }
  $('dawMsg').textContent = 'Packing the stems.'; $('dawGo').disabled = true;
  try {
    const r = await fetch('/api/export?id=' + encodeURIComponent(App.jobId), { method: 'POST', body: bytes, headers: { 'Content-Type': 'audio/midi' } });
    if (!r.ok) throw new Error(((await r.json().catch(() => ({}))).error) || r.statusText);
    save(await r.blob(), fname + '-daw.zip');
    $('dawMsg').textContent = `Downloaded ${tracks.length} MIDI tracks + stems + README.`;
  } catch (e) { $('dawMsg').innerHTML = `<span class="bad">${esc(e.message)}</span>`; }
  finally { $('dawGo').disabled = false; }
}

// ======================================================================
//  A NEW SONG: drop, fetch, transcribe
// ======================================================================
const BP_MODEL = 'https://cdn.jsdelivr.net/npm/@spotify/basic-pitch@1.0.1/model/model.json';
let bpLib = null;
async function loadBasicPitch() {
  if (bpLib) return bpLib;
  for (const url of ['https://esm.sh/@spotify/basic-pitch@1.0.1', 'https://cdn.jsdelivr.net/npm/@spotify/basic-pitch@1.0.1/+esm']) {
    try { bpLib = await import(url); return bpLib; } catch (e) { console.warn('Basic Pitch load failed from', url, e); }
  }
  throw new Error('the quick engine could not be downloaded, so check that you are online');
}
const Drop = {
  blob: null, name: '', url: null,
  say(html) { $('songStatus').innerHTML = html; },
  load(blob, name) {
    if (Drop.url) URL.revokeObjectURL(Drop.url);
    Drop.blob = blob; Drop.name = name; Drop.url = URL.createObjectURL(blob);
    $('preview').src = Drop.url;
    $('readyName').textContent = name; $('ready').hidden = false; $('trFrom').value = 0; $('trTo').value = '';
    Drop.say('');
    if (App.tab !== 'home') openDrop();
    $('trGo').focus();
  },
  busy(on) { $('trGo').disabled = on; $('trProg').hidden = !on; $('trProg').value = 0; },
  clear() { Drop.blob = null; $('ready').hidden = true; $('songFile').value = ''; $('ytUrl').value = ''; $('preview').removeAttribute('src'); $('preview').load(); },

  // high quality: upload to serve.py, which runs the pipeline. The Jobs list follows it from there.
  async full() {
    const mode = $('trMode').value, from = Math.max(0, +$('trFrom').value || 0), to = +$('trTo').value || '';
    if (Jobs.list.some(j => !j.done && j.name === Drop.name && j.mode === mode && j.range[0] === from && (j.range[1] || '') === to))
      return Drop.say('This song is already being worked on.');
    Drop.busy(true); Drop.say('Sending the song to the engine on this computer.');
    try {
      const qs = new URLSearchParams({ mode, start: from, end: to, isolate: $('trIsolate').checked ? 1 : 0, lyrics: $('trLyrics').checked ? 1 : 0, name: Drop.name });
      const r = await fetch('/api/transcribe?' + qs, { method: 'POST', body: Drop.blob });
      const j = await r.json(); if (!r.ok) throw new Error(j.error || r.statusText);
      Drop.clear(); Drop.say('Finding the five layers. You can close this and keep playing; the song opens here when it is ready.');
      Jobs.refresh();
    } catch (e) { console.error(e); Drop.say(`<span class="bad">The song could not be sent (${esc(e.message)}).</span> Check that serve.py is running, then try again.`); }
    finally { Drop.busy(false); }
  },

  // quick: Basic Pitch in the browser, notes only, no server needed
  async quick() {
    Drop.busy(true);
    const { blob, name } = Drop;
    try {
      Drop.say('Reading the sound.');
      const decoded = await audio().decodeAudioData(await blob.arrayBuffer());
      const from = Math.max(0, +$('trFrom').value || 0), to = Math.min(decoded.duration, +$('trTo').value || decoded.duration);
      if (to - from < 1) throw new Error('the clip is shorter than a second');
      const off = new OfflineAudioContext(1, Math.ceil((to - from) * 22050), 22050);   // the model expects 22.05 kHz mono
      const src = off.createBufferSource(); src.buffer = decoded; src.connect(off.destination);
      src.start(0, from, to - from);
      const pcm = await off.startRendering();
      Drop.say('Getting the quick engine ready. The first time takes longer.');
      const bp = await loadBasicPitch(), model = new bp.BasicPitch(BP_MODEL), frames = [], onsets = [], contours = [];
      Drop.say(`Writing down every note in ${(to - from).toFixed(0)} seconds of music.`);
      await model.evaluateModel(pcm, (f, o, c) => { frames.push(...f); onsets.push(...o); contours.push(...c); }, p => { $('trProg').value = p; });
      showQuick(name, URL.createObjectURL(blob));
      Song.result = null; Song.chords = []; Song.raw = { frames, onsets, contours }; Song.offset = from;
      Song.quickControls(); Song.renote();
      try { localStorage.setItem('pianoCoachSong', JSON.stringify({ name, notes: Song.notes })); } catch (e) { console.warn('song not remembered', e); }
      Drop.clear(); Drop.say(''); $('dropDialog').close(); go('play');
    } catch (e) { console.error(e); Drop.say(`<span class="bad">That did not work: ${esc(e.message)}.</span> If the file could not be read, try an mp4, m4a, mp3 or wav.`); }
    finally { Drop.busy(false); }
  },
};
function openDrop() {
  if (App.tab === 'home') { $('dropForm').scrollIntoView({ block: 'center' }); $('songFile').focus(); return; }
  if ($('dropDialog').open) return;
  $('dropSlot').append($('dropForm')); $('dropDialog').showModal();
}
$('dropDialog').addEventListener('close', () => { $('dropHome').append($('dropForm')); $('preview').pause(); });
$('dropClose').onclick = () => $('dropDialog').close();
$('dropBtn').onclick = $('jobChip').onclick = openDrop;
$('songFile').onchange = e => { const f = e.target.files[0]; if (f) Drop.load(f, f.name); };
$('dropForm').onsubmit = e => {
  e.preventDefault();
  if (Drop.blob) return $('trEngine').value === 'hq' ? Drop.full() : Drop.quick();
  if ($('ytUrl').value.trim()) $('ytFetch').click();   // Enter in the link field
};
// a file can be dropped anywhere on the page
const withFiles = e => e.dataTransfer && [...e.dataTransfer.types].includes('Files');
window.addEventListener('dragover', e => { if (withFiles(e)) { e.preventDefault(); document.body.classList.add('dragging'); openDrop(); } });
window.addEventListener('dragleave', e => { if (!e.relatedTarget) document.body.classList.remove('dragging'); });
window.addEventListener('drop', e => {
  if (!withFiles(e)) return;
  e.preventDefault(); document.body.classList.remove('dragging');
  const f = e.dataTransfer.files[0]; if (f) Drop.load(f, f.name);
});
$('ytFetch').onclick = async () => {
  const url = $('ytUrl').value.trim(); if (!url) return $('ytUrl').focus();
  if (!ONLINE) return Drop.say('YouTube links need the helper server. Run <code>python3 serve.py</code> in this folder, then open http://localhost:8000.');
  Drop.say('Getting the video. This can take a minute.'); $('ytFetch').disabled = true;
  try {
    const r = await fetch('/api/fetch?url=' + encodeURIComponent(url)), j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    Drop.load(await (await fetch(j.file)).blob(), j.title || 'YouTube video');
  } catch (e) { Drop.say(`<span class="bad">The video could not be fetched (${esc(e.message)}).</span> Check the link, or download the video and drop the file here.`); }
  finally { $('ytFetch').disabled = false; }
};
$('trMode').onchange = () => { $('trIsolateLbl').hidden = $('trMode').value !== 'guitar'; };
$('markFrom').onclick = () => { $('trFrom').value = $('preview').currentTime.toFixed(1); };
$('markTo').onclick = () => { $('trTo').value = $('preview').currentTime.toFixed(1); };
let demo = null;
const demoSong = () => demo || (demo = fetch('tests/fixtures/song_aba.json').then(r => { if (!r.ok) throw new Error(r.statusText); return r.json(); }));
async function openDemo() {
  try { const res = await demoSong(); if ($('dropDialog').open) $('dropDialog').close(); openSong(res, { name: 'Demo song' }); }
  catch (e) { demo = null; toast('The demo song needs the helper server. Run serve.py and open http://localhost:8000.'); }
}
$('demoBtn').onclick = openDemo;

// ---------- work in progress on this computer, and the library ----------
const songsOf = jobs => jobs.filter(j => j.state === 'done' && j.mode !== 'listen');   // "listen" jobs are ear.html's: beat and parts only
const KIND = { song: 'Full song', piano: 'Solo piano', guitar: 'Guitar video', listen: 'Beat and parts' };
const Jobs = {
  list: [], timer: 0, busy: new Set(),
  async refresh() {
    clearTimeout(Jobs.timer);
    try { const r = await fetch('/api/jobs'); if (!r.ok) return; Jobs.list = (await r.json()).jobs; } catch (e) { return; }
    for (const j of Jobs.list) {
      if (!j.done) { if (j.mode !== 'listen') Jobs.busy.add(j.id); continue; }
      if (!Jobs.busy.delete(j.id)) continue;
      Drop.say('');
      if (j.state === 'done') { if (hasSong()) toast(`${pretty(j.name)} is ready.`, () => Jobs.open(j.id)); else Jobs.open(j.id); }
      if (j.state === 'error') toast(`${pretty(j.name)} could not be finished.`);
    }
    Jobs.render(); renderLibrary(); renderSwitcher();
    if (Jobs.list.some(j => !j.done)) Jobs.timer = setTimeout(Jobs.refresh, document.hidden ? 5000 : 1500);
  },
  render() {
    const day = Date.now() / 1000 - 86400, active = Jobs.list.filter(j => !j.done);
    const shown = Jobs.list.filter(j => !j.done || (j.state === 'error' && j.finished > day));
    const chip = $('jobChip'); chip.hidden = !active.length;
    if (active.length) chip.textContent = `${active.length > 1 ? active.length + ' songs' : 'Working'} ${Math.round((active[active.length - 1].pct || 0) * 100)}%`;
    $('tray').innerHTML = shown.map(j => `<div class="job"><b>${esc(pretty(j.name))}</b>
      <span class="stage ${j.error ? 'bad' : 'muted'}">${esc(j.error || (j.state === 'paused' ? 'Paused' : j.stage || 'Waiting'))}</span>
      ${j.done ? '' : `<progress max="1" value="${j.pct || 0}" aria-label="Progress"></progress><span class="row">${j.state === 'paused'
        ? `<button class="btn" type="button" data-job="resume" data-id="${j.id}">Resume</button>` : `<button class="btn" type="button" data-job="pause" data-id="${j.id}">Pause</button>`}
        <button class="btn" type="button" data-job="cancel" data-id="${j.id}">Cancel</button></span>`}</div>`).join('');
  },
  async open(id) {
    try {
      const job = await (await fetch('/api/job?id=' + id)).json();
      if (!job.result) throw new Error('nothing was saved for it');
      const start = (job.range && +job.range[0]) || 0;
      try { localStorage.setItem('pianoCoachSong', JSON.stringify({ name: job.name, id: job.id, start, result: job.result })); }
      catch (e) { console.warn('could not remember the song (storage full?)', e); }
      openSong(job.result, { name: job.name, id: job.id, start });
    } catch (e) { console.error(e); toast(`That song could not be opened (${e.message}).`); }
  },
  async act(action, id) {
    const r = await fetch(`/api/job/${action}?id=${id}`, { method: 'POST' });
    if (!r.ok) Drop.say(`<span class="bad">${esc((await r.json()).error || r.statusText)}</span>`);
    Jobs.refresh();
  },
};
$('tray').onclick = e => { const b = e.target.closest('[data-job]'); if (b) Jobs.act(b.dataset.job, b.dataset.id); };

function renderLibrary() {
  const songs = songsOf(Jobs.list), beats = Jobs.list.filter(j => j.state === 'done' && j.mode === 'listen');
  const when = j => new Date(j.created * 1000).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' });
  const clip = j => j.range && j.range[1] ? `${clock(j.range[1] - j.range[0])} clip, ` : j.range && j.range[0] ? `from ${clock(j.range[0])}, ` : '';
  $('library').hidden = !songs.length && !beats.length; $('beatMaps').hidden = !beats.length; $('beatCount').textContent = beats.length;
  $('cards').innerHTML = songs.map(j => `<button class="card" type="button" data-id="${j.id}" title="${esc(j.name)}"><b>${esc(pretty(j.name))}</b><small>${KIND[j.mode] || 'Song'}, ${clip(j)}${when(j)}</small></button>`).join('')
    || '<p class="muted">Songs you drop appear here.</p>';
  $('beatCards').innerHTML = beats.map(j => `<a class="card" href="ear.html#${j.id}" title="${esc(j.name)}"><b>${esc(pretty(j.name))}</b><small>${when(j)}</small></a>`).join('');
}
$('cards').onclick = e => { const b = e.target.closest('[data-id]'); if (b) Jobs.open(b.dataset.id); };
function renderSwitcher() {
  const s = $('switcher'); if (document.activeElement === s) return;   // do not rebuild an open menu
  s.innerHTML = '<option value="">Switch song</option>' + songsOf(Jobs.list).map(j => `<option value="${j.id}"${j.id === App.jobId ? ' disabled' : ''}>${esc(pretty(j.name))}</option>`).join('') + '<option value="demo">Demo song</option>';
}
$('switcher').onchange = () => { const v = $('switcher').value; $('switcher').blur(); $('switcher').value = ''; if (v === 'demo') openDemo(); else if (v) Jobs.open(v); };

// ======================================================================
//  STEP-BY-STEP PRACTICE: waits until you play each step
// ======================================================================
const fmtTime = s => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, '0')}`;
const Song = {
  raw: null, result: null, offset: 0, notes: [], chords: [], steps: [], sections: [], sel: 0, timers: [], bus: null, shown: null,

  // res: the song as the user sees it. Old results work too.
  applyResult(res) {
    this.result = res; this.raw = null; this.chords = res.chords || [];
    const sel = $('songLayer'), prev = sel.value; sel.innerHTML = '';
    sel.add(new Option('My version, from above', '__mine'));
    const adv = document.createElement('optgroup'); adv.label = 'The song’s own parts';
    for (const [k, l] of Object.entries(res.layers || {})) adv.appendChild(new Option(`${l.label || k}, ${(l.notes || []).length} notes`, k));
    sel.appendChild(adv);
    sel.value = [...sel.options].some(o => o.value === prev) ? prev : '__mine';
    $('songLayerLbl').hidden = false; $('songSensLbl').hidden = true;
    const stems = Object.entries(res.stems || {});
    $('stemsBox').hidden = !stems.length;
    $('stems').innerHTML = stems.map(([k, url]) => `<label>${esc(k)}<audio controls preload="none" src="${esc(url)}"></audio></label>`).join('');
    this.useLayer(sel.value);
  },
  quickControls() { $('songLayerLbl').hidden = true; $('songSensLbl').hidden = false; $('stemsBox').hidden = true; },
  useLayer(k) {
    if (k === '__mine') { const a = myArrangement(); this.notes = sounding(a && a.notes).map(n => ({ ...n })); return this.analyze(); }
    const layer = this.result && this.result.layers[k]; if (!layer) return;
    this.notes = layer.notes.map(n => ({ ...n })).sort((a, b) => a.t - b.t);
    this.analyze();
  },
  chordAt(t) { return (this.chords || []).find(c => c.t <= t + 0.05 && t < c.t + c.d); },

  renote() { // raw model output → note list (re-run when "Detail" changes, no need to re-listen)
    if (!this.raw) return this.analyze();
    const bp = bpLib, th = +$('songSens').value, { frames, onsets, contours } = this.raw;
    const ev = bp.noteFramesToTime(bp.addPitchBendsToNoteEvents(contours, bp.outputToNotesPoly(frames, onsets, th, 0.3, 5)));
    this.notes = ev.map(n => ({ t: n.startTimeSeconds + this.offset, d: n.durationSeconds, p: n.pitchMidi, a: n.amplitude }))
                   .filter(n => n.p >= 21 && n.p <= 108).sort((a, b) => a.t - b.t);
    this.analyze();
  },

  analyze() {
    const hands = $('songHands').value, split = +$('songSplit').value, maxPer = +$('songMax').value, phrase = +$('songPhrase').value;
    // 1) group notes that start together (within 70 ms) into one "step"
    const clusters = [];
    // a guitar strum hits the strings over ~100–150 ms, so group more loosely for guitar
    const win = this.result && this.result.mode === 'guitar' ? 0.15 : 0.07;
    for (const n of this.notes) {
      const c = clusters[clusters.length - 1];
      if (c && n.t - c.t <= win) c.notes.push(n); else clusters.push({ t: n.t, notes: [n] });
    }
    // 2) choose which notes the learner plays in each step
    this.steps = [];
    const OVERTONES = [12, 19, 24, 28, 31]; // octave, octave+5th, 2 octaves, …
    const dropGhosts = !this.result && $('songSens').value !== '0.3'; // pipeline output is already cleaned
    for (const c of clusters) {
      // a quiet note sitting exactly on an overtone of a louder note in the same chord is usually a "ghost"
      const kept = dropGhosts ? c.notes.filter(n => !c.notes.some(m =>
        OVERTONES.includes(n.p - m.p) && n.a < m.a * 0.75)) : c.notes;
      // hand: from the pipeline's arrangement ("h") when given, else by the split point
      const handOf = n => n.h ? n.h : (n.p >= split ? 'r' : 'l');
      const uniq = arr => [...new Set(arr)].sort((a, b) => a - b);
      const ps = uniq(kept.map(n => n.p));
      let rh = uniq(kept.filter(n => handOf(n) === 'r').map(n => n.p));
      let lh = uniq(kept.filter(n => handOf(n) === 'l').map(n => n.p)).filter(p => !rh.includes(p));
      if (hands === 'melody') { const top = rh.length ? rh : ps; rh = top.length ? [top[top.length - 1]] : []; lh = []; }
      if (hands === 'rh') lh = [];
      if (hands === 'lh') rh = [];
      rh = rh.slice(-maxPer); lh = lh.slice(0, maxPer); // keep top of RH (melody) and bottom of LH (bass)
      if (!rh.length && !lh.length) continue;
      const d = Math.max(...c.notes.map(n => n.d));
      this.steps.push({ t: c.t, d, rh, lh, all: [...lh, ...rh] });
    }
    // 3) cut into phrases at pauses (> 0.7 s) or every N steps
    this.sections = [];
    let cur = null;
    this.steps.forEach((s, i) => {
      const prev = this.steps[i - 1];
      if (!cur || cur.steps.length >= phrase || (prev && s.t - (prev.t + Math.min(prev.d, 0.5)) > 0.7)) {
        cur = { steps: [] }; this.sections.push(cur);
      }
      cur.steps.push(s);
    });
    // merge tiny phrases into the previous one
    this.sections = this.sections.reduce((acc, s) => {
      if (acc.length && s.steps.length < 3 && acc[acc.length - 1].steps.length + s.steps.length <= phrase + 4) acc[acc.length - 1].steps.push(...s.steps);
      else acc.push(s);
      return acc;
    }, []);
    this.sections.forEach(s => { s.start = s.steps[0].t; const l = s.steps[s.steps.length - 1]; s.end = l.t + l.d; });
    this.sel = Math.min(this.sel, Math.max(0, this.sections.length - 1));
    this.renderSummary(); this.renderSections(); this.fitKeyboard(); drawRoll();
  },

  key() { // Krumhansl–Schmuckler key finding, weighted by note duration
    const maj = [6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88], min = [6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17];
    const h = Array(12).fill(0); this.notes.forEach(n => h[pc(n.p)] += n.d);
    const corr = (x, y) => { const mx = x.reduce((a, b) => a + b) / 12, my = y.reduce((a, b) => a + b) / 12; let n = 0, dx = 0, dy = 0; for (let i = 0; i < 12; i++) { n += (x[i]-mx)*(y[i]-my); dx += (x[i]-mx)**2; dy += (y[i]-my)**2; } return n / Math.sqrt(dx * dy || 1); };
    let best = { r: -2 };
    for (let k = 0; k < 12; k++) for (const [prof, q] of [[maj, 'major'], [min, 'minor']]) {
      const r = corr(h, prof.map((_, i) => prof[(i - k + 12) % 12]));
      if (r > best.r) best = { r, k, q };
    }
    return best;
  },

  renderSummary() {
    if (!this.notes.length) { $('songSummary').textContent = 'No notes here. Pick another part, or a more detailed setting.'; return; }
    const k = this.key(), lo = Math.min(...this.notes.map(n => n.p)), hi = Math.max(...this.notes.map(n => n.p));
    const flats = FLAT_KEYS.has(k.q === 'major' ? k.k : (k.k + 3) % 12), known = this.result && this.result.key;
    $('songSummary').innerHTML = `${this.steps.length} steps in ${this.sections.length} phrases, from ${fullName(lo)} to ${fullName(hi)}. ` +
      (known ? '' : `The key is probably ${nameOf(k.k, flats)} ${k.q}. `) + `<a href="#" id="toScale">Practise the ${nameOf(k.k, flats)} ${k.q} scale</a> to warm up.`;
    $('toScale').onclick = e => { e.preventDefault(); $('scaleRoot').value = k.k; $('scaleType').value = k.q === 'major' ? 'Major' : 'Natural minor'; App.lab = 'scales'; go('lab'); };
  },

  renderSections() {
    $('sections').innerHTML = this.sections.map((s, i) => {
      const names = (this.chords || []).filter(c => c.t < s.end && c.t + c.d > s.start).map(c => c.name).filter((n, j, all) => j === 0 || all[j - 1] !== n);
      const notes = s.steps.slice(0, 6).map(st => st.all.length > 1 ? '[' + st.all.map(p => nameOf(p)).join('') + ']' : nameOf(st.all[0])).join(' ') + (s.steps.length > 6 ? ' …' : '');
      return `<div class="phrase ${i === this.sel ? 'sel' : ''}" data-i="${i}">
        <button type="button" class="grow" aria-pressed="${i === this.sel}"><b>Phrase ${i + 1}</b> <span class="muted num">at ${clock(s.start)}, ${s.steps.length} steps</span>
          <small>${names.length ? `<b>${esc(names.slice(0, 8).map(nice).join('  '))}</b> ` : ''}${notes}</small></button>
        <button class="btn" type="button" data-act="synth">Hear</button>
        <button class="btn" type="button" data-act="song">Hear in the song</button>
        <button class="btn primary" type="button" data-act="practice">Practise</button></div>`;
    }).join('');
  },
  select(i) {
    this.sel = i;
    [...$('sections').children].forEach((el, k) => { el.classList.toggle('sel', k === i); press2(el.firstElementChild, k === i); });
    drawRoll();
  },
  fitKeyboard() {
    if (!this.steps.length || activeMode() !== MODES.song) return;
    let lo = Math.min(...this.steps.flatMap(s => s.all)), hi = Math.max(...this.steps.flatMap(s => s.all));
    lo = Math.max(21, Math.min(48, lo - pc(lo))); hi = Math.min(108, Math.max(84, hi + (12 - pc(hi)) % 12));
    buildPiano(lo, hi);
  },

  // Notes are started step by step (not all scheduled up front) so long songs stay light and Stop is instant.
  playSteps(steps) {
    if (!steps || !steps.length) return;
    T.pause(); Synth.stop(); this.stopPlay();
    const a = audio(), sp = T.rate, t0 = steps[0].t;
    this.bus = a.createGain(); this.bus.connect(a.destination);
    steps.forEach(st => this.timers.push(setTimeout(() => {
      st.all.forEach(p => tone(p, 0, Math.min(1.6, st.d / sp + 0.2), 0.55, this.bus));
      const si = this.sections.findIndex(s => s.steps.includes(st));
      if (si >= 0 && si !== this.sel) this.select(si);
      Practice.showStep(st); drawRoll(st);
      $('playPos').textContent = `${fmtTime(st.t)}, phrase ${si + 1} of ${this.sections.length}`;
    }, (st.t - t0) / sp * 1000)));
    const last = steps[steps.length - 1];
    this.timers.push(setTimeout(() => this.stopPlay(true), ((last.t - t0) / sp + Math.min(1.6, last.d / sp + 0.2)) * 1000));
    $('playStop').disabled = false;
  },
  stopPlay(finished = false) {
    if (!this.timers.length) return;
    this.timers.forEach(clearTimeout); this.timers = [];
    if (this.bus) {
      const b = this.bus; this.bus = null;
      if (!finished) { b.gain.setTargetAtTime(0, audio().currentTime, 0.02); setTimeout(() => b.disconnect(), 300); }
    }
    if (!finished) Mic.ignoreUntil = performance.now() + 300;   // hear the player again right away
    $('playStop').disabled = true; $('playPos').textContent = '';
    if (Practice.step) Practice.show(); else { setHighlight([]); drawRoll(); }
  },
  // the song itself is playing: show the step that sounds
  follow(t) {
    const st = this.steps.filter(s => s.t <= t + 0.05 && s.t + Math.max(s.d, 0.25) >= t).pop();
    if (st && st !== this.shown) { this.shown = st; Practice.showStep(st); drawRoll(st); }
  },
};
$('sections').onclick = e => {
  const el = e.target.closest('.phrase'); if (!el) return;
  const i = +el.dataset.i, act = (e.target.closest('[data-act]') || { dataset: {} }).dataset.act, s = Song.sections[i];
  Song.select(i);
  if (act === 'synth') Song.playSteps(s.steps);
  if (act === 'song') T.play(Math.max(0, s.start - 0.3), s.end + 0.3);
  if (act === 'practice') Practice.begin(i);
};

// piano-roll view of the selected phrase
function drawRoll(active) {
  const cv = $('roll'), col = PlayTheme.palette(), sec = Song.sections[Song.sel];
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (!W) return;
  cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext('2d'); g.scale(dpr, dpr); g.clearRect(0, 0, W, H);
  if (!sec) return;
  const ps = sec.steps.flatMap(s => s.all), lo = Math.min(...ps) - 2, hi = Math.max(...ps) + 2;
  const t0 = sec.start, t1 = Math.max(sec.end, t0 + 0.5), split = +$('songSplit').value;
  const x = t => 50 + (t - t0) / (t1 - t0) * (W - 60), rowH = H / (hi - lo + 1), y = p => (hi - p) * rowH;
  g.font = '11px system-ui, sans-serif';
  for (let p = lo; p <= hi; p++) {
    if (isBlack(p)) { g.fillStyle = 'rgba(128,128,128,0.08)'; g.fillRect(50, y(p), W - 50, rowH); }
    if (pc(p) === 0) { g.fillStyle = col.muted; g.fillText(fullName(p), 4, y(p) + rowH - 1); }
  }
  for (const s of sec.steps) for (const p of s.all) {
    g.fillStyle = s === active ? col.now : s.rh.includes(p) ? col.mel : col.bass;
    g.fillRect(x(s.t), y(p) + 1, Math.max(4, x(s.t + s.d) - x(s.t)), Math.max(3, rowH - 2));
  }
  // chord names along the top
  g.font = '600 13px system-ui, sans-serif';
  for (const c of (Song.chords || [])) {
    if (c.t + c.d < t0 || c.t > t1) continue;
    const cx = x(Math.max(c.t, t0));
    g.fillStyle = col.line; g.fillRect(cx, 0, 1, H);
    g.fillStyle = col.ink; g.fillText(nice(c.name), cx + 3, 13);
  }
}

// ---------- wait-mode practice: listens, advances only when you're right ----------
const Practice = {
  sec: -1, idx: 0, got: new Set(), hits: 0, misses: 0,
  begin(i) {
    this.sec = i; this.idx = 0; this.hits = 0; this.misses = 0; this.got = new Set();
    T.pause(); $('songPractice').hidden = false;
    $('pTitle').textContent = `Phrase ${i + 1} of ${Song.sections.length}`;
    $('pFeedback').innerHTML = Mic.on ? 'Listening. Play the highlighted keys.' : 'Play the highlighted keys. To use a real piano, turn on the microphone below.';
    this.show();
    $('songPractice').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  },
  get step() { const s = Song.sections[this.sec]; return s && s.steps[this.idx]; },
  showStep(st) {
    Object.values(keyEls).forEach(el => el.classList.remove('hl', 'hl2', 'lh'));
    st.rh.forEach(p => keyEls[p] && keyEls[p].classList.add('hl'));
    st.lh.forEach(p => keyEls[p] && keyEls[p].classList.add('lh'));
  },
  show() {
    const st = this.step; if (!st) return;
    this.showStep(st); drawRoll(st); this.got = new Set();
    const fmtHand = (arr, label) => arr.length ? `${label} ${arr.map(fullName).join(' ')}` : '';
    $('pNotes').innerHTML = [fmtHand(st.rh, 'Right hand'), fmtHand(st.lh, 'left hand')].filter(Boolean).join(', ');
    const ch = Song.chordAt(st.t);
    $('pChord').textContent = ch ? `on ${nice(ch.name)}` : '';
    $('pHeard').textContent = `Step ${this.idx + 1} of ${Song.sections[this.sec].steps.length}. ${this.hits} right, ${this.misses} missed.`;
  },
  advance(ok) {
    const st = this.step;
    if (ok) { this.hits++; st.all.forEach(p => flash(p, 'ok', 250)); }
    this.idx++;
    const sec = Song.sections[this.sec];
    if (this.idx >= sec.steps.length) {
      const acc = Math.round(100 * this.hits / Math.max(1, this.hits + this.misses));
      $('pFeedback').innerHTML = `<span class="good">Phrase done, ${acc}% right.</span> ` + ($('pLoop').checked ? 'Again from the top.' : 'Moving to the next phrase.');
      if ($('pLoop').checked) { this.idx = 0; this.hits = 0; this.misses = 0; }
      else if (this.sec + 1 < Song.sections.length) { Song.select(this.sec + 1); return this.begin(this.sec + 1); }
      else { $('pFeedback').innerHTML += ' That was the last phrase. Well played!'; this.idx = 0; }
    }
    this.show();
  },
  onMic(h) { // called by the microphone detector on every new sound
    const st = this.step; if (activeMode() !== MODES.song || !st) return;
    const lenient = $('pLenient').checked;
    const found = st.all.filter(p => Mic.has(h, p, lenient));
    const need = st.all.length <= 2 ? st.all.length : Math.ceil(st.all.length * 0.66);
    if (found.length >= need) {
      $('pFeedback').innerHTML = `<span class="good">Heard ${found.map(p => nameOf(p)).join(' ')}</span>`;
      this.advance(true);
    } else {
      this.misses++;
      const missing = st.all.filter(p => !found.includes(p)).map(fullName).join(', ');
      $('pFeedback').innerHTML = `<span class="bad">Heard ${h.cands.slice(0, 3).map(fullName).join(' ') || 'something'}</span>. Still to play: ${missing}.`;
      this.show();
    }
  },
  onNote(m, fromMic) { // on-screen clicks, computer keys, or MIDI
    const st = this.step; if (!st || fromMic) return;
    const lenient = $('pLenient').checked;
    const match = matchNote(m, st.all, this.got, lenient);
    if (match === undefined) { this.misses++; flash(m, 'no'); $('pFeedback').innerHTML = `<span class="bad">${fullName(m)} isn't in this step.</span>`; this.show(); return; }
    this.got.add(match); flash(m, 'ok');
    if (this.got.size >= st.all.length) { $('pFeedback').innerHTML = '<span class="good">Nice!</span>'; this.advance(true); }
  }
};
$('pPrev').onclick = () => Practice.sec > 0 && (Song.select(Practice.sec - 1), Practice.begin(Practice.sec - 1));
$('pNext').onclick = () => Practice.sec + 1 < Song.sections.length && (Song.select(Practice.sec + 1), Practice.begin(Practice.sec + 1));
$('pRestart').onclick = () => Practice.begin(Math.max(0, Practice.sec));
$('pSkip').onclick = () => { Practice.misses++; Practice.advance(false); };
$('pHear').onclick = () => { const st = Practice.step; if (st) playChord(st.all, 0, 1.2); };

MODES.song = {
  enter() { Song.fitKeyboard(); setTimeout(drawRoll, 0); if (Practice.step) Practice.show(); },
  onMic(h) { if (Practice.step && !$('songPractice').hidden) Practice.onMic(h); },
  onNote(m, fromMic) { if (Practice.step) Practice.onNote(m, fromMic); }
};

for (let m = 52; m <= 67; m++) $('songSplit').add(new Option(fullName(m), m, m === 60, m === 60));
$('playAll').onclick = () => Song.playSteps(Song.steps);
$('playStop').onclick = () => Song.stopPlay();
$('songSens').onchange = () => Song.renote();
$('songLayer').onchange = () => { Song.useLayer($('songLayer').value); if (Practice.sec >= 0) Practice.begin(0); };
['songHands', 'songSplit', 'songMax', 'songPhrase'].forEach(id => { $(id).onchange = () => { Song.analyze(); if (Practice.sec >= 0 && Song.sections.length) Practice.begin(Math.min(Practice.sec, Song.sections.length - 1)); }; });

// ======================================================================
//  VIEWS AND KEYS
// ======================================================================
function go(tab) {
  if (!hasSong() && !['home', 'lab'].includes(tab)) tab = 'home';
  if (App.quick && ['listen', 'sing', 'studio'].includes(tab)) tab = 'play';
  const was = App.tab;
  if (was === 'sing' && tab !== 'sing') leaveSing();
  if (was === 'play' && tab !== 'play') Song.stopPlay();
  if (was === 'lab' && tab !== 'lab') buildPiano(48, 84);
  App.tab = tab; App.soloed = null;
  document.body.classList.toggle('no-song', !hasSong());
  $('transport').hidden = !hasSong();
  document.querySelectorAll('.view').forEach(v => { v.hidden = v.id !== 'v-' + tab; });
  document.querySelectorAll('#tabs button').forEach(b => {
    const v = b.dataset.view;
    if (v === tab) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current');
    b.disabled = v !== 'lab' && (App.quick ? v !== 'play' : !hasSong());
    b.title = b.disabled ? (App.quick ? 'The quick engine finds notes only. Use the high quality engine for this view' : 'Open a song first') : '';
  });
  setHighlight([]);
  setDrawer(tab === 'lab' || (tab === 'play' && $('practice').open));
  if (tab === 'home') paintWash();
  if (tab === 'listen') { renderSpectral(); if (App.dirty.lesson) mountLesson(); }
  if (tab === 'play') { if (App.view && App.dirty.play) renderPlay(); if ($('practice').open) MODES.song.enter(); }
  if (tab === 'studio') renderStudio();
  if (tab === 'sing') mountSing();
  if (tab === 'lab') { T.pause(); Synth.stop(); goLab(App.lab); }
  applySound(); T.lastT = -1;
  if (was !== tab) window.scrollTo(0, 0);
}
function goLab(name) {
  App.lab = name;
  document.querySelectorAll('#labTabs button').forEach(b => { if (b.dataset.lab === name) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current'); });
  document.querySelectorAll('#v-lab .block').forEach(s => { s.hidden = s.id !== 'lab-' + name; });
  buildPiano(48, 84); setHighlight([]);
  if (MODES[name] && MODES[name].enter) MODES[name].enter();
}
$('tabs').onclick = e => { const b = e.target.closest('button'); if (b) go(b.dataset.view); };
$('labTabs').onclick = e => { const b = e.target.closest('button'); if (b) goLab(b.dataset.lab); };
document.querySelectorAll('[data-go]').forEach(a => { a.onclick = e => { e.preventDefault(); goLab(a.dataset.go); }; });
$('home').onclick = () => go('home');

function paintWash() { if (App.tab === 'home') demoSong().then(r => SpectralView.wash($('wash'), r, 16)).catch(() => { demo = null; }); }
PlayTheme.onChange(drawRoll);
let resizing = 0;
window.addEventListener('resize', () => { clearTimeout(resizing); resizing = setTimeout(() => { paintWash(); drawRoll(); }, 120); });

let byTab = false;   // buttons keep the space bar only for people who move with the keyboard
window.addEventListener('pointerdown', () => { byTab = false; }, true);
window.addEventListener('keydown', e => { if (e.key === 'Tab') byTab = true; }, true);
window.addEventListener('keydown', e => {
  if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
  const el = e.target.closest ? e.target : document.body, is = s => el.matches(s), piano = pianoOwnsKeys();
  if ($('dropDialog').open || is('#lu-ctap')) return;
  const typing = is('textarea, select, input:not([type=checkbox]):not([type=range]):not([type=file])');
  const act = keyAction(e.key, { typing, slider: is('input[type=range]:not(#seek)'), widget: byTab && is('button, a, summary, input'), song: hasSong(), view: App.tab, piano });
  if (!act) { if (!typing && drawerOpen()) pianoKey(e.key.toLowerCase()); return; }
  if (act === 'close') { showVideo(false); $('toast').hidden = true; return; }
  e.preventDefault();
  if (e.repeat && !['back', 'forward'].includes(act)) return;
  if (act === 'toggle') { if (el !== document.body && is('button')) el.blur(); T.toggle(); }
  else if (act === 'back') T.seek(T.time() - 2);
  else if (act === 'forward') T.seek(T.time() + 2);
  else if (act === 'keys') setDrawer(!drawerOpen());
  else if (act === 'zoom') App.spectral.toggleZoom();
  else App.spectral.toggleLayer(act.split(':')[1]);
});

// ---------- start ----------
fetch('/api/status').then(r => r.json()).then(s => { if (!s.hq) noEngine('not installed'); }).catch(() => noEngine('needs serve.py'));
function noEngine(why) { const s = $('trEngine'); s.value = 'quick'; s.options[0].text += ` (${why})`; s.options[0].disabled = true; }
go('home');
try {   // the last song you had open
  const saved = JSON.parse(localStorage.getItem('pianoCoachSong') || 'null');
  if (saved && saved.result) {
    const reopen = job => { if (!hasSong()) openSong((job && job.result) || saved.result, { name: saved.name, id: saved.id, start: saved.start }); };
    // the server's copy may know more by now than the one kept here
    if (saved.id && ONLINE) fetch('/api/job?id=' + saved.id).then(r => r.json()).then(reopen, () => reopen()); else reopen();
  }
  else if (saved && saved.notes && saved.notes.length) { showQuick(saved.name); Song.notes = saved.notes; Song.quickControls(); setDuration(); Song.analyze(); go('play'); }
} catch (e) { console.warn('could not restore the last song', e); }
renderSwitcher();
if (ONLINE) Jobs.refresh();
})();
