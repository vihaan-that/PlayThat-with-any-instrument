// Tests for arrange.js (Tasks 12, 12b, 12c-JS). Run: deno test --allow-read=tests tests/
import "../song-core.js";
import "../arrange.js";
import { assert, assertEquals } from "jsr:@std/assert";

const S = globalThis.SongCore;
const A = globalThis.Arrange;
const fixture = () => JSON.parse(Deno.readTextFileSync(new URL("./fixtures/song_aba.json", import.meta.url)));

// ------------------------------------------------------------------ helpers
const mod12 = (n) => ((n % 12) + 12) % 12;
const real = (ns) => ns.filter((n) => n.type !== "pedal");
const hand = (ns, h) => real(ns).filter((n) => n.h === h);
const rootPc = (name) => (S.parseChord(name) || {}).root;

// Onset groups (30 ms), like Arrange.check.
function groups(ns) {
  const out = [];
  for (const n of [...ns].sort((a, b) => a.t - b.t || a.p - b.p)) {
    if (out.length && n.t - out[out.length - 1][0].t <= 0.03) out[out.length - 1].push(n);
    else out.push([n]);
  }
  return out;
}
const barIndex = (downbeats, t) => {
  let i = 0;
  while (i + 1 < downbeats.length && downbeats[i + 1] <= t + 1e-6) i++;
  return i;
};
const perBar = (ns, downbeats) => {
  const out = downbeats.map(() => []);
  for (const n of real(ns)) out[barIndex(downbeats, n.t)].push(n);
  return out;
};
const meanPerBar = (res, ns) => real(ns).length / res.downbeats.length;

// Small hand-made result: chords per bar, sections [[label, bars, vocal]], beat-aligned melody,
// root bass on every beat, and an off-beat guitar dyad on every 8th.
function song({ chords, sections, bpb = 4, barDur = 2.4, t0 = 0.5, meter, style, key = "C major",
  melody = true, guitar = "acoustic_guitar", extra = {} }) {
  const n = chords.length, beat = barDur / bpb;
  const beats = [], downbeats = [];
  for (let i = 0; i < n * bpb; i++) beats.push(+(t0 + i * beat).toFixed(4));
  for (let i = 0; i < n; i++) downbeats.push(beats[i * bpb]);
  const ch = chords.map((name, i) => ({ t: downbeats[i], d: barDur, name, conf: 0.9 }));
  const secs = [];
  let b = 0;
  const vocalOfBar = [];
  for (const [label, len, vocal] of sections || [["A", n, "sung"]]) {
    secs.push({ t: downbeats[b], d: len * barDur, label, vocal: vocal || "sung", conf: 0.8 });
    for (let k = 0; k < len; k++) vocalOfBar.push(vocal || "sung");
    b += len;
  }
  const mel = [], bass = [], gtr = [];
  chords.forEach((name, i) => {
    const r = rootPc(name) ?? 0, t = downbeats[i];
    for (let k = 0; k < bpb; k++) bass.push({ t: +(t + k * beat).toFixed(4), d: beat * 0.9, p: 36 + r, a: 0.7 });
    for (let k = 0; k < bpb; k++) {
      const tt = +(t + k * beat + beat / 2).toFixed(4);
      gtr.push({ t: tt, d: beat / 2, p: 52 + mod12(r - 4), a: 0.6 }, { t: tt, d: beat / 2, p: 52 + mod12(r - 4) + 7, a: 0.6 });
    }
    if (melody && vocalOfBar[i] !== "none") {
      const tones = [64 + mod12(r - 4), 67 + mod12(r - 7), 64 + mod12(r - 4) + 3];
      for (let k = 0; k < Math.min(3, bpb); k++) mel.push({ t: +(t + k * beat).toFixed(4), d: beat * 0.9, p: tones[k % 3], a: 0.8 });
    }
  });
  const layers = { bass: { label: "Bass line", notes: bass } };
  if (melody) layers.melody = { label: "Vocal melody", notes: mel };
  if (guitar) layers[guitar] = { label: "Guitar", notes: gtr };
  return {
    version: 2, tempo: 60 / beat, beats, downbeats, key, chords: ch, sections: secs, layers,
    meter: meter || { beats_per_bar: bpb, compound: false, label: `${bpb}/4`, conf: 1 },
    ...(style ? { style } : {}), ...extra,
  };
}

const ALL_STYLES = ["western", "metal", "hiphop", "synthpop", "jazzpop", "folk", "indian-film", "indian-classical", "romantic-jazz"];

// ================================================================== Task 12
Deno.test("12: playable at all levels", () => {
  const r = fixture();
  for (const level of [1, 2, 3]) {
    const c = A.cover(r, { level });
    const ck = A.check(c.notes, { level, pedal: c.pedal });
    assert(ck.playable, `level ${level}: ${ck.problems.slice(0, 5).join("; ")}`);
    assert(c.notes.length > 0);
    assert(c.notes.every((n) => n.h === "r" || n.h === "l"));
    assert(c.notes.every((n) => ["melody", "harmony", "bass", "fill", "reharm"].includes(n.role)), "roles");
  }
});

Deno.test("12: melody on top", () => {
  const r = fixture();
  for (const level of [1, 2, 3]) {
    const ns = A.cover(r, { level }).notes, rh = hand(ns, "r");
    const mel = rh.filter((n) => n.role === "melody");
    assert(mel.length >= r.layers.melody.notes.length * 0.9);
    const top = mel.filter((m) => Math.max(...rh.filter((x) => Math.abs(x.t - m.t) <= 0.03).map((x) => x.p)) === m.p);
    assert(top.length / mel.length >= 0.9, `level ${level}: ${top.length}/${mel.length}`);
  }
});

Deno.test("12: texture constant per section (and section override)", () => {
  const r = fixture();
  const c = A.cover(r, { level: 2 });
  assertEquals(Object.keys(c.sectionStyles).sort(), ["A", "B"]);
  assertEquals(c.sectionStyles.A, "broken");
  assertEquals(c.sectionStyles.B, "broken");
  assertEquals(A.cover(r, { level: 1 }).sectionStyles.A, "root");
  assertEquals(A.cover(r, { level: 3 }).sectionStyles.B, "octave-chord");
  const o = A.cover(r, { level: 2, sectionStyles: { B: "octave-chord" } });
  assertEquals(o.sectionStyles, { A: "broken", B: "octave-chord" });
  // B bars (8-15) start with an LH octave pair; A bars do not.
  const bars = perBar(hand(o.notes, "l"), r.downbeats);
  for (let i = 8; i < 16; i++) {
    const g = groups(bars[i])[0].map((n) => n.p);
    assertEquals(g.length, 2, `bar ${i}`); assertEquals(g[1] - g[0], 12);
  }
  for (const i of [0, 1, 16]) assertEquals(groups(bars[i])[0].length, 1);
});

Deno.test("12: levels add notes", () => {
  const r = fixture();
  const m = [1, 2, 3].map((level) => meanPerBar(r, A.cover(r, { level }).notes));
  assert(m[0] < m[1] && m[1] < m[2], m.join(" < "));
});

Deno.test("12: sources change groove", () => {
  const r = fixture();
  const onsets = (sources) => perBar(hand(A.cover(r, { level: 2, sources }).notes, "l"), r.downbeats)
    .map((b) => [...new Set(b.map((n) => n.t.toFixed(3)))].join(","));
  const a = onsets(["bass"]), b = onsets(["bass", "acoustic_guitar"]);
  const gtrBars = perBar(r.layers.acoustic_guitar.notes, r.downbeats).map((x) => x.length > 0);
  assert(a.some((x, i) => gtrBars[i] && x !== b[i]));
});

Deno.test("12: chord edit applies", () => {
  const r = fixture();
  for (const level of [1, 2, 3]) {
    const ns = hand(A.cover(r, { level, chordEdits: { 0: "Am" } }).notes, "l");
    const bar0 = ns.filter((n) => n.t < r.downbeats[1] - 1e-6);
    assert(bar0.length > 0);
    for (const n of bar0) assert([9, 0, 4].includes(mod12(n.p)), `level ${level} pc ${mod12(n.p)}`);
  }
});

Deno.test("12: transpose moves melody and harmony", () => {
  const r = fixture();
  const a = A.cover(r, { level: 1 }).notes, b = A.cover(r, { level: 1, transpose: 2 }).notes;
  const ma = a.filter((n) => n.role === "melody"), mb = b.filter((n) => n.role === "melody");
  assertEquals(mb.map((n) => n.p - 2), ma.map((n) => n.p));
  assertEquals(mod12(hand(b, "l")[0].p), 2); // C -> D
});

Deno.test("12: no vocals gives LH plus RH fills", () => {
  const r = fixture();
  delete r.layers.melody;
  const c = A.cover(r, { level: 2 });
  const rh = hand(c.notes, "r"), lh = hand(c.notes, "l");
  assert(lh.length > 0 && rh.length > 0);
  assert(rh.every((n) => n.role === "fill"));
  assert(rh.every((n) => n.p >= 60 && n.p <= 84), "fills in C4-C6");
  assert(A.check(c.notes, { level: 2, pedal: c.pedal }).playable);
  // nothing at all: no throw
  assertEquals(A.cover({}, {}).notes.length, 0);
});

Deno.test("12: fills where the melody rests, hook an octave up in intro and outro", () => {
  const r = fixture();
  const db = r.downbeats;
  // drop the melody in bars 0-1 (intro), 10 (inside) and 22-23 (outro)
  const rest = (t) => t < db[2] - 1e-6 || (t >= db[10] - 1e-6 && t < db[11] - 1e-6) || t >= db[22] - 1e-6;
  r.layers.melody.notes = r.layers.melody.notes.filter((n) => !rest(n.t));
  const c = A.cover(r, { level: 2, sources: ["bass", "acoustic_guitar"] });
  const bars = perBar(hand(c.notes, "r"), db);
  for (const i of [0, 1, 10, 22, 23]) assert(bars[i].length > 0 && bars[i].every((n) => n.role === "fill"), `bar ${i}`);
  assert(bars[10].every((n) => n.p >= 60 && n.p <= 84));
  // intro hook is an octave above the same notes placed as a plain fill
  const rel = (b, i) => b.map((n) => `${(n.t - db[i]).toFixed(2)}:${mod12(n.p)}`).sort().join();
  assertEquals(rel(bars[0], 0), rel(bars[22], 22));
  const lowIntro = Math.min(...bars[0].map((n) => n.p)), lowFill = Math.min(...bars[10].map((n) => n.p));
  assert(lowIntro >= 72 && lowFill < 72, `${lowIntro} vs ${lowFill}`);
  assert(A.check(c.notes, { level: 2 }).playable);
});

Deno.test("12: chorusLabel", () => {
  assertEquals(A.chorusLabel(fixture()), "A"); // most repeated
  const r = song({ chords: Array(16).fill("C"), sections: [["A", 4], ["B", 4], ["A", 4], ["B", 4]] });
  r.sections.forEach((s) => (s.energy = s.label === "B" ? 0.9 : 0.4));
  assertEquals(A.chorusLabel(r), "B");
  r.sections.forEach((s) => delete s.energy);
  // without energy: note density decides; B gets extra melody notes
  for (const s of r.sections.filter((x) => x.label === "B"))
    for (let k = 0; k < 12; k++) r.layers.melody.notes.push({ t: s.t + 0.15 + k * 0.6, d: 0.1, p: 72, a: 0.8 });
  assertEquals(A.chorusLabel(r), "B");
  assertEquals(A.chorusLabel({ sections: [] }), null);
});

Deno.test("12: verse 0.5, chorus 0.75, pre-chorus ramps", () => {
  const r = song({ chords: Array(16).fill("C").map((c, i) => ["C", "G", "Am", "F"][i % 4]), sections: [["A", 4], ["B", 4], ["A", 4], ["B", 4]] });
  r.sections.forEach((s) => (s.energy = s.label === "B" ? 0.9 : 0.4));
  const c = A.cover(r, { level: 2 });
  const lh = perBar(hand(c.notes, "l"), r.downbeats);
  const vel = (i) => lh[i][0].a;
  assert(Math.abs(vel(4) - 0.75) < 1e-9, `chorus ${vel(4)}`);
  // A sections sit directly before a chorus: they ramp up from 0.5
  assert(Math.abs(vel(0) - 0.5) < 1e-9);
  assert(vel(3) > vel(0));
  const cnt = (i) => lh[i].length;
  assert(cnt(0) < cnt(3), "pre-chorus density ramps up");
});

Deno.test("12: check flags spacing problems", () => {
  const n = (t, p, h, role = "harmony") => ({ t, d: 0.5, p, a: 0.5, h, role });
  assert(A.check([n(0, 48, "l"), n(0, 64, "r", "melody")]).playable);
  const bad = (ns, re, o) => {
    const ck = A.check(ns, o);
    assert(!ck.playable && ck.problems.some((p) => re.test(p)), `${re}: ${ck.problems}`);
  };
  bad([n(0, 30, "l")], /range/);                                  // below C2
  bad([n(0, 64, "l")], /range/);                                  // above C4
  bad([n(0, 40, "l"), n(0, 44, "l")], /3rd/);                     // close 3rd below C3
  bad([n(0, 36, "l"), n(0, 51, "l")], /span/);                    // 15 > 12
  bad([n(0, 60, "r", "melody"), n(0, 64, "r"), n(0, 67, "r"), n(0, 70, "r")].reverse(), /per hand|top/);
  bad([n(0, 60, "r", "melody"), n(0, 64, "r")], /top/);           // harmony above melody
  bad([n(0, 72, "r", "melody"), n(0, 62, "r"), n(0, 66, "r"), n(0, 69, "r")], /per hand/);
  bad([n(0, 48, "l"), n(0, 55, "l"), n(0, 55, "r", "melody")], /cross/);
  // span 14 is fine at level 3 only
  assert(A.check([n(0, 36, "l"), n(0, 50, "l")], { level: 3 }).playable);
  assert(!A.check([n(0, 36, "l"), n(0, 50, "l")], { level: 2 }).playable);
});

Deno.test("12: SongCore.arrangement delegates to Arrange.cover", () => {
  const r = fixture();
  assertEquals(S.arrangement(r, { level: 2 }), A.cover(r, { level: 2 }).notes);
  // legacy LH style names keep the old behaviour (melody + plain LH)
  const a = S.arrangement(r, { style: "block", transpose: 2, chordEdits: { 0: "Dm" } });
  const mel = a.filter((n) => n.h === "r"), lh = a.filter((n) => n.h === "l");
  assertEquals(mel.length, r.layers.melody.notes.length);
  assertEquals(lh.filter((n) => n.t === 0.3).map((n) => n.p % 12).sort((x, y) => x - y), [4, 7, 11]);
});

// ================================================================== Task 12b
const POWER = ["E5", "G5", "A5", "C5"];
const metalSong = () => song({
  chords: Array.from({ length: 12 }, (_, i) => POWER[i % 4]), key: "E minor", style: "metal", guitar: "electric_guitar",
  sections: [["A", 4, "sung"], ["B", 4, "scream"], ["A", 4, "sung"]],
});

Deno.test("12b metal: LH octaves, RH fifths, no melody when screaming", () => {
  const r = metalSong();
  for (const level of [1, 2, 3]) {
    const c = A.cover(r, { level });
    const lg = groups(hand(c.notes, "l"));
    const oct = lg.filter((g) => g.length === 2 && g[1].p - g[0].p === 12);
    assert(oct.length / lg.length >= 0.8, `level ${level}: ${oct.length}/${lg.length}`);
    const dyads = groups(hand(c.notes, "r")).filter((g) => g.length === 2);
    assert(dyads.length > 0);
    for (const g of dyads) assertEquals(g[1].p - g[0].p, 7, `RH dyad at ${g[0].t}`);
    const scream = r.sections[1];
    const inScream = real(c.notes).filter((n) => n.t >= scream.t - 1e-6 && n.t < scream.t + scream.d - 1e-6);
    assert(inScream.some((n) => n.h === "r"), "riff dyads in scream section");
    assert(!inScream.some((n) => n.role === "melody"));
  }
  // level 3 chugs follow the guitar 8ths
  const l3 = groups(hand(A.cover(r, { level: 3 }).notes, "l"));
  assert(l3.length >= 12 * 6, `${l3.length} chugs`);
});

Deno.test("12b hiphop: RH repeats a 1-4 bar loop in rap sections", () => {
  const r = song({
    chords: Array.from({ length: 16 }, (_, i) => ["Am", "F", "C", "G"][i % 4]), key: "A minor", style: "hiphop",
    sections: [["A", 8, "rap"], ["B", 4, "sung"], ["A", 4, "rap"]],
  });
  for (const level of [1, 2, 3]) {
    const c = A.cover(r, { level });
    const bars = perBar(hand(c.notes, "r"), r.downbeats);
    const rapBars = [...Array(8).keys(), 12, 13, 14, 15];
    assert(rapBars.every((i) => bars[i].length > 0 && bars[i].every((n) => n.role !== "melody")));
    const sim = (a, b) => {
      const x = new Set(a.map((n) => n.p)), y = new Set(b.map((n) => n.p));
      const inter = [...x].filter((p) => y.has(p)).length;
      return inter / (new Set([...x, ...y]).size || 1);
    };
    let best = 0;
    for (let L = 1; L <= 4; L++) {
      const pairs = rapBars.filter((i) => rapBars.includes(i + L));
      const s = pairs.reduce((acc, i) => acc + sim(bars[i], bars[i + L]), 0) / pairs.length;
      best = Math.max(best, s);
    }
    assert(best >= 0.8, `level ${level}: ${best}`);
    // the sung section keeps the melody on top
    assert(bars[8].some((n) => n.role === "melody"));
  }
});

Deno.test("12b jazzpop: shells at level 1, rootless 3-7 voicing at level 3", () => {
  const chords = Array.from({ length: 8 }, (_, i) => ["Dm7", "G7", "Cmaj7", "A7"][i % 4]);
  const r = song({ chords, style: "jazzpop" });
  const info = (name) => { const p = S.parseChord(name); return { root: p.root, third: mod12(p.root + (p.kind === "min" ? 3 : 4)), sev: mod12(p.root + (/^maj/.test(p.ext) ? 11 : 10)) }; };
  const l1 = groups(hand(A.cover(r, { level: 1 }).notes, "l"));
  assert(l1.length >= 8);
  for (const g of l1) {
    assertEquals(g.length, 2, `dyad at ${g[0].t}`);
    const i = barIndex(r.downbeats, g[0].t), ch = info(chords[i]);
    assertEquals(mod12(g[0].p), ch.root);
    assert([3, 4, 10, 11].includes(g[1].p - g[0].p), `interval ${g[1].p - g[0].p}`);
  }
  const l3 = groups(hand(A.cover(r, { level: 3 }).notes, "l"));
  const rootless = l3.filter((g) => {
    const i = barIndex(r.downbeats, g[0].t), ch = info(chords[i]), pcs = g.map((n) => mod12(n.p));
    return g.every((n) => n.p >= 48 && n.p <= 60) && pcs.includes(ch.third) && pcs.includes(ch.sev) && !pcs.includes(ch.root);
  });
  assert(rootless.length >= 8, `${rootless.length} rootless voicings`);
});

Deno.test("12b folk 9/8: LH strikes on dotted beats", () => {
  const r = song({
    chords: Array.from({ length: 8 }, (_, i) => ["G", "C", "D", "G"][i % 4]), key: "G major", style: "folk", bpb: 3, barDur: 2.7,
    meter: { beats_per_bar: 3, compound: true, label: "9/8", conf: 1 },
  });
  for (const level of [1, 2, 3]) {
    const lh = hand(A.cover(r, { level }).notes, "l");
    assert(lh.length >= 8 * 3, `level ${level}: ${lh.length}`);
    for (const n of lh) {
      const i = barIndex(r.downbeats, n.t), off = (n.t - r.downbeats[i]) / 0.9;
      assert(Math.abs(off - Math.round(off)) < 0.02, `level ${level}: strike at ${off} dotted beats`);
    }
    // all three dotted beats are struck
    const offs = new Set(lh.map((n) => Math.round((n.t - r.downbeats[barIndex(r.downbeats, n.t)]) / 0.9)));
    assertEquals([...offs].sort(), [0, 1, 2]);
  }
});

function carnatic() {
  // Adi tala as 8 beats per cycle; sama = downbeat. Sa = D (146.83 Hz).
  const bpb = 8, barDur = 4.8, beat = barDur / bpb;
  const r = song({ chords: Array(4).fill("N"), bpb, barDur, key: "D major", style: "indian-classical", melody: false, guitar: null });
  const sw = [62, 64, 66, 69, 71, 74];
  const mel = [], svaras = [];
  r.downbeats.forEach((t0, i) => {
    for (let k = 0; k < 4; k++) {
      const t = +(t0 + k * 2 * beat).toFixed(4), p = sw[(i + k) % sw.length];
      mel.push({ t, d: 2 * beat * 0.95, p, a: 0.8 });
      const gamaka = ["kampita", "grace", "glide", "none"][k];
      svaras.push({ t, d: 2 * beat * 0.95, svara: "S", octave: 0, cents: 0, gamaka });
    }
  });
  r.layers.melody = { label: "Vocal melody", notes: mel };
  r.svaras = svaras;
  r.tonic_hz = 146.83;
  r.tala_candidates = [{ name: "Adi", beats: 8, score: 0.9 }];
  return r;
}

Deno.test("12b indian-classical: Sa-Pa on each sama, ornaments by level", () => {
  const r = carnatic();
  for (const level of [1, 2, 3]) {
    const c = A.cover(r, { level });
    const lh = hand(c.notes, "l");
    for (const t of r.downbeats) {
      const at = lh.filter((n) => Math.abs(n.t - t) <= 0.03).map((n) => mod12(n.p));
      assertEquals([...new Set(at)].sort((a, b) => a - b), [2, 9], `sama ${t} level ${level}`);
    }
    const orn = c.notes.filter((n) => n.orn);
    if (level === 1) assertEquals(orn.length, 0);
    else assert(orn.length > 0);
    if (level === 3) {
      const rh = hand(c.notes, "r").sort((a, b) => a.t - b.t);
      let run = 1, best = 1;
      for (let i = 1; i < rh.length; i++) {
        const alt = rh[i].orn === "trill" && rh[i - 1].orn === "trill" && rh[i].p !== rh[i - 1].p &&
          (i < 2 || rh[i - 2].orn !== "trill" || rh[i].p === rh[i - 2].p);
        run = alt ? run + 1 : 1;
        best = Math.max(best, run);
      }
      assert(best >= 4, `trill run ${best}`);
    }
  }
});

Deno.test("12b: every style passes Arrange.check at every level", () => {
  const fx = [fixture(), metalSong(), carnatic()];
  for (const style of ALL_STYLES) for (const r of fx) for (const level of [1, 2, 3]) {
    const c = A.cover(r, { style, level, sources: ["bass", "acoustic_guitar", "electric_guitar"] });
    const ck = A.check(c.notes, { level, pedal: c.pedal });
    assert(ck.playable, `${style} L${level} on ${r.style}: ${ck.problems.slice(0, 4).join("; ")}`);
  }
});

Deno.test("12b: style defaults to res.style", () => {
  const r = metalSong();
  assertEquals(A.cover(r, {}).style, "metal");
  assertEquals(A.cover(r, { style: "western" }).style, "western");
  assertEquals(A.cover(fixture(), {}).style, "western");
});

// ================================================================== Task 12c
Deno.test("12c romantic-jazz: nocturne LH rises from the bass, pedal cleared at chord changes", () => {
  const r = fixture();
  for (const level of [1, 2, 3]) {
    const c = A.cover(r, { style: "romantic-jazz", level, arc: false });
    const bars = perBar(hand(c.notes, "l"), r.downbeats);
    const good = bars.filter((b) => {
      if (!b.length) return false;
      const s = [...b].sort((x, y) => x.t - y.t || x.p - y.p), first = s[0].p;
      return first === Math.min(...b.map((n) => n.p)) && Math.max(...b.map((n) => n.p)) - first >= 12;
    });
    assert(good.length / bars.length >= 0.7, `level ${level}: ${good.length}/${bars.length}`);
    assert(Array.isArray(c.pedal) && c.pedal.every((e) => e.type === "pedal" && typeof e.on === "boolean"));
    const sb = S.bars(r);
    for (let i = 1; i < sb.length; i++) {
      if (sb[i].chord === sb[i - 1].chord) continue;
      const t = sb[i].t;
      const off = c.pedal.find((e) => !e.on && Math.abs(e.t - t) <= 0.05);
      assert(off, `pedal off at bar ${i}`);
      assert(c.pedal.some((e) => e.on && e.t > off.t && e.t <= t + 0.3), `pedal on at bar ${i}`);
    }
    // extended chords: some LH or RH notes use a 7th or 9th of the bar chord
    const ext = real(c.notes).filter((n) => {
      const ch = S.parseChord(sb[barIndex(r.downbeats, n.t)].chord);
      return ch && [2, 10, 11, 9].includes(mod12(n.p - ch.root)) && n.role !== "melody";
    });
    assert(ext.length > 0, "extensions used");
  }
});

Deno.test("12c reharm: sparing, at cadences, explained", () => {
  const r = fixture();
  const secStarts = r.sections.map((s) => barIndex(r.downbeats, s.t + 1e-3));
  const cadence = (i) => {
    if (secStarts.includes(i)) return true;
    const s = Math.max(...secStarts.filter((x) => x <= i));
    return (i - s) % 4 === 3;
  };
  for (const amount of [1, 2]) {
    const c = A.cover(r, { style: "romantic-jazz", level: 2, arc: false, reharm: amount });
    const rh = real(c.notes).filter((n) => n.role === "reharm");
    assert(rh.length > 0, "some substitution");
    assert(rh.every((n) => typeof n.why === "string" && n.why.length > 10));
    const bars = [...new Set(rh.map((n) => barIndex(r.downbeats, n.t)))].sort((a, b) => a - b);
    for (let k = 1; k < bars.length; k++) assert(bars[k] - bars[k - 1] >= 4, `bars ${bars}`);
    for (const b of bars) assert(cadence(b + 1), `bar ${b} is not before a cadence`);
    assert(Array.isArray(c.reharms) && c.reharms.length === bars.length);
    assert(A.check(c.notes, { level: 2, pedal: c.pedal }).playable);
  }
  assertEquals(real(A.cover(r, { style: "romantic-jazz", level: 2, reharm: 0 }).notes).filter((n) => n.role === "reharm").length, 0);
  // level 1 never reharmonises
  assertEquals(A.cover(r, { style: "romantic-jazz", level: 1, arc: false, reharm: 2 }).reharms.length, 0);
});

Deno.test("12c arc: A A′ A″ grows", () => {
  const r = fixture();
  r.sections = r.sections.map((s, i) => ({ ...s, label: ["A", "A′", "A″"][i] }));
  for (const style of ["western", "romantic-jazz"]) {
    const ns = real(A.cover(r, { style, arc: true }).notes);
    const m = r.sections.map((s) => ns.filter((n) => n.t >= s.t - 1e-6 && n.t < s.t + s.d - 1e-6).length / 8);
    assert(m[0] < m[1] && m[1] < m[2], `${style}: ${m.join(" < ")}`);
  }
  // romantic-jazz grows by default; a fixed level locks it
  const c = A.cover(r, { style: "romantic-jazz" });
  assertEquals(c.sections.map((s) => s.level), [1, 2, 3]);
  assertEquals(A.cover(r, { style: "romantic-jazz", level: 2 }).sections.map((s) => s.level), [2, 2, 2]);
});

const ALBERTI = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5].map((f, i) => ({ beat_frac: f, chord_tone: [0, 2, 1, 2][i % 4], octave: 0 }));
const BLOCK = [0, 2].flatMap((f) => [{ beat_frac: f, chord_tone: 0, octave: 0 }, { beat_frac: f, chord_tone: 2, octave: 0 }, { beat_frac: f, chord_tone: 0, octave: 1 }]);
const preset = (share) => ({
  name: "test", notes_per_beat: { r: 1, l: 2 }, lh_low: 48, lh_span: 7, arpeggio_share: share,
  lh_templates: [ALBERTI, BLOCK], extensions: { add9: 0.2, maj7: 0.3, m9: 0.1, "6/9": 0 }, pedal_per_bar: 1,
});

Deno.test("12c preset: arpeggio share follows the preset", () => {
  const r = fixture();
  for (const share of [0.1, 0.5, 0.9]) {
    const c = A.cover(r, { style: preset(share), level: 2 });
    const st = A.stats(c.notes, r);
    assert(Math.abs(st.arpeggio_share - share) <= 0.15, `${share} -> ${st.arpeggio_share}`);
    assert(A.check(c.notes, { level: 2, pedal: c.pedal }).playable);
    assertEquals(c.style, "test");
  }
  // the Alberti template is played as root-5-3-5 in eighths
  const c = A.cover(r, { style: preset(1), level: 2 });
  const bar0 = perBar(hand(c.notes, "l"), r.downbeats)[0].sort((a, b) => a.t - b.t);
  assertEquals(bar0.slice(0, 4).map((n) => mod12(n.p)), [0, 7, 4, 7]);
  assert(Math.abs(bar0[1].t - bar0[0].t - 0.3) < 1e-6);
});

Deno.test("12c check: span counts notes held at once; pedalled arpeggios up to 24", () => {
  const n = (t, p) => ({ t, d: 2, p, a: 0.5, h: "l", role: "harmony" });
  const arp = [n(0, 36), n(0.3, 43), n(0.6, 48), n(0.9, 52), n(1.2, 55)];   // 19 semitones, one at a time
  const pedal = [{ t: 0, type: "pedal", on: true }, { t: 2, type: "pedal", on: false }];
  assert(A.check(arp, { level: 2, pedal }).playable);
  assert(A.check([...arp, ...pedal], { level: 2 }).playable, "pedal events inside notes");
  assert(!A.check([n(0, 36), n(0.01, 52)], { level: 2 }).playable, "within 30 ms counts as held");
  const wide = [n(0, 36), n(0.3, 48), n(0.6, 55), n(0.9, 61 - 1), n(1.2, 36 + 25 - 1)];
  assert(A.check(wide, { level: 2, pedal }).playable);                     // 60 - 36 = 24
  const tooWide = [{ ...n(0, 36), p: 34 }, n(0.3, 48), n(0.6, 60)];         // also out of range
  assert(!A.check(tooWide, { level: 2, pedal }).playable);
  const p26 = A.check([n(0, 36), n(0.3, 48), n(0.6, 62)], { level: 2, pedal });
  assert(!p26.playable && p26.problems.some((x) => /pedal/.test(x)), p26.problems.join());
});
