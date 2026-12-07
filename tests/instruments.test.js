import "../song-core.js";
import "../difficulty.js";
import "../instruments.js";
import { assertEquals, assert, assertNotEquals } from "jsr:@std/assert";
const I = globalThis.Instruments;
const D = globalThis.Difficulty;
const fixture = () => JSON.parse(Deno.readTextFileSync(new URL("./fixtures/song_aba.json", import.meta.url)));

// ---- stub for the parallel agent's Arrange.cover (opts.level 1|2|3 -> {notes, sectionStyles})
globalThis.Arrange = {
  cover(res, opts = {}) {
    const level = opts.level || 2;
    const mel = res.layers.melody.notes.map((n) => ({ ...n, h: "r", role: "melody" }));
    const out = [...mel];
    const db = res.downbeats || [];
    db.forEach((t) => {
      const c = (res.chords || []).find((x) => x.t <= t + 0.05 && t + 0.05 < x.t + x.d);
      if (!c) return;
      const root = { C: 36, D: 38, E: 40, F: 41, G: 43, A: 45, B: 47 }[c.name[0]] || 36;
      out.push({ t, d: 2.2, p: root, a: 0.6, h: "l", role: "bass" });
      if (level >= 2) for (const iv of [7, 12, 16]) out.push({ t, d: 2.2, p: root + iv, a: 0.5, h: "l", role: "acc" });
      if (level >= 3) for (let k = 0; k < 8; k++) out.push({ t: t + k * 0.3, d: 0.25, p: root + 24 + (k % 3) * 4, a: 0.5, h: "r", role: "acc" });
    });
    return { notes: out, sectionStyles: [] };
  },
};

const text = (n, t, o) => I.notate(n, t, o).text;

Deno.test("profiles", () => {
  assertEquals(Object.keys(I.profiles).sort(), ["bansuri", "guitar", "harmonica", "keyboard", "voice"]);
  assertEquals(I.profiles.keyboard.range, [36, 96]);
  assertEquals(I.profiles.bansuri.range, [55, 79]);
  assertEquals(I.profiles.bansuri.sa, 0);
});

Deno.test("harmonica table is generated from the Richter layout", () => {
  const blow = [60, 64, 67, 72, 76, 79, 84, 88, 91, 96], draw = [62, 67, 71, 74, 77, 81, 83, 86, 89, 93];
  const t = I.harmonicaTable();
  for (let h = 1; h <= 10; h++) {
    assertEquals(t.find((e) => e.hole === h && e.action === "blow" && e.bend === 0).p, blow[h - 1]);
    assertEquals(t.find((e) => e.hole === h && e.action === "draw" && e.bend === 0).p, draw[h - 1]);
  }
  const bends = (a) => t.filter((e) => e.action === a && e.bend > 0).map((e) => `${e.hole}:${e.bend}:${e.p}`);
  assertEquals(bends("draw"), ["1:1:61", "2:1:66", "2:2:65", "3:1:70", "3:2:69", "3:3:68", "4:1:73", "6:1:80"]);
  assertEquals(bends("blow"), ["8:1:87", "9:1:90", "10:1:95", "10:2:94"]);
});

Deno.test("harmonica notate", () => {
  const cases = [[60, "1"], [62, "-1"], [71, "-3"], [70, "-3'"], [69, "-3''"], [68, "-3'''"], [61, "-1'"],
    [66, "-2'"], [65, "-2''"], [87, "8'"], [84, "7"]];
  for (const [p, s] of cases) assertEquals(text(p, "harmonica"), s, `pitch ${p}`);
  assert(["-2", "3"].includes(text(67, "harmonica")));
  const n = I.notate(70, "harmonica");
  assertEquals([n.hole, n.action, n.bend], [3, "draw", 1]);
  assertEquals(I.notate(75, "harmonica"), { playable: false, why: "needs overblow" });
});

Deno.test("bansuri notate: Sa = C", () => {
  const S = I.notate(60, "bansuri"), R = I.notate(62, "bansuri");
  assertEquals(S.sargam, "S");
  assertEquals(R.sargam, "R");
  assertEquals(S.octave, 0);
  assertEquals(S.holes.length, 6);
  const open = (h) => h.reduce((a, b) => a + b, 0);
  assertEquals(open(R.holes) - open(S.holes), 1);
  const cs = I.notate(61, "bansuri");
  assertEquals(cs.sargam, "r");
  assert(cs.holes.includes(0.5));
  assert(!S.holes.includes(0.5));
  assertEquals(I.notate(55, "bansuri").octave, -1);
  assertEquals(I.notate(72, "bansuri").octave, 1);
  assertEquals(I.notate(62, "bansuri", { sa: 2 }).sargam, "S");   // Sa is editable
});

Deno.test("keyboard notate", () => {
  assertEquals(I.notate(60, "keyboard").name, "C4");
  assertEquals(I.notate(61, "keyboard").name, "C#4");
  assertEquals(I.notate(61, "keyboard", { flats: true }).name, "Db4");
  assertEquals(I.notate(60, "keyboard").staffPos, 0);
  assertEquals(I.notate(64, "keyboard").staffPos, 2);
  assertEquals(I.notate(72, "keyboard").staffPos, 7);
});

Deno.test("guitar notate: lowest-cost fingering, open strings preferred", () => {
  const e2 = I.notate(40, "guitar"), a2 = I.notate(45, "guitar");
  assertEquals([e2.string, e2.fret], [6, 0]);
  assertEquals([a2.string, a2.fret], [5, 0]);
  const g3 = I.notate(55, "guitar");
  assertEquals([g3.string, g3.fret], [3, 0]);
  const f = I.notate(67, "guitar", { prev: { string: 2, fret: 8 } });   // G4: B string fret 8 vs high-E fret 3
  assertEquals(f.string, 2);
  const c = I.notate(52, "guitar", { capo: 2 });   // E3 on the D string is fret 2 = the capo = "open"
  assertEquals(c.fret, 0);
  assertEquals(c.string, 4);
  assertEquals(I.notate(30, "guitar").playable, false);
});

Deno.test("guitar tab sequence uses lowest total cost", () => {
  const t = I.tab([64, 59, 55, 59, 64]);
  assertEquals(t.map((x) => x.fret), [0, 0, 0, 0, 0]);
  assertEquals(t.map((x) => x.string), [1, 2, 3, 2, 1]);
});

const mel = (ps, dt = 0.5) => ps.map((p, i) => ({ t: i * dt, d: dt * 0.9, p, a: 0.8 }));
const eMajor = mel([64, 66, 68, 69, 71, 73, 75, 76, 75, 73, 71, 69, 68, 66, 64]);

Deno.test("fit: E major melody on the C harmonica", () => {
  const r = I.fit(eMajor, [], "harmonica", { key: "E major" });
  assertEquals(r.length, 3);
  const top = r[0];
  assert(top.shift === -4 || top.shift === 3, `top shift ${top.shift}`);
  assert(/bend/.test(top.why), top.why);
  assert(top.score >= r[1].score && r[1].score >= r[2].score);
});

Deno.test("fit keeps 100% in range when possible, else marks folded notes", () => {
  const r = I.fit(eMajor, [], "bansuri", { key: "E major" });
  assertEquals(r[0].inRange, 1);
  assertEquals(r[0].folded, 0);
  const wide = mel([52, 60, 64, 70, 82, 55]);   // 30 semitones: cannot fit G3-G5
  const w = I.fit(wide, [], "bansuri", { key: "C major" });
  assert(w[0].folded > 0 && w[0].inRange < 1);
  assert(/fold/.test(w[0].why), w[0].why);
  const folded = I.foldToRange(wide.map((n) => n.p), [55, 79]);
  assertEquals(folded.length, wide.length);
  assert(folded.every((x) => x.p >= 55 && x.p <= 79));
  assert(folded.some((x) => x.folded));
});

Deno.test("fit: guitar chooses capo or key for chords", () => {
  const ch = (names) => names.map((name, i) => ({ t: i * 2, d: 2, name }));
  const g = I.fit([], ch(["G", "Em", "C", "D"]), "guitar", { key: "G major" });
  assertEquals([g[0].shift, g[0].capo], [0, 0]);
  assertEquals(g[0].shapes, ["G", "Em", "C", "D"]);
  assertEquals(g[0].openShare, 1);
  const f = I.fit([], ch(["F", "Dm", "Bb", "C"]), "guitar", { key: "F major" });
  const top = f[0];
  assert((top.capo === 3 && top.shift === 0 && top.shapes.join(" ") === "D Bm G A")
    || (top.capo === 0 && top.shift === 0 && top.why.length > 0), JSON.stringify(top));
  assertEquals(f.length, 3);
});

Deno.test("beatbox by spectral centroid", () => {
  const r = I.beatbox([{ t: 0, centroid: 120 }, { t: 0.5, centroid: 1200 }, { t: 1, centroid: 9000 }, { t: 1.5, centroid: 2600 }]);
  assertEquals(r.map((x) => x.syl), ["B", "K", "ts", "Pf"]);
  assertEquals(r[0].t, 0);
});

Deno.test("arrange keyboard delegates to Arrange.cover and clamps to 36-96", () => {
  const res = fixture();
  let seen = null;
  const orig = globalThis.Arrange.cover;
  globalThis.Arrange.cover = (r, o) => {
    seen = o;
    return { notes: [{ t: 0, d: 1, p: 20, a: 1, h: "l" }, { t: 1, d: 1, p: 110, a: 1, h: "r" }, { t: 2, d: 1, p: 60, a: 1, h: "r" }], sectionStyles: ["x"] };
  };
  const r = I.arrange(res, "keyboard", { level: 3 });
  globalThis.Arrange.cover = orig;
  assertEquals(seen.level, 3);
  assert(r.notes.every((n) => n.p >= 36 && n.p <= 96));
  assertEquals(r.notes.length, 3);
  assert(r.notes[0].folded && r.notes[1].folded && !r.notes[2].folded);
});

Deno.test("arrange guitar: chords+strum (1), arpeggio (2), melody+bass (3)", () => {
  const res = fixture();
  const g1 = I.arrange(res, "guitar", { level: 1 });
  assert(g1.chords.length > 0 && g1.strum.length > 0);
  assert(g1.chords[0].shape);
  assert(["D", "U"].includes(g1.strum[0].dir));
  const g2 = I.arrange(res, "guitar", { level: 2 });
  assert(g2.notes.length > 0 && g2.chords.length > 0);
  const g3 = I.arrange(res, "guitar", { level: 3 });
  assert(g3.notes.some((n) => n.role === "melody") && g3.notes.some((n) => n.role === "bass"));
  assert(g3.notes.every((n) => n.string >= 1 && n.fret >= 0));
  const cap = I.arrange(res, "guitar", { level: 1, capo: 2 });
  assertNotEquals(cap.chords[0].shape, g1.chords[0].shape);
});

Deno.test("arrange bansuri/harmonica/voice: melody only; flutebox adds beatbox", () => {
  const res = fixture();
  const b = I.arrange(res, "bansuri", { shift: 0 });
  assertEquals(b.notes.length, res.layers.melody.notes.length);
  assertEquals(b.beatbox, undefined);
  const drums = [{ t: 0.3, centroid: 100 }, { t: 0.9, centroid: 1100 }];
  const bf = I.arrange(res, "bansuri", { flutebox: true, drumOnsets: drums, shift: 0 });
  assertEquals(bf.beatbox.map((x) => x.syl), ["B", "K"]);
  const h = I.arrange(res, "harmonica", {});
  assert(h.notes.every((n) => I.notate(n.p, "harmonica").playable !== false || n.folded));
  const v = I.arrange(res, "voice", {});
  assert(v.notes.every((n) => n.p >= I.profiles.voice.range[0] && n.p <= I.profiles.voice.range[1]));
});

Deno.test("difficulty slider: measured score rises with d (keyboard)", () => {
  const res = fixture();
  const sc = [10, 40, 70, 95].map((d) => D.score(I.arrange(res, "keyboard", { difficulty: d }).notes, "keyboard").score);
  for (let i = 1; i < sc.length; i++) assert(sc[i] >= sc[i - 1], `scores ${sc}`);   // stub has 3 textures; strictness is checked with the real Arrange
});

Deno.test("difficulty slider picks the closest measured candidate", () => {
  const res = fixture();
  const cand = I.candidates(res, "keyboard", {});
  assert(cand.length >= 3);
  const d = 55;
  const r = I.arrange(res, "keyboard", { difficulty: d });
  const best = Math.min(...cand.map((c) => Math.abs(c.score - d)));
  assertEquals(Math.abs(r.score - d), best);
});

Deno.test("difficulty for other targets picks among the instrument's levels", () => {
  const res = fixture();
  for (const t of ["guitar", "bansuri", "harmonica", "voice"]) {
    const r = [20, 50, 80].map((d) => I.arrange(res, t, { difficulty: d, shift: 0 }));
    assertEquals(r.map((x) => x.level), [1, 2, 3]);
    const s = r.map((x) => x.score);
    assert(s[0] <= s[1] && s[1] <= s[2], `${t} ${s}`);
    assert(s[0] < s[2], `${t} ${s}`);
  }
});
