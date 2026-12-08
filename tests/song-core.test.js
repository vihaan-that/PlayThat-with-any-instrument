import "../song-core.js";
import { assertEquals, assert, assertNotEquals } from "jsr:@std/assert";
const S = globalThis.SongCore;
const fixture = () => JSON.parse(Deno.readTextFileSync(new URL("./fixtures/song_aba.json", import.meta.url)));

Deno.test("roman matches tests/metrics.py", () => {
  const cases = [["G","C major","V"],["Am","C major","vi"],["Bb","F major","IV"],["C7","C major","I7"],
    ["Cmaj7","C major","Imaj7"],["Am7","C major","vi7"],["Csus4","C major","Isus4"],["E5","C major","III5"],
    ["C/E","C major","I"],["Bdim","C major","vii°"],["Bb","C major","bVII"],["F#m","A major","vi"],
    ["Dm","A minor","iv"],["A:min","C major","vi"],["Bm7b5","C major","viiø7"],["N","C major","N"],
    ["Bdim7","C major","vii°7"],["C#","A minor","#III"]];
  for (const [n,k,r] of cases) assertEquals(S.roman(n,k), r, `${n} in ${k}`);
});

Deno.test("transposeChord", () => {
  assertEquals(S.transposeChord("Bb", 2), "C");
  assertEquals(S.transposeChord("F#m", 1), "Gm");
  assertEquals(S.transposeChord("C", -1, "F major"), "B");
  assertEquals(S.transposeChord("C", 3, "C major"), "Eb");   // target Eb major: flats
  assertEquals(S.transposeChord("C/E", 2), "D/F#");
  assertEquals(S.transposeChord("N", 2), "N");
});

Deno.test("scaleDegree", () => {
  assertEquals(S.scaleDegree(64, "C major"), { deg: 3, inKey: true });
  assertEquals(S.scaleDegree(66, "C major"), { deg: null, inKey: false });
  assertEquals(S.scaleDegree(69, "A minor").deg, 1);
});

Deno.test("normalizeResult old shape", () => {
  const old = { layers: { melody: { notes: [{t:0,d:1,p:60,a:.8},{t:1,d:1,p:64,a:.8},{t:2,d:1,p:67,a:.8}] } }, chords: [], beats: [0,.5,1,1.5,2,2.5,3,3.5,4], tempo: 120 };
  const r = S.normalizeResult(old);
  assertEquals(r.meter.beats_per_bar, 4);
  assertEquals(r.sections.length, 0);
  assertEquals(r.words.length, 0);
  assertEquals(r.lyrics, false);
  assertEquals(r.downbeats, [0, 2, 4]);
  assertEquals(r.key, "C major");
  assertEquals(S.normalizeResult({ ...old, meter: 3 }).meter.beats_per_bar, 3);
  assertEquals(S.normalizeResult({ ...old, meter: 3 }).downbeats, [0, 1.5, 3]);
  assert(!("meter" in old) && !("sections" in old), "input not mutated");
});

Deno.test("bars from fixture", () => {
  const b = S.bars(fixture());
  assertEquals(b.length, 24);
  assertEquals(b[0].chord, "C"); assertEquals(b[0].roman, "I");
  assertEquals(b[1].chord, "G"); assertEquals(b[2].roman, "vi");
  assert(Math.abs(b[0].d - 2.4) < 1e-9);
});

const bar = (t, chord) => ({ t, d: 2.4, chord, roman: "" });
Deno.test("leftHand bass-chord 4/4", () => {
  const n = S.leftHand([bar(0, "C")], "bass-chord", 4);
  const at = (t) => n.filter(x => Math.abs(x.t - t) < 1e-6);
  assertEquals(at(0).length, 1); assertEquals(at(0)[0].p, 36);
  for (const t of [0.6, 1.2, 1.8]) assertEquals(at(t).map(x => x.p % 12).sort((a,b)=>a-b), [0, 4, 7]);
  assert(n.every(x => x.h === "l"));
});
Deno.test("leftHand block 3/4", () => {
  const bars = [{ t: 0, d: 1.8, chord: "Am" }, { t: 1.8, d: 1.8, chord: "F" }];
  const n = S.leftHand(bars, "block", 3);
  assertEquals(new Set(n.map(x => x.t)).size, 2);
  assertEquals(n.filter(x => x.t === 0).map(x => x.p % 12).sort((a,b)=>a-b), [0, 4, 9]);
});
Deno.test("leftHand broken and N", () => {
  const n = S.leftHand([bar(0, "C"), bar(2.4, "N")], "broken", { beats_per_bar: 4 });
  assertEquals(n.length, 8);
  assertEquals(S.leftHand([bar(0, "N")], "block", 4), []);
});

Deno.test("arrangement", () => {
  const r = fixture();
  const a = S.arrangement(r, { style: "block", transpose: 2, chordEdits: { 0: "Dm" } });
  const mel = a.filter(n => n.h === "r"), lh = a.filter(n => n.h === "l");
  assertEquals(mel.length, r.layers.melody.notes.length);
  assertEquals(mel[0].p, r.layers.melody.notes[0].p + 2);
  assertEquals(lh.filter(n => n.t === 0.3).map(n => n.p % 12).sort((a,b)=>a-b), [4,7,11]); // Dm+2 = Em
  assert(a.every((n, i) => i === 0 || a[i-1].t <= n.t));
});

Deno.test("toMidi", () => {
  const notes = [{ t: 0, d: .5, p: 60, a: .8, h: "r" }, { t: 0, d: 1, p: 36, a: .6, h: "l" }];
  const m = S.toMidi(notes, 100, 4);
  assert(m instanceof Uint8Array);
  assertEquals(new TextDecoder().decode(m.slice(0, 4)), "MThd");
  const dv = new DataView(m.buffer, m.byteOffset);
  assertEquals(dv.getUint16(8), 1); assertEquals(dv.getUint16(10), 2); assertEquals(dv.getUint16(12), 480);
  const s = Array.from(m, b => String.fromCharCode(b)).join("");
  assertEquals(s.split("MTrk").length - 1, 2);
});

Deno.test("toMultitrackMidi", () => {
  const nt = [{ t: 0, d: .5, p: 60, a: .8 }, { t: .5, d: .5, p: 62 }];
  const tr = [
    { name: "melody", notes: nt, program: 73 },
    { name: "drums", notes: [{ t: 0, d: .1, p: 36 }], program: 0 },
    { name: "Cover RH", notes: nt, program: 0 },
  ];
  const m = S.toMultitrackMidi(tr, 120, { beats_per_bar: 2, compound: true, label: "6/8" });
  const dv = new DataView(m.buffer, m.byteOffset);
  assertEquals(new TextDecoder().decode(m.slice(0, 4)), "MThd");
  assertEquals(dv.getUint16(8), 1); assertEquals(dv.getUint16(10), 4); assertEquals(dv.getUint16(12), 480);
  // split into MTrk chunks
  const chunks = []; let o = 14;
  while (o < m.length) { const len = dv.getUint32(o + 4); chunks.push(m.slice(o + 8, o + 8 + len)); o += 8 + len; }
  assertEquals(chunks.length, 4); assertEquals(o, m.length);
  for (const c of chunks) assertEquals(Array.from(c.slice(-3)), [0xff, 0x2f, 0]);
  const hex = (c) => Array.from(c, (b) => b.toString(16).padStart(2, "0")).join("");
  assert(hex(chunks[0]).includes("ff5103" + "07a120")); // 120 bpm
  assert(hex(chunks[0]).includes("ff580406032408")); // 6/8
  assert(hex(chunks[1]).includes("ff0306" + "6d656c6f6479")); // track name "melody"
  assert(hex(chunks[1]).includes("c049")); // program 73 on channel 0
  assert(hex(chunks[2]).includes("99") && !hex(chunks[2]).includes("c9")); // drums on channel 10, no program change
  assert(hex(chunks[3]).includes("c1")); // next melodic channel is 1 (not 9)
});

Deno.test("singAlongModel", () => {
  const r = fixture();
  const m = S.singAlongModel(r, 1);
  assertEquals(m.notes[0].p, r.layers.melody.notes[0].p + 1);
  assertEquals(m.words.length, r.words.length);
  assert(m.words[0].note === 0 && m.lines.length === 1);
  const old = { layers: { melody: { notes: [{ t: 0, d: 1, p: 60, a: 1 }] } }, chords: [], beats: [], tempo: 100 };
  assertEquals(S.singAlongModel(old, 0).words.length, 0);
});

Deno.test("applyOverrides", () => {
  const r = fixture();
  assertEquals(S.applyOverrides(r, {}), fixture());
  const o = S.applyOverrides(r, { chords: { 3: "Dm" }, style: "folk" });
  const a = S.bars(r), b = S.bars(o);
  assertEquals(b[3].chord, "Dm");
  b.forEach((x, i) => { if (i !== 3) assertEquals(x.chord, a[i].chord); });
  assertEquals(o.style, "folk");
  assertEquals([...o.overridden].sort(), ["chords", "style"]);
  assertEquals(r.style, "western"); assertEquals(S.bars(r)[3].chord, "F"); // pure
  const m = S.applyOverrides(r, { melodyEdits: [{ op: "del", t: 0.3, p: 64 }, { op: "add", t: 70, d: 1, p: 72 }], vocal: { 1: "rap" }, meter: 3 });
  assertEquals(m.layers.melody.notes.length, r.layers.melody.notes.length);
  assertEquals(m.sections[1].vocal, "rap");
  assertEquals(m.meter.beats_per_bar, 3);
  assertNotEquals(m.downbeats.length, r.downbeats.length);
});
