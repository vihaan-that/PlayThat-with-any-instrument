import "../song-core.js";
import "../timeline.js";
import { assertEquals, assert, assertAlmostEquals } from "jsr:@std/assert";
const P = globalThis.Timeline._pure;
const fixture = () => JSON.parse(Deno.readTextFileSync(new URL("./fixtures/song_aba.json", import.meta.url)));

Deno.test("time <-> x mapping round-trips", () => {
  const v = { t0: 10, pps: 40, x0: 176 };
  assertEquals(P.timeToX(10, v), 176);
  assertEquals(P.timeToX(11, v), 216);
  assertAlmostEquals(P.xToTime(P.timeToX(13.37, v), v), 13.37, 1e-9);
});

Deno.test("clampView keeps the song in range and limits zoom", () => {
  const v = P.clampView({ t0: -50, pps: 0, x0: 176 }, 60, 600);
  assertEquals(v.pps, 10);              // whole song fits
  assertEquals(v.t0, -0.5);
  const z = P.clampView({ t0: 1000, pps: 9999, x0: 176 }, 60, 600);
  assertEquals(z.pps, 400);
  assert(z.t0 <= 60);
});

Deno.test("zoomAt keeps the time under the cursor fixed", () => {
  const v = P.clampView({ t0: 5, pps: 20, x0: 176 }, 100, 600);
  const t = P.xToTime(400, v);
  const z = P.zoomAt(v, 2, 400, 100, 600);
  assertEquals(z.pps, 40);
  assertAlmostEquals(P.xToTime(400, z), t, 1e-9);
});

Deno.test("visibleItems culls to the window, including long notes that started earlier", () => {
  const notes = [];
  for (let i = 0; i < 1000; i++) notes.push({ t: i, d: 0.5, p: 60 });
  notes.splice(10, 0, { t: 9.9, d: 8, p: 40 });          // long note, keep sorted
  notes.sort((a, b) => a.t - b.t);
  const vis = P.visibleItems(notes, 500, 510, P.maxDur(notes));
  assertEquals(vis.length, 11 + 0);
  assert(vis.every((n) => n.t + n.d >= 500 && n.t <= 510));
  const vis2 = P.visibleItems(notes, 12, 13, P.maxDur(notes));
  assert(vis2.some((n) => n.p === 40), "long note overlapping the window is kept");
  assertEquals(P.visibleItems([], 0, 1, 0), []);
});

Deno.test("degreeColor: 7 distinct colours per theme, out-of-key grey", () => {
  for (const dark of [false, true]) {
    const cs = [1, 2, 3, 4, 5, 6, 7].map((d) => P.degreeColor(d, dark));
    assertEquals(new Set(cs).size, 7);
    assert(!cs.includes(P.degreeColor(null, dark)));
  }
  assert(P.degreeColor(1, true) !== P.degreeColor(1, false));
});

Deno.test("pickerContents: diatonic first, then the rest of the 24", () => {
  const c = P.pickerContents("C major");
  assertEquals(c.diatonic, ["C", "Dm", "Em", "F", "G", "Am", "Bdim"]);
  assertEquals(c.all.length, 25);       // 24 major/minor triads + the diminished vii
  assertEquals(c.all.slice(0, 7), c.diatonic);
  assertEquals(new Set(c.all).size, c.all.length);
  assert(c.others.includes("Bm") && c.others.includes("F#"));
  const a = P.pickerContents("A minor");
  assertEquals(a.diatonic, ["Am", "Bdim", "C", "Dm", "Em", "F", "G"]);
  const f = P.pickerContents("F major");
  assertEquals(f.diatonic.slice(0, 4), ["F", "Gm", "Am", "Bb"]);
});

Deno.test("degreePos orders pitches diatonically", () => {
  assertEquals(P.degreePos(60, "C major"), 35);
  assertEquals(P.degreePos(62, "C major") - P.degreePos(60, "C major"), 1);
  assertEquals(P.degreePos(72, "C major") - P.degreePos(60, "C major"), 7);
  assertEquals(P.degreePos(61, "C major"), P.degreePos(60, "C major") + 0.5);
  assertEquals(P.degreePos(69, "A minor") % 7, 0);
});

Deno.test("barAt / sectionAt on the fixture", () => {
  const r = fixture(), bars = globalThis.SongCore.bars(r);
  assertEquals(P.barAt(bars, 0.3), 0);
  assertEquals(P.barAt(bars, 2.8), 1);
  assertEquals(P.barAt(bars, 0.0), -1);
  assertEquals(P.sectionAt(r.sections, 20).label, "B");
  assertEquals(P.sectionAt(r.sections, 1000), null);
});

Deno.test("lyricLayout never overlaps words when zoomed out", () => {
  const words = Array.from({ length: 40 }, (_, i) => ({ t: i * 0.25, d: 0.2, w: "word" + i }));
  const v = { t0: 0, pps: 10, x0: 176 };          // 2.5 px between word starts
  const measure = (s) => s.length * 6;
  const out = P.lyricLayout(words, v, 800, measure);
  assert(out.length > 0 && out.length < words.length);
  for (let i = 1; i < out.length; i++) assert(out[i].x >= out[i - 1].x + measure(out[i - 1].text) + 4, "overlap at " + i);
  for (const o of out) assert(o.x + measure(o.text) <= 800);
  // zoomed in: every word fits and is drawn whole
  const wide = P.lyricLayout(words.slice(0, 4), { t0: 0, pps: 400, x0: 176 }, 2000, measure);
  assertEquals(wide.map((o) => o.text), ["word0", "word1", "word2", "word3"]);
  // a squeezed word is ellipsized, not skipped, when there is room for part of it
  const two = P.lyricLayout([{ t: 0, w: "everything" }, { t: 0.1, w: "next" }], { t0: 0, pps: 300, x0: 0 }, 1000, measure);
  assert(two[0].text.endsWith("…") && two[0].text.length < "everything".length + 1);
  assertEquals(two[1].text, "next");
});
