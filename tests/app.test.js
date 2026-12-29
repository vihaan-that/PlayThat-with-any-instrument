// The pure helpers of app.js: what a key does, what sounds for a listening choice, what the top bar claims.
import "../song-core.js";
import "../spectral.js";
import "../app.js";
import { assert, assertEquals } from "jsr:@std/assert";
const P = globalThis.PlayThat._pure;

Deno.test("parseMeterLabel reads simple and compound meters and refuses nonsense", () => {
  assertEquals(P.parseMeterLabel("4/4"), { beats_per_bar: 4, compound: false, label: "4/4", conf: 1 });
  assertEquals(P.parseMeterLabel(" 9 / 8 "), { beats_per_bar: 3, compound: true, label: "9/8", conf: 1 });
  assertEquals(P.parseMeterLabel("7/8").compound, false);
  assertEquals(P.parseMeterLabel("3/8").compound, false);
  for (const bad of ["", "4/3", "0/4", "waltz", null]) assertEquals(P.parseMeterLabel(bad), null);
});

Deno.test("keyAction: shortcuts work on the page and stay out of text fields", () => {
  const ctx = { song: true, view: "listen" };
  assertEquals(P.keyAction(" ", ctx), "toggle");
  assertEquals(P.keyAction("ArrowLeft", ctx), "back");
  assertEquals(P.keyAction("ArrowRight", { ...ctx, slider: true }), null);
  assertEquals(P.keyAction("1", ctx), "layer:v");
  assertEquals(P.keyAction("5", ctx), "layer:h");
  assertEquals(P.keyAction("z", ctx), "zoom");
  assertEquals(P.keyAction("z", { ...ctx, view: "sing" }), null);
  assertEquals(P.keyAction("K", ctx), "keys");
  assertEquals(P.keyAction(" ", { ...ctx, typing: true }), null);
  assertEquals(P.keyAction(" ", { ...ctx, widget: true }), null);
  assertEquals(P.keyAction(" ", { ...ctx, song: false }), null);
  assertEquals(P.keyAction("Escape", { ...ctx, typing: true }), "close");
});

Deno.test("keyAction: the letters belong to the on-screen keyboard while practising", () => {
  for (const k of ["k", "z"]) assertEquals(P.keyAction(k, { song: true, view: "play", piano: true }), null);
});

Deno.test("auditionPlan uses separated stems when there are some", () => {
  const stems = ["vocals", "bass", "drums", "other"], layers = ["melody", "bass"];
  assertEquals(P.auditionPlan("song", false, stems, layers, true), { media: 1, gains: null, notes: [], flow: false });
  assertEquals(P.auditionPlan("vocals", false, stems, layers, true).gains, { vocals: 1 });
  const along = P.auditionPlan("bass", true, stems, layers, true);
  assertEquals([along.media, Object.keys(along.gains)], [0.3, ["bass"]]);
  assertEquals(along.media + along.gains.bass, 1);
  assertEquals(P.auditionPlan("rest", false, stems, layers, true).gains, { bass: 1, drums: 1, other: 1 });
});

Deno.test("auditionPlan falls back to the written notes, so no choice is silent", () => {
  const layers = ["melody", "bass", "acoustic_guitar"];
  assertEquals(P.auditionPlan("song", false, [], layers, false).notes.length, 3);
  assertEquals(P.auditionPlan("bass", false, [], layers, true), { media: 0, gains: null, notes: [["bass", 1]], flow: false });
  assertEquals(P.auditionPlan("bass", true, [], layers, true).media, 0.45);
  assertEquals(P.auditionPlan("vocals", true, [], layers, false).notes, [["melody", 1], ["bass", 0.3], ["acoustic_guitar", 0.3]]);
  assertEquals(P.auditionPlan("flow", false, [], layers, true), { media: 0, gains: null, notes: [], flow: true });
  assertEquals(P.auditionPlan("flow", true, [], layers, true).media, 1);
});

Deno.test("factChips says 'probably' when unsure and drops it once the user decides", () => {
  const song = { key: "A minor", key_confidence: 0.4, tonic_hz: 446.9, tuning_cents: 27, tempo: 80.4, meter: { label: "6/8", conf: 0.9 }, overridden: [] };
  const text = (v) => P.factChips(v).map((c) => c.text);
  assertEquals(text(song), ["probably A minor", "home A = 446.9 Hz", "27¢ sharp", "80 bpm", "6/8"]);
  const own = P.factChips({ ...song, overridden: ["key"] })[0];
  assertEquals(own.text, "A minor");
  assertEquals(text({ ...song, key: "D minor", overridden: ["key"] })[1], "27¢ sharp");   // 446.9 Hz is not a D
  assert(own.mine && !own.soft);
});

Deno.test("titles lose their file extension, clocks count from zero", () => {
  assertEquals(P.pretty("Hotel California.m4a"), "Hotel California");
  assertEquals(P.pretty("Mr. Brightside"), "Mr. Brightside");
  assertEquals(P.clock(-3), "0:00");
  assertEquals(P.clock(125.9), "2:05");
});

Deno.test("matchNote lets a step with the same note in both hands be finished", () => {
  const step = [43, 79];   // G2 and G5
  assertEquals(P.matchNote(79, step, new Set(), true), 79);
  assertEquals(P.matchNote(43, step, new Set([79]), true), 43);
  assertEquals(P.matchNote(67, step, new Set([43]), true), 79);   // any G will do for the one still missing
  assertEquals(P.matchNote(67, step, new Set(), false), undefined);
  assertEquals(P.matchNote(60, step, new Set(), true), undefined);
});

Deno.test("chordBed voices every chord with its bass, and skips silence", () => {
  const bed = P.chordBed([{ t: 0, d: 2, name: "C" }, { t: 2, d: 2, name: "N" }, { t: 4, d: 2, name: "Am/C" }]);
  assertEquals(bed.filter((n) => n.t === 0).map((n) => n.p), [36, 48, 52, 55]);
  assertEquals(bed.filter((n) => n.t === 4).map((n) => n.p), [36, 57, 60, 64]);
  assertEquals(bed.length, 8);
});
