import "../song-core.js";
import "../spectral.js";
import { assert, assertEquals, assertAlmostEquals } from "jsr:@std/assert";

const P = globalThis.SpectralView._pure;
const fixture = () => JSON.parse(Deno.readTextFileSync(new URL("./fixtures/song_aba.json", import.meta.url)));

Deno.test("nice formats sharps and flats", () => {
  assertEquals(P.nice("F#m7"), "F♯m7");
  assertEquals(P.nice("Bb"), "B♭");
  assertEquals(P.nice("bIII"), "♭III");
  assertEquals(P.nice("C#"), "C♯");
});

Deno.test("clock formats minutes and padded seconds", () => {
  assertEquals(P.clock(0), "0:00");
  assertEquals(P.clock(65.9), "1:05");
  assertEquals(P.clock(-4), "0:00");
});

Deno.test("chordNotes spells triads, sevenths and power chords", () => {
  assertEquals(P.chordNotes("C"), "C E G");
  assertEquals(P.chordNotes("Am"), "A C E");
  assertEquals(P.chordNotes("E5"), "E B");
  assertEquals(P.chordNotes("G7"), "G B D F");
  assertEquals(P.chordNotes("Cmaj7"), "C E G B");
  assertEquals(P.chordNotes("F#m"), "F♯ A C♯");
});

Deno.test("tuningSemis, tonicPc and homeName read result-v2 metadata", () => {
  const res = { key: "F# minor", tuning_cents: -27 };
  assertAlmostEquals(P.tuningSemis(res), -0.27, 1e-6);
  assertEquals(P.tonicPc(res), 6);
  assertEquals(P.homeName(res), "F#");
  assertEquals(P.tonicPc({ tonic_hz: 261.63 }), 0);
});

Deno.test("chordListForView switches heard, combined and suggested cleanly", () => {
  const res = {
    chords: [{ t: 0, d: 4, name: "C", source: "home" }],
    suggested_chords: [{ t: 2, d: 2, name: "Am", source: "suggested" }],
    combined_chords: [
      { t: 0, d: 2, name: "C", source: "home" },
      { t: 2, d: 2, name: "Am", source: "suggested" },
    ],
  };
  assertEquals(P.chordListForView(res, "heard").length, 1);
  assertEquals(P.chordListForView(res, "suggested")[0].name, "Am");
  assertEquals(P.chordListForView(res, "combined").length, 2);
  assert(P.hasSuggested(res));
  assert(P.hasCombined(res));
  assertEquals(P.hasSuggested({ chords: res.chords }), false);
  // fallback when combined_chords is absent
  assertEquals(P.chordListForView({ chords: res.chords }, "combined").length, 1);
});

Deno.test("computeDuration and pitchBounds work on song_aba fixture", () => {
  const res = fixture();
  const T = P.computeDuration(res);
  assert(T >= 40, `expected duration >= 40, got ${T}`);
  const b = P.pitchBounds(res);
  assert(b.lo <= 36 && b.hi >= 72);
});

Deno.test("notesToCurve converts sparse notes to a 25 fps pitch + loudness curve", () => {
  const c = P.notesToCurve([{ t: 0.2, d: 0.4, p: 60, a: 0.8 }], 1.0, 25, 0.25);
  assertEquals(c.fps, 25);
  assertEquals(c.pitch[0], null);
  assertAlmostEquals(c.pitch[8], 60.25, 1e-6);
  assertAlmostEquals(c.loud[8], 0.8, 1e-6);
});

Deno.test("formatFacts reports key, tuning, tempo, meter and bass note cleanly", () => {
  const s = P.formatFacts({
    key: "F# minor",
    tonic_hz: 185.0,
    tuning_cents: -20,
    tempo: 92.4,
    meter: { label: "4/4" },
    layers: { bass: { drum: true, notes: [{ t: 0, d: 1, p: 42 }] } },
  });
  assert(s.includes("F♯ minor"));
  assert(s.includes("185 Hz"));
  assert(s.includes("tuned 20¢ flat"));
  assert(s.includes("92 bpm"));
  assert(s.includes("4/4"));
  assert(s.includes("drum"));
});

Deno.test("degreeOf and chordSource fall back cleanly on old results", () => {
  assertEquals(P.degreeOf({ p: 63 }, { key: "C minor" }), "b3");
  assertEquals(P.degreeOf({ p: 67, deg: "5" }, { key: "C major" }), "5");
  assertEquals(P.chordSource({ name: "C" }), "heard");
  assertEquals(P.chordSource({ name: "Am", source: "suggested" }), "suggested");
});
