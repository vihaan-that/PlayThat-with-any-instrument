import "../song-core.js";
import "../difficulty.js";
import "../instruments.js";   // notate() for the harmonica bend count
import { assertEquals, assert } from "jsr:@std/assert";
const D = globalThis.Difficulty;

// hand-made notes: {t,d,p,h}
const seq = (n, dt, f, h = "r") => Array.from({ length: n }, (_, i) => ({ t: i * dt, d: dt * 0.9, p: f(i), a: 0.8, h }));

Deno.test("empty arrangement scores 0 for every target", () => {
  for (const t of ["keyboard", "guitar", "bansuri", "harmonica", "voice"]) {
    const r = D.score([], t);
    assertEquals(r.score, 0, t);
    assert(r.parts && typeof r.parts === "object");
  }
  assertEquals(D.score({ notes: [], chords: [] }, "guitar").score, 0);
});

Deno.test("keyboard: easy < medium < hard, parts normalised by caps", () => {
  const easy = seq(16, 1, (i) => 60 + [0, 2, 4, 5][i % 4]);
  const med = [...seq(48, 0.33, (i) => 60 + [0, 2, 4, 5, 7][i % 5]),
    ...[0, 1, 2, 3, 4].flatMap((b) => [48, 55, 60].map((p) => ({ t: b * 3.2, d: 3, p, a: 0.6, h: "l" })))];
  const hard = [...seq(160, 0.1, (i) => 60 + ((i * 7) % 24)),
    ...seq(80, 0.2, (i) => 36 + ((i * 5) % 20), "l"),
    ...seq(80, 0.2, (i) => 48 + ((i * 5) % 20), "l")];
  const a = D.score(easy, "keyboard"), b = D.score(med, "keyboard"), c = D.score(hard, "keyboard");
  assert(a.score < b.score && b.score < c.score, `${a.score} ${b.score} ${c.score}`);
  for (const r of [a, b, c]) {
    assert(r.score >= 0 && r.score <= 100);
    for (const v of Object.values(r.parts)) assert(v >= 0 && v <= 1, JSON.stringify(r.parts));
  }
  // caps: 8 notes/s/hand, polyphony 4, 24 semitones/s
  const sat = D.score(seq(400, 0.05, (i) => 60 + ((i % 2) * 40)), "keyboard");   // 20 notes/s, huge leaps
  assertEquals(sat.parts.nps, 1);
  assertEquals(sat.parts.displacement, 1);
});

Deno.test("keyboard polyphony cap is 4", () => {
  const chord = (n) => Array.from({ length: n }, (_, i) => ({ t: 0, d: 1, p: 60 + i * 2, h: "r" }));
  assertEquals(D.score(chord(2), "keyboard").parts.polyphony, 0.5);
  assertEquals(D.score(chord(8), "keyboard").parts.polyphony, 1);
});

Deno.test("guitar: easy < medium < hard", () => {
  const ch = (names, d) => names.map((name, i) => ({ t: i * d, d, name }));
  const easy = { notes: [], chords: ch(["G", "C", "G", "C"], 4), barSec: 2 };
  const med = { notes: [], chords: ch(["G", "Em", "C", "D", "G", "Em", "F", "D"], 2), barSec: 2 };
  const hard = { notes: [], chords: ch(["F", "Bm", "Bb", "F#m", "B", "Gm", "F", "Bb", "C#m", "F", "Bm", "Bb"], 1), barSec: 2 };
  const a = D.score(easy, "guitar"), b = D.score(med, "guitar"), c = D.score(hard, "guitar");
  assert(a.score < b.score && b.score < c.score, `${a.score} ${b.score} ${c.score}`);
  assert("changes" in c.parts && "barre" in c.parts && "stretch" in c.parts);
});

Deno.test("bansuri: half-holes per minute (cap 20)", () => {
  const easy = seq(12, 1, (i) => 60 + [0, 2, 4, 5][i % 4]);
  const med = seq(40, 0.6, (i) => 60 + [0, 1, 4, 6, 7][i % 5]);
  const hard = seq(80, 0.4, (i) => 60 + [1, 3, 6, 8, 10, 0, 11][i % 7] + (i % 3) * 5);
  const a = D.score(easy, "bansuri"), b = D.score(med, "bansuri"), c = D.score(hard, "bansuri");
  assert(a.score < b.score && b.score < c.score, `${a.score} ${b.score} ${c.score}`);
  assertEquals(a.parts.halfHoles, 0);
  assertEquals(c.parts.halfHoles, 1);
});

Deno.test("harmonica: bends per minute (cap 20)", () => {
  const easy = seq(12, 1, (i) => [60, 64, 67, 72][i % 4]);
  const med = seq(40, 0.6, (i) => [60, 64, 70, 67, 66][i % 5]);   // some bends
  const hard = seq(80, 0.4, (i) => [61, 66, 65, 69, 68, 70][i % 6] + (i % 2) * 12);
  const a = D.score(easy, "harmonica"), b = D.score(med, "harmonica"), c = D.score(hard, "harmonica");
  assert(a.score < b.score && b.score < c.score, `${a.score} ${b.score} ${c.score}`);
  assertEquals(a.parts.bends, 0);
  assertEquals(c.parts.bends, 1);
});

Deno.test("voice: range and leaps", () => {
  const easy = seq(12, 1, (i) => 60 + [0, 2, 4, 2][i % 4]);
  const med = seq(30, 0.5, (i) => 57 + [0, 4, 7, 2, 9, 5][i % 6]);
  const hard = seq(60, 0.3, (i) => 48 + [0, 12, 5, 19, 2, 14][i % 6]);
  const a = D.score(easy, "voice"), b = D.score(med, "voice"), c = D.score(hard, "voice");
  assert(a.score < b.score && b.score < c.score, `${a.score} ${b.score} ${c.score}`);
});

Deno.test("level presets map to 20/50/80", () => {
  assertEquals(D.levelToScore, { 1: 20, 2: 50, 3: 80 });
  assertEquals(D.scoreToLevel(10), 1);
  assertEquals(D.scoreToLevel(55), 2);
  assertEquals(D.scoreToLevel(95), 3);
});
