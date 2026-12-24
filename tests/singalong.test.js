import "../song-core.js";
import "../singalong.js";
import { assert, assertEquals } from "jsr:@std/assert";
const P = globalThis.SingAlong._pure;

function sine(hz, sr, n) {
  const b = new Float32Array(n);
  for (let i = 0; i < n; i++) b[i] = 0.5 * Math.sin((2 * Math.PI * hz * i) / sr);
  return b;
}

Deno.test("yin within 1 Hz on sines at 48 kHz", () => {
  for (const hz of [440, 523.25, 220, 196]) {
    const got = P.yin(sine(hz, 48000, 2048), 48000);
    assert(Math.abs(got - hz) <= 1, `${hz} -> ${got}`);
  }
});

Deno.test("yin returns 0 for silence", () => {
  assertEquals(P.yin(new Float32Array(2048), 48000), 0);
});

Deno.test("currentWordIndex at word boundaries", () => {
  const w = [{ t: 1, d: 0.4 }, { t: 2, d: 0.4 }, { t: 2.5, d: 0.4 }, { t: 10, d: 0.4 }];
  assertEquals(P.currentWordIndex(w, 0.99), -1);
  assertEquals(P.currentWordIndex(w, 1), 0);
  assertEquals(P.currentWordIndex(w, 1.99), 0);   // lit until the next word starts
  assertEquals(P.currentWordIndex(w, 2), 1);
  assertEquals(P.currentWordIndex(w, 2.5), 2);
  assertEquals(P.currentWordIndex(w, 5), -1);     // long gap: nothing lit
  assertEquals(P.currentWordIndex(w, 10), 3);
  assertEquals(P.currentWordIndex([], 3), -1);
});

Deno.test("laneY maps higher pitch to smaller y", () => {
  assertEquals(P.laneY(60, 60, 72, 100, 10), 90);
  assertEquals(P.laneY(72, 60, 72, 100, 10), 10);
  assertEquals(P.laneY(66, 60, 72, 100, 10), 50);
});

Deno.test("flowing harmony: home, its fifth and the sliding voice, also past the end", () => {
  const flow = { fps: 25, t: 0, home: 54, pitch: [57, 57.5, 58] };
  assertEquals(P.flowNotes(flow, 0, 0), [54, 61, 57]);
  assertEquals(P.flowNotes(flow, 0.04, 0.5), [54.5, 61.5, 58]);
  assertEquals(P.flowNotes(flow, 99, 0), [54, 61, 58]);
  assertEquals(P.flowNotes(flow, -1, 0), [54, 61, 57]);
});
