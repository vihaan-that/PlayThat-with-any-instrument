import "../student.js";
import { assertEquals, assertAlmostEquals } from "jsr:@std/assert";
const S = globalThis.Student;

Deno.test("tap tempo, and half or double speed still counts as feeling it", () => {
  assertAlmostEquals(S.tapTempo([0, 0.5, 1, 1.52, 2, 2.5]), 120, 1);
  assertEquals(S.tapTempo([0, 1]), null);
  assertEquals([76, 38, 150, 100].map((x) => S.sameFeel(x, 76)), ["same", "half", "double", "different"]);
});

Deno.test("late presses still match, one press per change", () => {
  const r = S.match([2.4, 4.4, 4.5, 8.4], [2, 4, 6, 8]);
  assertEquals([r.caught, r.missed, r.extra], [[2, 4, 8], [6], 1]);
  assertAlmostEquals(r.late, 0.4, 0.11);
  assertEquals(S.match([], [1, 2]), { caught: [], missed: [1, 2], extra: 0, late: 0 });
});

Deno.test("even pace, and parts that return", () => {
  assertEquals([S.even([0, 2, 4, 6]), S.even([0, 1, 5, 6]), S.even([0, 1])], [true, false, null]);
  assertEquals(S.returns([{ l: "A", t: 0 }, { l: "B", t: 9 }, { l: "A", t: 20 }]),
    [{ t: 9, label: "B", isNew: true }, { t: 20, label: "A", isNew: false }]);
});
