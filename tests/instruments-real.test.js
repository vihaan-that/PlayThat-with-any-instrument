import "../song-core.js";
import "../arrange.js";
import "../difficulty.js";
import "../instruments.js";
import { assert } from "jsr:@std/assert";
const I = globalThis.Instruments, D = globalThis.Difficulty, A = globalThis.Arrange;
const res = JSON.parse(Deno.readTextFileSync(new URL("./fixtures/song_aba.json", import.meta.url)));

Deno.test("real Arrange: keyboard slider is playable and non-decreasing", () => {
  const ds = [10, 40, 70, 95];
  const out = ds.map((d) => I.arrange(res, "keyboard", { difficulty: d }));
  for (const r of out) {
    const chk = A.check(r.notes, { level: r.level });
    assert(chk.playable, JSON.stringify(chk.problems));
  }
  const sc = out.map((r) => D.score(r.notes, "keyboard").score);
  for (let i = 1; i < sc.length; i++) assert(sc[i] >= sc[i - 1], `scores ${sc}`);
  assert(sc[3] > sc[0], `scores ${sc}`);
  // a plateau (equal neighbours) means no real candidate lies between those d values
  console.log("keyboard slider scores", sc.join(", "), "variants", out.map((r) => r.variant).join(", "));
});
