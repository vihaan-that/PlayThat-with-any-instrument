import "../song-core.js";
import "../difficulty.js";
import "../instruments.js";
import "../arrange.js";
import "../studio-ui.js";
import { assertEquals, assert, assertNotEquals } from "jsr:@std/assert";
const P = globalThis.StudioUI._pure;
const fixture = () => JSON.parse(Deno.readTextFileSync(new URL("./fixtures/song_aba.json", import.meta.url)));

Deno.test("overrides round-trip, sparse by default", () => {
  assertEquals(P.stateToOverrides(P.blankState()), {});
  const s = { ...P.blankState(), target: "guitar", fit: { shift: 2, capo: 4 }, difficulty: 35, style: "romantic-jazz", reharm: 2,
    arc: true, sectionStyles: { B: "nocturne" }, sources: ["bass"], system: "both", guitar: "tab", flutebox: false };
  const ov = P.stateToOverrides(s);
  assertEquals(Object.keys(ov).sort(), ["cover", "instrument", "notation"]);
  assertEquals(ov.instrument.target, "guitar");
  assertEquals(P.overridesToState(JSON.parse(JSON.stringify(ov))), s);
  // reharm 0 and arc false are real overrides, not "unset"
  const z = P.stateToOverrides({ ...P.blankState(), reharm: 0, arc: false });
  assertEquals(z, { cover: { reharm: 0, arc: false } });
});

Deno.test("a reset clears only its own key", () => {
  const ov = { instrument: { target: "bansuri", difficulty: 40 }, cover: { style: "folk", reharm: 1 }, other: { x: 1 } };
  const a = P.resetKey(ov, "instrument.difficulty");
  assertEquals(a, { instrument: { target: "bansuri" }, cover: { style: "folk", reharm: 1 }, other: { x: 1 } });
  const b = P.resetKey(P.resetKey(a, "cover.style"), "cover.reharm");
  assertEquals(b, { instrument: { target: "bansuri" }, other: { x: 1 } });   // empty group disappears
  assertEquals(ov.instrument.difficulty, 40);                                // input not mutated
  assertEquals(P.resetAll(ov), { other: { x: 1 } });
});

Deno.test("choosing the fit option", () => {
  const fits = [{ shift: 0, octave: 1, why: "a" }, { shift: -5, octave: 2, why: "b" }, { shift: -2, octave: 2, why: "c" }];
  assertEquals(P.chooseFit(fits, null), { choice: { shift: 0, octave: 1 }, index: 0, auto: true });
  const p = P.chooseFit(fits, { shift: -5, octave: 2 });
  assertEquals([p.index, p.auto], [1, false]);
  assertEquals(P.chooseFit(fits, { shift: 3 }).index, -1);   // manual
  assertEquals(P.positionShift("C major", 2), -5);           // G harp for a C song
  assertEquals(P.positionShift("C major", 1), 0);
});

Deno.test("harmonica notation of a C major scale", () => {
  const scale = [72, 74, 76, 77, 79, 81, 83, 84].map((p, i) => ({ t: i, d: 1, p }));
  assertEquals(P.harmonicaTab(scale), "4 -4 5 -5 6 -6 -7 7");
  assertEquals(P.harmonicaToken({ p: 70 }), "-3'");   // a draw bend keeps its apostrophe
  assertEquals(P.harmonicaToken({ p: 60 }), "1");
});

Deno.test("bansuri diagram for S, R, G", () => {
  const I = globalThis.Instruments;
  const state = (p) => {
    const svg = P.bansuriSvg(I.notate(p, "bansuri").holes);
    const n = (s) => (svg.match(new RegExp(`data-state="${s}"`, "g")) || []).length;
    return [n("covered"), n("open"), n("half")];
  };
  assertEquals(state(60), [3, 3, 0]);   // S: three far holes open
  assertEquals(state(62), [2, 4, 0]);   // R
  assertEquals(state(64), [1, 5, 0]);   // G
  const r = P.bansuriSvg(I.notate(61, "bansuri").holes);   // r (komal Re) is a half-hole
  assertEquals((r.match(/data-half/g) || []).length, 1);
  assert(r.startsWith("<svg") && r.endsWith("</svg>"));
});

Deno.test("guitar diagrams and strum arrows", () => {
  assertEquals(P.shapeFrets("G"), [3, 2, 0, 0, 0, 3]);
  assertEquals(P.shapeFrets("F#m"), [2, 4, 4, 2, 2, 2]);   // barre built from the E shape
  assert(P.chordDiagramSvg("C").includes("<circle"));
  assertEquals(P.strumArrows([{ t: 0, dir: "D" }, { t: 2, dir: "U" }], { t: 0, d: 4 }, 4), "↓ · · · ↑ · · ·");
});

Deno.test("build every target from the fixture without touching it", () => {
  const res = fixture(), before = JSON.stringify(res);
  for (const target of ["keyboard", "guitar", "bansuri", "harmonica", "voice"]) {
    const b = P.build(res, { ...P.blankState(), target });
    assert(b.fits.length > 0 && b.fits.length <= 3, target + " fits");
    assert(b.arr.notes.length > 0 || target === "guitar", target + " notes");
    assert(Number.isFinite(b.score), target + " score");
    const html = P.notationHtml(b, { ...P.blankState(), target });
    assert(html.length > 20, target + " notation");
  }
  assertEquals(JSON.stringify(res), before);
});

Deno.test("keyboard overrides reach Arrange: reharm and arc, difficulty rises", () => {
  const res = fixture();
  const re = P.build(res, { ...P.blankState(), style: "romantic-jazz", reharm: 2 });
  assert(re.reharms.length > 0 && re.reharms.every((r) => r.why));
  const easy = P.build(res, { ...P.blankState(), difficulty: 10 }), hard = P.build(res, { ...P.blankState(), difficulty: 90 });
  assert(easy.score <= hard.score, `${easy.score} <= ${hard.score}`);
  assertEquals(P.midiFileName("My Song: v2", "bansuri"), "My-Song-v2-bansuri.mid");
});

Deno.test("flutebox beat line and voice lyrics", () => {
  const res = fixture();
  const b = P.build(res, { ...P.blankState(), target: "bansuri", flutebox: true });
  assert(Array.isArray(b.arr.beatbox));
  assertEquals(P.beatboxLine([{ t: 0.3, syl: "B" }, { t: 0.6, syl: "ts" }], [{ t: 0.3, d: 2.4 }]), "Bar 1  B ts");
  const v = P.build(res, { ...P.blankState(), target: "voice" });
  const toks = P.voiceTokens(v.arr.notes, v.res.words);
  assert(toks.some((k) => k.word === "twinkle"));
});
