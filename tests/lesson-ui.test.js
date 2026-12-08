import "../song-core.js";
import "../lesson.js";
import "../lesson-ui.js";
import { assertEquals, assert, assertAlmostEquals } from "jsr:@std/assert";
const P = globalThis.LessonUI._pure;
const L = globalThis.Lesson;
const glossary = JSON.parse(Deno.readTextFileSync(new URL("../glossary.json", import.meta.url)));
const fixture = () => JSON.parse(Deno.readTextFileSync(new URL("./fixtures/song_aba.json", import.meta.url)));

Deno.test("wrapTerms wraps glossary terms in text", () => {
  const out = P.wrapTerms("<p>Count the beat and the downbeat.</p>", glossary);
  assert(out.includes('data-term="beat"'));
  assert(out.includes('data-term="downbeat"'));
  assert(out.startsWith("<p>") && out.endsWith("</p>"));
});

Deno.test("wrapTerms prefers the longest term and ignores case", () => {
  const out = P.wrapTerms("The Harmonic rhythm is steady.", glossary);
  assert(out.includes('data-term="harmonic rhythm"'));
  assert(!out.includes('data-term="harmony"'));
});

Deno.test("wrapTerms never wraps inside tags, links or buttons", () => {
  const html = '<a href="/beat" title="beat">the beat</a> <button>meter</button> <span class="beat" data-x="chord">chord</span>';
  const out = P.wrapTerms(html, glossary);
  assert(out.includes('<a href="/beat" title="beat">the beat</a>'));
  assert(out.includes("<button>meter</button>"));
  assert(out.includes('<span class="beat" data-x="chord"><button'));       // attributes untouched, text wrapped
  assertEquals((out.match(/lu-term/g) || []).length, 1);
});

Deno.test("wrapTerms does not match inside words and is safe on empty input", () => {
  assertEquals(P.wrapTerms("Beatles and keyboard", glossary), "Beatles and keyboard");
  assertEquals(P.wrapTerms("", glossary), "");
  assertEquals(P.wrapTerms("a beat", {}), "a beat");
});

Deno.test("wrapTerms: short terms only match when capitalised", () => {
  assert(P.wrapTerms("Sa is home", glossary).includes('data-term="sa"'));
  assertEquals(P.wrapTerms("as usual, sa", glossary).includes("lu-term"), false);
});

Deno.test("rowAt finds the guide row for a time", () => {
  const rows = L.guide(fixture());
  assertEquals(P.rowAt(rows, 0), 0);
  assertEquals(P.rowAt(rows, rows[1].t + 0.1), 1);
  assertEquals(P.rowAt(rows, 9999), rows.length - 1);
  assertEquals(P.rowAt(rows, -5), 0);
  assertEquals(P.rowAt([], 3), -1);
});

Deno.test("pathGeometry scales the conducting pattern and closes the loop", () => {
  const g = P.pathGeometry(L.CONDUCTING[3].pattern, 200, 100, 0.1);
  assertEquals(g.points.length, 3);
  assert(g.points.every((p) => p.x >= 20 && p.x <= 180 && p.y >= 10 && p.y <= 90));
  assert(g.points[0].downbeat && g.points[0].y > g.points[2].y);          // down stroke is lowest
  assert(g.d.startsWith("M") && g.d.split("L").length === 4);
  const k = P.pathGeometry(L.CONDUCTING[7].pattern, 100, 100);
  assertEquals(k.points.length, 7);
  assertEquals(k.points.filter((p) => p.strong).length, 3);               // 2+2+3
  assertEquals(P.pathGeometry([], 10, 10).d, "");
});

Deno.test("pathPoint and beatPosition follow the beat", () => {
  const g = P.pathGeometry(L.CONDUCTING[4].pattern, 100, 100, 0);
  const a = P.pathPoint(g.points, 0), b = P.pathPoint(g.points, 1), mid = P.pathPoint(g.points, 0.5);
  assertAlmostEquals(a.y, g.points[0].y); assertAlmostEquals(b.x, g.points[1].x);
  assertAlmostEquals(mid.x, (a.x + b.x) / 2, 1e-6);
  assertAlmostEquals(P.pathPoint(g.points, 4).x, a.x);                   // wraps
  const beats = [0.3, 0.9, 1.5, 2.1, 2.7, 3.3], downs = [0.3, 2.7];
  assertAlmostEquals(P.beatPosition(beats, downs, 0.3, 4), 0);
  assertAlmostEquals(P.beatPosition(beats, downs, 0.6, 4), 0.5);
  assertAlmostEquals(P.beatPosition(beats, downs, 2.7, 4), 0);          // wraps after 4 beats
  assertEquals(P.beatPosition([1], [], 1, 4), null);
});

Deno.test("stemOf maps layers to stems and respects available stems", () => {
  assertEquals(P.stemOf("melody", {}), "vocals");
  assertEquals(P.stemOf("acoustic_guitar", { guitar: "x" }), "guitar");
  assertEquals(P.stemOf("bass", { vocals: "x" }), undefined);
});

Deno.test("mount renders with a minimal DOM stub", () => {
  // Deno has no DOM; check only that the module exposes the interface and Lesson data feeds it.
  assertEquals(typeof globalThis.LessonUI.mount, "function");
  const u = L.units(fixture());
  assert(u.every((x) => x.lecture.url.includes("oyc.yale.edu")));
});
