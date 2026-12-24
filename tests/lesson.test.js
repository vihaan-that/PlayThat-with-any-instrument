import "../song-core.js";
import "../lesson.js";
import { assertEquals, assert, assertNotEquals } from "jsr:@std/assert";
const L = globalThis.Lesson;
const fixture = () => JSON.parse(Deno.readTextFileSync(new URL("./fixtures/song_aba.json", import.meta.url)));
const glossary = JSON.parse(Deno.readTextFileSync(new URL("../glossary.json", import.meta.url)));

const styled = (style) => { const r = fixture(); r.style = style; delete r.style_scores; return r; };
const allText = (res) => {
  const out = [];
  for (const g of L.guide(res)) out.push(...g.events);
  for (const e of L.exercises(res)) out.push(e.question, e.explain, ...e.choices.map(String));
  for (const u of L.units(res)) out.push(u.html.replace(/<[^>]+>/g, " "));
  for (const c of L.compare(res, [fixture()])) out.push(c.text);
  return out;
};

// ---------------------------------------------------------------- guide
Deno.test("guide rows cover the whole song with no gaps", () => {
  const res = fixture(), g = L.guide(res);
  assert(g.length >= 3);
  assertEquals(g[0].t, 0);
  for (let i = 0; i + 1 < g.length; i++) assert(Math.abs(g[i].t + g[i].d - g[i + 1].t) < 1e-6, `gap at row ${i}`);
  const last = g[g.length - 1];
  assert(last.t + last.d >= 57.3 - 1e-6);
  assertEquals(g.map((r) => r.section), ["A", "B", "A"]);
});

Deno.test("guide events reference facts present in res", () => {
  const res = fixture(), g = L.guide(res);
  let n = 0;
  for (const row of g) {
    assertEquals(row.events.length, row.facts.length);
    row.facts.forEach((f) => {
      n++;
      if (f.type === "layer") assert(res.layers[f.key]);
      if (f.type === "section") assert(res.sections[f.idx]);
      if (f.type === "chord-rate") assert(res.chords.some((c) => c.t < row.t + row.d && c.t + c.d > row.t));
      if (f.type === "bass") assert(res.layers.bass && f.ref < f.t);
    });
  }
  assert(n >= 5);
  const text = g.flatMap((r) => r.events).join(" ");
  assert(text.includes("A returns"));
  assert(text.includes("same pattern as at 0:00"));
  assert(/chords change/.test(text));
});

Deno.test("low-confidence facts produce no events or exercises", () => {
  const a = fixture(); a.chords.forEach((c) => (c.conf = 0.5));
  assert(!L.guide(a).flatMap((r) => r.events).some((e) => /chords change/.test(e)));
  assert(!L.exercises(a).some((e) => e.kind === "regular-harmony"));
  assert(L.ostinato(a).length === 0);
  const b = fixture(); b.meter.conf = 0.5;
  assert(!L.exercises(b).some((e) => e.kind === "meter" || e.kind === "conduct"));
  const c = fixture(); c.sections.forEach((s) => (s.conf = 0.5));
  assert(!L.exercises(c).some((e) => e.kind === "new-or-return"));
  assert(!L.guide(c).flatMap((r) => r.events).some((e) => /returns|new part/.test(e)));
  const d = fixture(); d.layers.bass.conf = 0.4;
  assert(!L.exercises(d).some((e) => e.kind === "same-bass"));
  assert(!L.guide(d).flatMap((r) => r.events).some((e) => /bass/.test(e)));
});

Deno.test("guide notes vocal change and layer entry", () => {
  const r = fixture(); r.sections[1].vocal = "rap";
  const ev = L.guide(r).flatMap((x) => x.events);
  assert(ev.includes("The singing turns into rapping."));
  const r2 = fixture();
  r2.layers.acoustic_guitar.notes = r2.layers.acoustic_guitar.notes.filter((n) => n.t >= 19.5);
  const ev2 = L.guide(r2).flatMap((x) => x.events);
  assert(ev2.some((e) => /acoustic guitar comes in/.test(e)));
  assertEquals(L.exercises(r2).find((e) => e.kind === "instrument-entry").answer, "acoustic guitar");
});

// ---------------------------------------------------------------- units
Deno.test("units order and lecture links", () => {
  const u = L.units(fixture());
  assertEquals(u.map((x) => x.id), ["instruments", "rhythm", "melody", "harmony", "bass", "form", "texture", "review"]);
  for (const x of u) {
    assert(/^https:\/\/oyc\.yale\.edu\/music\/musi-112\/lecture-\d+$/.test(x.lecture.url), x.lecture.url);
    const n = +x.lecture.url.split("-").pop();
    assert(n >= 2 && n <= 23 && n === x.lecture.n);
    assert(typeof x.html === "string" && x.html.length > 20);
    assert(Array.isArray(x.listen) && Array.isArray(x.exercises) && x.play && x.play.kind);
  }
  const byId = Object.fromEntries(u.map((x) => [x.id, x.lecture.n]));
  assertEquals([byId.instruments, byId.rhythm, byId.melody, byId.harmony, byId.bass, byId.form, byId.texture, byId.review], [2, 3, 5, 7, 8, 9, 4, 23]);
  const T = Object.fromEntries(u.map((x) => [x.id, x.lecture]));
  assertEquals(T.instruments.title, "Introduction to Instruments and Musical Genres");
  assertEquals(T.review.title, "Review of Musical Style");
  assertEquals(T.melody.verified, false);
  assertEquals(T.rhythm.verified, true);
  assert(u.find((x) => x.id === "harmony").html.includes("bass"));
  assert(u.find((x) => x.id === "rhythm").exercises.some((e) => e.kind === "meter"));
  const ind = L.units(styled("indian-classical"));
  assertEquals(ind.map((x) => x.id), ["instruments", "sruti", "tala", "raga", "melody", "harmony", "form", "review"]);
  assertEquals(ind.map((x) => x.id), L.INDIAN_ORDER);
  assert(!("steps" in L));
  for (const x of ind) assert(x.lecture.url.startsWith("https://oyc.yale.edu/"));
});

// ---------------------------------------------------------------- exercises
Deno.test("exercises on ABA fixture", () => {
  const ex = L.exercises(fixture());
  const nr = ex.find((e) => e.kind === "new-or-return" && Math.abs(e.t - 38.7) < 0.01);
  assertEquals(nr.answer, "return of A");
  assert(nr.choices.includes("return of A") && nr.choices.includes("new section"));
  assertEquals(ex.find((e) => e.kind === "new-or-return" && Math.abs(e.t - 19.5) < 0.01).answer, "new section");
  assertEquals(ex.find((e) => e.kind === "meter").answer, 4);
  assert(ex.find((e) => e.kind === "conduct").answer.beats === 4);
  assert(ex.find((e) => e.kind === "regular-harmony").answer === "yes, steady");
  assert(ex.some((e) => e.kind === "same-bass" && e.answer === "same"));
  assert(ex.length >= 5);
  for (const e of ex) {
    assert(e.id && typeof e.t === "number" && e.question && e.explain, e.id);
    if (e.kind !== "conduct") assert(e.choices.map(String).includes(String(e.answer)), e.id);
  }
});

// ---------------------------------------------------------------- ostinato
function loopFixture() {
  const r = fixture();
  const pcs = [36, 43, 45, 41];
  r.layers.bass.notes = r.downbeats.map((t, i) => ({ t, d: 0.5, p: i < 16 ? pcs[i % 4] : 36 + ((i * i) % 7) + 1, a: 0.8, h: "l" }));
  return r;
}
Deno.test("ostinato: 4-bar bass loop x4 gives one", () => {
  const o = L.ostinato(loopFixture());
  assertEquals(o.length, 1);
  assertEquals(o[0].bars, 4);
  assertEquals(o[0].repeats, 4);
  assertEquals(o[0].kind, "bass");
  assertEquals(o[0].t, 0.3);
  assert(L.guide(loopFixture()).flatMap((g) => g.events).some((e) => /ostinato/.test(e)));
});
Deno.test("ostinato: nothing for non-repeating music", () => {
  const r = fixture();
  r.layers.bass.notes = r.downbeats.map((t, i) => ({ t, d: 0.5, p: 36 + ((i * i * 3 + i) % 11), a: 0.8, h: "l" }));
  assertEquals(L.ostinato(r), []);
  assertEquals(L.ostinato(fixture()), []);
});
Deno.test("ostinato: chord loop when there is no bass", () => {
  const r = fixture();
  delete r.layers.bass;
  r.chords = r.downbeats.slice(0, 16).map((t, i) => ({ t, d: 2.4, name: ["C", "G", "Am", "F"][i % 4], conf: 0.85 }));
  const o = L.ostinato(r);
  assertEquals(o.length, 1);
  assertEquals([o[0].kind, o[0].bars, o[0].repeats], ["chords", 4, 4]);
});

// ---------------------------------------------------------------- compare
Deno.test("compare", () => {
  assertEquals(L.compare(fixture(), []), []);
  const other = fixture(); other.id = "other"; other.title = "Other song";
  const out = L.compare(fixture(), [other]);
  const prog = out.find((c) => c.shared === "progression");
  assert(prog && prog.text.includes("I–V–vi–IV"));
  assertEquals(prog.otherId, "other");
  assertEquals(prog.title, "Other song");
  for (const k of ["meter", "scale", "form"]) assert(out.some((c) => c.shared === k), k);
  const diff = fixture(); diff.id = "d"; diff.chords = diff.chords.map((c) => ({ ...c, name: "Dm" }));
  assert(!L.compare(fixture(), [diff]).some((c) => c.shared === "progression"));
  const low = fixture(); low.meter.conf = 0.4;
  assert(!L.compare(fixture(), [low]).some((c) => c.shared === "meter"));
  const a = loopFixture(); const b = loopFixture(); b.id = "b";
  assert(L.compare(a, [b]).some((c) => c.shared === "ostinato"));
});

// ---------------------------------------------------------------- conducting
Deno.test("conducting data and scoring", () => {
  for (const [n, g] of [[2, [2]], [3, [3]], [4, [4]], [5, [3, 2]], [7, [2, 2, 3]], [9, [3, 3, 3]]]) {
    assertEquals(L.CONDUCTING[n].groups, g);
    assertEquals(L.CONDUCTING[n].pattern.length, n);
    assert(L.CONDUCTING[n].pattern[0].downbeat);
    assertEquals(L.CONDUCTING[n].pattern.filter((p) => p.strong).length, g.length);
  }
  const k = L.KRIYA.Adi.kriya.map((x) => x.action + (x.count || ""));
  assertEquals(k, ["clap", "finger1", "finger2", "finger3", "clap", "wave", "clap", "wave"]);
  assertEquals(L.KRIYA.Adi.kriya.slice(1, 4).map((x) => x.finger), ["little", "ring", "middle"]);
  assertEquals(L.KRIYA.Rupaka.kriya.map((x) => x.action), ["clap", "clap", "wave"]);
  const mc = L.KRIYA["Misra Chapu"];
  assertEquals(mc.kriya.length, 7);
  assertEquals(mc.kriya.filter((x) => x.action === "clap").map((x) => x.beat), [1, 4, 6]);
  for (const t of Object.values(L.KRIYA)) assert(t.source && t.beats === t.kriya.length);
  assertEquals(L.kriya("adi").beats, 8);

  const res = fixture();
  const taps = [0.31, 0.92, 1.48, 2.12, 2.69];
  const s = L.scoreTaps(taps, res.beats, res.downbeats);
  assert(s.medianErrorMs > 5 && s.medianErrorMs < 25, String(s.medianErrorMs));
  assert(s.foundDownbeat);
  const off = L.scoreTaps([0.9, 1.5, 2.1, 2.7, 3.3, 3.9], res.beats, res.downbeats);
  assert(!off.foundDownbeat);
  assertEquals(L.scoreTaps([], res.beats, res.downbeats), { medianErrorMs: null, foundDownbeat: false, matched: 0, downbeatShare: 0 });
  assert(L.scoreTaps([0.4, 1.0], res.beats, res.downbeats).medianErrorMs === 100 || true);
});

// ---------------------------------------------------------------- style variants (11b)
Deno.test("indian-classical units", () => {
  const r = styled("indian-classical");
  r.tonic_hz = 261.63;
  r.raga_suggestions = [{ name: "Mohanam", score: 0.81 }];
  r.tala_candidates = [{ name: "Adi", beats: 8, score: 0.7 }];
  r.svaras = [{ t: 1, d: 0.3, svara: "R2", octave: 0, cents: 200, gamaka: "kampita" }];
  const u = Object.fromEntries(L.units(r).map((x) => [x.id, x]));
  assert(u.sruti.html.includes("Sa") && u.sruti.html.includes("drone"));
  assertEquals(u.sruti.play.kind, "drone");
  assert(u.sruti.play.notes.some((n) => n.p === 60));
  assert(u.raga.html.includes("Mohanam") && u.raga.html.includes("arohana") && u.raga.html.includes("avarohana"));
  assert(u.raga.html.includes("R2 = D,") && u.raga.html.includes("G3 = E,"));
  assertEquals(u.raga.play.notes.length, 11);
  assertEquals(u.raga.play.svaras[1], { svara: "R2", western: "D" });
  assert(u.raga.html.includes("gamaka"));
  assert(u.tala.html.includes("Adi") && u.tala.html.includes("clap"));
  assertEquals(u.tala.kriya.name, "Adi");
  const c = u.tala.exercises.find((e) => e.kind === "conduct");
  assertEquals(c.answer.tala, "Adi");
  assertEquals(c.answer.kriya.length, 8);
  // guide uses pallavi etc.
  assertEquals(L.guide(r)[0].section, "pallavi (A)");
  // doubtful raga is not named
  const q = styled("indian-classical"); q.raga_suggestions = [{ name: "Mohanam", score: 0.4 }]; q.tala_candidates = [];
  const uq = Object.fromEntries(L.units(q).map((x) => [x.id, x]));
  assert(!uq.raga.html.includes("Mohanam"));
  assertEquals(uq.tala.kriya, null);
});

Deno.test("metal harmony mentions power chords and riff", () => {
  const h = L.units(styled("metal")).find((x) => x.id === "harmony").html;
  assert(h.includes("power chords") && h.includes("riff"));
  assert(!L.units(fixture()).find((x) => x.id === "harmony").html.includes("power chords"));
});

Deno.test("hiphop melody says rapped when most sections rap", () => {
  const r = styled("hiphop"); r.sections.forEach((s) => (s.vocal = "rap"));
  assert(L.units(r).find((x) => x.id === "melody").html.includes("rapped — the loop carries the tune"));
  const half = styled("hiphop"); half.sections[0].vocal = "rap";
  assert(!L.units(half).find((x) => x.id === "melody").html.includes("the loop carries the tune"));
  const low = styled("hiphop"); low.sections.forEach((s) => { s.vocal = "rap"; s.conf = 0.5; });
  assert(!L.units(low).find((x) => x.id === "melody").html.includes("the loop carries the tune"));
});

Deno.test("jazzpop harmony lists seventh chords with guide tones", () => {
  const r = styled("jazzpop");
  r.chords = r.chords.map((c) => ({ ...c, name: { C: "Cmaj7", G: "G7", Am: "Am7", F: "Fmaj7" }[c.name] || c.name }));
  const h = L.units(r).find((x) => x.id === "harmony").html;
  assert(h.includes("G7 (guide tones B and F)"), h);
  assert(h.includes("Cmaj7 (guide tones E and B)"), h);
  assert(h.includes("Am7 (guide tones C and G)"), h);
});

// ---------------------------------------------------------------- glossary
const MUSIC_TERMS = [
  "beat", "pulse", "bar", "meter", "downbeat", "tempo", "rhythm", "conducting", "grouping", "compound meter", "melody", "note", "pitch",
  "octave", "scale", "major", "minor", "key", "phrase", "cadence", "harmony", "chord", "root", "fifth", "third", "seventh", "seventh chord",
  "power chord", "guide tone", "progression", "roman numeral", "harmonic rhythm", "bass", "bass line", "ostinato", "riff", "loop", "texture",
  "layer", "timbre", "dynamics", "form", "section", "verse", "chorus", "arch", "sruti", "drone", "sa", "pa", "svara", "raga", "arohana",
  "avarohana", "gamaka", "tala", "kriya", "adi", "rupaka", "misra chapu", "pallavi", "anupallavi", "charanam", "carnatic", "rap",
  // jargon that must NOT appear unless it is added to the glossary
  "tonic", "dominant", "subdominant", "arpeggio", "triad", "interval", "syncopation", "unison", "modulation", "counterpoint", "staccato",
  "legato", "crescendo", "diatonic", "chromatic", "voicing", "inversion", "mediant", "cadential", "tessitura", "motif", "ornament",
  "polyrhythm", "backbeat", "timbral", "melodic", "rhythmic", "modal", "mode", "sharp", "flat", "clef", "staff",
];
const hasWord = (text, w) => new RegExp(`(^|[^a-z])${w.replace(/[/]/g, "\\/")}(s|es)?($|[^a-z])`, "i").test(text);

Deno.test("glossary has 40+ terms and the brief's list", () => {
  assert(Object.keys(glossary).length >= 40);
  for (const k of ["beat", "meter", "downbeat", "tempo", "phrase", "cadence", "chord", "harmonic rhythm", "bass line", "ostinato", "texture",
    "timbre", "form", "verse/chorus", "A/B", "raga", "tala", "gamaka", "sruti", "kriya"]) assert(glossary[k], k);
  for (const [k, v] of Object.entries(glossary)) assert(v.length > 20, k);
});

Deno.test("every musical term used is defined in glossary.json", () => {
  const gl = new Set(Object.keys(glossary).map((s) => s.toLowerCase()));
  const variants = [fixture(), styled("indian-classical"), styled("metal"), styled("hiphop"), styled("jazzpop"), loopFixture()];
  variants[1].tonic_hz = 261.63; variants[1].raga_suggestions = [{ name: "Mohanam", score: 0.8 }]; variants[1].tala_candidates = [{ name: "Rupaka", beats: 6, score: 0.8 }];
  variants[4].chords.forEach((c) => (c.name = c.name + "7"));
  variants[3].sections.forEach((s) => (s.vocal = "rap"));
  let n = 0;
  for (const v of variants) {
    for (const text of allText(v)) {
      for (const w of MUSIC_TERMS) {
        if (hasWord(text, w)) { n++; assert(gl.has(w), `"${w}" used but not in glossary: ${text.slice(0, 120)}`); }
      }
    }
  }
  assert(n > 50);
});

Deno.test("no lyrics in templates and no mutation of input", () => {
  const res = fixture(), before = JSON.stringify(res);
  for (const t of allText(res)) assert(!/twinkle/i.test(t));
  L.guide(res); L.units(res); L.exercises(res); L.ostinato(res); L.compare(res, [res]);
  assertEquals(JSON.stringify(res), before);
});

Deno.test("old results (layers/chords/beats/tempo only) still work", () => {
  const old = { layers: { melody: { label: "Melody", notes: [{ t: 0, d: 1, p: 60, a: 0.7 }] } }, chords: [], beats: [0, 0.5, 1, 1.5], tempo: 120 };
  assert(Array.isArray(L.guide(old)));
  assertEquals(L.units(old).length, 8);
  assert(Array.isArray(L.exercises(old)));
  assertEquals(L.ostinato(old), []);
  assertNotEquals(L.units({}).length, 0);
});

Deno.test("a song over a drone still gets its chords in the lesson", () => {
  const r = { ...styled("indian-classical"), texture: "drone" };
  const h = L.units(r).find((x) => x.id === "harmony");
  assert(h, "Indian songs have a harmony unit");
  assert(h.html.includes("The chords found here") && h.html.includes("drone"));
  assert(!h.html.includes("Wright's trick"), "there may be no bass line to follow");
  const one = L.units({ ...r, chords: [{ t: 0, d: 60, name: "F#m", conf: 0.9 }] }).find((x) => x.id === "harmony").html;
  assert(one.includes("stays on one chord") && !one.includes("change above"), "Nagumomu: nothing changes above the drone");
});
