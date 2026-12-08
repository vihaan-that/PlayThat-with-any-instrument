// lesson-ui.js: the song lesson interface for Piano Coach (Craig Wright style).
// Plain script: sets globalThis.LessonUI. Load after song-core.js and lesson.js.
//   LessonUI.mount(container, res, {player, playNotes, library, glossary})
//     player    = {currentTime(), seek(t), play(from, to?), soloStem(name|null)}
//     playNotes = (notes, play) => void   (page hook: play or practise these notes)
//     library   = other saved results (for Compare cards)
//     glossary  = {term: definition}; when missing, glossary.json is fetched next to the page.
// Hear it (Listening Guide) -> Understand it (units, exercises) -> Conduct it -> Compare -> Try it.
// No grading of the user's playing (spec Revision 6). Tapping the beat is scored, as it is about feeling the beat.
(function () {
  "use strict";

  // ------------------------------------------------------------------ pure helpers
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pad2 = (n) => String(n).padStart(2, "0");
  const mmss = (t) => `${Math.floor(Math.max(0, t) / 60)}:${pad2(Math.floor(Math.max(0, t) % 60))}`;
  const reEsc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

  // Wrap every glossary term found in text nodes of an HTML string in a <button class="lu-term">.
  // Never touches text inside tags, <a>, <button>, <script>, <style>, or an existing lu-term.
  function wrapTerms(html, glossary) {
    const terms = Object.keys(glossary || {}).filter((k) => k && glossary[k]);
    if (!terms.length || !html) return String(html == null ? "" : html);
    terms.sort((a, b) => b.length - a.length);
    // very short terms (sa, pa) only match when capitalised, so they do not hit ordinary words
    const alt = terms.map((t) => (t.length <= 2 ? `(?:${reEsc(t.charAt(0).toUpperCase() + t.slice(1))})` : reEsc(t))).join("|");
    const re = new RegExp(`(?<![\\w/-])(${alt})(?![\\w/-])`, "gi");
    const lower = {}; for (const t of terms) lower[t.toLowerCase()] = t;
    const parts = String(html).split(/(<[^>]*>)/);       // even = text, odd = tag
    let skip = 0;                                         // depth inside <a>/<button>/<script>/<style>
    const BLOCK = /^<\s*(a|button|script|style)\b/i, ENDBLOCK = /^<\s*\/\s*(a|button|script|style)\s*>/i;
    for (let i = 0; i < parts.length; i++) {
      const p = parts[i];
      if (i % 2) {
        if (BLOCK.test(p) && !/\/\s*>$/.test(p)) skip++;
        else if (ENDBLOCK.test(p) && skip > 0) skip--;
        continue;
      }
      if (skip || !p) continue;
      parts[i] = p.replace(re, (m) => {
        const key = lower[m.toLowerCase()];
        if (!key || (key.length <= 2 && m.charAt(0) !== m.charAt(0).toUpperCase())) return m;
        return `<button type="button" class="lu-term" data-term="${esc(key)}" aria-expanded="false">${m}</button>`;
      });
    }
    return parts.join("");
  }

  // Index of the guide row playing at time t (-1 if there are no rows). Past the end keeps the last row.
  function rowAt(rows, t) {
    if (!rows || !rows.length) return -1;
    let idx = 0;
    for (let i = 0; i < rows.length; i++) if (rows[i].t <= t + 1e-9) idx = i; else break;
    return idx;
  }

  // Conducting path geometry. pattern = Lesson.CONDUCTING[n].pattern ({beat,x,y,group,strong,downbeat}), x/y in 0..1.
  function pathGeometry(pattern, w, h, pad) {
    pad = pad == null ? 0.08 : pad;
    const pts = (pattern || []).map((p) => ({
      beat: p.beat, strong: !!p.strong, downbeat: !!p.downbeat, group: p.group || 0,
      x: (pad + p.x * (1 - 2 * pad)) * w, y: (pad + p.y * (1 - 2 * pad)) * h,
    }));
    const d = pts.length ? "M" + pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" L") + ` L${pts[0].x.toFixed(1)},${pts[0].y.toFixed(1)}` : "";
    return { points: pts, d };
  }
  // Hand position for a (fractional) beat position, 0 = on beat 1. Each stroke eases between two beats.
  function pathPoint(points, pos) {
    const n = points.length; if (!n) return { x: 0, y: 0 };
    const p = ((pos % n) + n) % n, i = Math.floor(p), f = p - i;
    const e = f < 0.5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2;
    const a = points[i], b = points[(i + 1) % n];
    return { x: a.x + (b.x - a.x) * e, y: a.y + (b.y - a.y) * e };
  }
  // Position inside the bar (0 .. n) at time t from beat times; the bar starts at the first downbeat.
  function beatPosition(beats, downbeats, t, n) {
    if (!beats || beats.length < 2 || !(n > 0)) return null;
    let first = 0;
    if (downbeats && downbeats.length) {
      let best = Infinity;
      beats.forEach((b, i) => { const e = Math.abs(b - downbeats[0]); if (e < best) { best = e; first = i; } });
    }
    let i = -1;
    for (let k = 0; k < beats.length; k++) { if (beats[k] <= t) i = k; else break; }
    let frac;
    if (i < 0) { i = 0; frac = (t - beats[0]) / (beats[1] - beats[0]); }                 // before the first beat (negative)
    else if (i >= beats.length - 1) { i = beats.length - 1; frac = (t - beats[i]) / (beats[i] - beats[i - 1]); }
    else frac = (t - beats[i]) / (beats[i + 1] - beats[i]);
    const pos = (i - first) + Math.min(frac, 1);
    return ((pos % n) + n) % n;
  }
  // Layer key -> stem name. stems = res.stems (may be empty); returns undefined when no stem can be soloed.
  function stemOf(key, stems) {
    const k = String(key || "").toLowerCase();
    const want = k === "melody" ? "vocals" : /vocal|voice/.test(k) ? "vocals" : /bass/.test(k) ? "bass" : /drum|perc/.test(k) ? "drums"
      : /guitar/.test(k) ? "guitar" : /piano|key/.test(k) ? "piano" : "other";
    const have = Object.keys(stems || {});
    return have.length && !have.includes(want) ? undefined : want;
  }
  const _pure = { esc, mmss, wrapTerms, rowAt, pathGeometry, pathPoint, beatPosition, stemOf };

  // ------------------------------------------------------------------ styles
  const CSS = `
.lu{--lu-bg:#fbfaf7;--lu-card:#fff;--lu-ink:#1f2328;--lu-mute:#5b636e;--lu-line:#dcd8cf;--lu-accent:#1f5fbf;--lu-accent-ink:#fff;--lu-hi:#fff3c4;--lu-ok:#1d7a3a;--lu-bad:#a8431d;--lu-soft:#eef3fb;
 font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--lu-ink);background:var(--lu-bg);padding:12px 16px;position:relative;max-width:60rem;margin:0 auto;box-sizing:border-box}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]) .lu{--lu-bg:#16181c;--lu-card:#1f2228;--lu-ink:#e8e6e1;--lu-mute:#a3a9b3;--lu-line:#363b44;--lu-accent:#7fb0ff;--lu-accent-ink:#0d1b33;--lu-hi:#4a4120;--lu-ok:#6fcf8c;--lu-bad:#f09a76;--lu-soft:#222b3a}}
:root[data-theme="dark"] .lu{--lu-bg:#16181c;--lu-card:#1f2228;--lu-ink:#e8e6e1;--lu-mute:#a3a9b3;--lu-line:#363b44;--lu-accent:#7fb0ff;--lu-accent-ink:#0d1b33;--lu-hi:#4a4120;--lu-ok:#6fcf8c;--lu-bad:#f09a76;--lu-soft:#222b3a}
.lu *{box-sizing:border-box}
.lu h2{font-size:1.3rem;margin:1.6rem 0 .3rem}.lu h3{font-size:1.1rem;margin:0 0 .4rem}
.lu .lu-intro{color:var(--lu-mute);margin:0 0 .8rem}
.lu button{font:inherit;cursor:pointer}
.lu .lu-btn{background:var(--lu-accent);color:var(--lu-accent-ink);border:0;border-radius:8px;padding:.45rem .9rem;min-height:2.4rem}
.lu .lu-btn.alt{background:transparent;color:var(--lu-accent);border:1px solid var(--lu-accent)}
.lu .lu-btn:focus-visible,.lu a:focus-visible,.lu .lu-term:focus-visible,.lu .lu-choice:focus-visible,.lu tr:focus-visible{outline:3px solid var(--lu-accent);outline-offset:2px}
.lu .lu-guide{max-height:22rem;overflow:auto;border:1px solid var(--lu-line);border-radius:10px;background:var(--lu-card)}
.lu table{border-collapse:collapse;width:100%}
.lu th{position:sticky;top:0;background:var(--lu-soft);text-align:left;font-size:.85rem;padding:.4rem .6rem;z-index:1}
.lu td{vertical-align:top;padding:.5rem .6rem;border-top:1px solid var(--lu-line)}
.lu tr.row{cursor:pointer}.lu tr.row.now td{background:var(--lu-hi)}
.lu tr.row.now td:first-child{box-shadow:inset 4px 0 0 var(--lu-accent)}
.lu .lu-time{white-space:nowrap;font-variant-numeric:tabular-nums}
.lu .lu-time button{background:none;border:0;color:var(--lu-accent);text-decoration:underline;padding:0}
.lu .lu-sect{font-weight:700;white-space:nowrap}
.lu ul.ev{margin:0;padding-left:1.1rem}
.lu .lu-solo{background:transparent;color:var(--lu-accent);border:1px solid var(--lu-accent);border-radius:999px;padding:.15rem .6rem;font-size:.85rem;margin:0 .3rem .3rem 0;min-height:1.9rem}
.lu .lu-solo[aria-pressed="true"]{background:var(--lu-accent);color:var(--lu-accent-ink)}
.lu .lu-card{background:var(--lu-card);border:1px solid var(--lu-line);border-radius:12px;padding:.9rem 1rem;margin:.8rem 0}
.lu .lu-card .no{color:var(--lu-mute);font-size:.85rem}
.lu .lu-listen{background:var(--lu-soft);border-radius:8px;padding:.5rem .7rem;margin:.5rem 0}
.lu .lu-listen p{margin:.1rem 0 .4rem}
.lu .lu-ex{border-top:1px dashed var(--lu-line);margin-top:.7rem;padding-top:.6rem}
.lu .lu-choices{display:flex;flex-wrap:wrap;gap:.4rem;margin:.4rem 0}
.lu .lu-choice{background:var(--lu-card);color:var(--lu-ink);border:1px solid var(--lu-line);border-radius:8px;padding:.4rem .8rem;min-height:2.4rem}
.lu .lu-choice.right{border-color:var(--lu-ok);box-shadow:inset 0 0 0 2px var(--lu-ok)}
.lu .lu-choice.wrong{border-color:var(--lu-bad);box-shadow:inset 0 0 0 2px var(--lu-bad)}
.lu .lu-fb{margin:.3rem 0 0}.lu .lu-fb .good{color:var(--lu-ok);font-weight:700}.lu .lu-fb .miss{color:var(--lu-bad);font-weight:700}
.lu .lu-term{background:none;border:0;padding:0;color:inherit;font:inherit;border-bottom:1px dotted var(--lu-accent);cursor:help}
.lu .lu-pop{position:absolute;z-index:20;max-width:20rem;background:var(--lu-card);color:var(--lu-ink);border:1px solid var(--lu-accent);border-radius:8px;padding:.5rem .7rem;box-shadow:0 4px 16px rgba(0,0,0,.25);font-size:.95rem}
.lu .lu-pop b{display:block;text-transform:capitalize}
.lu .lu-lec{display:inline-block;margin-top:.6rem}
.lu a{color:var(--lu-accent)}
.lu .lu-conduct{display:flex;flex-wrap:wrap;gap:1rem;align-items:flex-start}
.lu .lu-conduct svg{width:min(100%,16rem);height:auto;background:var(--lu-card);border:1px solid var(--lu-line);border-radius:12px}
.lu .lu-conduct .path{fill:none;stroke:var(--lu-line);stroke-width:3;stroke-linejoin:round}
.lu .lu-conduct .stop{fill:var(--lu-soft);stroke:var(--lu-mute);stroke-width:1.5}.lu .lu-conduct .stop.strong{fill:var(--lu-accent);stroke:var(--lu-accent)}
.lu .lu-conduct text{fill:var(--lu-ink);font-size:13px;text-anchor:middle;pointer-events:none}.lu .lu-conduct .stop.strong+text{fill:var(--lu-accent-ink)}
.lu .lu-conduct .hand{fill:#e0793a;stroke:var(--lu-bg);stroke-width:2}
.lu .lu-side{flex:1;min-width:14rem}
.lu .lu-tap{font-size:1.2rem;padding:.8rem 2rem;min-width:9rem}
.lu .lu-kriya{display:flex;flex-wrap:wrap;gap:.3rem;margin:.5rem 0;padding:0;list-style:none}
.lu .lu-kriya li{border:1px solid var(--lu-line);border-radius:8px;padding:.3rem .5rem;min-width:3.6rem;text-align:center;background:var(--lu-card)}
.lu .lu-kriya li.now{background:var(--lu-hi);border-color:var(--lu-accent)}
.lu .lu-kriya li b{display:block}
.lu .lu-result{min-height:1.5rem;font-weight:600;margin:.5rem 0}
.lu .lu-cmp{border-left:4px solid var(--lu-accent)}
.lu .sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
@media (prefers-reduced-motion:reduce){.lu *{scroll-behavior:auto!important}}
`;
  function injectCss(doc) {
    if (doc.getElementById("lesson-ui-css")) return;
    const s = doc.createElement("style"); s.id = "lesson-ui-css"; s.textContent = CSS; doc.head.appendChild(s);
  }

  // ------------------------------------------------------------------ mount
  function mount(container, res, opts) {
    opts = opts || {};
    const Lesson = globalThis.Lesson, doc = container.ownerDocument || document;
    if (!Lesson) throw new Error("lesson-ui.js needs lesson.js to be loaded first");
    injectCss(doc);
    const player = opts.player || { currentTime: () => 0, seek() {}, play() {}, soloStem() {} };
    const playNotes = opts.playNotes || (() => {});
    const state = { destroyed: false, clip: null, solo: null, glossary: opts.glossary || null, conduct: null, popTerm: null, lastRow: -2 };
    let raf = 0;

    const stems = (res && res.stems) || {};
    const rows = Lesson.guide(res);
    const units = Lesson.units(res);
    const allEx = Lesson.exercises(res);
    const conductEx = allEx.find((e) => e.kind === "conduct");
    const compare = (opts.library && opts.library.length) ? Lesson.compare(res, opts.library) : [];

    container.classList.add("lu");
    container.innerHTML = '<p class="lu-intro">Loading the lesson…</p>';

    // ---- tiny helpers
    const G = () => state.glossary || {};
    const rich = (htmlOrText, isHtml) => wrapTerms(isHtml ? htmlOrText : esc(htmlOrText), G());
    const $ = (sel, root) => (root || container).querySelector(sel);
    const $$ = (sel, root) => Array.from((root || container).querySelectorAll(sel));
    const safe = (f) => { try { return f(); } catch (e) { if (globalThis.console) console.warn("lesson-ui:", e); } };

    function stopClip() {
      if (state.clip) { state.clip = null; if (state.solo != null) { state.solo = null; safe(() => player.soloStem(null)); } }
    }
    function playClip(from, to, stem) {
      stopClip();
      state.solo = stem || null;
      safe(() => player.soloStem(stem || null));
      state.clip = { from, to };
      safe(() => player.play(from, to));
    }

    // ---- sections
    function guideHtml() {
      const body = rows.map((r, i) => {
        const solos = [], seen = {};
        for (const f of r.facts || []) {
          if (f.type !== "layer") continue;
          const stem = stemOf(f.key, stems);
          if (!stem || seen[stem]) continue; seen[stem] = 1;
          solos.push(`<button type="button" class="lu-solo" data-solo="${esc(stem)}" data-i="${i}" aria-pressed="false">Hear ${esc(stem === "vocals" ? "the voice" : "the " + stem)} alone</button>`);
        }
        return `<tr class="row" data-i="${i}"><td class="lu-time"><button type="button" data-jump="${i}" aria-label="Play from ${mmss(r.t)}">${mmss(r.t)}</button></td>
<td class="lu-sect">${esc(r.section || "")}</td><td><ul class="ev">${r.events.map((e) => `<li>${rich(e)}</li>`).join("")}</ul></td><td>${solos.join("")}</td></tr>`;
      }).join("");
      return `<section aria-labelledby="lu-h-hear"><h2 id="lu-h-hear">1. Hear it</h2>
<p class="lu-intro">Press play and follow the guide. The highlighted row is where the song is now. Click a time to jump there.</p>
<div class="lu-guide" tabindex="0" role="region" aria-label="Listening Guide"><table><thead><tr><th>Time</th><th>Part</th><th>Listen for</th><th>Hear alone</th></tr></thead><tbody>${body}</tbody></table></div></section>`;
    }

    function exerciseHtml(e, ui) {
      const choices = e.choices.map((c, k) => `<button type="button" class="lu-choice" data-ex="${esc(e.id)}" data-k="${k}">${esc(c)}</button>`).join("");
      return `<div class="lu-ex" data-exid="${esc(e.id)}"><p><b>Listening exercise (${mmss(e.from != null ? e.from : e.t)})</b> ${rich(e.question)}</p>
<p><button type="button" class="lu-btn alt" data-hear="${esc(e.id)}">Hear the moment</button></p>
<div class="lu-choices" role="group" aria-label="Answers">${choices}</div><div class="lu-fb" role="status" aria-live="polite"></div></div>`;
    }
    const exById = {}; for (const e of allEx) exById[e.id] = e;

    function unitsHtml() {
      const cards = units.map((u, ui) => {
        const listen = (u.listen || []).map((l, k) => `<div class="lu-listen"><p><b>Listen for…</b> ${rich(l.prompt)}</p>
<button type="button" class="lu-btn alt" data-clip="${ui}:${k}">Play ${mmss(l.from)}–${mmss(l.to)}${l.stem ? " (" + esc(l.stem) + " alone)" : ""}</button></div>`).join("");
        const ex = (u.exercises || []).filter((e) => e.kind !== "conduct").map((e) => exerciseHtml(e, ui)).join("");
        const tryIt = u.play && u.play.notes && u.play.notes.length
          ? `<p><button type="button" class="lu-btn" data-try="${ui}">Try it: play these notes</button> <span class="no">Now you play or sing it.</span></p>` : "";
        const lec = u.lecture ? `<a class="lu-lec" href="${esc(u.lecture.url)}" target="_blank" rel="noopener noreferrer">Watch Prof. Wright: Lecture ${esc(u.lecture.n)} — ${esc(u.lecture.title)} <span class="sr">(opens in a new tab)</span></a>` : "";
        return `<article class="lu-card" aria-labelledby="lu-u-${esc(u.id)}"><div class="no">Step ${ui + 1} of ${units.length}</div><h3 id="lu-u-${esc(u.id)}">${esc(u.title)}</h3>
<div>${rich(u.html, true)}</div>${listen}${ex}${tryIt}${lec}</article>`;
      }).join("");
      return `<section aria-labelledby="lu-h-und"><h2 id="lu-h-und">2. Understand it</h2>
<p class="lu-intro">One idea at a time, in the order Prof. Craig Wright teaches them. Dotted words are explained when you click them.</p>${cards}</section>`;
    }

    function conductHtml() {
      if (!conductEx) return "";
      const a = conductEx.answer || {};
      const kr = a.kriya ? a : null;
      const n = kr ? a.beats : (a.beats || (res.meter && res.meter.beats_per_bar) || 4);
      const pat = !kr ? (a.pattern || Lesson.CONDUCTING[n] || Lesson.conducting(n)) : null;
      state.conduct = { kr, n, pat, taps: [], running: false, start: 0, end: 0 };
      let figure = "";
      if (pat) {
        const g = pathGeometry(pat.pattern, 200, 200, 0.1);
        state.conduct.geo = g;
        figure = `<svg viewBox="0 0 200 200" role="img" aria-label="Conducting pattern for ${n} beats: ${esc(pat.label)}"><path class="path" d="${g.d}"/>` +
          g.points.map((p) => `<circle class="stop${p.strong ? " strong" : ""}" cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="13"/><text x="${p.x.toFixed(1)}" y="${(p.y + 4.5).toFixed(1)}">${p.beat}</text>`).join("") +
          `<circle class="hand" id="lu-hand" cx="${g.points[0].x}" cy="${g.points[0].y}" r="8"/></svg>`;
      } else {
        figure = `<ol class="lu-kriya" aria-label="${esc(a.tala)} tala hand actions">` + a.kriya.map((k) =>
          `<li data-b="${k.beat}"><b>${k.beat}</b>${esc(k.action === "finger" ? (k.finger + " finger") : k.action)}</li>`).join("") + "</ol>";
      }
      const how = kr ? rich(conductEx.question) : rich(`Conduct ${n} beats to the bar${pat && pat.groups.length > 1 ? " (grouped " + pat.label + ")" : ""}: the first beat gets the biggest movement. Follow the orange dot with your hand.`);
      return `<section aria-labelledby="lu-h-con"><h2 id="lu-h-con">3. Conduct it</h2>
<p class="lu-intro">Feel the beat in your body. Play along, then tap the beat. Try to land your first tap on beat 1.</p>
<div class="lu-card"><div class="lu-conduct"><div>${figure}</div><div class="lu-side"><p>${how}</p>
<p><button type="button" class="lu-btn alt" id="lu-cstart">Play along (about 16 beats)</button></p>
<p><button type="button" class="lu-btn lu-tap" id="lu-ctap" disabled>Tap</button> <span class="no">or press the space bar</span></p>
<p class="lu-result" id="lu-cres" role="status" aria-live="polite">Press “Play along”, then tap with the beat.</p>
<p>${rich(conductEx.explain)}</p></div></div></div></section>`;
    }

    function compareHtml() {
      if (!compare.length) return "";
      return `<section aria-labelledby="lu-h-cmp"><h2 id="lu-h-cmp">Compare with your other songs</h2>` +
        compare.map((c) => `<div class="lu-card lu-cmp"><b>${esc(c.title || c.otherId)}</b><p>${rich(c.text)}</p></div>`).join("") + "</section>";
    }

    function render() {
      container.innerHTML = guideHtml() + unitsHtml() + conductHtml() + compareHtml() + '<div class="lu-pop" id="lu-pop" role="status" hidden></div>';
      state.lastRow = -2;
    }

    // ---- glossary pop-up
    function closePop() {
      const pop = $("#lu-pop"); if (pop) pop.hidden = true;
      if (state.popTerm) { state.popTerm.setAttribute("aria-expanded", "false"); state.popTerm = null; }
    }
    function openPop(btn) {
      const pop = $("#lu-pop"); if (!pop) return;
      if (state.popTerm === btn) return closePop();
      closePop();
      const term = btn.getAttribute("data-term");
      pop.innerHTML = `<b>${esc(term)}</b>${esc(G()[term] || "")}`;
      pop.hidden = false;
      const cr = container.getBoundingClientRect(), br = btn.getBoundingClientRect();
      pop.style.position = "absolute";
      container.style.position = container.style.position || "relative";
      pop.style.left = Math.max(0, Math.min(br.left - cr.left, container.clientWidth - 320)) + "px";
      pop.style.top = (br.bottom - cr.top + 6) + "px";
      btn.setAttribute("aria-expanded", "true"); state.popTerm = btn;
    }

    // ---- events
    function onClick(ev) {
      const t = ev.target.closest && ev.target.closest("button,tr.row"); if (!t || !container.contains(t)) { closePop(); return; }
      if (t.classList.contains("lu-term")) return openPop(t);
      closePop();
      if (t.hasAttribute("data-solo")) {
        const i = +t.getAttribute("data-i"), stem = t.getAttribute("data-solo"), on = t.getAttribute("aria-pressed") !== "true";
        $$(".lu-solo").forEach((b) => b.setAttribute("aria-pressed", "false"));
        if (on) { t.setAttribute("aria-pressed", "true"); playClip(rows[i].t, rows[i].t + rows[i].d, stem); }
        else { stopClip(); safe(() => player.soloStem(null)); }
        return;
      }
      if (t.hasAttribute("data-jump") || t.classList.contains("row")) {
        const i = +(t.getAttribute("data-jump") || t.getAttribute("data-i"));
        if (rows[i]) { stopClip(); $$(".lu-solo").forEach((b) => b.setAttribute("aria-pressed", "false")); safe(() => player.seek(rows[i].t)); }
        return;
      }
      if (t.hasAttribute("data-clip")) {
        const [ui, k] = t.getAttribute("data-clip").split(":").map(Number), l = units[ui].listen[k];
        return playClip(l.from, l.to, l.stem);
      }
      if (t.hasAttribute("data-hear")) { const e = exById[t.getAttribute("data-hear")]; return playClip(e.from != null ? e.from : e.t, e.to != null ? e.to : e.t + 6, null); }
      if (t.hasAttribute("data-k")) return answer(t);
      if (t.hasAttribute("data-try")) { const u = units[+t.getAttribute("data-try")]; return safe(() => playNotes(u.play.notes, u.play)); }
      if (t.id === "lu-cstart") return conductStart();
      if (t.id === "lu-ctap" && ev.detail === 0) return conductTap();   // keyboard-originated click; pointers use pointerdown
    }
    function answer(btn) {
      const e = exById[btn.getAttribute("data-ex")], wrap = btn.closest(".lu-ex"); if (!e || wrap.getAttribute("data-done")) return;
      const k = +btn.getAttribute("data-k"), ok = String(e.choices[k]) === String(e.answer);
      wrap.setAttribute("data-done", "1");
      $$(".lu-choice", wrap).forEach((b, j) => {
        b.disabled = true;
        if (String(e.choices[j]) === String(e.answer)) b.classList.add("right");
        else if (j === k) b.classList.add("wrong");
      });
      $(".lu-fb", wrap).innerHTML = (ok ? '<span class="good">Yes, that is right.</span> ' : `<span class="miss">Not quite. The answer is ${esc(e.answer)}.</span> `) +
        rich(e.explain) + " Listen to the moment again to hear it.";
      playClip(e.from != null ? e.from : e.t, e.to != null ? e.to : e.t + 6, null);
    }

    // ---- conduct exercise
    function conductStart() {
      const c = state.conduct; if (!c) return;
      const beats = res.beats || [];
      if (beats.length < 2) { $("#lu-cres").textContent = "This song has no beat information yet, so there is nothing to tap along to."; return; }
      let i0 = 0;
      if (res.downbeats && res.downbeats.length) { let best = Infinity; beats.forEach((b, i) => { const e = Math.abs(b - res.downbeats[0]); if (e < best) { best = e; i0 = i; } }); }
      const startT = beats[i0], endIdx = Math.min(beats.length - 1, i0 + 16);
      c.taps = []; c.running = true; c.start = startT; c.end = beats[endIdx]; c.i0 = i0; c.endIdx = endIdx;
      $("#lu-ctap").disabled = false; $("#lu-ctap").focus();
      $("#lu-cres").textContent = "Go! Tap with each beat.";
      stopClip(); safe(() => player.seek(startT)); safe(() => player.play(startT, c.end + 0.3));
    }
    function conductTap() {
      const c = state.conduct; if (!c || !c.running) return;
      c.taps.push(safe(() => player.currentTime()));
    }
    function conductFinish() {
      const c = state.conduct; if (!c || !c.running) return;
      c.running = false; $("#lu-ctap").disabled = true;
      const beats = res.beats.slice(c.i0, c.endIdx + 1);
      const taps = c.taps.filter((t) => typeof t === "number" && t >= c.start - 0.3);
      const r = Lesson.scoreTaps(taps, beats, res.downbeats || []);
      const out = $("#lu-cres");
      if (!taps.length || !r.matched) { out.textContent = "I did not catch any taps near the beat. No problem: press “Play along” and try again."; return; }
      const ms = Math.round(r.medianErrorMs);
      const timing = ms <= 60 ? "Right on the beat." : ms <= 120 ? "Very close to the beat." : ms <= 200 ? "Nice start. You are a little off the beat, so try again and listen for the drums or bass." : "You are finding it. Listen for the steady pulse and try again.";
      const one = r.foundDownbeat ? "You found beat 1, the strong beat that starts each bar." : "Try to feel which beat is “one”, the strongest, and make your first tap land there.";
      out.textContent = `${timing} Your taps were about ${ms} ms from the beat (${r.matched} taps counted). ${one}`;
    }

    // ---- animation / polling
    function tick() {
      if (state.destroyed || !container.isConnected) { return; }
      raf = (globalThis.requestAnimationFrame || ((f) => setTimeout(f, 33)))(tick);
      let t = 0; try { t = player.currentTime() || 0; } catch (e) { /* ignore */ }
      // guide highlight + autoscroll inside the table box only
      const i = rowAt(rows, t);
      if (i !== state.lastRow) {
        state.lastRow = i;
        $$("tr.row").forEach((tr, k) => { const on = k === i; tr.classList.toggle("now", on); if (on) tr.setAttribute("aria-current", "true"); else tr.removeAttribute("aria-current"); });
        const tr = $(`tr.row[data-i="${i}"]`), box = $(".lu-guide");
        if (tr && box) { const want = tr.offsetTop - box.clientHeight / 3; if (Math.abs(box.scrollTop - want) > 4) box.scrollTop = Math.max(0, want); }
      }
      // clip end
      if (state.clip && t >= state.clip.to) stopClip();
      // conducting hand
      const c = state.conduct;
      if (c) {
        const pos = beatPosition(res.beats, res.downbeats, t, c.n);
        if (pos != null) {
          if (c.geo) { const hand = $("#lu-hand"), p = pathPoint(c.geo.points, pos); if (hand) { hand.setAttribute("cx", p.x.toFixed(1)); hand.setAttribute("cy", p.y.toFixed(1)); } }
          else $$(".lu-kriya li").forEach((li) => li.classList.toggle("now", +li.getAttribute("data-b") === Math.floor(pos) + 1));
        }
        if (c.running && t >= c.end + 0.25) conductFinish();
      }
    }
    function onKey(ev) {
      if (state.destroyed) return;
      if (ev.key === "Escape") closePop();
      const c = state.conduct;
      if ((ev.key === " " || ev.code === "Space") && c && c.running && !ev.repeat) {
        const tg = ev.target; if (tg && (/^(INPUT|TEXTAREA|SELECT)$/.test(tg.tagName) || tg.id === "lu-ctap")) return;
        ev.preventDefault(); conductTap();
      }
    }

    container.addEventListener("click", onClick);
    doc.addEventListener("keydown", onKey);
    // Enter/Space on the Tap button would also fire click; taps come from keydown/pointer only
    container.addEventListener("pointerdown", (ev) => { if (ev.target.id === "lu-ctap") { ev.preventDefault(); conductTap(); } });

    const finish = () => { if (state.destroyed) return; render(); cancel(); raf = (globalThis.requestAnimationFrame || ((f) => setTimeout(f, 33)))(tick); };
    function cancel() { if (raf && globalThis.cancelAnimationFrame) globalThis.cancelAnimationFrame(raf); raf = 0; }

    if (state.glossary) finish();
    else {
      const f = globalThis.fetch ? globalThis.fetch("glossary.json").then((r) => r.json()).catch(() => ({})) : Promise.resolve({});
      f.then((g) => { state.glossary = g || {}; finish(); });
    }

    return {
      destroy() { state.destroyed = true; cancel(); stopClip(); container.removeEventListener("click", onClick); doc.removeEventListener("keydown", onKey); container.innerHTML = ""; container.classList.remove("lu"); },
      refresh: finish,
    };
  }

  globalThis.LessonUI = { mount, _pure };
})();
