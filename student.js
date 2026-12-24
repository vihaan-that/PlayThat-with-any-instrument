// student.js: checks a listener's answers against what the app heard (pure, no DOM). Used by student.html.
(function () {
  "use strict";
  const mid = (l) => [...l].sort((a, b) => a - b)[l.length >> 1];

  // beats a minute from tap times, or null when there are too few to tell
  function tapTempo(taps) {
    if (taps.length < 5) return null;
    return 60 / mid(taps.slice(1).map((t, i) => t - taps[i]));
  }

  // feeling the beat at half or double speed is not a mistake
  function sameFeel(yours, mine) {
    const near = (x) => Math.abs(yours / x - 1) < 0.08;
    return near(mine) ? "same" : near(mine / 2) ? "half" : near(mine * 2) ? "double" : "different";
  }

  // pair presses with changes, one each. People press late, so a steady delay (up to 0.6 s) is taken off first.
  function match(presses, changes, within = 0.6) {
    const gaps = presses.map((p) => changes.map((c) => p - c).filter((g) => g > -0.3 && g < 1).sort((a, b) => Math.abs(a) - Math.abs(b))[0])
      .filter((g) => g !== undefined);
    const late = gaps.length ? Math.max(0, Math.min(0.6, mid(gaps))) : 0;
    const left = presses.map((p) => p - late), caught = [], missed = [];
    for (const c of changes) {
      let k = -1;
      left.forEach((p, i) => { if (Math.abs(p - c) <= within && (k < 0 || Math.abs(p - c) < Math.abs(left[k] - c))) k = i; });
      if (k < 0) missed.push(c); else { caught.push(c); left.splice(k, 1); }
    }
    return { caught, missed, extra: left.length, late };
  }

  // do the changes come at an even pace? null when there are too few to say
  function even(changes) {
    if (changes.length < 4) return null;
    const d = changes.slice(1).map((c, i) => c - changes[i]), m = d.reduce((a, b) => a + b, 0) / d.length;
    return Math.sqrt(d.reduce((s, x) => s + (x - m) ** 2, 0) / d.length) / m < 0.25;
  }

  // each part after the first: is it new, or has it come back?
  function returns(parts) {
    const seen = new Set();
    return parts.map((p) => { const isNew = !seen.has(p.l); seen.add(p.l); return { t: p.t, label: p.l, isNew }; }).slice(1);
  }

  globalThis.Student = { tapTempo, sameFeel, match, even, returns };
})();
