// theme.js: Auto / Dark / Light, shared by every page. Load it in <head> so the first paint is already right.
// Sets globalThis.PlayTheme = { mode, dark, cycle, palette, onChange }. The colours themselves live in app.css.
(function () {
  "use strict";
  const KEY = "playthatTheme", MODES = ["auto", "dark", "light"], root = document.documentElement;
  const system = matchMedia("(prefers-color-scheme: dark)"), listeners = new Set();
  let mode = "auto", colours = null;
  try { if (MODES.includes(localStorage.getItem(KEY))) mode = localStorage.getItem(KEY); } catch (_) { /* storage blocked */ }

  function apply() {
    root.dataset.theme = mode;
    colours = null;
    listeners.forEach((f) => f(mode));
  }
  // canvases cannot use var(): resolve the design tokens to real colours once per theme
  function palette() {
    if (colours) return colours;
    const probe = document.body.appendChild(document.createElement("span"));
    colours = {};
    for (const k of ["ink", "bg", "canvas", "surface", "muted", "line", "voc", "mel", "bass", "sug", "flow", "now"]) {
      probe.style.color = `var(--${k})`;
      colours[k] = getComputedStyle(probe).color;
    }
    probe.remove();
    return colours;
  }

  document.addEventListener("DOMContentLoaded", () => {   // the button every page has in its top bar
    const b = document.getElementById("themeBtn");
    if (!b) return;
    const show = () => { b.textContent = mode[0].toUpperCase() + mode.slice(1); b.title = `Colours: ${mode}. Click to change`; };
    b.onclick = globalThis.PlayTheme.cycle; listeners.add(show); show();
  });
  system.addEventListener("change", apply);
  apply();
  globalThis.PlayTheme = {
    mode: () => mode,
    dark: () => mode === "dark" || (mode === "auto" && system.matches),
    cycle() {
      mode = MODES[(MODES.indexOf(mode) + 1) % MODES.length];
      try { localStorage.setItem(KEY, mode); } catch (_) { /* storage blocked */ }
      apply();
    },
    palette,
    onChange(f) { listeners.add(f); return () => listeners.delete(f); },
  };
})();
