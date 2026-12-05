// Homepage behaviour: the algorithm pills, θ slider, shuffled orders, legend, method
// section, cluster.py console and theme toggle. The static HTML is the TS state.

import { ALGS } from "./content.js";
import { blobs, run, spirals } from "./algos.js";
import { createTerrain } from "./terrain.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);

// TS and TB share one sheet so the fix is visible; the others get their own ground.
const SHEET = blobs(136, 8);
const DATA = { TS: SHEET, TB: SHEET, TSR: blobs(27, 8), TBK: blobs(170, 7), TBSCAN: spirals() };
const TRUE_K = { TS: 8, TB: 8, TSR: 8, TBK: 7, TBSCAN: 2 };
const API = "docs/api/thetan.berserker/";
const INSTALL_NOTE = {
  TSR: `TSR is described in the paper and built from TS, which ships in the package. <a href="docs/api/thetan.core/">TS in the API reference</a>`,
  TBK: `TBK ships in the same package as <code>tbk</code>. <a href="${API}">API reference</a>`,
  TBSCAN: `TBSCAN ships in the same package as <code>tbscan</code>. <a href="${API}">API reference</a>`,
};

const site = $(".site");
const slider = $("#theta");
const state = { alg: ALGS[0], theta: ALGS[0].theta.value, seed: 7, result: null, data: null };
let terrain = null, lastBloom = null;

// ---------- theme ----------
const root = document.documentElement;
const themeBtn = $(".theme");
const syncTheme = () => {
  themeBtn.setAttribute("aria-label", `Switch to ${root.dataset.theme === "light" ? "dark" : "light"} mode`);
  if (!terrain) return;
  const css = getComputedStyle(site), v = (k) => css.getPropertyValue(k).trim();
  terrain.setPalette({ ground: v("--bg"), contour: v("--contour"), ink: v("--ink"), acc: v("--acc"), spur: v("--spur"), tint: parseFloat(v("--tint")) || 0.9, grid: parseFloat(v("--grid")) || 0.14 });
};
themeBtn.addEventListener("click", () => {
  const next = root.dataset.theme === "light" ? "dark" : "light";
  root.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch {}
  syncTheme();
});

// ---------- legend ----------
const LEG = {
  centroid: `<svg viewBox="0 0 16 16" aria-hidden="true"><path class="fill" d="M8 14 2 3h12Z"/></svg>Centroid`,
  terr: `<svg viewBox="0 0 16 16" aria-hidden="true"><circle class="terr" cx="8" cy="8" r="6"/></svg>Territory within θ, to scale`,
  hatch: `<svg viewBox="0 0 16 16" aria-hidden="true"><circle class="hatch" cx="8" cy="8" r="6"/></svg>Double-counted (TB fixes it)`,
  soft: (t) => `<svg viewBox="0 0 16 16" aria-hidden="true"><circle class="fill soft" cx="8" cy="8" r="3"/></svg>${t}`,
  link: `<svg viewBox="0 0 16 16" aria-hidden="true"><path class="stroke" d="M2 12 8 6l6 2"/></svg>Density link`,
  contour: `<svg viewBox="0 0 16 16" aria-hidden="true"><path class="contour" d="M1 11c3-5 6 1 7-3s4-3 7-4"/></svg>Density contour`,
  grid: `<svg viewBox="0 0 16 16" aria-hidden="true"><path class="grid" d="M1 5.5h14M1 10.5h14M5.5 1v14M10.5 1v14"/></svg>Grid square: 2 × 2 data units`,
};
const legendItems = (id) => [
  LEG.centroid,
  id !== "TBSCAN" && LEG.terr,
  id === "TS" && LEG.hatch,
  id === "TSR" && LEG.soft("Centroid from one shuffle"),
  id === "TBK" && LEG.soft("TB seed"),
  id === "TBSCAN" && LEG.link,
  LEG.contour,
  LEG.grid,
].filter(Boolean).map((h) => `<li>${h}</li>`).join("");

// ---------- algorithm switch ----------
function renderAlg() {
  const a = state.alg;
  site.dataset.alg = a.id;
  $(".hero").setAttribute("aria-label", a.name);
  $(".frame .tr").textContent = `Sheet ${ALGS.indexOf(a) + 1} of 5 · ${a.id}`;
  $(".frame .tl").textContent = `n = ${DATA[a.id].length} · d = 2`;
  for (const b of $$(".layers button")) {
    const on = b.dataset.alg === a.id;
    b.setAttribute("aria-selected", on);
    b.tabIndex = on ? 0 : -1;
  }
  // new spans so the headline's rise animation plays again
  $(".hero h1").innerHTML = `<span>${a.headline[0]}</span> <span>${a.headline[1]}</span>`;
  $(".lede").innerHTML = `<strong>${a.name}</strong> ${a.lede}`;
  Object.assign(slider, { min: a.theta.min, max: a.theta.max, step: a.theta.step });
  slider.value = state.theta;
  $(".legend ul").innerHTML = legendItems(a.id);
  $(".method .head h2").textContent = `How ${a.name} works`;
  $(".steps").innerHTML = a.steps.map((s) => `<li><h3>${s.title}</h3><p>${s.body}</p></li>`).join("");
  const note = $(".method-note");
  note.hidden = !a.note;
  note.textContent = a.note || "";
  $(".pseudo figcaption").textContent = `${a.id}, in pseudocode`;
  $(".pseudo code").textContent = a.code.join("\n");
  const inote = $(".install .note");
  inote.hidden = !INSTALL_NOTE[a.id];
  inote.innerHTML = INSTALL_NOTE[a.id] || "";
}

// ---------- a run: θ, seed or algorithm changed ----------
function update() {
  const { alg: a, theta, seed } = state;
  const data = DATA[a.id], trueK = TRUE_K[a.id];
  const r = (state.result = run(a.id, data, theta, seed));
  $(".knob output").textContent = theta.toFixed(a.theta.step < 0.1 ? 2 : 1);
  slider.style.setProperty("--p", `${((theta - a.theta.min) / (a.theta.max - a.theta.min)) * 100}%`);
  const found =
    a.id === "TBSCAN" ? `${r.k} shapes from ${r.centroids.length} linked centroids`
    : a.id === "TSR" ? `${r.k} clusters from ${r.ghosts.length} shuffle centroids`
    : `${r.k} clusters found`;
  $("#readout").innerHTML = `<b>${found}</b> · ${trueK} true` + (r.spurious.length ? ` · <em>${r.spurious.length} double-counted</em>` : "");
  // the ordering problem, made visible: the same data in six shuffled orders
  $(".orders ol").innerHTML = [0, 1, 2, 3, 4, 5]
    .map((i) => (i === 0 ? r.k : run(a.id, data, theta, seed + i).k))
    .map((k, i) => `<li class="${k === trueK ? "hit" : "miss"}${i === 0 ? " now" : ""}">${k}</li>`)
    .join("");
  hideTip();
  if (!terrain) return;
  if (data !== state.data) { terrain.setData(data); state.data = data; }
  // a θ-only change (dragging the slider) updates in place; anything else blooms
  const bloom = `${a.id}-${seed}`;
  terrain.setRun(r, theta, bloom !== lastBloom);
  lastBloom = bloom;
}

function choose(id) {
  state.alg = ALGS.find((a) => a.id === id);
  state.theta = state.alg.theta.value;
  renderAlg();
  syncTheme(); // the accent follows the algorithm
  update();
}

$(".layers").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (b && b.dataset.alg !== state.alg.id) choose(b.dataset.alg);
});
$(".layers").addEventListener("keydown", (e) => {
  const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
  if (!d) return;
  e.preventDefault();
  const next = ALGS[(ALGS.indexOf(state.alg) + d + ALGS.length) % ALGS.length];
  choose(next.id);
  $(`#tab-${next.id}`).focus();
});
slider.addEventListener("input", () => { state.theta = +slider.value; update(); });
$(".orders .shuffle").addEventListener("click", () => { state.seed += 6; update(); });

// ---------- centroid tooltip ----------
const tip = $(".tip");
function hideTip() { tip.hidden = true; }
function onHover(h) {
  const c = h && state.result.centroids[h.i];
  if (!c) return hideTip();
  tip.innerHTML = `Centroid ${h.i + 1}<span>(${c[0].toFixed(2)}, ${c[1].toFixed(2)})</span>`;
  tip.style.left = `${h.x}px`;
  tip.style.top = `${h.y}px`;
  tip.hidden = false;
}

// ---------- copy buttons ----------
const consoleSrc = $(".console-code code").textContent;
for (const btn of $$("[data-copy]")) {
  btn.addEventListener("click", async () => {
    const text = btn.closest(".console") ? consoleSrc : btn.closest("figure").querySelector("code").textContent;
    try {
      await navigator.clipboard.writeText(text);
      btn.textContent = "Copied";
      setTimeout(() => (btn.textContent = "Copy"), 1600);
    } catch {}
  });
}

// ---------- cluster.py console: highlighted code, then a run when it scrolls into view ----------
const PY = /(#.*$)|(f?"(?:[^"\\]|\\.)*")|\b(import|from|as)\b|\b(print|len)\b|\b(\d+(?:\.\d+)?)\b|\b(TS|TB)\b/gm;
const highlight = (src) => {
  let out = "", last = 0;
  for (const m of src.matchAll(PY)) {
    const cls = m[1] ? "c" : m[2] ? "s" : m[3] ? "k" : m[4] ? "b" : m[5] ? "n" : "f";
    out += esc(src.slice(last, m.index)) + `<span class="${cls}">${esc(m[0])}</span>`;
    last = m.index + m[0].length;
  }
  return out + esc(src.slice(last));
};
$(".console-code code").innerHTML = consoleSrc
  .split("\n")
  .map((l, i) => `<span class="ln"><span class="no" aria-hidden="true">${i + 1}</span>${highlight(l)}\n</span>`)
  .join("");

{
  const X = SHEET, plot = $(".plot");
  const r = run("TB", X, 3.6), C = [...r.centroids, ...r.spurious];
  const labels = X.map(([x, y]) => {
    let bi = 0, bd = Infinity;
    C.forEach(([cx, cy], i) => { const d = (x - cx) ** 2 + (y - cy) ** 2; if (d < bd) { bd = d; bi = i; } });
    return bi;
  });
  // a square viewBox centred on the sheet, 1 unit of margin
  const xs = X.map((p) => p[0]), ys = X.map((p) => -p[1]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
  const h = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) / 2 + 1;
  plot.setAttribute("viewBox", [cx - h, cy - h, 2 * h, 2 * h].map((v) => v.toFixed(2)).join(" "));
  plot.setAttribute("aria-label", `${X.length} synthetic points coloured by their ${r.k} clusters`);
  plot.innerHTML = X.map(([x, y], i) => `<circle cx="${x}" cy="${-y}" r="0.23" style="transition-delay:${(i % 60) * 6}ms"/>`).join("");
  const CAT = ["var(--c-ts)", "var(--c-tb)", "var(--c-tsr)", "var(--c-tbk)", "var(--c-tbscan)", "var(--ink)"];
  const io = new IntersectionObserver(([e]) => {
    if (!e.isIntersecting) return;
    io.disconnect();
    $$("circle", plot).forEach((c, i) => (c.style.fill = CAT[labels[i] % CAT.length]));
    plot.insertAdjacentHTML("beforeend", C.map(([x, y]) => `<path class="tri" d="M${x - 0.66} ${-y - 0.6}h1.32l-0.66 1.14Z"/>`).join(""));
    plot.classList.add("done");
    $(".term .caret").outerHTML = `<p class="result"><b>${r.k}</b> clusters</p>`;
  }, { threshold: 0.5 });
  io.observe($(".console"));
}

// ---------- start ----------
renderAlg();
syncTheme();
update();
createTerrain($(".terrain"), onHover).then((t) => {
  if (!t) return;
  terrain = t;
  syncTheme();
  update();
});
