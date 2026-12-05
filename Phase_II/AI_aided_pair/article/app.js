/* ==========================================================================
   What the model knows, and what it uses
   Vanilla SVG, no dependencies.
   ========================================================================== */
(() => {
"use strict";

const NS = "http://www.w3.org/2000/svg";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const tip = $("#tooltip");

/* ------------------------------------------------------------------ utils */
function E(tag, attrs = {}, parent = null) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) n.setAttribute(k, v);
  }
  if (parent) parent.appendChild(n);
  return n;
}
function clear(n) { while (n.firstChild) n.removeChild(n.firstChild); }
function txt(parent, x, y, s, attrs = {}) {
  const t = E("text", { x, y, ...attrs }, parent);
  t.textContent = s;
  return t;
}
function lin(d0, d1, r0, r1) {
  const f = v => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
  f.inv = v => d0 + ((v - r0) / (r1 - r0)) * (d1 - d0);
  return f;
}
function ticks(a, b, n = 5) {
  const span = b - a;
  if (span <= 0) return [a];
  const step0 = Math.pow(10, Math.floor(Math.log10(span / n)));
  const err = span / n / step0;
  const mult = err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1;
  const s = step0 * mult;
  const out = [];
  for (let v = Math.ceil(a / s) * s; v <= b + 1e-9; v += s) out.push(+v.toFixed(6));
  return out;
}
function fmt(v, d = 0) {
  if (v === null || v === undefined || !isFinite(v)) return "—";
  return Number(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
}
function signed(v, d = 0) {
  if (v === null || v === undefined || !isFinite(v)) return "—";
  return (v > 0 ? "+" : "") + fmt(v, d);
}
function linePath(pts) {
  return pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join("");
}
function hex(c) {
  const h = c.replace("#", "");
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}
function ramp(colors, t) {
  t = Math.max(0, Math.min(1, t));
  const n = colors.length - 1;
  const i = Math.min(n - 1, Math.floor(t * n));
  const f = t * n - i;
  const a = hex(colors[i]), b = hex(colors[i + 1]);
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * f)},${Math.round(a[1] + (b[1] - a[1]) * f)},${Math.round(a[2] + (b[2] - a[2]) * f)})`;
}
const DIV = ["#b91c1c", "#f4f6f9", "#1d4ed8"];
const SEQ = ["#eef4fb", "#93c5fd", "#2563eb", "#0b2a6b"];
const COV = ["#fde2e1", "#fbd38d", "#9ae6b4", "#2f855a"];
function divColor(v, m) { return ramp(DIV, (v / m + 1) / 2); }
function seqColor(v, lo, hi) { return ramp(SEQ, (v - lo) / (hi - lo + 1e-9)); }
function covColor(v) { return ramp(COV, v); }

const C = {
  ink: "#1a202c", muted: "#5f6b7a", faint: "#8a94a3", rule: "#e3e8ef",
  accent: "#2b6cb0", teal: "#2c7a7b", green: "#2f855a", amber: "#b7791f",
  red: "#c53030", purple: "#6b46c1", slate: "#64748b",
};
const CLUSTER = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#64748b"];
const SEASON = { 0: ["winter", "#2563eb"], 1: ["spring", "#059669"], 2: ["summer", "#d97706"], 3: ["autumn", "#7c3aed"] };
const STRATUM = {
  heavy_rain_counterfactual: ["storm", "#0e7490"],
  monday_rush_underprediction: ["Monday rush", "#c53030"],
  severe_overprediction: ["over-prediction", "#6b46c1"],
  well_predicted_baseline: ["well predicted", "#2f855a"],
};

/* tooltip */
function tipMove(e) {
  tip.style.left = e.clientX + "px";
  tip.style.top = e.clientY + "px";
}
function tipify(node, html) {
  node.addEventListener("mouseenter", e => { tip.innerHTML = html; tip.classList.add("on"); tipMove(e); });
  node.addEventListener("mousemove", tipMove);
  node.addEventListener("mouseleave", () => tip.classList.remove("on"));
}
function bindTips(root) {
  $$("[data-tip]", root).forEach(n => {
    n.addEventListener("mouseenter", e => { tip.innerHTML = n.dataset.tip; tip.classList.add("on"); tipMove(e); });
    n.addEventListener("mousemove", tipMove);
    n.addEventListener("mouseleave", () => tip.classList.remove("on"));
  });
}

/* readers */
const heroWindows = DATA.hero.windows;
const heroIndexByIdx = new Map(heroWindows.map((w, i) => [w.idx, i]));

/* ========================================================================
   progress + toc
   ======================================================================== */
const progress = $("#progress");
addEventListener("scroll", () => {
  const h = document.documentElement;
  const p = h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight);
  progress.style.width = (p * 100).toFixed(2) + "%";
}, { passive: true });

const tocLinks = $$("nav.toc a");
const secObserver = new IntersectionObserver(entries => {
  entries.forEach(en => {
    if (!en.isIntersecting) return;
    const id = en.target.id;
    tocLinks.forEach(a => a.classList.toggle("active", a.getAttribute("href") === "#" + id));
  });
}, { rootMargin: "-25% 0px -65% 0px" });
$$("section[id]").forEach(s => secObserver.observe(s));

/* ========================================================================
   FIGURE 1 — hero forecast explorer
   ======================================================================== */
(function hero() {
  const host = $("#hero-chart");
  const controls = $("#hero-controls");
  if (!host || !controls) return;

  let i = Math.max(0, heroIndexByIdx.get(DATA.hero.presets.storm) ?? 0);
  const W = 1040, H = 360, m = { l: 56, r: 18, t: 14, b: 46 };

  const years = [...new Set(heroWindows.map(w => new Date(w.start.replace(" ", "T")).getFullYear()))].sort();
  controls.innerHTML = `
    <label>year <select id="hero-year">${years.map(y => `<option value="${y}">${y}</option>`).join("")}</select></label>
    <label>window <input id="hero-slider" type="range" min="0" max="${heroWindows.length - 1}" value="${i}" step="1"></label>
    <span class="val" id="hero-count"></span>
    <span class="val" id="hero-date"></span>
    <div class="btn-group" id="hero-presets">
      <button class="chip" data-preset="storm">wettest</button>
      <button class="chip" data-preset="worst">worst</button>
      <button class="chip" data-preset="best">best</button>
      <button class="chip" data-preset="under">most under-predicted</button>
    </div>
    <span class="val" id="hero-stats"></span>`;

  const slider = $("#hero-slider");
  const count = $("#hero-count");
  const stats = $("#hero-stats");
  const dateVal = $("#hero-date");
  const yearSel = $("#hero-year");

  function draw() {
    const w = heroWindows[i];
    clear(host);
    const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Forecast versus actual" }, host);

    const vals = w.actual.concat(w.p90, w.p10);
    const ymax = Math.max(...vals) * 1.06;
    const ymin = Math.min(0, ...w.p10) * 1.02;
    const x = lin(0, 167, m.l, W - m.r);
    const y = lin(ymin, ymax, H - m.b, m.t);
    const zeroY = y(0);
    const pmax = Math.max(0.2, ...w.precip);
    const ph = 0.20 * (H - m.b - m.t);
    const py = lin(0, pmax, 0, ph);

    /* grid */
    const g = E("g", { class: "grid" }, svg);
    ticks(ymin, ymax, 5).forEach(v => {
      if (Math.abs(v) > 1e-9) E("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }, g);
      txt(svg, m.l - 10, y(v) + 4, fmt(v), { "text-anchor": "end", class: "axis-lbl", fill: C.faint, "font-size": 11 });
    });
    if (ymin < 0) E("line", { x1: m.l, x2: W - m.r, y1: zeroY, y2: zeroY, stroke: "#cbd5e1" }, svg);

    /* precipitation */
    const pb = E("g", {}, svg);
    w.precip.forEach((p, k) => {
      if (p <= 0.01) return;
      const h = Math.max(1, py(p));
      E("rect", { x: x(k) - 2.2, y: zeroY - h, width: 4.4, height: h, fill: C.teal, opacity: 0.30 }, pb);
    });
    txt(svg, W - m.r, H - m.b + 30, "precipitation", { "text-anchor": "end", fill: C.teal, "font-size": 10.5 });

    /* band */
    const top = w.p90.map((v, k) => [x(k), y(v)]);
    const bot = w.p10.map((v, k) => [x(k), y(v)]).reverse();
    E("path", {
      /* close the interval by continuing the lower boundary; using slice(1)
         on a "M..." path silently dropped the lineto command and drew a
         horizontal artefact across the plot. */
      d: linePath(top) + linePath(bot).replace(/^M/, "L") + "Z",
      fill: "rgba(43,108,176,0.14)", stroke: "none",
    }, svg);

    /* lines */
    E("path", { d: linePath(w.actual.map((v, k) => [x(k), y(v)])), fill: "none", stroke: C.ink, "stroke-width": 2.1 }, svg);
    E("path", { d: linePath(w.p50.map((v, k) => [x(k), y(v)])), fill: "none", stroke: C.accent, "stroke-width": 2.1 }, svg);

    /* axes */
    for (let h = 0; h <= 168; h += 24) {
      E("line", { x1: x(h), x2: x(h), y1: H - m.b, y2: H - m.b + 5, stroke: "#cbd5e1" }, svg);
      const d = new Date(w.start.replace(" ", "T"));
      d.setHours(d.getHours() + h);
      txt(svg, x(h), H - m.b + 19, d.toLocaleDateString("en-US", { month: "short", day: "numeric" }),
          { "text-anchor": "middle", fill: C.faint, "font-size": 10.5 });
      if (h === 0) {
        txt(svg, x(h), H - m.b + 32, d.getFullYear(), { "text-anchor": "middle", fill: C.ink, "font-size": 10, "font-weight": 700 });
      }
    }
    txt(svg, m.l - 10, m.t - 2, "rides/hour", { "text-anchor": "end", fill: C.faint, "font-size": 10.5 });

    /* hover */
    const hover = E("g", {}, svg);
    const overlay = E("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, class: "hit" }, svg);
    overlay.addEventListener("mousemove", ev => {
      const r = svg.getBoundingClientRect();
      const px = ((ev.clientX - r.left) / r.width) * W;
      const k = Math.max(0, Math.min(167, Math.round(x.inv(px))));
      clear(hover);
      E("line", { x1: x(k), x2: x(k), y1: m.t, y2: H - m.b, stroke: "#94a3b8", "stroke-dasharray": "3 3" }, hover);
      [[w.actual[k], C.ink], [w.p50[k], C.accent], [w.p10[k], "#93c5fd"], [w.p90[k], "#93c5fd"]].forEach(([v, c]) => {
        E("circle", { cx: x(k), cy: y(v), r: 3.6, fill: "#fff", stroke: c, "stroke-width": 2 }, hover);
      });
      const d = new Date(w.start.replace(" ", "T"));
      d.setHours(d.getHours() + k);
      tip.innerHTML = `<b>${d.toLocaleString("en-US", { weekday: "short", year: "numeric", month: "short", day: "numeric", hour: "2-digit" })}</b><br>
        actual ${fmt(w.actual[k])} · p50 ${fmt(w.p50[k])}<br>
        interval ${fmt(w.p10[k])} – ${fmt(w.p90[k])} · rain ${fmt(w.precip[k], 2)} mm`;
      tip.classList.add("on");
      tipMove(ev);
    });
    overlay.addEventListener("mouseleave", () => { clear(hover); tip.classList.remove("on"); });

    /* readouts */
    count.textContent = `${i + 1} / ${heroWindows.length}`;
    const start = new Date(w.start.replace(" ", "T"));
    const end = new Date(start); end.setHours(end.getHours() + 167);
    const fmtDate = d => d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
    dateVal.textContent = `${fmtDate(start)} → ${fmtDate(end)}`;
    stats.textContent = `MAE ${fmt(w.mae, 1)} · bias ${signed(w.bias, 1)} · rain ${fmt(w.rain, 1)} mm · ${fmt(w.temp, 1)} °C`;
    yearSel.value = String(start.getFullYear());
    $$("#hero-presets .chip").forEach(b => b.classList.remove("active"));
    for (const [key, idx] of Object.entries(DATA.hero.presets)) {
      if (w.idx === idx) $(`#hero-presets [data-preset="${key}"]`)?.classList.add("active");
    }
    slider.value = i;
  }

  slider.addEventListener("input", () => { i = +slider.value; draw(); });
  yearSel.addEventListener("change", () => {
    const y = +yearSel.value;
    const first = heroWindows.findIndex(w => new Date(w.start.replace(" ", "T")).getFullYear() === y);
    if (first >= 0) { i = first; draw(); }
  });
  $("#hero-presets").addEventListener("click", ev => {
    const b = ev.target.closest("button[data-preset]");
    if (!b) return;
    const idx = DATA.hero.presets[b.dataset.preset];
    i = heroIndexByIdx.get(idx) ?? 0;
    draw();
  });
  draw();
})();





/* ========================================================================
   EVIDENCE MAP - Phase I symptom -> Phase II mechanism
   ======================================================================== */
(function failureMap() {
  const host = $("#failure-map");
  if (!host) return;
  const R = DATA.representation.series;
  const rainLast = Math.abs(DATA.rain.pdp.model[DATA.rain.pdp.model.length - 1]);
  const rain20 = Math.abs(DATA.rain.observed.drop[DATA.rain.observed.drop.length - 1]);
  const rainStart = R.is_rainy_patch[1];
  const rainEnd = R.is_rainy_patch[5];
  const rainAmountEnd = R.rain_mm[R.rain_mm.length - 1];
  const weekendEnd = R.is_weekend_patch[R.is_weekend_patch.length - 1];
  const holAttn = DATA.causal.attention.mean.is_holiday[5] * 100;
  const shap = Object.fromEntries(DATA.iml.shapley.map(x => [x.branch, x.share * 100]));
  const none = (DATA.insights.calibration || []).find(x => x.bin === "none") || { coverage: 0.874 };
  const heavy = (DATA.insights.calibration || []).find(x => x.bin === "heavy") || { coverage: 0.50 };
  const wk = (DATA.behavior.weekendHour || []).find(d => d.weekend === 1 && d.hour === 10) || { bias: 89.8 };

  function miniLine(values, color, invert) {
    const W = 168, H = 54, pad = 6;
    const lo = Math.min(...values), hi = Math.max(...values);
    const x = i => pad + (i / (values.length - 1)) * (W - 2 * pad);
    const y = v => H - pad - ((v - lo) / Math.max(1e-6, hi - lo)) * (H - 2 * pad);
    const pts = values.map((v, i) => [x(i), y(v)]);
    const d = pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join("");
    const dots = pts.map((p, i) => `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="${i === values.length - 1 ? 3 : 2}" fill="#fff" stroke="${color}" stroke-width="1.6"/>`).join("");
    const last = values[values.length - 1];
    return `<svg viewBox="0 0 ${W} ${H}" class="fm-spark" aria-hidden="true">
      <path d="${d}" fill="none" stroke="${color}" stroke-width="2.4"/>${dots}
      <text x="${W - 2}" y="${y(last) - 7}" text-anchor="end" fill="${color}" font-size="9" font-weight="700">${last.toFixed(2)}</text>
      <text x="2" y="10" fill="#8a94a3" font-size="8.5">${invert ? "low → high" : ""}</text>
    </svg>`;
  }

  function miniTwoBars(a, b, labelA, labelB, colorA, colorB, suffix = "%", digits = 1) {
    const W = 168, H = 58, max = Math.max(a, b, 1);
    const bar = (v, y, color) => `<rect x="0" y="${y}" width="${Math.max(2, (v / max) * 120)}" height="9" rx="2" fill="${color}" opacity=".9"/>`;
    const wa = Math.max(2, (a / max) * 120), wb = Math.max(2, (b / max) * 120);
    return `<svg viewBox="0 0 ${W} ${H}" class="fm-spark" aria-hidden="true">
      <text x="0" y="9" fill="#5f6b7a" font-size="8.5">${labelA}</text>
      ${bar(a, 12, colorA)}
      <text x="${wa + 4}" y="20" fill="#1a202c" font-size="8.5" font-weight="700">${a.toFixed(digits)}${suffix}</text>
      <text x="0" y="37" fill="#5f6b7a" font-size="8.5">${labelB}</text>
      ${bar(b, 40, colorB)}
      <text x="${wb + 4}" y="48" fill="#1a202c" font-size="8.5" font-weight="700">${b.toFixed(digits)}${suffix}</text>
    </svg>`;
  }

  const rows = [
    {
      tag: "Rain",
      symptom: "The forecast barely responds to future rain.",
      numbers: `model flattens at ${rainLast.toFixed(2)} rides/h; data ${rain20.toFixed(0)} at 10+ mm/h`,
      spark: miniLine(R.is_rainy_patch, C.teal, false),
      evidence: `rain AUC ${rainStart} → ${rainEnd.toFixed(3)} at block 9 · rain amount R² 0.55 → ${rainAmountEnd.toFixed(2)} · Shapley ${shap.precip.toFixed(1)}%`,
      mech: "Encoded early, then routed away. Dry-direction patching recovery falls from 1.00 at the input to 0.07 at block 7 and 0.00 at the final block.",
      goto: "scrolly-probes,fig-patch,fig-iml-shapley",
    },
    {
      tag: "Calendar",
      symptom: "The weekly shape is systematic; weather adds almost nothing.",
      numbers: `calendar explains 59.3% of forecast variance; weather adds 0.6 pp`,
      spark: miniLine(R.is_weekend_patch, C.green, true),
      evidence: `weekend AUC 0.496 → ${weekendEnd.toFixed(3)} · mLSTM memory 372–2,405 h · sLSTM reset ≈62 h`,
      mech: "The long-lived mLSTM state carries the calendar; the fast sLSTM forgets short weather. Weekend midday bias is +" + wk.bias.toFixed(0) + " rides/h.",
      goto: "fig-xlstm-gates,fig-xlstm-states",
    },
    {
      tag: "Holiday",
      symptom: "Holiday errors are large and split by the sign of the anomaly.",
      numbers: `Thanksgiving −288, July 4 +76 rides/h; coverage 0.41–0.62 on the five negative-bias holidays`,
      spark: miniTwoBars(holAttn, shap.holiday, "attention", "Shapley", C.slate, C.amber),
      evidence: `late target→holiday attention ${holAttn.toFixed(1)}% · holiday Shapley ${shap.holiday.toFixed(1)}% · ablation ≤0.25 rides/h`,
      mech: "The late layers read the flag, but its value is near zero. The forecast falls back on the weekday template, so the error sign is the holiday's true sign.",
      goto: "fig-attention,fig-iml-shapley",
    },
    {
      tag: "Interval",
      symptom: "The band does not widen when the weather turns.",
      numbers: `80% coverage ${(none.coverage * 100).toFixed(0)}% dry → ${(heavy.coverage * 100).toFixed(0)}% heavy rain`,
      spark: miniTwoBars(0.84, 0.59, "width–demand", "width–error", C.accent, C.red, "", 2),
      evidence: `width correlates 0.84 with demand but 0.59 with window error; error/width 0.28 → 0.69`,
      mech: "The quantile head scales with the demand level, not with input difficulty. Rain never reaches the uncertainty.",
      goto: "fig-regimes,fig-really",
    },
  ];

  const header = `<div class="fm-head">
    <span>Phase I symptom</span><span>Phase II measurement</span><span>Mechanism</span>
  </div>`;
  host.innerHTML = header + rows.map(r => `
    <div class="fm-row" data-goto="${r.goto}" role="button" tabindex="0" aria-label="Open evidence for ${r.tag}">
      <div class="fm-sym">
        <span class="fm-tag">${r.tag}</span>
        <b>${r.symptom}</b>
        <p>${r.numbers}</p>
      </div>
      <div class="fm-evi">
        ${r.spark}
        <p>${r.evidence}</p>
      </div>
      <div class="fm-mech">
        <b>${r.mech}</b>
        <span class="fm-link">Open the evidence →</span>
      </div>
    </div>`).join("");

  function go(row) {
    const id = (row.dataset.goto || "").split(",")[0].trim();
    const target = document.getElementById(id);
    if (!target) return;
    target.scrollIntoView({ behavior: "smooth", block: "center" });
    target.classList.add("is-pulse");
    setTimeout(() => target.classList.remove("is-pulse"), 1400);
  }
  host.addEventListener("click", e => {
    const row = e.target.closest(".fm-row");
    if (row) go(row);
  });
  host.addEventListener("keydown", e => {
    if (e.key !== "Enter" && e.key !== " ") return;
    const row = e.target.closest(".fm-row");
    if (row) { e.preventDefault(); go(row); }
  });
})();

/* ========================================================================
   PROBES + CAUSAL USE - knows vs uses
   ======================================================================== */
(function probes() {
  const host = $("#probe-chart");
  if (!host) return;
  const layers = DATA.representation.layers;
  const series = DATA.representation.series;
  const occ = DATA.representation.occlusion;
  const strata = DATA.representation.strata;
  const tickLabels = ["in", "1", "3", "5", "7", "9", "11"];
  const layerIdx = [0, 1, 2, 3, 4, 5, 6];

  let focus = "all";

  const controls = $("#probe-controls");
  if (controls) {
    controls.innerHTML = `
      <div class="btn-group" id="probe-focus">
        <button class="chip active" data-f="all">all probes</button>
        <button class="chip" data-f="rain">rain</button>
        <button class="chip" data-f="weekend">weekend</button>
        <button class="chip" data-f="temp">temperature</button>
      </div>
      <span class="val" id="probe-note">AUC and R&sup2; are different metrics</span>`;
  }

  function draw() {
    clear(host);
    const W = 1080, H = 690;
    const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);

    /* ---------------- panel A: classification AUC ---------------- */
    const A = { x0: 62, x1: 505, y0: 300, y1: 62 };
    const xA = lin(0, 6, A.x0, A.x1);
    const yA = lin(0.4, 1.03, A.y0, A.y1);
    txt(svg, A.x0, 30, "a. what is decodable: classification", { class: "chart-title" });
    txt(svg, A.x0, 46, "linear probe AUC, grouped by window", { class: "chart-sub" });
    [0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach(v => {
      E("line", { x1: A.x0, x2: A.x1, y1: yA(v), y2: yA(v), stroke: v === 0.5 ? "#cbd5e1" : "#eef1f6",
                  "stroke-dasharray": v === 0.5 ? "4 4" : null }, svg);
      txt(svg, A.x0 - 8, yA(v) + 4, v.toFixed(1), { "text-anchor": "end", fill: C.faint, "font-size": 10 });
    });
    txt(svg, A.x1, yA(0.5) - 7, "chance", { "text-anchor": "end", fill: C.faint, "font-size": 9.5 });
    tickLabels.forEach((t, i) => txt(svg, xA(i), A.y0 + 16, t, { "text-anchor": "middle", fill: C.faint, "font-size": 10 }));
    txt(svg, (A.x0 + A.x1) / 2, A.y0 + 34, "layer", { "text-anchor": "middle", fill: C.faint, "font-size": 10 });

    const clf = [
      { key: "is_weekend_patch", label: "weekend", color: C.green, endDy: -10 },
      { key: "is_rainy_patch", label: "rain", color: C.teal, endDy: -10 },
    ];
    clf.forEach(d => {
      const dim = focus !== "all" && focus !== (d.key === "is_weekend_patch" ? "weekend" : "rain");
      E("path", { d: linePath(series[d.key].map((v, i) => [xA(i), yA(v)])),
                  fill: "none", stroke: d.color, "stroke-width": 3, opacity: dim ? 0.17 : 0.95 }, svg);
      series[d.key].forEach((v, i) => {
        const c = E("circle", { cx: xA(i), cy: yA(v), r: 4.2, fill: "#fff", stroke: d.color,
                                "stroke-width": 2, opacity: dim ? 0.17 : 1 }, svg);
        tipify(c, `<b>${d.label}</b><br>layer ${tickLabels[i]}<br>AUC ${v.toFixed(3)}`);
      });
      const v = series[d.key][6];
      txt(svg, A.x1 + 8, yA(v) + 4 + d.endDy, `${d.label} ${v.toFixed(3)}`,
          { fill: dim ? "#cbd5e1" : d.color, "font-size": 10.5, "font-weight": 600 });
    });
    /* block 9 readout marker */
    E("line", { x1: xA(5), x2: xA(5), y1: A.y1, y2: A.y0, stroke: C.accent, "stroke-dasharray": "3 4", opacity: 0.55 }, svg);
    txt(svg, xA(5), A.y1 - 5, "block 9 readout", { "text-anchor": "middle", fill: C.accent, "font-size": 9.5 });
    /* highlight rain at block 9 */
    E("circle", { cx: xA(5), cy: yA(series.is_rainy_patch[5]), r: 6.5, fill: "none",
                  stroke: C.teal, "stroke-width": 1.5 }, svg);
    txt(svg, xA(1) + 7, yA(series.is_rainy_patch[1]) - 8, series.is_rainy_patch[1].toFixed(3), { fill: C.teal, "font-size": 10, "font-weight": 600 });
    

    /* ---------------- panel B: regression R2 ---------------- */
    const B = { x0: 588, x1: 940, y0: 300, y1: 62 };
    const xB = lin(0, 6, B.x0, B.x1);
    const yB = lin(-0.08, 1.02, B.y0, B.y1);
    txt(svg, B.x0, 30, "b. what is decodable: continuous quantity", { class: "chart-title" });
    txt(svg, B.x0, 46, "linear probe R², grouped by window", { class: "chart-sub" });
    [0, 0.25, 0.5, 0.75, 1].forEach(v => {
      E("line", { x1: B.x0, x2: B.x1, y1: yB(v), y2: yB(v), stroke: v === 0 ? "#cbd5e1" : "#eef1f6",
                  "stroke-dasharray": v === 0 ? "4 4" : null }, svg);
      txt(svg, B.x0 - 8, yB(v) + 4, v.toFixed(2), { "text-anchor": "end", fill: C.faint, "font-size": 10 });
    });
    tickLabels.forEach((t, i) => txt(svg, xB(i), B.y0 + 16, t, { "text-anchor": "middle", fill: C.faint, "font-size": 10 }));
    txt(svg, (B.x0 + B.x1) / 2, B.y0 + 34, "layer", { "text-anchor": "middle", fill: C.faint, "font-size": 10 });

    const reg = [
      { key: "rain_mm", label: "rain amount", color: C.teal, dash: "6 4", endDy: 0 },
      { key: "mean_temp", label: "temperature", color: C.amber, dash: null, endDy: -8 },
      { key: "weekend_frac", label: "weekend", color: C.green, dash: "2 4", endDy: 8 },
    ];
    reg.forEach(d => {
      const dim = focus !== "all" && focus !== (d.key === "rain_mm" ? "rain" : d.key === "mean_temp" ? "temp" : "weekend");
      E("path", { d: linePath(series[d.key].map((v, i) => [xB(i), yB(v)])),
                  fill: "none", stroke: d.color, "stroke-width": d.key === "rain_mm" ? 2.4 : 2.8,
                  "stroke-dasharray": d.dash, opacity: dim ? 0.15 : 0.95 }, svg);
      series[d.key].forEach((v, i) => {
        const c = E("circle", { cx: xB(i), cy: yB(v), r: 3.6, fill: "#fff", stroke: d.color,
                                "stroke-width": 2, opacity: dim ? 0.15 : 1 }, svg);
        tipify(c, `<b>${d.label}</b><br>layer ${tickLabels[i]}<br>R² ${v.toFixed(3)}`);
      });
      const v = series[d.key][6];
      txt(svg, B.x1 + 8, yB(v) + 4 + d.endDy, `${d.label} ${v.toFixed(2)}`,
          { fill: dim ? "#cbd5e1" : d.color, "font-size": 10.5, "font-weight": 600 });
    });
    

    /* ---------------- panel C: causal effects ---------------- */
    txt(svg, 62, 356, "c. what the output uses: signed ablation effect", { class: "chart-title" });
    txt(svg, 62, 372, "one dot per Phase I stratum; diamond = mean; each panel has its own scale",
        { class: "chart-sub" });

    const groups = [
      { title: "temperature", scale: 30, variants: [["temp_zero", "set to 0 °C"], ["temp_plus_5c", "+5 °C"]] },
      { title: "rain", scale: 1, variants: [["precip_zero", "set to 0"]] },
      { title: "holiday", scale: 1, variants: [["holiday_zero", "set to 0"]] },
    ];
    const gw = 316, gx0 = 62;
    groups.forEach((g, gi) => {
      const x0 = gx0 + gi * (gw + 18), x1 = x0 + gw;
      const yTop = 396, yBot = 620;
      E("rect", { x: x0, y: yTop, width: gw, height: yBot - yTop, rx: 6, fill: "#fbfcfe", stroke: "#eef1f6" }, svg);
      txt(svg, x0 + 10, yTop + 16, `${g.title}  ·  ±${g.scale} rides/h`, { fill: C.ink, "font-size": 11, "font-weight": 700 });
      const cx = (x0 + x1) / 2;
      const x = lin(-g.scale, g.scale, x0 + 34, x1 - 20);
      E("line", { x1: x(0), x2: x(0), y1: yTop + 28, y2: yBot - 8, stroke: "#cbd5e1" }, svg);
      txt(svg, x(0), yBot - 2, "0", { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 });
      [-g.scale, -g.scale / 2, g.scale / 2, g.scale].forEach(v => {
        E("line", { x1: x(v), x2: x(v), y1: yTop + 28, y2: yBot - 8, stroke: "#f1f5f9" }, svg);
        txt(svg, x(v), yBot - 2, signed(v, g.scale >= 10 ? 0 : 1), { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 });
      });

      g.variants.forEach(([key, label], vi) => {
        const yy = yTop + 62 + vi * 54;
        txt(svg, x0 + 10, yy - 4, label, { fill: C.muted, "font-size": 10.5 });
        E("line", { x1: x0 + 30, x2: x1 - 16, y1: yy + 8, y2: yy + 8, stroke: "#eef1f6" }, svg);
        const vals = occ[key];
        vals.forEach((v, si) => {
          if (v === null || v === undefined) return;
          const [sLabel, sColor] = STRATUM[strata[si]] || [strata[si], C.slate];
          const cxDot = x(v);
          const cyDot = yy + 8 + (si - 1.5) * 3.2;
          const dot = E("circle", { cx: cxDot, cy: cyDot, r: 3.4, fill: sColor, opacity: 0.88 }, svg);
          tipify(dot, `<b>${sLabel}</b><br>${g.title} ${label.replace(/&deg;/g, "°")}<br>Δ p50 ${signed(v, 2)} rides/h`);
        });
        const mean = vals.reduce((a, v) => a + (v || 0), 0) / vals.length;
        E("path", { d: `M${x(mean)},${yy + 2} L${x(mean) + 6},${yy + 8} L${x(mean)},${yy + 14} L${x(mean) - 6},${yy + 8} Z`,
                    fill: C.ink, opacity: 0.85 }, svg);
        txt(svg, x1 - 8, yy + 12, `mean ${signed(mean, 2)}`,
            { "text-anchor": "end", fill: C.ink, "font-size": 10, "font-weight": 600 });
      });
    });

    /* strata legend */
    let lx = 62;
    strata.forEach(s => {
      const [label, color] = STRATUM[s] || [s, C.slate];
      E("circle", { cx: lx + 4, cy: 668, r: 3.6, fill: color }, svg);
      txt(svg, lx + 12, 672, label, { fill: C.muted, "font-size": 9.5 });
      lx += 26 + label.length * 5.2;
    });

    const note = $("#probe-note");
    if (note) {
      note.textContent = focus === "rain"
        ? "rain: presence survives, amount does not"
        : focus === "weekend"
        ? "weekend: classification saturates at 0.996"
        : focus === "temp"
        ? "temperature: decodable and causally used"
        : "AUC and R² are different metrics";
    }
    $$("#probe-focus .chip").forEach(b => b.classList.toggle("active", b.dataset.f === focus));
  }

  if (controls) {
    $("#probe-focus").addEventListener("click", e => {
      const b = e.target.closest("button[data-f]"); if (!b) return;
      focus = b.dataset.f; draw();
    });
  }
  draw();
})();

/* ========================================================================
   RAIN - observed versus model response
   ======================================================================== */
(function rain() {
  const host = $("#rain-chart");
  const controls = $("#rain-controls");
  if (!host || !controls) return;
  const levels = DATA.rain.pdp.level;
  const model = DATA.rain.pdp.model;
  const obs = DATA.rain.observed;
  let level = 5;

  controls.innerHTML = `
    <label>future rain <input id="rain-slider" type="range" min="0.5" max="20" value="${level}" step="0.5"></label>
    <span class="val" id="rain-val">5.0 mm/h</span>
    <div class="btn-group" id="rain-presets">
      <button class="chip" data-r="1">1 mm/h</button>
      <button class="chip active" data-r="5">5 mm/h</button>
      <button class="chip" data-r="20">20 mm/h</button>
    </div>
    <span class="val" id="rain-ratio"></span>`;

  const slider = $("#rain-slider");
  const val = $("#rain-val");
  const ratio = $("#rain-ratio");

  function modelAt(x) {
    for (let i = 1; i < levels.length; i++) {
      if (x <= levels[i]) {
        const t = (x - levels[i - 1]) / Math.max(1e-6, levels[i] - levels[i - 1]);
        return model[i - 1] + t * (model[i] - model[i - 1]);
      }
    }
    return model[model.length - 1];
  }

  function obsAt(x) {
    if (x <= obs.x[0]) return obs.drop[0];
    for (let i = 1; i < obs.x.length; i++) {
      if (x <= obs.x[i]) {
        const t = (x - obs.x[i - 1]) / Math.max(1e-6, obs.x[i] - obs.x[i - 1]);
        return obs.drop[i - 1] + t * (obs.drop[i] - obs.drop[i - 1]);
      }
    }
    return obs.drop[obs.drop.length - 1];
  }

  function draw() {
    clear(host);
    const W = 1080, H = 470;
    const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
    const x = lin(0, 20, 70, 620);

    const dataNow = Math.abs(obsAt(level));
    const modelNow = Math.abs(modelAt(level));

    /* ---------------- observed ---------------- */
    const T = { y0: 225, y1: 54 };
    const yT = lin(5, -200, T.y0, T.y1);
    txt(svg, 70, 30, "a. observed response", { class: "chart-title" });
    txt(svg, 70, 46, "adjusted bin means with 95% CI · steep at low rain, then much flatter", { class: "chart-sub" });
    [0, -100, -200].forEach(v => {
      E("line", { x1: x(0), x2: x(20), y1: yT(v), y2: yT(v), stroke: v === 0 ? "#cbd5e1" : "#eef1f6" }, svg);
      txt(svg, 62, yT(v) + 4, fmt(v), { "text-anchor": "end", fill: C.faint, "font-size": 9.5 });
    });

    /* 95% CI bars behind the binned means */
    obs.x.forEach((xx, i) => {
      if (i === 0) return;
      const X = x(xx);
      E("line", { x1: X, x2: X, y1: yT(obs.lo[i]), y2: yT(obs.hi[i]),
                  stroke: C.teal, "stroke-width": 1.2, opacity: 0.35 }, svg);
      [obs.lo[i], obs.hi[i]].forEach(v => {
        E("line", { x1: X - 3, x2: X + 3, y1: yT(v), y2: yT(v),
                    stroke: C.teal, "stroke-width": 1.2, opacity: 0.35 }, svg);
      });
    });
    E("path", { d: linePath(obs.x.map((xx, i) => [x(xx), yT(obs.drop[i])])),
                fill: "none", stroke: C.teal, "stroke-width": 3.2 }, svg);
    obs.x.forEach((xx, i) => {
      E("circle", { cx: x(xx), cy: yT(obs.drop[i]), r: 3.4,
                    fill: "#fff", stroke: C.teal, "stroke-width": 2 }, svg);
    });
    E("line", { x1: x(level), x2: x(level), y1: T.y1, y2: T.y0, stroke: C.ink, "stroke-dasharray": "3 3", opacity: 0.5 }, svg);
    E("circle", { cx: x(level), cy: yT(-dataNow), r: 6.5, fill: C.teal, stroke: "#fff", "stroke-width": 2 }, svg);

    /* ---------------- model ---------------- */
    const B = { y0: 425, y1: 270 };
    const yB = lin(0, -1.7, B.y0, B.y1);
    txt(svg, 70, 260, "b. model response", { class: "chart-title" });
    txt(svg, 70, 276, "40-window PDP · shaded 95% CI of the mean", { class: "chart-sub" });
    [0, -0.5, -1.0, -1.5].forEach(v => {
      E("line", { x1: x(0), x2: x(20), y1: yB(v), y2: yB(v), stroke: v === 0 ? "#cbd5e1" : "#eef1f6" }, svg);
      txt(svg, 62, yB(v) + 4, v.toFixed(1), { "text-anchor": "end", fill: C.faint, "font-size": 9.5 });
    });
    const pse = DATA.rain.pdp.se;
    const up = levels.map((d, i) => [x(d), yB(model[i] - 1.96 * pse[i])]);
    const dn = levels.map((d, i) => [x(d), yB(model[i] + 1.96 * pse[i])]).reverse();
    E("path", { d: linePath(up) + linePath(dn).replace(/^M/, "L") + "Z",
                fill: "rgba(183,121,31,0.13)", stroke: "none" }, svg);
    E("path", { d: linePath(levels.map((d, i) => [x(d), yB(model[i])])), fill: "none", stroke: C.amber, "stroke-width": 3.2 }, svg);
    levels.forEach((d, i) => {
      E("circle", { cx: x(d), cy: yB(model[i]), r: 3.6, fill: "#fff", stroke: C.amber, "stroke-width": 2 }, svg);
    });
    E("line", { x1: x(level), x2: x(level), y1: B.y1, y2: B.y0, stroke: C.ink, "stroke-dasharray": "3 3", opacity: 0.5 }, svg);
    E("circle", { cx: x(level), cy: yB(-modelNow), r: 6.5, fill: C.amber, stroke: "#fff", "stroke-width": 2 }, svg);

    /* ---------------- right card ---------------- */
    const rx0 = 700, rx1 = 1040;
    E("rect", { x: rx0, y: 60, width: rx1 - rx0, height: 330, rx: 8, fill: "#fbfcfe", stroke: "#eef1f6" }, svg);
    txt(svg, rx0 + 16, 86, `at ${level >= 10 ? "10+" : level.toFixed(1)} mm/h`, { fill: C.muted, "font-size": 11, "font-weight": 700 });
    txt(svg, rx0 + 16, 132, signed(-dataNow, 0), { fill: C.teal, "font-size": 30, "font-weight": 700 });
    txt(svg, rx0 + 16, 150, "rides/hour, observed", { fill: C.muted, "font-size": 10.5 });
    txt(svg, rx0 + 16, 202, signed(-modelNow, 2), { fill: C.amber, "font-size": 30, "font-weight": 700 });
    txt(svg, rx0 + 16, 220, "rides/hour, model", { fill: C.muted, "font-size": 10.5 });
    txt(svg, rx0 + 16, 268, `≈ ${Math.round(dataNow / Math.max(modelNow, 0.01))}× smaller`, { fill: C.red, "font-size": 20, "font-weight": 700 });
    txt(svg, rx0 + 16, 286, "observed drop ÷ model response", { fill: C.faint, "font-size": 9.5 });

    /* log-magnitude bars */
    const barX0 = rx0 + 16, barX1 = rx1 - 16;
    const logMax = Math.log10(2000), logMin = Math.log10(0.1);
    const bx = v => barX0 + ((Math.log10(Math.max(0.1, v)) - logMin) / (logMax - logMin)) * (barX1 - barX0);
    txt(svg, barX0, 318, "size of response (log scale)", { fill: C.faint, "font-size": 9 });
    E("rect", { x: barX0, y: 326, width: Math.max(2, bx(dataNow) - barX0), height: 12, rx: 2, fill: C.teal, opacity: 0.85 }, svg);
    txt(svg, barX1, 336, "data", { "text-anchor": "end", fill: C.teal, "font-size": 9 });
    E("rect", { x: barX0, y: 348, width: Math.max(2, bx(modelNow) - barX0), height: 12, rx: 2, fill: C.amber, opacity: 0.9 }, svg);
    txt(svg, barX1, 358, "model", { "text-anchor": "end", fill: C.amber, "font-size": 9 });

    txt(svg, rx0 + 16, 380, "The model's response saturates near -1 ride/hour.", { fill: C.muted, "font-size": 9.5 });

    /* axis */
    [0, 5, 10, 15, 20].forEach(d => txt(svg, x(d), 445, d, { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 }));
    txt(svg, (x(0) + x(20)) / 2, 462, "future rain (mm/h)", { "text-anchor": "middle", fill: C.faint, "font-size": 10 });

    val.textContent = `${level.toFixed(1)} mm/h`;
    ratio.textContent = `${Math.round(dataNow / Math.max(modelNow, 0.01))}× smaller`;
    ratio.style.color = C.red;
    $$("#rain-presets .chip").forEach(b => b.classList.toggle("active", Math.abs(+b.dataset.r - level) < 0.01));
  }

  slider.addEventListener("input", () => { level = +slider.value; draw(); });
  $("#rain-presets").addEventListener("click", e => {
    const b = e.target.closest("button[data-r]"); if (!b) return;
    level = +b.dataset.r; slider.value = level; draw();
  });
  draw();
})();

/* ========================================================================
   PATCHING - where the rain signal stops mattering
   ======================================================================== */
/* ========================================================================
   PATCHING - where the rain signal stops mattering
   ======================================================================== */
(function patching() {
  const host = $("#patch-chart");
  const controls = $("#patch-controls");
  if (!host || !controls) return;
  const P = DATA.causal.patching;
  const strata = P.strata;
  let layer = 0;

  controls.innerHTML = `
    <label>inject at block <input id="patch-slider" type="range" min="0" max="11" value="0" step="1"></label>
    <span class="val" id="patch-val">block 0</span>
    <div class="btn-group" id="patch-presets">
      <button class="chip active" data-l="0">input</button>
      <button class="chip" data-l="4">block 4</button>
      <button class="chip" data-l="7">block 7</button>
      <button class="chip" data-l="11">output</button>
    </div>
    <span class="val" id="patch-note"></span>`;

  const slider = $("#patch-slider");
  const val = $("#patch-val");
  const note = $("#patch-note");

  function draw() {
    clear(host);
    const W = 1080, H = 560;
    const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
    const x = lin(0, 11, 130, W - 28);
    const bw = Math.max(22, (W - 120) / 12 - 10);

    /* block strip */
    txt(svg, 78, 22, "the twelve blocks (click one)", { class: "chart-title" });
    P.layers.forEach((b, i) => {
      const cell = P.cells[i];
      const color = cell === "mLSTM" ? C.amber : C.teal;
      const xx = x(i) - bw / 2;
      const g = E("g", { style: "cursor:pointer", role: "button", "aria-label": `block ${b} ${cell}` }, svg);
      const r = E("rect", { x: xx, y: 34, width: bw, height: 42, rx: 5,
                           fill: color, "fill-opacity": i === layer ? 0.9 : 0.16,
                           stroke: i === layer ? C.ink : "#e3e8ef", "stroke-width": i === layer ? 2 : 1 }, g);
      txt(g, xx + bw / 2, 52, b, { "text-anchor": "middle", fill: i === layer ? "#fff" : C.ink, "font-size": 12, "font-weight": 700 });
      txt(g, xx + bw / 2, 67, cell === "mLSTM" ? "mLSTM" : "sLSTM", { "text-anchor": "middle", fill: i === layer ? "#fff" : C.muted, "font-size": 8 });
      r.addEventListener("click", () => { layer = i; draw(); });
      tipify(r, `<b>block ${b} · ${cell}</b><br>click to inspect`);
    });

    const rec = P.recovery.heavy_rain_counterfactual[layer];
    const delta = P.delta.heavy_rain_counterfactual[layer];
    txt(svg, 78, 102, `block ${layer}: ${(rec * 100).toFixed(0)}% dry-direction recovery; the mean signed median shift is ${signed(delta, 2)} rides/hour.`,
        { fill: C.ink, "font-size": 12.5, "font-weight": 600 });

    /* panel a: recovery */
    const A = { y0: 300, y1: 160 };
    const yA = lin(0, 1.05, A.y0, A.y1);
    txt(svg, 78, 136, "a. share of the dry-versus-wet shift recovered", { class: "chart-title" });
    [0, 0.25, 0.5, 0.75, 1].forEach(v => {
      E("line", { x1: x(0), x2: x(11), y1: yA(v), y2: yA(v), stroke: v === 0 ? "#cbd5e1" : "#eef1f6" }, svg);
      txt(svg, 70, yA(v) + 4, `${Math.round(v * 100)}%`, { "text-anchor": "end", fill: C.faint, "font-size": 9 });
    });
    strata.forEach(sName => {
      const [label, color] = STRATUM[sName];
      const strong = sName === "heavy_rain_counterfactual";
      E("path", { d: linePath(P.recovery[sName].map((v, i) => [x(i), yA(v)])),
                  fill: "none", stroke: color, "stroke-width": strong ? 3.4 : 1.4,
                  opacity: strong ? 1 : 0.5 }, svg);
      P.recovery[sName].forEach((v, i) => {
        if (!strong && i !== layer) return;
        E("circle", { cx: x(i), cy: yA(v), r: i === layer ? 5.5 : 2.3,
                      fill: i === layer ? color : "#fff", stroke: color, "stroke-width": 1.6 }, svg);
      });
    });
    /* legend */
    let lgx = 430;
    strata.forEach(sName => {
      const [label, color] = STRATUM[sName];
      E("line", { x1: lgx, x2: lgx + 12, y1: 136, y2: 136, stroke: color, "stroke-width": 2.5 }, svg);
      txt(svg, lgx + 16, 139, label, { fill: C.muted, "font-size": 8.5 });
      lgx += 30 + label.length * 4.8;
    });

    /* active marker */
    E("line", { x1: x(layer), x2: x(layer), y1: 160, y2: 480, stroke: C.accent, "stroke-dasharray": "3 3" }, svg);

    /* panel b: signed effect */
    const B = { y0: 480, y1: 380 };
    const yB = lin(-0.5, 0.5, B.y0, B.y1);
    txt(svg, 78, 350, "b. signed change in the median forecast (rides/hour)", { class: "chart-title" });
    [-0.5, -0.25, 0, 0.25, 0.5].forEach(v => {
      E("line", { x1: x(0), x2: x(11), y1: yB(v), y2: yB(v), stroke: v === 0 ? "#cbd5e1" : "#eef1f6" }, svg);
      txt(svg, 70, yB(v) + 4, signed(v, 2), { "text-anchor": "end", fill: C.faint, "font-size": 9 });
    });
    P.delta.heavy_rain_counterfactual.forEach((v, i) => {
      const top = Math.min(yB(0), yB(v));
      const h = Math.max(1.5, Math.abs(yB(v) - yB(0)));
      E("rect", { x: x(i) - bw * 0.24, y: top, width: bw * 0.48, height: h, rx: 2,
                  fill: v >= 0 ? C.teal : C.red, opacity: i === layer ? 1 : 0.45 }, svg);
    });
    txt(svg, x(layer) + 8, yB(delta) + (delta >= 0 ? -7 : 14), signed(delta, 2),
        { fill: delta >= 0 ? C.teal : C.red, "font-size": 10.5, "font-weight": 700 });

    for (let b = 0; b <= 11; b++) txt(svg, x(b), 512, b, { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 });
    txt(svg, (x(0) + x(11)) / 2, 534, "block where the dry rain token is injected",
        { "text-anchor": "middle", fill: C.faint, "font-size": 10 });

    val.textContent = `block ${layer}`;
    note.textContent = `recovery ${(rec * 100).toFixed(0)}% · Δ ${signed(delta, 2)} rides/h`;
    note.style.color = rec < 0.2 ? C.red : C.ink;
    slider.value = layer;
    $$("#patch-presets .chip").forEach(b => b.classList.toggle("active", +b.dataset.l === layer));
  }

  slider.addEventListener("input", () => { layer = +slider.value; draw(); });
  $("#patch-presets").addEventListener("click", e => {
    const b = e.target.closest("button[data-l]"); if (!b) return; layer = +b.dataset.l; draw();
  });
  draw();
})();




/* ========================================================================
   LATENT SPACE - season continuum, not failure islands
   ======================================================================== */
(function emmeans() {
  const host = $("#em-chart");
  const controls = $("#em-controls");
  if (!host || !controls) return;
  const L = DATA.latent;
  let layer = "stack.9";

  controls.innerHTML = `
    <div class="btn-group" id="em-layers">
      ${L.layers.map(l => `<button class="chip ${l === layer ? "active" : ""}" data-l="${l}">${l.replace("stack.", "block ")}</button>`).join("")}
    </div>
    <span class="val">same 300 windows in both panels</span>`;

  function draw() {
    clear(host);
    const W = 1080, H = 470;
    const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
    const pts = L.points[layer];
    const meta = L.meta;
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    const xmin = Math.min(...xs) - 2, xmax = Math.max(...xs) + 2;
    const ymin = Math.min(...ys) - 2, ymax = Math.max(...ys) + 2;

    const panels = [
      { x0: 62, x1: 520, title: "colored by season", color: p => SEASON[meta[p].season] || ["?", C.slate] },
      { x0: 580, x1: 1038, title: "colored by Phase I failure type", color: p => STRATUM[meta[p].stratum] || [meta[p].stratum, C.slate] },
    ];

    panels.forEach((panel, pi) => {
      const x = lin(xmin, xmax, panel.x0, panel.x1);
      const y = lin(ymin, ymax, H - 84, 92);
      txt(svg, panel.x0, 28, panel.title, { class: "chart-title" });

      ticks(xmin, xmax, 4).forEach(v => {
        E("line", { x1: x(v), x2: x(v), y1: 92, y2: H - 84, stroke: "#f1f4f8" }, svg);
        if (pi === 0) txt(svg, x(v), H - 64, fmt(v, 0), { "text-anchor": "middle", fill: C.faint, "font-size": 9 });
      });
      ticks(ymin, ymax, 5).forEach(v => {
        E("line", { x1: panel.x0, x2: panel.x1, y1: y(v), y2: y(v), stroke: "#f1f4f8" }, svg);
        if (pi === 0) txt(svg, panel.x0 - 8, y(v) + 4, fmt(v, 0), { "text-anchor": "end", fill: C.faint, "font-size": 9 });
      });
      if (pi === 0) {
        txt(svg, (panel.x0 + panel.x1) / 2, H - 42, "PC 1", { "text-anchor": "middle", fill: C.faint, "font-size": 10 });
        txt(svg, 16, (92 + H - 84) / 2, "PC 2", { fill: C.faint, "font-size": 10, transform: `rotate(-90 16 ${(92 + H - 84) / 2})`, "text-anchor": "middle" });
      }

      pts.forEach((p, i) => {
        const m = meta[i] || {};
        const [label, color] = panel.color(i);
        const r = E("circle", { cx: x(p[0]), cy: y(p[1]), r: 4.1, fill: color, opacity: 0.78,
                                stroke: "#fff", "stroke-width": 0.7 }, svg);
        tipify(r, `<b>${label}</b><br>${m.stratum || ""}<br>bias ${signed(m.bias, 1)} · MAE ${fmt(m.mae, 1)}<br>${fmt(m.temp, 1)} °C · ${fmt(m.rain, 1)} mm`);
      });

      /* legend */
      const items = pi === 0
        ? Object.values(SEASON).map(v => [v[0], v[1]])
        : Object.values(STRATUM).map(v => [v[0], v[1]]);
      let lx = panel.x0;
      items.forEach(([label, color]) => {
        E("circle", { cx: lx, cy: 58, r: 4, fill: color }, svg);
        txt(svg, lx + 9, 62, label, { fill: C.muted, "font-size": 9.5 });
        lx += 24 + label.length * 4.8;
      });
    });

    txt(svg, 62, H - 8, "Failures are extremes along the same seasonal axes, not separate islands.",
        { fill: C.muted, "font-size": 10.5 });
    $$("#em-layers .chip").forEach(b => b.classList.toggle("active", b.dataset.l === layer));
  }

  $("#em-layers").addEventListener("click", e => {
    const b = e.target.closest("button[data-l]"); if (!b) return; layer = b.dataset.l; draw();
  });
  draw();
})();



/* ========================================================================
   PHASE I - hour-of-day profile
   ======================================================================== */
(function phase1Profile() {
  const host = $("#profile-chart");
  const controls = $("#profile-controls");
  if (!host || !controls) return;
  const P = DATA.phase1;
  let dayType = "all";
  const dayLabel = { all: "all days", weekday: "weekdays", weekend: "weekends", holiday: "holidays" };

  controls.innerHTML = `
    <div class="btn-group" id="profile-days">
      ${Object.entries(dayLabel).map(([k, v]) => `<button class="chip ${k === "all" ? "active" : ""}" data-d="${k}">${v}</button>`).join("")}
    </div>
    <span class="val">shaded: night 0-5 · rush 7-9 and 16-18</span>`;

  const series = () => dayType === "all" ? P.hourly : P.hourDay.filter(r => r.day_type === dayType);

  function shade(svg, x0, x1, y0, y1, lo, hi) {
    E("rect", { x: x0(lo), y: y1, width: x0(hi) - x0(lo), height: y0 - y1, fill: "#f8fafc" }, svg);
  }

  function draw() {
    clear(host);
    const rows = series();
    const W = 1080, H = 610;
    const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);

    const panels = [
      { x0: 66, x1: 516, y0: 250, y1: 82, key: "actual", title: "a. mean demand", sub: "rides per hour", color: C.accent, bar: true },
      { x0: 590, x1: 1040, y0: 250, y1: 82, key: "wape", title: "b. relative error (WAPE)", sub: "percent of demand", color: C.red, pct: true },
      { x0: 66, x1: 516, y0: 500, y1: 332, key: "mae", title: "c. absolute error (MAE)", sub: "rides per hour", color: C.amber, bar: false },
      { x0: 590, x1: 1040, y0: 500, y1: 332, key: "coverage", title: "d. 80% interval coverage", sub: "percent of hours inside the band", color: C.teal, pct: true, cov: true },
    ];

    panels.forEach(panel => {
      const x = lin(0, 23, panel.x0, panel.x1);
      const vals = rows.map(r => panel.key === "wape" || panel.key === "coverage" ? r[panel.key] * 100 : r[panel.key]);
      const ymax = panel.cov ? 100 : Math.max(...vals) * 1.18;
      const y = lin(0, ymax, panel.y0, panel.y1);
      txt(svg, panel.x0, panel.y1 - 34, panel.title, { class: "chart-title" });
      txt(svg, panel.x0, panel.y1 - 18, panel.sub, { class: "chart-sub" });

      shade(svg, x, null, panel.y0, panel.y1, 0, 4.5);
      shade(svg, x, null, panel.y0, panel.y1, 6.5, 9.5);
      shade(svg, x, null, panel.y0, panel.y1, 15.5, 18.5);

      ticks(0, ymax, 4).forEach(v => {
        E("line", { x1: panel.x0, x2: panel.x1, y1: y(v), y2: y(v), stroke: "#eef1f6" }, svg);
        txt(svg, panel.x0 - 8, y(v) + 4, panel.pct ? `${Math.round(v)}%` : fmt(v), { "text-anchor": "end", fill: C.faint, "font-size": 9 });
      });
      if (panel.cov) {
        E("line", { x1: panel.x0, x2: panel.x1, y1: y(80), y2: y(80), stroke: C.red, "stroke-dasharray": "4 3" }, svg);
        txt(svg, panel.x0 + 4, y(80) + 13, "target 80%", {
          fill: C.red, "font-size": 9, stroke: "#ffffff", "stroke-width": 3.5,
          "paint-order": "stroke", "stroke-linejoin": "round",
        });
      }

      if (panel.bar) {
        const bw = Math.max(6, (panel.x1 - panel.x0) / 24 - 5);
        rows.forEach(r => {
          const v = r[panel.key];
          const rect = E("rect", { x: x(r.hour) - bw / 2, y: y(v), width: bw, height: panel.y0 - y(v), rx: 2,
                                   fill: panel.color, opacity: 0.38 }, svg);
          tipify(rect, `<b>${String(r.hour).padStart(2, "0")}:00</b><br>mean demand ${fmt(v)} rides/h`);
        });
      } else {
        const valueOf = r => panel.key === "coverage" ? r.coverage * 100
          : panel.key === "wape" ? r.wape * 100 : r[panel.key];
        E("path", { d: linePath(rows.map(r => [x(r.hour), y(valueOf(r))])),
                    fill: "none", stroke: panel.color, "stroke-width": 3 }, svg);
        rows.forEach(r => {
          const v = valueOf(r);
          const c = E("circle", { cx: x(r.hour), cy: y(v), r: 3.2, fill: "#fff", stroke: panel.color, "stroke-width": 1.8 }, svg);
          tipify(c, `<b>${String(r.hour).padStart(2, "0")}:00</b><br>` +
                    (panel.key === "coverage" ? `coverage ${fmt(v, 1)}%` : panel.key === "wape" ? `WAPE ${fmt(v, 1)}%` : `MAE ${fmt(v, 1)} rides/h`) +
                    `<br>n ${fmt(r.n)}`);
        });
      }

      [0, 6, 12, 18, 23].forEach(h => {
        txt(svg, x(h), panel.y0 + 16, h, { "text-anchor": "middle", fill: C.faint, "font-size": 9 });
      });
      txt(svg, (panel.x0 + panel.x1) / 2, panel.y0 + 32, "hour of day", { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 });
    });

    txt(svg, 66, 578, dayType === "all" ? "All days: night has the highest relative error; 17:00 has the largest absolute error." : `${dayLabel[dayType]}: hover any point for its value.`,
        { fill: C.muted, "font-size": 10.5 });
    $$("#profile-days .chip").forEach(b => b.classList.toggle("active", b.dataset.d === dayType));
  }

  $("#profile-days").addEventListener("click", e => {
    const b = e.target.closest("button[data-d]"); if (!b) return;
    dayType = b.dataset.d; draw();
  });
  draw();
})();

/* ========================================================================
   PHASE I - error regimes and calibration
   ======================================================================== */
(function phase1Regimes() {
  const host = $("#regime-chart");
  const controls = $("#regime-controls");
  if (!host) return;
  const P = DATA.phase1;
  let metric = "wape";

  if (controls) {
    controls.innerHTML = `
      <div class="btn-group" id="regime-metric">
        <button class="chip active" data-m="wape">WAPE</button>
        <button class="chip" data-m="mae">MAE</button>
      </div>
      <span class="val">bars: ${metric === "wape" ? "relative error" : "absolute error"} · labels: 80% coverage</span>`;
  }

  function barPanel(svg, rows, labelKey, x0, x1, y0, y1, title, sub) {
    const x = lin(0, rows.length, x0, x1);
    const vals = rows.map(r => metric === "wape" ? r.wape * 100 : r.mae);
    const maxVal = Math.max(...vals);
    const ymax = metric === "wape" ? Math.ceil(maxVal * 1.12 / 25) * 25 : Math.ceil(maxVal * 1.12 / 50) * 50;
    const y = lin(0, ymax, y0, y1);
    txt(svg, x0, y1 - 34, title, { class: "chart-title" });
    txt(svg, x0, y1 - 18, sub, { class: "chart-sub" });
    ticks(0, ymax, 4).forEach(v => {
      E("line", { x1: x0, x2: x1, y1: y(v), y2: y(v), stroke: "#eef1f6" }, svg);
      txt(svg, x0 - 8, y(v) + 4, metric === "wape" ? `${Math.round(v)}%` : fmt(v), { "text-anchor": "end", fill: C.faint, "font-size": 9 });
    });
    rows.forEach((r, i) => {
      const cx = x(i + 0.5);
      const v = metric === "wape" ? r.wape * 100 : r.mae;
      const color = labelKey === "day_type"
        ? (r.day_type === "holiday" ? C.red : r.day_type === "weekend" ? C.accent : C.slate)
        : (r.regime === "snow" ? C.purple : r.regime === "heavy rain" ? C.amber : r.regime === "rain" ? C.teal : C.green);
      const rect = E("rect", { x: cx - 26, y: y(v), width: 52, height: y0 - y(v), rx: 3, fill: color, opacity: 0.8 }, svg);
      tipify(rect, `<b>${r[labelKey]}</b><br>${metric === "wape" ? "WAPE" : "MAE"} ${fmt(v, metric === "wape" ? 1 : 0)}${metric === "wape" ? "%" : ""}<br>` +
                    `coverage ${fmt(r.coverage * 100, 0)}%<br>bias ${signed(r.bias, 1)} rides/h<br>n ${fmt(r.n)}`);
      txt(svg, cx, y0 + 16, r[labelKey], { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 });
      txt(svg, cx, y0 + 30, `${fmt(r.coverage * 100, 0)}% covered`, { "text-anchor": "middle", fill: C.accent, "font-size": 8.5 });
    });
  }

  function draw() {
    clear(host);
    const W = 1080, H = 610;
    const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);

    const dayOrder = ["weekday", "weekend", "holiday"];
    const dayRows = dayOrder.map(k => P.daytype.find(r => r.day_type === k)).filter(Boolean);
    barPanel(svg, dayRows, "day_type", 66, 516, 250, 82,
             "a. day type", "weekday, weekend, holiday");

    const regOrder = ["dry", "rain", "heavy rain", "snow"];
    const regRows = regOrder.map(k => P.regime.find(r => r.regime === k)).filter(Boolean);
    barPanel(svg, regRows, "regime", 590, 1040, 250, 82,
             "b. weather regime", "dry, rain, heavy rain, snow");

    /* bias by hour, weekday vs weekend */
    const x = lin(0, 23, 66, 516);
    const wd = P.hourDay.filter(r => r.day_type === "weekday");
    const we = P.hourDay.filter(r => r.day_type === "weekend");
    const bmax = Math.max(...wd.concat(we).map(r => Math.abs(r.bias))) * 1.15;
    const y = lin(-bmax, bmax, 500, 332);
    txt(svg, 66, 300, "c. average bias by hour", { class: "chart-title" });
    txt(svg, 66, 316, "actual minus forecast; above zero = forecast too low", { class: "chart-sub" });
    E("rect", { x: x(9), y: 332, width: x(12) - x(9), height: 500 - 332, fill: "#fff7ed" }, svg);
    E("line", { x1: 66, x2: 516, y1: y(0), y2: y(0), stroke: "#94a3b8" }, svg);
    [-bmax, -bmax / 2, 0, bmax / 2, bmax].forEach(v => {
      E("line", { x1: 66, x2: 516, y1: y(v), y2: y(v), stroke: v === 0 ? "#cbd5e1" : "#eef1f6" }, svg);
      txt(svg, 58, y(v) + 4, signed(v, 0), { "text-anchor": "end", fill: C.faint, "font-size": 9 });
    });
    [["weekday", wd, C.slate], ["weekend", we, C.accent]].forEach(([label, rows, color]) => {
      E("path", { d: linePath(rows.map(r => [x(r.hour), y(r.bias)])), fill: "none", stroke: color, "stroke-width": 2.8 }, svg);
      rows.forEach(r => {
        const c = E("circle", { cx: x(r.hour), cy: y(r.bias), r: 3, fill: "#fff", stroke: color, "stroke-width": 1.6 }, svg);
        tipify(c, `<b>${label}, ${String(r.hour).padStart(2, "0")}:00</b><br>bias ${signed(r.bias, 1)} rides/h`);
      });
      void label;
    });
    let blx = 360;
    [["weekday", C.slate], ["weekend", C.accent]].forEach(([label, color]) => {
      E("line", { x1: blx, x2: blx + 12, y1: 300, y2: 300, stroke: color, "stroke-width": 2.5 }, svg);
      txt(svg, blx + 16, 303, label, { fill: color, "font-size": 9.5, "font-weight": 700 });
      blx += 34 + label.length * 5.0;
    });
    [0, 6, 12, 18, 23].forEach(h => txt(svg, x(h), 516, h, { "text-anchor": "middle", fill: C.faint, "font-size": 9 }));
    txt(svg, 291, 532, "hour of day", { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 });

    /* calibration by decile */
    const cx0 = 590, cx1 = 1040, cy0 = 500, cy1 = 332;
    const dec = P.forecastDecile;
    const maxV = Math.max(...dec.map(d => Math.max(d.actual, d.forecast))) * 1.1;
    const dx = lin(0, maxV, cx0, cx1);
    const dy = lin(0, maxV, cy0, cy1);
    txt(svg, cx0, 300, "d. forecast vs actual by forecast decile", { class: "chart-title" });
    txt(svg, cx0, 316, "each point = one tenth of forecasts · x = mean forecast", { class: "chart-sub" });
    E("line", { x1: dx(0), y1: dy(0), x2: dx(maxV), y2: dy(maxV), stroke: "#94a3b8", "stroke-dasharray": "4 4" }, svg);
    ticks(0, maxV, 4).forEach(v => {
      E("line", { x1: dx(v), x2: dx(v), y1: cy1, y2: cy0, stroke: "#f1f4f8" }, svg);
      E("line", { x1: cx0, x2: cx1, y1: dy(v), y2: dy(v), stroke: "#f1f4f8" }, svg);
      txt(svg, dx(v), cy0 + 15, fmt(v), { "text-anchor": "middle", fill: C.faint, "font-size": 8.5 });
      txt(svg, cx0 - 7, dy(v) + 4, fmt(v), { "text-anchor": "end", fill: C.faint, "font-size": 8.5 });
    });
    dec.forEach(d => {
      const c = E("circle", { cx: dx(d.forecast), cy: dy(d.actual), r: 4.5, fill: C.accent, opacity: 0.85, stroke: "#fff", "stroke-width": 1 }, svg);
      tipify(c, `<b>decile ${d.decile}</b><br>mean forecast ${fmt(d.forecast)} rides/h<br>mean actual ${fmt(d.actual)}<br>` +
                `bias ${signed(d.bias, 1)} · coverage ${fmt(d.coverage * 100, 0)}%<br>n ${fmt(d.n)}`);
    });
    const d0 = dec[0], d9 = dec[dec.length - 1];
    txt(svg, (cx0 + cx1) / 2, 532, "mean forecast (rides/hour)", { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 });
    txt(svg, (cx0 + cx1) / 2, 552, "Dashed = perfect · points near the diagonal are calibrated; errors are regime-shaped", { "text-anchor": "middle", fill: C.faint, "font-size": 9 });

    const note = controls?.querySelector(".val");
    if (note) note.textContent = `bars: ${metric === "wape" ? "relative error" : "absolute error"} · labels: 80% coverage`;
    $$("#regime-metric .chip").forEach(b => b.classList.toggle("active", b.dataset.m === metric));
  }

  if (controls) {
    $("#regime-metric").addEventListener("click", e => {
      const b = e.target.closest("button[data-m]"); if (!b) return;
      metric = b.dataset.m; draw();
    });
  }
  draw();
})();







/* ========================================================================
   xLSTM STATE - how much the state changes with the input
   ======================================================================== */
(function xlstmStates() {
  const host = $("#xlstm-states");
  const controls = $("#xlstm-state-controls");
  if (!host) return;
  if (controls) controls.innerHTML = `<span class="val">each bar spans four contrasting weeks</span>`;

  const windows = ["storm", "dry", "worst", "best"];
  const labels = { storm: "storm", dry: "dry", worst: "worst error", best: "best error" };
  const data = DATA.xlstm.stateByBlock;

  function draw() {
    clear(host);
    const W = 1080, H = 440;
    const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
    const x = lin(0, 11, 80, W - 34);
    const y = lin(Math.log10(0.7), Math.log10(320), H - 66, 60);

    txt(svg, 80, 26, "How much does the memory state magnitude change with the week?", { class: "chart-title" });
    txt(svg, 80, 42, "each vertical bar spans four contrasting windows; dot = mean", { class: "chart-sub" });

    /* sLSTM background bands */
    const bw = x(1) - x(0);
    for (let b = 1; b < 12; b += 2) {
      E("rect", { x: x(b) - bw / 2, y: 56, width: bw, height: H - 122, fill: "#f8fafc" }, svg);
    }
    txt(svg, x(1), 54, "sLSTM", { "text-anchor": "middle", fill: C.teal, "font-size": 10 });
    txt(svg, x(10), 54, "mLSTM", { "text-anchor": "middle", fill: C.amber, "font-size": 10 });

    [1, 10, 100].forEach(v => {
      E("line", { x1: x(0), x2: x(11), y1: y(Math.log10(v)), y2: y(Math.log10(v)), stroke: "#eef1f6" }, svg);
      txt(svg, 72, y(Math.log10(v)) + 4, fmt(v), { "text-anchor": "end", fill: C.faint, "font-size": 9.5 });
    });

    DATA.xlstm.blocks.forEach((b, i) => {
      const vals = windows.map(w => data[w][i]);
      const lo = Math.min(...vals), hi = Math.max(...vals);
      const mean = vals.reduce((a, v) => a + v, 0) / vals.length;
      const color = b.cell === "mLSTM" ? C.amber : C.teal;
      const yHi = y(Math.log10(Math.max(0.7, hi)));
      const yLo = y(Math.log10(Math.max(0.7, lo)));
      const r = E("rect", { x: x(i) - 8, y: yHi, width: 16, height: Math.max(2, yLo - yHi), rx: 3,
                            fill: color, opacity: 0.30, stroke: color, "stroke-width": 1 }, svg);
      E("circle", { cx: x(i), cy: y(Math.log10(Math.max(0.7, mean))), r: 4,
                    fill: "#fff", stroke: color, "stroke-width": 2 }, svg);
      tipify(r, `<b>block ${i} · ${b.cell}</b><br>` +
                windows.map(w => `${labels[w]}: ${data[w][i].toFixed(1)}`).join("<br>"));
    });

    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11].forEach(b =>
      txt(svg, x(b), H - 44, b, { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 }));
    txt(svg, (x(0) + x(11)) / 2, H - 26, "block", { "text-anchor": "middle", fill: C.faint, "font-size": 10 });

    txt(svg, 80, H - 4, "sLSTM bars are short. mLSTM blocks vary more; block 6 has the largest relative range. This is magnitude, not direction.",
        { fill: C.muted, "font-size": 10 });

    /* direct annotations */
    txt(svg, x(4), y(Math.log10(260)) - 10, "biggest swing", { "text-anchor": "middle", fill: C.amber, "font-size": 9.5 });
    txt(svg, x(8), y(Math.log10(60)) - 10, "varies 4×", { "text-anchor": "middle", fill: C.amber, "font-size": 9.5 });
  }

  draw();
})();











/* ========================================================================
   xLSTM SHOCK - a future change travels only backwards
   ======================================================================== */
(function xlstmShock() {
  const host = $("#xlstm-shock");
  if (!host) return;
  const data = DATA.xlstm.shock.storm;
  const blocks = [["8", "block 8 · mLSTM"], ["9", "block 9 · sLSTM"]];

  function draw() {
    clear(host);
    const W = 1080, H = 380;
    const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
    const x0 = 112, x1 = 1016, cw = (x1 - x0) / 74;

    txt(svg, x0, 28, "Change in reverse-pass precipitation memory after a future edit", { class: "chart-title" });
    txt(svg, x0, 44, "we add +5 to the normalized precipitation row at token 67; reverse pass only", { class: "chart-sub" });
    txt(svg, x0, 66, "darker = larger change", { fill: C.faint, "font-size": 9 });

    blocks.forEach(([b, label], row) => {
      const yy = 92 + row * 118;
      txt(svg, x0 - 12, yy + 13, label, { "text-anchor": "end", fill: C.muted, "font-size": 10.5, "font-weight": 600 });
      for (let t = 0; t < 74; t++) {
        const v = data[b][t];
        const lv = Math.log10(Math.max(0.01, v));
        const fill = t > 67 ? "#f1f5f9" : ramp(["#f7fbff", "#c6dbef", "#4292c6", "#08306b"], (lv + 2) / 4);
        const r = E("rect", { x: x0 + t * cw, y: yy, width: Math.max(1, cw - 1), height: 30,
                              rx: 1, fill, stroke: t > 67 ? "#e2e8f0" : "none", "stroke-width": 1 }, svg);
        tipify(r, `<b>token ${t}</b><br>${label}<br>change ${v.toFixed(3)}`);
      }
      E("line", { x1: x0 + 74 * cw, x2: x0 + 74 * cw, y1: yy, y2: yy + 30, stroke: "#cbd5e1" }, svg);
    });

    /* pulse marker */
    E("line", { x1: x0 + 67.5 * cw, x2: x0 + 67.5 * cw, y1: 76, y2: 282, stroke: C.red, "stroke-width": 1.6, "stroke-dasharray": "4 3" }, svg);
    txt(svg, x0 + 67.5 * cw, 68, "edit here (token 67)", { "text-anchor": "middle", fill: C.red, "font-size": 10, "font-weight": 700 });

    /* unchanged region */
    E("rect", { x: x0 + 68 * cw, y: 76, width: 6 * cw, height: 206, fill: "rgba(47,133,90,0.06)",
                stroke: C.green, "stroke-dasharray": "3 3" }, svg);
    txt(svg, x0 + 73.5 * cw, 292, "reverse-pass tokens 68-73: exactly unchanged", { "text-anchor": "end", fill: C.green, "font-size": 10, "font-weight": 700 });

    /* axis */
    for (let t = 0; t <= 73; t += 8) {
      txt(svg, x0 + t * cw + cw / 2, 312, t, { "text-anchor": "middle", fill: C.faint, "font-size": 9 });
    }
    txt(svg, (x0 + x1) / 2, 330, "token (context 0-63 · future 64-73)", { "text-anchor": "middle", fill: C.faint, "font-size": 10 });

    txt(svg, x0, 366, "Within the reverse pass, the wave moves left, toward earlier tokens. It does not move right.", { fill: C.muted, "font-size": 10.5 });
  }

  draw();
})();







/* ========================================================================
   PAPER-STYLE BLOCK STACK (shared by the interlude and the explorer)
   ======================================================================== */
function renderBlockStack(host, win, opts = {}) {
  clear(host);
  const W = 1040, H = 330, bw = 150, bh = 82, gap = 12, x0 = 40;
  const rowY = [58, 200];
  const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
  const pos = b => b < 6
    ? [x0 + b * (bw + gap), rowY[0]]
    : [x0 + (11 - b) * (bw + gap), rowY[1]];
  const cellColor = b => (b % 2 === 0 ? C.amber : C.teal);

  const arrow = (x1, y1, x2, y2, color = "#94a3b8") => {
    E("line", { x1, y1, x2, y2, stroke: color, "stroke-width": 1.6 }, svg);
    const dx = x2 - x1, dy = y2 - y1;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len, uy = dy / len;
    const px = -uy, py = ux;
    E("path", {
      d: `M${x2},${y2} L${x2 - 7 * ux + 4 * px},${y2 - 7 * uy + 4 * py} L${x2 - 7 * ux - 4 * px},${y2 - 7 * uy - 4 * py} Z`,
      fill: color,
    }, svg);
  };

  /* input / output labels */
  txt(svg, x0, 22, "patch embedding · 74 tokens", { class: "chart-sub" });
  arrow(x0 + 75, 28, x0 + 75, rowY[0] - 2);
  arrow(x0 + 75, rowY[1] + bh + 2, x0 + 75, 306);
  txt(svg, x0 + 88, 316, "quantile head · 9 quantiles", { class: "chart-sub" });

  /* horizontal arrows */
  for (let b = 0; b < 5; b++) {
    const [x1, y1] = pos(b);
    arrow(x1 + bw + 2, y1 + bh / 2, x1 + bw + gap - 2, y1 + bh / 2);
  }
  for (let b = 6; b < 11; b++) {
    const [x1, y1] = pos(b);
    const [x2] = pos(b + 1);
    arrow(x1 - 2, y1 + bh / 2, x2 + bw + 2, y1 + bh / 2);
  }
  /* serpentine connector block 5 -> 6 */
  {
    const [x5, y5] = pos(5);
    const [x6, y6] = pos(6);
    const xc = x5 + bw + 8;
    E("path", { d: `M${x5 + bw},${y5 + bh / 2} L${xc},${y5 + bh / 2} L${xc},${y6 + bh / 2} L${x6 + bw + 2},${y6 + bh / 2}`,
                fill: "none", stroke: "#94a3b8", "stroke-width": 1.6 }, svg);
    const yy = y6 + bh / 2;
    E("path", { d: `M${x6 + bw + 2},${yy} l-7,-4 l0,8 Z`, fill: "#94a3b8" }, svg);
  }

  win.gates.forEach((arr, b) => {
    const gate = arr.reduce((a, v) => a + v, 0) / arr.length;
    const state = win.state[b].reduce((a, v) => a + v, 0) / arr.length;
    const [x, y] = pos(b);
    const color = cellColor(b);
    const act = Math.max(0, Math.min(1, (gate - 0.45) / (0.54)));
    const selected = opts.selectedBlock === b;
    const g = E("g", { style: opts.onSelect ? "cursor:pointer" : "", "data-block": b,
                       role: opts.onSelect ? "button" : "img",
                       "aria-label": `block ${b} ${b % 2 === 0 ? "mLSTM" : "sLSTM"}, forget ${gate.toFixed(3)}` }, svg);
    const rect = E("rect", {
      x, y, width: bw, height: bh, rx: 7,
      fill: color, "fill-opacity": 0.07 + 0.55 * act,
      stroke: selected ? C.accent : "#cbd5e1",
      "stroke-width": selected ? 2.5 : 1,
    }, g);
    E("rect", { x: x + 5, y: y + 8, width: 4, height: bh - 16, rx: 2, fill: color }, g);
    txt(g, x + 14, y + 23, `${b} · ${b % 2 === 0 ? "mLSTM" : "sLSTM"}`,
        { fill: C.ink, "font-size": 12.5, "font-weight": 700 });
    E("rect", { x: x + 14, y: y + 32, width: 52, height: 16, rx: 3, fill: "#fff", opacity: 0.62 }, g);
    txt(g, x + 40, y + 43, "time", { "text-anchor": "middle", fill: C.muted, "font-size": 9 });
    E("rect", { x: x + 70, y: y + 32, width: 52, height: 16, rx: 3, fill: "#fff", opacity: 0.62 }, g);
    txt(g, x + 96, y + 43, "variate", { "text-anchor": "middle", fill: C.muted, "font-size": 9 });
    E("rect", { x: x + 14, y: y + 58, width: 122, height: 6, rx: 3, fill: "#fff", opacity: 0.7 }, g);
    E("rect", { x: x + 14, y: y + 58, width: Math.max(2, 122 * gate), height: 6, rx: 3, fill: color }, g);
    const memH = 32 / Math.max(1e-3, 1 - gate);
    txt(g, x + 14, y + 77, `f = ${gate.toFixed(3)} · ${fmt(memH, 0)} h`, { fill: C.muted, "font-size": 9.5 });

    const tip = `<b>block ${b} · ${b % 2 === 0 ? "mLSTM" : "sLSTM"}</b><br>
      forget gate ${gate.toFixed(3)}<br>
      effective memory ${fmt(32 / Math.max(1e-3, 1 - gate))} h<br>
      mean state norm ${fmt(state, 1)}`;
    tipify(rect, tip);
    if (opts.onSelect) {
      rect.addEventListener("click", () => opts.onSelect(b));
      g.addEventListener("click", () => opts.onSelect(b));
    }
  });

  /* legend */
  let lx = W - 300;
  [["mLSTM · long memory", C.amber], ["sLSTM · fast", C.teal]].forEach(([lab, col]) => {
    E("rect", { x: lx, y: 10, width: 10, height: 10, rx: 2, fill: col, opacity: 0.9 }, svg);
    txt(svg, lx + 14, 18, lab, { class: "legend" });
    lx += 150;
  });
}

/* ========================================================================
   LAYER PROFILE - what each block remembers, knows, and uses
   ======================================================================== */
(function xlstmStack() {
  const host = $("#xlstm-stack");
  const controls = $("#xlstm-stack-controls");
  if (!host) return;
  const blocks = DATA.xlstm.blocks;
  const probes = DATA.representation.series;
  const probeLayers = [1, 3, 5, 7, 9, 11];
  const probeAt = (series, b) => {
    const i = probeLayers.indexOf(b);
    return i < 0 ? null : series[i + 1];
  };
  const recovery = DATA.causal.patching.recovery.heavy_rain_counterfactual;
  let sel = 7;

  if (controls) {
    controls.innerHTML = `<span class="val">click a block to inspect it</span>
      <span class="val" style="background:#fff">amber = mLSTM · teal = sLSTM</span>`;
  }

  function draw() {
    clear(host);
    const W = 1080, H = 640;
    const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
    const x = lin(0, 11, 130, W - 28);
    const bw = Math.max(18, (W - 120) / 12 - 10);

    txt(svg, 78, 24, "A block-by-block view of the model", { class: "chart-title" });
    txt(svg, 78, 40, "memory timescale, decodable information, and whether rain still changes the forecast",
        { class: "chart-sub" });

    /* selection line */
    E("line", { x1: x(sel), x2: x(sel), y1: 54, y2: 582, stroke: C.accent, "stroke-width": 1.2,
                "stroke-dasharray": "4 4", opacity: 0.55 }, svg);

    /* ---------------- a. memory ---------------- */
    const A = { y0: 210, y1: 80 };
    const yA = lin(Math.log10(50), Math.log10(3000), A.y0, A.y1);
    txt(svg, 78, 66, "a. how long each cell remembers (log scale)", { class: "chart-title" });
    [100, 500, 1000, 3000].forEach(v => {
      E("line", { x1: x(0), x2: x(11), y1: yA(Math.log10(v)), y2: yA(Math.log10(v)), stroke: "#eef1f6" }, svg);
      txt(svg, 70, yA(Math.log10(v)) + 4, fmt(v), { "text-anchor": "end", fill: C.faint, "font-size": 9 });
    });
    blocks.forEach((b, i) => {
      const color = b.cell === "mLSTM" ? C.amber : C.teal;
      const top = yA(Math.log10(Math.max(50, b.horizon)));
      E("rect", { x: x(i) - bw * 0.28, y: top, width: bw * 0.56, height: A.y0 - top, rx: 2,
                  fill: color, opacity: i === sel ? 0.95 : 0.45 }, svg);
      if (i === sel) {
        txt(svg, x(i), top - 6, b.horizon >= 100 ? `${fmt(b.horizon, 0)} h` : `${fmt(b.horizon, 0)} h`,
            { "text-anchor": "middle", fill: color, "font-size": 9.5, "font-weight": 700 });
      }
    });
    txt(svg, 78, 226, "mLSTM: weeks to months; sLSTM: about 2.5 days", { fill: C.muted, "font-size": 10 });

    /* ---------------- b. probes ---------------- */
    const B = { y0: 370, y1: 270 };
    const yB = lin(0.4, 1.02, B.y0, B.y1);
    txt(svg, 78, 254, "b. what a linear probe can read from the target representation", { class: "chart-title" });
    [0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach(v => {
      E("line", { x1: x(0), x2: x(11), y1: yB(v), y2: yB(v), stroke: v === 0.5 ? "#cbd5e1" : "#eef1f6",
                  "stroke-dasharray": v === 0.5 ? "4 3" : null }, svg);
      txt(svg, 70, yB(v) + 4, v.toFixed(1), { "text-anchor": "end", fill: C.faint, "font-size": 9 });
    });
    const defs = [
      ["rain present", "is_rainy_patch", C.teal],
      ["weekend", "is_weekend_patch", C.green],
    ];
    defs.forEach(([label, key, color]) => {
      const pts = probeLayers.map(b => [x(b), yB(probeAt(probes[key], b))]).filter(p => p[1] !== null);
      E("path", { d: linePath(pts), fill: "none", stroke: color, "stroke-width": 3, opacity: 0.95 }, svg);
      pts.forEach(p => E("circle", { cx: p[0], cy: p[1], r: 3.4, fill: "#fff", stroke: color, "stroke-width": 1.8 }, svg));
      void label;
    });
    let plx = 470;
    [["rain present", C.teal], ["weekend", C.green]].forEach(([label, color]) => {
      E("line", { x1: plx, x2: plx + 12, y1: 254, y2: 254, stroke: color, "stroke-width": 2.5 }, svg);
      txt(svg, plx + 16, 257, label, { fill: color, "font-size": 9.5, "font-weight": 700 });
      plx += 34 + label.length * 5.0;
    });
    txt(svg, 78, 386, "rain presence fades; the weekend becomes perfectly decodable",
        { fill: C.muted, "font-size": 10 });

    /* ---------------- c. patching ---------------- */
    const Cc = { y0: 550, y1: 435 };
    const yC = lin(0, 1.04, Cc.y0, Cc.y1);
    txt(svg, 78, 419, "c. does the rain token still change the forecast?", { class: "chart-title" });
    [0, 0.25, 0.5, 0.75, 1].forEach(v => {
      E("line", { x1: x(0), x2: x(11), y1: yC(v), y2: yC(v), stroke: v === 0 ? "#cbd5e1" : "#eef1f6" }, svg);
      txt(svg, 70, yC(v) + 4, `${Math.round(v * 100)}%`, { "text-anchor": "end", fill: C.faint, "font-size": 9 });
    });
    E("path", { d: linePath(recovery.map((v, i) => [x(i), yC(v)])), fill: "none", stroke: C.red, "stroke-width": 3.2 }, svg);
    recovery.forEach((v, i) => E("circle", { cx: x(i), cy: yC(v), r: i === sel ? 5.5 : 3,
                                           fill: i === sel ? C.red : "#fff", stroke: C.red, "stroke-width": 1.8 }, svg));
    txt(svg, 78, 566, "the rain message is strong early and gone by the middle of the stack",
        { fill: C.muted, "font-size": 10 });

    for (let b = 0; b <= 11; b++) {
      txt(svg, x(b), 592, b, { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 });
    }
    txt(svg, (x(0) + x(11)) / 2, 610, "block", { "text-anchor": "middle", fill: C.faint, "font-size": 10 });

    /* inspector */
    const b = blocks[sel];
    const rain = probeAt(probes.is_rainy_patch, sel);
    const weekend = probeAt(probes.is_weekend_patch, sel);
    const rec = recovery[sel];
    const text = `block ${sel} · ${b.cell} · memory ${fmt(b.horizon, 0)} h` +
      (rain === null ? "" : ` · rain AUC ${rain.toFixed(2)} · weekend AUC ${weekend.toFixed(2)}`) +
      ` · patching ${(rec * 100).toFixed(0)}%`;
    txt(svg, 78, 632, text, { fill: C.ink, "font-size": 10, "font-weight": 600 });
    if (sel >= 7) {
      txt(svg, W - 28, 632, "the dry direction is no longer recovered", { "text-anchor": "end", fill: C.red, "font-size": 9.5 });
    } else if (sel >= 4) {
      txt(svg, W - 28, 632, "the rain message is weakening", { "text-anchor": "end", fill: C.amber, "font-size": 9.5 });
    } else {
      txt(svg, W - 28, 632, "the rain message is still live", { "text-anchor": "end", fill: C.teal, "font-size": 9.5 });
    }

    /* hit areas */
    for (let i = 0; i < 12; i++) {
      const r = E("rect", { x: x(i) - bw / 2, y: 54, width: bw, height: 535,
                            fill: "transparent", style: "cursor:pointer" }, svg);
      r.addEventListener("click", () => { sel = i; draw(); });
      tipify(r, `<b>block ${i} · ${blocks[i].cell}</b><br>memory ${fmt(blocks[i].horizon, 0)} h<br>` +
                `${probeAt(probes.is_rainy_patch, i) === null ? "" : "rain AUC " + probeAt(probes.is_rainy_patch, i).toFixed(2) + "<br>"}` +
                `patching ${(recovery[i] * 100).toFixed(0)}%`);
    }
  }

  draw();
})();


/* ------------------------------------------------------------------------
   EXPLORER — window → block → token
   ------------------------------------------------------------------------ */
(function explorer() {
  const root = $("#explorer");
  if (!root) return;
  const WINS = DATA.explorer.windows;
  const BLOCKS = DATA.explorer.blocks;
  const FILTERS = [
    ["all", "all"], ["storm", "storm"], ["dry", "dry"],
    ["high", "high error"], ["low", "low error"],
  ];
  let filter = "all";
  let sel = 0;
  let block = 0;
  let token = 67;

  const rail = $("#ex-list");
  const filters = $("#ex-filters");
  const crumb = $("#ex-breadcrumb");
  const fHost = $("#ex-forecast");
  const sHost = $("#ex-stack");
  const dHost = $("#ex-detail");
  const rHost = $("#ex-readout");
  const count = $("#ex-count");

  filters.innerHTML = FILTERS.map(([k, lab]) =>
    `<button class="chip ${k === "all" ? "active" : ""}" data-f="${k}">${lab}</button>`).join("");

  const visible = () => WINS.filter(w =>
    filter === "all" ? true :
    filter === "storm" ? w.regime === "storm" :
    filter === "dry" ? w.regime === "dry" :
    filter === "high" ? w.errorTag === "high" :
    w.errorTag === "low");

  const fmtDate = s => {
    const d = new Date(s.replace(" ", "T"));
    return d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
  };
  const tokenDate = (w, t) => {
    const d = new Date(w.start.replace(" ", "T"));
    const h = t < 64 ? -(64 - t) * 32 : (t - 64) * 32;
    d.setHours(d.getHours() + h);
    return d;
  };

  function drawRail() {
    const list = visible();
    if (!list.includes(WINS[sel])) sel = WINS.indexOf(list[0]);
    count.textContent = `(${list.length})`;
    rail.innerHTML = list.map(w => {
      const i = WINS.indexOf(w);
      const tag = w.regime === "storm" ? "storm" : w.regime === "dry" ? "dry" : "mixed";
      const cohort = w.errorTag === "high" ? "high error" : w.errorTag === "low" ? "low error" : "";
      return `<button class="ex-win ${i === sel ? "active" : ""}" data-i="${i}">
        <b>${fmtDate(w.start)}</b><br>
        <span class="tag">${tag} · ${w.rain.toFixed(0)} mm · MAE ${w.mae.toFixed(0)}${cohort ? " · " + cohort : ""}${w.hasAttention ? " · attn" : ""}</span>
      </button>`;
    }).join("");
    $$(".ex-win", rail).forEach(b => b.addEventListener("click", () => {
      sel = +b.dataset.i; draw();
    }));
    const active = $(".ex-win.active", rail);
    if (active) {
      const ar = active.getBoundingClientRect();
      const rr = rail.getBoundingClientRect();
      if (ar.top < rr.top || ar.bottom > rr.bottom) {
        rail.scrollTop += ar.top - rr.top - 8;
      }
    }
    $$("#ex-filters .chip").forEach(b => b.classList.toggle("active", b.dataset.f === filter));
  }

  function drawForecast() {
    const w = WINS[sel];
    clear(fHost);
    const W = 1000, H = 190, m = { l: 50, r: 16, t: 26, b: 32 };
    const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, fHost);
    const ymax = Math.max(...w.actual, ...w.p90) * 1.06;
    const ymin = Math.min(0, ...w.p10) * 1.02;
    const x = lin(0, 167, m.l, W - m.r);
    const y = lin(ymin, ymax, H - m.b, m.t);
    [...new Set([ymin, 0, ymax / 2, ymax])].sort((a, b) => a - b).forEach(v => {
      E("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: "#eef1f6" }, svg);
      txt(svg, m.l - 8, y(v) + 4, fmt(v), { "text-anchor": "end", fill: C.faint, "font-size": 9.5 });
    });
    const top = w.p90.map((v, i) => [x(i), y(v)]);
    const bot = w.p10.map((v, i) => [x(i), y(v)]).reverse();
    E("path", {
      d: linePath(top) + linePath(bot).replace(/^M/, "L") + "Z",
      fill: "rgba(43,108,176,0.14)", stroke: "none",
    }, svg);
    E("path", { d: linePath(w.actual.map((v, i) => [x(i), y(v)])), fill: "none", stroke: C.ink, "stroke-width": 1.8 }, svg);
    E("path", { d: linePath(w.p50.map((v, i) => [x(i), y(v)])), fill: "none", stroke: C.accent, "stroke-width": 1.8 }, svg);

    if (token >= 64 && token <= 69) {
      const a = (token - 64) * 32, b = Math.min(168, a + 32);
      E("rect", { x: x(a), y: m.t, width: x(b) - x(a), height: H - m.b - m.t,
                  fill: "rgba(197,48,48,0.06)" }, svg);
      txt(svg, (x(a) + x(b)) / 2, m.t - 4, `token ${token} · hours ${a}–${b - 1}`,
          { "text-anchor": "middle", fill: C.red, "font-size": 9.5 });
    } else if (token >= 70) {
      txt(svg, W - m.r, m.t - 4, "token beyond the 168-h forecast horizon",
          { "text-anchor": "end", fill: C.faint, "font-size": 9 });
    }
    txt(svg, m.l, 14, `${fmtDate(w.start)} · ${w.regime} · rain ${w.rain.toFixed(0)} mm · MAE ${w.mae.toFixed(1)} · bias ${signed(w.bias, 1)}`,
        { class: "chart-sub" });
    for (let h = 0; h <= 168; h += 24) txt(svg, x(h), H - 18, h, { "text-anchor": "middle", fill: C.faint, "font-size": 8.5 });
    txt(svg, (m.l + W - m.r) / 2, H - 5, "hour of the forecast horizon", { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 });
  }

  function drawDetail() {
    const w = WINS[sel];
    clear(dHost);
    const W = 1000, H = 250, m = { l: 46, r: 18, t: 30, b: 34 };
    const gap = 34;
    const pw = (W - m.l - m.r - gap) / 2;
    const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, dHost);
    const cell = block % 2 === 0 ? "mLSTM" : "sLSTM";
    const color = block % 2 === 0 ? C.amber : C.teal;
    txt(svg, m.l, 16, `block ${block} · ${cell} · gate and state over 74 tokens`, { class: "chart-title" });

    /* gate */
    const gx = lin(0, 73, m.l, m.l + pw);
    const gy = lin(0, 1, H - m.b, m.t);
    [0, 0.5, 1].forEach(v => {
      E("line", { x1: m.l, x2: m.l + pw, y1: gy(v), y2: gy(v), stroke: "#eef1f6" }, svg);
      txt(svg, m.l - 6, gy(v) + 4, v.toFixed(1), { "text-anchor": "end", fill: C.faint, "font-size": 9 });
    });
    E("path", { d: linePath(w.gates[block].map((v, t) => [gx(t), gy(v)])), fill: "none", stroke: color, "stroke-width": 2.2 }, svg);

    /* state */
    const sx0 = m.l + pw + gap;
    const sx = lin(0, 73, sx0, sx0 + pw);
    const sv = w.state[block];
    const lo = Math.log10(Math.max(0.5, Math.min(...sv)));
    const hi = Math.log10(Math.max(...sv));
    const sy = lin(lo, hi, H - m.b, m.t);
    [lo, (lo + hi) / 2, hi].forEach(v => {
      E("line", { x1: sx0, x2: sx0 + pw, y1: sy(v), y2: sy(v), stroke: "#eef1f6" }, svg);
      txt(svg, sx0 - 6, sy(v) + 4, fmt(Math.pow(10, v), 0), { "text-anchor": "end", fill: C.faint, "font-size": 9 });
    });
    E("path", { d: linePath(sv.map((v, t) => [sx(t), sy(Math.log10(Math.max(0.5, v)))])), fill: "none", stroke: C.slate, "stroke-width": 2 }, svg);

    /* token rule */
    [gx(token), sx(token)].forEach(px => {
      E("line", { x1: px, x2: px, y1: m.t, y2: H - m.b, stroke: C.red, "stroke-width": 1.3, "stroke-dasharray": "3 3" }, svg);
    });
    for (let t = 0; t <= 73; t += 8) {
      txt(svg, gx(t), H - 16, t, { "text-anchor": "middle", fill: C.faint, "font-size": 8.5 });
      txt(svg, sx(t), H - 16, t, { "text-anchor": "middle", fill: C.faint, "font-size": 8.5 });
    }
    txt(svg, m.l, H - 3, "forget gate", { fill: C.faint, "font-size": 9.5 });
    txt(svg, sx0, H - 3, "state norm (log)", { fill: C.faint, "font-size": 9.5 });

    /* click to select token */
    const hit = E("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, class: "hit" }, svg);
    hit.addEventListener("click", ev => {
      const r = svg.getBoundingClientRect();
      const px = ((ev.clientX - r.left) / r.width) * W;
      const local = px <= m.l + pw ? gx.inv(px) : sx.inv(px);
      token = Math.max(0, Math.min(73, Math.round(local)));
      draw();
    });
  }

  function drawReadout() {
    const w = WINS[sel];
    const gate = w.gates[block][token];
    const st = w.state[block][token];
    const shock = w.shock[block][token];
    const d = tokenDate(w, token);
    const role = token < 64 ? "context" : token <= 69 ? "forecast" : "beyond forecast";
    rHost.innerHTML = `
      <div>window <b>${fmtDate(w.start)}</b> · ${w.regime} · MAE <b>${w.mae.toFixed(1)}</b></div>
      <div>block <b>${block} · ${block % 2 === 0 ? "mLSTM" : "sLSTM"}</b></div>
      <div>token <b>${token}</b> · ${role} · <b>${d.toLocaleDateString("en-US", { month: "short", day: "numeric" })}, ${String(d.getHours()).padStart(2, "0")}:00</b></div>
      <div>forget gate <b>${gate.toFixed(3)}</b></div>
      <div>state norm <b>${fmt(st, 2)}</b></div>
      <div>reverse shock <b>${shock.toFixed(2)}</b></div>`;
  }

  function drawCrumb() {
    const w = WINS[sel];
    crumb.innerHTML = `<a href="#fig-explorer">${WINS.length} windows</a> ›
      <b>${fmtDate(w.start)}</b> · ${w.regime} ›
      <b>block ${block}</b> · ${block % 2 === 0 ? "mLSTM" : "sLSTM"} ›
      <b>token ${token}</b>${w.hasAttention ? " · attention data" : ""}`;
  }

  function draw() {
    drawRail();
    drawCrumb();
    drawForecast();
    renderBlockStack(sHost, WINS[sel], {
      selectedBlock: block,
      onSelect: b => { block = b; draw(); },
    });
    drawDetail();
    drawReadout();
  }

  filters.addEventListener("click", e => {
    const b = e.target.closest("button[data-f]"); if (!b) return;
    filter = b.dataset.f;
    const list = visible();
    if (list.length && !list.includes(WINS[sel])) sel = WINS.indexOf(list[0]);
    draw();
  });

  draw();
})();

/* ========================================================================
   FIGURE 11 — what the model is really doing
   ======================================================================== */
(function reallyChart() {
  const host = $("#really-chart");
  if (!host) return;
  const D = DATA.insights;
  const W = 1040, H = 560;
  const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);

  /* ---- a. holidays ---------------------------------------------------- */
  const hx0 = 46, hy0 = 34, hw = 440, hh = 224;
  const hol = D.holidays;
  const hx = lin(-320, 130, hx0 + 80, hx0 + hw - 10);
  const hrow = hh / hol.length;
  txt(svg, hx0, 16, "a. holiday bias (rides/h)", { class: "chart-title" });
  const short = {
    "Thanksgiving Day": "Thanksgiving", "Christmas Day": "Christmas",
    "Veterans Day": "Veterans", "Martin Luther King Jr. Day": "MLK Day",
    "Columbus Day": "Columbus", "Washington's Birthday": "Washington",
    "Labor Day": "Labor", "Memorial Day": "Memorial",
    "Juneteenth National Independence Day": "Juneteenth",
    "New Year's Day": "New Year", "Independence Day": "July 4",
  };
  E("line", { x1: hx(0), x2: hx(0), y1: hy0, y2: hy0 + hh, stroke: C.ink, "stroke-width": 1.2 }, svg);
  txt(svg, hx(0) - 6, hy0 + hh + 14, "over", { "text-anchor": "end", fill: C.red, "font-size": 9 });
  txt(svg, hx(0) + 6, hy0 + hh + 14, "under", { fill: C.green, "font-size": 9 });
  hol.forEach((d, i) => {
    const y = hy0 + i * hrow + hrow / 2;
    txt(svg, hx0 + 74, y + 4, short[d.name] || d.name, { "text-anchor": "end", fill: C.muted, "font-size": 9.5 });
    const r = E("circle", { cx: hx(d.bias), cy: y, r: 4 + d.days * 0.45,
                            fill: covColor((d.coverage - 0.35) / 0.55), stroke: "#fff", "stroke-width": 1.2 }, svg);
    tipify(r, `<b>${d.name}</b><br>bias ${signed(d.bias, 1)} rides/h<br>MAE ${d.mae}<br>
               80% coverage ${(d.coverage * 100).toFixed(0)}%<br>${d.days} days`);
    const anchor = d.bias < 0 ? "end" : "start";
    txt(svg, hx(d.bias) + (d.bias < 0 ? -9 : 9), y + 3, signed(d.bias, 0),
        { "text-anchor": anchor, fill: C.faint, "font-size": 8.5 });
  });
  [ -300, -200, -100, 0, 100 ].forEach(v => {
    txt(svg, hx(v), hy0 + hh + 14, v, { "text-anchor": "middle", fill: C.faint, "font-size": 8.5 });
  });
  txt(svg, (hx0 + 80 + hx0 + hw) / 2, hy0 + hh + 30, "mean bias (actual − forecast)",
      { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 });

  /* ---- b. width vs demand -------------------------------------------- */
  const bx0 = 560, by0 = 34, bw = 450, bh = 224;
  const pts = D.width;
  const xs = pts.map(p => p.demand), ys = pts.map(p => p.width);
  const xmin = Math.min(...xs) - 20, xmax = Math.max(...xs) + 20;
  const ymin = Math.min(...ys) - 10, ymax = Math.max(...ys) + 10;
  const bx = lin(xmin, xmax, bx0 + 46, bx0 + bw - 10);
  const by = lin(ymin, ymax, by0 + bh, by0 + 10);
  txt(svg, bx0, 16, "b. forecast width vs mean demand", { class: "chart-title" });
  [ymin, (ymin + ymax) / 2, ymax].forEach(v => {
    E("line", { x1: bx0 + 46, x2: bx0 + bw - 10, y1: by(v), y2: by(v), stroke: "#eef1f6" }, svg);
    txt(svg, bx0 + 40, by(v) + 4, fmt(v, 0), { "text-anchor": "end", fill: C.faint, "font-size": 9 });
  });
  [xmin, (xmin + xmax) / 2, xmax].forEach(v => {
    txt(svg, bx(v), by0 + bh + 15, fmt(v, 0), { "text-anchor": "middle", fill: C.faint, "font-size": 9 });
  });
  txt(svg, bx0 + bw / 2, by0 + bh + 30, "mean demand (rides/h)", { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 });
  txt(svg, bx0 + 14, by0 + bh / 2, "width", { fill: C.faint, "font-size": 9.5,
      transform: `rotate(-90 ${bx0 + 14} ${by0 + bh / 2})`, "text-anchor": "middle" });
  const rc = { dry: "#2f855a", mixed: "#64748b", storm: "#0e7490" };
  pts.forEach(p => {
    E("circle", { cx: bx(p.demand), cy: by(p.width), r: 3.4,
                  fill: rc[p.regime], opacity: 0.65 }, svg);
  });
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let num = 0, den = 0;
  pts.forEach(p => { num += (p.demand - mx) * (p.width - my); den += (p.demand - mx) ** 2; });
  const slope = num / den, intercept = my - slope * mx;
  const denY = ys.reduce((a, b) => a + (b - my) ** 2, 0);
  const rxy = num / Math.sqrt(Math.max(1e-12, den * denY));
  E("line", { x1: bx(xmin), y1: by(intercept + slope * xmin), x2: bx(xmax), y2: by(intercept + slope * xmax),
              stroke: C.ink, "stroke-width": 1.8, "stroke-dasharray": "5 3" }, svg);
  txt(svg, bx0 + bw - 12, by0 + 22, `r = ${rxy.toFixed(2)}`, { "text-anchor": "end", fill: C.ink, "font-size": 12, "font-weight": 700 });
  let lx = bx0 + 46;
  Object.entries(rc).forEach(([lab, col]) => {
    E("rect", { x: lx, y: by0 + bh - 4, width: 8, height: 8, fill: col }, svg);
    txt(svg, lx + 12, by0 + bh + 4, lab, { fill: C.faint, "font-size": 8.5 });
    lx += 54;
  });

  /* ---- c. calibration ------------------------------------------------ */
  const cx0 = 46, cy0 = 322, cw = 440, ch = 190;
  const cal = D.calibration;
  const cx = lin(0, cal.length, cx0 + 50, cx0 + cw - 10);
  const cy = lin(0, 0.8, cy0 + ch, cy0 + 10);
  txt(svg, cx0, cy0 - 8, "c. error-to-width ratio by rain", { class: "chart-title" });
  [0, 0.2, 0.4, 0.6, 0.8].forEach(v => {
    E("line", { x1: cx0 + 50, x2: cx0 + cw - 10, y1: cy(v), y2: cy(v), stroke: "#eef1f6" }, svg);
    txt(svg, cx0 + 44, cy(v) + 4, v.toFixed(1), { "text-anchor": "end", fill: C.faint, "font-size": 9 });
  });
  cal.forEach((d, i) => {
    const x = cx(i + 0.5);
    const bar = E("rect", { x: x - 18, y: cy(d.ratio), width: 36, height: cy(0) - cy(d.ratio),
                            rx: 2, fill: d.bin === "none" ? C.green : C.red, opacity: 0.85 }, svg);
    tipify(bar, `<b>${d.bin}</b><br>MAE ${d.mae} · width ${d.width}<br>ratio ${d.ratio}<br>coverage ${(d.coverage * 100).toFixed(0)}%`);
    txt(svg, x, cy(d.ratio) - 5, d.ratio.toFixed(2), { "text-anchor": "middle", fill: C.ink, "font-size": 9 });
    txt(svg, x, cy0 + ch + 14, d.bin, { "text-anchor": "middle", fill: C.faint, "font-size": 9 });
    txt(svg, x, cy0 + ch + 28, `${(d.coverage * 100).toFixed(0)}%`, { "text-anchor": "middle", fill: C.accent, "font-size": 9 });
  });
  txt(svg, cx0 + cw / 2, cy0 + ch + 44, "coverage in blue", { "text-anchor": "middle", fill: C.accent, "font-size": 9 });

  /* ---- d. autocorrelation -------------------------------------------- */
  const dx0 = 560, dy0 = 322, dw = 450, dh = 190;
  const ac = D.autocorr;
  const lags = ac.lags;
  const dx = lin(0, 24, dx0 + 44, dx0 + dw - 10);
  const dy = lin(0, 0.9, dy0 + dh, dy0 + 10);
  txt(svg, dx0, dy0 - 8, "d. residual autocorrelation", { class: "chart-title" });
  [0, 0.3, 0.6, 0.9].forEach(v => {
    E("line", { x1: dx0 + 44, x2: dx0 + dw - 10, y1: dy(v), y2: dy(v), stroke: "#eef1f6" }, svg);
    txt(svg, dx0 + 38, dy(v) + 4, v.toFixed(1), { "text-anchor": "end", fill: C.faint, "font-size": 9 });
  });
  lags.forEach((l) => txt(svg, dx(l), dy0 + dh + 14, l, { "text-anchor": "middle", fill: C.faint, "font-size": 9 }));
  txt(svg, dx0 + dw / 2, dy0 + dh + 30, "lag (hours)", { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 });
  Object.entries(ac.series).forEach(([lab, arr]) => {
    const col = rc[lab] || C.slate;
    E("path", { d: linePath(arr.map((v, i) => [dx(lags[i]), dy(v)])), fill: "none",
                stroke: col, "stroke-width": 2.4 }, svg);
    arr.forEach((v, i) => E("circle", { cx: dx(lags[i]), cy: dy(v), r: 3, fill: col }, svg));
  });
  let dlx = dx0 + 44;
  Object.entries(rc).forEach(([lab, col]) => {
    E("rect", { x: dlx, y: dy0 + dh + 40, width: 8, height: 8, fill: col }, svg);
    txt(svg, dlx + 12, dy0 + dh + 48, lab, { fill: C.faint, "font-size": 8.5 });
    dlx += 58;
  });
})();

/* ========================================================================
   LEDGER + failure cards
   ======================================================================== */
(function ledger() {
  const host = $("#ledger-table");
  if (host) {
    const cls = { "false": "false", "not identifiable": "not", "sign reversed": "sign",
                  "sharpened": "sharp", "confirmed": "conf", "inverted": "inv",
                  "weakened": "weak", "split": "split" };
    host.innerHTML = `<table class="ledger">
      <thead><tr><th>Claim</th><th>Verdict</th><th>Measurement</th></tr></thead>
      <tbody>${DATA.ledger.claims.map(c => `<tr>
        <td class="claim">${c.claim}</td>
        <td><span class="verdict ${cls[c.verdict] || "not"}">${c.verdict}</span></td>
        <td class="ev">${c.evidence}</td>
      </tr>`).join("")}</tbody></table>`;
  }

  const cards = $("#failure-cards");
  if (cards) {
    cards.innerHTML = DATA.ledger.failures.map(f => `<div class="card">
      <div class="n">FAILURE ${f.n}</div>
      <h4>${f.title}</h4>
      <p>${f.text}</p>
      <div class="catch"><b>Caught by:</b> ${f.catch}</div>
    </div>`).join("");
  }
})();

/* ========================================================================
   ATTENTION - routing vs attribution
   ======================================================================== */
(function attention() {
  const host = $("#attention-chart");
  const controls = $("#attention-controls");
  if (!host || !controls) return;
  const A = DATA.causal.attention;
  const labels = ["R", "H", "T", "P", "Ho"];
  const chanLabel = {
    rides_started: "rides", humidity: "humidity", temp: "temperature",
    precip: "rain", is_holiday: "holiday",
  };
  const chanColor = {
    rides_started: C.accent, humidity: C.purple, temp: C.amber,
    precip: C.teal, is_holiday: C.slate,
  };
  let win = A.windows[0].idx;
  let layer = "stack.11";
  let mode = "mean";

  controls.innerHTML = `
    <label>window <select id="att-win">
      ${A.windows.map(w => `<option value="${w.idx}">${w.start.slice(0, 10)} · rain ${w.rain} mm · MAE ${w.mae}</option>`).join("")}
    </select></label>
    <div class="btn-group" id="att-layers">
      ${A.detailLayers.map(l => `<button class="chip" data-l="${l}">${l.replace("stack.", "block ")}</button>`).join("")}
    </div>
    <div class="btn-group" id="att-mode">
      <button class="chip" data-m="heads">4 heads</button>
      <button class="chip active" data-m="mean">mean</button>
    </div>`;

  const sel = $("#att-win");

  function cellColor(v) {
    return ramp(["#f7fbff", "#c6dbef", "#4292c6", "#08306b"], Math.min(1, v / 0.8));
  }

  function drawMatrix(g, ox, oy, mat, title, cs, showLabels) {
    const gap = 2;
    txt(g, ox + (5 * (cs + gap)) / 2, oy - 32, title,
        { "text-anchor": "middle", fill: C.muted, "font-size": 10.5, "font-weight": 700 });
    labels.forEach((q, qi) => {
      labels.forEach((k, ki) => {
        const v = mat[qi][ki];
        const r = E("rect", {
          x: ox + ki * (cs + gap), y: oy + qi * (cs + gap),
          width: cs, height: cs, rx: 2, fill: cellColor(v),
          stroke: "none",
        }, g);
        if (v >= 0.35) {
          txt(g, ox + ki * (cs + gap) + cs / 2, oy + qi * (cs + gap) + cs / 2 + 4,
              v.toFixed(2), { "text-anchor": "middle", fill: "#fff", "font-size": Math.max(8, cs * 0.3) });
        }
        tipify(r, `<b>${title}</b><br>${A.variates[qi]} → ${A.variates[ki]}<br>weight ${v.toFixed(3)}`);
      });
      if (showLabels) {
        txt(g, ox - 7, oy + qi * (cs + gap) + cs / 2 + 4, q,
            { "text-anchor": "end", fill: C.muted, "font-size": 10 });
      }
    });
    if (showLabels) {
      E("rect", { x: ox - 2, y: oy - 2, width: 5 * (cs + gap) - gap + 4,
                  height: cs + 4, rx: 3, fill: "none", stroke: C.red, "stroke-width": 1.6 }, g);
    }
    if (showLabels) {
      labels.forEach((k, ki) => {
        txt(g, ox + ki * (cs + gap) + cs / 2, oy + 5 * (cs + gap) + 13, k,
            { "text-anchor": "middle", fill: C.muted, "font-size": 10 });
      });
    }
  }

  function draw() {
    clear(host);
    const W = 1080, H = 740;
    const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);

    /* ---------------- top: attention by block ---------------- */
    const T = { x0: 72, x1: 760, y0: 250, y1: 72 };
    const xT = lin(0, 5, T.x0, T.x1);
    const yT = lin(0, 1.03, T.y0, T.y1);
    txt(svg, T.x0, 26, "a. target → channel attention by block", { class: "chart-title" });
    txt(svg, T.x0, 42, "mean over 330 windows; the target query sends almost everything to holiday at the end", { class: "chart-sub" });
    [0, 0.25, 0.5, 0.75, 1].forEach(v => {
      E("line", { x1: T.x0, x2: T.x1, y1: yT(v), y2: yT(v), stroke: "#eef1f6" }, svg);
      txt(svg, T.x0 - 8, yT(v) + 4, v.toFixed(2), { "text-anchor": "end", fill: C.faint, "font-size": 9.5 });
    });
    A.detailLayers.forEach((l, i) => {
      txt(svg, xT(i), T.y0 + 16, l.replace("stack.", ""), { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 });
    });
    txt(svg, (T.x0 + T.x1) / 2, T.y0 + 32, "block", { "text-anchor": "middle", fill: C.faint, "font-size": 10 });

    const order = ["is_holiday", "rides_started", "humidity", "temp", "precip"];
    order.forEach(ch => {
      const vals = A.mean[ch];
      const strong = ch === "is_holiday";
      E("path", { d: linePath(vals.map((v, i) => [xT(i), yT(v)])),
                  fill: "none", stroke: chanColor[ch], "stroke-width": strong ? 3.4 : 1.7,
                  opacity: strong ? 1 : 0.75 }, svg);
      vals.forEach((v, i) => E("circle", { cx: xT(i), cy: yT(v), r: strong ? 3.4 : 2.2,
                                           fill: "#fff", stroke: chanColor[ch], "stroke-width": 1.6 }, svg));
    });

    /* legend */
    let lgx = T.x0;
    order.forEach(ch => {
      E("line", { x1: lgx, x2: lgx + 12, y1: 58, y2: 58, stroke: chanColor[ch], "stroke-width": 3 }, svg);
      txt(svg, lgx + 16, 61, chanLabel[ch], { fill: C.muted, "font-size": 9.5 });
      lgx += 34 + chanLabel[ch].length * 5.0;
    });

    /* callout */
    E("rect", { x: 800, y: 86, width: 238, height: 78, rx: 7, fill: "#fff", stroke: "#e3e8ef" }, svg);
    txt(svg, 812, 106, "at block 11", { fill: C.muted, "font-size": 10.5, "font-weight": 700 });
    txt(svg, 812, 126, `${(A.mean.is_holiday[5] * 100).toFixed(1)}% holiday`, { fill: C.slate, "font-size": 18, "font-weight": 700 });
    txt(svg, 812, 144, `${(A.mean.precip[5] * 100).toFixed(1)}% rain · ${(A.mean.temp[5] * 100).toFixed(1)}% temp`, { fill: C.faint, "font-size": 9.5 });
    txt(svg, 812, 158, "routing weight, not an effect size", { fill: C.red, "font-size": 9.5 });

    /* ---------------- bottom left: matrix ---------------- */
    txt(svg, 62, 338, "b. one window, one block", { class: "chart-title" });
    txt(svg, 62, 354, "target row highlighted; hover a cell for the weight", { class: "chart-sub" });
    const matrices = A.matrices[String(win)][layer];
    if (mode === "heads") {
      const origins = [[74, 400], [238, 400], [74, 585], [238, 585]];
      const cs = 18;
      matrices.forEach((mat, h) => drawMatrix(svg, origins[h][0], origins[h][1], mat, `head ${h + 1}`, cs, h === 0));
    } else {
      const mean = labels.map((_, qi) => labels.map((_, ki) =>
        matrices.reduce((s, m) => s + m[qi][ki], 0) / matrices.length));
      drawMatrix(svg, 106, 424, mean, "mean over heads", 31, true);
    }

    /* ---------------- bottom right: attention vs Shapley ---------------- */
    txt(svg, 500, 338, "c. routing at this block vs output-level attribution", { class: "chart-title" });
    txt(svg, 500, 354, `attention: ${A.windows.length} windows · Shapley: 24 windows`, { class: "chart-sub" });
    const D = { x0: 570, x1: 1010, y0: 400, rowH: 44 };
    const xD = lin(0, 1, D.x0, D.x1);
    [0, 0.25, 0.5, 0.75, 1].forEach(v => {
      E("line", { x1: xD(v), x2: xD(v), y1: D.y0 - 18, y2: D.y0 + 4 * D.rowH - 4, stroke: "#eef1f6" }, svg);
      txt(svg, xD(v), D.y0 - 24, `${Math.round(v * 100)}%`, { "text-anchor": "middle", fill: C.faint, "font-size": 9 });
    });
    const shap = Object.fromEntries(DATA.iml.shapley.map(x => [x.branch, x.share]));
    const rows = [
      { key: "is_holiday", label: "holiday", shapKey: "holiday" },
      { key: "temp", label: "temperature", shapKey: "temp" },
      { key: "humidity", label: "humidity", shapKey: "humidity" },
      { key: "precip", label: "rain", shapKey: "precip" },
    ];
    const layerIdx = A.detailLayers.indexOf(layer);
    rows.forEach((r, i) => {
      const yy = D.y0 + i * D.rowH;
      const att = A.detailMean[r.key][layerIdx];
      const sh = shap[r.shapKey] || 0;
      txt(svg, 500, yy + 4, r.label, { fill: C.muted, "font-size": 10.5 });
      E("line", { x1: xD(Math.min(att, sh)), x2: xD(Math.max(att, sh)), y1: yy, y2: yy,
                  stroke: "#cbd5e1", "stroke-width": 2 }, svg);
      const a = E("circle", { cx: xD(att), cy: yy, r: 5, fill: chanColor[r.key], stroke: "#fff", "stroke-width": 1.5 }, svg);
      const b = E("circle", { cx: xD(sh), cy: yy, r: 5, fill: C.ink, stroke: "#fff", "stroke-width": 1.5 }, svg);
      tipify(a, `<b>${r.label}</b><br>attention ${(att * 100).toFixed(1)}%`);
      tipify(b, `<b>${r.label}</b><br>Shapley ${(sh * 100).toFixed(1)}%`);
      txt(svg, xD(att) + (att > sh ? 8 : -8), yy - 7, `attn ${(att * 100).toFixed(0)}%`,
          { "text-anchor": att > sh ? "start" : "end", fill: chanColor[r.key], "font-size": 9 });
      txt(svg, xD(sh) + (sh > att ? 8 : -8), yy + 14, `Shapley ${(sh * 100).toFixed(0)}%`,
          { "text-anchor": sh > att ? "start" : "end", fill: C.ink, "font-size": 9 });
    });
    /* legend */
    E("circle", { cx: 506, cy: 586, r: 4, fill: C.slate }, svg);
    txt(svg, 514, 589, "attention", { fill: C.muted, "font-size": 9 });
    E("circle", { cx: 574, cy: 586, r: 4, fill: C.ink }, svg);
    txt(svg, 582, 589, "exact Shapley", { fill: C.muted, "font-size": 9 });

    $$("#att-layers .chip").forEach(b => b.classList.toggle("active", b.dataset.l === layer));
    $$("#att-mode .chip").forEach(b => b.classList.toggle("active", b.dataset.m === mode));
  }

  sel.addEventListener("change", () => { win = +sel.value; draw(); });
  $("#att-layers").addEventListener("click", e => {
    const b = e.target.closest("button[data-l]"); if (!b) return; layer = b.dataset.l; draw();
  });
  $("#att-mode").addEventListener("click", e => {
    const b = e.target.closest("button[data-m]"); if (!b) return; mode = b.dataset.m; draw();
  });
  draw();
})();

/* ========================================================================
   IML: PDP + ICE for rain, temperature and holiday
   ======================================================================== */
(function imlPdp() {
  const host = $("#iml-pdp");
  const controls = $("#iml-pdp-controls");
  if (!host) return;
  let showIce = true;

  if (controls) {
    controls.innerHTML = `
      <label style="gap:6px"><input id="pdp-ice" type="checkbox" checked> show individual weeks</label>
      <span class="val">thick = average · thin = individual weeks</span>`;
  }

  function axis(svg, f, x0, x1, y0, y1, ymin, ymax, color, opts) {
    const x = lin(Math.min(...f.levels), Math.max(...f.levels), x0, x1);
    const y = lin(ymin, ymax, y0, y1);
    txt(svg, x0, opts.ty, opts.title, { class: "chart-title" });
    txt(svg, x0, opts.ty + 16, opts.sub, { class: "chart-sub" });

    [ymin, ymin / 2, 0, ymax / 2, ymax].filter((v, i, a) => a.indexOf(v) === i).forEach(v => {
      E("line", { x1: x0, x2: x1, y1: y(v), y2: y(v), stroke: v === 0 ? "#cbd5e1" : "#eef1f6" }, svg);
      txt(svg, x0 - 7, y(v) + 4, fmt(v), { "text-anchor": "end", fill: C.faint, "font-size": 8.5 });
    });

    /* q10-q90 band (for continuous features) */
    if (f.levels.length > 2) {
      const band = f.pdp.map((v, i) => [x(f.levels[i]), y(f.q90[i])])
        .concat(f.pdp.map((v, i) => [x(f.levels[i]), y(f.q10[i])]).reverse());
      E("path", { d: linePath(band) + "Z", fill: color, opacity: 0.10, stroke: "none" }, svg);
    }

    if (showIce && f.levels.length > 2) {
      f.ice.forEach(curve => {
        E("path", { d: linePath(curve.map((v, i) => [x(f.levels[i]), y(v)])),
                    fill: "none", stroke: C.slate, "stroke-width": 0.7, opacity: 0.16 }, svg);
      });
    }

    if (f.levels.length === 2) {
      /* holiday: two dot strips, no connecting ICE web */
      f.levels.forEach((lev, li) => {
        if (showIce) {
          f.ice.forEach((curve, wi) => {
            const jitter = ((wi * 37) % 13 - 6) * 0.007;
            E("circle", { cx: x(lev) + jitter * (x1 - x0), cy: y(curve[li]), r: 1.7,
                          fill: C.slate, opacity: 0.4 }, svg);
          });
        }
        E("line", { x1: x(lev), x2: x(lev), y1: y(f.q10[li]), y2: y(f.q90[li]),
                    stroke: color, "stroke-width": 3, opacity: 0.5 }, svg);
        E("circle", { cx: x(lev), cy: y(f.pdp[li]), r: 5.5, fill: "#fff", stroke: color, "stroke-width": 2.5 }, svg);
      });
      txt(svg, x(f.levels[0]), y0 + 17, "normal day", { "text-anchor": "middle", fill: C.faint, "font-size": 9 });
      txt(svg, x(f.levels[1]), y0 + 17, "holiday", { "text-anchor": "middle", fill: C.faint, "font-size": 9 });
    } else {
      const ticksX = f.levels.length > 5 ? [0, 5, 10, 20] : [-10, -5, 0, 5, 10];
      ticksX.forEach(v => {
        E("line", { x1: x(v), x2: x(v), y1: y0, y2: y0 + 4, stroke: "#cbd5e1" }, svg);
        txt(svg, x(v), y0 + 17, signed(v, 0) + (opts.unit || ""), { "text-anchor": "middle", fill: C.faint, "font-size": 9 });
      });
      txt(svg, (x0 + x1) / 2, y0 + 33, opts.xlabel, { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 });
    }

    E("path", { d: linePath(f.pdp.map((v, i) => [x(f.levels[i]), y(v)])),
                fill: "none", stroke: color, "stroke-width": 3.2 }, svg);
    f.pdp.forEach((v, i) => {
      const c = E("circle", { cx: x(f.levels[i]), cy: y(v), r: 4.2, fill: "#fff",
                              stroke: color, "stroke-width": 2 }, svg);
      tipify(c, `<b>${opts.title}</b><br>average ${signed(v, 2)} rides/h`);
    });

    txt(svg, x0, opts.ty + 32, opts.note, { fill: color, "font-size": 9.5 });
  }

  function draw() {
    clear(host);
    const W = 1080, H = 620;
    const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);

    axis(svg, DATA.iml.features.precip, 62, 510, 235, 105, -8, 8, C.teal, {
      ty: 64, title: "a. future rain", sub: "flat average; individual weeks disagree",
      xlabel: "rain (mm/h)", note: "average at 20 mm/h: −0.73 rides/h",
    });
    axis(svg, DATA.iml.features.temp, 585, 1033, 235, 105, -95, 95, C.amber, {
      ty: 64, title: "b. temperature offset", sub: "the one strong, monotone lever",
      xlabel: "offset from observed (°C)", unit: "°", note: "average at +10°C offset: +10.6",
    });
    axis(svg, DATA.iml.features.holiday, 62, 510, 535, 405, -5, 5, C.slate, {
      ty: 364, title: "c. holiday flag", sub: "near zero on average; large week-to-week scatter",
      note: "average: −0.26 rides/h",
    });

    /* summary card */
    E("rect", { x: 585, y: 388, width: 448, height: 205, rx: 8, fill: "#fbfcfe", stroke: "#eef1f6" }, svg);
    txt(svg, 605, 414, "What this means", { class: "chart-title" });
    const lines = [
      "Rain: the average is almost flat, and",
      "individual weeks disagree in sign.",
      "Temperature: the model clearly uses it.",
      "Holiday: the flag is read, but its",
      "average effect is below half a ride/hour.",
      "",
      "Constant past humidity has no effect;",
      "the branch only matters through variation.",
    ];
    lines.forEach((line, i) => txt(svg, 605, 440 + i * 18, line, { fill: C.muted, "font-size": 10.5 }));
  }

  if (controls) $("#pdp-ice").addEventListener("change", e => { showIce = e.target.checked; draw(); });
  draw();
})();





/* ========================================================================
   IML: 2-D interaction surface
   ======================================================================== */
(function imlInteraction() {
  const host = $("#iml-interaction");
  if (!host) return;
  const S = DATA.iml.surface;
  const W = 1080, H = 340;
  const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);
  const cell = 76, ox = 90, oy = 82;
  const vals = S.values.flat();
  const mx = Math.max(...vals.map(Math.abs));

  txt(svg, ox, 28, "mean Δ p50 relative to 0 mm/h at the observed temperature", { class: "chart-title" });
  txt(svg, ox, 44, "3 × 3 partial-dependence grid, 24 windows (6 per stratum)", { class: "chart-sub" });

  S.values.forEach((row, i) => {
    row.forEach((v, j) => {
      const r = E("rect", { x: ox + j * cell, y: oy + i * cell, width: cell - 4, height: cell - 4,
                            rx: 4, fill: divColor(v, mx) }, svg);
      tipify(r, `temp offset ${signed(S.temp[i], 0)} °C · rain ${S.precip[j]} mm/h<br>Δ p50 ${signed(v, 2)} rides/h`);
      txt(svg, ox + j * cell + (cell - 4) / 2, oy + i * cell + cell / 2 + 4, signed(v, 1),
          { "text-anchor": "middle", fill: Math.abs(v) > mx * 0.55 ? "#fff" : C.ink,
            "font-size": 13, "font-weight": 700 });
    });
  });
  S.precip.forEach((p, j) => {
    txt(svg, ox + j * cell + (cell - 4) / 2, oy + 3 * cell + 16, p + " mm/h",
        { "text-anchor": "middle", fill: C.muted, "font-size": 10.5 });
  });
  S.temp.forEach((t, i) => {
    txt(svg, ox - 10, oy + i * cell + cell / 2 + 4, signed(t, 0) + " °C",
        { "text-anchor": "end", fill: C.muted, "font-size": 10.5 });
  });
  txt(svg, ox + 1.5 * cell, oy + 3 * cell + 34, "future rain", { "text-anchor": "middle", fill: C.faint, "font-size": 10 });
  txt(svg, ox - 52, oy + 1.5 * cell, "temperature offset", { fill: C.faint, "font-size": 10,
      transform: `rotate(-90 ${ox - 52} ${oy + 1.5 * cell})`, "text-anchor": "middle" });

  /* right: the result */
  const rx = 470;
  txt(svg, rx, 92, `H² = ${S.h2.toFixed(4)}`, { fill: C.green, "font-size": 30, "font-weight": 700 });
  txt(svg, rx, 116, "≈ 0 on this grid · no average interaction", { fill: C.muted, "font-size": 12, "font-weight": 600 });
  txt(svg, rx, 150, "The three rain levels produce almost the same", { fill: C.ink, "font-size": 11.5 });
  txt(svg, rx, 166, "effect at every temperature offset. The largest", { fill: C.ink, "font-size": 11.5 });
  txt(svg, rx, 182, "within-row range is 0.85 rides/hour.", { fill: C.ink, "font-size": 11.5 });
  txt(svg, rx, 214, "On this coarse average surface, no compensating interaction", { fill: C.muted, "font-size": 10.5 });
  txt(svg, rx, 230, "is detected on this averaged surface; window-specific interactions may exist.", { fill: C.muted, "font-size": 10.5 });

  /* row ranges */
  const ranges = S.values.map(row => Math.max(...row) - Math.min(...row));
  txt(svg, rx, 270, "within-row range", { fill: C.faint, "font-size": 9.5 });
  ranges.forEach((v, i) => {
    const yy = 288 + i * 18;
    txt(svg, rx, yy, `${signed(S.temp[i], 0)} °C`, { fill: C.muted, "font-size": 9.5 });
    E("rect", { x: rx + 48, y: yy - 8, width: Math.max(2, 120 * v / Math.max(...ranges)), height: 9, rx: 2, fill: C.accent, opacity: 0.6 }, svg);
    txt(svg, rx + 174, yy, v.toFixed(2) + " rides/h", { fill: C.faint, "font-size": 9 });
  });
})();

/* ========================================================================
   IML: exact Shapley waterfall + aggregate shares
   ======================================================================== */
(function imlShapley() {
  const host = $("#iml-shapley");
  const controls = $("#shapley-controls");
  if (!host) return;
  const W = 1080, H = 500;
  const order = ["humidity", "temp", "precip", "holiday"];
  const label = { humidity: "humidity (past)", temp: "temperature", precip: "rain", holiday: "holiday" };
  const color = { humidity: C.accent, temp: C.amber, precip: C.teal, holiday: C.slate };
  const strataLabel = {
    heavy_rain_counterfactual: "storm",
    monday_rush_underprediction: "Monday",
    severe_overprediction: "over-prediction",
    well_predicted_baseline: "well predicted",
  };
  const windows = DATA.iml.windows || [];
  let sel = 0;

  if (controls) {
    controls.innerHTML = `
      <label>window <select id="shap-win">
        ${windows.map((w, i) => `<option value="${i}">block ${w.block_id} · ${strataLabel[w.stratum] || w.stratum} · Δ ${signed(w.final - w.baseline, 1)}</option>`).join("")}
      </select></label>
      <span class="val" id="shap-note"></span>`;
  }

  function draw() {
    clear(host);
    const w = windows[sel];
    const svg = E("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, host);

    /* cumulative steps */
    const steps = [];
    let cum = 0;
    order.forEach(b => {
      const v = (w.phi && w.phi[b]) || 0;
      steps.push({ b, v, from: cum, to: cum + v });
      cum += v;
    });
    const total = cum;
    const lo = Math.min(0, ...steps.map(s => Math.min(s.from, s.to)));
    const hi = Math.max(0, ...steps.map(s => Math.max(s.from, s.to)));
    const pad = Math.max(0.4, (hi - lo) * 0.12);
    const yMin = lo - pad, yMax = hi + pad;

    const x0 = 70, x1 = 660, y0 = 390, y1 = 100;
    const y = lin(yMin, yMax, y0, y1);
    txt(svg, x0, 28, "a. exact Shapley waterfall", { class: "chart-title" });
    txt(svg, x0, 44, "one window; bars sum to the all-branches forecast", { class: "chart-sub" });
    txt(svg, x0 - 8, 62, "Δ p50 (rides/h)", { "text-anchor": "end", fill: C.faint, "font-size": 9.5 });

    const ticksY = ticks(yMin, yMax, 5);
    ticksY.forEach(v => {
      E("line", { x1: x0, x2: x1, y1: y(v), y2: y(v), stroke: v === 0 ? "#cbd5e1" : "#eef1f6" }, svg);
      txt(svg, x0 - 8, y(v) + 4, signed(v, 1), { "text-anchor": "end", fill: C.faint, "font-size": 9.5 });
    });
    E("line", { x1: x0, x2: x1, y1: y(0), y2: y(0), stroke: "#94a3b8", "stroke-width": 1 }, svg);

    const bw = 54, pos = i => x0 + 56 + i * 96;
    /* start marker */
    txt(svg, pos(0) - 12, y0 + 22, "none", { "text-anchor": "middle", fill: C.faint, "font-size": 9.5 });
    E("line", { x1: pos(0) - 18, x2: pos(0) + 18, y1: y(0), y2: y(0), stroke: C.ink, "stroke-width": 2 }, svg);

    steps.forEach((st, i) => {
      const xx = pos(i + 1) - bw / 2;
      const top = Math.min(y(st.from), y(st.to));
      const h = Math.max(2, Math.abs(y(st.to) - y(st.from)));
      const r = E("rect", { x: xx, y: top, width: bw, height: h, rx: 3,
                            fill: color[st.b], opacity: st.v < 0 ? 0.55 : 0.9,
                            stroke: st.v < 0 ? C.red : "none", "stroke-width": st.v < 0 ? 1.2 : 0 }, svg);
      tipify(r, `<b>${label[st.b]}</b><br>φ ${signed(st.v, 2)} rides/h`);
      txt(svg, xx + bw / 2, st.v >= 0 ? top - 7 : top + h + 14, signed(st.v, 2),
          { "text-anchor": "middle", fill: st.v >= 0 ? C.ink : C.red, "font-size": 10, "font-weight": 600 });
      txt(svg, xx + bw / 2, y0 + 22, label[st.b].replace(" (past)", ""),
          { "text-anchor": "middle", fill: C.muted, "font-size": 9.2 });
      if (i < steps.length - 1) {
        E("line", { x1: xx + bw, x2: pos(i + 2) - bw / 2, y1: y(st.to), y2: y(st.to),
                    stroke: "#cbd5e1", "stroke-dasharray": "2 3" }, svg);
      }
    });

    /* final bar */
    const fx = pos(5) - bw / 2;
    E("rect", { x: fx, y: Math.min(y(0), y(total)), width: bw,
                height: Math.max(2, Math.abs(y(total) - y(0))), rx: 3,
                fill: C.ink, opacity: 0.82 }, svg);
    txt(svg, fx + bw / 2, total >= 0 ? y(total) - 7 : y(total) + 14, signed(total, 1),
        { "text-anchor": "middle", fill: C.ink, "font-size": 10, "font-weight": 700 });
    txt(svg, fx + bw / 2, y0 + 22, "all", { "text-anchor": "middle", fill: C.ink, "font-size": 9.5, "font-weight": 700 });

    /* baseline note */
    txt(svg, x0, y0 + 48, `baseline ${w.baseline.toFixed(1)} → all branches ${w.final.toFixed(1)} rides/h`,
        { fill: C.muted, "font-size": 10.5 });
    txt(svg, x0, y0 + 64, `window block ${w.block_id} · ${strataLabel[w.stratum] || w.stratum}`,
        { fill: C.faint, "font-size": 9.5 });

    /* right: aggregate shares */
    const rx0 = 760, rx1 = 1030;
    txt(svg, rx0, 28, "b. mean |φ| share", { class: "chart-title" });
    txt(svg, rx0, 44, "24 windows × 16 coalitions", { class: "chart-sub" });
    const shares = Object.fromEntries(DATA.iml.shapley.map(x => [x.branch, x]));
    const rows = ["temp", "humidity", "precip", "holiday"];
    rows.forEach((b, i) => {
      const yy = 92 + i * 62;
      const s = shares[b] || { share: 0, mean_abs: 0 };
      txt(svg, rx0, yy - 8, label[b], { fill: C.muted, "font-size": 10.5 });
      E("rect", { x: rx0 + 92, y: yy - 18, width: (rx1 - rx0 - 120) * s.share, height: 15, rx: 2,
                  fill: color[b], opacity: 0.9 }, svg);
      txt(svg, rx0 + 92 + (rx1 - rx0 - 120) * s.share + 6, yy - 5, `${(s.share * 100).toFixed(1)}%`,
          { fill: C.ink, "font-size": 10.5, "font-weight": 700 });
      txt(svg, rx1, yy + 15, `${s.mean_abs.toFixed(2)} rides/h`, { "text-anchor": "end", fill: C.faint, "font-size": 9 });
    });

    const note = $("#shap-note");
    if (note) {
      const rain = (w.phi && w.phi.precip) || 0;
      note.textContent = `rain in this window: ${signed(rain, 2)} rides/h`;
      note.style.color = Math.abs(rain) < 1 ? C.red : C.ink;
    }
  }

  if (controls) {
    $("#shap-win").addEventListener("change", e => { sel = +e.target.value; draw(); });
  }
  draw();
})();

/* re-bind tooltips for static content (none) */
bindTips(document);

})();


/* READER CONFIG */
window.READER_CONFIG = (() => {
  const D = DATA;
  const rain = D.rain.pdp.model;
  const rainLast = Math.abs(rain[rain.length - 1]).toFixed(2);
  const rain20 = Math.abs(D.rain.observed.drop[D.rain.observed.drop.length - 1]).toFixed(0);
  const rainStart = D.representation.series.is_rainy_patch[1].toFixed(3);
  const rainEnd = D.representation.series.is_rainy_patch[5].toFixed(3);
  const weekendEnd = D.representation.series.is_weekend_patch[D.representation.series.is_weekend_patch.length - 1].toFixed(3);
  const holAttn = (D.causal.attention.mean.is_holiday[D.causal.attention.mean.is_holiday.length - 1] * 100).toFixed(1);
  const precipAttn = (D.causal.attention.mean.precip[D.causal.attention.mean.precip.length - 1] * 100).toFixed(1);
  const ac = D.insights.autocorr.series.storm;
  const r2 = D.insights.r2.find(x => x.target === "p50") || D.insights.r2[0];
  const shap = Object.fromEntries(D.iml.shapley.map(x => [x.branch, (x.share * 100).toFixed(1)]));
  return {
    key: "tirex-reader-hourly-v1",
    lens: "scenario",
    title: "What do you want to find out?",
    intro: "The investigation is one route through the evidence. Pick a question to open one chapter, commit to a guess, then compare it with the measurement. You can also start from a window and keep that choice as your lens.",
    authorLink: "Read the full investigation ↓",
    questions: [
      {
        id: "rain", tag: "Rain", inline: "fig-rain",
        q: "A future hour has 20 mm of rain. How far does the forecast move?",
        hint: "Look at the saturation level, not the direction alone.",
        options: [
          { id: "one", label: "about −1 ride/hour" },
          { id: "fifty", label: "about −50 rides/hour" },
          { id: "thousand", label: "about −1,000 rides/hour" },
          { id: "up", label: "it rises" }
        ],
        correct: "one",
        answerTitle: `model flattens at ${rainLast} rides/hour`,
        short: `model ${rainLast} rides/hour; data about ${rain20} at 10+ mm/h.`,
        answer: `The model's rain dose curve stays within about ${rainLast} rides/hour of zero. The adjusted direct decline is about 100-135 rides/hour at 1-10 mm/h; above 10 mm/h the bins are sparse. Over the well-sampled range the model is roughly 100-160 times too weak. Rain is in the input, but it is not in the output.`,
        target: ["s4", "fig-rain"]
      },
      {
        id: "survive", tag: "Representation", inline: "scrolly-probes",
        q: "Which signal is more decodable at the last block: rain or the weekend?",
        hint: "Decodability is not the same as use, but it tells you what survives the stack.",
        options: [
          { id: "rain", label: "rain" },
          { id: "weekend", label: "the weekend" },
          { id: "both", label: "both equally" },
          { id: "neither", label: "neither" }
        ],
        correct: "weekend",
        answerTitle: `rain ${rainEnd}, weekend ${weekendEnd}`,
        short: `rain ${rainStart} → ${rainEnd}; weekend rises to ${weekendEnd}.`,
        answer: `Rain decodability falls from ${rainStart} at block 1 to ${rainEnd} at block 9. The weekend signal rises to ${weekendEnd}. The representation keeps the calendar and the fine-grained weather signal fades.`,
        target: ["s3", "scrolly-probes"]
      },
      {
        id: "attention", tag: "Attention", inline: "fig-attention",
        q: "At the last block, where does the target query send most of its attention?",
        hint: "The answer is surprising precisely because the channel is causally inert.",
        options: [
          { id: "rides", label: "rides history" },
          { id: "humidity", label: "humidity" },
          { id: "holiday", label: "the holiday flag" },
          { id: "rain", label: "rain" }
        ],
        correct: "holiday",
        answerTitle: `${holAttn}% to holiday, ${precipAttn}% to rain`,
        short: `${holAttn}% of late attention lands on holiday; ${precipAttn}% on rain.`,
        answer: `At the last block the target query sends ${holAttn}% of its attention to the holiday channel and ${precipAttn}% to rain. But ablating the holiday branch changes almost nothing. Attention is re-coding, not importance.`,
        target: ["s6", "fig-attention"]
      },
      {
        id: "residuals", tag: "Error", inline: "fig-really",
        q: "Are the model's hourly residuals independent noise?",
        hint: "Look at the autocorrelation of the residual series, not the histogram.",
        options: [
          { id: "independent", label: "yes, independent noise" },
          { id: "persist", label: "no, they persist for hours" },
          { id: "weekend", label: "only on weekends" }
        ],
        correct: "persist",
        answerTitle: `lag-1 autocorrelation ${ac[0].toFixed(2)}`,
        short: `lag 1 = ${ac[0].toFixed(2)}, lag 3 = ${ac[2].toFixed(2)}, lag 6 = ${ac[3].toFixed(2)} in storm windows.`,
        answer: `Residual autocorrelation is ${ac[0].toFixed(2)} at lag 1 and still ${ac[2].toFixed(2)} at lag 3 in storm windows. Errors arrive in multi-hour runs, not independent draws. The interval width tracks demand rather than this difficulty.`,
        target: ["really", "fig-really"]
      },
      {
        id: "variance", tag: "Explanation",
        q: "Where does the model's forecast variance come from?",
        hint: "The comparison is between the calendar and the future weather, on the same forecasts.",
        options: [
          { id: "calendar", label: "the calendar" },
          { id: "weather", label: "the future weather" },
          { id: "both", label: "about equally" }
        ],
        correct: "calendar",
        answerTitle: `calendar ${(r2.calendar * 100).toFixed(1)}% vs weather ${(r2.weather * 100).toFixed(1)}%`,
        short: `calendar explains ${(r2.calendar * 100).toFixed(1)}% of forecast variance; weather ${(r2.weather * 100).toFixed(1)}%.`,
        answer: `A calendar-only decomposition explains ${(r2.calendar * 100).toFixed(1)}% of forecast variance; future weather adds ${(r2.weather * 100).toFixed(1)}%. The model is a calendar template with a thermometer, not a weather model.`,
        target: ["really", "fig-really"]
      },
      {
        id: "explain", tag: "Explanation", inline: "fig-iml-shapley",
        q: "Which branch dominates the exact Shapley attribution?",
        hint: "Four branches: temperature, humidity, precipitation and holiday.",
        options: [
          { id: "temp", label: "temperature" },
          { id: "humidity", label: "past humidity" },
          { id: "precip", label: "precipitation" },
          { id: "holiday", label: "holiday" }
        ],
        correct: "temp",
        answerTitle: `temperature ${shap.temp}%`,
        short: `temperature ${shap.temp}%, humidity ${shap.humidity}%, rain ${shap.precip}%, holiday ${shap.holiday}%.`,
        answer: `Exact Shapley assigns ${shap.temp}% of the absolute attribution to temperature, ${shap.humidity}% to past humidity, ${shap.precip}% to precipitation and ${shap.holiday}% to holiday. This agrees with the probes and ablations about the ordering.`,
        target: ["iml", "fig-iml-shapley"]
      },
      {
        id: "method", tag: "Method", inline: "fig-ledger",
        q: "How many of the four headline mechanisms failed replication?",
        hint: "The failures are more transferable than the original claims.",
        options: [
          { id: "all", label: "all four" },
          { id: "three", label: "three of four" },
          { id: "two", label: "two of four" },
          { id: "none", label: "none of the four" }
        ],
        correct: "all",
        answerTitle: "all four failed",
        short: "boxcar filter, patch seam, Monday sign and 11 clusters failed.",
        answer: `All four headline mechanisms failed: the 32-hour boxcar filter, the patch-seam effect, the persistent Monday under-prediction and the eleven behavioural clusters. The ledger records each failure and the measurement that caught it.`,
        target: ["s9", "fig-ledger"]
      }
    ]
  };
})();

/* Phase I → Phase II story acts, hourly page. */
(() => {
  const D = DATA;
  const cal = D.insights.calibration || [];
  const none = cal.find(x => x.bin === "none") || { mae: 89.4, coverage: .874, width: 317.9 };
  const mod = cal.find(x => x.bin === "moderate") || { mae: 228.3, coverage: .489, width: 329.7 };
  const heavy = cal.find(x => x.bin === "heavy") || { mae: 214, coverage: .5, width: 328.3 };
  const rain = D.rain.pdp.model;
  const rainLast = Math.abs(rain[rain.length - 1]).toFixed(2);
  const rain20 = Math.abs(D.rain.observed.drop[D.rain.observed.drop.length - 1]).toFixed(0);
  const rseries = D.representation.series;
  const rainStart = rseries.is_rainy_patch[1].toFixed(3);
  const rainEnd = rseries.is_rainy_patch[5].toFixed(3);
  const weekendEnd = rseries.is_weekend_patch[rseries.is_weekend_patch.length - 1].toFixed(3);
  const holAttn = (D.causal.attention.mean.is_holiday[D.causal.attention.mean.is_holiday.length - 1] * 100).toFixed(1);
  const precipAttn = (D.causal.attention.mean.precip[D.causal.attention.mean.precip.length - 1] * 100).toFixed(1);
  const shap = Object.fromEntries(D.iml.shapley.map(x => [x.branch, (x.share * 100).toFixed(1)]));
  const r2 = D.insights.r2.find(x => x.target === "p50") || D.insights.r2[0];
  const wk10 = D.behavior.weekendHour.find(d => d.weekend === 1 && d.hour === 10) || { bias: 89.8 };
  const holidays = (D.insights.holidays || []).slice().sort((a, b) => Math.abs(b.bias) - Math.abs(a.bias));
  const hol1 = holidays[0] || { name: "Thanksgiving Day", bias: -287.7 };
  const hol2 = holidays.find(h => h.name.indexOf("Independence") >= 0) || holidays[1] || { name: "Independence Day", bias: 75.7 };
  const b0 = D.xlstm.blocks[0] || { cell: "mLSTM", forget: .986, horizon: 2334 };
  const b1 = D.xlstm.blocks[1] || { cell: "sLSTM", forget: .473, horizon: 61 };

  window.READER_CONFIG.questions.push(
    {
      id: "story-interval", story: true, act: "01", tag: "Error → representation",
      teaser: "The average error hides a band that does not widen when the weather turns.",
      title: "The interval does not widen when the weather turns",
      q: "Rain roughly doubles absolute error and triples relative error. What happens to the 80% interval?",
      options: [
        { id: "match", label: "it widens to match the difficulty" },
        { id: "not", label: "it stays about the same" },
        { id: "disappear", label: "it disappears" }
      ],
      correct: "not",
      answerTitle: `coverage falls from ${(none.coverage * 100).toFixed(0)}% to ${(heavy.coverage * 100).toFixed(0)}%`,
      short: `MAE ${none.mae} → ${mod.mae} (moderate rain); coverage ${(none.coverage * 100).toFixed(0)}% → ${(heavy.coverage * 100).toFixed(0)}%.`,
      answer: `As rain rises, MAE climbs from ${none.mae} to ${mod.mae} (moderate) and ${heavy.mae} (heavy), while the interval width stays near ${mod.width}. Coverage falls from ${(none.coverage * 100).toFixed(0)}% to ${(heavy.coverage * 100).toFixed(0)}%. The band tracks demand, not difficulty.`,
      black: `Dry MAE ${none.mae}, moderate-rain MAE ${mod.mae}, heavy-rain MAE ${heavy.mae}. Coverage falls from ${(none.coverage * 100).toFixed(0)}% to ${(heavy.coverage * 100).toFixed(0)}%, but width barely moves.`,
      insideText: `Width correlates 0.84 with mean demand but only 0.59 with window error. Coverage falls from ${(none.coverage * 100).toFixed(0)}% to ${(heavy.coverage * 100).toFixed(0)}% while the width stays near ${mod.width}. The band follows demand, not difficulty.`,
      phase1: ["s8", "fig-regimes"],
      inside: ["s8", "fig-regimes", "fig-really"],
      phase1Label: "Open the Phase I error/calibration view",
      insideLabel: "Open the Phase II calibration evidence"
    },
    {
      id: "story-rain", story: true, act: "02", tag: "Rain → routing",
      teaser: "Rain is represented somewhere inside, but the output dose-response is nearly flat.",
      title: "Rain is represented, then abandoned",
      q: "At 20 mm/h, how far does the forecast move?",
      options: [
        { id: "one", label: "about −1 ride/hour" },
        { id: "fifty", label: "about −50 rides/hour" },
        { id: "thousand", label: "about −1,000 rides/hour" },
        { id: "up", label: "it rises" }
      ],
      correct: "one",
      answerTitle: `model flattens at ${rainLast} rides/hour`,
      short: `model ${rainLast} rides/hour; data about ${rain20} at 10+ mm/h.`,
      answer: `The black-box dose curve stays within ${rainLast} rides/hour of zero; the adjusted direct decline is about 100-135 rides/hour at 1-10 mm/h, with sparse high-rain bins. The model is roughly 100-160 times too weak over that range.`,
      black: `Future rain changes the median by about ${rainLast} rides/hour; the adjusted direct decline reaches ${rain20} at 10+ mm/h.`,
      insideText: `Rain is decodable early (AUC ${rainStart}) and still weakly present at block 9 (${rainEnd}); the fine-grained amount is gone. Patching recovery falls from 1.00 at the input to 0.07 at block 7 and 0.00 at the final block, and exact Shapley gives rain ${shap.precip}%. The signal is routed away from the output.`,
      phase1: ["s4", "fig-rain"],
      inside: ["scrolly-probes", "fig-patch", "fig-iml-shapley"],
      phase1Label: "Open the Phase I rain dose-response",
      insideLabel: "Open probes, patching and Shapley"
    },
    {
      id: "story-calendar", story: true, act: "03", tag: "Calendar → variance",
      teaser: "The model’s strongest systematic shape is the weekly calendar, not the weather.",
      title: "The calendar is the model",
      q: "Where does most forecast variance come from?",
      options: [
        { id: "calendar", label: "the calendar" },
        { id: "weather", label: "the future weather" },
        { id: "both", label: "about equally" }
      ],
      correct: "calendar",
      answerTitle: `calendar ${(r2.calendar * 100).toFixed(1)}% vs weather ${(r2.weather * 100).toFixed(1)}%`,
      short: `weekend bias +${wk10.bias.toFixed(1)} at 10:00; calendar ${(r2.calendar * 100).toFixed(1)}% vs weather ${(r2.weather * 100).toFixed(1)}%.`,
      answer: `Weekend forecasts at 10:00 carry a mean bias of +${wk10.bias.toFixed(1)} rides/hour. A calendar-only decomposition explains ${(r2.calendar * 100).toFixed(1)}% of forecast variance; future weather adds ${(r2.weather * 100).toFixed(1)}%.`,
      black: `The largest systematic shape error is the weekend: +${wk10.bias.toFixed(1)} rides/hour at 10:00. The calendar explains ${(r2.calendar * 100).toFixed(1)}% of forecast variance, weather ${(r2.weather * 100).toFixed(1)}%.`,
      insideText: `Weekend classification rises to ${weekendEnd}; rain presence falls to ${rainEnd}. The long-lived mLSTM state (372-2,405 h) carries the calendar, while the fast sLSTM resets in 61-64 h. The representation is a calendar template, not a weather model.`,
      phase1: ["s8", "fig-profile", "fig-regimes"],
      inside: ["scrolly-probes", "fig-xlstm-gates", "fig-xlstm-states"],
      phase1Label: "Open the Phase I weekend bias",
      insideLabel: "Open the Phase II memory evidence"
    },
    {
      id: "story-attention", story: true, act: "04", tag: "Holiday → attention",
      teaser: "Holiday errors are large, and the late layers stare at the holiday flag.",
      title: "Attention is a router, not a cause",
      q: "The holiday flag gets most of the late attention. How much does it change the forecast?",
      options: [
        { id: "large", label: "a large effect" },
        { id: "small", label: "a small effect" },
        { id: "zero", label: "exactly zero" }
      ],
      correct: "small",
      answerTitle: `holiday attention ${holAttn}% · Shapley ${shap.holiday}%`,
      short: `${holAttn}% late attention; Shapley ${shap.holiday}%.`,
      answer: `The target query sends ${holAttn}% of its late attention to holiday, but exact Shapley gives holiday ${shap.holiday}% of attribution and ablation changes little. Attention is a routing weight, not a causal effect.`,
      black: `Holiday errors are large and split by holiday: ${hol1.name} |bias| ${Math.abs(hol1.bias).toFixed(1)}, ${hol2.name} ${Math.abs(hol2.bias).toFixed(1)} rides/hour.`,
      insideText: `${holAttn}% of late target attention lands on holiday, but Shapley gives it ${shap.holiday}% and causal ablations move the forecast by at most 0.25 rides/hour. The flag is read; its value is near zero.`,
      phase1: ["really", "fig-really"],
      inside: ["fig-attention", "fig-iml-shapley"],
      phase1Label: "Open the Phase I holiday split",
      insideLabel: "Open attention vs attribution"
    }
  );
})();


/* ==========================================================================
   READER DESK — reader-driven route, commitments, focus mode, notebook.
   Two boards: a Phase I → Phase II story and a free question board.
   Config is provided by window.READER_CONFIG before this file runs.
   ========================================================================== */
(function readerDesk() {
  "use strict";
  const CFG = window.READER_CONFIG;
  const MAIN = document.querySelector("main");
  if (!CFG || !MAIN) return;
  const D = DATA;
  const Q = CFG.questions || [];
  const STORY = Q.filter(q => q.story);
  const ASK = Q.filter(q => !q.story);
  const byId = id => Q.find(q => q.id === id);
  const norm = s => String(s || "").trim().toLowerCase().replace(/\s+/g, " ");
  const WHOLE = window.READER_STORY === "whole";
  const KEY = (CFG.key || "tirex-reader-v1") + (WHOLE ? "-whole" : "");

  const state = { answers: {}, opened: {}, lens: "all", station: null, scenario: null, mode: "board" };
  try {
    Object.assign(state, JSON.parse(localStorage.getItem(KEY) || "{}"));
  } catch (e) { /* storage can be unavailable */ }
  state.answers = state.answers || {};
  state.opened = state.opened || {};
  state.mode = state.mode || "board";
  state.board = WHOLE ? "story" : (state.board || "questions");
  document.body.classList.toggle("reader-board-only", state.mode !== "full");
  function save() {
    try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) { /* ignore */ }
  }
  const labelOf = (q, id) => {
    const o = (q.options || []).find(x => x.id === id);
    return o ? o.label : "—";
  };
  const answered = q => !!state.answers[q.id];
  const opened = q => !!state.opened[q.id];
  const seen = q => answered(q) || opened(q);

  /* ---------------------------------------------------------------- mount */
  const root = document.createElement("section");
  root.id = "reader-root";
  root.className = "reader-desk";
  root.setAttribute("aria-label", "Reader investigation board");
  MAIN.insertBefore(root, MAIN.firstChild);

  const nav = document.querySelector("nav.toc");
  if (nav && !nav.querySelector('a[href="#reader-root"]')) {
    const a = document.createElement("a");
    a.href = "#reader-root";
    a.textContent = "Reader board";
    nav.prepend(a);
  }
  if (nav) {
    nav.addEventListener("click", ev => {
      const a = ev.target.closest('a[href^="#"]');
      if (!a || a.getAttribute("href") === "#reader-root") return;
      if (document.body.classList.contains("reader-board-only")) {
        document.body.classList.remove("reader-board-only");
        state.mode = "full";
        save();
      }
    });
  }

  function lensHTML() {
    if (CFG.lens === "station") {
      const stations = (D && D.stations ? D.stations.slice() : [])
        .sort((a, b) => a.name.localeCompare(b.name));
      return `<div class="rd-lens">
        <div class="rd-lens-row">
          <span class="rd-lens-label">Your lens</span>
          <button class="rd-lens-btn" data-lens="all">whole city</button>
          <button class="rd-lens-btn" data-lens="commuter">commuter</button>
          <button class="rd-lens-btn" data-lens="tourist/park">tourist / park</button>
          <button class="rd-lens-btn" data-lens="waterfront/leisure">waterfront / leisure</button>
          <button class="rd-lens-btn" data-lens="residential">residential</button>
        </div>
        <div class="rd-lens-row">
          <span class="rd-lens-label">Your station</span>
          <select id="rd-station" aria-label="Choose a station">
            <option value="">choose a station…</option>
            ${stations.map(s => `<option value="${s.id}">${s.name}</option>`).join("")}
          </select>
          <button class="rd-btn rd-small" data-act="station-go">open its forecast →</button>
        </div>
      </div>`;
    }
    if (CFG.lens === "scenario") {
      return `<div class="rd-lens">
        <div class="rd-lens-row">
          <span class="rd-lens-label">Start with a window</span>
          <button class="rd-lens-btn" data-scenario="storm">wettest</button>
          <button class="rd-lens-btn" data-scenario="worst">worst error</button>
          <button class="rd-lens-btn" data-scenario="best">best forecast</button>
          <button class="rd-lens-btn" data-scenario="under">most under-predicted</button>
        </div>
      </div>`;
    }
    return "";
  }

  const versionLink = WHOLE
    ? `<a class="rd-btn rd-ghost" href="../index.html">Question-board version →</a>`
    : `<a class="rd-btn rd-ghost" href="whole/index.html">Whole-story version →</a>`;

  root.innerHTML = `
    <div class="rd-head">
      <div class="rd-kicker">Reader’s investigation</div>
      <h2>${CFG.title || "What do you want to find out?"}</h2>
      <p class="rd-sub">${CFG.intro || "Pick a question, commit to a guess, then compare it with the measurement. Your route is saved in this browser."}</p>
      <div class="rd-tabs" id="rd-tabs">
        <button data-board="story">Whole story <span>black box → inside</span></button>
        <button data-board="questions">Ask your own questions</button>
      </div>
      <div class="rd-tools">
        <span class="rd-progress" id="rd-progress"></span>
        <button class="rd-btn" data-act="notebook">Notebook <b data-nb>0</b></button>
        <button class="rd-btn" data-act="next">Next</button>
        <button class="rd-btn rd-ghost" data-act="full">Read the full investigation ↓</button>
        ${versionLink}
      </div>
    </div>
    ${lensHTML()}
    <div class="rd-grid" id="rd-grid"></div>
    <div class="rd-foot">
      <span>Every answer is measured from the forecasts and internals embedded in this page.</span>
      <button class="rd-textbtn" data-act="reset">Reset my route</button>
    </div>`;

  const grid = root.querySelector("#rd-grid");

  /* ------------------------------------------------------------- checkpoints */
  Q.filter(q => q.inline && !q.story).forEach(q => {
    const target = document.getElementById(q.inline);
    if (!target || !target.parentNode) return;
    const el = document.createElement("div");
    el.className = "reader-check";
    el.dataset.q = q.id;
    el.setAttribute("aria-label", "Reader checkpoint: " + q.q);
    target.parentNode.insertBefore(el, target);
  });

  /* ------------------------------------------------------------------ cards */
  function answerBlock(q, compact, hideLink) {
    const a = state.answers[q.id];
    const matched = a && q.correct ? a === q.correct : null;
    return `<div class="rd-answer ${compact ? "rc-answer" : ""}">
      ${a ? `<div class="rd-your">You said <b>${labelOf(q, a)}</b>${q.correct ? ` <span class="rd-match ${matched ? "good" : "bad"}">${matched ? "matches the measurement" : "not the measured answer"}</span>` : ""}</div>` : ""}
      <div class="rd-measured">Measured: <b>${q.answerTitle}</b></div>
      <p>${compact ? (q.short || q.answer) : q.answer}</p>
      ${hideLink ? "" : `<button class="rd-link" data-open="${q.id}">Open the full evidence →</button>`}
    </div>`;
  }

  function optionsHTML(q, compact) {
    return (q.options || []).map(o => {
      const on = state.answers[q.id] === o.id;
      return `<button class="rd-opt ${compact ? "rc-opt" : ""} ${on ? "on" : ""}" data-q="${q.id}" data-opt="${o.id}">${o.label}</button>`;
    }).join("");
  }

  function cardHTML(q) {
    const done = seen(q);
    return `<article class="rd-card ${done ? "seen" : ""} ${opened(q) ? "opened" : ""}">
      <div class="rd-tag">${q.tag}</div>
      <h3>${q.q}</h3>
      <p class="rd-hint">${q.hint || "Commit to a guess before you open the evidence."}</p>
      <div class="rd-opts">${optionsHTML(q)}</div>
      ${done ? answerBlock(q) : ""}
      <div class="rd-card-foot">
        <button class="rd-link" data-open="${q.id}">${opened(q) ? "Open again →" : "Open evidence →"}</button>
        ${answered(q) ? "" : `<button class="rd-skip" data-skip="${q.id}">skip the guess</button>`}
      </div>
    </article>`;
  }

  function storyCardHTML(q) {
    const done = seen(q);
    return `<article class="rd-act ${done ? "seen" : ""} ${opened(q) ? "opened" : ""}">
      <div class="rd-act-num">${q.act}</div>
      <div class="rd-act-main">
        <div class="rd-tag">${q.tag || "Phase I → Phase II"}</div>
        <h3>${q.title}</h3>
        ${done
          ? `<p class="rd-black"><b>Black box.</b> ${q.black}</p>
             <p class="rd-white"><b>Inside.</b> ${q.insideText}</p>`
          : `<p class="rd-act-preview"><b>Black box.</b> ${q.teaser || "The black-box pattern is visible before the model is opened."} <span>Commit to see the measurement and the mechanism.</span></p>`}
        <div class="rd-act-q"><b>Commit before opening:</b> ${q.q}</div>
        <div class="rd-opts">${optionsHTML(q)}</div>
        ${done ? answerBlock(q, true, true) : ""}
        <div class="rd-act-actions">
          <button class="rd-btn" data-story="${q.id}" data-side="phase1">${q.phase1Label || "Open black-box evidence"} →</button>
          <button class="rd-btn" data-story="${q.id}" data-side="inside">${q.insideLabel || "Open the inside"} →</button>
        </div>
      </div>
    </article>`;
  }

  function checkHTML(q) {
    if (!q) return "";
    const done = seen(q);
    return `<div class="rc-top"><span>Before you read</span><b>${q.tag}</b></div>
      <div class="rc-q">${q.q}</div>
      ${done ? answerBlock(q, true) : `<div class="rc-opts">${optionsHTML(q, true)}</div>`}`;
  }

  /* ------------------------------------------------------------------ focus */
  let current = null;
  let storyCurrent = null;
  let storySide = null;
  const focusbar = document.createElement("div");
  focusbar.className = "reader-focusbar";
  focusbar.hidden = true;
  document.body.appendChild(focusbar);

  function markCheckpoints() {
    MAIN.querySelectorAll(".reader-check").forEach(el => {
      const target = el.nextElementSibling;
      el.classList.toggle("reader-keep", !!target && target.classList.contains("reader-keep"));
    });
  }
  function clearKeep() {
    MAIN.querySelectorAll(".reader-keep").forEach(el => el.classList.remove("reader-keep"));
  }
  function focusActions() {
    return `<span class="rfb-actions">
      <button data-act="board">← Board</button>
      <button data-act="next">Next →</button>
      <button data-act="all">Full article</button>
    </span>`;
  }
  function setFocus(id) {
    const q = byId(id);
    if (!q) return;
    current = id; storyCurrent = null; storySide = null;
    document.body.classList.add("reader-focus");
    clearKeep();
    const kids = Array.from(MAIN.children);
    const idxs = (q.target || []).map(t => kids.findIndex(el => el.id === t)).filter(i => i >= 0);
    if (idxs.length) {
      const a = Math.min(...idxs), b = Math.max(...idxs);
      for (let i = a; i <= b; i++) kids[i].classList.add("reader-keep");
    }
    markCheckpoints();
    focusbar.hidden = false;
    focusbar.innerHTML = `<span class="rfb-kicker">${q.tag}</span>
      <b class="rfb-q">${q.q}</b>${focusActions()}`;
    const checkpoint = q.inline ? MAIN.querySelector(`.reader-check[data-q="${q.id}"]`) : null;
    const first = checkpoint || document.getElementById((q.target || [])[0]);
    if (first) requestAnimationFrame(() => first.scrollIntoView({ behavior: "smooth", block: "start" }));
  }

  function showRange(ids, label, tag) {
    current = null; storyCurrent = null; storySide = null;
    document.body.classList.add("reader-focus");
    clearKeep();
    const kids = Array.from(MAIN.children);
    const idxs = (ids || []).map(t => kids.findIndex(el => el.id === t)).filter(i => i >= 0);
    if (idxs.length) {
      const a = Math.min(...idxs), b = Math.max(...idxs);
      for (let i = a; i <= b; i++) kids[i].classList.add("reader-keep");
    }
    markCheckpoints();
    focusbar.hidden = false;
    focusbar.innerHTML = `<span class="rfb-kicker">${tag || "Window"}</span>
      <b class="rfb-q">${label || "Forecast explorer"}</b>${focusActions()}`;
    const first = document.getElementById((ids || [])[0]);
    if (first) requestAnimationFrame(() => first.scrollIntoView({ behavior: "smooth", block: "start" }));
  }

  function showExact(ids, q, side) {
    current = "story:" + q.id; storyCurrent = q.id; storySide = side;
    document.body.classList.add("reader-focus");
    clearKeep();
    (ids || []).forEach(id => document.getElementById(id)?.classList.add("reader-keep"));
    focusbar.hidden = false;
    const other = side === "inside" ? "phase1" : "inside";
    const otherLabel = side === "inside" ? "Black box ←" : "Inside →";
    focusbar.innerHTML = `<span class="rfb-kicker">Act ${q.act} · ${side === "inside" ? "inside" : "black box"}</span>
      <b class="rfb-q">${q.title}</b>
      <span class="rfb-actions">
        <button data-act="board">← Story</button>
        <button data-story="${q.id}" data-side="${other}">${otherLabel}</button>
        <button data-act="next">Next act →</button>
        <button data-act="all">Full article</button>
      </span>`;
    const first = document.getElementById((ids || [])[0]);
    if (first) requestAnimationFrame(() => first.scrollIntoView({ behavior: "smooth", block: "start" }));
  }

  function openStory(id, side) {
    const q = byId(id);
    if (!q) return;
    state.opened[id] = true;
    save();
    drawer.classList.remove("open");
    showExact(side === "inside" ? q.inside : q.phase1, q, side);
    render();
  }

  function clearFocus(toBoard) {
    document.body.classList.remove("reader-focus");
    clearKeep();
    current = null; storyCurrent = null; storySide = null;
    focusbar.hidden = true;
    if (toBoard) root.scrollIntoView({ behavior: "smooth", block: "start" });
    else {
      const abstract = document.getElementById("abstract");
      if (abstract) abstract.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function openQuestion(id) {
    if (!byId(id)) return;
    state.opened[id] = true;
    save();
    drawer.classList.remove("open");
    setFocus(id);
    render();
  }

  function nextQuestion() {
    if (state.board === "story") {
      const q = STORY.find(x => !opened(x)) || STORY[0];
      if (q) openStory(q.id, "phase1");
      return;
    }
    const ids = ASK.map(q => q.id);
    const start = current ? ids.indexOf(current) + 1 : 0;
    for (let k = 0; k < ids.length; k++) {
      const q = byId(ids[(start + k) % ids.length]);
      if (!opened(q)) { openQuestion(q.id); return; }
    }
    clearFocus(true);
  }

  function setBoard(mode) {
    state.board = mode;
    save();
    clearFocus(true);
    render();
  }

  /* ----------------------------------------------------------------- drawer */
  const drawer = document.createElement("aside");
  drawer.className = "reader-drawer";
  drawer.setAttribute("aria-label", "Your reader notebook");
  drawer.innerHTML = `<header><div><span>Your route</span><b>Notebook</b></div>
      <button class="rd-close" data-act="close" aria-label="Close notebook">×</button></header>
    <div class="rd-drawer-body" id="rd-drawer-body"></div>
    <footer><span>Saved only in this browser.</span><button class="rd-textbtn" data-act="reset">Reset route</button></footer>`;
  document.body.appendChild(drawer);

  function drawerHTML() {
    const rows = Q.filter(seen);
    if (!rows.length) {
      return `<p class="rd-empty">Nothing here yet. Choose an act or a question, commit to a guess, and open the evidence.</p>`;
    }
    return rows.map(q => `<div class="rd-note">
      <div class="rd-tag">${q.story ? "ACT " + q.act + " · " + q.tag : q.tag}</div>
      <b>${q.story ? q.title : q.q}</b>
      <div class="rd-note-line">${answered(q) ? `You said <i>${labelOf(q, state.answers[q.id])}</i>.` : "No guess committed."}</div>
      <div class="rd-note-line">Measured: <i>${q.answerTitle}</i>.</div>
      ${q.story
        ? `<button class="rd-link" data-story="${q.id}" data-side="inside">Open story →</button>`
        : `<button class="rd-link" data-open="${q.id}">Open evidence →</button>`}
    </div>`).join("");
  }

  function renderDrawer() {
    const body = drawer.querySelector("#rd-drawer-body");
    if (body) body.innerHTML = drawerHTML();
  }

  /* ------------------------------------------------------------------ chrome */
  const dock = document.createElement("div");
  dock.className = "reader-dock";
  dock.innerHTML = `<button data-act="board">Board</button>
    <button data-act="notebook">Notebook <b data-nb2>0</b></button>
    <button data-act="next">Next →</button>`;
  document.body.appendChild(dock);

  function renderChrome() {
    const nAnswered = Q.filter(answered).length;
    const nSeen = Q.filter(seen).length;
    const active = state.board === "story" ? STORY : ASK;
    const activeSeen = active.filter(seen).length;
    const progress = root.querySelector("#rd-progress");
    if (progress) {
      progress.textContent = state.board === "story"
        ? `${activeSeen}/${STORY.length} acts opened · ${nAnswered} guesses`
        : `${nAnswered} guesses · ${activeSeen}/${ASK.length} chapters opened`;
    }
    root.querySelectorAll("[data-nb]").forEach(el => { el.textContent = nSeen; });
    dock.querySelectorAll("[data-nb2]").forEach(el => { el.textContent = nSeen; });
    root.querySelectorAll("[data-lens]").forEach(b => b.classList.toggle("on", b.dataset.lens === state.lens));
    root.querySelectorAll("[data-scenario]").forEach(b => b.classList.toggle("on", b.dataset.scenario === state.scenario));
    root.querySelectorAll("[data-board]").forEach(b => b.classList.toggle("on", b.dataset.board === state.board));
  }

  function render() {
    const rows = state.board === "story" ? STORY : ASK;
    grid.innerHTML = rows.map(q => q.story ? storyCardHTML(q) : cardHTML(q)).join("");
    document.querySelectorAll(".reader-check").forEach(el => {
      const q = byId(el.dataset.q);
      el.innerHTML = checkHTML(q);
    });
    renderChrome();
    renderDrawer();
  }

  /* ------------------------------------------------------------------ lens */
  function applyLens(lens) {
    state.lens = lens;
    save();
    const label = lens === "all" ? "all" : (
      lens === "commuter" ? "commuter" :
      lens === "tourist/park" ? "tourist / park" :
      lens === "waterfront/leisure" ? "waterfront / leisure" : "residential");
    document.querySelectorAll(".seg").forEach(seg => {
      const btn = Array.from(seg.querySelectorAll("button")).find(b => norm(b.textContent) === norm(label));
      if (btn && !btn.classList.contains("on")) btn.click();
    });
    renderChrome();
  }

  function applyScenario(p, scroll) {
    const btn = document.querySelector(`#hero-presets [data-preset="${p}"]`);
    if (btn) btn.click();
    state.scenario = p;
    save();
    renderChrome();
    if (scroll) {
      if (document.body.classList.contains("reader-board-only")) showRange(["fig-hero"], "Forecast explorer", "Window");
      else document.getElementById("fig-hero")?.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function applyStation(id) {
    const sel = root.querySelector("#rd-station");
    if (!sel) return;
    sel.value = id ? String(id) : "";
    if (!id) return;
    state.station = +id;
    save();
    window.dispatchEvent(new CustomEvent("station-select", { detail: { id: +id } }));
    const st = (D && D.stations ? D.stations.find(s => s.id === +id) : null);
    if (st && st.arch) applyLens(st.arch);
  }

  /* ----------------------------------------------------------------- events */
  document.addEventListener("click", ev => {
    const board = ev.target.closest("[data-board]");
    if (board) { setBoard(board.dataset.board); return; }
    const story = ev.target.closest("[data-story]");
    if (story) { openStory(story.dataset.story, story.dataset.side); return; }
    const opt = ev.target.closest(".rd-opt");
    if (opt && opt.dataset.q) {
      state.answers[opt.dataset.q] = opt.dataset.opt;
      save();
      render();
      return;
    }
    const open = ev.target.closest("[data-open]");
    if (open) { openQuestion(open.dataset.open); return; }
    const skip = ev.target.closest("[data-skip]");
    if (skip) {
      state.opened[skip.dataset.skip] = true;
      save();
      setFocus(skip.dataset.skip);
      render();
      return;
    }
    const lens = ev.target.closest("[data-lens]");
    if (lens) { applyLens(lens.dataset.lens); return; }
    const scen = ev.target.closest("[data-scenario]");
    if (scen) { applyScenario(scen.dataset.scenario, true); return; }
    const act = ev.target.closest("[data-act]");
    if (!act) return;
    const a = act.dataset.act;
    if (a === "notebook") { drawer.classList.toggle("open"); renderDrawer(); }
    if (a === "close") drawer.classList.remove("open");
    if (a === "board") {
      drawer.classList.remove("open");
      clearFocus(true);
      if (storyCurrent) { state.board = "story"; save(); render(); }
    }
    if (a === "next") nextQuestion();
    if (a === "full") {
      document.body.classList.remove("reader-board-only");
      state.mode = "full"; save();
      drawer.classList.remove("open");
      clearFocus(false);
    }
    if (a === "all") {
      document.body.classList.remove("reader-board-only");
      state.mode = "full"; save();
      drawer.classList.remove("open"); clearFocus(false);
    }
    if (a === "station-go") {
      if (document.body.classList.contains("reader-board-only")) showRange(["fig-forecast"], "Forecast explorer", "Your station");
      else document.getElementById("fig-forecast")?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
    if (a === "reset") {
      if (!window.confirm("Reset your guesses, opened chapters and saved lens?")) return;
      state.answers = {}; state.opened = {}; state.lens = "all"; state.station = null; state.scenario = null;
      state.mode = "board";
      state.board = WHOLE ? "story" : "questions";
      document.body.classList.add("reader-board-only");
      save();
      const sel = root.querySelector("#rd-station");
      if (sel) sel.value = "";
      clearFocus(true);
      applyLens("all");
      render();
    }
  });

  /* station selector */
  const stationSel = root.querySelector("#rd-station");
  if (stationSel) {
    stationSel.value = state.station ? String(state.station) : "";
    stationSel.addEventListener("change", () => {
      if (!stationSel.value) return;
      applyStation(stationSel.value);
    });
  }

  /* authorial context note */
  const abstract = document.getElementById("abstract");
  if (abstract && !abstract.querySelector(".reader-author-note")) {
    const note = document.createElement("div");
    note.className = "reader-author-note";
    note.innerHTML = `<b>This is the author’s route.</b> The board above lets you take a different one. <a href="#reader-root">Back to your board</a>`;
    abstract.prepend(note);
  }

  





/* initial state: apply saved lens/scenario/station without stealing scroll */
  if (state.lens && state.lens !== "all") applyLens(state.lens);
  if (CFG.lens === "scenario" && state.scenario) applyScenario(state.scenario, false);
  if (CFG.lens === "station" && state.station) setTimeout(() => applyStation(state.station), 0);

  const footer = document.querySelector("footer.foot") || document.querySelector("footer");
  if (footer && !footer.querySelector(".reader-version-foot")) {
    const p = document.createElement("p");
    p.className = "reader-version-foot";
    p.style.cssText = "margin-top:8px;font-family:var(--sans);font-size:12px";
    p.innerHTML = WHOLE
      ? '<b>Question-board version:</b> <a href="../index.html">ask your own questions</a>'
      : '<b>Whole-story version:</b> <a href="whole/index.html">Phase I → Phase II</a>';
    footer.appendChild(p);
  }

  render();
})();

