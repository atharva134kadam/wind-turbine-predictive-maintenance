// DOM helpers, formatting, icons and shared components.
export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

const P = {
  fleet: '<path d="M12 12V3M12 12l7.8 4.5M12 12l-7.8 4.5"/><circle cx="12" cy="12" r="1.6"/><path d="M12 13.5V21"/>',
  turbine: '<path d="M12 11V2.5M12 11l7.4 4.3M12 11l-7.4 4.3M12 12.5V21.5M9 21.5h6"/>',
  calendar: '<rect x="3.5" y="5" width="17" height="15" rx="2"/><path d="M3.5 9.5h17M8 3v4M16 3v4"/>',
  wave: '<path d="M2 12h3l2-6 3 12 3-9 2 6 2-3h5"/>',
  check: '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
  shield: '<path d="M12 3l8 3v6c0 4.5-3.4 8.2-8 9-4.6-.8-8-4.5-8-9V6z"/><path d="M8.5 12l2.5 2.5 4.5-5"/>',
  book: '<path d="M4 5.5A2.5 2.5 0 016.5 3H20v15H6.5A2.5 2.5 0 004 20.5z"/><path d="M4 20.5A2.5 2.5 0 016.5 18H20v3H6.5"/>',
  alert: '<path d="M12 3.5L2.5 20h19z"/><path d="M12 10v4.5M12 17.2v.3"/>',
  eye: '<path d="M2 12s3.6-6.5 10-6.5S22 12 22 12s-3.6 6.5-10 6.5S2 12 2 12z"/><circle cx="12" cy="12" r="2.8"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5.5M12 7.6v.3"/>',
  play: '<path d="M7 4.5v15l12-7.5z"/>',
  pause: '<path d="M7 4.5v15M17 4.5v15"/>',
  spark: '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5L18 18M6 18l2.5-2.5M15.5 8.5L18 6"/>',
  doc: '<path d="M6 2.5h8l4 4V21.5H6z"/><path d="M14 2.5v4h4M9 12h6M9 16h6"/>',
  flask: '<path d="M9.5 3h5M10 3v6L4.5 19a1.5 1.5 0 001.3 2.2h12.4a1.5 1.5 0 001.3-2.2L14 9V3"/><path d="M7 15h10"/>',
  moon: '<path d="M20 14.5A8 8 0 119.5 4a6.5 6.5 0 0010.5 10.5z"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M4.9 4.9l1.8 1.8M17.3 17.3l1.8 1.8M4.9 19.1l1.8-1.8M17.3 6.7l1.8-1.8"/>',
  back: '<path d="M15 5l-7 7 7 7"/>',
  gauge: '<path d="M4 17a8 8 0 1116 0"/><path d="M12 17l4-6"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5.5l3.5 2"/>',
  euro: '<path d="M18 6.5A7 7 0 107 17.5 7 7 0 0018 17.5M4 10.5h9M4 13.5h9"/>',
  tool: '<path d="M14.5 6.5a4 4 0 015 5l-9 9-3-3 9-9a4 4 0 01-2-2z"/>',
};
export function icon(name, cls = "") {
  return h("span", { class: "ico " + cls, html: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${P[name] || ""}</svg>` }).firstChild;
}

export const STATUS = {
  normal: { cls: "good", icon: "check", label: "Normal" },
  watch: { cls: "warn", icon: "eye", label: "Watch" },
  alarm: { cls: "crit", icon: "alert", label: "Alarm" },
  failed: { cls: "neutral", icon: "x", label: "Failure recorded" },
  met: { cls: "good", icon: "check", label: "Met" },
  partial: { cls: "warn", icon: "eye", label: "Partly met" },
  "not met": { cls: "crit", icon: "x", label: "Not met" },
  detected: { cls: "good", icon: "check", label: "Detected" },
  missed: { cls: "crit", icon: "x", label: "Missed" },
  "false alarm": { cls: "serious", icon: "alert", label: "False alarm" },
  ok: { cls: "neutral", icon: "check", label: "No alarm" },
  passed: { cls: "good", icon: "check", label: "Grounding passed" },
  rejected: { cls: "crit", icon: "x", label: "Rejected" },
};
export function pill(kind, label) {
  const s = STATUS[kind] || { cls: "neutral", icon: "info", label: kind };
  return h("span", { class: `pill ${s.cls}` }, icon(s.icon), label || s.label);
}

export function card({ title, sub, right, flush = false, cls = "" } = {}, ...body) {
  return h("div", { class: "card " + cls },
    title || right ? h("div", { class: "card-h" }, h("div", {}, title ? h("h2", {}, title) : null, sub ? h("div", { class: "sub" }, sub) : null),
      right ? h("div", { class: "right" }, right) : null) : null,
    h("div", { class: "card-b" + (flush ? " flush" : "") }, ...body));
}

export function kpi(label, value, foot, ico) {
  return h("div", { class: "card kpi" }, h("div", { class: "label" }, ico ? icon(ico) : null, label),
    h("div", { class: "value num" }, value), foot ? h("div", { class: "foot" }, foot) : null);
}

export function table(cols, rows, { onRow, empty = "No rows" } = {}) {
  if (!rows.length) return h("div", { class: "empty" }, empty);
  return h("div", { class: "table-wrap" }, h("table", { class: "t" },
    h("thead", {}, h("tr", {}, cols.map((c) => h("th", { class: c.align === "r" ? "r" : "" }, c.label)))),
    h("tbody", {}, rows.map((r) => h("tr", { class: onRow ? "click" : "", onclick: onRow ? () => onRow(r) : null },
      cols.map((c) => { const v = c.render ? c.render(r) : r[c.key]; return h("td", { class: (c.align === "r" ? "r " : "") + (c.num ? "num" : "") }, v ?? "–"); }))))));
}

export function banner(kind, ...body) {
  return h("div", { class: `banner ${kind}` }, icon(kind === "info" ? "info" : "alert"), h("div", {}, ...body));
}

export function disclose(summary, ...body) {
  return h("details", { class: "disclose" }, h("summary", {}, summary), h("div", { class: "inner" }, ...body));
}

export function sparkline(values, threshold, w = 120, hgt = 28) {
  if (!values || values.length < 2) return h("span", { class: "muted" }, "–");
  const lv = values.map((v) => Math.log10(Math.max(v, 1e-3)));
  const lt = threshold ? Math.log10(threshold) : null;
  const lo = Math.min(...lv, lt ?? Infinity), hi = Math.max(...lv, lt ?? -Infinity);
  const y = (v) => hgt - 3 - ((v - lo) / (hi - lo || 1)) * (hgt - 6);
  const pts = lv.map((v, i) => `${(i / (lv.length - 1)) * w},${y(v)}`).join(" ");
  const over = threshold && values[values.length - 1] > threshold;
  return h("span", { html: `<svg width="${w}" height="${hgt}" viewBox="0 0 ${w} ${hgt}" aria-hidden="true">
    ${lt !== null ? `<line x1="0" x2="${w}" y1="${y(lt)}" y2="${y(lt)}" stroke="var(--crit)" stroke-width="1" stroke-dasharray="3 3" opacity=".7"/>` : ""}
    <polyline points="${pts}" fill="none" stroke="var(--series-1)" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/>
    <circle cx="${w}" cy="${y(lv[lv.length - 1])}" r="2.8" fill="${over ? "var(--crit)" : "var(--series-1)"}" stroke="var(--surface)" stroke-width="1.5"/></svg>` });
}

export const fmt = {
  n: (v, d = 0) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toLocaleString("en-GB", { maximumFractionDigits: d, minimumFractionDigits: d })),
  pct: (v, d = 0) => (v === null || v === undefined ? "–" : `${(v * 100).toFixed(d)} %`),
  eur: (v) => (v === null || v === undefined ? "–" : v >= 1e6 ? `€${(v / 1e6).toFixed(2)}M`
    : v < 1e4 && v % 1000 ? `€${(v / 1e3).toFixed(1)}k` : `€${Math.round(v / 1e3)}k`),
  h: (v) => (v === null || v === undefined ? "–" : v >= 48 ? `${(v / 24).toFixed(1)} d` : `${Math.round(v)} h`),
  rul: (r) => (!r ? "–" : `${fmt.h(r[1])}  [${fmt.h(r[0])} – ${fmt.h(r[2])}]`),
  dt: (s) => (s ? String(s).replace("T", " ").slice(0, 16) : "–"),
  turbine: (t) => `WT-${String(t.asset).padStart(2, "0")} · case ${t.id}`,
};

export function toast(msg, ms = 4000) {
  const el = h("div", { class: "toast" }, msg);
  document.body.append(el);
  setTimeout(() => el.remove(), ms);
}

export function loading(el, label = "Loading") {
  el.replaceChildren(h("div", { class: "skeleton", "aria-label": label }));
}

export function errorBox(el, err) {
  el.replaceChildren(banner("warn", h("b", {}, "Could not load this view. "), String(err.message || err)));
}
