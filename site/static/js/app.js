// WindPM single-page app: hash router, layout, global state.
import { api, STATIC } from "./api.js";
import { disposeAll } from "./charts.js";
import { h, icon, errorBox, loading } from "./ui.js";

const NAV = [
  { section: "Operations" },
  { path: "fleet", label: "Fleet overview", icon: "fleet", load: () => import("./pages/fleet.js") },
  { path: "planner", label: "Maintenance planner", icon: "calendar", load: () => import("./pages/planner.js") },
  { path: "diagnostics", label: "Vibration diagnostics", icon: "wave", load: () => import("./pages/diagnostics.js") },
  { section: "Assurance" },
  { path: "validation", label: "Model validation", icon: "flask", load: () => import("./pages/validation.js") },
  { path: "trust", label: "Trust & safety", icon: "shield", load: () => import("./pages/trust.js") },
  { path: "about", label: "How it works", icon: "book", load: () => import("./pages/about.js") },
];
const TURBINE = { path: "turbine", load: () => import("./pages/turbine.js") };

// Global state shared by pages (replay position, ground-truth overlay), persisted per viewer.
export const state = {
  p: 0.7,
  truth: false,
  meta: null,
};
try {
  const s = JSON.parse(localStorage.getItem("windpm-state") || "{}");
  if (typeof s.p === "number") state.p = s.p;
  if (typeof s.truth === "boolean") state.truth = s.truth;
} catch (e) { /* storage unavailable */ }
export function save() {
  try { localStorage.setItem("windpm-state", JSON.stringify({ p: state.p, truth: state.truth })); } catch (e) { /* ignore */ }
}

export function go(path) { location.hash = "#/" + path; }

function renderNav(active) {
  const nav = document.getElementById("nav");
  nav.replaceChildren(...NAV.map((n) => n.section ? h("div", { class: "nav-section" }, n.section)
    : h("a", { href: `#/${n.path}`, class: active === n.path || (active === "turbine" && n.path === "fleet") ? "active" : "" },
      icon(n.icon), n.label)));
}

function renderFoot() {
  const m = state.meta;
  const foot = document.getElementById("side-foot");
  if (!m) return;
  const row = (label, ok, txt) => h("div", { class: "row" }, h("span", {}, label),
    h("span", {}, h("span", { class: "dot", style: { background: ok ? "var(--good)" : "var(--warn)" } }), txt));
  const theme = document.documentElement.dataset.theme
    || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  foot.replaceChildren(
    row("Data", true, `Wind farm ${m.farm} · ${m.turbines} turbines`),
    STATIC ? row("Mode", true, "online · recorded data") : row("Live inference", m.live_inference, m.live_inference ? "on" : "off"),
    row("AI assistant", m.llm_available, STATIC ? "pre-generated" : m.llm_available ? "local LLM" : "not installed"),
    h("div", { class: "row", style: { marginTop: "8px" } },
      STATIC ? h("span", {}) : h("a", { href: "/api/docs", target: "_blank", style: { color: "var(--nav-ink)" } }, "API docs"),
      h("button", { class: "btn sm", style: { background: "transparent", color: "var(--nav-ink)", borderColor: "rgba(255,255,255,.15)" },
        title: "Switch light/dark theme",
        onclick: () => {
          const next = theme === "dark" ? "light" : "dark";
          document.documentElement.dataset.theme = next;
          try { localStorage.setItem("windpm-theme", next); } catch (e) { /* ignore */ }
          route();
        } }, icon(theme === "dark" ? "sun" : "moon"), theme === "dark" ? "Light" : "Dark")));
}

export function topbar(title, sub, ...actions) {
  document.getElementById("topbar").replaceChildren(
    h("div", { class: "titles" }, h("h1", {}, title), sub ? h("div", { class: "sub" }, sub) : null),
    h("div", { class: "actions" }, ...actions));
}

let seq = 0;
async function route() {
  const my = ++seq;
  const [path, ...args] = (location.hash.replace(/^#\/?/, "") || "fleet").split("/");
  const entry = path === "turbine" ? TURBINE : NAV.find((n) => n.path === path) || NAV[1];
  renderNav(entry.path);
  renderFoot();
  disposeAll();
  const content = document.getElementById("content");
  document.getElementById("topbar").replaceChildren();
  loading(content);
  try {
    const mod = await entry.load();
    if (my !== seq) return;                       // user navigated away meanwhile
    content.replaceChildren();
    await mod.render(content, args, { isCurrent: () => my === seq });
  } catch (err) {
    if (my === seq) errorBox(content, err);
    console.error(err);
  }
  window.scrollTo(0, 0);
}

window.addEventListener("hashchange", route);
api.get("/api/meta").then((m) => { state.meta = m; renderFoot(); }).catch(() => {});
route();
