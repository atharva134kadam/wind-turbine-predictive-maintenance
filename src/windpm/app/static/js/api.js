// JSON client for the WindPM API. Throws Error(detail) on HTTP errors.
// In the online (static) build (window.WINDPM_STATIC), requests are served from pre-exported files in
// /data (written by scripts/export_site.py) and the single-turbine plan is computed in the browser.
import { planOne } from "./plan.js";

export const STATIC = Boolean(window.WINDPM_STATIC);
export const OFFLINE_MSG = "This runs on the on-premises WindPM server (python -m windpm.app). The online version shows the recorded data.";
const cache = new Map();

async function request(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail || detail; } catch (e) { /* not JSON */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return r.json();
}

// replay positions exported for the static build (0, 5, ..., 100 %)
export const snapP = (p) => Math.round(Math.min(Math.max(p, 0), 1) * 20) * 5;

async function staticGet(path) {
  const url = new URL(path, location.origin);
  const q = url.searchParams;
  const parts = url.pathname.replace(/^\/api\//, "").split("/");
  switch (parts[0]) {
    case "meta": case "diagnostics": case "validation": case "trust": case "about":
      return request(`/data/${parts[0]}.json`);
    case "fleet": case "planner":
      return request(`/data/${parts[0]}/p${snapP(Number(q.get("p") ?? 0.7))}.json`);
    case "turbines":
      if (q.has("sensor")) throw new Error(OFFLINE_MSG);
      return request(`/data/turbines/${Number(parts[1])}.json`);
    case "plan": {
      const cfg = await api.get("/data/plan_config.json");
      return planOne(Number(q.get("lo")), Number(q.get("md")), Number(q.get("hi")), cfg);
    }
    default:
      if (path.startsWith("/data/")) return request(path);
      throw new Error(`not available online: ${path}`);
  }
}

async function staticPost(path, body) {
  const m = path.match(/^\/api\/turbines\/(\d+)\/work-order$/);
  if (!m) throw new Error(`not available online: ${path}`);
  if (body.inject) throw new Error(OFFLINE_MSG);
  const w = await api.get(`/data/workorders/${m[1]}.json`);
  const o = body.use_llm ? w.llm : w.template;
  if (!o) throw new Error(body.use_llm ? "No AI work order was generated for this turbine." : "No alarm for this turbine, so no work order.");
  return { ...o, note: `Online version: work order prepared for the alarm on ${w.time}. Live generation for any moment runs on the on-premises server.` };
}

export const api = {
  get(path, { fresh = false } = {}) {
    if (!fresh && cache.has(path)) return cache.get(path);
    const p = (STATIC ? staticGet(path) : request(path)).catch((e) => { cache.delete(path); throw e; });
    cache.set(path, p);
    return p;
  },
  post(path, body) { return STATIC ? staticPost(path, body) : request(path, { method: "POST", body: JSON.stringify(body) }); },
};
