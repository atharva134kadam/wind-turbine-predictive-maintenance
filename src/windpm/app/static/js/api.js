// Thin JSON client for the WindPM API. Throws Error(detail) on HTTP errors.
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

export const api = {
  get(path, { fresh = false } = {}) {
    if (!fresh && cache.has(path)) return cache.get(path);
    const p = request(path).catch((e) => { cache.delete(path); throw e; });
    cache.set(path, p);
    return p;
  },
  post(path, body) { return request(path, { method: "POST", body: JSON.stringify(body) }); },
};
