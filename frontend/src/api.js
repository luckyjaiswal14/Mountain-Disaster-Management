const BASE = import.meta.env.VITE_API ?? "http://127.0.0.1:8000";
async function req(path, opts) {
  let res;
  try { res = await fetch(BASE + path, opts); }
  catch { throw new Error("Cannot reach the API. Is the backend running on " + BASE + "?"); }
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch {}
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json();
}
export const api = {
  dates: () => req("/dates"),
  summary: (d) => req(`/summary?date=${d}`),
  map: (d) => req(`/risk-map?date=${d}`),
  cell: (id, d) => req(`/cells/${id}?date=${d}`),
  predict: (body) => req("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  metrics: () => req("/metrics"),
  alerts: (d) => req(`/alerts?date=${d}`),
  alertCfg: () => req("/alerts/config"),
  setAlertCfg: (t) => req("/alerts/config", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(t) }),
  evaluate: (d) => req(`/alerts/evaluate?date=${d}`, { method: "POST" }),
  histRain: () => req("/history/rainfall"),
  histInd: () => req("/history/indicators"),
};
