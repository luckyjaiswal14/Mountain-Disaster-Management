import React, { useEffect, useMemo, useState } from "react";
import { MapContainer, TileLayer, CircleMarker, useMapEvents } from "react-leaflet";
import { api } from "./api.js";
import { BANDS, Chip, Confusion, HBars, Line, RADIUS, RISK } from "./charts.jsx";

const PAGES = ["Home", "Risk map", "Predict", "Model performance", "Alerts", "History"];
const f2 = (v) => (typeof v === "number" ? v.toFixed(3) : v);

function useLoad(fn, deps) {
  const [s, set] = useState({ data: null, error: null, loading: true });
  useEffect(() => {
    let live = true; set((p) => ({ ...p, loading: true, error: null }));
    fn().then((d) => live && set({ data: d, error: null, loading: false })).catch((e) => live && set({ data: null, error: e.message, loading: false }));
    return () => { live = false; };
  }, deps); // eslint-disable-line
  return s;
}
const Status = ({ s }) => (s.loading ? <p className="muted">Loading…</p> : s.error ? <p className="err">{s.error}</p> : null);

function Legend() {
  return (
    <div className="legend" aria-label="risk legend">
      {BANDS.map((b) => (<span key={b}><span className="dot" style={{ background: RISK[b], width: RADIUS[b] * 2 + 2, height: RADIUS[b] * 2 + 2 }} />{b}</span>))}
      <span className="muted">(colour and marker size both encode level)</span>
    </div>
  );
}

function Drivers({ drivers }) {
  if (!drivers?.length) return <p className="muted">No feature pushed this score up strongly.</p>;
  return <ul className="plain">{drivers.map((d) => <li key={d.feature}>{d.text}</li>)}</ul>;
}

function Home({ date }) {
  const s = useLoad(() => api.summary(date), [date]);
  const a = useLoad(() => api.alerts(date), [date]);
  if (!s.data) return <Status s={s} />;
  const d = s.data;
  return (
    <>
      <div className="grid">
        <div className="card"><h3>Monitored cells (1 km)</h3><div className="stat">{d.monitored_cells.toLocaleString()}</div></div>
        <div className="card"><h3>Mean score</h3><div className="stat">{d.mean_score}</div><div className="muted">relative risk index, 0-100</div></div>
        <div className="card"><h3>Highest score</h3><div className="stat">{d.max_score}</div><div className="muted">date {d.date}</div></div>
      </div>
      <div className="grid" style={{ marginTop: 12 }}>
        <div className="card"><h3>Risk distribution</h3>
          <HBars rows={BANDS.map((b) => ({ label: b, value: d.distribution[b], color: RISK[b] }))} fmt={(v) => v.toLocaleString()} />
          <div className="muted">Categories are alert-capacity bands from validation scores (top 2% CRITICAL), not measured probabilities.</div></div>
        <div className="card"><h3>Recent alerts (simulated)</h3><Status s={a} />
          {a.data && (a.data.alerts.length ? <table><tbody>{a.data.alerts.slice(0, 6).map((x) => (<tr key={x.id}><td>{x.sector}</td><td>{x.level}</td><td>{x.score}</td></tr>))}</tbody></table> : <p className="muted">None for this date. Open the Alerts page and press Evaluate.</p>)}
        </div>
      </div>
    </>
  );
}

function RiskMap({ date }) {
  const m = useLoad(() => api.map(date), [date]);
  const [sel, setSel] = useState(null); const [detail, setDetail] = useState(null); const [err, setErr] = useState(null);
  useEffect(() => { if (sel == null) return; setErr(null); api.cell(sel, date).then(setDetail).catch((e) => setErr(e.message)); }, [sel, date]);
  const center = useMemo(() => (m.data ? [m.data.cells.reduce((a, c) => a + c.latitude, 0) / m.data.cells.length, m.data.cells.reduce((a, c) => a + c.longitude, 0) / m.data.cells.length] : [30.55, 79.1]), [m.data]);
  if (!m.data) return <Status s={m} />;
  return (
    <div className="mapwrap">
      <div>
        <Legend />
        <div className="mapbox">
          <MapContainer center={center} zoom={9} preferCanvas style={{ height: "100%" }}>
            <TileLayer attribution="&copy; OpenStreetMap contributors" url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
            {m.data.cells.map((c) => (
              <CircleMarker key={c.cell_id} center={[c.latitude, c.longitude]} radius={RADIUS[c.category]} pathOptions={{ color: RISK[c.category].startsWith("var") ? ({ LOW: "#84b9f3", MEDIUM: "#f2a600", HIGH: "#ec4647", CRITICAL: "#7a1c8c" })[c.category] : RISK[c.category], weight: 1, fillOpacity: 0.75 }}
                eventHandlers={{ click: () => setSel(c.cell_id) }} />
            ))}
          </MapContainer>
        </div>
      </div>
      <div className="card"><h3>Cell details</h3>
        {err && <p className="err">{err}</p>}
        {!detail ? <p className="muted">Click a marker.</p> : (
          <>
            <div>Cell {detail.cell_id} <Chip level={detail.category} /></div>
            <div className="stat">{detail.score_0_100}</div><div className="muted">relative risk index (0-100), {detail.date}</div>
            <h3 style={{ marginTop: 10 }}>Main contributing indicators</h3><Drivers drivers={detail.drivers} />
            <div className="muted">Associated with higher modelled risk; not proof of cause. Sample-data model: not a real assessment.</div>
          </>
        )}
      </div>
    </div>
  );
}

function ClickPick({ onPick }) { useMapEvents({ click: (e) => onPick(e.latlng) }); return null; }

function Predict({ date }) {
  const [lat, setLat] = useState("30.55"); const [lon, setLon] = useState("79.10");
  const [res, setRes] = useState(null); const [err, setErr] = useState(null); const [busy, setBusy] = useState(false);
  const run = async (la = lat, lo = lon) => {
    setBusy(true); setErr(null);
    try { setRes(await api.predict({ latitude: parseFloat(la), longitude: parseFloat(lo), date })); } catch (e) { setErr(e.message); setRes(null); }
    setBusy(false);
  };
  return (
    <div className="mapwrap">
      <div className="card"><h3>Enter or click coordinates</h3>
        <div className="row"><div><label>Latitude</label><input value={lat} onChange={(e) => setLat(e.target.value)} /></div>
          <div><label>Longitude</label><input value={lon} onChange={(e) => setLon(e.target.value)} /></div>
          <button className="btn primary" disabled={busy} onClick={() => run()}>Predict</button></div>
        <div className="mapbox" style={{ height: 380, marginTop: 10 }}>
          <MapContainer center={[30.55, 79.1]} zoom={8} style={{ height: "100%" }}>
            <TileLayer attribution="&copy; OpenStreetMap contributors" url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" />
            <ClickPick onPick={(ll) => { setLat(ll.lat.toFixed(4)); setLon(ll.lng.toFixed(4)); run(ll.lat, ll.lng); }} />
          </MapContainer>
        </div>
        {err && <p className="err">{err}</p>}
      </div>
      <div className="card"><h3>Result</h3>
        {!res ? <p className="muted">Predictions use the precomputed feature store for the selected date (the demo does not call Earth Engine live).</p> : (
          <>
            <div className="stat">{res.score_0_100} <Chip level={res.category} /></div>
            <div className="muted">Snapped to cell {res.cell_id}, {res.snapped_to.distance_km} km away. {res.data_mode === "synthetic" ? "SAMPLE prediction (synthetic data)." : ""}</div>
            <h3 style={{ marginTop: 10 }}>Main contributing indicators</h3><Drivers drivers={res.drivers} />
            <h3>Model outputs (calibrated)</h3>
            <table><tbody>{Object.entries(res.member_probabilities).map(([k, v]) => <tr key={k}><td>{k}</td><td>{(v * 100).toFixed(1)}</td></tr>)}</tbody></table>
            <div className="muted">{res.note}</div>
          </>
        )}
      </div>
    </div>
  );
}

function Performance() {
  const m = useLoad(() => api.metrics(), []);
  const [sel, setSel] = useState("fusion_gated_equal");
  if (!m.data) return <Status s={m} />;
  const mm = m.data.manifest_metrics, names = Object.keys(mm), h = m.data.hybrid_results;
  const bars = names.map((k) => ({ label: k, value: mm[k].pr_auc, lo: mm[k].pr_auc_ci95?.[0], hi: mm[k].pr_auc_ci95?.[1], color: k.startsWith("fusion") ? "var(--accent)" : "var(--muted)" }));
  return (
    <>
      <p className="muted"><b>{m.data.banner}</b></p>
      <div className="card"><h3>PR-AUC with 95% block-bootstrap interval (primary metric, test set)</h3><HBars rows={bars} max={1} fmt={f2} width={560} /></div>
      <div className="card" style={{ marginTop: 12, overflowX: "auto" }}><h3>All metrics (test)</h3>
        <table><thead><tr><th>model</th><th>accuracy*</th><th>precision</th><th>recall</th><th>F1</th><th>ROC-AUC</th><th>PR-AUC</th><th>Brier</th></tr></thead>
          <tbody>{names.map((k) => <tr key={k}><td>{k}</td>{["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"].map((c) => <td key={c}>{f2(mm[k][c])}</td>)}</tr>)}</tbody></table>
        <div className="muted">*Accuracy is shown because it was requested, but with rare events it is misleading; use PR-AUC and recall.</div></div>
      <div className="card" style={{ marginTop: 12 }}><h3>Confusion matrix</h3>
        <select value={sel} onChange={(e) => setSel(e.target.value)}>{names.map((k) => <option key={k}>{k}</option>)}</select>
        <Confusion cm={mm[sel].confusion_matrix} /></div>
      {h && <div className="card" style={{ marginTop: 12 }}><h3>Is each extra model worth it? (paired PR-AUC difference, 95% CI)</h3>
        <ul className="plain">{Object.entries(h.paired_pr_auc_diff_ci95).map(([k, v]) => <li key={k}>{k}: [{v[0].toFixed(3)}, {v[1].toFixed(3)}] {v[0] <= 0 && v[1] >= 0 ? "(no demonstrated gain)" : v[0] > 0 ? "(gain)" : "(worse)"}</li>)}</ul>
        {h.excluded_members?.length ? <p className="muted">Excluded from fusion by the validation gate: {h.excluded_members.join(", ")}.</p> : null}</div>}
    </>
  );
}

function Alerts({ date }) {
  const cfg = useLoad(() => api.alertCfg(), []); const [t, setT] = useState(null);
  const [list, setList] = useState(null); const [msg, setMsg] = useState(null); const [err, setErr] = useState(null);
  useEffect(() => { if (cfg.data) setT(cfg.data.thresholds); }, [cfg.data]);
  useEffect(() => { api.alerts(date).then(setList).catch((e) => setErr(e.message)); }, [date]);
  const save = async () => { setErr(null); try { await api.setAlertCfg(Object.fromEntries(Object.entries(t).map(([k, v]) => [k, Number(v)]))); const r = await api.evaluate(date); setMsg(`${r.n_alerts} alerts created (${r.n_cells_over_advisory} cells over the advisory threshold). SMS: ${r.sms}.`); setList(await api.alerts(date)); } catch (e) { setErr(e.message); } };
  return (
    <>
      <div className="card"><h3>Simulated alert thresholds (score 0-100)</h3>
        {t && <div className="row">{Object.keys(t).map((k) => <div key={k}><label>{k}</label><input type="number" min="0" max="100" value={t[k]} onChange={(e) => setT({ ...t, [k]: e.target.value })} /></div>)}
          <button className="btn primary" onClick={save}>Save and evaluate {date}</button></div>}
        {msg && <p>{msg}</p>}{err && <p className="err">{err}</p>}
        <p className="muted">No messages are sent. SMS is an optional later integration. Alerts are simulated from sample-data scores.</p></div>
      <div className="card" style={{ marginTop: 12, overflowX: "auto" }}><h3>Alerts for {date}</h3>
        {list && (list.alerts.length ? <table><thead><tr><th>region</th><th>level</th><th>score</th><th>category</th><th>contributing factors</th></tr></thead>
          <tbody>{list.alerts.map((a) => <tr key={a.id}><td>{a.sector} (cell {a.cell_id})</td><td>{a.level}</td><td>{a.score}</td><td><Chip level={a.category} /></td><td>{a.factors.join("; ") || "-"}</td></tr>)}</tbody></table> : <p className="muted">No alerts yet for this date.</p>)}</div>
    </>
  );
}

function History() {
  const r = useLoad(() => api.histRain(), []); const i = useLoad(() => api.histInd(), []);
  return (
    <>
      <div className="card"><h3>Monthly rainfall, regional series (mm)</h3><Status s={r} />
        {r.data && <Line points={r.data.monthly_rain_mm.map((p) => ({ x: p.month, y: p.rain_mm }))} yLabel="mm / month" />}
        <div className="muted">Synthetic rainfall for pipeline testing, not IMD/CHIRPS/IMERG observations.</div></div>
      <div className="card" style={{ marginTop: 12 }}><h3>Anthropogenic indicators by elevation band</h3><Status s={i} />
        {i.data && <><p className="muted"><b>{i.data.note}</b> Time trends will appear once real multi-year data are ingested.</p>
          <table><thead><tr><th>band</th><th>vegetation loss</th><th>human disturbance</th><th>built-up change</th></tr></thead>
            <tbody>{i.data.by_elevation_band.map((b) => <tr key={b.band}><td>{b.band}</td><td>{b.vegetation_loss}</td><td>{b.human_disturbance_index}</td><td>{b.built_up_change}</td></tr>)}</tbody></table></>}</div>
    </>
  );
}

export default function App() {
  const [page, setPage] = useState("Home"); const d = useLoad(() => api.dates(), []); const [date, setDate] = useState(null);
  useEffect(() => { if (d.data && !date) setDate(d.data.default); }, [d.data]); // eslint-disable-line
  const banner = d.data?.banner ?? "Connecting to API…";
  return (
    <>
      <div className="banner" role="alert">{d.data?.data_mode === "real" ? "Real-data mode" : "SAMPLE MODE: synthetic data. Nothing here is a real risk assessment."} {d.data ? "" : banner}</div>
      <header><h1>Mountain Disaster Early Warning</h1>
        <nav>{PAGES.map((p) => <button key={p} className={p === page ? "active" : ""} onClick={() => setPage(p)}>{p}</button>)}</nav>
        <span className="spacer" />
        {d.data && date && <label style={{ margin: 0 }}>Date <select value={date} onChange={(e) => setDate(e.target.value)}>{d.data.dates.filter((_, i) => i % 7 === 0 || d.data.dates[i] === d.data.default).map((x) => <option key={x}>{x}</option>)}</select></label>}
      </header>
      <main>
        {d.error && <p className="err">{d.error}</p>}
        {date && (page === "Home" ? <Home date={date} /> : page === "Risk map" ? <RiskMap date={date} /> : page === "Predict" ? <Predict date={date} /> : page === "Model performance" ? <Performance /> : page === "Alerts" ? <Alerts date={date} /> : <History />)}
      </main>
    </>
  );
}
