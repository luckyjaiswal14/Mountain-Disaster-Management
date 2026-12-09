import React from "react";

export const RISK = { LOW: "var(--low)", MEDIUM: "var(--medium)", HIGH: "var(--high)", CRITICAL: "var(--critical)" };
export const RADIUS = { LOW: 3, MEDIUM: 4, HIGH: 5.5, CRITICAL: 7.5 };
export const BANDS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"];

export const Chip = ({ level }) => <span className={`chip ${level}`}>{level}</span>;

/** Horizontal bars, labelled directly (value at bar end); native tooltip via <title>. */
export function HBars({ rows, max, fmt = (v) => v, width = 420 }) {
  const m = max ?? Math.max(...rows.map((r) => r.hi ?? r.value), 1e-9), lw = 150, bh = 18, gap = 8;
  return (
    <svg viewBox={`0 0 ${width} ${rows.length * (bh + gap)}`} width="100%" role="img" aria-label="bar chart">
      {rows.map((r, i) => {
        const y = i * (bh + gap), w = ((width - lw - 70) * r.value) / m;
        return (
          <g key={r.label}>
            <title>{`${r.label}: ${fmt(r.value)}${r.lo != null ? ` (95% CI ${fmt(r.lo)} to ${fmt(r.hi)})` : ""}`}</title>
            <text x={lw - 6} y={y + 13} textAnchor="end" fontSize="12" fill="currentColor">{r.label}</text>
            <rect x={lw} y={y} width={Math.max(w, 1)} height={bh} rx="3" fill={r.color ?? "var(--accent)"} />
            {r.lo != null && (
              <g stroke="currentColor" strokeWidth="1.5">
                <line x1={lw + ((width - lw - 70) * r.lo) / m} x2={lw + ((width - lw - 70) * r.hi) / m} y1={y + bh / 2} y2={y + bh / 2} />
              </g>
            )}
            <text x={lw + w + 6 + (r.lo != null ? ((width - lw - 70) * (r.hi - r.value)) / m : 0)} y={y + 13} fontSize="12" fill="currentColor">{fmt(r.value)}</text>
          </g>
        );
      })}
    </svg>
  );
}

/** Single-series line chart, axes recessive, hover via <title> on points. */
export function Line({ points, yLabel }) {
  const W = 640, H = 220, p = { l: 44, r: 10, t: 10, b: 28 };
  const ys = points.map((q) => q.y), max = Math.max(...ys, 1);
  const x = (i) => p.l + ((W - p.l - p.r) * i) / Math.max(points.length - 1, 1), y = (v) => H - p.b - ((H - p.t - p.b) * v) / max;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={yLabel}>
      {[0, 0.5, 1].map((f) => (
        <g key={f}><line x1={p.l} x2={W - p.r} y1={y(max * f)} y2={y(max * f)} stroke="var(--line)" /><text x={p.l - 6} y={y(max * f) + 4} fontSize="11" textAnchor="end" fill="var(--muted)">{Math.round(max * f)}</text></g>
      ))}
      <polyline fill="none" stroke="var(--accent)" strokeWidth="2" points={points.map((q, i) => `${x(i)},${y(q.y)}`).join(" ")} />
      {points.map((q, i) => <circle key={i} cx={x(i)} cy={y(q.y)} r="4" fill="var(--accent)" stroke="var(--surface)" strokeWidth="2"><title>{`${q.x}: ${q.y.toFixed(1)}`}</title></circle>)}
      {points.map((q, i) => (i % Math.ceil(points.length / 8) === 0 ? <text key={"t" + i} x={x(i)} y={H - 8} fontSize="11" textAnchor="middle" fill="var(--muted)">{q.x}</text> : null))}
      <text x={4} y={12} fontSize="11" fill="var(--muted)">{yLabel}</text>
    </svg>
  );
}

export function Confusion({ cm }) {
  const [[tn, fp], [fn, tp]] = cm, tot = tn + fp + fn + tp;
  const cell = (v, label, strong) => (
    <div style={{ padding: 12, textAlign: "center", border: "1px solid var(--line)", background: strong ? "rgba(37,125,224,.18)" : "transparent" }}>
      <div style={{ fontWeight: 700, fontSize: 20 }}>{v}</div><div className="muted">{label} ({((100 * v) / tot).toFixed(1)}%)</div>
    </div>
  );
  return (
    <div>
      <div className="muted">rows: actual, columns: predicted (threshold chosen on validation)</div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", maxWidth: 360 }}>
        {cell(tn, "true neg", true)}{cell(fp, "false pos")}{cell(fn, "false neg")}{cell(tp, "true pos", true)}
      </div>
    </div>
  );
}
