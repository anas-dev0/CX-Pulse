// Colour roles. Every ramp below passed the dataviz validator (ordinal, light surface).
export type RGB = [number, number, number];

const hex = (h: string): RGB => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];

export const RAMPS = {
  // Orange brand + supporting colours (Orange orange, green, purple), each ramp validated (ordinal, light surface)
  churn: ["#ff9f47", "#f07400", "#c45800", "#8f3e00", "#5a2500"].map(hex), // low -> high risk
  incidents: ["#c3a9e8", "#a885d8", "#8662c4", "#62429e", "#3f2873"].map(hex), // purple
  qoeBad: ["#ff9f47", "#f07400", "#c45800", "#8f3e00"].map(hex), // near-mid -> worst
  qoeGood: ["#6cc699", "#3fae78", "#22895a", "#126240"].map(hex), // near-mid -> best
  qoeMid: hex("#cccccc"),
};

export const FAMILY_COLORS: Record<string, string> = {
  Technical: "#4bb4e6",
  Commercial: "#ff7900",
  Cancellation: "#50be87",
};

export const css = (c: RGB, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

export function sample(stops: RGB[], t: number): RGB {
  const x = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const a = stops[i], b = stops[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

/** diverging: v below mid -> bad arm, above -> good arm, |v - mid| / span sets the step */
export function diverge(v: number, mid: number, span: number): RGB {
  if (!Number.isFinite(v)) return RAMPS.qoeMid;
  const d = (v - mid) / span;
  if (Math.abs(d) < 0.08) return RAMPS.qoeMid;
  return d < 0 ? sample(RAMPS.qoeBad, Math.min(1, -d)) : sample(RAMPS.qoeGood, Math.min(1, d));
}

export const fmt = {
  int: (v?: number | null) => (v == null || !Number.isFinite(v) ? "–" : Math.round(v).toLocaleString("en-US")),
  one: (v?: number | null) => (v == null || !Number.isFinite(v) ? "–" : v.toLocaleString("en-US", { maximumFractionDigits: 1, minimumFractionDigits: 1 })),
  two: (v?: number | null) => (v == null || !Number.isFinite(v) ? "–" : v.toLocaleString("en-US", { maximumFractionDigits: 2, minimumFractionDigits: 2 })),
  pct: (v?: number | null, d = 1) => (v == null || !Number.isFinite(v) ? "–" : `${(v * 100).toFixed(d)}%`),
};
