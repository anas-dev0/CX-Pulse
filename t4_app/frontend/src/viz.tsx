// Small, dependency-free SVG charts for the decision tabs (value, network impact, campaigns, repair what-if).
// One visual language: orange = the recommended action / its result, grey = the baseline or the alternative,
// thin marks, direct labels on the marks (no colour-only legends), recessive grid.
import type { ReactNode } from "react";
import { fmt } from "./theme";

export const C = { act: "#ff7900", actInk: "#b34700", base: "#8f8f8f", baseLight: "#d9d9d9", ink: "#000", ink2: "#595959", grid: "#ececec" };

/** The one-sentence answer that opens every decision tab. Wrap key numbers in <Hl>. */
export function Answer({ children, sub }: { children: ReactNode; sub?: ReactNode }) {
  return (
    <div className="answer">
      <p className="answer-main">{children}</p>
      {sub && <p className="answer-sub">{sub}</p>}
    </div>
  );
}
export const Hl = ({ children }: { children: ReactNode }) => <b className="hl">{children}</b>;

/** Method notes, folded by default so the picture comes first. */
export function Method({ children, title = "How this is computed" }: { children: ReactNode; title?: string }) {
  return (
    <details className="method">
      <summary>{title}</summary>
      <div className="method-body">{children}</div>
    </details>
  );
}

/** A left-to-right chain of quantities, e.g. calls -> churners -> kept -> revenue. The last step carries the accent. */
export function Flow({ steps }: { steps: { n: string; label: ReactNode; assumption?: boolean }[] }) {
  return (
    <ol className="flow" aria-label="From calls to revenue protected">
      {steps.map((s, i) => (
        <li key={i} className={i === steps.length - 1 ? "last" : ""}>
          <span className="flow-n">{s.n}</span>
          <span className="flow-l">{s.label}{s.assumption && <em className="assume">assumption</em>}</span>
        </li>
      ))}
    </ol>
  );
}

const nice = (v: number) => {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  const m = v / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
};
const kfmt = (v: number) => (v >= 10000 ? `${Math.round(v / 1000)}k` : v >= 1000 ? `${(v / 1000).toFixed(1).replace(/\.0$/, "")}k` : `${Math.round(v)}`);

/** Cumulative gain: value reached against customers called, for two rankings; the gap at the budget is annotated. */
export function GainChart({ n, a, b, at, aLabel, bLabel, yLabel, xLabel }: {
  n: number[]; a: number[]; b: number[]; at: number; aLabel: string; bLabel: string; yLabel: string; xLabel: string;
}) {
  const W = 560, H = 240, L = 46, R = 14, T = 26, B = 34;
  const xMax = Math.max(...n, 1);
  const yStep = nice(Math.max(...a, ...b, 1) / 4);
  const yMax = Math.ceil(Math.max(...a, ...b, 1) / yStep) * yStep;
  const xStep = nice(xMax / 5);
  const x = (v: number) => L + (v / xMax) * (W - L - R);
  const y = (v: number) => T + (1 - v / yMax) * (H - T - B);
  const path = (ys: number[]) => n.map((v, i) => `${i ? "L" : "M"}${x(v).toFixed(1)},${y(ys[i]).toFixed(1)}`).join("");
  const interp = (ys: number[], v: number) => {
    for (let i = 1; i < n.length; i++) if (n[i] >= v) { const f = (v - n[i - 1]) / Math.max(1e-9, n[i] - n[i - 1]); return ys[i - 1] + f * (ys[i] - ys[i - 1]); }
    return ys[ys.length - 1];
  };
  const atC = Math.min(at, xMax);
  const ya = interp(a, atC), yb = interp(b, atC);
  const ticks = Array.from({ length: Math.round(yMax / yStep) + 1 }, (_, i) => i * yStep);
  const xt = Array.from({ length: Math.floor(xMax / xStep) + 1 }, (_, i) => i * xStep);
  // shaded gain between the two rankings up to the budget
  const upto = n.filter((v) => v <= atC);
  const area = upto.length > 1
    ? `M${x(upto[0])},${y(a[0])}` + upto.map((v, i) => `L${x(v)},${y(a[i])}`).join("") + `L${x(atC)},${y(ya)}L${x(atC)},${y(yb)}` +
      upto.map((_, i) => upto.length - 1 - i).map((i) => `L${x(upto[i])},${y(b[i])}`).join("") + "Z"
    : "";
  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel} against ${xLabel}: ${aLabel} reaches ${fmt.int(ya)} at ${fmt.int(atC)}, ${bLabel} ${fmt.int(yb)}`}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={L} x2={W - R} y1={y(t)} y2={y(t)} stroke={C.grid} />
            <text x={L - 8} y={y(t) + 4} textAnchor="end" className="ax">{kfmt(t)}</text>
          </g>
        ))}
        {xt.map((t) => <text key={t} x={x(t)} y={H - B + 18} textAnchor="middle" className="ax">{kfmt(t)}</text>)}
        <text x={L} y={H - 2} className="ax-t">{xLabel} →</text>
        <text x={L - 40} y={11} className="ax-t">{yLabel} ↑</text>
        {area && <path d={area} fill={C.act} opacity={0.14} />}
        <path d={path(b)} fill="none" stroke={C.base} strokeWidth={2} strokeDasharray="5 4" />
        <path d={path(a)} fill="none" stroke={C.act} strokeWidth={2.5} />
        <line x1={x(atC)} x2={x(atC)} y1={T} y2={H - B} stroke={C.ink} strokeWidth={1} />
        <circle cx={x(atC)} cy={y(ya)} r={4.5} fill={C.act} stroke="#fff" strokeWidth={2} />
        <circle cx={x(atC)} cy={y(yb)} r={4.5} fill={C.base} stroke="#fff" strokeWidth={2} />
        <text x={x(atC) + 8} y={(y(ya) + y(yb)) / 2 + 4} className="gap-l">+{fmt.int(ya - yb)}</text>
        {(() => {
          // direct labels on the lines, at 55% of the x range, where the two rankings are apart
          const xl = xMax * 0.55, ya2 = interp(a, xl), yb2 = interp(b, xl);
          return (
            <>
              <text x={x(xl)} y={y(ya2) - 8} className="lab act">{aLabel}</text>
              <text x={x(xl)} y={Math.max(y(yb2) + 16, y(ya2) + 14)} className="lab base">{bLabel}</text>
            </>
          );
        })()}
      </svg>
    </figure>
  );
}

/** Horizontal bars on one shared scale, each with an optional uncertainty range (whisker). */
export function RangeBars({ rows, max, unit }: { rows: { label: ReactNode; v: number; lo?: number; hi?: number; tone: "base" | "act"; note?: string }[]; max?: number; unit?: string }) {
  const m = max ?? Math.max(...rows.map((r) => r.hi ?? r.v), 1);
  return (
    <div className="rbars">
      {rows.map((r, i) => (
        <div className="rbar" key={i}>
          <span className="rbar-l">{r.label}</span>
          <span className="rbar-track">
            <span className={`rbar-fill ${r.tone}`} style={{ width: `${Math.max(0.6, (r.v / m) * 100)}%` }} />
            {r.lo != null && r.hi != null && (
              <span className="rbar-range" style={{ left: `${(r.lo / m) * 100}%`, width: `${Math.max(0.4, ((r.hi - r.lo) / m) * 100)}%` }} />
            )}
          </span>
          <span className="rbar-v"><strong>{r.v >= 100 ? fmt.int(r.v) : fmt.one(r.v)}</strong>{unit ? ` ${unit}` : ""}{r.note && <span className="rbar-n">{r.note}</span>}</span>
        </div>
      ))}
    </div>
  );
}

/** Share of a whole as one bar: `part` of `whole`, labelled at both ends. */
export function ShareBar({ part, whole, partLabel, restLabel }: { part: number; whole: number; partLabel: string; restLabel: string }) {
  const s = whole > 0 ? part / whole : 0;
  return (
    <div className="share" role="img" aria-label={`${fmt.int(part)} of ${fmt.int(whole)} ${partLabel}`}>
      <div className="share-track">
        <span className="share-a" style={{ width: `${s * 100}%` }} />
        <span className="share-b" style={{ width: `${(1 - s) * 100}%` }} />
      </div>
      <div className="share-legend">
        <span><strong>{fmt.int(part)}</strong> {partLabel} ({fmt.pct(s, 0)})</span>
        <span className="muted">{fmt.int(whole - part)} {restLabel}</span>
      </div>
    </div>
  );
}

/** Observed / model-expected churn per third of site quality: 1.0 = the model already explains it. */
export function ThirdsChart({ title, thirds, used }: { title: string; thirds: any[]; used: boolean }) {
  if (!thirds?.length) return null;
  const W = 250, H = 150, L = 10, R = 10, T = 22, B = 40;
  const vals = thirds.map((t) => t.observed_over_expected);
  const lo = Math.min(0.85, ...vals) - 0.02, hi = Math.max(1.15, ...vals) + 0.02;
  const y = (v: number) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  const bw = (W - L - R) / thirds.length;
  const names = ["Worst third", "Middle third", "Best third"];
  return (
    <figure className="thirds">
      <figcaption><strong>{title}</strong> <span className={used ? "badge on" : "badge"}>{used ? "effect applied" : "no effect: not applied"}</span></figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title}: observed over expected churn ${vals.map((v) => v.toFixed(2)).join(", ")} from worst to best site quality`}>
        <line x1={L} x2={W - R} y1={y(1)} y2={y(1)} stroke={C.ink2} strokeDasharray="3 3" />
        {thirds.map((t, i) => {
          const v = t.observed_over_expected, x0 = L + i * bw + bw * 0.22, w = bw * 0.56;
          const top = Math.min(y(v), y(1)), h = Math.abs(y(v) - y(1));
          return (
            <g key={i}>
              <rect x={x0} y={top} width={w} height={Math.max(1.5, h)} rx={2} fill={v > 1 ? C.act : C.base} />
              <text x={x0 + w / 2} y={v > 1 ? top - 5 : top + h + 13} textAnchor="middle" className="bar-v">{v > 1 ? "+" : "−"}{Math.abs((v - 1) * 100).toFixed(0)}%</text>
              <text x={x0 + w / 2} y={H - B + 16} textAnchor="middle" className="ax">{names[i] ?? t.qos_third}</text>
              <text x={x0 + w / 2} y={H - B + 29} textAnchor="middle" className="ax light">QoS {fmt.one(t.qos_min)}–{fmt.one(t.qos_max)}</text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}

/** Before -> after on one scale per row (dumbbell). Grey dot = today, orange dot = after the action. */
export function BeforeAfter({ rows }: { rows: { label: string; before: number; after: number; max: number; fmt?: (v: number) => string; better: "up" | "down"; note?: string }[] }) {
  return (
    <div className="ba2">
      {rows.map((r, i) => {
        const f = r.fmt ?? fmt.one;
        const pa = (r.after / r.max) * 100, pb = (r.before / r.max) * 100;
        const improved = r.better === "up" ? r.after > r.before + 1e-9 : r.after < r.before - 1e-9;
        return (
          <div className="ba2-row" key={i}>
            <span className="ba2-l">{r.label}</span>
            <span className="ba2-track">
              <span className="ba2-line" style={{ left: `${Math.min(pa, pb)}%`, width: `${Math.abs(pa - pb)}%`, background: improved ? C.act : C.baseLight }} />
              <span className="ba2-dot before" style={{ left: `${pb}%` }} title={`today ${f(r.before)}`} />
              <span className={`ba2-dot after ${improved ? "" : "same"}`} style={{ left: `${pa}%` }} title={`after ${f(r.after)}`} />
            </span>
            <span className="ba2-v"><span className="muted">{f(r.before)}</span> → <strong>{f(r.after)}</strong>{r.note && <span className="ba2-n">{r.note}</span>}</span>
          </div>
        );
      })}
    </div>
  );
}

/** Contacted vs held-out split of a campaign list, drawn to scale. */
export function SplitBar({ contacted, holdout }: { contacted: number; holdout: number }) {
  const t = contacted + holdout || 1;
  return (
    <div className="split" role="img" aria-label={`${fmt.int(contacted)} contacted, ${fmt.int(holdout)} held out`}>
      <div className="split-track">
        <span className="split-a" style={{ width: `${(contacted / t) * 100}%` }}><b>{fmt.int(contacted)}</b> contacted</span>
        <span className="split-b" style={{ width: `${(holdout / t) * 100}%` }}><b>{fmt.int(holdout)}</b> held out</span>
      </div>
    </div>
  );
}

/** Where churn must fall for the campaign to be told apart from chance: 0 .. baseline scale with the threshold. */
export function DetectScale({ base, mdr }: { base: number; mdr: number | null }) {
  if (mdr == null) return null;
  const target = Math.max(0, base - mdr);
  const max = Math.max(base * 1.15, 0.01);
  const p = (v: number) => `${(v / max) * 100}%`;
  return (
    <>
    <div className="detect-cap">Churn among the customers called</div>
    <div className="detect" role="img" aria-label={`Churn expected ${fmt.pct(base, 1)}; must fall to ${fmt.pct(target, 1)} or lower to be detectable`}>
      <div className="detect-track">
        <span className="detect-zone" style={{ width: p(target) }} />
        <span className="detect-mark base" style={{ left: p(base) }}><i />{fmt.pct(base, 1)}<small>expected without action</small></span>
        <span className="detect-mark goal" style={{ left: p(target) }}><i />{fmt.pct(target, 1)}<small>must reach to prove it worked</small></span>
      </div>
    </div>
    </>
  );
}

/** Churn in the contacted group vs the holdout, each with its rate; the gap is the campaign's effect. */
export function ArmBars({ contacted, holdout, sig }: { contacted: number; holdout: number; sig: boolean }) {
  const max = Math.max(contacted, holdout, 0.0001) * 1.1;
  return (
    <div className="rbars">
      <div className="rbar"><span className="rbar-l">Held out (no action)</span><span className="rbar-track"><span className="rbar-fill base" style={{ width: `${(holdout / max) * 100}%` }} /></span><span className="rbar-v"><strong>{fmt.pct(holdout, 1)}</strong> churned</span></div>
      <div className="rbar"><span className="rbar-l">Contacted</span><span className="rbar-track"><span className={`rbar-fill ${sig ? "act" : "act faint"}`} style={{ width: `${(contacted / max) * 100}%` }} /></span><span className="rbar-v"><strong>{fmt.pct(contacted, 1)}</strong> churned</span></div>
    </div>
  );
}
