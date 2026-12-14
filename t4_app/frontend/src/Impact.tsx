import { useEffect, useState } from "react";
import { api } from "./api";
import type { Selection } from "./MapView";
import { Bars, SourceNote } from "./Panels";
import { css, diverge, fmt } from "./theme";
import { Answer, BeforeAfter, Hl, Method, RangeBars, ShareBar, ThirdsChart } from "./viz";

const FAM: Record<string, string> = { accessibilite: "Access", maintien: "Retention", radio: "Radio", charge: "Load", debit: "Throughput", disponibilite: "Availability" };
const FAM_SHORT: Record<string, string> = { ...FAM, radio: "Radio quality", debit: "Throughput, latency" };
const range = (lo: number, hi: number) => `${fmt.two(lo)}–${fmt.two(hi)}`;

export function ImpactTab({ gov, onSelect, dataVersion }: { gov?: string; onSelect: (s: Selection) => void; dataVersion: number }) {
  const [data, setData] = useState<any>(null);
  const [err, setErr] = useState<string>();
  useEffect(() => {
    setErr(undefined);
    api.impact(gov).then(setData).catch((e) => setErr(e.message));
  }, [gov, dataVersion]);
  if (err) return <p className="error">{err}</p>;
  if (!data) return <p className="muted">Computing…</p>;
  if (!data.available) return <p className="muted">{data.reason}</p>;
  const n = data.national, b = data.benchmark, e = data.effect ?? {};
  const share = n.avoided / Math.max(1, n.expected_churners);
  const aMax = Math.max(0.01, ...data.rows.map((r: any) => r.avoided_high ?? r.avoided ?? 0));
  const applied = (["maxbox", "mobile"] as const).filter((p) => e[p]?.used);
  return (
    <div className="dec">
      <div className="dec-top">
        <div className="dec-story">
          <Answer sub={<>{applied.length
            ? <>Only <strong>{applied.join(" and ")}</strong> churn moves with site quality once the churn model's own prediction is accounted for; {(["maxbox", "mobile"] as const).filter((p) => e[p] && !e[p].used).join(" and ") || "no other product"} shows no measurable link, so none is applied.</>
            : <>No product shows a measurable link between site quality and churn beyond the churn model, so no network effect is applied.</>}</>}>
            Repairing each site's weakest network area would avoid about <Hl>{fmt.one(n.avoided)}</Hl> of the {fmt.int(n.expected_churners)} expected churners ({fmt.pct(share, 1)}).{" "}
            {share < 0.03 ? "Network repair is a small lever on churn; the call list is the bigger one." : share < 0.1 ? "A real lever, alongside the call list." : "A major lever on churn."}
          </Answer>
          <h3 className="vis-h">Churners avoided, to scale</h3>
          <RangeBars max={n.expected_churners} rows={[
            { label: "Expected churners in October", v: n.expected_churners, tone: "base" },
            { label: "Avoided by fixing each site's weakest KPI family", v: n.avoided, lo: n.avoided_low, hi: n.avoided_high, tone: "act", note: `range ${fmt.one(n.avoided_low)}–${fmt.one(n.avoided_high)}` },
            { label: `Avoided by lifting ${fmt.int(b.sites_below)} sites to the top third (QoS ${fmt.one(b.qos_reference)})`, v: b.avoided, lo: b.avoided_low, hi: b.avoided_high, tone: "act", note: `range ${fmt.one(b.avoided_low)}–${fmt.one(b.avoided_high)}` },
          ]} />
          <h3 className="vis-h">The riskiest customers and the network</h3>
          <ShareBar part={n.high_risk_exposed} whole={n.high_risk} partLabel={`of the ${fmt.int(n.high_risk)} highest-risk customers live on a site below QoS ${data.degraded_below}`} restLabel="on a site at or above it" />
        </div>
        <div className="dec-visual">
          <h3 className="vis-h">Does churn follow site quality? Observed vs predicted churn</h3>
          <div className="thirds-row">
            {(["maxbox", "mobile"] as const).filter((p) => e[p]).map((p) => (
              <ThirdsChart key={p} title={p === "maxbox" ? "Maxbox" : "Mobile"} thirds={e[p].terciles} used={e[p].used} />
            ))}
          </div>
          <p className="vis-note"><span className="dash-key" aria-hidden="true" /> the dashed line is what the churn model already predicts. Bars above it: more customers left than predicted. A falling staircase from worst to best sites is the network effect; a flat row means none.</p>
        </div>
      </div>

      {data.scope !== "national" && <p className="muted small">Figures above are national; the table lists sites in {data.scope}.</p>}
      <h3 className="vis-h">Sites where a repair avoids the most churn</h3>
      <div className="table-wrap">
        <table className="dec-table">
          <thead><tr><th>Site</th><th>Town</th><th>Site QoS</th><th>Weakest area</th><th className="r">Customers</th><th className="r">High risk under {data.degraded_below}</th><th>Churners avoided (range)</th></tr></thead>
          <tbody>
            {data.rows.map((r: any) => (
              <tr key={r.site_code} tabIndex={0} onClick={() => onSelect({ type: "site", id: r.site_code })} onKeyDown={(ev) => ev.key === "Enter" && onSelect({ type: "site", id: r.site_code })}>
                <td className="token">{r.site_code}</td><td>{r.ville}, {r.gov}</td>
                <td><span className="qosbar"><i style={{ width: `${r.qos}%`, background: css(diverge(r.qos, 85, 15)) }} /><b>{fmt.one(r.qos)}</b></span></td>
                <td>{FAM[r.weakest_family] ?? "–"}</td>
                <td className="r">{fmt.int(r.customers)}</td><td className="r">{fmt.int(r.high_risk_under_degraded_qos)}</td>
                <td><span className="cellbar"><i style={{ width: `${(r.avoided / aMax) * 100}%` }} /><b>{fmt.two(r.avoided)}</b><span className="muted">{range(r.avoided_low, r.avoided_high)}</span></span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Method>
        <p>{fmt.int(n.sites_degraded)} of {fmt.int(n.sites_scored)} sites are below the degraded line ({data.degraded_below}); {fmt.int(n.sites_below_65)} are below the specification's action threshold of 65.</p>
        <p>{n.high_risk_qoe_known === 0
          ? <>Voice experience is not evaluated for these customers (SmartCare covers customers still present in November and December), so poor-QoE exposure cannot be counted for them. It is not zero.</>
          : <>{fmt.int(n.high_risk_poor_qoe)} of the {fmt.int(n.high_risk_qoe_known)} high-risk customers with a voice score are in its worst quarter.</>}</p>
        {(["maxbox", "mobile"] as const).filter((p) => e[p]).map((p) => (
          <p key={p}>{e[p].reading} 95% interval on the log-odds scale per 10 QoS points: {fmt.two(e[p].ci95[0])} to {fmt.two(e[p].ci95[1])}.</p>
        ))}
        <p>“Churners avoided” = expected churners that would not occur if the site's weakest KPI family reached 90. It comes from an association measured on last year's customers (logit with the T1 prediction as offset, site-clustered errors): not a promise and not proof of cause. Sites with only mobile customers show 0.</p>
        <SourceNote source={data.source} />
      </Method>
    </div>
  );
}

/** QoS breakdown of one site (from /api/site) and the repair simulator */
export function QosBlock({ site, qos }: { site: string; qos: any }) {
  const [open, setOpen] = useState(false);
  if (!qos?.available) return null;
  if (!qos.evaluated)
    return <section className="block"><h3>Network quality (QoS)</h3><p className="muted">No radio KPI for this site in the last four weeks: not evaluated.</p></section>;
  return (
    <section className="block">
      <h3>Network quality (QoS) <span className="tag">KPI</span></h3>
      <p className="big" style={{ color: css(diverge(qos.qos, 85, 15)) }}>{fmt.one(qos.qos)}<span className="unit">/100 · {qos.band}</span></p>
      <Bars max={100} items={qos.families.map((f: any) => ({ key: f.family, label: FAM_SHORT[f.family] ?? f.label, value: f.score, note: fmt.int(f.score), color: css(diverge(f.score, 85, 25)) }))} />
      <p className="small">Weakest: <strong>{qos.weakest_label}</strong> (probable cause: {qos.probable_cause}).</p>
      {!open ? <button className="btn primary" onClick={() => setOpen(true)}>Simulate a repair</button> : <WhatIf site={site} />}
      <Method title="What the families mean">
        <p>Access = call and session set-up; retention = drops and handovers; radio = signal quality; load = congestion and PRB; throughput = speed and latency; availability = major incidents.</p>
        <SourceNote source={qos.source} />
      </Method>
    </section>
  );
}

function WhatIf({ site }: { site: string }) {
  const [family, setFamily] = useState<string | undefined>();
  const [data, setData] = useState<any>(null);
  const [err, setErr] = useState<string>();
  useEffect(() => {
    setErr(undefined);
    api.whatif(site, family).then(setData).catch((e) => setErr(e.message));
  }, [site, family]);
  if (err) return <p className="error">{err}</p>;
  if (!data) return <p className="muted">Simulating…</p>;
  const s = data.scenario;
  const none = s.avoided === 0 && s.avoided_high === 0;
  const alts = [...data.alternatives].sort((a: any, c: any) => c.avoided - a.avoided);
  const altMax = Math.max(0.01, ...alts.map((a: any) => a.avoided_high ?? a.avoided));
  return (
    <div className="whatif2">
      <p className="wi-answer">
        {none
          ? <>Fixing <strong>{s.label.toLowerCase()}</strong> lifts the site to QoS {fmt.one(s.qos_after)}, but no measurable churn effect applies to its customers.</>
          : <>Fixing <strong>{s.label.toLowerCase()}</strong> avoids about <Hl>{fmt.two(s.avoided)}</Hl> expected churners on this site <span className="muted">(range {range(s.avoided_low, s.avoided_high)})</span>.</>}
      </p>
      <BeforeAfter rows={[
        { label: s.label, before: s.before, after: s.after, max: 100, better: "up" },
        { label: "Site QoS", before: s.qos_before, after: s.qos_after, max: 100, better: "up", note: s.band_before !== s.band_after ? `${s.band_before} → ${s.band_after}` : s.band_after },
        { label: "Expected churners", before: s.expected_churners_before, after: s.expected_churners_after, max: Math.max(s.expected_churners_before * 1.15, 0.1), better: "down", fmt: fmt.two },
        { label: `Customers on a site below ${s.line}`, before: s.customers_under_line_before, after: s.customers_under_line_after, max: Math.max(1, s.customers_at_risk), better: "down", fmt: fmt.int },
      ]} />
      <div className="legend-dots"><span><i className="d before" />today</span><span><i className="d after" />after the repair</span></div>
      {alts.length > 1 && (
        <>
          <h4 className="vis-h">Which repair buys the most here? <span className="muted">click one to simulate it</span></h4>
          <div className="alts">
            {alts.map((a: any) => (
              <button key={a.family} className={`alt ${a.family === s.family ? "on" : ""}`} onClick={() => setFamily(a.family)}>
                <span className="alt-l">{a.label}</span>
                <span className="alt-track"><i style={{ width: `${Math.max(0.8, (a.avoided / altMax) * 100)}%` }} /></span>
                <span className="alt-v">{fmt.two(a.avoided)}</span>
              </button>
            ))}
          </div>
        </>
      )}
      <Method>
        <p>{data.note}</p>
        <SourceNote source={data.source} />
      </Method>
    </div>
  );
}
