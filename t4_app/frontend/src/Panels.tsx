import { Suspense, lazy, useEffect, useState } from "react";
import { api, type Gov, type Meta, type Source } from "./api";
import type { Lens } from "./lenses";
import { QosBlock } from "./Impact";
import type { Selection } from "./MapView";
import { FAMILY_COLORS, RAMPS, css, diverge, fmt, sample } from "./theme";

const Tower3D = lazy(() => import("./Tower3D"));

const familyOf = (code?: string | null) =>
  code?.startsWith("RET") ? "Technical" : code?.startsWith("REC") ? "Commercial" : code?.startsWith("RES") ? "Cancellation" : "Other request";

export function SourceNote({ source }: { source?: Source }) {
  if (!source) return null;
  const how = source.computation ? source.computation.charAt(0).toUpperCase() + source.computation.slice(1) : "";
  return <p className="source">Computed from {source.files.join(", ")}. {how}.</p>;
}

export function Bars({ items, max, color }: { items: { label: string; value: number; note?: string; key?: string; color?: string }[]; max?: number; color?: string }) {
  const m = max ?? Math.max(...items.map((i) => i.value), 1);
  return (
    <ul className="bars">
      {items.map((i) => (
        <li key={i.key ?? i.label}>
          <span className="bars-label">{i.label}</span>
          <span className="bars-track"><span className="bars-fill" style={{ width: `${Math.max(2, (i.value / m) * 100)}%`, background: i.color ?? color ?? "var(--accent)" }} /></span>
          <span className="bars-value">{i.note ?? fmt.int(i.value)}</span>
        </li>
      ))}
    </ul>
  );
}

function Legend({ lens }: { lens: Lens }) {
  const l = lens.legend;
  if (l.kind === "categories")
    return (
      <ul className="legend-cats">
        {l.items.map((i) => <li key={i.label}><span className="swatch" style={{ background: i.color }} />{i.label}</li>)}
      </ul>
    );
  return (
    <div className="legend-ramp">
      <div className="ramp" style={{ background: `linear-gradient(90deg, ${l.stops.join(",")})` }} />
      <div className="ramp-labels"><span>{l.low}</span>{l.kind === "diverging" && <span>{l.mid}</span>}<span>{l.high}</span></div>
    </div>
  );
}

// ------------------------------------------------------------------------------------------ left: the lens story
export function LensPanel({ lens, meta, govs, onSelect }: { lens: Lens; meta: Meta | null; govs: Gov[]; onSelect: (s: Selection) => void }) {
  const o = meta?.overview;
  const v = lens.task !== "base" ? meta?.versions[lens.task] : undefined;
  let head: { value: string; text: string }[] = [];
  if (o) {
    if (lens.id === "churn") head = [
      { value: fmt.int(o.churn.expected_churners), text: `customers expected to churn in October, out of ${fmt.int(o.churn.risk_set)} still active` },
      { value: fmt.pct(o.churn.mean_p_mobile), text: `average risk on mobile lines, against ${fmt.pct(o.churn.mean_p_maxbox)} on Maxbox` },
    ];
    if (lens.id === "contact") head = [
      { value: fmt.int(o.contacts.recent), text: "contacts since September" },
      { value: fmt.pct(o.contacts.technical / Math.max(1, o.contacts.technical + o.contacts.commercial + o.contacts.cancellation), 0), text: "of them are technical complaints" },
    ];
    if (lens.id === "experience") head = [
      { value: fmt.int(o.qoe.poor), text: `customers in the worst quarter for voice, out of ${fmt.int(o.qoe.evaluated)} scored` },
    ];
    if (lens.id === "network") head = [{ value: fmt.int(o.incidents_30d), text: "site incidents in the last 30 days of data" }];
  }
  const ranked = [...govs].sort((a, b) => lens.govValue(b) - lens.govValue(a)).slice(0, 8);
  const max = Math.max(...ranked.map(lens.govValue), 1);
  return (
    <aside className="panel lens-panel" aria-label={`${lens.name} summary`}>
      <h1 className="lens-q">{lens.question}</h1>
      {head.map((h) => (
        <p className="headline" key={h.text}><span className="headline-n">{h.value}</span> {h.text}</p>
      ))}
      <div className="encoding">
        <p><strong>Height</strong> {lens.height.charAt(0).toLowerCase() + lens.height.slice(1)}</p>
        <p><strong>Colour</strong> {lens.color.charAt(0).toLowerCase() + lens.color.slice(1)}</p>
        <Legend lens={lens} />
      </div>
      <h2>Governorates</h2>
      <ul className="gov-rank">
        {ranked.map((g) => (
          <li key={g.gov}>
            <button onClick={() => onSelect({ type: "gov", id: g.gov })}>
              <span className="gr-name">{g.gov}</span>
              <span className="gr-bar"><span style={{ width: `${(lens.govValue(g) / max) * 100}%` }} /></span>
              <span className="gr-val">{lens.govLabel(g).split(" ")[0]}</span>
            </button>
          </li>
        ))}
      </ul>
      {v && <p className="source">Layer from {v.file}{lens.id === "churn" && v.calibrated ? ", ranks calibrated to probabilities on out-of-fold predictions" : ""}.</p>}
      {lens.id === "network" && <p className="source">Layer from the incident log joined to the site inventory.</p>}
    </aside>
  );
}

// ------------------------------------------------------------------------------------------ right: details
function useLoad<T>(fn: () => Promise<T>, deps: any[]) {
  const [state, set] = useState<{ data?: T; error?: string; loading: boolean }>({ loading: true });
  useEffect(() => {
    let live = true;
    set({ loading: true });
    fn().then((d) => live && set({ data: d, loading: false })).catch((e) => live && set({ error: e.message, loading: false }));
    return () => { live = false; };
  }, deps);
  return state;
}

function Stat({ n, label, tone }: { n: string; label: string; tone?: string }) {
  return <div className="stat"><span className="stat-n" style={tone ? { color: tone } : undefined}>{n}</span><span className="stat-l">{label}</span></div>;
}

export function Detail({ selection, onSelect, onClose, onBack, dataVersion }: { selection: Selection; onSelect: (s: Selection) => void; onClose: () => void; onBack?: () => void; dataVersion: number }) {
  if (!selection) return null;
  return (
    <aside className="panel detail" aria-live="polite" key={selection.type + selection.id}>
      <div className="detail-nav">
        {onBack && <button className="back" onClick={onBack}>Back</button>}
        <button className="close" onClick={onClose} aria-label="Close details">Close</button>
      </div>
      {selection.type === "gov" && <GovDetail name={selection.id} onSelect={onSelect} v={dataVersion} />}
      {selection.type === "site" && <SiteDetail code={selection.id} onSelect={onSelect} v={dataVersion} />}
      {selection.type === "customer" && <CustomerCard id={selection.id} onSelect={onSelect} v={dataVersion} />}
    </aside>
  );
}

function GovDetail({ name, onSelect, v }: { name: string; onSelect: (s: Selection) => void; v: number }) {
  const { data, error, loading } = useLoad(() => api.gov(name), [name, v]);
  if (loading) return <p className="muted">Loading {name}…</p>;
  if (error || !data) return <p className="error">{error}</p>;
  const g = data.gov;
  return (
    <>
      <p className="kicker">Governorate</p>
      <h2 className="title">{g.gov}</h2>
      <div className="stats">
        <Stat n={fmt.int(g.customers)} label="customers" />
        <Stat n={fmt.one(g.expected_churners)} label="expected churners" />
        <Stat n={fmt.int(g.poor_qoe)} label="poor voice QoE" />
        <Stat n={fmt.int(g.inc_n_30d)} label="incidents, 30 days" />
      </div>
      <h3>Sites to fix first</h3>
      <ol className="list">
        {data.top_sites.map((s: any) => (
          <li key={s.site_code}>
            <button onClick={() => onSelect({ type: "site", id: s.site_code })}>
              <span className="li-main">{s.site_code} <span className="muted">{s.ville}</span></span>
              <span className="li-sub">{fmt.one(s.expected_churners)} exp. churners · {fmt.int(s.poor_qoe)} poor QoE · {fmt.int(s.inc_n_30d)} incidents</span>
            </button>
          </li>
        ))}
      </ol>
      <h3>Why customers call</h3>
      <Bars items={data.reason_mix.map((r: any) => ({ key: r.code, label: r.label ?? r.code, value: r.n, color: FAMILY_COLORS[familyOf(r.code)] }))} />
      <SourceNote source={data.source} />
    </>
  );
}

function SiteDetail({ code, onSelect, v }: { code: string; onSelect: (s: Selection) => void; v: number }) {
  const { data, error, loading } = useLoad(() => api.site(code), [code, v]);
  if (loading) return <p className="muted">Loading {code}…</p>;
  if (error || !data) return <p className="error">{error}</p>;
  const s = data.site;
  const sectors = new Set(data.cells.filter((c: any) => c.azimut != null).map((c: any) => Math.round(c.azimut / 5) * 5)).size;
  return (
    <>
      <p className="kicker">Site · {s.ville}, {s.gov}</p>
      <h2 className="title">{s.site_code}</h2>
      <Suspense fallback={<div className="tower" style={{ height: 250 }} />}>
        <Tower3D cells={data.cells} qoe={s.mean_qoe} incidents={s.inc_n_30d ?? 0} height={250} />
      </Suspense>
      <p className="caption">
        {sectors} sector{sectors === 1 ? "" : "s"} from {data.cells.length} cells. Beams are tinted by the site's voice QoE
        {s.inc_n_30d > 0 ? "; ember rings mean incidents in the last 30 days." : "."} Drag to turn the mast.
      </p>
      <div className="stats">
        <Stat n={fmt.int(s.customers)} label="customers at home here" />
        <Stat n={fmt.one(s.expected_churners)} label="expected churners" />
        <Stat n={s.mean_qoe == null ? "–" : fmt.one(s.mean_qoe)} label="mean voice QoE" tone={s.mean_qoe == null ? undefined : css(diverge(s.mean_qoe, 50, 8))} />
        <Stat n={fmt.int(s.inc_n_30d)} label={`incidents, 30 days${s.inc_open ? ` (${s.inc_open} open)` : ""}`} />
      </div>
      <QosBlock site={code} qos={data.qos} />
      {data.top_risk_customers.length > 0 && (
        <>
          <h3>Customers to call on this site</h3>
          <ol className="list">
            {data.top_risk_customers.slice(0, 6).map((c: any) => (
              <li key={c.msisdn}>
                <button onClick={() => onSelect({ type: "customer", id: c.msisdn, site: code })}>
                  <span className="li-main">{c.msisdn}</span>
                  <span className="li-sub">{fmt.pct(c.p, 0)} churn risk · {c.product}{c.reason ? ` · last contact ${c.reason}` : ""}</span>
                </button>
              </li>
            ))}
          </ol>
        </>
      )}
      {data.reason_mix.length > 0 && (
        <>
          <h3>Why customers here call</h3>
          <Bars items={data.reason_mix.map((r: any) => ({ key: r.code, label: r.label ?? r.code, value: r.n, color: FAMILY_COLORS[familyOf(r.code)] }))} />
        </>
      )}
      <SourceNote source={data.source} />
    </>
  );
}

export function CustomerCard({ id, onSelect, v }: { id: string; onSelect: (s: Selection) => void; v: number }) {
  const { data, error, loading } = useLoad(() => api.customer(id), [id, v]);
  if (loading) return <p className="muted">Loading {id}…</p>;
  if (error || !data) return <p className="error">{error}</p>;
  const { profile: p, churn: ch, qoe: q, next_contact: nx, action: a } = data;
  const riskTone = ch.p != null ? css(sample(RAMPS.churn, (ch.p - 0.01) / 0.3)) : undefined;
  return (
    <>
      <p className="kicker">Customer · {p.product === "maxbox" ? "Maxbox 5G" : "Mobile"}{p.offer ? ` · ${p.offer}` : ""}</p>
      <h2 className="title token">{data.msisdn}</h2>
      <p className="muted">
        {p.gov ?? "Unknown governorate"}
        {data.home_site && <> · home site <button className="link" onClick={() => onSelect({ type: "site", id: data.home_site.site_code })}>{data.home_site.site_code}</button></>}
        {p.tenure_months != null && <> · {fmt.int(p.tenure_months)} months with Orange</>}
      </p>

      <section className="block">
        <h3>Churn risk <span className="tag">T1</span></h3>
        {ch.p != null ? (
          <>
            <p className="big" style={{ color: riskTone }}>{fmt.pct(ch.p, 0)}</p>
            <p>chance of churning in October. Riskier than {fmt.pct(ch.percentile, 0)} of active customers.</p>
          </>
        ) : <p>{ch.status === "already inactive" ? "Already inactive at the last BSS month: a win-back case, not a risk score." : "Not part of the T1 scoring set."}</p>}
      </section>

      <section className="block">
        <h3>Likely reason for the next contact <span className="tag">T2</span></h3>
        {nx.reasons.length ? (
          <ul className="reasons">
            {nx.reasons.map((r: any) => (
              <li key={r.code}><span className="swatch" style={{ background: FAMILY_COLORS[familyOf(r.code)] }} />
                <span>{r.label ?? r.code} <span className="muted">{r.code}</span></span>
                {r.p != null && <span className="num">{fmt.pct(r.p, 0)}</span>}
              </li>
            ))}
          </ul>
        ) : null}
        {nx.distinctive && nx.distinctive.lift >= 1.3 && (
          <p className="stands-out">
            Stands out for this customer: <strong>{nx.distinctive.label ?? nx.distinctive.code}</strong> ({nx.distinctive.code}),{" "}
            {fmt.one(nx.distinctive.lift)}× the usual rate for {p.product === "maxbox" ? "Maxbox" : "mobile"} customers.
          </p>
        )}
        <p className="muted small">Based on {nx.basis}.</p>
      </section>

      <section className="block">
        <h3>Voice experience <span className="tag">T3</span></h3>
        {q.evaluated ? (
          <>
            <p className="big" style={{ color: css(diverge(q.linear, 50, 8)) }}>{fmt.one(q.linear)}<span className="unit">/100</span></p>
            <Bars max={100} items={data.qoe_drivers.map((d: any) => ({ key: d.key, label: d.name, value: d.score, note: fmt.int(d.score), color: css(diverge(d.score, 50, 30)) }))} />
            <p className="small">What drags it down: <strong>{q.main_driver}</strong>. Evidence: {fmt.int(q.calls)} calls, confidence {fmt.pct(q.confidence, 0)}.</p>
          </>
        ) : <p className="muted">No voice calls in SmartCare for this customer (Maxbox or no calls), so no score.</p>}
      </section>

      <section className="block action">
        <h3>{a.title}</h3>
        <p>{a.do}</p>
        <p className="muted small">Why: {a.why}.</p>
      </section>

      {data.contacts.history.length > 0 && (
        <>
          <h3>Contact history</h3>
          <ol className="history">
            {data.contacts.history.map((h: any, i: number) => (
              <li key={i}><span className="num">{h.date}</span><span>{h.code ? `${h.code} ${h.label ?? ""}` : "No typology"}</span><span className="muted small">{h.source ?? ""}</span></li>
            ))}
          </ol>
        </>
      )}
      <SourceNote source={data.source} />
    </>
  );
}
