import { useEffect, useState } from "react";
import { api, type Meta } from "./api";
import CampaignsTab from "./Campaigns";
import { ImpactTab } from "./Impact";
import ValueTab from "./Value";
import type { Selection } from "./MapView";
import { SourceNote } from "./Panels";
import { RAMPS, css, fmt, sample } from "./theme";

type Tab = "call" | "fix" | "segments" | "value" | "impact" | "campaigns";
const BASE_TABS: Tab[] = ["call", "fix", "segments"];

export default function Actions({ open, setOpen, gov, onSelect, dataVersion, features, detailOpen }: {
  detailOpen?: boolean; open: boolean; setOpen: (b: boolean) => void; gov?: string; onSelect: (s: Selection) => void; dataVersion: number; features?: Meta["features"];
}) {
  const [tab, setTab] = useState<Tab>("call");
  const [product, setProduct] = useState("");
  const [state, setState] = useState<{ tab: Tab; payload: any } | null>(null);
  const data = state?.tab === tab ? state.payload : null; // never render one tab with another tab's data
  const [err, setErr] = useState<string>();
  const [maxboxValue, setMaxboxValueState] = useState(() => localStorage.getItem("cxp.maxboxValue") ?? "");
  const setMaxboxValue = (s: string) => { setMaxboxValueState(s); localStorage.setItem("cxp.maxboxValue", s); };

  useEffect(() => {
    if (!open || !BASE_TABS.includes(tab)) return;
    setErr(undefined);
    const t = tab;
    const p = t === "call" ? api.call({ product, gov, limit: 60 }) : t === "fix" ? api.fix(gov) : api.segments();
    p.then((payload) => setState({ tab: t, payload })).catch((e) => setErr(e.message));
  }, [open, tab, product, gov, dataVersion]);

  const tabs: [Tab, string][] = [["call", "Who to call first"], ["fix", "Which sites to fix first"], ["segments", "Which segments to target"],
    ...(features?.value !== false ? [["value", "Value at risk"] as [Tab, string]] : []),
    ...(features?.qos !== false ? [["impact", "Network impact"] as [Tab, string]] : []),
    ["campaigns", "Campaigns"]];
  return (
    <section className={`actions ${open ? "open" : ""} ${open && !BASE_TABS.includes(tab) ? "tall" : ""} ${open && detailOpen ? "beside" : ""}`} aria-label="Actions">
      <div className="actions-bar" role="tablist">
        {tabs.map(([k, label]) => (
          <button key={k} role="tab" aria-selected={open && tab === k} className={open && tab === k ? "on" : ""}
            onClick={() => { if (open && tab === k) setOpen(false); else { setTab(k); setOpen(true); } }}>{label}</button>
        ))}
        {gov && <span className="scope">Scope: {gov}</span>}
        {open && <button className="collapse" onClick={() => setOpen(false)} aria-label="Hide actions">Hide</button>}
      </div>
      {open && (
        <div className="actions-body">
          {err && <p className="error">{err}</p>}
          {!data && !err && BASE_TABS.includes(tab) && <p className="muted">Computing…</p>}
          {tab === "value" && <ValueTab gov={gov} onSelect={onSelect} dataVersion={dataVersion} maxboxValue={maxboxValue} setMaxboxValue={setMaxboxValue} />}
          {tab === "impact" && <ImpactTab gov={gov} onSelect={onSelect} dataVersion={dataVersion} />}
          {tab === "campaigns" && <CampaignsTab gov={gov} dataVersion={dataVersion} maxboxValue={maxboxValue} />}
          {data && tab === "call" && (
            <>
              <div className="toolbar">
                <p><strong>{fmt.int(data.total)}</strong> customers in the risk set{gov ? ` in ${gov}` : ""}. The first 60 below
                  account for <strong>{fmt.one(data.expected_in_list)}</strong> expected churners.</p>
                <div className="seg" role="group" aria-label="Product">
                  {[["", "All"], ["mobile", "Mobile"], ["maxbox", "Maxbox"]].map(([v, l]) => (
                    <button key={v} className={product === v ? "on" : ""} onClick={() => setProduct(v)}>{l}</button>
                  ))}
                </div>
                <a className="btn" href={`/api/actions/call.csv?limit=1000${product ? `&product=${product}` : ""}${gov ? `&gov=${encodeURIComponent(gov)}` : ""}`}>Export 1,000 rows (CSV)</a>
              </div>
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Customer</th><th>Product</th><th>Governorate</th><th className="r">Churn risk</th><th>Last contact reason</th><th className="r">Voice QoE</th><th>Action</th></tr></thead>
                  <tbody>
                    {data.rows.map((r: any) => (
                      <tr key={r.msisdn} onClick={() => onSelect({ type: "customer", id: r.msisdn, site: r.home_site })} tabIndex={0}
                        onKeyDown={(e) => e.key === "Enter" && onSelect({ type: "customer", id: r.msisdn, site: r.home_site })}>
                        <td className="token">{r.msisdn}</td><td>{r.product}</td><td>{r.gov ?? "–"}</td>
                        <td className="r"><span className="pill" style={{ background: css(sample(RAMPS.churn, (r.p - 0.01) / 0.4), 0.18) }}>{fmt.pct(r.p, 0)}</span></td>
                        <td>{r.reason ? `${r.reason} ${r.reason_label ?? ""}` : "–"}</td>
                        <td className="r">{r.qoe == null ? "–" : fmt.one(r.qoe)}</td><td>{r.action}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
          {data && tab === "fix" && (
            <>
              <p className="toolbar-note">{data.formula}. Every column is shown so the ranking can be challenged.</p>
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Site</th><th>Town</th><th className="r">Priority</th><th className="r">Expected churners</th><th className="r">Poor voice QoE</th><th className="r">Incidents 30 d</th><th className="r">Minutes down</th><th>Top contact reason</th></tr></thead>
                  <tbody>
                    {data.rows.map((r: any) => (
                      <tr key={r.site_code} onClick={() => onSelect({ type: "site", id: r.site_code })} tabIndex={0}
                        onKeyDown={(e) => e.key === "Enter" && onSelect({ type: "site", id: r.site_code })}>
                        <td className="token">{r.site_code}</td><td>{r.ville}, {r.gov}</td><td className="r">{fmt.one(r.priority * 100)}</td>
                        <td className="r">{fmt.one(r.expected_churners)}</td><td className="r">{fmt.int(r.poor_qoe)}</td>
                        <td className="r">{fmt.int(r.inc_n_30d)}</td><td className="r">{fmt.int(r.inc_minutes_30d)}</td><td>{r.top_reason ?? "–"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
          {data && tab === "segments" && (
            <div className="segments">
              {(data.segments ?? []).map((s: any) => (
                <article key={s.key} className="segment">
                  <h3>{s.name}</h3>
                  <p className="seg-size"><span className="headline-n">{fmt.int(s.size)}</span> customers</p>
                  {s.mean_p != null ? (
                    <p>Average churn risk <strong>{fmt.pct(s.mean_p)}</strong>, {fmt.one(s.lift_vs_all)}× the base rate: {fmt.one(s.expected_churners)} expected churners.</p>
                  ) : <p className="muted">No churn score for these customers (outside the T1 test set).</p>}
                  <p className="muted small">Most of them in {s.top_gov ?? "–"}.</p>
                  <p className="seg-action">{s.action}</p>
                </article>
              ))}
            </div>
          )}
          {data && <SourceNote source={data.source} />}
        </div>
      )}
    </section>
  );
}
