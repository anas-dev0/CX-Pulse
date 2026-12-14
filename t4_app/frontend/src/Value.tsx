import { useEffect, useState } from "react";
import { api } from "./api";
import type { Selection } from "./MapView";
import { SourceNote } from "./Panels";
import { RAMPS, css, fmt, sample } from "./theme";
import { Answer, Flow, GainChart, Hl, Method } from "./viz";

const num = (s: string) => (s.trim() === "" || !Number.isFinite(Number(s)) ? null : Number(s));

/** budget slider position (0-1000) <-> number of calls, log scale from 10 to the size of the ranked list */
const toCalls = (t: number, max: number) => Math.round(Math.pow(10, 1 + (t / 1000) * (Math.log10(Math.max(max, 100)) - 1)));
const toPos = (n: number, max: number) => Math.round(((Math.log10(Math.max(n, 10)) - 1) / (Math.log10(Math.max(max, 100)) - 1)) * 1000);

export default function ValueTab({ gov, onSelect, dataVersion, maxboxValue, setMaxboxValue }: {
  gov?: string; onSelect: (s: Selection) => void; dataVersion: number; maxboxValue: string; setMaxboxValue: (s: string) => void;
}) {
  const [product, setProduct] = useState("");
  const [budget, setBudget] = useState(1000);
  const [horizon, setHorizon] = useState("6");
  const [saveRate, setSaveRate] = useState("10");
  const [cost, setCost] = useState("");
  const [data, setData] = useState<any>(null);
  const [err, setErr] = useState<string>();

  useEffect(() => {
    const t = setTimeout(() => {
      setErr(undefined);
      api.value({ product, gov, budget, horizon: num(horizon) ?? undefined, save_rate: (num(saveRate) ?? 10) / 100, cost: num(cost), maxbox_value: num(maxboxValue) })
        .then(setData).catch((e) => setErr(e.message));
    }, 250);
    return () => clearTimeout(t);
  }, [product, gov, budget, horizon, saveRate, cost, maxboxValue, dataVersion]);

  const s = data?.summary;
  const max = data?.customers_ranked ?? 10000;
  const ms = data?.measured_save_rate;
  const h = horizon || "6", sr = saveRate || "10";
  const vMax = Math.max(1, ...(data?.rows ?? []).map((r: any) => r.value_at_risk ?? 0));
  const excludedMaxbox = data?.maxbox_value_missing ? data.excluded_no_value?.maxbox ?? 0 : 0;

  return (
    <div className="dec">
      {err && <p className="error">{err}</p>}
      {!data && !err && <p className="muted">Computing…</p>}
      {s && s.calls != null && (
        <>
          <div className="dec-top">
            <div className="dec-story">
              <Answer sub={<>Customers are ranked by <strong>churn risk × monthly revenue</strong>, so the list goes after the revenue most likely to leave, not just the most likely leavers.</>}>
                Calling the top <Hl>{fmt.int(s.calls)}</Hl> customers reaches <Hl>{fmt.int(s.value_at_risk)}</Hl> of revenue at risk over {h} months:{" "}
                <Hl>+{fmt.int(s.extra_value_vs_risk_ranking)}</Hl> more than the same calls ranked on churn risk alone.
              </Answer>
              <Flow steps={[
                { n: fmt.int(s.calls), label: "customers called" },
                { n: fmt.int(s.expected_churners), label: "of them expected to churn" },
                { n: fmt.one(s.churners_saved), label: `kept at a ${sr}% save rate`, assumption: !ms },
                { n: fmt.int(s.revenue_protected), label: s.net != null ? `revenue protected, ${fmt.int(s.net)} after call costs` : `revenue protected over ${h} months` },
              ]} />
              <div className="budget">
                <label htmlFor="budget-range"><span className="budget-n">{fmt.int(budget)}</span> calls the team can make <span className="muted">of {fmt.int(max)} ranked customers</span></label>
                <input id="budget-range" type="range" min={0} max={1000} value={toPos(budget, max)} onChange={(e) => setBudget(Math.min(max, toCalls(Number(e.target.value), max)))} />
              </div>
            </div>
            <div className="dec-visual">
              <div className="vis-head">
                <h3>Revenue at risk reached, by number of calls</h3>
                <div className="seg" role="group" aria-label="Product">
                  {[["", "All"], ["mobile", "Mobile"], ["maxbox", "Maxbox"]].map(([v, l]) => (
                    <button key={v} className={product === v ? "on" : ""} onClick={() => setProduct(v)}>{l}</button>
                  ))}
                </div>
              </div>
              <GainChart n={data.curve.n} a={data.curve.value_at_risk} b={data.curve.value_at_risk_if_ranked_by_risk} at={s.calls}
                aLabel="Ranked by value" bLabel="Ranked by risk only" yLabel="Revenue at risk" xLabel="Customers called" />
              <p className="vis-note">The shaded gap is what ranking on value adds for the same effort.</p>
            </div>
          </div>

          <div className="assump2" aria-label="Assumptions">
            <span className="assump2-t">Assumptions</span>
            <label><span>Months ahead</span><input inputMode="decimal" value={horizon} onChange={(e) => setHorizon(e.target.value)} /></label>
            <label><span>Save rate %</span><input inputMode="decimal" value={saveRate} onChange={(e) => setSaveRate(e.target.value)} /></label>
            <label><span>Cost per call</span><input inputMode="decimal" placeholder="not set" value={cost} onChange={(e) => setCost(e.target.value)} /></label>
            <label><span>Maxbox monthly value</span><input inputMode="decimal" placeholder="not in BSS" value={maxboxValue} onChange={(e) => setMaxboxValue(e.target.value)} /></label>
            {ms && (
              <span className="measured">Measured on “{ms.name}”: {fmt.pct(ms.save_rate, 0)}{ms.significant ? "" : " (not yet distinguishable from zero)"}{" "}
                <button className="link" onClick={() => setSaveRate(String(Math.round(ms.save_rate * 100)))}>Use it</button></span>
            )}
          </div>
          {excludedMaxbox > 0 && (
            <p className="callout">
              <strong>{fmt.int(excludedMaxbox)} Maxbox customers are not in this list</strong>: the BSS has no Maxbox revenue (every monetary field is 0).
              Type Orange's monthly Maxbox value above to include them. Nothing is guessed.
            </p>
          )}

          <div className="table-wrap">
            <table className="dec-table">
              <thead><tr><th>Customer</th><th>Product</th><th>Governorate</th><th className="r">Churn risk</th><th className="r">Monthly revenue</th><th>Value at risk ({h} months)</th><th>Last contact reason</th></tr></thead>
              <tbody>
                {data.rows.map((r: any) => (
                  <tr key={r.msisdn} tabIndex={0} onClick={() => onSelect({ type: "customer", id: r.msisdn, site: r.home_site })}
                    onKeyDown={(e) => e.key === "Enter" && onSelect({ type: "customer", id: r.msisdn, site: r.home_site })}>
                    <td className="token">{r.msisdn}</td><td>{r.product}</td><td>{r.gov ?? "–"}</td>
                    <td className="r"><span className="pill" style={{ background: css(sample(RAMPS.churn, (r.p - 0.01) / 0.4), 0.18) }}>{fmt.pct(r.p, 0)}</span></td>
                    <td className="r">{fmt.two(r.monthly_value)}</td>
                    <td><span className="cellbar"><i style={{ width: `${(r.value_at_risk / vMax) * 100}%` }} /><b>{fmt.one(r.value_at_risk)}</b></span></td>
                    <td>{r.reason ?? "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Method>
            <p>Value at risk = churn probability (T1, calibrated) × monthly revenue × months ahead. Revenue is the BSS <code>revenu_total</code>, the mean of each customer's last 3 months, in the BSS's own unit (the dictionary gives no currency). Customers with no billed revenue have no value here.</p>
            <p>“Kept” = expected churners × save rate. The save rate is an assumption until a campaign with a holdout group measures it (Campaigns tab); once one has, its measured rate can be used with one click.</p>
            <SourceNote source={data.source} />
          </Method>
        </>
      )}
    </div>
  );
}
