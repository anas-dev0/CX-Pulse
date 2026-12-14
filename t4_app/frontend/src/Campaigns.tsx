import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { fmt } from "./theme";
import { Answer, ArmBars, DetectScale, Hl, Method, SplitBar } from "./viz";

const num = (s: string) => (s.trim() === "" || !Number.isFinite(Number(s)) ? null : Number(s));
const pp = (v: number) => `${(v * 100).toFixed(1)} percentage points`;

function Result({ m }: { m: any }) {
  const r = m.measurement;
  if (!r) return <p className="muted small">{m.outcomes_wanted ?? "No outcomes measured yet."}</p>;
  return (
    <div className="result2">
      <p className="wi-answer">
        {r.significant
          ? <>The campaign cut churn by <Hl>{pp(r.reduction)}</Hl>: about {fmt.one(r.churners_prevented)} churners prevented{r.save_rate != null ? `, a save rate of ${fmt.pct(r.save_rate, 0)}` : ""}.</>
          : <>No effect distinguishable from chance yet: churn {r.reduction >= 0 ? "fell" : "rose"} by {pp(Math.abs(r.reduction))}, inside the noise.</>}
      </p>
      <ArmBars contacted={r.rate_contacted} holdout={r.rate_holdout} sig={r.significant} />
      <p className="muted small">
        95% interval of the cut: {pp(r.ci95[0])} to {pp(r.ci95[1])}, p = {r.p_value < 0.001 ? "<0.001" : r.p_value.toFixed(3)} · {fmt.int(r.contacted)} contacted, {fmt.int(r.holdout)} held out
        {r.revenue_protected != null ? ` · revenue protected ≈ ${fmt.int(r.revenue_protected)} (BSS units)` : ""} · measured from {r.outcome_file} ({fmt.pct(r.outcome_coverage, 0)} of the list covered) at {r.measured_at_utc} UTC.
      </p>
      {r.warning && <p className="warn small">{r.warning}</p>}
    </div>
  );
}

export default function CampaignsTab({ gov, dataVersion, maxboxValue }: { gov?: string; dataVersion: number; maxboxValue: string }) {
  const [f, setF] = useState({ name: "", n: "1000", holdout: "20", product: "", rank_by: "risk", action: "Retention call" });
  const [pv, setPv] = useState<any>(null);
  const [list, setList] = useState<any>(null);
  const [confirm, setConfirm] = useState(false);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string>();
  const [err, setErr] = useState<string>();
  const set = (k: keyof typeof f) => (e: { target: { value: string } }) => { setF({ ...f, [k]: e.target.value }); setConfirm(false); };
  const valid = (num(f.n) ?? 0) >= 20 && (num(f.holdout) ?? 0) >= 5 && (num(f.holdout) ?? 0) <= 50;

  const reload = useCallback(() => api.campaigns().then(setList).catch((e) => setErr(e.message)), []);
  useEffect(() => { reload(); }, [reload, dataVersion]);
  useEffect(() => {
    if (!valid) { setPv(null); return; }
    const t = setTimeout(() => {
      api.campaignPreview({ n: Number(f.n), holdout_pct: Number(f.holdout), product: f.product || undefined, gov, rank_by: f.rank_by, maxbox_value: num(maxboxValue) })
        .then((p) => { setPv(p); setErr(undefined); }).catch((e) => setErr(e.message));
    }, 250);
    return () => clearTimeout(t);
  }, [f.n, f.holdout, f.product, f.rank_by, gov, maxboxValue, valid]);

  async function create() {
    setBusy(true); setErr(undefined); setMsg(undefined);
    try {
      const m = await api.campaignCreate({ name: f.name, n: Number(f.n), holdout_pct: Number(f.holdout), product: f.product || undefined, gov, rank_by: f.rank_by, action: f.action, maxbox_value: num(maxboxValue) });
      setMsg(`Campaign ${m.id} created. Lists saved on the server: ${m.exports.join(" and ")}.`);
      setConfirm(false); reload();
    } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  }
  async function measure(id: string) {
    setBusy(true); setErr(undefined);
    try { await api.campaignMeasure(id); await reload(); } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  }

  const hard = pv?.min_detectable_save_rate != null && pv.min_detectable_save_rate > 0.5;
  return (
    <div className="dec">
      <ol className="steps" aria-label="How a measured campaign works">
        <li><b>Plan</b><span>pick the customers to call</span></li>
        <li><b>Hold some back</b><span>a random share gets no call</span></li>
        <li><b>Measure</b><span>compare churn between the two groups</span></li>
      </ol>

      <div className="dec-top camp2">
        <section className="camp-form" aria-label="Plan a campaign">
          <div className="form-grid">
            <label className="field wide"><span>Name</span><input value={f.name} onChange={set("name")} placeholder="e.g. Maxbox retention, week 51" maxLength={80} /></label>
            <label className="field"><span>Customers on the list</span><input inputMode="numeric" value={f.n} onChange={set("n")} /></label>
            <label className="field"><span>Held out, % (5–50)</span><input inputMode="decimal" value={f.holdout} onChange={set("holdout")} /></label>
            <label className="field"><span>Product</span>
              <select value={f.product} onChange={set("product")}><option value="">All</option><option value="mobile">Mobile</option><option value="maxbox">Maxbox</option></select></label>
            <label className="field"><span>Rank by</span>
              <select value={f.rank_by} onChange={set("rank_by")}><option value="risk">Churn risk</option><option value="value">Value at risk</option></select></label>
            <label className="field wide"><span>Action</span><input value={f.action} onChange={set("action")} maxLength={120} /></label>
          </div>
          {gov && <p className="muted small">Scope: {gov}</p>}
        </section>

        <div className="dec-visual">
          {pv && valid ? (
            <>
              <Answer>
                <Hl>{fmt.int(pv.contacted)}</Hl> customers get the call and <Hl>{fmt.int(pv.holdout)}</Hl> are held back. To prove the call works, churn among those called must
                fall by at least <Hl>{pv.min_detectable_reduction == null ? "–" : pp(pv.min_detectable_reduction)}</Hl>
                {pv.min_detectable_save_rate != null ? <> (a {fmt.pct(pv.min_detectable_save_rate, 0)} save rate)</> : null}.
              </Answer>
              <SplitBar contacted={pv.contacted} holdout={pv.holdout} />
              <DetectScale base={pv.baseline_churn_rate} mdr={pv.min_detectable_reduction} />
              {hard && <p className="callout">That is a large effect to ask of one call. A longer list or a bigger holdout makes a smaller effect visible.</p>}
              {pv.excluded_in_open_campaigns > 0 && <p className="muted small">{fmt.int(pv.excluded_in_open_campaigns)} customers already in an open campaign are skipped, so no customer is in two experiments.</p>}
            </>
          ) : <p className="muted">Enter a list of at least 20 customers and a holdout between 5% and 50%.</p>}
          <div className="camp-actions">
            {!confirm ? (
              <button className="btn primary" disabled={!valid || busy} onClick={() => setConfirm(true)}>Create campaign…</button>
            ) : (
              <div className="confirm" role="alertdialog" aria-label="Confirm campaign creation">
                <p>This saves the call list and the do-not-contact list on the server (nothing is downloaded to your browser) and fixes who is in which group. It cannot be re-drawn.</p>
                <button className="btn primary" disabled={busy} onClick={create}>Confirm and save lists</button>
                <button className="btn" disabled={busy} onClick={() => setConfirm(false)}>Cancel</button>
              </div>
            )}
            {msg && <p className="ok small">{msg}</p>}
            {err && <p className="error">{err}</p>}
          </div>
        </div>
      </div>

      <h3 className="vis-h">Campaigns</h3>
      {list && list.campaigns.length === 0 && (
        <p className="muted">No campaign yet. After one runs, its outcomes are read from <span className="token">{list.outcomes_pattern}</span> (columns <code>msisdn,churned</code>) and the result appears here.</p>
      )}
      <div className="camp-cards">
        {(list?.campaigns ?? []).map((m: any) => (
          <article key={m.id} className="camp">
            <header><strong>{m.name}</strong><span className={`tag2 ${m.status === "measured" ? "done" : ""}`}>{m.status}</span></header>
            <SplitBar contacted={m.arms.contacted} holdout={m.arms.holdout} />
            <p className="muted small">{m.action} · {m.selection.product ?? "all products"}{m.selection.gov ? `, ${m.selection.gov}` : ""} · ranked by {m.selection.rank_by} · created {m.created_utc} UTC ·
              groups balanced (expected churn {fmt.pct(m.balance.mean_p_contacted, 1)} vs {fmt.pct(m.balance.mean_p_holdout, 1)})</p>
            {m.measurement ? <Result m={m} /> : (
              <>
                <button className="btn" disabled={busy} onClick={() => measure(m.id)}>Measure outcomes</button>
                {list?.outcome_file == null && <p className="muted small">Waiting for outcomes at {list?.outcomes_pattern}: until then no effect is shown.</p>}
              </>
            )}
          </article>
        ))}
      </div>
      <Method>
        <p>Customers are assigned to the call or the holdout by a hash of the campaign id and their token, so the split is fixed and reproducible, and no customer can sit in two open campaigns.</p>
        <p>The minimum detectable cut uses a two-group comparison at 80% power and a 5% significance level, from the expected churn of the list. Nothing is simulated: without an outcome file the status stays “awaiting outcomes”.</p>
      </Method>
    </div>
  );
}
