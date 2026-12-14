import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, type Gov, type Meta, type Site } from "./api";
import { LENSES, lensById, makeCtx, type LensId } from "./lenses";
import MapView, { type Selection } from "./MapView";
import { Detail, LensPanel } from "./Panels";
import Actions from "./Actions";
import Assistant from "./Assistant";

const TASK_NAMES: Record<string, string> = { t1_churn: "Churn", t2_typology: "Contact reasons", t3_qoe: "Experience" };

function ago(ts: number) {
  const m = Math.round((Date.now() / 1000 - ts) / 60);
  return m < 1 ? "just now" : m < 60 ? `${m} min ago` : m < 1440 ? `${Math.round(m / 60)} h ago` : `${Math.round(m / 1440)} d ago`;
}

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [sites, setSites] = useState<Site[]>([]);
  const [govs, setGovs] = useState<Gov[]>([]);
  const [geo, setGeo] = useState<any>(null);
  const [lensId, setLensId] = useState<LensId>("churn");
  const [selection, setSelection] = useState<Selection>(null);
  const [actionsOpen, setActionsOpen] = useState(false);
  const [askOpen, setAskOpen] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [versionsOpen, setVersionsOpen] = useState(false);
  const [dataVersion, setDataVersion] = useState(0);
  const [error, setError] = useState<string>();
  const built = useRef<number>(0);

  const loadData = useCallback(async () => {
    const [s, g] = await Promise.all([api.sites(), api.govs()]);
    setSites(s); setGovs(g); setDataVersion((v) => v + 1);
  }, []);

  useEffect(() => {
    Promise.all([api.meta(), api.geo(), loadData()])
      .then(([m, gj]) => { setMeta(m); setGeo(gj); built.current = m.built_at; })
      .catch((e) => setError(`The data service is not answering (${e.message}). Start the API on port 8050 and reload.`));
  }, [loadData]);

  // results hot-swap: poll the API, refetch layers when a result file changed
  useEffect(() => {
    const id = setInterval(async () => {
      try {
        const m = await api.meta();
        setMeta(m);
        if (built.current && m.built_at !== built.current) {
          built.current = m.built_at;
          await loadData();
          const last = m.events[m.events.length - 1];
          setToast(last ? `${TASK_NAMES[last.task] ?? last.task} updated from ${last.file}` : "Results updated");
          setTimeout(() => setToast(null), 6000);
        }
      } catch { /* keep the last data on screen */ }
    }, 15000);
    return () => clearInterval(id);
  }, [loadData]);

  // keyboard: 1-4 lenses, Esc clears
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.closest("input, textarea")) return;
      const i = Number(e.key) - 1;
      if (i >= 0 && i < LENSES.length) setLensId(LENSES[i].id);
      if (e.key === "Escape") setSelection(null), setHistory([]);
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);

  const lens = lensById(lensId);
  const ctx = useMemo(() => makeCtx(sites, govs), [sites, govs]);
  const [history, setHistory] = useState<Selection[]>([]);
  const current = useRef<Selection>(null);
  current.current = selection;
  const select = useCallback((s: Selection) => {
    const prev = current.current;
    if (prev && s && !(prev.type === s.type && prev.id === s.id)) setHistory((h) => [...h.slice(-9), prev]);
    if (!s) setHistory([]);
    if (s?.type === "customer" && !s.site) {
      api.customer(s.id).then((c) => setSelection({ ...s, site: c.home_site?.site_code })).catch(() => setSelection(s));
    } else setSelection(s);
  }, []);
  const back = useCallback(() => {
    setHistory((h) => {
      setSelection(h[h.length - 1] ?? null);
      return h.slice(0, -1);
    });
  }, []);
  const gov = selection?.type === "gov" ? selection.id : undefined;
  const padding = { left: 360, right: selection ? 440 : 0, bottom: actionsOpen ? window.innerHeight * 0.42 : 64 };

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand" aria-label="CX Pulse">
          <svg width="22" height="22" viewBox="0 0 32 32" aria-hidden><rect x="4" y="14" width="5" height="14" fill="#8F8F8F" /><rect x="13" y="8" width="5" height="20" fill="#000" /><rect x="22" y="3" width="5" height="25" fill="#FF7900" /></svg>
          <span>CX Pulse</span>
        </div>
        <nav className="lens-switch" aria-label="Map lens">
          {LENSES.map((l, i) => (
            <button key={l.id} className={l.id === lensId ? "on" : ""} aria-pressed={l.id === lensId} onClick={() => setLensId(l.id)} title={`${l.question} (key ${i + 1})`}>
              {l.name}
            </button>
          ))}
        </nav>
        <Search onSelect={select} />
        <button className={`ask-btn ${askOpen ? "on" : ""}`} onClick={() => setAskOpen((o) => !o)} aria-expanded={askOpen}>Ask CX Pulse</button>
        <div className="versions">
          <button className="versions-btn" onClick={() => setVersionsOpen((o) => !o)} aria-expanded={versionsOpen}>
            <span className="dot" aria-hidden />Results live
          </button>
          {versionsOpen && meta && (
            <div className="versions-pop" role="dialog" aria-label="Result files in use">
              <p className="muted small">The app watches these files and reloads a layer when a newer file appears.</p>
              <dl>
                {Object.entries(meta.versions).map(([k, v]) => (
                  <div key={k}><dt>{TASK_NAMES[k] ?? k}</dt><dd><span className="token">{v.file}</span><span className="muted small">{v.rows.toLocaleString("en-US")} rows · changed {ago(v.mtime)}</span></dd></div>
                ))}
              </dl>
              {meta.demo && <p className="warn small">Demo mode: synthetic data.</p>}
            </div>
          )}
        </div>
      </header>

      {error ? <div className="fatal"><p>{error}</p></div> : (
        <>
          <MapView sites={sites} govs={govs} geo={geo} lens={lens} ctx={ctx} selection={selection} onSelect={select}
            dataVersion={dataVersion} padding={padding} />
          <LensPanel lens={lens} meta={meta} govs={govs} onSelect={select} />
          <Detail selection={selection} onSelect={select} onClose={() => select(null)} onBack={history.length ? back : undefined} dataVersion={dataVersion} />
          <Actions open={actionsOpen} setOpen={setActionsOpen} gov={gov} onSelect={select} dataVersion={dataVersion} features={meta?.features} detailOpen={!!selection} />
          <Assistant meta={meta} open={askOpen} setOpen={setAskOpen} onSelect={(s) => { select(s); setAskOpen(false); }} />
        </>
      )}
      {toast && <div className="toast" role="status">{toast}</div>}
    </div>
  );
}

function Search({ onSelect }: { onSelect: (s: Selection) => void }) {
  const [q, setQ] = useState("");
  const [hits, setHits] = useState<{ type: string; id: string }[]>([]);
  const [msg, setMsg] = useState<string>();
  useEffect(() => {
    if (q.trim().length < 2) { setHits([]); setMsg(undefined); return; }
    const t = setTimeout(() => api.search(q).then((h) => { setHits(h); setMsg(h.length ? undefined : "No customer, site or governorate starts with this"); }).catch(() => setHits([])), 180);
    return () => clearTimeout(t);
  }, [q]);
  const go = (h: { type: string; id: string }) => { onSelect({ type: h.type as any, id: h.id }); setQ(""); setHits([]); };
  return (
    <div className="search">
      <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Customer token, site or governorate"
        aria-label="Search a customer token, site code or governorate"
        onKeyDown={(e) => { if (e.key === "Enter" && hits[0]) go(hits[0]); }} />
      {(hits.length > 0 || msg) && (
        <ul className="search-hits" role="listbox">
          {hits.map((h) => (
            <li key={h.type + h.id}><button onClick={() => go(h)}><span className="token">{h.id}</span><span className="muted small">{h.type === "gov" ? "governorate" : h.type}</span></button></li>
          ))}
          {msg && <li className="muted small pad">{msg}</li>}
        </ul>
      )}
    </div>
  );
}
