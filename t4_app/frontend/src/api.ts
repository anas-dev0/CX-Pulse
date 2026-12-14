export type Site = {
  site_code: string; lat: number; lon: number; gov: string; ville: string; customers: number;
  expected_churners: number; mean_churn_p: number | null; high_risk: number; qoe_evaluated: number;
  mean_qoe: number | null; poor_qoe: number; share_poor_qoe: number | null; contacts_recent: number;
  contacts_technical: number; contacts_commercial: number; contacts_cancellation: number; top_reason: string | null;
  inc_n_30d: number; inc_minutes_30d: number; inc_major_30d: number; inc_open: number; inc_n_90d: number;
  priority: number; cellules_5g: number; cellules_4g: number;
};
export type Gov = Record<string, any> & { gov: string };
export type Version = { label: string; file: string; mtime: number; rows: number; calibrated?: boolean; note?: string; next_contact_file?: string };
export type Meta = {
  versions: Record<string, Version>; built_at: number; demo: boolean;
  events: { t: number; task: string; file: string; label: string }[];
  agent: { status: string; llm: boolean };
  overview: any;
  features: { value: boolean; qos: boolean; effect: boolean };
};
export type Source = { files: string[]; computation: string };

const qs = (p: Record<string, string | number | null | undefined>) =>
  new URLSearchParams(Object.entries(p).filter(([, v]) => v != null && v !== "").map(([k, v]) => [k, String(v)])).toString();

async function send<T>(url: string, body?: unknown): Promise<T> {
  const r = await fetch(url, { method: "POST", headers: { "content-type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? `${r.status} on ${url}`);
  return r.json();
}

async function get<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? `${r.status} on ${url}`);
  return r.json();
}

export const api = {
  meta: () => get<Meta>("/api/meta"),
  sites: async (): Promise<Site[]> => {
    const d = await get<{ columns: string[]; rows: any[][] }>("/api/sites");
    return d.rows.map((r) => Object.fromEntries(d.columns.map((c, i) => [c, r[i]])) as Site);
  },
  govs: () => get<Gov[]>("/api/govs"),
  geo: () => get<any>("/api/govs.geojson"),
  network: (gov: string) => get<any>(`/api/network/${encodeURIComponent(gov)}`),
  site: (code: string) => get<any>(`/api/site/${encodeURIComponent(code)}`),
  gov: (name: string) => get<any>(`/api/gov/${encodeURIComponent(name)}`),
  customer: (id: string) => get<any>(`/api/customer/${encodeURIComponent(id)}`),
  search: (q: string) => get<{ type: string; id: string }[]>(`/api/search?q=${encodeURIComponent(q)}`),
  call: (p: { product?: string; gov?: string; limit?: number }) =>
    get<any>(`/api/actions/call?${new URLSearchParams(Object.entries(p).filter(([, v]) => v != null && v !== "").map(([k, v]) => [k, String(v)]))}`),
  fix: (gov?: string) => get<any>(`/api/actions/fix?limit=30${gov ? `&gov=${encodeURIComponent(gov)}` : ""}`),
  segments: () => get<any>("/api/actions/segments"),
  value: (p: { product?: string; gov?: string; budget?: number; horizon?: number; save_rate?: number; cost?: number | null; maxbox_value?: number | null }) =>
    get<any>(`/api/actions/value?${qs({ ...p, limit: 60 })}`),
  impact: (gov?: string) => get<any>(`/api/impact?${qs({ gov, limit: 40 })}`),
  whatif: (site: string, family?: string) => get<any>(`/api/whatif/${encodeURIComponent(site)}?${qs({ family })}`),
  campaigns: () => get<any>("/api/campaigns"),
  campaignPreview: (p: { n: number; holdout_pct: number; product?: string; gov?: string; rank_by: string; maxbox_value?: number | null }) =>
    get<any>(`/api/campaigns/preview?${qs(p)}`),
  campaignCreate: (b: { name: string; n: number; holdout_pct: number; product?: string; gov?: string; rank_by: string; action: string; maxbox_value?: number | null }) =>
    send<any>("/api/campaigns", b),
  campaignMeasure: (id: string) => send<any>(`/api/campaigns/${encodeURIComponent(id)}/measure`),
  ask: async (messages: { role: string; text: string }[]) => {
    const r = await fetch("/api/agent", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ messages }) });
    if (!r.ok) throw new Error(`Assistant error ${r.status}`);
    return r.json();
  },
};
