"""CX Pulse API + static frontend.  Run:  uvicorn app:app --host 0.0.0.0 --port 8050  (from backend/)"""
import io
import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import campaigns
import impact
import queries as Q
from agent import Agent
from store import DEMO, ROOT, Store

store = Store()
store.watch(every=int(os.environ.get("CXP_WATCH_SECONDS", "15")))
agent = Agent(store)
app = FastAPI(title="CX Pulse")
app.add_middleware(GZipMiddleware, minimum_size=1000)

SITE_FIELDS = ["site_code", "lat", "lon", "gov", "ville", "customers", "expected_churners", "mean_churn_p",
               "high_risk", "qoe_evaluated", "mean_qoe", "poor_qoe", "share_poor_qoe", "contacts_recent",
               "contacts_technical", "contacts_commercial", "contacts_cancellation", "top_reason", "inc_n_30d",
               "inc_minutes_30d", "inc_major_30d", "inc_open", "inc_n_90d", "priority", "cellules_5g", "cellules_4g"]


@app.get("/api/meta")
def meta():
    snap = store.get()
    return {"versions": {k: {kk: vv for kk, vv in v.items() if kk != "path"} for k, v in snap.versions.items()},
            "built_at": snap.built_at, "events": store.events[-10:], "demo": DEMO, "agent": agent.info(),
            "overview": Q.overview(snap),
            "features": {"value": "rev_3m" in snap.cust, "qos": store.qos is not None, "effect": store.assoc is not None}}


@app.get("/api/sites")
def sites():
    s = store.get().sites
    s = s[s.customers > 0][[c for c in SITE_FIELDS if c in s]]
    return JSONResponse({"columns": list(s.columns),
                         "rows": [[Q._clean(v) for v in r] for r in s.itertuples(index=False)]})


@app.get("/api/govs")
def govs():
    return [Q.rec(r) for r in store.get().govs.to_dict("records")]


@app.get("/api/govs.geojson")
def govs_geo():
    return FileResponse(store.geojson_path, media_type="application/geo+json")


@app.get("/api/network/{gov}")
def network(gov: str):
    """Every BTS of a governorate with its sectors and indicative reach, joined to live site metrics."""
    rows = store.network.get(gov)
    if rows is None:
        raise HTTPException(404, "Unknown governorate")
    s = store.get().sites.set_index("site_code")
    out = []
    for r in rows:
        m = s.loc[r["site_code"]] if r["site_code"] in s.index else None
        out.append({**r, "customers": int(m.customers) if m is not None else 0,
                    "inc_n_30d": int(m.inc_n_30d) if m is not None and "inc_n_30d" in m else 0,
                    "inc_open": int(m.inc_open) if m is not None and "inc_open" in m else 0,
                    "mean_qoe": Q._clean(m.mean_qoe) if m is not None else None})
    return {"gov": gov, "sites": out,
            "note": "Reach is indicative: a typical macro-cell range for the band, capped by the distance to the nearest site."}


@app.get("/api/site/{code}")
def site(code: str):
    snap = store.get()
    r = Q.site_detail(snap, code, store.cells)
    if r is None:
        raise HTTPException(404, "Unknown site code")
    r["qos"] = impact.site_qos(snap, store, code)
    return r


@app.get("/api/gov/{name}")
def gov(name: str):
    r = Q.gov_detail(store.get(), name)
    if r is None:
        raise HTTPException(404, "Unknown governorate")
    return r


@app.get("/api/customer/{msisdn}")
def customer(msisdn: str):
    r = Q.customer(store.get(), msisdn.strip())
    if r is None:
        raise HTTPException(404, "No customer with this token")
    return r


@app.get("/api/search")
def search(q: str = Query(min_length=2)):
    snap = store.get()
    qu = q.strip().upper()
    out = []
    if qu.startswith("MSI"):
        idx = snap.cust.index
        hits = idx[idx.str.startswith(qu)][:8]
        out += [{"type": "customer", "id": h} for h in hits]
    if qu.startswith("Z"):
        hits = snap.sites[snap.sites.site_code.str.startswith(qu)].site_code.head(8)
        out += [{"type": "site", "id": h} for h in hits]
    out += [{"type": "gov", "id": g} for g in snap.govs.gov if g.upper().startswith(qu)][:5]
    return out


@app.get("/api/actions/call")
def call(product: str | None = None, gov: str | None = None, limit: int = 50, offset: int = 0):
    return Q.call_list(store.get(), product, gov, min(limit, 500), offset)


@app.get("/api/actions/call.csv")
def call_csv(product: str | None = None, gov: str | None = None, limit: int = 1000):
    r = Q.call_list(store.get(), product, gov, min(limit, 5000))
    import pandas as pd
    buf = io.StringIO()
    pd.DataFrame(r["rows"]).to_csv(buf, index=False)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=call_first.csv"})


@app.get("/api/actions/fix")
def fix(gov: str | None = None, limit: int = 25):
    return Q.fix_list(store.get(), gov, min(limit, 200))


@app.get("/api/actions/segments")
def segs():
    return Q.segments(store.get())


@app.get("/api/actions/value")
def value(product: str | None = Query(None, pattern="^(mobile|maxbox)$"), gov: str | None = None,
          budget: int = Query(1000, ge=0, le=200000), limit: int = Query(60, ge=1, le=500),
          horizon: float | None = Query(None, gt=0, le=60), save_rate: float | None = Query(None, ge=0, le=1),
          cost: float | None = Query(None, ge=0), maxbox_value: float | None = Query(None, ge=0)):
    r = impact.value_list(store.get(), store, product, gov, budget, limit, horizon_months=horizon, save_rate=save_rate,
                          contact_cost=cost, maxbox_monthly_value=maxbox_value)
    r["measured_save_rate"] = campaigns.measured_save_rate()
    return r


@app.get("/api/impact")
def net_impact(gov: str | None = None, limit: int = Query(30, ge=1, le=200), degraded_below: float | None = Query(None, ge=0, le=100)):
    return impact.network_impact(store.get(), store, gov, limit, degraded_below=degraded_below)


@app.get("/api/whatif/{site}")
def net_whatif(site: str, family: str | None = None, target: float | None = Query(None, ge=0, le=100),
               degraded_below: float | None = Query(None, ge=0, le=100)):
    r = impact.whatif(store.get(), store, site, family, target, degraded_below=degraded_below)
    if "error" in r:
        raise HTTPException(404, r["error"])
    return r


class CampaignBody(BaseModel):
    name: str = Field("", max_length=80)
    n: int = Field(1000, ge=20, le=50000)
    holdout_pct: float = Field(20, ge=5, le=50)
    product: str | None = Field(None, pattern="^(mobile|maxbox)$")
    gov: str | None = None
    rank_by: str = Field("risk", pattern="^(risk|value)$")
    action: str = Field("Retention call", max_length=120)
    maxbox_value: float | None = Field(None, ge=0)


@app.get("/api/campaigns/preview")
def campaign_preview(n: int = Query(1000, ge=20, le=50000), holdout_pct: float = Query(20, ge=5, le=50),
                     product: str | None = Query(None, pattern="^(mobile|maxbox)$"), gov: str | None = None,
                     rank_by: str = Query("risk", pattern="^(risk|value)$"), maxbox_value: float | None = Query(None, ge=0)):
    return campaigns.preview(store.get(), store, n, holdout_pct, product, gov, rank_by, maxbox_monthly_value=maxbox_value)


@app.get("/api/campaigns")
def campaign_list():
    path, pat = campaigns.outcome_file()
    return {"campaigns": campaigns.list_all(), "outcome_file": path and Path(path).name, "outcomes_pattern": pat,
            "measured_save_rate": campaigns.measured_save_rate()}


@app.post("/api/campaigns")
def campaign_create(b: CampaignBody):
    try:
        return campaigns.create(store.get(), store, b.name, b.n, b.holdout_pct, b.product, b.gov, b.rank_by, b.action,
                                maxbox_monthly_value=b.maxbox_value)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/campaigns/{cid}")
def campaign_get(cid: str):
    m = campaigns.get(cid)
    if m is None:
        raise HTTPException(404, "Unknown campaign")
    return m


@app.post("/api/campaigns/{cid}/measure")
def campaign_measure(cid: str):
    m = campaigns.measure(cid)
    if m is None:
        raise HTTPException(404, "Unknown campaign")
    return m


@app.get("/api/mix")
def mix(gov: str | None = None, site: str | None = None):
    return Q.typology_mix(store.get(), gov, site)


class AskBody(BaseModel):
    messages: list[dict]


@app.post("/api/agent")
def ask(body: AskBody):
    t = time.time()
    out = agent.ask(body.messages)
    out["ms"] = int((time.time() - t) * 1000)
    return out


@app.post("/api/reload")
def reload():
    changed = store.refresh(force=True)
    return {"reloaded": changed, "versions": meta()["versions"]}


DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = DIST / path
        if path and f.is_file():
            return FileResponse(f)
        # never cache the page shell, so a reload always picks up the latest build (assets are content-hashed)
        return FileResponse(DIST / "index.html", headers={"Cache-Control": "no-cache, must-revalidate"})
