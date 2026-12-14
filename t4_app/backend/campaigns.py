"""Action tracker with a holdout group: plan a retention campaign, keep a random slice of the list uncontacted, and
measure the real uplift once outcomes exist. Nothing here is simulated: until an outcome file exists the status is
"awaiting outcomes" and no uplift is shown.

Files (EC2 disk only, never in git): data/campaigns/<id>.json + <id>_assign.parquet, exports/<id>_treated.csv and
<id>_holdout.csv. Outcomes: a CSV `msisdn,churned` (1 = left) placed where config/value.yaml `outcomes` points
(a glob; the newest file wins)."""
import glob
import hashlib
import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

import impact
from store import DEMO, ROOT

_D = "demo_" if DEMO else ""   # synthetic demo campaigns never mix with real ones
DIR = ROOT / "data" / f"{_D}campaigns"
EXPORTS = ROOT / f"{_D}exports"
OUTCOMES_DEFAULT = str(ROOT / "data" / f"{_D}outcomes" / "outcomes_*.csv")
LOCK = threading.Lock()
Z95, Z80 = 1.959964, 0.841621


def _norm_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def mde(p0, n_t, n_h, alpha_z=Z95, power_z=Z80):
    """smallest absolute churn reduction (in probability) detectable at 80% power, 5% two-sided"""
    if n_t < 1 or n_h < 1:
        return None
    return (alpha_z + power_z) * math.sqrt(p0 * (1 - p0) * (1 / n_t + 1 / n_h))


def uplift(x_t, n_t, x_h, n_h):
    """Churn reduction of the contacted group vs the holdout, with a 95% interval and a two-sided p-value."""
    r_t, r_h = x_t / n_t, x_h / n_h
    d = r_h - r_t
    se = math.sqrt(r_t * (1 - r_t) / n_t + r_h * (1 - r_h) / n_h)
    pool = (x_t + x_h) / (n_t + n_h)
    se0 = math.sqrt(pool * (1 - pool) * (1 / n_t + 1 / n_h))
    p = 1.0 if se0 == 0 else math.erfc(abs(d / se0) / math.sqrt(2))
    out = {"rate_contacted": r_t, "rate_holdout": r_h, "reduction": d, "ci95": [d - Z95 * se, d + Z95 * se], "p_value": p,
           "churners_prevented": d * n_t, "churners_prevented_ci95": [(d - Z95 * se) * n_t, (d + Z95 * se) * n_t]}
    if r_h > 0:
        out["save_rate"] = d / r_h
        out["save_rate_ci95"] = [(d - Z95 * se) / r_h, (d + Z95 * se) / r_h]   # ignores the noise in r_h: indicative
    if x_t + x_h < 10:
        out["warning"] = "Fewer than 10 churners in total: the interval is unreliable, wait for more outcomes."
    return out


def _hash_u(cid, msisdn):
    return int(hashlib.sha256(f"{cid}:{msisdn}".encode()).hexdigest()[:12], 16)


def _used_in_open(exclude_id=None):
    used = set()
    for f in DIR.glob("*.json"):
        m = json.load(open(f))
        if m["id"] != exclude_id and m.get("status") != "measured":
            used |= set(pd.read_parquet(DIR / f"{m['id']}_assign.parquet").msisdn)
    return used


def select(snap, store, n, product=None, gov=None, rank_by="risk", **over):
    """The customers a campaign would target (not yet assigned): ranked by churn probability or by value at risk."""
    pr = impact.params(**over)
    c = snap.cust[snap.cust.churn_p.notna()]
    if product:
        c = c[c["product"] == product]
    if gov:
        c = c[c.gov == gov]
    mv = c.rev_3m if "rev_3m" in c else pd.Series(np.nan, index=c.index)
    if pr["maxbox_monthly_value"] is not None:
        mv = mv.where(c["product"] != "maxbox", float(pr["maxbox_monthly_value"]))
    c = c.assign(monthly_value=mv)
    if rank_by == "value":
        c = c[c.monthly_value.notna()]
        key = c.churn_p * c.monthly_value
    else:
        key = c.churn_p
    DIR.mkdir(parents=True, exist_ok=True)
    taken = _used_in_open()
    c = c[~c.index.isin(taken)]
    key = key.reindex(c.index)
    return c.loc[key.sort_values(ascending=False, kind="stable").index[:n]], len(taken)


def preview(snap, store, n=1000, holdout_pct=10.0, product=None, gov=None, rank_by="risk", **over):
    c, taken = select(snap, store, int(n), product, gov, rank_by, **over)
    h = int(round(len(c) * holdout_pct / 100))
    p0 = float(c.churn_p.mean()) if len(c) else 0.0
    m = mde(p0, len(c) - h, h)
    rel = None if (m is None or p0 == 0) else m / p0
    return {"customers": int(len(c)), "holdout": h, "contacted": int(len(c) - h), "baseline_churn_rate": p0,
            "expected_churners": float(c.churn_p.sum()), "min_detectable_reduction": m,
            "min_detectable_save_rate": rel, "excluded_in_open_campaigns": taken,
            "note": ("With this split, a campaign must cut churn by at least this much to be told apart from chance "
                     "(80% power, 5% level). A 10% holdout is usually too small for a rare event: try 20-30% or a bigger list.")}


def create(snap, store, name, n, holdout_pct, product=None, gov=None, rank_by="risk", action="Retention call", **over):
    if not (0 < holdout_pct < 100):
        raise ValueError("holdout_pct must be between 0 and 100")
    if int(n) < 20:
        raise ValueError("a campaign needs at least 20 customers")
    c, _ = select(snap, store, int(n), product, gov, rank_by, **over)
    if len(c) < 20:
        raise ValueError("fewer than 20 eligible customers (others are in open campaigns)")
    cid = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    order = sorted(c.index, key=lambda m: _hash_u(cid, m))
    h = max(1, int(round(len(c) * holdout_pct / 100)))
    hold = set(order[:h])
    a = pd.DataFrame({"msisdn": c.index, "arm": ["holdout" if m in hold else "contacted" for m in c.index],
                      "churn_p": c.churn_p.values, "monthly_value": c.monthly_value.values, "product": c["product"].values,
                      "gov": c.gov.values})
    t, hd = a[a.arm == "contacted"], a[a.arm == "holdout"]
    pooled = float(a.churn_p.std(ddof=1)) or 1.0
    meta = {"id": cid, "name": name or f"Campaign {cid}", "created_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "status": "awaiting outcomes", "action": action,
            "selection": {"n": int(len(c)), "product": product, "gov": gov, "rank_by": rank_by, "holdout_pct": holdout_pct},
            "assignment": "sorted by sha256(campaign id + token); the first round(N x holdout%) are the holdout, fixed at creation",
            "arms": {"contacted": int(len(t)), "holdout": int(len(hd))},
            "balance": {"mean_p_contacted": float(t.churn_p.mean()), "mean_p_holdout": float(hd.churn_p.mean()),
                        "standardised_difference": float((t.churn_p.mean() - hd.churn_p.mean()) / pooled)},
            "expected_churners": {"contacted": float(t.churn_p.sum()), "holdout": float(hd.churn_p.sum())},
            "min_detectable_reduction": mde(float(a.churn_p.mean()), len(t), len(hd)),
            "assumptions": impact.params(**over),
            "source": {"files": [snap.versions["t1_churn"]["file"]], "computation": "top of the ranked list, minus customers in open campaigns"}}
    with LOCK:
        DIR.mkdir(parents=True, exist_ok=True)
        EXPORTS.mkdir(parents=True, exist_ok=True)
        a.to_parquet(DIR / f"{cid}_assign.parquet")
        t[["msisdn", "product", "gov", "churn_p"]].to_csv(EXPORTS / f"{cid}_contacted.csv", index=False)
        hd[["msisdn"]].to_csv(EXPORTS / f"{cid}_holdout_do_not_contact.csv", index=False)
        _save(meta)
    meta["exports"] = [str(EXPORTS / f"{cid}_contacted.csv"), str(EXPORTS / f"{cid}_holdout_do_not_contact.csv")]
    return meta


def _save(meta):
    tmp = DIR / f".{meta['id']}.tmp"
    json.dump(meta, open(tmp, "w"), indent=1)
    os.replace(tmp, DIR / f"{meta['id']}.json")


def get(cid):
    f = DIR / f"{Path(cid).name}.json"
    return json.load(open(f)) if f.exists() else None


def list_all():
    if not DIR.exists():
        return []
    out = [json.load(open(f)) for f in sorted(DIR.glob("*.json"))]
    return sorted(out, key=lambda m: m["created_utc"], reverse=True)


def outcome_file():
    pat = impact.params().get("outcomes") or OUTCOMES_DEFAULT
    pat = pat if os.path.isabs(pat) else str(ROOT / pat)
    files = [f for f in glob.glob(pat) if os.path.isfile(f)]
    return (max(files, key=os.path.getmtime) if files else None), pat


def measure(cid):
    meta = get(cid)
    if meta is None:
        return None
    path, pat = outcome_file()
    if path is None:
        return {**meta, "measurement": None, "outcomes_wanted": f"CSV with columns msisdn,churned (1 = left) at {pat}"}
    a = pd.read_parquet(DIR / f"{cid}_assign.parquet")
    o = pd.read_csv(path, usecols=["msisdn", "churned"]).drop_duplicates("msisdn")
    m = a.merge(o, on="msisdn", how="left")
    seen = m.churned.notna()
    cov = float(seen.mean())
    m = m[seen]
    t, h = m[m.arm == "contacted"], m[m.arm == "holdout"]
    if len(t) < 5 or len(h) < 5:
        return {**meta, "measurement": None, "outcomes_wanted": f"{path} covers only {seen.sum()} of {len(a)} customers"}
    res = uplift(int(t.churned.sum()), len(t), int(h.churned.sum()), len(h))
    val = t.monthly_value.mean()
    hz = meta["assumptions"]["horizon_months"]
    if val == val:
        res["revenue_protected"] = res["churners_prevented"] * float(val) * hz
    res.update({"outcome_file": os.path.basename(path), "outcome_coverage": cov, "customers_measured": int(len(m)),
                "contacted": int(len(t)), "holdout": int(len(h)),
                "significant": bool(res["ci95"][0] > 0 or res["ci95"][1] < 0),
                "measured_at_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())})
    if cov < 0.95:
        res["warning"] = (res.get("warning", "") + f" Outcomes known for {cov:.0%} of the list: customers missing from the file are left out.").strip()
    meta["measurement"], meta["status"] = res, "measured"
    with LOCK:
        _save(meta)
    return meta


def measured_save_rate():
    """The latest measured save rate (for the value panel), or None."""
    for m in list_all():
        r = m.get("measurement")
        if r and "save_rate" in r:
            return {"campaign": m["id"], "name": m["name"], "save_rate": r["save_rate"], "ci95": r.get("save_rate_ci95"),
                    "significant": r["significant"]}
    return None
