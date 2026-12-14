"""Value at risk, network-attributable churn and the repair what-if. Every result carries a `source`.

Everything here is computed from the same snapshot as the rest of the API (churn_p from T1, voice QoE from T3, site QoS
from the radio KPIs, revenue from the BSS). The network effect on churn is an ASSOCIATION estimated on the training
customers (scripts/build_assoc.py), used only where it is statistically distinguishable from zero."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import qos_spec as S
from queries import _clean, rec
from store import POOR_QOE, ROOT

# Editable defaults (config/value.yaml overrides). None = "not provided": the app then says so instead of guessing.
DEFAULTS = {"horizon_months": 6, "save_rate": 0.10, "contact_cost": None, "maxbox_monthly_value": None,
            "degraded_below": 90.0, "high_risk_pct": 0.90, "outcomes": None}
PER = 10.0   # the estimated effect b is per +10 QoS points
BUDGET_GRID = [0, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 25000]


def params(**over):
    p = dict(DEFAULTS)
    f = ROOT / "config" / "value.yaml"
    if f.exists():
        p.update({k: v for k, v in (yaml.safe_load(open(f)) or {}).items() if k in DEFAULTS and v is not None})
    p.update({k: v for k, v in over.items() if v is not None})
    return p


def _src(snap, store, *what, how=""):
    files = [snap.versions[t]["file"] for t in ("t1_churn", "t2_typology", "t3_qoe") if t in snap.versions]
    return {"files": files + list(what), "computation": how}


# ================================================================================================ 1. value at risk
def value_list(snap, store, product=None, gov=None, budget=1000, limit=60, **over):
    """Customers ranked by churn probability x monthly value x horizon, with the curve behind the budget slider."""
    pr = params(**over)
    c = snap.cust[snap.cust.churn_p.notna()]
    if product:
        c = c[c["product"] == product]
    if gov:
        c = c[c.gov == gov]
    mv = c.rev_3m.copy() if "rev_3m" in c else pd.Series(np.nan, index=c.index)
    if pr["maxbox_monthly_value"] is not None:
        mv = mv.where(c["product"] != "maxbox", float(pr["maxbox_monthly_value"]))
    known = mv.notna()
    excl = {k: int(v) for k, v in c.loc[~known, "product"].value_counts().items()}
    c, mv = c[known], mv[known]
    hz = float(pr["horizon_months"])
    if len(c) == 0:
        return {"assumptions": {**pr, "save_rate_is_assumption": True}, "customers_ranked": 0, "excluded_no_value": excl,
                "maxbox_value_missing": pr["maxbox_monthly_value"] is None, "curve": {"n": [0], "expected_churners": [0.0],
                "value_at_risk": [0.0], "value_at_risk_if_ranked_by_risk": [0.0]}, "summary": {}, "rows": [],
                "unit": "BSS revenu_total units per month", "source": {"files": [], "computation": "no customer with a known value"}}
    var = c.churn_p * mv * hz
    order = var.sort_values(ascending=False, kind="stable").index
    by_risk = c.churn_p.sort_values(ascending=False, kind="stable").index
    n = len(c)
    cum_p_v = c.churn_p.reindex(order).cumsum().to_numpy()
    cum_var_v = var.reindex(order).cumsum().to_numpy()
    cum_p_r = c.churn_p.reindex(by_risk).cumsum().to_numpy()
    cum_var_r = var.reindex(by_risk).cumsum().to_numpy()
    grid = sorted({int(min(n, g)) for g in BUDGET_GRID + [int(budget)] + list(np.linspace(0, n, 41).astype(int))})
    at = lambda cum, k: float(cum[k - 1]) if k > 0 else 0.0
    curve = {"n": grid, "expected_churners": [at(cum_p_v, k) for k in grid],
             "value_at_risk": [at(cum_var_v, k) for k in grid], "value_at_risk_if_ranked_by_risk": [at(cum_var_r, k) for k in grid]}
    k = min(int(budget), n)
    sr = float(pr["save_rate"])
    summary = {"calls": k, "expected_churners": at(cum_p_v, k), "value_at_risk": at(cum_var_v, k),
               "value_at_risk_if_ranked_by_risk": at(cum_var_r, k), "churners_saved": sr * at(cum_p_v, k),
               "revenue_protected": sr * at(cum_var_v, k), "cost": None if pr["contact_cost"] is None else k * float(pr["contact_cost"])}
    summary["net"] = None if summary["cost"] is None else summary["revenue_protected"] - summary["cost"]
    summary["extra_value_vs_risk_ranking"] = summary["value_at_risk"] - summary["value_at_risk_if_ranked_by_risk"]
    rows = []
    for i in order[:limit]:
        r = c.loc[i]
        rows.append(rec({"msisdn": i, "product": r["product"], "gov": r.gov, "home_site": r.home_site, "p": r.churn_p,
                         "monthly_value": mv[i], "value_at_risk": var[i], "reason": r.last_reason,
                         "qoe": r.get("qoe_score_linear")}))
    return {"assumptions": {**pr, "save_rate_is_assumption": True}, "customers_ranked": n,
            "excluded_no_value": excl, "maxbox_value_missing": pr["maxbox_monthly_value"] is None,
            "curve": curve, "summary": rec(summary), "rows": rows,
            "unit": "BSS revenu_total units per month (the dictionary gives no currency)",
            "source": {"files": [snap.versions["t1_churn"]["file"], "BSS revenu_total, mean of the last 3 months"],
                       "computation": "value at risk = churn probability x monthly revenue x horizon; mobile revenue from the BSS; "
                                      "Maxbox revenue is not in the BSS, so it is ranked only when a monthly value is entered; "
                                      "churners saved = save rate x expected churners (the save rate is an assumption until a campaign measures it)"}}


# ================================================================================================ 2 + 3. network impact
def _beta(store, prod):
    """(point, low, high) of the churn effect per +10 QoS points that the model may use, for one product.
    Only an effect whose 95% interval excludes zero (and is negative) is used as the point estimate."""
    a = (store.assoc or {}).get("products", {}).get(prod)
    if not a:
        return 0.0, 0.0, 0.0, False
    lo, hi = a["ci95"]
    b = a["b_per_10_points"]
    if hi < 0:
        return b, lo, hi, True            # point, strongest plausible, weakest plausible
    return 0.0, min(lo, 0.0), 0.0, False   # not distinguishable from zero: point 0, "up to" the strongest plausible


def _shift(p, db):
    """probability after adding db to the log-odds; exact 0 and 1 stay as they are"""
    p = np.asarray(p, float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + db)))
    return np.where((p <= 0) | (p >= 1), p, out)


def _site_q(row):
    return {f: (None if pd.isna(row.get(f"q_{f}")) else float(row[f"q_{f}"])) for f in S.FAMILY_WEIGHTS}


def _avoided(cust_p, cust_prod, dq, store):
    """expected churners avoided if QoS rises by dq points (array per customer). Returns (point, lo, hi)."""
    out = [0.0, 0.0, 0.0]
    for prod in ("mobile", "maxbox"):
        m = (cust_prod == prod)
        if not m.any():
            continue
        b, lo, hi, _ = _beta(store, prod)
        p, d = cust_p[m], dq[m]
        for j, bb in enumerate((b, hi, lo)):   # point, weakest plausible effect, strongest plausible effect
            out[j] += float((p - _shift(p, bb * d / PER)).sum())
    return out[0], out[1], out[2]


def impact_table(snap, store, **over):
    """Per-site table (cached per snapshot): exposure counts and the churners avoided by repairing the weakest family."""
    pr = params(**over)
    key = ("impact", pr["degraded_below"], pr["high_risk_pct"])
    if key in snap.cache:
        return snap.cache[key]
    s = snap.sites.set_index("site_code")
    c = snap.cust[snap.cust.churn_p.notna() & snap.cust.home_site.notna()].copy()
    c["high"] = c.churn_pct >= pr["high_risk_pct"]
    c["poor_qoe"] = c["seg_poor_voice"].eq(1) & (c["evaluated"].fillna(False).astype(bool) if "evaluated" in c else False)
    q = s["qos"] if "qos" in s else pd.Series(np.nan, index=s.index)
    c["qoe_known"] = c["evaluated"].fillna(False).astype(bool) if "evaluated" in c else False
    c["site_qos"] = c.home_site.map(q)
    c["degraded"] = c.site_qos < pr["degraded_below"]
    dq_site = {}
    for code, row in s[q.notna()].iterrows():
        qq = _site_q(row)
        f, _ = S.weakest(qq)
        new, _ = S.repaired(qq, f)
        dq_site[code] = max(0.0, new - row["qos"]) if new is not None else 0.0
    c["dq"] = c.home_site.map(dq_site).fillna(0.0)
    # benchmark: lift every site below the top-third QoS of the network to it (the full size of the network-associated gap)
    ref = float(q.dropna().quantile(2 / 3))
    dq_b = np.maximum(0.0, ref - c.site_qos.fillna(ref)).to_numpy()
    b_pt, b_lo, b_hi = _avoided(c.churn_p.to_numpy(), c["product"].to_numpy(), dq_b, store)
    rows = []
    for code, g in c.groupby("home_site"):
        if code not in s.index:
            continue
        row = s.loc[code]
        p, prod, dq = g.churn_p.to_numpy(), g["product"].to_numpy(), g.dq.to_numpy()
        pt, lo, hi = _avoided(p, prod, dq, store)
        ex = g.high & (g.degraded | g.poor_qoe)
        rows.append({"site_code": code, "gov": row.gov, "ville": row.ville, "qos": _clean(row.get("qos")),
                     "weakest_family": row.get("weakest_family") if isinstance(row.get("weakest_family"), str) else None,
                     "customers": int(len(g)), "mobile": int((prod == "mobile").sum()), "maxbox": int((prod == "maxbox").sum()),
                     "expected_churners": float(p.sum()), "high_risk": int(g.high.sum()),
                     "high_risk_under_degraded_qos": int((g.high & g.degraded).sum()),
                     "high_risk_poor_qoe": int((g.high & g.poor_qoe).sum()), "high_risk_qoe_known": int((g.high & g.qoe_known).sum()),
                     "high_risk_exposed": int(ex.sum()),
                     "expected_churners_degraded_qos": float(g.churn_p[g.degraded].sum()),
                     "avoided": pt, "avoided_low": lo, "avoided_high": hi, "repair_gain_qos": float(g.dq.max())})
    t = pd.DataFrame(rows)
    t.attrs["benchmark"] = {"qos_reference": ref, "avoided": b_pt, "avoided_low": b_lo, "avoided_high": b_hi,
                            "sites_below": int((q.dropna() < ref).sum()), "label": "top third of sites"}
    snap.cache[key] = t
    return t


def network_impact(snap, store, gov=None, limit=30, **over):
    pr = params(**over)
    if store.qos is None:
        return {"available": False, "reason": "No radio-KPI QoS table: run scripts/build_qos.py"}
    t = impact_table(snap, store, **over)
    sub = t[t.gov == gov] if gov else t
    nat = {"customers_at_risk": int(t.customers.sum()), "high_risk": int(t.high_risk.sum()),
           "high_risk_exposed": int(t.high_risk_exposed.sum()),
           "high_risk_under_degraded_qos": int(t.high_risk_under_degraded_qos.sum()),
           "high_risk_poor_qoe": int(t.high_risk_poor_qoe.sum()), "high_risk_qoe_known": int(t.high_risk_qoe_known.sum()),
           "sites_degraded": int((snap.sites.qos < pr["degraded_below"]).sum()) if "qos" in snap.sites else 0,
           "sites_scored": int(snap.sites.qos.notna().sum()) if "qos" in snap.sites else 0,
           "sites_below_65": int((snap.sites.qos < S.ACTION_THRESHOLD).sum()) if "qos" in snap.sites else 0,
           "avoided": float(t.avoided.sum()), "avoided_low": float(t.avoided_low.sum()),
           "avoided_high": float(t.avoided_high.sum()),
           "expected_churners": float(t.expected_churners.sum())}
    # best repair first; sites with no measurable effect (point 0) are ordered by the largest plausible effect, then exposure
    rows = [rec(r) for r in sub.sort_values(["avoided", "avoided_high", "expected_churners_degraded_qos"], ascending=False)
            .head(limit).to_dict("records")]
    return {"available": True, "scope": gov or "national", "national": rec(nat), "benchmark": rec(t.attrs["benchmark"]), "rows": rows,
            "effect": effect_note(store), "degraded_below": pr["degraded_below"],
            "source": {"files": [snap.versions["t1_churn"]["file"], store.qos_file, "qos_assoc.json (training labels, Sep QoS)"],
                       "computation": "high-risk = top 10% churn probability; exposed = high-risk customer whose home site has QoS "
                                      f"below {pr['degraded_below']:.0f} or whose voice QoE is in the worst quarter; "
                                      "avoided = expected churners avoided if the site's weakest KPI family reached "
                                      f"{S.REPAIR_TARGET:.0f}, from the estimated association (not causation)"}}


def effect_note(store):
    a = (store.assoc or {}).get("products", {})
    out = {}
    for prod in ("mobile", "maxbox"):
        if prod not in a:
            continue
        b, lo, hi, used = _beta(store, prod)
        r = a[prod]
        out[prod] = {"b_per_10_points": r["b_per_10_points"], "ci95": r["ci95"], "p_value": r["p_value"], "used": used,
                     "customers": r["customers"], "sites": r["sites"],
                     "odds_ratio_per_10_points": r["odds_ratio_per_10_points"],
                     # aggregate check of the association: observed vs model-expected churners per third of site QoS
                     "terciles": [{k: t[k] for k in ("qos_third", "qos_min", "qos_max", "customers", "observed_churners",
                                                       "expected_by_model", "observed_over_expected") if k in t}
                                  for t in r.get("terciles", [])],
                     "reading": (f"{prod.capitalize()} customers: each +10 QoS points of their site goes with {abs(1 - r['odds_ratio_per_10_points']) * 100:.0f}% lower odds of churn "
                                 "than the T1 model expects (association, not causation)." if used else
                                 f"{prod.capitalize()} customers: no effect of site QoS distinguishable from zero, so none is applied.")}
    return out


def whatif(snap, store, site, family=None, target=None, **over):
    """Repair one KPI family of a site: QoS before/after, customers under the degraded line, expected churners."""
    pr = params(**over)
    if store.qos is None:
        return {"available": False, "reason": "No radio-KPI QoS table: run scripts/build_qos.py"}
    s = snap.sites.set_index("site_code")
    if site not in s.index:
        return {"error": "unknown site code"}
    row = s.loc[site]
    if pd.isna(row.get("qos")):
        return {"error": "this site has no radio KPI in the window (QoS not evaluated)"}
    target = S.REPAIR_TARGET if target is None else float(target)
    qq = _site_q(row)
    fam = family if family in S.FAMILY_WEIGHTS else S.weakest(qq)[0]
    c = snap.cust[snap.cust.churn_p.notna() & (snap.cust.home_site == site)]
    p, prod = c.churn_p.to_numpy(), c["product"].to_numpy()

    def scenario(f):
        new, q2 = S.repaired(qq, f, target)
        dq = max(0.0, new - row["qos"])
        pt, lo, hi = _avoided(p, prod, np.full(len(p), dq), store)
        return {"family": f, "label": S.FAMILY_LABELS[f], "before": qq[f], "after": q2[f], "qos_before": float(row["qos"]),
                "qos_after": float(new), "avoided": pt, "avoided_low": lo, "avoided_high": hi}
    main = scenario(fam)
    below = lambda x: x < pr["degraded_below"]
    n = int(len(c))
    main.update({"customers_at_risk": n, "expected_churners_before": float(p.sum()),
                 "expected_churners_after": float(p.sum() - main["avoided"]),
                 "customers_under_line_before": n if below(main["qos_before"]) else 0,
                 "customers_under_line_after": n if below(main["qos_after"]) else 0,
                 "line": pr["degraded_below"], "target": target,
                 "band_before": band(main["qos_before"]), "band_after": band(main["qos_after"])})
    alts = sorted((scenario(f) for f in S.FAMILY_WEIGHTS if qq.get(f) is not None), key=lambda x: -x["avoided"] - 1e-3 * x["qos_after"])
    return {"available": True, "site": site, "gov": row.gov, "ville": row.ville, "scenario": rec(main),
            "families": [{"family": f, "label": S.FAMILY_LABELS[f], "score": qq[f]} for f in S.FAMILY_WEIGHTS if qq.get(f) is not None],
            "alternatives": [rec(a) for a in alts], "effect": effect_note(store),
            "note": "Simulation from an association estimated on last year's customers, not a promise: the interval shows the "
                    "range the data supports; a mobile-only site shows 0 because no network effect is measurable on mobile.",
            "source": {"files": [snap.versions["t1_churn"]["file"], store.qos_file, "qos_assoc.json"],
                       "computation": f"QoS recomputed with {S.FAMILY_LABELS[fam].lower()} lifted to {target:.0f}; churn probabilities "
                                      "shifted on the log-odds scale by the estimated effect per product"}}


def band(q):
    return None if q is None else ("Very good" if q >= 90 else "Satisfactory" if q >= 80 else "Degraded" if q >= 65
                                   else "Strongly degraded" if q >= 50 else "Critical")


def site_qos(snap, store, code):
    """QoS block of the site panel: score, grid band and the family breakdown (None when the site has no radio KPI)."""
    if store.qos is None:
        return {"available": False}
    s = snap.sites.set_index("site_code")
    if code not in s.index or pd.isna(s.loc[code].get("qos")):
        return {"available": True, "evaluated": False}
    row = s.loc[code]
    q = _site_q(row)
    wf = S.weakest(q)[0]
    return {"available": True, "evaluated": True, "qos": float(row["qos"]), "band": band(float(row["qos"])),
            "weakest_family": wf, "weakest_label": S.FAMILY_LABELS.get(wf), "probable_cause": S.FAMILY_CAUSE.get(wf),
            "families": [{"family": f, "label": S.FAMILY_LABELS[f], "weight": S.FAMILY_WEIGHTS[f], "score": q[f]}
                         for f in S.FAMILY_WEIGHTS if q[f] is not None],
            "line": impact_line(), "source": {"files": [store.qos_file], "computation": "KPI notes (bon 1, dégradé 0.5, mauvais 0) "
                                              "traffic-weighted per family, then weighted by family; thresholds from the dictionary"}}


def impact_line():
    return params()["degraded_below"]
