"""Computed answers shared by the REST API and the AI agent. Every result carries `source`: which result files
and which computation produced the numbers (the agent must quote it)."""
import math

import numpy as np
import pandas as pd

from store import FAMILY, POOR_QOE


def _clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if (v is None or math.isnan(v)) else round(float(v), 5)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if v is pd.NaT:
        return None
    return v


def rec(d):
    return {k: _clean(v) for k, v in d.items()}


def src(snap, *tasks, how=""):
    files = [f"{snap.versions[t]['file']}" for t in tasks if t in snap.versions]
    base = "base tables (BSS Jan-Oct 2026, complaints, incidents, inventory)"
    return {"files": files or [base], "computation": how}


def label(snap, code):
    if not isinstance(code, str):
        return None
    return snap.labels.get(code, code)


# ---------------------------------------------------------------------------------------------- overview
def overview(snap):
    c, s = snap.cust, snap.sites
    return {
        "customers": int(len(c)), "sites": int((s.customers > 0).sum()), "governorates": int(len(snap.govs)),
        "churn": {"scored": int(c.churn_score.notna().sum()), "risk_set": int(c.churn_p.notna().sum()),
                  "already_inactive": int((c.churn_status == "already inactive").sum()),
                  "expected_churners": _clean(c.churn_p.sum()),
                  "mean_p_mobile": _clean(c[c["product"] == "mobile"].churn_p.mean()),
                  "mean_p_maxbox": _clean(c[c["product"] == "maxbox"].churn_p.mean())},
        "qoe": {"evaluated": int(c.evaluated.fillna(False).sum()) if "evaluated" in c else 0,
                "mean": _clean(c[c.evaluated.fillna(False).astype(bool)].qoe_score_linear.mean()) if "evaluated" in c else None,
                "poor": int(c.seg_poor_voice.sum())},
        "contacts": {"recent": int(s.contacts_recent.sum()),
                     "technical": int(s.contacts_technical.sum()), "commercial": int(s.contacts_commercial.sum()),
                     "cancellation": int(s.contacts_cancellation.sum())},
        "incidents_30d": int(s.inc_n_30d.sum()) if "inc_n_30d" in s else None,
        "source": src(snap, "t1_churn", "t2_typology", "t3_qoe", how="sums over all customers / sites"),
    }


# ---------------------------------------------------------------------------------------------- customer
def customer(snap, msisdn):
    c = snap.cust
    if msisdn not in c.index:
        return None
    r = c.loc[msisdn]
    reasons = []
    if "next_code1" in c and isinstance(r.get("next_code1"), str):
        for i in (1, 2, 3):
            code = r.get(f"next_code{i}")
            if isinstance(code, str):
                reasons.append({"code": code, "label": label(snap, code), "p": _clean(r.get(f"next_p{i}"))})
        reason_basis = "T2 model forecast for a contact now"
    elif isinstance(r.get("last_reason"), str):
        reasons.append({"code": r.last_reason, "label": label(snap, r.last_reason), "p": None})
        reason_basis = f"most recent contact ({r.last_reason_date}, {r.last_reason_source})"
    else:
        reason_basis = "no complaint contact on record"
    hist = snap.contacts[snap.contacts.msisdn == msisdn].sort_values("date", ascending=False).head(8)
    site = None
    if isinstance(r.get("home_site"), str):
        srow = snap.sites[snap.sites.site_code == r.home_site]
        if len(srow):
            sr = srow.iloc[0]
            site = rec({"site_code": sr.site_code, "gov": sr.gov, "ville": sr.ville, "lat": sr.lat, "lon": sr.lon,
                        "inc_n_30d": sr.get("inc_n_30d"), "inc_open": sr.get("inc_open"), "mean_qoe": sr.mean_qoe,
                        "mean_churn_p": sr.mean_churn_p})
    drivers = []
    for k, name in [("sub_received", "Calls received"), ("sub_netfail", "Call setup")]:
        if k in r and pd.notna(r[k]):
            drivers.append({"key": k, "name": name, "score": _clean(r[k])})
    out = {
        "msisdn": msisdn,
        "profile": rec({"product": r.get("product"), "offer": r.get("offer_name"), "offer_type": r.get("type_offre"),
                        "segment": r.get("prgname"), "tenure_months": r.get("life_time"), "status": r.get("contract_status"),
                        "active_30d": r.get("flag_30"), "gov": r.get("gov"), "channel": r.get("entity_type_name"),
                        "last_bss_month": r.get("last_month"), "churn_months_2026": r.get("churn_months"),
                        "data_trend_log": r.get("data_trend")}),
        "churn": rec({"status": r.churn_status, "p": r.churn_p, "percentile": r.churn_pct, "score": r.churn_score}),
        "next_contact": {"basis": reason_basis, "reasons": reasons,
                         "distinctive": rec({"code": r.get("next_distinct_code"), "label": label(snap, r.get("next_distinct_code")),
                                             "p": r.get("next_distinct_p"), "lift": r.get("next_distinct_lift")})
                         if isinstance(r.get("next_distinct_code"), str) else None},
        "qoe": rec({"score": r.get("qoe_score"), "linear": r.get("qoe_score_linear"), "evaluated": r.get("evaluated"),
                    "eval_status": r.get("eval_status"),
                    "confidence": r.get("confidence"), "calls": r.get("calls"), "main_driver": r.get("main_driver")}),
        "qoe_drivers": drivers,
        "contacts": {"recent": int(r.contacts_recent), "total": int(r.contacts_total),
                     "history": [rec({"date": h.date, "code": h.code, "label": label(snap, h.code), "source": h.source})
                                 for h in hist.itertuples()]},
        "segments": [k.replace("seg_", "") for k in ["seg_reactivated", "seg_box_unused", "seg_heavy_contacts",
                                                      "seg_poor_voice"] if r.get(k) == 1],
        "home_site": site,
        "action": recommend(r, reasons),
        "source": src(snap, "t1_churn", "t2_typology", "t3_qoe", how="customer row joined across result files"),
    }
    return out


def recommend(r, reasons):
    p = r.get("churn_p")
    top = reasons[0]["code"] if reasons else ""
    if r.get("churn_status") == "already inactive":
        return {"title": "Win back", "why": "Line or box already inactive at the last BSS month",
                "do": "Send a reactivation offer through the original sales channel"}
    if r.get("seg_box_unused") == 1:
        return {"title": "Call before suspension", "why": "Maxbox active but unused this month (25 % churn next month)",
                "do": "Check installation and 5G signal at home, offer a technician visit"}
    if r.get("seg_reactivated") == 1:
        return {"title": "30-day re-engagement", "why": "Mobile line just came back from inactivity (42-47 % relapse)",
                "do": "Targeted bonus on recharge within 30 days"}
    if isinstance(top, str) and top.startswith("RES"):
        return {"title": "Retention desk", "why": "Next contact likely a cancellation request",
                "do": "Route to retention with a counter-offer ready"}
    if r.get("seg_poor_voice") == 1:
        return {"title": "Fix voice experience", "why": f"Voice QoE in the worst quarter ({r.get('main_driver')})",
                "do": "Open a coverage ticket on the home site, propose VoWiFi"}
    if isinstance(top, str) and top in ("RET632", "RET633", "RET634", "RET635"):
        return {"title": "Proactive technical call", "why": f"Likely next contact: {top}",
                "do": "Run a line diagnostic and call before the customer does"}
    if isinstance(p, float) and not math.isnan(p) and p >= 0.15:
        return {"title": "Retention call", "why": f"Churn risk {p:.0%}", "do": "Call with a loyalty offer"}
    return {"title": "No action needed", "why": "Low risk, no open issue", "do": "Keep in the standard journey"}


# ---------------------------------------------------------------------------------------------- places
def site_detail(snap, code, cells_df):
    s = snap.sites[snap.sites.site_code == code]
    if not len(s):
        return None
    row = s.iloc[0]
    cust = snap.cust[snap.cust.home_site == code]
    top = cust[cust.churn_p.notna()].sort_values("churn_p", ascending=False).head(10)
    rc = snap.contacts[snap.contacts.msisdn.isin(cust.index)]
    mix = rc[rc.code.str[:3].isin(FAMILY)].code.value_counts().head(6)
    cells = cells_df[cells_df.site_code == code]
    return {
        "site": rec(row.to_dict()),
        "top_risk_customers": [rec({"msisdn": i, "product": t["product"], "p": t.churn_p, "reason": t.last_reason,
                                    "qoe": t.get("qoe_score_linear")}) for i, t in top.iterrows()],
        "reason_mix": [{"code": k, "label": label(snap, k), "n": int(v)} for k, v in mix.items()],
        "qoe_drivers": rec({k: cust[k].mean() for k in ["sub_received", "sub_netfail"] if k in cust}),
        "cells": [rec(x) for x in cells[["techno", "bande", "azimut", "tilt_elec", "secteur", "active"]].to_dict("records")],
        "source": src(snap, "t1_churn", "t2_typology", "t3_qoe", how=f"customers whose BSS home site is {code}"),
    }


def gov_detail(snap, gov):
    g = snap.govs[snap.govs.gov == gov]
    if not len(g):
        return None
    sites = snap.sites[snap.sites.gov == gov].sort_values("priority", ascending=False).head(8)
    cust = snap.cust[snap.cust.gov == gov]
    rc = snap.contacts[snap.contacts.msisdn.isin(cust.index)]
    mix = rc[rc.code.str[:3].isin(FAMILY)].code.value_counts().head(6)
    return {
        "gov": rec(g.iloc[0].to_dict()),
        "top_sites": [rec(r) for r in sites[["site_code", "ville", "priority", "expected_churners", "poor_qoe",
                                             "inc_n_30d", "customers"]].to_dict("records")],
        "reason_mix": [{"code": k, "label": label(snap, k), "n": int(v)} for k, v in mix.items()],
        "source": src(snap, "t1_churn", "t2_typology", "t3_qoe", how=f"customers whose BSS governorate is {gov}"),
    }


# ---------------------------------------------------------------------------------------------- actions
def call_list(snap, product=None, gov=None, limit=50, offset=0):
    c = snap.cust[snap.cust.churn_p.notna()]
    if product:
        c = c[c["product"] == product]
    if gov:
        c = c[c.gov == gov]
    c = c.sort_values("churn_p", ascending=False)
    rows = []
    for i, r in c.iloc[offset:offset + limit].iterrows():
        a = recommend(r, [{"code": r.last_reason}] if isinstance(r.last_reason, str) else [])
        rows.append(rec({"msisdn": i, "product": r["product"], "gov": r.gov, "home_site": r.home_site, "p": r.churn_p,
                         "percentile": r.churn_pct, "reason": r.last_reason, "reason_label": label(snap, r.last_reason),
                         "qoe": r.get("qoe_score_linear"), "action": a["title"]}))
    return {"total": int(len(c)), "expected_in_list": _clean(c.churn_p.iloc[:limit].sum()), "rows": rows,
            "source": src(snap, "t1_churn", "t2_typology", "t3_qoe",
                          how="risk-set customers sorted by calibrated churn probability")}


def fix_list(snap, gov=None, limit=25):
    s = snap.sites[snap.sites.customers > 0]
    if gov:
        s = s[s.gov == gov]
    s = s.sort_values("priority", ascending=False).head(limit)
    cols = ["site_code", "gov", "ville", "lat", "lon", "priority", "expected_churners", "poor_qoe", "qoe_evaluated",
            "mean_qoe", "inc_n_30d", "inc_minutes_30d", "inc_open", "customers", "top_reason"]
    return {"rows": [rec(r) for r in s[[c for c in cols if c in s]].to_dict("records")],
            "formula": "priority = 0.4 x pct-rank(expected churners) + 0.4 x pct-rank(customers with poor voice QoE) "
                       "+ 0.2 x pct-rank(incident minutes, last 30 days)",
            "source": src(snap, "t1_churn", "t3_qoe", how="site aggregates of customers by BSS home site + incidents")}


SEGMENTS = {
    "reactivated": ("Mobile lines just back from inactivity", "seg_reactivated",
                    "Re-engage within 30 days: recharge bonus"),
    "box_unused": ("Maxbox active but unused this month", "seg_box_unused",
                   "Call before suspension: installation and signal check"),
    "heavy_contacts": ("Customers with 3+ contacts since September", "seg_heavy_contacts",
                       "Escalate to a single case owner"),
    "poor_voice": ("Voice experience in the worst quarter", "seg_poor_voice",
                   "Coverage fix on home site, VoWiFi offer"),
}


def segments(snap):
    c = snap.cust
    out = []
    for key, (name, col, action) in SEGMENTS.items():
        m = c[c[col] == 1]
        out.append(rec({"key": key, "name": name, "size": len(m), "scored": m.churn_p.notna().sum(),
                        "mean_p": m.churn_p.mean(), "expected_churners": m.churn_p.sum(),
                        "lift_vs_all": (m.churn_p.mean() / c.churn_p.mean()) if m.churn_p.notna().any() else None,
                        "top_gov": m.gov.value_counts().index[0] if m.gov.notna().any() else None,
                        "action": action}))
    return {"segments": out, "source": src(snap, "t1_churn", "t3_qoe", how="segment flags on the joined customer table")}


def typology_mix(snap, gov=None, site=None, top=8):
    rc = snap.contacts[snap.contacts.code.str[:3].isin(FAMILY)]
    scope = "all customers"
    if gov or site:
        cust = snap.cust
        ids = cust[cust.gov == gov].index if gov else cust[cust.home_site == site].index
        rc = rc[rc.msisdn.isin(ids)]
        scope = gov or site
    vc = rc.code.value_counts()
    return {"scope": scope, "contacts": int(len(rc)),
            "by_family": {FAMILY[k]: int(v) for k, v in rc.code.str[:3].value_counts().items()},
            "top": [{"code": k, "label": label(snap, k), "n": int(v), "share": round(v / max(len(rc), 1), 4)}
                    for k, v in vc.head(top).items()],
            "source": src(snap, "t2_typology", how="CRM typologies + T2 predictions for the hidden test contacts")}
