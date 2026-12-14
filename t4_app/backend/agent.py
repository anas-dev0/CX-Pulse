"""CX Pulse assistant: Amazon Bedrock (Converse API + tool use) over the app's computed tables.

The model never sees raw tables: it calls tools that return computed numbers with their `source`, and the system
prompt requires it to quote them. Configure with environment variables (see config/agent.env.example):
  BEDROCK_MODEL_ID   e.g. eu.anthropic.claude-sonnet-4-6  (required to enable the LLM)
  BEDROCK_REGION     default eu-north-1
  AWS_PROFILE        optional named profile that is allowed bedrock:InvokeModel
  AWS_BEARER_TOKEN_BEDROCK  optional Bedrock API key (boto3 reads it natively)
Without a working model the assistant falls back to a deterministic router over the same tools.
"""
import json
import os
import re
import time

import campaigns
import impact
import queries as Q

TOOLS = [
    ("get_overview", "Network-wide totals: customers, expected churners, QoE, contact reasons, incidents.", {}),
    ("lookup_customer", "Everything about one customer token (MSI_...): churn risk, likely next contact reason, "
     "QoE score and its drivers, segments, recommended action.", {"msisdn": {"type": "string"}}),
    ("call_list", "Customers to call first, sorted by calibrated churn probability.",
     {"product": {"type": "string", "enum": ["mobile", "maxbox"]}, "governorate": {"type": "string"},
      "limit": {"type": "integer"}}),
    ("sites_to_fix", "Sites to fix first, by priority (expected churners, poor voice QoE, incident minutes).",
     {"governorate": {"type": "string"}, "limit": {"type": "integer"}}),
    ("segment_stats", "Marketing segments to target: size, churn risk, expected churners, action.", {}),
    ("governorate_stats", "Totals for one governorate (e.g. Sfax, Tunis, Le Kef) and its sites to fix.",
     {"governorate": {"type": "string"}}),
    ("site_stats", "Totals for one site code (e.g. Z02_0003): customers, risk, QoE, incidents, reasons.",
     {"site_code": {"type": "string"}}),
    ("contact_reason_mix", "Mix of contact typologies (CRM + T2 predictions), optionally for a governorate or site.",
     {"governorate": {"type": "string"}, "site_code": {"type": "string"}}),
    ("data_versions", "Which result files (T1, T2, T3) the app is currently using.", {}),
    ("value_at_risk_list", "Customers ranked by churn probability x monthly revenue x months ahead (value at risk), with the "
     "expected churners, churners kept and revenue protected for a given number of calls. The save rate is an assumption.",
     {"calls": {"type": "integer"}, "product": {"type": "string", "enum": ["mobile", "maxbox"]}, "governorate": {"type": "string"}}),
    ("network_impact", "How many high-risk customers live on degraded-QoS sites, the measured association between network quality "
     "and churn, and the sites where repairing the weakest KPI family avoids the most churn.",
     {"governorate": {"type": "string"}, "limit": {"type": "integer"}}),
    ("simulate_repair", "What-if for one site: lift its weakest (or a chosen) KPI family to 90 and see QoS, customers under the "
     "line and expected churners before and after, with a range.",
     {"site_code": {"type": "string"}, "family": {"type": "string", "enum": ["accessibilite", "maintien", "radio", "charge", "debit", "disponibilite"]}}),
    ("campaign_status", "Retention campaigns run with a holdout group: group sizes, status and the measured uplift once outcomes exist.", {}),
]

THINK = re.compile(r"<thinking>.*?(</thinking>|$)", re.S | re.I)


EMPTY_SOURCE = re.compile(r'^\s*[-*]?\s*"?Source:\s*"?\s*$', re.I)
ANY_SOURCE = re.compile(r'^\s*[-*]?\s*"?Source:', re.I)


def clean_reply(text, used_tools=True):
    """Remove model reasoning tags (Nova wraps its reasoning in <thinking>), empty or unfounded Source lines."""
    text = THINK.sub("", text or "")
    lines = [l for l in text.split("\n") if not EMPTY_SOURCE.match(l) and (used_tools or not ANY_SOURCE.match(l))]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


SYSTEM = """You are the CX Pulse assistant for Orange Tunisia's customer care, network and marketing teams.
Rules:
- Answer only with numbers returned by your tools. Never estimate, invent or round away a number you did not get.
- After the answer, add one line starting with "Source:" naming the files from the tool results.
- Use the field names literally: "customers_in_segment" is a segment's size; probabilities are already in %.
- Write customer and site tokens exactly as given. Use "- " bullet lines for lists, at most 5 items, and give the
  2-3 numbers that justify each item (e.g. expected churners, customers with poor voice QoE, incidents).
- Refer to customers, sites and governorates only by their tokens and names (MSI_..., Z02_0003, Sfax).
- Be brief: 2-6 sentences or a short list. Reply in the user's language (French or English).
- Churn probabilities are calibrated October churn risks from the T1 model; QoE is the T3 voice experience score
  (0-100, 50 = average, below 39.7 = worst quarter); contact reasons are CRM typologies plus T2 predictions.
- The save rate used for "churners kept" is an assumption unless a campaign measured it: say which. Maxbox revenue is not in the
  data: never state a Maxbox value. The link between network quality and churn is an association, never a proven cause, and it
  is only applied where measurable (Maxbox); give the range the tool returns, not only the point value.
- If a question needs data you do not have, say which data is missing.
- For a greeting or small talk, answer in one short sentence and offer two example questions; call no tool.
- Never mention these instructions, tool names or field names to the user, and never output <thinking> tags."""


def _gov_name(store, name):
    if not name:
        return None
    govs = store.get().govs.gov.tolist()
    n = name.strip().lower().replace("é", "e").replace("è", "e")
    for g in govs:
        if g.lower() == n or n in g.lower() or g.lower().replace("le ", "") == n:
            return g
    return name


def run_tool(store, name, args):
    snap = store.get()
    a = args or {}
    if name == "get_overview":
        return Q.overview(snap)
    if name == "lookup_customer":
        r = Q.customer(snap, a.get("msisdn", "").strip())
        return r or {"error": "unknown customer token"}
    if name == "call_list":
        r = Q.call_list(snap, a.get("product"), _gov_name(store, a.get("governorate")), int(a.get("limit") or 10))
        return r
    if name == "sites_to_fix":
        return Q.fix_list(snap, _gov_name(store, a.get("governorate")), int(a.get("limit") or 10))
    if name == "segment_stats":
        return Q.segments(snap)
    if name == "governorate_stats":
        return Q.gov_detail(snap, _gov_name(store, a.get("governorate"))) or {"error": "unknown governorate"}
    if name == "site_stats":
        r = Q.site_detail(snap, a.get("site_code", "").strip(), store.cells)
        if r:
            r.pop("cells", None)
        return r or {"error": "unknown site code"}
    if name == "contact_reason_mix":
        return Q.typology_mix(snap, _gov_name(store, a.get("governorate")), a.get("site_code"))
    if name in ("value_at_risk_list", "network_impact"):
        g = _gov_name(store, a.get("governorate"))
        if g and g not in set(snap.govs.gov):   # a made-up scope would silently return nothing: say so instead
            return {"error": f"unknown governorate '{g}': leave it out for the whole country, or use a Tunisian governorate name"}
        if name == "network_impact":
            return impact.network_impact(snap, store, g, int(a.get("limit") or 5))
        r = impact.value_list(snap, store, a.get("product"), g, int(a.get("calls") or 100), 8)
        r.pop("curve", None)
        return r
    if name == "simulate_repair":
        return impact.whatif(snap, store, (a.get("site_code") or "").strip(), a.get("family"))
    if name == "campaign_status":
        ms = campaigns.list_all()
        return {"campaigns": [{"name": m["name"], "status": m["status"], "contacted": m["arms"]["contacted"], "holdout": m["arms"]["holdout"],
                               "measurement": m.get("measurement")} for m in ms[:5]],
                "source": {"files": ["data/campaigns"], "computation": "campaign records and, when outcomes exist, a two-group comparison"}}
    if name == "data_versions":
        return {k: {kk: vv for kk, vv in v.items() if kk != "path"} for k, v in snap.versions.items()}
    return {"error": f"unknown tool {name}"}


def _short(obj, n=12):
    """Trim long lists and round numbers before sending tool output to the model."""
    if isinstance(obj, dict):
        return {k: _short(v, n) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_short(v, n) for v in obj[:n]]
    if isinstance(obj, float):
        return round(obj, 3) if abs(obj) < 1 else round(obj, 1)
    return obj


def _pct(v):
    return None if v is None else f"{v * 100:.1f}%"


def for_model(name, out):
    """Unambiguous, human-unit field names for the LLM (the UI keeps the raw structures)."""
    if "error" in out:
        return out
    if name == "lookup_customer":
        q, ch = out["qoe"], out["churn"]
        return {
            "customer": out["msisdn"], "product": out["profile"].get("product"), "governorate": out["profile"].get("gov"),
            "tenure_months": out["profile"].get("tenure_months"),
            "october_churn_probability": _pct(ch.get("p")), "churn_status": ch.get("status"),
            "riskier_than_share_of_active_customers": _pct(ch.get("percentile")),
            "likely_next_contact_reasons": [{"code": r["code"], "label": r["label"], "probability": _pct(r.get("p"))}
                                            for r in out["next_contact"]["reasons"]],
            "next_contact_basis": out["next_contact"]["basis"],
            "reason_that_stands_out_for_this_customer": (lambda d: d and {"code": d["code"], "label": d["label"],
                "times_the_usual_rate": d.get("lift"), "probability": _pct(d.get("p"))})(out["next_contact"].get("distinctive")),
            "voice_qoe_score_0_to_100": q.get("linear") if q.get("evaluated") else "not evaluated (no voice calls)",
            "voice_qoe_main_driver": q.get("main_driver"), "voice_calls_observed": q.get("calls"),
            "voice_subscores_0_to_100": {d["name"]: d["score"] for d in out["qoe_drivers"]},
            "segments": out["segments"], "recommended_action": out["action"],
            "home_site": (out.get("home_site") or {}).get("site_code"), "source": out["source"],
        }
    if name == "segment_stats":
        return {"segments": [{"segment": s["name"], "customers_in_segment": s["size"],
                              "customers_with_churn_score": s["scored"],
                              "average_october_churn_probability": _pct(s.get("mean_p")),
                              "expected_churners": s.get("expected_churners"),
                              "risk_vs_all_scored_customers": None if s.get("lift_vs_all") is None else f"{s['lift_vs_all']:.1f}x",
                              "main_governorate": s.get("top_gov"), "recommended_action": s["action"]}
                             for s in out["segments"]], "source": out["source"]}
    if name == "call_list":
        return {"customers_scored_in_scope": out["total"], "expected_churners_in_this_list": out["expected_in_list"],
                "customers_to_call": [{"customer": r["msisdn"], "product": r["product"], "governorate": r["gov"],
                                       "october_churn_probability": _pct(r.get("p")),
                                       "last_contact_reason": r.get("reason_label"), "voice_qoe_0_to_100": r.get("qoe"),
                                       "action": r["action"]} for r in out["rows"]], "source": out["source"]}
    if name == "sites_to_fix":
        return {"ranking_formula": out["formula"],
                "sites": [{"site": r["site_code"], "town": r.get("ville"), "governorate": r.get("gov"),
                           "priority_0_to_100": None if r.get("priority") is None else round(r["priority"] * 100, 1),
                           "customers": r.get("customers"), "expected_churners": r.get("expected_churners"),
                           "customers_with_poor_voice_qoe": r.get("poor_qoe"), "incidents_last_30_days": r.get("inc_n_30d"),
                           "incident_minutes_last_30_days": r.get("inc_minutes_30d"), "top_contact_reason": r.get("top_reason")}
                          for r in out["rows"]], "source": out["source"]}
    if name == "value_at_risk_list":
        sm, a_ = out["summary"], out["assumptions"]
        if not sm:
            return {"result": "no customer has both a churn score and a known revenue in this scope", "source": out["source"]}
        return {
            "how_to_read": "This is a complete, valid result. Customers are ranked by churn probability x monthly revenue x months ahead.",
            "customers_ranked": out["customers_ranked"],
            "customers_not_ranked_because_their_revenue_is_not_in_the_data": out["excluded_no_value"],
            "note_on_unranked": "Maxbox revenue is not in the BSS, so Maxbox customers are not ranked unless a monthly value is entered; this is expected.",
            "number_of_calls": sm["calls"], "expected_churners_among_those_calls": round(sm["expected_churners"], 1),
            "assumed_save_rate_percent_is_an_assumption": round(a_["save_rate"] * 100, 1),
            "churners_kept_at_that_save_rate": round(sm["churners_saved"], 1),
            "months_ahead": a_["horizon_months"], "revenue_protected_in_bss_units": round(sm["revenue_protected"]),
            "extra_revenue_at_risk_reached_versus_ranking_by_churn_risk_alone": round(sm["extra_value_vs_risk_ranking"]),
            "top_customers": [{"customer": r["msisdn"], "product": r["product"], "governorate": r["gov"],
                               "october_churn_probability": _pct(r.get("p")), "monthly_revenue": r.get("monthly_value"),
                               "value_at_risk": r.get("value_at_risk")} for r in out["rows"]], "source": out["source"]}
    if name == "network_impact":
        if not out.get("available"):
            return {"result": out.get("reason")}
        n_, b_ = out["national"], out["benchmark"]
        pct = lambda x: f"{100 * x / max(n_['expected_churners'], 1e-9):.2f}% of expected churners"
        return {
            "high_risk_customers": n_["high_risk"], f"high_risk_customers_on_sites_with_qos_below_{out['degraded_below']:.0f}": n_["high_risk_exposed"],
            "sites_below_that_line": n_["sites_degraded"], "sites_scored": n_["sites_scored"], "sites_below_65_action_threshold": n_["sites_below_65"],
            "high_risk_customers_with_a_voice_qoe_score": n_["high_risk_qoe_known"],
            "note_on_qoe": "0 means voice QoE is NOT EVALUATED for them, not that none are affected.",
            "total_expected_churners": round(n_["expected_churners"]),
            "churners_avoided_if_every_site_weakest_kpi_family_were_repaired": {
                "number_of_customers": round(n_["avoided"], 1), "range": [round(n_["avoided_low"], 1), round(n_["avoided_high"], 1)], "as_share": pct(n_["avoided"])},
            "churners_avoided_if_all_sites_were_lifted_to_the_top_third_of_the_network": {
                "number_of_customers": round(b_["avoided"], 1), "range": [round(b_["avoided_low"], 1), round(b_["avoided_high"], 1)], "as_share": pct(b_["avoided"])},
            "association_with_churn_not_causation": {p: v["reading"] for p, v in out["effect"].items()},
            "best_sites_to_repair": [{"site": r["site_code"], "town": r["ville"], "qos": round(r["qos"], 1), "weakest_family": r["weakest_family"],
                                      "churners_avoided_number_of_customers": round(r["avoided"], 2), "range": [round(r["avoided_low"], 2), round(r["avoided_high"], 2)]}
                                     for r in out["rows"]], "source": out["source"]}
    if name == "simulate_repair":
        sc = out["scenario"]
        return {"site": out["site"], "family_repaired": sc["label"], "family_score_before": round(sc["before"]), "family_score_after": round(sc["after"]),
                "site_qos_before": round(sc["qos_before"], 1), "site_qos_after": round(sc["qos_after"], 1),
                "customers_at_risk_on_the_site": sc["customers_at_risk"], "customers_on_a_site_below_the_line_before": sc["customers_under_line_before"],
                "customers_on_a_site_below_the_line_after": sc["customers_under_line_after"], "the_line": sc["line"],
                "expected_churners_before": round(sc["expected_churners_before"], 2), "expected_churners_after": round(sc["expected_churners_after"], 2),
                "churners_avoided_number_of_customers": round(sc["avoided"], 2), "range": [round(sc["avoided_low"], 2), round(sc["avoided_high"], 2)],
                "note": out["note"], "source": out["source"]}
    if name == "campaign_status":
        def meas(m):
            if not m:
                return None
            return {"churn_rate_contacted_percent": round(100 * m["rate_contacted"], 2), "churn_rate_holdout_percent": round(100 * m["rate_holdout"], 2),
                    "reduction_in_percentage_points": round(100 * m["reduction"], 2),
                    "interval_95_percentage_points": [round(100 * m["ci95"][0], 2), round(100 * m["ci95"][1], 2)],
                    "distinguishable_from_chance": m["significant"], "churners_prevented_number_of_customers": round(m["churners_prevented"], 1)}
        return {"campaigns": [{"name": c["name"], "status": c["status"], "contacted": c["contacted"], "holdout": c["holdout"], "measurement": meas(c["measurement"])}
                              for c in out["campaigns"]] or "no campaign has been created yet", "source": out["source"]}
    return out


class Agent:
    def __init__(self, store):
        self.store = store
        self.model = os.environ.get("BEDROCK_MODEL_ID")
        self.region = os.environ.get("BEDROCK_REGION", "eu-north-1")
        self.client = None
        self.status = "fallback: BEDROCK_MODEL_ID not set"
        if self.model:
            try:
                import boto3
                sess = boto3.Session(profile_name=os.environ.get("AWS_PROFILE")) if os.environ.get("AWS_PROFILE") \
                    else boto3.Session()
                self.client = sess.client("bedrock-runtime", region_name=self.region)
                self.status = f"bedrock: {self.model} ({self.region})"
            except Exception as e:
                self.status = f"fallback: {e}"

    def info(self):
        return {"status": self.status, "llm": self.client is not None}

    def tool_config(self):
        return {"tools": [{"toolSpec": {"name": n, "description": d,
                                        "inputSchema": {"json": {"type": "object", "properties": p}}}}
                          for n, d, p in TOOLS]}

    def ask(self, messages):
        """messages: [{role: user|assistant, text}] -> {reply, tools: [{name, args, source}], mode}"""
        if self.client is not None:
            try:
                return self._ask_llm(messages)
            except Exception as e:
                out = self._fallback(messages[-1]["text"])
                out["note"] = f"Bedrock unavailable ({type(e).__name__}); answered by the built-in router."
                return out
        return self._fallback(messages[-1]["text"])

    def _ask_llm(self, messages):
        conv = [{"role": m["role"], "content": [{"text": m["text"]}]} for m in messages[-10:] if m.get("text")]
        used = []
        for _ in range(6):
            r = self.client.converse(modelId=self.model, system=[{"text": SYSTEM}], messages=conv,
                                     toolConfig=self.tool_config(), inferenceConfig={"maxTokens": 900, "temperature": 0.1})
            msg = r["output"]["message"]
            conv.append(msg)
            calls = [c["toolUse"] for c in msg["content"] if "toolUse" in c]
            if not calls:
                text = clean_reply("".join(c.get("text", "") for c in msg["content"]), used_tools=bool(used))
                return {"reply": text or "I could not find an answer in the app's data.", "tools": used, "mode": "bedrock"}
            results = []
            for c in calls:
                out = run_tool(self.store, c["name"], c.get("input"))
                used.append({"name": c["name"], "args": c.get("input"), "source": out.get("source")})
                results.append({"toolResult": {"toolUseId": c["toolUseId"],
                                               "content": [{"json": _short(for_model(c["name"], out))}]}})
            conv.append({"role": "user", "content": results})
        return {"reply": "I could not finish within the tool-call budget.", "tools": used, "mode": "bedrock"}

    # ------------------------------------------------------------------ deterministic fallback
    def _fallback(self, text):
        t = text.lower()
        snap = self.store.get()
        tok = re.search(r"MSI_[A-Z0-9]+", text)
        site = re.search(r"Z\d{2}_\d{4}", text)
        gov = next((g for g in snap.govs.gov if g.lower() in t or g.lower().replace("le ", "") in t.split()), None)

        def done(reply, name, args, out):
            return {"reply": reply + f"\nSource: {', '.join(out['source']['files'])} ({out['source']['computation']}).",
                    "tools": [{"name": name, "args": args, "source": out.get("source")}], "mode": "router"}
        if site and any(w in t for w in ["simulate", "simuler", "repair", "réparation", "what if", "what-if", "fix "]):
            o = run_tool(self.store, "simulate_repair", {"site_code": site.group(0)})
            if "error" in o:
                return {"reply": f"I cannot simulate this site: {o['error']}.", "tools": [], "mode": "router"}
            sc = o["scenario"]
            eff = ("no measurable network effect applies to its customers" if sc["avoided"] == 0 and sc["avoided_high"] == 0
                   else f"{sc['avoided']:.2f} fewer expected churners (range {sc['avoided_low']:.2f} to {sc['avoided_high']:.2f}, an association, not a proven cause)")
            return done(f"Repairing {sc['label'].lower()} at {site.group(0)} (from {sc['before']:.0f} to {sc['after']:.0f}) lifts its QoS from "
                        f"{sc['qos_before']:.1f} to {sc['qos_after']:.1f}; expected churners go from {sc['expected_churners_before']:.2f} to "
                        f"{sc['expected_churners_after']:.2f}: {eff}.", "simulate_repair", {"site_code": site.group(0)}, o)
        if tok:
            o = run_tool(self.store, "lookup_customer", {"msisdn": tok.group(0)})
            if "error" in o:
                return {"reply": "I don't know this customer token.", "tools": [], "mode": "router"}
            ch, q, nx = o["churn"], o["qoe"], o["next_contact"]["reasons"]
            p = f"{ch['p']:.1%}" if ch.get("p") is not None else ch["status"]
            reason = f"{nx[0]['code']} ({nx[0]['label']})" if nx else "none on record"
            qs = f"{q['linear']:.1f}/100 (main driver: {q['main_driver']})" if q.get("evaluated") else "not evaluated"
            return done(f"{tok.group(0)}: churn risk {p}; likely contact reason {reason}; voice QoE {qs}. "
                        f"Recommended: {o['action']['title']} - {o['action']['do']}.", "lookup_customer",
                        {"msisdn": tok.group(0)}, o)
        if site:
            o = run_tool(self.store, "site_stats", {"site_code": site.group(0)})
            if "error" in o:
                return {"reply": "I don't know this site code.", "tools": [], "mode": "router"}
            s = o["site"]
            return done(f"Site {s['site_code']} ({s.get('ville')}, {s.get('gov')}): {s['customers']:.0f} customers, "
                        f"{s['expected_churners']:.1f} expected churners, {s['poor_qoe']:.0f} with poor voice QoE, "
                        f"{s.get('inc_n_30d', 0):.0f} incidents in 30 days.", "site_stats", {"site_code": site.group(0)}, o)
        if any(w in t for w in ["holdout", "uplift", "tracker", "experiment"]):
            o = run_tool(self.store, "campaign_status", {})
            if not o["campaigns"]:
                return done("No campaign with a holdout group has been created yet, so no uplift can be reported.", "campaign_status", {}, o)
            lines = "\n".join(f"- {c['name']}: {c['status']}, {c['contacted']} contacted, {c['holdout']} holdout"
                               + (f", churn reduced by {c['measurement']['reduction'] * 100:.2f} points (95% interval {c['measurement']['ci95'][0] * 100:.2f} to {c['measurement']['ci95'][1] * 100:.2f})"
                                  if c.get("measurement") else ", no outcomes yet") for c in o["campaigns"])
            return done(f"Campaigns with a holdout group:\n{lines}", "campaign_status", {}, o)
        if any(w in t for w in ["value", "revenue", "valeur", "budget", "worth"]):
            calls = next((int(x) for x in re.findall(r"\b(\d{2,6})\b", text)), 100)
            o = run_tool(self.store, "value_at_risk_list", {"calls": calls, "governorate": gov})
            s_ = o["summary"]
            if not s_:
                return done("No customer has both a churn score and a known revenue in this scope.", "value_at_risk_list", {"calls": calls}, o)
            miss = f" {sum(o['excluded_no_value'].values())} customers (Maxbox: revenue not in the BSS) are not ranked." if o["excluded_no_value"] else ""
            return done(f"Calling the {s_['calls']} customers with the highest value at risk{' in ' + gov if gov else ''}: {s_['expected_churners']:.0f} expected churners, "
                        f"{s_['churners_saved']:.1f} kept at an assumed {o['assumptions']['save_rate']:.0%} save rate, about {s_['revenue_protected']:.0f} revenue protected "
                        f"over {o['assumptions']['horizon_months']:.0f} months (BSS units), {s_['extra_value_vs_risk_ranking']:.0f} more than ranking by churn risk alone.{miss}",
                        "value_at_risk_list", {"calls": calls}, o)
        if any(w in t for w in ["qos", "degraded", "dégrad", "network impact", "attributable"]):
            o = run_tool(self.store, "network_impact", {"governorate": gov, "limit": 3})
            if not o.get("available"):
                return {"reply": o.get("reason", "Network quality is not available."), "tools": [], "mode": "router"}
            n_ = o["national"]
            lines = "\n".join(f"- {r['site_code']} ({r.get('ville')}): QoS {r['qos']:.1f}, {r['avoided']:.2f} churners avoided by repairing {r['weakest_family']} (range {r['avoided_low']:.2f} to {r['avoided_high']:.2f})" for r in o["rows"])
            return done(f"{n_['high_risk_exposed']} of {n_['high_risk']} high-risk customers live on a site with QoS below {o['degraded_below']:.0f}; "
                        f"repairing every site's weakest family would avoid about {n_['avoided']:.1f} of {n_['expected_churners']:.0f} expected churners "
                        f"(range {n_['avoided_low']:.1f} to {n_['avoided_high']:.1f}). Best repairs:\n{lines}", "network_impact", {"governorate": gov}, o)
        if any(w in t for w in ["call", "appeler", "rappeler", "who"]):
            o = run_tool(self.store, "call_list", {"governorate": gov, "limit": 5})
            lines = "\n".join(f"- {r['msisdn']}: {r['p']:.0%} churn risk, {r['action'].lower()}" for r in o["rows"])
            return done(f"Call first{' in ' + gov if gov else ''} ({o['total']} customers scored; these 5 account for "
                        f"{o['expected_in_list']:.1f} expected churners):\n{lines}",
                        "call_list", {"governorate": gov, "limit": 5}, o)
        if any(w in t for w in ["fix", "site", "réparer", "reparer", "network", "réseau"]):
            o = run_tool(self.store, "sites_to_fix", {"governorate": gov, "limit": 5})
            lines = "\n".join(f"- {r['site_code']} ({r.get('ville')}): {r['expected_churners']:.1f} expected churners, "
                               f"{r['poor_qoe']:.0f} customers with poor voice QoE, {r['inc_n_30d']:.0f} incidents in 30 days"
                               for r in o["rows"])
            return done(f"Sites to fix first{' in ' + gov if gov else ''}:\n{lines}\nRanking: {o['formula']}.",
                        "sites_to_fix", {"governorate": gov}, o)
        if any(w in t for w in ["segment", "target", "cibler", "marketing", "campaign", "campagne"]):
            o = run_tool(self.store, "segment_stats", {})
            lines = "\n".join(f"- {s['name']}: {s['size']} customers, "
                               + (f"{s['mean_p']:.1%} average churn risk, {s['expected_churners']:.1f} expected churners. "
                                  if s.get('mean_p') is not None else "no churn score. ") + f"Action: {s['action']}."
                               for s in o["segments"])
            return done(f"Segments to target:\n{lines}", "segment_stats", {}, o)
        if any(w in t for w in ["reason", "typolog", "motif", "why", "pourquoi", "complain", "réclamation"]):
            o = run_tool(self.store, "contact_reason_mix", {"governorate": gov})
            lines = "\n".join(f"- {r['label']} ({r['code']}): {r['share']:.0%}" for r in o["top"][:5])
            return done(f"Top contact reasons for {o['scope']} ({o['contacts']} contacts):\n{lines}",
                        "contact_reason_mix", {"governorate": gov}, o)
        if gov:
            o = run_tool(self.store, "governorate_stats", {"governorate": gov})
            g = o["gov"]
            return done(f"{gov}: {g['customers']:.0f} customers, {g['expected_churners']:.1f} expected churners, "
                        f"mean voice QoE {g['mean_qoe']:.1f}, {g['poor_qoe']:.0f} customers with poor QoE, "
                        f"{g.get('inc_n_30d', 0):.0f} incidents in 30 days.", "governorate_stats", {"governorate": gov}, o)
        o = run_tool(self.store, "get_overview", {})
        ch = o["churn"]
        return done(f"Overview: {o['customers']} customers on {o['sites']} sites. {ch['expected_churners']:.0f} expected "
                    f"October churners among {ch['risk_set']} at-risk customers (mobile {ch['mean_p_mobile']:.1%}, "
                    f"Maxbox {ch['mean_p_maxbox']:.1%}). {o['qoe']['poor']} customers have poor voice QoE. "
                    f"Ask me about a customer token, a site, a governorate, who to call or which sites to fix.",
                    "get_overview", {}, o)
