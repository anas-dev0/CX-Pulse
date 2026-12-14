"""Self-check of the value / impact / campaign logic against independent recomputations and simulations with a known
answer. Aggregates only, nothing is printed per customer.   usage: python scripts/selfcheck.py [--demo]"""
import os
import sys
import tempfile
import time
from pathlib import Path

if "--demo" in sys.argv:
    os.environ["CXP_DEMO"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import campaigns  # noqa: E402
import impact  # noqa: E402
import qos_spec as S  # noqa: E402
from store import Store  # noqa: E402

ok = []


def check(name, cond, detail=""):
    assert cond, f"FAILED: {name} {detail}"
    ok.append(name)


store = Store()
snap = store.get()

# ---------------------------------------------------------------------------------------- 1. value at risk
v = impact.value_list(snap, store, budget=500)
rows = v["rows"]
check("value is never negative", (snap.cust.rev_3m.dropna() >= 0).all())
check("value list is sorted by value at risk", all(a["value_at_risk"] >= b["value_at_risk"] - 1e-9 for a, b in zip(rows, rows[1:])))
check("no Maxbox ranked without a Maxbox value", all(r["product"] == "mobile" for r in rows) and v["maxbox_value_missing"])
check("Maxbox customers are reported as excluded, not valued at 0", v["excluded_no_value"].get("maxbox", 0) > 0)
c = snap.cust[snap.cust.churn_p.notna() & snap.cust.rev_3m.notna()]
var = (c.churn_p * c.rev_3m * 6).sort_values(ascending=False)
check("budget summary = independent top-N sum", abs(v["summary"]["value_at_risk"] - var.iloc[:500].sum()) < 1e-6 * max(1, var.iloc[:500].sum()))
check("expected churners = sum of p of the same N", abs(v["summary"]["expected_churners"] - c.churn_p.reindex(var.index[:500]).sum()) < 1e-4)  # API rounds to 5 decimals
check("saved = save rate x expected", abs(v["summary"]["churners_saved"] - 0.10 * v["summary"]["expected_churners"]) < 1e-4)
cu = v["curve"]
check("curve is monotone and starts at 0", cu["value_at_risk"][0] == 0 and all(a <= b + 1e-9 for a, b in zip(cu["value_at_risk"], cu["value_at_risk"][1:])))
check("ranking by value never captures less value than ranking by risk",
      all(a >= b - 1e-9 for a, b in zip(cu["value_at_risk"], cu["value_at_risk_if_ranked_by_risk"])))
v2 = impact.value_list(snap, store, budget=500, maxbox_monthly_value=5.0)
check("entering a Maxbox value includes Maxbox", v2["customers_ranked"] > v["customers_ranked"] and not v2["maxbox_value_missing"])
v3 = impact.value_list(snap, store, budget=500, contact_cost=2.0, save_rate=0.2, horizon_months=3)
check("cost and net", v3["summary"]["cost"] == 1000.0 and abs(v3["summary"]["net"] - (v3["summary"]["revenue_protected"] - 1000.0)) < 1e-3)
check("a product filter stays inside the product", all(r["product"] == "mobile" for r in impact.value_list(snap, store, product="mobile")["rows"]))

# ---------------------------------------------------------------------------------------- 2. network impact
t = impact.impact_table(snap, store)
n = impact.network_impact(snap, store, limit=50)
check("impact available", n["available"])
check("national avoided = sum over sites", abs(n["national"]["avoided"] - t.avoided.sum()) < 1e-4)
check("interval brackets the point estimate", ((t.avoided_low - 1e-9 <= t.avoided) & (t.avoided <= t.avoided_high + 1e-9)).all())
check("avoided is never negative (repair cannot add churn)", (t.avoided >= -1e-9).all())
check("exposed never exceeds high-risk", (t.high_risk_exposed <= t.high_risk).all() and
      (t.high_risk_exposed >= t.high_risk_under_degraded_qos).all() and (t.high_risk_exposed >= t.high_risk_poor_qoe).all())
bm = n["benchmark"]
check("benchmark scenario is at least as big as the weakest-family repair, with ordered bounds",
      bm["avoided"] >= n["national"]["avoided"] - 1e-6 and bm["avoided_low"] <= bm["avoided"] <= bm["avoided_high"] + 1e-9, str(bm))
check("QoE coverage is reported", "high_risk_qoe_known" in n["national"] and n["national"]["high_risk_qoe_known"] <= n["national"]["high_risk"])
check("high-risk customers are the top decile", abs(t.high_risk.sum() / t.customers.sum() - 0.10) < 0.01)
check("rows ranked by avoided churners", all(a["avoided"] >= b["avoided"] - 1e-9 for a, b in zip(n["rows"], n["rows"][1:])))
check("customers in the table = at-risk customers with a home site",
      t.customers.sum() == (snap.cust.churn_p.notna() & snap.cust.home_site.notna()
                            & snap.cust.home_site.isin(snap.sites.site_code)).sum())
# a mobile-only effect is not applied when the interval contains zero
for prod, a in (store.assoc or {}).get("products", {}).items():
    if prod in ("mobile", "maxbox"):
        b, lo, hi, used = impact._beta(store, prod)
        check(f"{prod}: effect used only if its 95% interval is below zero", used == (a["ci95"][1] < 0) and (used or b == 0.0))

# ---------------------------------------------------------------------------------------- 3. what-if
best = n["rows"][0]["site_code"]
w = impact.whatif(snap, store, best)
sc = w["scenario"]
check("repair never lowers QoS", sc["qos_after"] >= sc["qos_before"] - 1e-9 and sc["after"] >= sc["before"] - 1e-9)
check("what-if default = weakest family", sc["family"] == S.weakest({x["family"]: x["score"] for x in w["families"]})[0])
check("what-if agrees with the impact table",
      abs(sc["avoided"] - float(t.set_index("site_code").loc[best, "avoided"])) < 1e-4)
check("expected churners after = before - avoided", abs(sc["expected_churners_after"] - (sc["expected_churners_before"] - sc["avoided"])) < 1e-4)
check("alternatives sorted, all families covered", len(w["alternatives"]) == len(w["families"]) and
      all(a["avoided"] >= b["avoided"] - 1e-9 for a, b in zip(w["alternatives"], w["alternatives"][1:])))
check("customers under the line can only fall", sc["customers_under_line_after"] <= sc["customers_under_line_before"])
w0 = impact.whatif(snap, store, best, target=0)
check("a target of 0 changes nothing", abs(w0["scenario"]["avoided"]) < 1e-9 and w0["scenario"]["qos_after"] == w0["scenario"]["qos_before"])
check("unknown site is an error", "error" in impact.whatif(snap, store, "Z99_9999"))
mob_only = t[(t.maxbox == 0) & (t.customers > 0)]
if len(mob_only) and not impact._beta(store, "mobile")[3]:
    check("mobile-only site: point estimate 0 when no mobile effect is measurable",
          impact.whatif(snap, store, mob_only.iloc[0].site_code)["scenario"]["avoided"] == 0)

# ---------------------------------------------------------------------------------------- 4. campaigns
tmp = Path(tempfile.mkdtemp())
campaigns.DIR, campaigns.EXPORTS = tmp / "campaigns", tmp / "exports"
campaigns.OUTCOMES_DEFAULT = str(tmp / "outcomes" / "outcomes_*.csv")
pv = campaigns.preview(snap, store, n=1000, holdout_pct=20)
check("preview sizes", pv["customers"] == 1000 and pv["holdout"] == 200 and pv["contacted"] == 800)
check("bigger holdout, smaller detectable effect (until balanced)", campaigns.mde(0.05, 500, 500) < campaigns.mde(0.05, 900, 100))
m1 = campaigns.create(snap, store, "t1", 1000, 20)
a1 = pd.read_parquet(campaigns.DIR / f"{m1['id']}_assign.parquet")
check("exact holdout size", (a1.arm == "holdout").sum() == 200 and a1.msisdn.is_unique)
check("assignment is reproducible from the id", set(sorted(a1.msisdn, key=lambda x: campaigns._hash_u(m1["id"], x))[:200]) == set(a1[a1.arm == "holdout"].msisdn))
check("arms are balanced on baseline risk", abs(m1["balance"]["standardised_difference"]) < 0.25, str(m1["balance"]))
check("export files exist and the holdout list has no churn score", (campaigns.EXPORTS / f"{m1['id']}_holdout_do_not_contact.csv").exists()
      and list(pd.read_csv(campaigns.EXPORTS / f"{m1['id']}_holdout_do_not_contact.csv").columns) == ["msisdn"])
time.sleep(1.1)
m2 = campaigns.create(snap, store, "t2", 1000, 20)
a2 = pd.read_parquet(campaigns.DIR / f"{m2['id']}_assign.parquet")
check("a customer is never in two open campaigns", not (set(a1.msisdn) & set(a2.msisdn)))
check("no outcomes yet: no uplift is invented", campaigns.measure(m1["id"])["measurement"] is None and campaigns.get(m1["id"])["status"] == "awaiting outcomes")
# outcomes with a KNOWN effect: contacted customers are saved with probability 30 % of their would-be churn
rng = np.random.default_rng(3)
p = a1.churn_p.clip(0, 1).to_numpy()
would = rng.random(len(a1)) < p
saved = rng.random(len(a1)) < 0.30
churned = np.where((a1.arm == "contacted").to_numpy() & saved, False, would).astype(int)
(campaigns.DIR.parent / "outcomes").mkdir(parents=True)
pd.DataFrame({"msisdn": a1.msisdn, "churned": churned}).to_csv(campaigns.DIR.parent / "outcomes" / "outcomes_x.csv", index=False)
mm = campaigns.measure(m1["id"])["measurement"]
check("measurement reads the outcome file", mm["customers_measured"] == 1000 and mm["outcome_coverage"] == 1.0)
check("measured status stored", campaigns.get(m1["id"])["status"] == "measured" and campaigns.measured_save_rate()["campaign"] == m1["id"])
# estimator calibration on repeated simulated campaigns
sim = np.random.default_rng(11)
cover = signif_null = signif_mde = 0
reps, n_t, n_h, p0 = 3000, 4000, 1000, 0.08
d_mde = campaigns.mde(p0, n_t, n_h)
for _ in range(reps):
    x_t, x_h = sim.binomial(n_t, p0 - d_mde), sim.binomial(n_h, p0)       # true reduction = MDE
    r = campaigns.uplift(x_t, n_t, x_h, n_h)
    cover += r["ci95"][0] <= d_mde <= r["ci95"][1]
    signif_mde += r["p_value"] < 0.05
    r0 = campaigns.uplift(sim.binomial(n_t, p0), n_t, sim.binomial(n_h, p0), n_h)
    signif_null += r0["p_value"] < 0.05
check("95% interval covers the true effect about 95% of the time", 0.935 <= cover / reps <= 0.965, f"{cover / reps:.3f}")
check("no-effect campaigns are called significant about 5% of the time", 0.035 <= signif_null / reps <= 0.065, f"{signif_null / reps:.3f}")
check("at the minimum detectable effect, power is at least 80% (formula is slightly conservative)", 0.80 <= signif_mde / reps <= 0.92, f"{signif_mde / reps:.3f}")
check("uplift arithmetic", abs(campaigns.uplift(50, 1000, 100, 1000)["reduction"] - 0.05) < 1e-12 and
      abs(campaigns.uplift(50, 1000, 100, 1000)["save_rate"] - 0.5) < 1e-12)
check("tiny samples carry a warning", "warning" in campaigns.uplift(1, 50, 2, 50))

print(f"{len(ok)} checks passed" + (" (demo data)" if "--demo" in sys.argv else " (real data)"))
