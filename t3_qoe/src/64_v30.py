"""v30: reproducible version of v29a + past-month-chosen trend weight.
Fixes: (a) deterministic pairs (rows sorted by msisdn before the seeded shuffle; DuckDB row order varies run to run),
       (b) rare states (< 30 pairs in Jul-Oct) back off to the coarse state (mobile: status+flag now; Maxbox: status now).
L = stay table + w_v x voice QoE - 0.5 x churn history + w_t x usage trend - 1 x never-called; score = 100/(1+e^-L)
  v30a: w_v 1, w_t 0.3 (= v29a, reproducible)   v30b: w_t 0.5 (best on held-out months, both products)
  v30c: v30b + w_v 1.5 (voice carries only ~3% of the spread)
Run twice from ~/t3_qoe_v2: second run must give identical files."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
exec(open("/home/ubuntu/t3_qoe/src/09_bss_feats_teammate.py").read().split("if __name__")[0])
from scipy.stats import pearsonr, spearmanr
Q = "/home/ubuntu/t3_qoe"; OUTDIR = sys.argv[1] if len(sys.argv) > 1 else f"{Q}/submissions"; MIN = 30
_matched = matched
def mdet(d): return _matched(d.sort_values("msisdn").reset_index(drop=True))
def coarse(s, p): return s.str[:2] if p == "mobile" else s.str[0]
def table(tr, p):
    g = tr.groupby("state").y.agg(["sum", "count"]); gc = tr.assign(c=coarse(tr.state, p)).groupby("c").y.agg(["sum", "count"])
    st = (g["count"] - g["sum"] + 1) / (g["count"] + 2); sc = (gc["count"] - gc["sum"] + 1) / (gc["count"] + 2)
    def look(states):
        q = states.map(st.where(g["count"] >= MIN)); q = q.fillna(coarse(states, p).map(sc.where(gc["count"] >= MIN))); return np.log(q.fillna(.5) / (1 - q.fillna(.5))).astype(float)
    return look, int((g["count"] < MIN).sum())
cust = pd.read_parquet(f"{D}/t3_customers.parquet")[["msisdn"]]
prod = pd.read_parquet(f"{Q}/data/features.parquet", columns=["msisdn", "product"]).set_index("msisdn")["product"].reindex(cust.msisdn).values
mob = prod == "mobile"
v23 = pd.read_csv(f"{Q}/submissions/t3_v23_late_k30_earlyfallback.csv").set_index("msisdn").score.reindex(cust.msisdn).values
ev = pd.read_parquet(f"{Q}/data/t3_v23_voice_customer.parquet").set_index("msisdn").evaluated.reindex(cust.msisdn).values.astype(bool)
zv = np.zeros(len(cust)); zv[ev] = (v23[ev] - v23[ev].mean()) / v23[ev].std()
P = {k: np.zeros(len(cust)) for k in ("table", "hist", "trend")}
for p, m in (("mobile", mob), ("maxbox", ~mob)):
    B, K = load(p); B = B.sort_values(["msisdn", "month"]).reset_index(drop=True); tc = "f_in" if p == "mobile" else "f_dat"
    # held-out check: raw vs pooled table, same hand weights (h 0.5, t 0.5)
    for A, T, fit in ((202608, 202609, ((202606, 202607), (202607, 202608))), (202609, 202610, ((202607, 202608), (202608, 202609)))):
        f_ = pd.concat([mdet(feats(p, a, t, B, K)) for a, t in fit]); va = mdet(feats(p, A, T, B, K)); y = va.y.astype(float).values
        look, nr = table(f_, p); g = f_.groupby("state").y.agg(["sum", "count"]); raw = va.state.map((g["count"] - g["sum"] + 1) / (g["count"] + 2)).fillna(.5)
        z = lambda c: ((va[c] - f_[c].mean()) / f_[c].std()).fillna(0).clip(-4, 4).values
        rest = -0.5 * z("f_churn_prev5") + 0.5 * z(tc)
        print(f"  {p} {A}->{T}: raw table P {-pearsonr(np.log(raw / (1 - raw)) + rest, y)[0]:.4f} | pooled ({nr} rare states) P {-pearsonr(look(va.state) + rest, y)[0]:.4f}")
    tr = pd.concat([mdet(feats(p, a, t, B, K)) for a, t in ((202607, 202608), (202608, 202609), (202609, 202610))])
    look, nr = table(tr, p); d = feats(p, 202610, 202611, B, K)
    zz = lambda c: ((d[c] - tr[c].mean()) / tr[c].std()).fillna(0).clip(-4, 4)
    for k, v in (("table", look(d.state)), ("hist", zz("f_churn_prev5")), ("trend", zz(tc))):
        P[k][m] = pd.Series(np.asarray(v, float), index=d.msisdn).reindex(cust.msisdn[m]).fillna(0).values
    print(f"{p}: {len(tr)//2} training pairs, {nr} rare states pooled")
vd = pd.read_parquet(f"{Q}/data/voice_daily.parquet"); vd["day"] = pd.to_datetime(vd.day)
w = vd[(vd.day >= "2026-11-26") & (vd.day <= "2026-12-09")].groupby("msisdn")[["calls", "mt_ok"]].sum().reindex(cust.msisdn).fillna(0)
never = (mob & (w.calls.values > 0) & (w.mt_ok.values == 0)).astype(float)
ref = pd.read_csv(f"{Q}/submissions/t3_v29a_v27c_never1.csv").score.values
for nm, wv, wt in (("t3_v30a_repro_v29a", 1.0, .3), ("t3_v30b_repro_trend05", 1.0, .5), ("t3_v30c_repro_trend05_voice15", 1.5, .5)):
    L = P["table"] + wv * zv - 0.5 * P["hist"] + wt * P["trend"] - never
    s = (100 / (1 + np.exp(-L))).round(4); o = pd.DataFrame({"msisdn": cust.msisdn, "score": s})
    assert len(o) == 109465 and o.msisdn.is_unique and o.score.notna().all() and o.score.between(0, 100).all(); o.to_csv(f"{OUTDIR}/{nm}.csv", index=False)
    print(f"{nm:32s} corr with v29a {np.corrcoef(s, ref)[0, 1]:.4f} | mean {s.mean():.1f}")
