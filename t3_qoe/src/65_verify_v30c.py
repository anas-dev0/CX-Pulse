"""Verify v30c: rebuild into a temp dir with 64_v30.py, compare byte for byte, then describe the file and its blocks."""
import sys, os, filecmp, numpy as np, pandas as pd
os.makedirs("/tmp/t3v", exist_ok=True); sys.argv = ["64_v30.py", "/tmp/t3v"]
exec(open("/home/ubuntu/t3_qoe/src/64_v30.py").read())
F = "t3_v30c_repro_trend05_voice15.csv"; sub = pd.read_csv(f"{Q}/submissions/{F}")
print("\n(1) REBUILD byte-identical to submitted file:", filecmp.cmp(f"/tmp/t3v/{F}", f"{Q}/submissions/{F}", shallow=False))
x = sub.score.values
print(f"(2) FILE rows {len(sub)}, unique {sub.msisdn.is_unique}, order = customer list {(sub.msisdn.values == cust.msisdn.values).all()}, NaN {sub.score.isna().sum()}, range {x.min():.3f}-{x.max():.3f}")
dorm = np.zeros(len(cust))
for p, m in (("mobile", mob), ("maxbox", ~mob)):
    B, K = load(p); d = feats(p, 202610, 202611, B, K)
    r = (d.state.str[1] == "0") if p == "mobile" else d.state.str[0].isin(["s", "d"])
    dorm[m] = pd.Series(r.astype(float).values, index=d.msisdn).reindex(cust.msisdn[m]).fillna(0).values
    print(f"   {p}: n {m.sum()}, mean {x[m].mean():.1f}, q10/q25/q50/q75/q90 {np.percentile(x[m], [10, 25, 50, 75, 90]).round(1)}, distinct {len(np.unique(x[m]))}, mode ties {pd.Series(x[m]).value_counts().iloc[0]}, in Oct BSS {len(d)}")
dm = dorm == 1
print(f"   dormant {int(dm.sum())} ({dm.mean():.1%}) mean {x[dm].mean():.1f} | active {int((~dm).sum())} mean {x[~dm].mean():.1f} | voice-evaluated {int(ev.sum())} | never-called {int(never.sum())}")
print(f"   score below 50: {(x < 50).mean():.1%} | scores of voice-evaluated active mobile q10/q50/q90 {np.percentile(x[ev & ~dm & mob], [10, 50, 90]).round(1)}")
L = P["table"] + 1.5 * zv - 0.5 * P["hist"] + 0.5 * P["trend"] - never
print("(3) BLOCK SHARE of the logit variance (cov share) and sd:")
for nm, mk in (("mobile", mob), ("maxbox", ~mob), ("active mobile", mob & ~dm)):
    c = {"state": P["table"][mk], "voice x1.5": 1.5 * zv[mk], "history -0.5": -0.5 * P["hist"][mk], "trend +0.5": 0.5 * P["trend"][mk], "never -1": -never[mk]}
    print(f"   {nm}: " + ", ".join(f"{k} sd {v.std():.2f} ({np.cov(v, L[mk])[0, 1] / L[mk].var():.0%})" for k, v in c.items()))
O = {k: pd.read_csv(f"{Q}/submissions/{f}").score.values for k, f in (("v23", "t3_v23_late_k30_earlyfallback.csv"), ("v29a", "t3_v29a_v27c_never1.csv"), ("v30a", "t3_v30a_repro_v29a.csv"))}
O["t3i 0.634"] = pd.read_csv("submissions/t3i_v01_never1_convex.csv").set_index("msisdn").score.reindex(cust.msisdn).values
print("(4) CORRELATION with other files:", {k: round(float(np.corrcoef(x, v)[0, 1]), 4) for k, v in O.items()})
print("(5) INPUT MONTHS: BSS rows used", sorted(set(B.month))[-6:], "| features read at A=202610; table pairs 202607->08, 08->09, 09->10")
