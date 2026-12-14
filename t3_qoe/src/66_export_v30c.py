"""Export the v30c handover tables to out/handover (same column names T4 already reads, plus the v30c blocks).
Run from ~/t3_qoe. Rebuilds v30c with 64_v30.py into a temp dir and asserts it equals the submitted file."""
import sys, os, numpy as np, pandas as pd
os.makedirs("/tmp/t3x", exist_ok=True); sys.argv = ["64_v30.py", "/tmp/t3x"]
exec(open("/home/ubuntu/t3_qoe/src/64_v30.py").read())
F = "t3_v30c_repro_trend05_voice15.csv"
sub = pd.read_csv(f"{Q}/submissions/{F}"); new = pd.read_csv(f"/tmp/t3x/{F}")
assert (sub.msisdn == new.msisdn).all() and (sub.score == new.score).all(), "rebuild differs from submitted v30c"
WV, WT = 1.5, 0.5
B_ = {k: P[k].copy() for k in P}
blk = pd.DataFrame({"blk_state": P["table"], "blk_voice": WV * zv, "blk_history": -0.5 * P["hist"], "blk_trend": WT * P["trend"], "blk_never": -never})
L = blk.sum(1).values; s = 100 / (1 + np.exp(-L))
assert np.abs(s.round(4) - sub.score.values).max() < 1e-9
# per-customer context: state code, dormant flag, raw history and trend, BSS presence
ctx = []
for p in ("mobile", "maxbox"):
    Bp, Kp = load(p); d = feats(p, 202610, 202611, Bp, Kp); tc = "f_in" if p == "mobile" else "f_dat"
    dorm = (d.state.str[1] == "0") if p == "mobile" else d.state.str[0].isin(["s", "d"])
    ctx.append(pd.DataFrame({"msisdn": d.msisdn, "line_state": d.state, "inactive_line": dorm.values, "churn_prev5": d.f_churn_prev5, "usage_trend_log": d[tc]}))
ctx = pd.concat(ctx).drop_duplicates("msisdn").set_index("msisdn").reindex(cust.msisdn)
old = pd.read_parquet(f"{Q}/data/t3_v23_voice_customer.parquet").set_index("msisdn").reindex(cust.msisdn)
in_bss = ctx.line_state.notna().values
inactive = ctx.inactive_line.fillna(False).astype(bool).values
evaluated = in_bss & ~inactive
status = np.where(~in_bss, "no_bss_record", np.where(inactive, "inactive_line", "evaluated"))
pct = pd.Series(s[evaluated]).rank(pct=True).values * 100
linear = np.full(len(s), np.nan); linear[evaluated] = pct                      # percentile among evaluated (50 = median, <=25 = worst quarter)
lab = {"blk_state": "line_state", "blk_voice": "voice", "blk_history": "history", "blk_trend": "usage_trend", "blk_never": "never_called"}
ref = blk[evaluated].groupby(prod[evaluated]).mean().reindex(prod).values
dev = blk - ref                                                                  # drag relative to active customers of the same product
driver = np.where(dev.min(axis=1).values < 0, dev.idxmin(axis=1).map(lab).values, "none")
out = pd.DataFrame({"msisdn": cust.msisdn.values, "product": prod, "qoe_score": s.round(4), "qoe_score_linear": linear.round(3),
    "evaluated": evaluated, "eval_status": status, "confidence": old.confidence.values, "calls": old.calls.fillna(0).astype(int).values,
    "window": old.window.values, "home_site": old.home_site.values, "governorate": old.governorate.values,
    "voice_evaluated": ev, "sub_received": old.sub_received.values, "sub_netfail": old.sub_netfail.values,
    "rate_received": old.rate_received.values, "rate_netfail": old.rate_netfail.values, "never_called": never.astype(bool),
    "line_state": ctx.line_state.values, "churn_prev5": ctx.churn_prev5.values, "usage_trend_log": ctx.usage_trend_log.values,
    **{c: blk[c].round(4).values for c in blk}, "logit": L.round(4), "main_driver": driver})
assert len(out) == 109465 and out.msisdn.is_unique and (out.qoe_score.values == sub.score.values).all()
def agg(key):
    e = out[out.evaluated]; g = e.groupby(key)
    t = pd.DataFrame({"customers": out.groupby(key).size(), "customers_evaluated": g.size(), "share_inactive": out.groupby(key).eval_status.apply(lambda x: (x == "inactive_line").mean()),
        "mean_qoe_score": g.qoe_score.mean(), "mean_qoe_score_linear": g.qoe_score_linear.mean(), "share_worst_quarter": g.qoe_score_linear.apply(lambda x: (x <= 25).mean()),
        "mean_sub_received": g.sub_received.mean(), "mean_sub_netfail": g.sub_netfail.mean(), "mean_blk_voice": g.blk_voice.mean(), "mean_blk_state": g.blk_state.mean()})
    return t.reset_index()
os.makedirs(f"{Q}/out/handover", exist_ok=True)
out.to_parquet(f"{Q}/out/handover/t3_scores_customer.parquet", index=False)
agg("home_site").to_parquet(f"{Q}/out/handover/t3_scores_site.parquet", index=False)
agg("governorate").to_parquet(f"{Q}/out/handover/t3_scores_gov.parquet", index=False)
print("customers", len(out), "| status", out.eval_status.value_counts().to_dict(), "| voice-evaluated", int(ev.sum()))
print("main_driver among evaluated", out[out.evaluated].main_driver.value_counts().to_dict())
print("worst-quarter threshold: qoe_score_linear <= 25 (qoe_score <=", round(float(np.percentile(s[evaluated], 25)), 2), ")")
print("sites", out.home_site.nunique(), "| governorates", out.governorate.nunique(), "| columns", list(out.columns))
os.system("rm -rf /tmp/t3x")
