"""Rebuild the final T1 submission (sub_06) from the saved test predictions: equal-weight average of the rank-normalised scores of
lgb_v1, xgb_v1, cat_v4 and (ax_v1 + ax_v2, averaged as ONE member). Customers outside the October risk set get -1 (bottom).
usage: python t1/64_rebuild_sub06.py [out.csv]   (run from ~/t1_churn; needs out/test_<member>.parquet)"""
import sys, pandas as pd
MEMBERS = ["lgb_v1", "xgb_v1", "cat_v4", "ax_v1+ax_v2"]
def member(n):  # 'a+b' = rank-average of several runs as one member
    parts = [pd.read_parquet(f"out/test_{x}.parquet").set_index("msisdn").score.rank(pct=True) for x in n.split("+")]
    return sum(parts) / len(parts)
blend = pd.concat([member(n) for n in MEMBERS], axis=1).mean(axis=1)
test = pd.read_csv("data/test.csv")
sub = pd.DataFrame({"msisdn": test.msisdn, "score": test.msisdn.map(blend).fillna(-1.0).round(6)})
assert len(sub) == 47750 and sub.msisdn.is_unique and sub.score.notna().all()
sub.to_csv(sys.argv[1] if len(sys.argv) > 1 else "out/sub_06_rebuilt.csv", index=False)
print("wrote", len(sub), "rows; in risk set:", int((sub.score > -1).sum()))
