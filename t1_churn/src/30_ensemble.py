"""Rank ensemble of the OOF predictions; weights by coordinate ascent on OOF AP (non-negative, coarse grid to limit
overfitting), then writes the submission. usage: python t1/30_ensemble.py model1 model2 ..."""
import sys, numpy as np, pandas as pd
from scipy.stats import rankdata
from common import full_eval

names = sys.argv[1:]
def member(n, kind):
    """'a+b+c' = rank-average of several runs (seeds) as one ensemble member."""
    col = "oof" if kind == "oof" else "score"
    parts = [pd.read_parquet(f"out/{kind}_{x}.parquet").set_index("msisdn")[col] for x in n.split("+")]
    return sum(p.rank(pct=True) for p in parts).rename(n) / len(parts)
oof = pd.concat([member(n, "oof") for n in names], axis=1)
tst = pd.concat([member(n, "test") for n in names], axis=1)
assert oof.notna().all().all() and tst.notna().all().all(), "models cover different customers"
R = oof.apply(lambda s: rankdata(s) / len(s)); RT = tst.apply(lambda s: rankdata(s) / len(s))
score = lambda w: full_eval(R.index.values, R.values @ w)["AP"]
for n in names: print(n, full_eval(R.index.values, R[n].values))
w = np.ones(len(names)) / len(names); print("equal weights", full_eval(R.index.values, R.values @ w))
best = score(w)
for _ in range(3):                                   # coordinate ascent on a 0.1 grid
    for i in range(len(names)):
        for v in np.arange(0, 1.01, 0.1):
            w2 = w.copy(); w2[i] = v
            if w2.sum() == 0: continue
            s = score(w2 / w2.sum())
            if s > best + 1e-4: best, w = s, w2 / w2.sum()
print("weights", dict(zip(names, w.round(2))), full_eval(R.index.values, R.values @ w))
print("OOF rank correlation:\n", R.corr(method="spearman").round(3).to_string())

test = pd.read_parquet("data/test.parquet")
s = test.msisdn.map(pd.Series(RT.values @ w, index=RT.index)).fillna(-1.0)   # outside the risk set -> bottom
assert len(test) == 47750 and test.msisdn.is_unique
pd.DataFrame({"msisdn": test.msisdn, "score": s.round(6)}).to_csv("out/submission_t1.csv", index=False)
print("wrote out/submission_t1.csv", len(test), "rows; in risk set:", int((s > -1).sum()))
