"""GBDT teacher for distilling into the Transformer, leak-free with respect to the student's folds.
For student fold k (and 'all' = final model): rows = every snapshot row + October rows of train customers NOT in the
held-out fold. Those customers are split in two halves by msisdn; XGBoost trained on one half predicts the other, so
every soft target comes from a model that never saw that customer nor the held-out fold's October labels.
Output: out/teacher_{k}.parquet (msisdn, month, p). Run with EXCL=kpi (the v1 feature set)."""
import os, gc, zlib, numpy as np, pandas as pd, xgboost as xgb
from common import load, folds, pick_device

P = dict(objective="binary:logistic", tree_method="hist", device=pick_device(), eta=0.05, max_depth=7, min_child_weight=20,
         subsample=0.8, colsample_bytree=0.5, reg_lambda=10, max_cat_to_onehot=8, max_bin=256, nthread=int(os.environ.get("NT", 2)), seed=0)
ROUNDS, W_OCT = 600, 3.0

df, snap, octo, test, cols = load()
lab = snap | octo                                           # rows with a label
df = df[lab].reset_index(drop=True); snap, octo = snap[lab], octo[lab]
X = df[cols]; y = df.y_next.fillna(0).values.astype(np.float32)
w = np.where(octo, W_OCT, 1.0).astype(np.float32)
half = np.array([zlib.crc32(m.encode()) & 1 for m in df.msisdn.astype(str).values], bool)
dfo = df[octo].reset_index(drop=True); oct_rows = np.where(octo)[0]
splits = [(str(k), set(dfo.msisdn.values[b])) for k, (a, b) in enumerate(folds(dfo))] + [("all", set())]
MS, MO = df.msisdn.astype(str).values, df.month.values
del df
for name, held in splits:
    use = np.ones(len(y), bool)                              # dfo rows are in the same order as the Oct rows
    if held: use[oct_rows[np.isin(dfo.msisdn.values, list(held))]] = False
    p = np.full(len(y), np.nan, np.float32)
    for h in (False, True):
        tr, pr = use & (half != h), use & (half == h)
        m = xgb.train(P, xgb.DMatrix(X[tr], y[tr], weight=w[tr], enable_categorical=True), ROUNDS)
        p[pr] = m.predict(xgb.DMatrix(X[pr], enable_categorical=True))
        del m; gc.collect()
    out = pd.DataFrame({"msisdn": MS, "month": MO, "p": p})[use]
    out.to_parquet(f"out/teacher_{name}.parquet")
    print(name, "rows", int(use.sum()), "mean p", float(np.nanmean(p[use])), "mean y", float(y[use].mean()), flush=True)
