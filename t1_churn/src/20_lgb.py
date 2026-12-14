"""LightGBM hazard model. usage: python t1/20_lgb.py NAME [w_oct] [min_month]"""
import sys, gc, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score as ap
from common import load, folds, full_eval, save_preds, CAT

name = sys.argv[1] if len(sys.argv) > 1 else "lgb"
W_OCT = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
MIN_M = int(sys.argv[3]) if len(sys.argv) > 3 else 202602
P = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_child_samples=200, feature_fraction=0.5,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, cat_smooth=50, min_data_per_group=200,
         max_cat_to_onehot=8, num_threads=4, verbose=-1, seed=0, metric="average_precision")

import os   # variants without copying the script: LGB_SEED, LGB_LEAVES, LGB_MINCHILD, LGB_LR, LGB_FF
for k, e, t in [("seed", "LGB_SEED", int), ("num_leaves", "LGB_LEAVES", int), ("min_child_samples", "LGB_MINCHILD", int),
                ("learning_rate", "LGB_LR", float), ("feature_fraction", "LGB_FF", float)]:
    if os.environ.get(e): P[k] = t(os.environ[e])
for kv in filter(None, os.environ.get("LP", "").split(",")):      # LP="extra_trees=true,path_smooth=10": any LightGBM param
    k, v = kv.split("=")
    P[k] = v == "true" if v in ("true", "false") else int(v) if v.lstrip("-").isdigit() else float(v)
if os.environ.get("LGB_SEED"): P["bagging_seed"] = P["feature_fraction_seed"] = P["seed"]
df, snap, octo, test, cols = load(MIN_M)
cats = [c for c in CAT if c in cols]
X = df[cols]; y = df.y_next.fillna(0).values.astype(np.float32)
Xs, ys = X[snap], y[snap]
Xo, yo, ido = X[octo].reset_index(drop=True), y[octo], df.msisdn[octo].values
Xt, idt = X[test], df.msisdn[test].values
dfo = df[octo].reset_index(drop=True)
del df, X; gc.collect()
print(f"snap {len(ys)} pos {int(ys.sum())} | oct {len(yo)} pos {int(yo.sum())} | test {len(idt)} | feats {len(cols)}", flush=True)

oof = np.zeros(len(yo)); iters = []
for k, (a, b) in enumerate(folds(dfo)):
    t = time.time()
    Xtr = pd.concat([Xs, Xo.iloc[a]]); ytr = np.r_[ys, yo[a]]
    w = np.r_[np.ones(len(ys)), np.full(len(a), W_OCT)].astype(np.float32)
    dtr = lgb.Dataset(Xtr, ytr, weight=w, categorical_feature=cats, free_raw_data=True)
    dva = lgb.Dataset(Xo.iloc[b], yo[b], categorical_feature=cats, reference=dtr)
    m = lgb.train(P, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(200, verbose=False)])
    oof[b] = m.predict(Xo.iloc[b], num_iteration=m.best_iteration); iters.append(m.best_iteration)
    print(f"fold {k} AP {ap(yo[b], oof[b]):.4f} iter {m.best_iteration} {time.time()-t:.0f}s", flush=True)
    del Xtr, dtr, dva; gc.collect()
print(name, "OOF", full_eval(ido, oof), flush=True)

n_final = int(np.mean(iters) * 1.1)
Xtr = pd.concat([Xs, Xo]); ytr = np.r_[ys, yo]
w = np.r_[np.ones(len(ys)), np.full(len(yo), W_OCT)].astype(np.float32)
m = lgb.train(P, lgb.Dataset(Xtr, ytr, weight=w, categorical_feature=cats), n_final)
st = m.predict(Xt)
save_preds(name, ido, oof, idt, st)
imp = pd.Series(m.feature_importance("gain"), m.feature_name()); imp = imp / imp.sum()
print("top 40 gain:\n", imp.sort_values(ascending=False).head(40).round(4).to_string())
imp.to_csv(f"out/imp_{name}.csv")
