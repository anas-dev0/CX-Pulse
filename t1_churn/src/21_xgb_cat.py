"""GPU GBDTs on the same harness. usage: python t1/21_xgb_cat.py {xgb|cat} NAME [w_oct]
env: SEED=n, XP="max_depth=8,eta=0.02" (param overrides), RECENT=1 (snapshot weight grows with the as-of month)"""
import os, sys, gc, time, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap
from common import load, folds, full_eval, save_preds, CAT, pick_device, wait_gpu

algo, name = sys.argv[1], sys.argv[2]
W_OCT = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0

df, snap, octo, test, cols = load()
cats = [c for c in CAT if c in cols]
X = df[cols]; y = df.y_next.fillna(0).values.astype(np.float32)
Xs, ys = X[snap], y[snap]
Xo, yo, ido = X[octo].reset_index(drop=True), y[octo], df.msisdn[octo].values
Xt, idt = X[test], df.msisdn[test].values
dfo = df[octo].reset_index(drop=True)
ms = df.month.values[snap]
WS = ((ms % 100 - 1) / 7.0).astype(np.float32) if os.environ.get("RECENT") == "1" else np.ones(len(ys), np.float32)
del df, X; gc.collect()
def overrides(P):
    for kv in filter(None, os.environ.get("XP", "").split(",")):
        k, v = kv.split("="); P[k] = int(v) if v.isdigit() else float(v)
    P["seed" if "seed" in P else "random_seed"] = int(os.environ.get("SEED", 0)); return P

if algo == "xgb":
    import xgboost as xgb
    P = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", device=pick_device(), eta=0.03,
             max_depth=7, min_child_weight=20, subsample=0.8, colsample_bytree=0.5, reg_lambda=10,
             max_cat_to_onehot=8, max_bin=256, nthread=int(os.environ.get("NT", 2)), seed=0)
    P = overrides(P)
    RANK = os.environ.get("RANK") == "1"              # learning-to-rank: rank:map, one query group per as-of month
    if RANK: P.update(objective="rank:map", eval_metric="map")
    def fit(Xa, ya, wa, Xb=None, yb=None, n=4000, qa=None):
        if RANK:                                          # groups must be contiguous; group weight = row weight of its month
            o = np.argsort(qa, kind="stable"); Xa, ya, wa, qa = Xa.iloc[o], ya[o], wa[o], qa[o]
            gw = np.array([wa[qa == g][0] for g in np.unique(qa)], np.float32)
            d = xgb.DMatrix(Xa, ya, qid=qa, enable_categorical=True); d.set_weight(gw)
        else:
            d = xgb.DMatrix(Xa, ya, weight=wa, enable_categorical=True)
        ev = [(xgb.DMatrix(Xb, yb, qid=np.zeros(len(yb), int) if RANK else None, enable_categorical=True), "v")] if Xb is not None else []
        m = xgb.train(P, d, n, evals=ev, early_stopping_rounds=200 if ev else None, verbose_eval=False)
        it = m.best_iteration + 1 if ev else n
        return (lambda Z: m.predict(xgb.DMatrix(Z, enable_categorical=True), iteration_range=(0, it))), it, m
else:
    wait_gpu(6000)                                            # CatBoost on CPU is too slow: wait for GPU head-room
    from catboost import CatBoostClassifier, Pool
    def prep(Z):  # catboost wants str categoricals
        Z = Z.copy()
        for c in cats: Z[c] = Z[c].astype(str)
        return Z
    Xs, Xo, Xt = prep(Xs), prep(Xo), prep(Xt)
    def fit(Xa, ya, wa, Xb=None, yb=None, n=6000):
        m = CatBoostClassifier(iterations=n, learning_rate=0.05, depth=7, l2_leaf_reg=10, border_count=254,
                               task_type="GPU", devices="0", eval_metric="AUC", random_seed=0,
                               od_type="Iter" if Xb is not None else None, od_wait=300 if Xb is not None else None,
                               thread_count=2, verbose=0, one_hot_max_size=8, gpu_ram_part=0.3)
        m.fit(Pool(Xa, ya, weight=wa, cat_features=cats), eval_set=Pool(Xb, yb, cat_features=cats) if Xb is not None else None,
              use_best_model=Xb is not None)
        it = m.get_best_iteration() + 1 if Xb is not None else n
        return (lambda Z: m.predict_proba(Pool(Z, cat_features=cats))[:, 1]), it, m

print(f"{algo} snap {len(ys)} | oct {len(yo)} | feats {len(cols)}", flush=True)
oof = np.zeros(len(yo)); iters = []
import os
for k, (a, b) in enumerate(folds(dfo)):
    t = time.time(); ck = f"out/ck_{name}_f{k}.npz"
    if os.path.exists(ck):                                   # resume: fold already done (shared GPU can OOM)
        z = np.load(ck); oof[b] = z["p"]; iters.append(int(z["it"])); print(f"fold {k} resumed", flush=True); continue
    Xa = pd.concat([Xs, Xo.iloc[a]]); ya = np.r_[ys, yo[a]]
    wa = np.r_[WS, np.full(len(a), W_OCT)].astype(np.float32)
    pred, it, _ = fit(Xa, ya, wa, Xo.iloc[b], yo[b], qa=np.r_[ms, np.full(len(a), 202609)])
    oof[b] = pred(Xo.iloc[b]); iters.append(it); np.savez(ck, p=oof[b], it=it)
    print(f"fold {k} AP {ap(yo[b], oof[b]):.4f} iter {it} {time.time()-t:.0f}s", flush=True)
    del Xa; gc.collect()
print(name, "OOF", full_eval(ido, oof), flush=True)
pred, _, m = fit(pd.concat([Xs, Xo]), np.r_[ys, yo],
                 np.r_[WS, np.full(len(yo), W_OCT)].astype(np.float32), n=int(np.mean(iters) * 1.1),
                 **({"qa": np.r_[ms, np.full(len(yo), 202609)]} if algo == "xgb" else {}))
save_preds(name, ido, oof, idt, pred(Xt))
