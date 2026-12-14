"""Refit the strongest gradient-boosting models on 100% of the training data (instead of averaging five 80% models).

For each model: measure the best number of rounds with early stopping on fold 0, scale it by 1.15 (25% more data),
refit on all train rows, and save outputs/test_<name>_full.npy. The OOF predictions (for blend weights and per-class
weights) stay those of the 5-fold CV.

usage: python src/refit_full.py [xgb_v2] [cat_v2] [xgbfast_v2]
"""
import sys
import time

import numpy as np

from common import OUT, SEED, CAT_COLS, load, classes, folds, feature_cols, decode, wf1
from bench import tree_matrix

CONFIGS = {
    "xgb_v2": dict(kind="xgb", lr=0.05, extra=["v2"]),
    "xgbfast_v2": dict(kind="xgb", lr=0.12, extra=["v2"]),
    "cat_v2": dict(kind="cat", extra=["v2"]),
    # seed bags: the round count measured on fold 0 (rounds), refit on all rows with several seeds, averaged
    "xgb_v2_bag": dict(kind="xgbbag", lr=0.05, extra=["v2"], rounds=194, seeds=[1, 2, 3, 4, 5], base="xgb_v2"),
    # tuned deep config (depth 10, lambda 40, gamma 1), 5-fold name xgbp_deepg
    "xgbp_deepg_bag": dict(kind="xgbbag", lr=0.05, extra=["v2"], rounds=None, seeds=[1, 2, 3, 4, 5], base="xgbp_deepg",
                           params=dict(max_depth=10, colsample_bytree=0.6, reg_lambda=40, gamma=1.0)),
    "xgbfast_v2_bag": dict(kind="xgbbag", lr=0.12, extra=["v2"], rounds=None, seeds=[1, 2, 3, 4, 5], base="xgbfast_v2"),
}


def xgb_model(K, lr, n, es=None, seed=SEED, params=None):
    import xgboost as xgb
    prm = dict(max_depth=6, min_child_weight=3, subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, max_bin=128)
    prm.update(params or {})
    return xgb.XGBClassifier(n_estimators=n, learning_rate=lr, tree_method="hist", device="cuda",
                             objective="multi:softprob", num_class=K, eval_metric="mlogloss",
                             early_stopping_rounds=es, random_state=seed, **prm)


def pad_classes(X, y, K):
    """xgboost needs every class in the training labels."""
    import pandas as pd
    miss = np.setdiff1d(np.arange(K), np.unique(y))
    if len(miss):
        X = pd.concat([X, X.iloc[: len(miss)]], ignore_index=True)
        y = np.concatenate([y, miss])
    return X, y


def cat_pool(X, y=None):
    from catboost import Pool
    X = X.copy()
    for c in CAT_COLS:
        X[c] = X[c].astype(str)
    return Pool(X, y, cat_features=CAT_COLS)


def run(name):
    cfg = CONFIGS[name]
    tr, te = load(extra=cfg["extra"])
    cls, y = classes(tr)
    K = len(cls)
    cols = feature_cols(tr)
    a, b = folds(tr)[0]
    t0 = time.time()
    if cfg["kind"] == "xgbbag":
        n = int(cfg["rounds"] * 1.15) if cfg["rounds"] else None
        if n is None:
            Xa, ya = pad_classes(tree_matrix(tr.loc[a, cols]), y[a], K)
            m = xgb_model(K, cfg["lr"], 3000, es=60, params=cfg.get("params"))
            m.fit(Xa, ya, eval_set=[(tree_matrix(tr.loc[b, cols]), y[b])], verbose=False)
            n = int((m.best_iteration + 1) * 1.15)
            print(f"{name}: fold-0 best rounds {m.best_iteration + 1}", flush=True)
        Xf, yf = pad_classes(tree_matrix(tr[cols]), y, K)
        Xt = tree_matrix(te[cols])
        P = 0
        for sd in cfg["seeds"]:
            full = xgb_model(K, cfg["lr"], n, seed=sd, params=cfg.get("params"))
            full.fit(Xf, yf, verbose=False)
            P = P + full.predict_proba(Xt) / len(cfg["seeds"])
            print(f"{name}: seed {sd} done ({time.time() - t0:.0f}s)", flush=True)
        np.save(OUT / f"test_{name}.npy", P)
        np.save(OUT / f"oof_{name}.npy", np.load(OUT / f"oof_{cfg['base']}.npy"))
        agree = (P.argmax(1) == np.load(OUT / f"test_{cfg['base']}.npy").argmax(1)).mean()
        print(f"{name}: {len(cfg['seeds'])}-seed full refit with {n} rounds; argmax agreement with the 5-fold average {agree:.3f}", flush=True)
        return
    if cfg["kind"] == "xgb":
        Xa, ya = pad_classes(tree_matrix(tr.loc[a, cols]), y[a], K)
        m = xgb_model(K, cfg["lr"], 3000, es=60)
        m.fit(Xa, ya, eval_set=[(tree_matrix(tr.loc[b, cols]), y[b])], verbose=False)
        best = m.best_iteration + 1
        print(f"{name}: fold-0 best rounds {best}, fold-0 wF1 {wf1(tr.code.values[b], decode(m.predict_proba(tree_matrix(tr.loc[b, cols])), cls)):.4f}", flush=True)
        n = int(best * 1.15)
        Xf, yf = pad_classes(tree_matrix(tr[cols]), y, K)
        full = xgb_model(K, cfg["lr"], n)
        full.fit(Xf, yf, verbose=False)
        P = full.predict_proba(tree_matrix(te[cols]))
    else:
        from catboost import CatBoostClassifier
        kw = dict(learning_rate=0.08, depth=7, l2_leaf_reg=5, loss_function="MultiClass", task_type="GPU",
                  devices="0", random_seed=SEED, verbose=0, border_count=128, class_names=list(range(K)))
        m = CatBoostClassifier(iterations=3000, od_type="Iter", od_wait=100, **kw)
        m.fit(cat_pool(tr.loc[a, cols], y[a]), eval_set=cat_pool(tr.loc[b, cols], y[b]), use_best_model=True)
        best = m.get_best_iteration() + 1
        print(f"{name}: fold-0 best rounds {best}", flush=True)
        n = int(best * 1.15)
        full = CatBoostClassifier(iterations=n, **kw)
        full.fit(cat_pool(tr[cols], y))
        P = full.predict_proba(cat_pool(te[cols]))
    np.save(OUT / f"test_{name}_full.npy", P)
    # the OOF of the CV model stays the reference for weights: copy it under the new name
    np.save(OUT / f"oof_{name}_full.npy", np.load(OUT / f"oof_{name}.npy"))
    agree = (P.argmax(1) == np.load(OUT / f"test_{name}.npy").argmax(1)).mean()
    print(f"{name}: full refit with {n} rounds done in {time.time() - t0:.0f}s; argmax agreement with the 5-fold average {agree:.3f}", flush=True)


if __name__ == "__main__":
    for nm in sys.argv[1:] or ["xgb_v2", "cat_v2"]:
        run(nm)
