"""Benchmark many model families on T2 with 5-fold customer-grouped CV.

usage: python src/bench.py [model ...] [--feat feat_base.parquet] [--tag suffix]
Each model saves OOF and test class probabilities to outputs/, and appends its CV scores to
outputs/bench_results.csv.
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
from sklearn.impute import SimpleImputer

from common import (OUT, SEED, CAT_COLS, load, classes, folds, feature_cols, decode, wf1, save_preds,
                    honest_pp_gain)

warnings.filterwarnings("ignore")


# ------------------------------------------------------------------ preprocessing for non-tree models
def dense_matrix(Xtr, Xva, Xte):
    num = [c for c in Xtr.columns if c not in CAT_COLS]
    imp = SimpleImputer(strategy="median")
    qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=SEED)
    ntr = qt.fit_transform(imp.fit_transform(Xtr[num]))
    nva = qt.transform(imp.transform(Xva[num]))
    nte = qt.transform(imp.transform(Xte[num]))
    miss = lambda X: X[num].isna().values.astype(np.float32)[:, Xtr[num].isna().any().values]
    oh = OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)
    ctr = oh.fit_transform(Xtr[CAT_COLS].astype(str))
    cva = oh.transform(Xva[CAT_COLS].astype(str))
    cte = oh.transform(Xte[CAT_COLS].astype(str))
    f = lambda n, m, c: np.hstack([n, m, c]).astype(np.float32)
    return f(ntr, miss(Xtr), ctr), f(nva, miss(Xva), cva), f(nte, miss(Xte), cte)


def tree_matrix(X):
    X = X.copy()
    for c in CAT_COLS:
        X[c] = X[c].cat.codes.astype(float).replace(-1, np.nan)
    return X.astype(np.float32)


# ------------------------------------------------------------------ models
def m_prior(Xtr, ytr, Xva, Xte, K):
    p = np.bincount(ytr, minlength=K) / len(ytr)
    return np.tile(p, (len(Xva), 1)), np.tile(p, (len(Xte), 1))


def m_prior_product(Xtr, ytr, Xva, Xte, K):
    out = []
    for X in (Xva, Xte):
        P = np.zeros((len(X), K))
        for v in (0, 1):
            m = Xtr.is_mobile.values == v
            P[X.is_mobile.values == v] = np.bincount(ytr[m], minlength=K) / m.sum()
        out.append(P)
    return out


def m_logreg(Xtr, ytr, Xva, Xte, K):
    from sklearn.linear_model import LogisticRegression
    a, b, c = dense_matrix(Xtr, Xva, Xte)
    m = LogisticRegression(C=0.1, max_iter=400, n_jobs=8)
    m.fit(a, ytr)
    return expand(m.predict_proba(b), m.classes_, K), expand(m.predict_proba(c), m.classes_, K)


def expand(P, present, K):
    out = np.zeros((len(P), K))
    out[:, present] = P
    return out


def m_rf(Xtr, ytr, Xva, Xte, K):
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features=0.3, n_jobs=8, random_state=SEED)
    f = lambda X: tree_matrix(X).fillna(-999)
    m.fit(f(Xtr), ytr)
    return expand(m.predict_proba(f(Xva)), m.classes_, K), expand(m.predict_proba(f(Xte)), m.classes_, K)


def m_et(Xtr, ytr, Xva, Xte, K):
    from sklearn.ensemble import ExtraTreesClassifier
    m = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, max_features=0.4, n_jobs=8, random_state=SEED)
    f = lambda X: tree_matrix(X).fillna(-999)
    m.fit(f(Xtr), ytr)
    return expand(m.predict_proba(f(Xva)), m.classes_, K), expand(m.predict_proba(f(Xte)), m.classes_, K)


def m_lgbm(Xtr, ytr, Xva, Xte, K, yva=None):
    import lightgbm as lgb
    params = dict(objective="multiclass", num_class=K, learning_rate=0.08, num_leaves=15, min_data_in_leaf=40,
                  feature_fraction=0.4, bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, max_bin=63,
                  min_sum_hessian_in_leaf=1e-2, verbose=-1, num_threads=8, seed=SEED, max_cat_to_onehot=8,
                  cat_smooth=20, min_data_per_group=50)
    dtr = lgb.Dataset(Xtr, ytr, categorical_feature=CAT_COLS)
    dva = lgb.Dataset(Xva, yva, reference=dtr) if yva is not None else None
    m = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(40, verbose=False)])
    m_lgbm.best_iters.append(m.best_iteration)
    return m.predict(Xva, num_iteration=m.best_iteration), m.predict(Xte, num_iteration=m.best_iteration)


m_lgbm.best_iters = []


def m_xgbfast(Xtr, ytr, Xva, Xte, K, yva=None):
    return m_xgb(Xtr, ytr, Xva, Xte, K, yva, lr=0.12)


def m_xgbp(Xtr, ytr, Xva, Xte, K, yva=None):
    """XGBoost with parameters from the XGB_PARAMS environment variable (JSON), e.g. the tuned deep config."""
    import json, os
    return m_xgb(Xtr, ytr, Xva, Xte, K, yva, **json.loads(os.environ.get("XGB_PARAMS", "{}")))


def m_xgb(Xtr, ytr, Xva, Xte, K, yva=None, lr=0.05, **over):
    import xgboost as xgb
    f = tree_matrix
    prm = dict(max_depth=6, min_child_weight=3, subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0,
               random_state=SEED, max_bin=128)
    prm.update(over)
    m = xgb.XGBClassifier(n_estimators=4000, learning_rate=lr, tree_method="hist", device="cuda",
                          objective="multi:softprob", num_class=K, eval_metric="mlogloss",
                          early_stopping_rounds=60, **prm)
    # xgboost needs every class present in the training labels: append one dummy row per missing class
    Xa, ya = f(Xtr), ytr
    miss = np.setdiff1d(np.arange(K), np.unique(ytr))
    if len(miss):
        Xa = pd.concat([Xa, Xa.iloc[: len(miss)]], ignore_index=True)
        ya = np.concatenate([ytr, miss])
    m.fit(Xa, ya, eval_set=[(f(Xva), yva)], verbose=False)
    return m.predict_proba(f(Xva)), m.predict_proba(f(Xte))


def m_catp(Xtr, ytr, Xva, Xte, K, yva=None):
    """CatBoost with parameters from the CAT_PARAMS environment variable (JSON)."""
    import json, os
    return m_cat(Xtr, ytr, Xva, Xte, K, yva, **json.loads(os.environ.get("CAT_PARAMS", "{}")))


def m_cat(Xtr, ytr, Xva, Xte, K, yva=None, **over):
    from catboost import CatBoostClassifier, Pool
    def pool(X, y=None):
        X = X.copy()
        for c in CAT_COLS:
            X[c] = X[c].astype(str)
        return Pool(X, y, cat_features=CAT_COLS)
    prm = dict(learning_rate=0.08, depth=7, l2_leaf_reg=5, border_count=128, random_seed=SEED)
    prm.update(over)
    m = CatBoostClassifier(iterations=4000, loss_function="MultiClass", task_type="GPU", devices="0",
                           od_type="Iter", od_wait=100, verbose=0, class_names=list(range(K)), **prm)
    m.fit(pool(Xtr, ytr), eval_set=pool(Xva, yva), use_best_model=True)
    return m.predict_proba(pool(Xva)), m.predict_proba(pool(Xte))


def m_mlp(Xtr, ytr, Xva, Xte, K, yva=None):
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)
    a, b, c = dense_matrix(Xtr, Xva, Xte)
    dev = "cuda"
    net = nn.Sequential(nn.Linear(a.shape[1], 512), nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(0.3),
                        nn.Linear(512, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.3),
                        nn.Linear(256, K)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    A, Y = torch.tensor(a, device=dev), torch.tensor(ytr, device=dev)
    B, C = torch.tensor(b, device=dev), torch.tensor(c, device=dev)
    yv = torch.tensor(yva, device=dev)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, best_state, bad = 1e9, None, 0
    for ep in range(80):
        net.train()
        perm = torch.randperm(len(A), device=dev)
        for i in range(0, len(A), 512):
            idx = perm[i:i + 512]
            opt.zero_grad()
            loss = lossf(net(A[idx]), Y[idx])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = nn.functional.cross_entropy(net(B), yv).item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(B), 1).cpu().numpy(), torch.softmax(net(C), 1).cpu().numpy()


MODELS = {"prior": m_prior, "prior_product": m_prior_product, "logreg": m_logreg, "rf": m_rf, "et": m_et,
          "lgbm": m_lgbm, "xgb": m_xgb, "xgbfast": m_xgbfast, "cat": m_cat, "mlp": m_mlp,
          "xgbp": m_xgbp, "catp": m_catp}
NEEDS_VAL = {"lgbm", "xgb", "xgbfast", "cat", "mlp", "xgbp", "catp"}


def run(name, tr, te, cls, y, fl, tag=""):
    cols = feature_cols(tr)
    K = len(cls)
    oof = np.zeros((len(tr), K))
    pte = np.zeros((len(te), K))
    t0 = time.time()
    for i, (a, b) in enumerate(fl):
        kw = {"yva": y[b]} if name in NEEDS_VAL else {}
        pv, pt = MODELS[name](tr.loc[a, cols], y[a], tr.loc[b, cols], te[cols], K, **kw)
        oof[b] = pv
        pte += pt / len(fl)
        print(f"  {name} fold {i}: wF1={wf1(tr.code.values[b], decode(pv, cls)):.4f}", flush=True)
    true = tr.code.values
    s = wf1(true, decode(oof, cls))
    fold_s = [wf1(true[b], decode(oof[b], cls)) for _, b in fl]
    eps = 1e-12
    ll = -np.mean(np.log(np.clip(oof[np.arange(len(y)), y], eps, 1)))
    acc = np.mean(decode(oof, cls) == true)
    base, pp = honest_pp_gain(oof, true, cls) if name not in ("prior", "prior_product") else (s, s)
    secs = time.time() - t0
    full = name + tag
    save_preds(full, oof, pte, cls)
    row = dict(model=full, wF1=round(s, 4), wF1_std=round(np.std(fold_s), 4), acc=round(acc, 4),
               logloss=round(ll, 4), wF1_halfsplit_raw=round(base, 4), wF1_halfsplit_pp=round(pp, 4),
               n_features=len(cols), secs=round(secs))
    print(row, flush=True)
    f = OUT / "bench_results.csv"
    pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
    return oof, pte


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=list(MODELS))
    ap.add_argument("--feat", default="feat_base.parquet")
    ap.add_argument("--tag", default="")
    ap.add_argument("--extra", default="", help="comma list of extra feature sets, e.g. kpi,ctx")
    args = ap.parse_args()
    tr, te = load(args.feat, [e for e in args.extra.split(",") if e])
    cls, y = classes(tr)
    fl = folds(tr)
    print(f"train {tr.shape} test {te.shape} classes {len(cls)}", flush=True)
    for name in args.models:
        run(name, tr, te, cls, y, fl, args.tag)
