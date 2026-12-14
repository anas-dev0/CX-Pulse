"""Forecast the likely reason of each customer's NEXT contact (for the T4 app's customer view).

A hypothetical contact is placed at 2026-11-26 11:00 (inside the data window) for every customer of the BSS; it gets the same features as
a T2 contact (only information before that instant), and an XGBoost trained on all T2 train contacts scores it.
Output: outputs/next_contact_customers.parquet  (msisdn, code1, p1, code2, p2, code3, p3)
"""
import numpy as np
import pandas as pd
import xgboost as xgb

import features
from common import D, OUT, SEED, load, classes, feature_cols
from bench import tree_matrix

T0 = pd.Timestamp("2026-11-26 11:00:00")  # inside the complaint data window (ends 30/11), typical weekday


def main():
    b = features.load_bss()
    last = b.sort_values("month").groupby("msisdn").tail(1)
    prod = np.where(last.ligne_pdt.astype(str).str.upper().str.contains("FWA"), "maxbox", "mobile")
    df = pd.DataFrame({"contact_id": [f"NEXT{i:07d}" for i in range(len(last))], "msisdn": last.msisdn.values,
                       "creation_date": T0.strftime("%Y-%m-%d %H:%M:%S"), "mois_crm": 202611, "plusieurs_lignes": 0,
                       "site_mentionne": np.nan, "product": prod, "typologie": np.nan, "is_train": 0})
    df["dt"] = T0
    df["code"] = np.nan
    print("customers", len(df), flush=True)
    features.build(df, out_name="feat_next.parquet")

    tr, _ = load()
    cls, y = classes(tr)
    cols = feature_cols(tr)
    nx = pd.read_parquet(D / "feat_next.parquet")
    nx["home_site_freq"] = nx.home_site.map(tr.home_site.value_counts())  # same frequency encoding as training
    for c in tr.columns:
        if str(tr[c].dtype) == "category":
            nx[c] = pd.Categorical(nx[c], categories=tr[c].cat.categories)
    K = len(cls)
    m = xgb.XGBClassifier(n_estimators=420, learning_rate=0.05, max_depth=6, min_child_weight=3, subsample=0.8,
                          colsample_bytree=0.5, reg_lambda=5.0, tree_method="hist", device="cuda",
                          objective="multi:softprob", num_class=K, random_state=SEED, max_bin=128)
    m.fit(tree_matrix(tr[cols]), y)
    m.save_model(str(OUT / "next_contact_xgb.json"))
    P = m.predict_proba(tree_matrix(nx[cols]))
    P[:, cls.index("OTHER")] = 0
    P = P / P.sum(1, keepdims=True)
    top = np.argsort(-P, 1)[:, :3]
    out = pd.DataFrame({"msisdn": nx.msisdn.values})
    for k in range(3):
        out[f"code{k + 1}"] = np.array(cls)[top[:, k]]
        out[f"p{k + 1}"] = P[np.arange(len(P)), top[:, k]].round(4)
    out.to_parquet(OUT / "next_contact_customers.parquet")
    print("written", out.shape, "top1 mix:", out.code1.value_counts(normalize=True).head(5).round(3).to_dict())


if __name__ == "__main__":
    main()
