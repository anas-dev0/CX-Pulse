"""Re-score the saved next-contact model (no retraining) and add, per customer, the reason most
over-represented compared with customers of the same product (lift = p / product average)."""
import numpy as np
import pandas as pd
import xgboost as xgb

from common import D, OUT, load, classes, feature_cols
from bench import tree_matrix


def main():
    tr, _ = load()
    cls, _ = classes(tr)
    cols = feature_cols(tr)
    nx = pd.read_parquet(D / "feat_next.parquet")
    nx["home_site_freq"] = nx.home_site.map(tr.home_site.value_counts())
    for c in tr.columns:
        if str(tr[c].dtype) == "category":
            nx[c] = pd.Categorical(nx[c], categories=tr[c].cat.categories)
    m = xgb.XGBClassifier()
    m.load_model(str(OUT / "next_contact_xgb.json"))
    P = m.predict_proba(tree_matrix(nx[cols]))
    P[:, cls.index("OTHER")] = 0
    P = P / P.sum(1, keepdims=True)
    top = np.argsort(-P, 1)[:, :3]
    out = pd.DataFrame({"msisdn": nx.msisdn.values})
    for k in range(3):
        out[f"code{k + 1}"] = np.array(cls)[top[:, k]]
        out[f"p{k + 1}"] = P[np.arange(len(P)), top[:, k]].round(4)
    # distinctive reason: highest lift vs the product average, among reasons with p >= 5%
    prod = nx.is_mobile.values
    avg = np.zeros_like(P)
    for v in np.unique(prod):
        avg[prod == v] = P[prod == v].mean(0)
    lift = np.where(P >= 0.05, P / np.maximum(avg, 1e-6), 0)
    j = lift.argmax(1)
    out["distinct_code"] = np.array(cls)[j]
    out["distinct_p"] = P[np.arange(len(P)), j].round(4)
    out["distinct_lift"] = lift[np.arange(len(P)), j].round(2)
    out.to_parquet(OUT / "next_contact_customers.parquet")
    print("top1:", out.code1.value_counts(normalize=True).head(4).round(3).to_dict())
    print("distinctive:", out.distinct_code.value_counts(normalize=True).head(8).round(3).to_dict(),
          "| lift median", out.distinct_lift.median(), "p90", out.distinct_lift.quantile(0.9).round(2))


if __name__ == "__main__":
    main()
