"""How much does a site's network quality (QoS) add to churn risk, beyond what the T1 model already knows?

Association, not causation. On the T1 training customers (labels = churn in October):
    logit P(churn_i) = logit(p_i) + a + b * (QoS_site(i) - 70) / 10
where p_i is the calibrated out-of-fold T1 probability (so the model's own knowledge is the offset), and QoS_site is
the September site score of the customer's September home site. b < 0 means a better network goes with less churn
than the model expects. Standard errors are clustered by site (customers of one site share its network).
Also a model-free view: observed / expected churners by QoS third.

Writes cache/base/qos_assoc.json (or cache/demo/base/ with --demo). usage: python scripts/build_assoc.py [--demo]
"""
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
DEMO = "--demo" in sys.argv
BASE = ROOT / "cache" / ("demo/base" if DEMO else "base")
CONFIG = ROOT / "config" / ("results.demo.yaml" if DEMO else "results.yaml")
CENTER, SCALE = 70.0, 10.0   # QoS points: b is the log-odds change per +10 points around 70


def newest(pattern):
    p = Path(pattern)
    p = p if p.is_absolute() else ROOT / p
    files = [f for f in glob.glob(str(p)) if os.path.isfile(f)]
    return max(files, key=os.path.getmtime) if files else None


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def fit_offset_logit(y, z, off, cluster, iters=30):
    """Newton-Raphson for logit P = off + a + b z. Returns (a, b), cluster-robust covariance of (a, b)."""
    X = np.column_stack([np.ones_like(z), z])
    th = np.zeros(2)
    for _ in range(iters):
        mu = sigmoid(off + X @ th)
        H = (X * (mu * (1 - mu))[:, None]).T @ X
        step = np.linalg.solve(H, X.T @ (y - mu))
        th += step
        if np.abs(step).max() < 1e-9:
            break
    mu = sigmoid(off + X @ th)
    H = (X * (mu * (1 - mu))[:, None]).T @ X
    u = X * (y - mu)[:, None]
    g = pd.DataFrame(u).groupby(cluster).sum().values            # one score vector per site
    meat = g.T @ g
    n_g = len(g)
    Hinv = np.linalg.inv(H)
    V = Hinv @ meat @ Hinv * (n_g / (n_g - 1))
    return th, V, n_g


def two_sided_p(z):
    return math.erfc(abs(z) / math.sqrt(2))


def calibrated(oof, lab):
    """Same rule as the app (store.Store._calibrate): rank of the OOF score -> probability, isotonic, per product."""
    d = oof.merge(lab, on="msisdn")
    d["product"] = np.where(d.ligne_pdt.astype(str).str.upper().str.contains("FWA"), "maxbox", "mobile")
    d["p"] = np.nan
    for prod in ("mobile", "maxbox"):
        m = d["product"] == prod
        if m.sum() < 100:
            continue
        r = d.loc[m, "oof"].rank(pct=True)
        d.loc[m, "p"] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(r, d.loc[m, "churn_oct"]).predict(r)
    return d.dropna(subset=["p"])


def main():
    cfg = yaml.safe_load(open(CONFIG))["t1_churn"]
    oof = pd.read_parquet(newest(cfg["calibration_oof"]))[["msisdn", "oof"]]
    lab = pd.read_parquet(newest(cfg["calibration_labels"]))[["msisdn", "ligne_pdt", "churn_oct"]]
    d = calibrated(oof, lab)
    site = pd.read_parquet(BASE / "cust_sep_site.parquet")
    q = pd.read_parquet(BASE / "site_qos.parquet")
    q = q[q.window == "assoc"].set_index("site_code").qos.dropna()
    d = d.merge(site, on="msisdn", how="left")
    d["qos"] = d.site.map(q)
    n_all = len(d)
    d = d.dropna(subset=["qos"])
    d["p"] = d.p.clip(1e-4, 1 - 1e-4)
    out = {"model": "logit P(churn) = logit(T1 calibrated p) + a + b*(site QoS Sep - 70)/10", "center": CENTER, "scale": SCALE,
           "n_oof": int(n_all), "n_with_qos": int(len(d)), "products": {}}
    for prod, g in list(d.groupby("product")) + [("all", d)]:
        y, z = g.churn_oct.values.astype(float), ((g.qos.values - CENTER) / SCALE)
        off = np.log(g.p.values / (1 - g.p.values))
        th, V, n_g = fit_offset_logit(y, z, off, g.site.values)
        b, se = float(th[1]), float(math.sqrt(V[1, 1]))
        zs = b / se
        terc = pd.qcut(g.qos, 3, labels=["lowest third", "middle third", "highest third"])
        rows = []
        for k, h in g.groupby(terc, observed=True):
            rows.append({"qos_third": str(k), "qos_min": round(float(h.qos.min()), 1), "qos_max": round(float(h.qos.max()), 1),
                         "customers": int(len(h)), "observed_churners": int(h.churn_oct.sum()),
                         "expected_by_model": round(float(h.p.sum()), 1),
                         "observed_over_expected": round(float(h.churn_oct.sum() / h.p.sum()), 3)})
        out["products"][prod] = {"customers": int(len(g)), "sites": int(n_g), "churn_rate": round(float(y.mean()), 5),
                                 "b_per_10_points": round(b, 4), "se_cluster": round(se, 4),
                                 "ci95": [round(b - 1.96 * se, 4), round(b + 1.96 * se, 4)], "p_value": round(two_sided_p(zs), 4),
                                 "odds_ratio_per_10_points": round(math.exp(b), 4), "intercept": round(float(th[0]), 4),
                                 "terciles": rows}
    json.dump(out, open(BASE / "qos_assoc.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "products"}))
    for prod, r in out["products"].items():
        print(prod, {k: r[k] for k in ("customers", "sites", "b_per_10_points", "se_cluster", "ci95", "p_value", "odds_ratio_per_10_points")})
        for t in r["terciles"]:
            print("   ", t)


if __name__ == "__main__":
    main()
