"""T3 QoE score: an explainable weighted formula (no ML).

  sub-score of a parameter  = 100 x (1 - percentile of the customer's bad-event rate among customers of the same product)
                              -> 100 = among the best experiences, 0 = among the worst
  QoE score                 = sum(weight_k x sub_k) / sum(weight_k over the parameters the customer has data for)

Weights are fixed by hand from how strongly each parameter separates churners from their matched twins on PAST
churn (Aug-Oct, BSS), rounded, and checked to be stable on three different past windows.

usage:  python src/30_formula.py                  -> evaluate every config on the proxies
        python src/30_formula.py write v03 cfgname -> also write submissions/t3_v03_<cfg>.csv
"""
import sys, numpy as np, pandas as pd
from evalkit import evaluate

F = pd.read_parquet("data/features.parquet").merge(pd.read_parquet("data/voice_rates.parquet"),
                                                   left_on="msisdn", right_index=True, how="left")

CONFIGS = {
    # mobile weights (parameters: higher = worse)
    "voice_only": {"mobile": {"mt_unreach": 0.5, "mo_incompl": 0.3, "mo_netfail": 0.2}},
    "voice_reach": {"mobile": {"mt_unreach": 0.6, "mo_incompl": 0.25, "mo_netfail": 0.15}},
    "voice_data": {"mobile": {"mt_unreach": 0.45, "mo_incompl": 0.25, "mo_netfail": 0.15,
                              "loss_gt1": 0.05, "dns_fail": 0.04, "get_fail": 0.03, "stall": 0.03}},
    "voice_data_net": {"mobile": {"mt_unreach": 0.42, "mo_incompl": 0.22, "mo_netfail": 0.14,
                                  "loss_gt1": 0.05, "dns_fail": 0.04, "get_fail": 0.03, "stall": 0.03,
                                  "net_kpi_bad": 0.04, "incmaj_exposure": 0.03}},
    "reach_only": {"mobile": {"mt_unreach": 1.0}},
}
MAXBOX_DEFAULT = {}          # filled once the Maxbox sessions are aggregated


def subscore(x, prod_mask):
    """100 x (1 - percentile rank among customers of the same product who have this parameter)"""
    s = pd.Series(np.nan, index=x.index)
    v = x[prod_mask & x.notna()]
    s.loc[v.index] = 100 * (1 - v.rank(pct=True, method="average"))
    return s


def block(weights, m):
    num = pd.Series(0.0, index=F.index); den = pd.Series(0.0, index=F.index)
    for k, w in weights.items():
        s = subscore(F[k], m)
        has = s.notna()
        num[has] += w * s[has]; den[has] += w
    return (num / den.replace(0, np.nan)).where(m)


def score(cfg, k_calls=None, k_sess=None, data_rel=1.0, maxbox_rel=1.0):
    """cfg: {product: weights} or {"mobile": {...}, "mobile_data": {...}, "maxbox": {...}}.
    Confidence: score = 50 + c x (raw - 50), c = reliability x n / (n + k): a score backed by few calls or
    sessions is pulled toward the neutral middle (k_* = None disables it)."""
    out = pd.Series(np.nan, index=F.index)
    mob, mbx = F["product"] == "mobile", F["product"] == "maxbox"
    calls, sess = F.ctx_calls.fillna(0), F.ctx_n.fillna(0)
    if "mobile" in cfg:
        raw = block(cfg["mobile"], mob)
        c = calls / (calls + k_calls) if k_calls else pd.Series(1.0, index=F.index)
        out = out.where(raw.isna(), 50 + c * (raw - 50))
    if "mobile_data" in cfg:           # mobile customers with data sessions but no voice call
        raw = block(cfg["mobile_data"], mob & (calls == 0))
        c = data_rel * (sess / (sess + k_sess) if k_sess else 1.0)
        out = out.where(raw.isna() | out.notna(), 50 + c * (raw - 50))
    if "maxbox" in cfg:
        raw = block(cfg["maxbox"], mbx)
        c = maxbox_rel * (sess / (sess + k_sess) if k_sess else 1.0)
        out = out.where(raw.isna(), 50 + c * (raw - 50))
    # customers with no usable QoE measure get the neutral middle of the scale
    return out.fillna(50.0).clip(0, 100)


def report(name, sc, product="mobile"):
    res = [evaluate(F, sc, kind=k, product=product) for k in ("sep_oct", "oct", "6m")]
    print(f"{name:34s} " + "  ".join(f"{k}: P {p:+.4f} S {s:+.4f} n {n}" for k, (p, s, n) in zip(("sep_oct", "oct", "6m"), res)), flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "shrink":
    base = {"mobile": CONFIGS["voice_reach"]["mobile"]}
    for kc in (None, 5, 10, 20, 40, 80):
        report(f"voice_reach k_calls={kc}", score(base, k_calls=kc))
    dat = {"loss_gt1": 0.3, "dns_fail": 0.25, "get_fail": 0.2, "stall": 0.25}
    report("data-only block (mobile, no voice)", score({"mobile_data": dat}))
    sys.exit()

MOBILE_V3 = {"mt_unreach": 0.60, "mo_incompl": 0.25, "mo_netfail": 0.15}
MAXBOX_V3 = {"uljit_gt100": 0.35, "share_not5g": 0.30, "get_fail": 0.20, "page_fail": 0.15}

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "final":
    report("maxbox block alone", score({"maxbox": MAXBOX_V3}), product="maxbox")
    for ks in (50, 200):
        report(f"maxbox block k_sess={ks}", score({"maxbox": MAXBOX_V3}, k_sess=ks), product="maxbox")
    for rel in (0.0, 0.3, 0.5, 0.7, 1.0):
        sc = score({"mobile": MOBILE_V3, "maxbox": MAXBOX_V3}, k_calls=10, k_sess=200, maxbox_rel=rel)
        report(f"ALL products, maxbox_rel={rel}", sc, product=None)
    sys.exit()

if __name__ == "__main__" and len(sys.argv) > 4 and sys.argv[1] == "v3":
    # python src/30_formula.py v3 v03 <maxbox_rel> <label>
    ver, rel, label = sys.argv[2], float(sys.argv[3]), sys.argv[4]
    sc = score({"mobile": MOBILE_V3, "maxbox": MAXBOX_V3}, k_calls=10, k_sess=200, maxbox_rel=rel)
    report("v3 (all products)", sc, product=None)
    from common import con, C
    sub = con(threads=2).execute(f"SELECT msisdn FROM read_csv_auto('{C}/t3_segmentation/sample_submission.csv')").df()
    sub["score"] = sub.msisdn.map(pd.Series(sc.values, index=F.msisdn)).fillna(50.0).clip(0, 100).round(3)
    assert len(sub) == 109465 and sub.msisdn.is_unique and sub.score.between(0, 100).all()
    path = f"submissions/t3_{ver}_{label}.csv"
    sub.to_csv(path, index=False)
    print("wrote", path, len(sub), sub.score.describe().round(2).to_dict())
    sys.exit()

if __name__ == "__main__":
    for name, cfg in CONFIGS.items():
        full = {**cfg, **({"maxbox": MAXBOX_DEFAULT} if MAXBOX_DEFAULT else {})}
        sc = score(full)
        res = [evaluate(F, sc, kind=k, product="mobile") for k in ("sep_oct", "oct", "6m")]
        print(f"{name:16s} " + "  ".join(f"{k}: P {p:+.4f} S {s:+.4f}" for k, (p, s, n) in zip(("sep_oct", "oct", "6m"), res)))
    if len(sys.argv) > 3 and sys.argv[1] == "write":
        ver, name = sys.argv[2], sys.argv[3]
        cfg = {**CONFIGS[name], **({"maxbox": MAXBOX_DEFAULT} if MAXBOX_DEFAULT else {})}
        sc = score(cfg)
        sub = pd.read_csv("s3://odc-hackathon-tn-2026-assets/Data/competition/t3_segmentation/sample_submission.csv")[["msisdn"]]
        sub["score"] = sub.msisdn.map(pd.Series(sc.values, index=F.msisdn)).fillna(50.0).round(3)
        path = f"submissions/t3_{ver}_{name}.csv"
        sub.to_csv(path, index=False)
        print("wrote", path, len(sub), sub.score.describe().round(2).to_dict())
