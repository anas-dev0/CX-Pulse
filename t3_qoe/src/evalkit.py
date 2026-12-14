"""Offline check that mimics the hidden T3 set.
Hidden set: November churners WITH QoE data, each paired with a non-churner of the same product, offer, tenure and
traffic. We have no November labels, so a PROXY label from BSS (past churn) is used, with the same pairing.
The proxy is only used to compare formulas, never inside the formula."""
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr


def strata(F):
    ten = pd.cut(F.ctx_tenure.fillna(-1), [-2, 0, 3, 12, 24, 60, 1e9], labels=False)
    vol = np.log1p(F.ctx_n.fillna(0) + 20 * F.ctx_calls.fillna(0))
    vq = vol.groupby(F["product"]).transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    return F["product"].astype(str) + "|" + F.ctx_offer.astype(str) + "|" + ten.astype(str) + "|" + vq.astype(str)


def pairs(F, y, seed):
    """index of a balanced matched sample: every positive with one negative from its stratum"""
    rng = np.random.default_rng(seed)
    st = strata(F)
    ok = (F.ctx_has_up | F.ctx_has_vo) & y.notna()
    pos = F.index[ok & (y == 1)]
    neg_by = {k: list(v) for k, v in F.index[ok & (y == 0)].to_series().groupby(st[ok & (y == 0)])}
    for v in neg_by.values():
        rng.shuffle(v)
    a, b = [], []
    for i in pos:
        lst = neg_by.get(st[i])
        if lst:
            a.append(i); b.append(lst.pop())
    return np.array(a + b)


def make_label(F, kind):
    if kind == "oct":
        return F.ctx_churn_oct
    if kind == "sep_oct":
        return ((F.ctx_churn_oct == 1) | (F.ctx_churn_sep == 1)).astype(float).where(F.ctx_churn_oct.notna())
    if kind == "6m":
        return (F.ctx_churn_6m > 0).astype(float).where(F.ctx_churn_6m.notna())
    raise ValueError(kind)


def evaluate(F, score, kind="sep_oct", seeds=(0, 1, 2, 3, 4), product=None, y=None):
    """mean (pearson, spearman) of -score vs label over matched balanced samples; higher is better.
    y: optional explicit 0/1 label Series (overrides kind)"""
    y = make_label(F, kind) if y is None else y
    sub = F if product is None else F[F["product"] == product]
    rp, rs, npairs = [], [], 0
    for s in seeds:
        idx = pairs(sub, y.loc[sub.index], s)
        if len(idx) < 20:
            continue
        yy = y.loc[idx].values
        ss = score.loc[idx].values
        rp.append(-pearsonr(ss, yy)[0]); rs.append(-spearmanr(ss, yy)[0]); npairs = len(idx) // 2
    return (float(np.mean(rp)) if rp else np.nan, float(np.mean(rs)) if rs else np.nan, npairs)
