"""Blend saved model probabilities, apply weighted-F1 class-weight post-processing, write the submission.

usage: python src/ensemble.py xgb_full cat_full ftt seqtr [--out submission_t2.csv]
Blend weights: non-negative, sum to 1, chosen by minimising OOF log-loss (scipy SLSQP).
Class weights: coordinate ascent on the blended OOF (honest gain reported via 2-way half-split).
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from common import ROOT, OUT, load, classes, decode, wf1, fit_class_weights, honest_pp_gain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", default="submission_t2.csv")
    ap.add_argument("--bag", type=int, default=0, help="fit the per-class weights on N customer bootstraps, geometric mean")
    args = ap.parse_args()
    tr, te = load()
    cls, y = classes(tr)
    true = tr.code.values
    O = [np.load(OUT / f"oof_{m}.npy") for m in args.models]
    T = [np.load(OUT / f"test_{m}.npy") for m in args.models]
    for m, o in zip(args.models, O):
        print(f"{m:15s} wF1={wf1(true, decode(o, cls)):.4f}")

    def ll(w):
        P = sum(wi * o for wi, o in zip(w, O))
        return -np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)))

    n = len(O)
    res = minimize(ll, np.ones(n) / n, method="SLSQP", bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    w = res.x
    P = sum(wi * o for wi, o in zip(w, O))
    PT = sum(wi * t for wi, t in zip(w, T))
    raw = wf1(true, decode(P, cls))
    h_raw, h_pp = honest_pp_gain(P, true, cls)
    cw, pp_full = fit_class_weights(P, true, cls)
    if args.bag:
        # stabler decision rule: weights fitted on customer-level bootstrap samples, combined by geometric mean
        cust = tr.msisdn.values; uc = np.unique(cust); rng = np.random.RandomState(0)
        pos = {c: np.where(cust == c)[0] for c in uc}
        logs = []
        for _ in range(args.bag):
            idx = np.concatenate([pos[c] for c in rng.choice(uc, len(uc))])
            wb, _ = fit_class_weights(P[idx], true[idx], cls)
            logs.append(np.log(np.clip(wb, 1e-6, None)))
        cw = np.exp(np.mean(logs, 0))
        pp_full = wf1(true, decode(P, cls, cw))
        print(f"bagged class weights over {args.bag} bootstraps; in-sample pp {pp_full:.4f}")
    print("blend weights", dict(zip(args.models, np.round(w, 3))))
    print(f"blend OOF wF1 raw={raw:.4f}  half-split raw={h_raw:.4f} -> pp={h_pp:.4f}  (in-sample pp={pp_full:.4f})")

    pred = decode(PT, cls, cw)
    # write the full typology label exactly as in train: the scorer parses the code before the first "-" in both
    # truth and submission, so this matches even for codes stored with a trailing space ("RES773 - ...")
    raw_tr = pd.read_csv(ROOT / "data/t2/train.csv", usecols=["typologie"])
    full = raw_tr.assign(c=raw_tr.typologie.str.split("-").str[0]).groupby("c").typologie.first()
    labels = pd.Series(pred).map(full)
    assert labels.notna().all()
    assert (labels.str.split("-").str[0].values == pred).all()
    sub = pd.DataFrame({"contact_id": te.contact_id.values, "typologie": labels.values})
    sample = pd.read_csv(ROOT / "data/t2/sample_submission.csv")
    assert len(sub) == len(sample) and set(sub.contact_id) == set(sample.contact_id), "ids mismatch"
    sub = sample[["contact_id"]].merge(sub, on="contact_id", how="left")
    assert sub.typologie.notna().all()
    (ROOT / "submissions").mkdir(exist_ok=True)
    sub.to_csv(ROOT / "submissions" / args.out, index=False)
    np.save(OUT / "test_blend.npy", PT)
    np.save(OUT / "oof_blend.npy", P)
    meta = dict(models=args.models, blend_weights=dict(zip(args.models, map(float, w))), oof_wF1_raw=raw,
                halfsplit_raw=h_raw, halfsplit_pp=h_pp, class_weights=dict(zip(cls, map(float, cw))))
    json.dump(meta, open(OUT / f"ensemble_{args.out.replace('.csv', '')}.json", "w"), indent=1)
    dist = pd.Series(pred).value_counts(normalize=True).head(10).round(3).to_dict()
    print("test prediction mix:", dist)
    print("train label mix   :", tr.code.value_counts(normalize=True).head(10).round(3).to_dict())
    print("wrote", ROOT / "submissions" / args.out)


if __name__ == "__main__":
    main()
