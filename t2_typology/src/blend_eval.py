"""Compare blend candidates: log-loss-optimal weights, then decision-weight gain averaged over 5 half-splits."""
import sys
import numpy as np
from scipy.optimize import minimize
from common import OUT, load, classes, honest_pp_gain

tr, te = load()
cls, y = classes(tr)
true = tr.code.values
for spec in sys.argv[1:]:
    name, ms = spec.split("=")
    ms = ms.split(",")
    O = [np.load(OUT / f"oof_{m}.npy") for m in ms]
    ll = lambda w: -np.mean(np.log(np.clip(sum(a * o for a, o in zip(w, O))[np.arange(len(y)), y], 1e-12, 1)))
    w = minimize(ll, np.ones(len(O)) / len(O), method="SLSQP", bounds=[(0, 1)] * len(O),
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}]).x
    P = sum(a * o for a, o in zip(w, O))
    r = [honest_pp_gain(P, true, cls, seed=s)[1] for s in range(5)]
    print(f"{name:10s} logloss={ll(w):.4f} pp={np.mean(r):.4f}±{np.std(r):.4f} w={dict(zip(ms, np.round(w, 2)))}", flush=True)
