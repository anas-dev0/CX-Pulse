"""Shared utilities: data matrix, grouped CV folds, metric, weighted-F1 post-processing."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 42
N_FOLDS = 5
MIN_CLASS = 15  # codes rarer than this in train are pooled into OTHER for training (never predicted)

CAT_COLS = ["b1_offer_name", "b1_type_offre", "b1_prgname", "b1_contract_status", "b1_localisation",
            "b1_entity_type_name", "b2_contract_status", "inv_gouv"]
DROP_COLS = ["contact_id", "msisdn", "is_train", "code", "t", "home_site_key", "home_loc_key", "home_site",
             "home_loc", "b1_site"]


def load(feat_file="feat_base.parquet", extra=()):
    F = pd.read_parquet(D / feat_file)
    for e in extra:
        F = F.join(pd.read_parquet(D / f"feat_{e}.parquet"))
    # frequency-encode high-cardinality site
    F["home_site_freq"] = F.home_site.map(F.home_site.value_counts())
    for c in CAT_COLS:
        F[c] = F[c].astype("category")
    tr = F[F.is_train == 1].reset_index(drop=True)
    te = F[F.is_train == 0].reset_index(drop=True)
    return tr, te


def classes(tr):
    vc = tr.code.value_counts()
    keep = sorted(vc[vc >= MIN_CLASS].index)
    cls = keep + ["OTHER"]
    y = tr.code.where(tr.code.isin(keep), "OTHER").map({c: i for i, c in enumerate(cls)}).values
    return cls, y


def folds(tr):
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(sgkf.split(tr, tr.code.where(tr.code.map(tr.code.value_counts()) >= N_FOLDS, "RARE"), tr.msisdn))


def feature_cols(tr):
    return [c for c in tr.columns if c not in DROP_COLS]


def decode(P, cls, w=None):
    P = P.copy()
    P[:, cls.index("OTHER")] = 0  # never predict the pooled bucket
    if w is not None:
        P = P * w
    return np.array(cls)[P.argmax(1)]


def wf1(y_true_codes, y_pred_codes):
    return f1_score(y_true_codes, y_pred_codes, average="weighted", zero_division=0)


def _fast_wf1(t_idx, p_idx, n):
    """exact weighted F1 with integer labels (t_idx may contain ids >= n for codes never predicted)."""
    m = max(t_idx.max(), p_idx.max()) + 1
    sup = np.bincount(t_idx, minlength=m)
    prd = np.bincount(p_idx, minlength=m)
    tp = np.bincount(t_idx[t_idx == p_idx], minlength=m)
    f1 = np.where(sup + prd > 0, 2 * tp / np.maximum(sup + prd, 1), 0)
    return float((f1 * sup).sum() / sup.sum())


def fit_class_weights(P, true_codes, cls, n_iter=3, grid=None):
    """Coordinate ascent on per-class multiplicative weights to maximise weighted F1 of argmax(P*w)."""
    grid = grid if grid is not None else np.array([0.3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0])
    cmap = {c: i for i, c in enumerate(cls) if c != "OTHER"}
    uniq = {c: len(cls) + i for i, c in enumerate(sorted(set(true_codes) - set(cmap)))}
    t_idx = np.array([cmap.get(c, uniq.get(c)) for c in true_codes])
    P = P.copy()
    P[:, cls.index("OTHER")] = 0
    w = np.ones(P.shape[1])
    score = lambda w: _fast_wf1(t_idx, (P * w).argmax(1), len(cls))
    best = score(w)
    order = np.argsort(-P.sum(0))
    for _ in range(n_iter):
        improved = False
        for k in order:
            if cls[k] == "OTHER":
                continue
            base_k = w[k]
            best_k = base_k
            for g in grid:
                w[k] = base_k * g
                s = score(w)
                if s > best + 1e-6:
                    best, best_k, improved = s, w[k], True
            w[k] = best_k
        if not improved:
            break
    return w, best


def honest_pp_gain(P, true_codes, cls, seed=0):
    """Estimate post-processing gain without optimism: fit weights on half the OOF, score the other half (2-way)."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(P))
    a, b = idx[: len(P) // 2], idx[len(P) // 2:]
    scores = []
    for fit, ev in [(a, b), (b, a)]:
        w, _ = fit_class_weights(P[fit], true_codes[fit], cls)
        scores.append((wf1(true_codes[ev], decode(P[ev], cls)), wf1(true_codes[ev], decode(P[ev], cls, w))))
    s = np.array(scores).mean(0)
    return s[0], s[1]


def save_preds(name, oof, test, cls):
    np.save(OUT / f"oof_{name}.npy", oof)
    np.save(OUT / f"test_{name}.npy", test)
    pd.Series(cls).to_csv(OUT / "classes.csv", index=False)
