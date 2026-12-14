"""Shared loading / CV / metrics for T1. Validation mimics the hub: train customers' October labels are split in 5
stratified folds; every fit sees all customers' snapshots with labels <= Sep (test customers included, as at
submission time) + the in-fold October rows. OOF AP is computed on all 111,307 train customers (non-risk -> bottom)."""
import gc, numpy as np, pandas as pd, duckdb
from sklearn.metrics import average_precision_score as ap
from sklearn.model_selection import StratifiedKFold

CAT = ["ligne_pdt", "offer_name", "type_offre", "prgname", "entity_type_name", "localisation", "cs0", "cs1", "cs2", "cs3"]
DROP = {"msisdn", "month", "mi", "y_next", "month_next", "at_risk", "site", "entity_name", "y0"}
SEED = 42

KPI = ["thr4", "thr4_p10", "bad_thr4", "prb4", "cong4", "cqi4", "badcqi4", "drop4", "baddrop4", "erab4", "rrc4",
       "delay4", "ulint4", "vol4", "users4", "integ4", "ncell4", "ncd4", "thr5", "thr5_p10", "bad_thr5", "prb5", "cong5",
       "cqi5", "badcqi5", "drop5", "sgnb5", "delay5", "ulbler5", "vol5", "users5", "integ5", "ncell5"]

def gpu_free_mb():
    import subprocess
    try: return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True).stdout.split()[0])
    except Exception: return 0

def pick_device(need_mb=4000):
    """XGB_DEVICE=auto: use the shared T4 only when it has head-room, else CPU (avoids OOM-killing a run mid-way)."""
    import os
    d = os.environ.get("XGB_DEVICE", "cuda")
    if d == "auto": d = "cuda" if gpu_free_mb() > need_mb else "cpu"
    print("xgb device:", d, flush=True); return d

def wait_gpu(need_mb=6000, poll=60):
    import time
    while gpu_free_mb() < need_mb: time.sleep(poll)

def load(min_month=None):
    """env switches for ablations: EXTRA=1 joins data/feat_x.parquet; EXCL=kpi drops the radio KPI block;
    TOPK=n keeps the n best features by LightGBM v1 gain (+ any extra block); MINM=yyyymm first as-of month."""
    import os
    min_month = min_month or int(os.environ.get("MINM", 202602))
    x = "LEFT JOIN 'data/feat_x.parquet' x USING (msisdn, month)" if os.environ.get("EXTRA") == "1" else ""
    co = os.environ.get("COH") == "1"                       # activation-cohort block (data/feat_c.parquet)
    xi, xk, xj = os.environ.get("INT") == "1", os.environ.get("K23") == "1", os.environ.get("J") == "1"   # J: incident detail + inventory (feat_j)
    #   # INT: interaction hazards (feat_i), K23: 2G/3G site KPIs (feat_k23)
    prod = f" AND f.ligne_pdt = '{os.environ['PROD']}'" if os.environ.get("PROD") else ""   # PROD=Mobile|FWA 5G: single-product model
    c = duckdb.connect(); c.execute("SET threads=4; SET memory_limit='6GB'")
    df = c.execute(f"""SELECT f.*, {"x.* EXCLUDE (msisdn, month)," if x else ""} {"co.* EXCLUDE (msisdn, month)," if co else ""} {"xi.* EXCLUDE (msisdn, month)," if xi else ""} {"xk.* EXCLUDE (msisdn, month)," if xk else ""} {"xj.* EXCLUDE (msisdn, month)," if xj else ""} tr.msisdn IS NOT NULL is_train, te.msisdn IS NOT NULL is_test
        FROM 'data/feat.parquet' f {x} {"LEFT JOIN 'data/feat_c.parquet' co USING (msisdn, month)" if co else ""} {"LEFT JOIN 'data/feat_i.parquet' xi USING (msisdn, month)" if xi else ""} {"LEFT JOIN 'data/feat_k23.parquet' xk USING (msisdn, month)" if xk else ""} {"LEFT JOIN 'data/feat_j.parquet' xj USING (msisdn, month)" if xj else ""} LEFT JOIN 'data/train.parquet' tr USING (msisdn) LEFT JOIN 'data/test.parquet' te USING (msisdn)
        WHERE at_risk AND month >= {min_month}{prod}""").df()
    if os.environ.get("EXCL") == "kpi":
        df = df.drop(columns=[k for k in df.columns if k in KPI or (k.endswith("_d1") and k[:-3] in KPI)])
    if os.environ.get("TOPK"):
        imp = pd.read_csv("out/imp_lgb_v1.csv", index_col=0).iloc[:, 0].sort_values(ascending=False)
        keep = set(imp.index[:int(os.environ["TOPK"])])
        import pyarrow.parquet as pq
        extra = set(pq.read_schema("data/feat_x.parquet").names) if x else set()
        df = df.drop(columns=[k for k in df.columns if k not in keep | extra | DROP | {"is_train", "is_test", "ligne_pdt"}])
    for col in df.columns:
        if col in CAT: df[col] = df[col].astype("category")
        elif df[col].dtype == "float64" or df[col].dtype == "int64" and col not in ("month", "mi"): df[col] = df[col].astype("float32")
    snap = (df.month <= 202608) & df.y_next.notna()
    octo = (df.month == 202609) & df.is_train
    test = (df.month == 202609) & df.is_test
    cols = [x for x in df.columns if x not in DROP | {"is_train", "is_test"}]
    return df, snap.values, octo.values, test.values, cols

def folds(df_oct, k=5):
    """deterministic in msisdn (independent of row order), so every model shares the same folds."""
    o = np.argsort(df_oct.msisdn.values.astype(str), kind="stable")
    strata = (df_oct.ligne_pdt.astype(str).values + df_oct.y_next.astype(int).astype(str).values)[o]
    return [(o[a], o[b]) for a, b in StratifiedKFold(k, shuffle=True, random_state=SEED).split(np.zeros(len(o)), strata)]

def full_eval(oct_ids, oct_score):
    """AP over all train customers: risk-set customers get the model score, the rest go to the bottom."""
    tr = pd.read_parquet("data/train.parquet")
    s = tr.msisdn.map(pd.Series(oct_score, index=oct_ids)).fillna(-1e9).values
    y = tr.churn_oct.values; p = tr.ligne_pdt.values
    out = {"AP": ap(y, s)}
    for prod in ("Mobile", "FWA 5G"):
        m = p == prod; out[f"AP_{prod}"] = ap(y[m], s[m])
    o = np.argsort(-s); n = len(s) // 100
    out["lift@1%"] = y[o[:n]].mean() / y.mean()
    return {k: round(float(v), 4) for k, v in out.items()}

def save_preds(name, oct_ids, oof, test_ids, test_score):
    pd.DataFrame({"msisdn": oct_ids, "oof": oof}).to_parquet(f"out/oof_{name}.parquet")
    pd.DataFrame({"msisdn": test_ids, "score": test_score}).to_parquet(f"out/test_{name}.parquet")
