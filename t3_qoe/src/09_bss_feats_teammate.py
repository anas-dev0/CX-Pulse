# Copied from ~/t3_qoe_v2/src/09_explore.py (teammate), 14/12/2026, so that v30c rebuilds from this repo alone.
"""Which extra indicators add to the line-state logit? Logistic weights fitted on Jul->Aug + Aug->Sep matched pairs, evaluated on Sep->Oct. Aggregates only."""
import duckdb, numpy as np, pandas as pd, json, warnings; warnings.filterwarnings("ignore")
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
D = "/home/ubuntu/t1_churn/data"; MONTHS = [202601 + i for i in range(10)]
def pm(m, k): y, mo = divmod(m, 100); t = y * 12 + mo - 1 - k; return (t // 12) * 100 + t % 12 + 1
c = duckdb.connect(); c.execute("SET threads=3; SET memory_limit='6GB'")
SPEC = {"mobile": ("lot_bss_mobile", "churn_mobile"), "maxbox": ("lot_bss_maxbox", "churn_max")}
def load(prod):
    f, ycol = SPEC[prod]; mob = prod == "mobile"
    b = c.execute(f"""SELECT msisdn, month, {ycol}::DOUBLE y, contract_status st, offer_name, any_value(life_time) lt, coalesce(total_usage_data,0) dat, site,
      {'flag_30 fl, coalesce(usage_voix,0) v, coalesce(total_in,0) vin, coalesce(total_recharge,0) rch, coalesce(incoming_contacts,0) ic, coalesce(outgoing_contacts,0) oc, type_offre' if mob else 'NULL::INT fl, 0::DOUBLE v, 0::DOUBLE vin, 0::DOUBLE rch, 0::DOUBLE ic, 0::DOUBLE oc, NULL::VARCHAR type_offre'}
      FROM '{D}/{f}.parquet' GROUP BY ALL""").df()
    k = c.execute(f"""SELECT msisdn, strftime(creation_date::TIMESTAMP,'%Y%m')::INT AS month, count(*) n, count(*) FILTER (type_reclamation='Réclamation technique') nt,
       count(*) FILTER (type_reclamation='Résiliation') nr FROM '{D}/reclamations_{prod}_2026.parquet' GROUP BY ALL""").df()
    return b, k
def feats(prod, A, T, B, K):
    mob = prod == "mobile"
    g = lambda m, col: B[B.month == m].set_index("msisdn")[col]
    a = B[B.month == A].set_index("msisdn")
    d = pd.DataFrame(index=a.index); d["offer_name"] = a.offer_name; d["life_time"] = a["lt"]; d["dat"] = a.dat; d["v"] = a.v
    d["y"] = g(T, "y").reindex(d.index) if T in MONTHS else np.nan
    st = lambda m: g(m, "st").reindex(d.index).fillna("?"); fl = lambda m: g(m, "fl").reindex(d.index).fillna(-1).astype(int).astype(str)
    d["state"] = (st(A) + fl(A) + "|" + st(pm(A, 1)) + fl(pm(A, 1))) if mob else (st(A) + st(pm(A, 1)) + st(pm(A, 2)))
    ys = pd.concat([g(pm(A, i), "y").reindex(d.index).fillna(0) for i in range(0, 6)], axis=1)
    d["f_churn6"] = ys.sum(1); d["f_churn_prev5"] = ys.iloc[:, 1:].sum(1)
    d["f_since"] = np.select([ys.iloc[:, i] > 0 for i in range(6)], list(range(6)), 6)
    kk = K.pivot_table(index="msisdn", columns="month", values=["n", "nt", "nr"], fill_value=0)
    cm = lambda col, m: kk[(col, m)].reindex(d.index).fillna(0) if (col, m) in kk.columns else pd.Series(0.0, index=d.index)
    d["f_cA"] = np.log1p(cm("n", A)); d["f_c3"] = np.log1p(sum(cm("n", pm(A, i)) for i in range(0, 3)))
    d["f_tech3"] = np.log1p(sum(cm("nt", pm(A, i)) for i in range(0, 3))); d["f_res3"] = np.log1p(sum(cm("nr", pm(A, i)) for i in range(0, 3)))
    d["f_cT"] = np.log1p(cm("n", T))
    d["f_lt"] = np.log1p(pd.to_numeric(d["life_time"], errors="coerce").fillna(0))
    ratio = lambda col: np.log1p(a[col].reindex(d.index)) - np.log1p(sum(g(pm(A, i), col).reindex(d.index).fillna(0) for i in (1, 2, 3)) / 3)
    d["f_dat"] = ratio("dat")
    if mob:
        for n_, col in (("f_rch", "rch"), ("f_in", "vin"), ("f_out", "v"), ("f_ic", "ic")): d[n_] = ratio(col)
        d["f_post"] = (a.type_offre.reindex(d.index) != "PREPAYE").astype(float)
    sc = B[B.month == A].groupby("site").y.mean(); d["f_site"] = a.site.map(sc).reindex(d.index)
    return d.reset_index()
def matched(d, seed=0):
    d = d[d.y.notna()].copy()
    d["ten"] = pd.cut(d["life_time"].fillna(-1), [-2, 0, 3, 12, 24, 60, 1e9], labels=False)
    d["vq"] = pd.qcut((d.dat + d.v * 50).rank(method="first"), 10, labels=False)
    d["s"] = d.offer_name.astype(str) + d.ten.astype(str) + d.vq.astype(str)
    pos = d[d.y == 1]; neg = d[d.y == 0].sample(frac=1, random_state=seed)
    pos = pos.assign(r=pos.groupby("s").cumcount()); neg = neg.assign(r=neg.groupby("s").cumcount())
    m = pos.reset_index().merge(neg.reset_index(), on=["s", "r"], suffixes=("_p", "_n"))
    return d.loc[list(m.index_p) + list(m.index_n)]
if __name__ == "__main__":
    for prod in ("mobile", "maxbox"):
        B, K = load(prod)
        tr = pd.concat([matched(feats(prod, a, t, B, K)) for a, t in ((202607, 202608), (202608, 202609))]); va = matched(feats(prod, 202609, 202610, B, K))
        g = tr.groupby("state").y.agg(["sum", "count"]); stay = (g["count"] - g["sum"] + 1) / (g["count"] + 2)
        for d in (tr, va): d["lg"] = (np.log(d.state.map(stay).fillna(.5) / (1 - d.state.map(stay).fillna(.5)))).astype(float)
        F = [k for k in tr.columns if k.startswith("f_")]
        mu, sd = tr[F].mean(), tr[F].std().replace(0, 1)
        Z = lambda d: ((d[F] - mu) / sd).fillna(0).clip(-4, 4)
        ev = lambda s, d: (round(-pearsonr(np.asarray(s, float), d.y.astype(float))[0], 4), round(-spearmanr(np.asarray(s, float), d.y.astype(float))[0], 4))
        print(f"== {prod}: train pairs {len(tr)//2}, val pairs {len(va)//2}; state-only VAL (P,S) {ev(va.lg.values, va)}")
        lr = LogisticRegression(C=0.3, max_iter=2000).fit(np.c_[tr.lg.astype(float), Z(tr).astype(float)], tr.y)
        full = lambda d: -(np.c_[d.lg, Z(d)] @ lr.coef_[0])
        print("   all features VAL", ev(-full(va), va) if False else ev(-(np.c_[va.lg.astype(float), Z(va).astype(float)] @ lr.coef_[0]), va), "| coefs(state, then z):", dict(zip(["lg"] + F, lr.coef_[0].round(2))))
        for k in F:
            l1 = LogisticRegression(C=0.3).fit(np.c_[tr.lg.astype(float), Z(tr)[k].astype(float)], tr.y); s = -(np.c_[va.lg.astype(float), Z(va)[k].astype(float)] @ l1.coef_[0])
            print(f"     +{k:12s} coef {l1.coef_[0][1]:+.2f}  VAL {ev(-s, va)}")
