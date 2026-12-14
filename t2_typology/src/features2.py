"""Feature round 2 (add-on set, data/feat_v2.parquet, aligned to feat_base rows). Strictly-before-t windows.

A. fine-grained bursts: complaints network-wide / per product / per home site in the last 1, 5, 15, 60 min,
   and other customers' contacts created in the very same second (bulk-created tickets).
B. richer customer history: contacts in last 10 min / 2 h, distinct contact days in 30 / 90 d, mean and min gap
   between earlier contacts, hour and CRM lag of the previous contact, gap between the two previous contacts.
C. BSS recency (as of M-1): months since last churn / suspension / offer change / site change, churns in last 3
   months, new-customer flag.
"""
import numpy as np
import pandas as pd

from features import D, load_contacts, load_all_complaints, load_bss, window_counts, month_add


def build():
    df = load_contacts()
    df["t"] = df.dt.astype("int64") // 10**9
    r = load_all_complaints()
    base = pd.read_parquet(D / "feat_base.parquet", columns=["home_site_key"])
    out = {}

    # ---- A. fine bursts
    W = {"1m": 60, "5m": 300, "15m": 900, "60m": 3600}
    h = window_counts(np.zeros(len(r)), r.t.values, np.zeros(len(df)), df.t.values, W, prefix="nb_all")
    for k in W:
        out[f"nb_all_{k}"] = h[f"nb_all_{k}"].values
    for p in ["maxbox", "mobile"]:
        sub = r[r["prod"] == p]
        h = window_counts(np.zeros(len(sub)), sub.t.values, np.zeros(len(df)), df.t.values, W, prefix="nb")
        for k in W:
            out[f"nb_{p}_{k}"] = h[f"nb_{k}"].values
    # same-second contacts of OTHER customers (network-wide)
    all_ts = r.groupby("t").size()
    own_ts = r.groupby(["msisdn", "t"]).size()
    tot = df.t.map(all_ts).fillna(0).values
    own = df.set_index(["msisdn", "t"]).index.map(own_ts).fillna(0).values
    out["same_sec_others"] = tot - own
    # same minute bucket, earlier seconds only
    out["nb_all_30s"] = window_counts(np.zeros(len(r)), r.t.values, np.zeros(len(df)), df.t.values,
                                      {"30s": 30}, prefix="x")["x_30s"].values
    # home-site short bursts (home site of complainant = BSS M-1 site, recomputed like features.py)
    b = load_bss()[["msisdn", "month", "site"]].dropna()
    r["m1"] = (r.dt.dt.year * 100 + r.dt.dt.month).map(lambda x: month_add(x, -1))
    q = r[["msisdn", "m1"]].reset_index().rename(columns={"m1": "month"}).sort_values("month")
    ls = pd.merge_asof(q, b.sort_values("month"), on="month", by="msisdn", direction="backward")
    r["home_site"] = ls.set_index("index").sort_index().site.values
    h = window_counts(r.home_site.values, r.t.values, base.home_site_key.values, df.t.values,
                      {"15m": 900, "60m": 3600, "3h": 3 * 3600}, prefix="sb")
    for k in ["15m", "60m", "3h"]:
        out[f"sb_{k}"] = h[f"sb_{k}"].values

    # ---- B. customer history detail
    h = window_counts(r.msisdn.values, r.t.values, df.msisdn.values, df.t.values,
                      {"10m": 600, "2h": 7200}, prefix="ch")
    out["ch_10m"] = h.ch_10m.values
    out["ch_2h"] = h.ch_2h.values
    r["day"] = r.t // 86400
    rs = r.sort_values(["msisdn", "t"])
    groups = {k: (g.t.values, g.day.values, g.dt.dt.hour.values,
                  (g.mois_crm // 100 * 12 + g.mois_crm % 100 - (g.dt.dt.year * 12 + g.dt.dt.month)).values)
              for k, g in rs.groupby("msisdn")}
    n = len(df)
    dd30, dd90 = np.zeros(n), np.zeros(n)
    mgap, mingap, prev_hour, prev_lag, gap_prev2 = (np.full(n, np.nan) for _ in range(5))
    for i, (m, t) in enumerate(zip(df.msisdn.values, df.t.values)):
        g = groups.get(m)
        if g is None:
            continue
        ts, days, hours, lags = g
        k = np.searchsorted(ts, t, "left")
        if k == 0:
            continue
        d = days[:k]
        today = t // 86400
        dd30[i] = len(np.unique(d[d >= today - 30]))
        dd90[i] = len(np.unique(d[d >= today - 90]))
        prev_hour[i] = hours[k - 1]
        prev_lag[i] = lags[k - 1]
        if k >= 2:
            gaps = np.diff(ts[:k])
            mgap[i] = np.log1p(gaps.mean())
            mingap[i] = np.log1p(gaps.min())
            gap_prev2[i] = np.log1p(ts[k - 1] - ts[k - 2])
    out.update(dict(cdays_30=dd30, cdays_90=dd90, c_mean_gap=mgap, c_min_gap=mingap, prev_hour=prev_hour,
                    prev_crm_lag=prev_lag, gap_prev2=gap_prev2))

    # ---- C. BSS recency as of M-1
    bb = load_bss().sort_values(["msisdn", "month"])
    bb["churn"] = ((bb.churn_max == 1) | (bb.churn_mobile == 1)).astype(int)
    bb["susp"] = (bb.contract_status != "a").astype(int)
    bb["offer_chg"] = (bb.groupby("msisdn").offer_name.shift() != bb.offer_name) & bb.groupby("msisdn").cumcount().gt(0)
    bb["site_chg"] = (bb.groupby("msisdn").site.shift() != bb.site) & bb.groupby("msisdn").cumcount().gt(0)
    bb["mi"] = bb.month // 100 * 12 + bb.month % 100
    cm = df.dt.dt.year * 12 + df.dt.dt.month  # contact month index; M-1 = cm - 1
    for ev in ["churn", "susp", "offer_chg", "site_chg"]:
        e = bb[bb[ev].astype(bool)][["msisdn", "mi"]].rename(columns={"mi": "t"}).astype({"t": "int64"}).sort_values("t")
        q = pd.DataFrame({"msisdn": df.msisdn.values, "t": (cm - 1).values.astype("int64"),
                          "i": np.arange(n)}).sort_values("t")
        m = pd.merge_asof(q, e.assign(ev_t=e.t), on="t", by="msisdn", direction="backward").set_index("i").sort_index()
        out[f"months_since_{ev}"] = (m.t - m.ev_t).values
    q = df[["msisdn"]].assign(mi=(cm - 1).values)
    j = q.merge(bb[["msisdn", "mi", "churn"]], on=["msisdn", "mi"], how="left")
    c3 = sum(df[["msisdn"]].assign(mi=(cm - k).values).merge(bb[["msisdn", "mi", "churn"]], on=["msisdn", "mi"],
                                                              how="left").churn.fillna(0).values for k in (1, 2, 3))
    out["churn_last3"] = c3
    lt = df[["msisdn"]].assign(mi=(cm - 1).values).merge(
        bb[["msisdn", "mi", "life_time"]], on=["msisdn", "mi"], how="left").life_time.values
    out["new_customer"] = (lt <= 3).astype(float)
    out["new_customer"][np.isnan(lt)] = np.nan

    F = pd.DataFrame(out, index=base.index).astype(np.float32)
    F.to_parquet(D / "feat_v2.parquet")
    print(F.shape)
    print(F.describe().T[["count", "mean"]].round(3).to_string())


if __name__ == "__main__":
    build()
