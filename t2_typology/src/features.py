"""T2 typology - feature engineering.

Every feature for a contact at time t uses only information dated strictly before t
(or the contact's own static fields). Outputs data/feat_base.parquet.

Sources: T2 train/test, all complaints (timestamps only, no typology), BSS (month M-1 / M-2),
incidents + incident sites, site inventory.
"""
import numpy as np
import pandas as pd
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "data"


def load_contacts():
    tr = pd.read_csv(D / "t2/train.csv")
    te = pd.read_csv(D / "t2/test.csv")
    tr["is_train"] = 1
    te["is_train"] = 0
    df = pd.concat([tr, te], ignore_index=True)
    df["dt"] = pd.to_datetime(df.creation_date)
    df["code"] = df.typologie.str.split("-").str[0]
    return df


def load_all_complaints():
    r = pd.concat([
        pd.read_csv(D / "reclamations/reclamations_mobile_2026.csv").assign(prod="mobile"),
        pd.read_csv(D / "reclamations/reclamations_maxbox_2026.csv").assign(prod="maxbox"),
    ], ignore_index=True)
    r["dt"] = pd.to_datetime(r.creation_date)
    r["t"] = r.dt.astype("int64") // 10**9
    return r


def load_bss():
    b = pd.concat([pd.read_csv(D / "bss/bss_mobile_2026.csv"),
                   pd.read_csv(D / "bss/bss_maxbox_2026.csv")], ignore_index=True)
    return b


# ---------------------------------------------------------------- helpers
def window_counts(keys_ref, t_ref, keys_q, t_q, windows, strict=True, prefix="n"):
    """For each query (key, t) count reference events with same key in [t-w, t) per window.
    Also returns secs since previous event and count of all previous events."""
    ref = pd.DataFrame({"k": keys_ref, "t": t_ref}).dropna().sort_values(["k", "t"])
    q = pd.DataFrame({"k": keys_q, "t": t_q, "i": np.arange(len(keys_q))})
    out = {f"{prefix}_prev_all": np.zeros(len(q)), f"{prefix}_secs_since_prev": np.full(len(q), np.nan)}
    for w in windows:
        out[f"{prefix}_{w}"] = np.zeros(len(q))
    windows = dict(windows)
    groups = {k: g.t.values for k, g in ref.groupby("k")}
    side = "left" if strict else "right"
    for k, gq in q.dropna(subset=["k"]).groupby("k"):
        arr = groups.get(k)
        if arr is None:
            continue
        tq = gq.t.values
        idx = gq.i.values
        hi = np.searchsorted(arr, tq, side=side)
        out[f"{prefix}_prev_all"][idx] = hi
        has = hi > 0
        prev = np.where(has, arr[np.maximum(hi - 1, 0)], np.nan)
        out[f"{prefix}_secs_since_prev"][idx] = np.where(has, tq - prev, np.nan)
        for w, ws in windows.items():
            lo = np.searchsorted(arr, tq - ws, side="left")
            out[f"{prefix}_{w}"][idx] = hi - lo
    return pd.DataFrame(out)


W_SHORT = {"1h": 3600, "1d": 86400, "3d": 3 * 86400, "7d": 7 * 86400, "30d": 30 * 86400, "90d": 90 * 86400}


def month_add(m, k):
    y, mm = m // 100, m % 100
    tot = y * 12 + (mm - 1) + k
    return (tot // 12) * 100 + tot % 12 + 1


# ---------------------------------------------------------------- main
def build(df=None, out_name="feat_base.parquet"):
    """df: optional custom contacts (same columns as T2 test + dt, code, is_train); default = T2 train+test."""
    df = load_contacts() if df is None else df.reset_index(drop=True)
    r = load_all_complaints()
    t2_ids = set(df.contact_id)
    r["in_t2"] = r.contact_id.isin(t2_ids)
    df["t"] = df.dt.astype("int64") // 10**9
    F = pd.DataFrame(index=df.index)
    F["contact_id"] = df.contact_id
    F["msisdn"] = df.msisdn
    F["is_train"] = df.is_train
    F["code"] = df.code

    # ---- contact static / calendar
    F["is_mobile"] = (df["product"] == "mobile").astype(int)
    F["plusieurs_lignes"] = df.plusieurs_lignes
    F["has_site_mentionne"] = df.site_mentionne.notna().astype(int)
    F["hour"] = df.dt.dt.hour
    F["minute_of_day"] = df.dt.dt.hour * 60 + df.dt.dt.minute
    F["dow"] = df.dt.dt.dayofweek
    F["dom"] = df.dt.dt.day
    F["month"] = df.dt.dt.month
    F["doy"] = df.dt.dt.dayofyear
    F["sec_zero"] = (df.dt.dt.second == 0).astype(int)
    cm = df.dt.dt.year * 100 + df.dt.dt.month
    F["crm_lag"] = (df.mois_crm // 100 * 12 + df.mois_crm % 100) - (cm // 100 * 12 + cm % 100)
    df["cmonth"] = cm

    # ---- customer contact history (all complaints, timestamps only)
    h = window_counts(r.msisdn.values, r.t.values, df.msisdn.values, df.t.values, W_SHORT, prefix="c")
    F = F.join(h)
    rt2 = r[r.in_t2]
    h2 = window_counts(rt2.msisdn.values, rt2.t.values, df.msisdn.values, df.t.values,
                       {"7d": 7 * 86400, "30d": 30 * 86400}, prefix="ct2")
    F = F.join(h2)
    ra = r[~r.in_t2]
    h3 = window_counts(ra.msisdn.values, ra.t.values, df.msisdn.values, df.t.values,
                       {"1d": 86400, "7d": 7 * 86400, "30d": 30 * 86400}, prefix="cother")
    F = F.join(h3)
    # same-second simultaneous contacts (not after t)
    same = r.groupby(["msisdn", "t"]).size().rename("n_same_ts")
    F["n_same_ts"] = df.set_index(["msisdn", "t"]).index.map(same).fillna(1).values - 1
    # first-ever contact of the customer (CRM seniority)
    first = r.groupby("msisdn").t.min()
    F["days_since_first_contact"] = (df.t - df.msisdn.map(first)) / 86400
    # previous contact attributes
    rs = r.sort_values("t")[["msisdn", "t", "site_mentionne", "in_t2", "mois_crm", "creation_date"]].copy()
    rs["prev_site_m"] = rs.site_mentionne.notna().astype(int)
    q = df[["msisdn", "t"]].reset_index().sort_values("t")
    m = pd.merge_asof(q, rs[["msisdn", "t", "prev_site_m", "in_t2"]].rename(columns={"in_t2": "prev_in_t2"}),
                      on="t", by="msisdn", allow_exact_matches=False)
    m = m.set_index("index").sort_index()
    F["prev_site_m"] = m.prev_site_m.values
    F["prev_in_t2"] = m.prev_in_t2.astype(float).values
    F["c_prev_sitem_cnt"] = window_counts(r[r.site_mentionne.notna()].msisdn.values,
                                          r[r.site_mentionne.notna()].t.values,
                                          df.msisdn.values, df.t.values, {}, prefix="x")["x_prev_all"].values

    # ---- BSS month M-1 and M-2
    b = load_bss()
    b = b.sort_values(["msisdn", "month"])
    num_cols = ["life_time", "flag_facturation", "flag_30", "churn_max", "churn_mobile", "usage_voix", "total_in",
                "total_usage_data", "total_option", "total_sos", "total_bonus", "total_transfert", "total_forfait",
                "total_others", "revenu_op_voix", "revenu_op_data", "revenu_op_2en1", "montant_remb_sos_data",
                "montant_remb_sos_voix", "montant_remb_sos_2en1", "montant_achat_sos_data", "montant_achat_sos_voix",
                "montant_achat_sos_2en1", "rev_data", "total_rev_rbt", "revenu_conso", "total_rev_api", "total_rev_vas",
                "revenu_total", "total_recharge", "contrat_change"]
    cat_cols = ["offer_name", "type_offre", "prgname", "contract_status", "localisation", "site", "entity_type_name"]
    b["churn_any"] = ((b.churn_max == 1) | (b.churn_mobile == 1)).astype(int)
    b["status_s"] = (b.contract_status == "s").astype(int)
    b["cum_churn"] = b.groupby("msisdn").churn_any.cumsum()
    b["cum_susp"] = b.groupby("msisdn").status_s.cumsum()
    b["n_months"] = b.groupby("msisdn").cumcount() + 1
    b["offer_changed"] = (b.groupby("msisdn").offer_name.shift() != b.offer_name).astype(int)
    b.loc[b.groupby("msisdn").cumcount() == 0, "offer_changed"] = 0
    b["cum_offer_change"] = b.groupby("msisdn").offer_changed.cumsum()
    b["site_changed"] = (b.groupby("msisdn").site.shift() != b.site).astype(int)
    b["entity_name_freq"] = b.entity_name.map(b.entity_name.value_counts())
    keep = ["msisdn", "month"] + num_cols + cat_cols + ["churn_any", "cum_churn", "cum_susp", "n_months",
                                                         "offer_changed", "cum_offer_change", "site_changed",
                                                         "entity_name_freq"]
    b = b[keep]
    df["m1"] = df.cmonth.map(lambda x: month_add(x, -1))
    df["m2"] = df.cmonth.map(lambda x: month_add(x, -2))
    df["m3"] = df.cmonth.map(lambda x: month_add(x, -3))
    b1 = b.rename(columns={c: f"b1_{c}" for c in keep if c not in ("msisdn", "month")})
    j1 = df[["msisdn", "m1"]].merge(b1, left_on=["msisdn", "m1"], right_on=["msisdn", "month"], how="left")
    b2 = b[["msisdn", "month"] + num_cols + ["contract_status", "churn_any"]].rename(
        columns={c: f"b2_{c}" for c in num_cols + ["contract_status", "churn_any"]})
    j2 = df[["msisdn", "m2"]].merge(b2, left_on=["msisdn", "m2"], right_on=["msisdn", "month"], how="left")
    b3 = b[["msisdn", "month", "total_usage_data", "revenu_total", "total_recharge", "usage_voix"]].rename(
        columns={c: f"b3_{c}" for c in ["total_usage_data", "revenu_total", "total_recharge", "usage_voix"]})
    j3 = df[["msisdn", "m3"]].merge(b3, left_on=["msisdn", "m3"], right_on=["msisdn", "month"], how="left")
    for c in [c for c in j1.columns if c.startswith("b1_")]:
        F[c] = j1[c].values
    F["b_in_bss"] = j1["month"].notna().astype(int).values
    for c in ["total_usage_data", "revenu_total", "total_recharge", "usage_voix", "total_in", "total_forfait",
              "total_option", "total_bonus", "rev_data", "revenu_conso"]:
        v1, v2 = j1[c].values if c in j1 else None, None
        v1 = F[f"b1_{c}"].values
        v2 = j2[f"b2_{c}"].values
        F[f"d12_{c}"] = np.log1p(np.nan_to_num(v1, nan=0).clip(0)) - np.log1p(np.nan_to_num(v2, nan=0).clip(0))
        F.loc[np.isnan(v1) | np.isnan(v2), f"d12_{c}"] = np.nan
        F[f"rk_{c}"] = v1 / (v2 + 1)
    for c in ["total_usage_data", "revenu_total", "total_recharge", "usage_voix"]:
        F[f"d13_{c}"] = np.log1p(np.nan_to_num(F[f"b1_{c}"].values, nan=0).clip(0)) - \
            np.log1p(np.nan_to_num(j3[f"b3_{c}"].values, nan=0).clip(0))
    F["b2_contract_status"] = j2.b2_contract_status.values
    F["b2_churn_any"] = j2.b2_churn_any.values
    F["status_change_12"] = (F.b1_contract_status.astype(str) != F.b2_contract_status.astype(str)).astype(int)
    F["share_option_data"] = F.b1_total_option / (F.b1_total_usage_data + 1)
    F["share_bonus_data"] = F.b1_total_bonus / (F.b1_total_usage_data + 1)
    F["share_forfait_data"] = F.b1_total_forfait / (F.b1_total_usage_data + 1)
    F["sos_any"] = (F[[c for c in F.columns if c.startswith("b1_montant_")]].fillna(0).sum(axis=1) > 0).astype(int)
    # usage rank within product (amounts masked)
    for c in ["b1_total_usage_data", "b1_revenu_total", "b1_total_recharge", "b1_usage_voix"]:
        F[f"pr_{c}"] = F.groupby("is_mobile")[c].rank(pct=True)

    # home site = BSS site at M-1, else latest BSS site before contact month
    last_site = b.dropna(subset=["site"])[["msisdn", "month", "site", "localisation"]]
    q = df[["msisdn", "m1"]].reset_index().rename(columns={"m1": "month"}).sort_values("month")
    ls = pd.merge_asof(q, last_site.sort_values("month"), on="month", by="msisdn", direction="backward")
    ls = ls.set_index("index").sort_index()
    df["home_site"] = ls.site.values
    df["home_loc"] = ls.localisation.values
    F["home_site"] = df.home_site
    F["home_loc"] = df.home_loc
    F["site_m_eq_home"] = (df.site_mentionne == df.home_site).astype(int)

    # ---- inventory of home site
    inv = pd.read_csv(D / "inventaire/inventaire_sites.csv").set_index("site_code")
    for c in ["cellules_2g", "cellules_3g", "cellules_4g", "cellules_5g", "latitude", "longitude"]:
        F[f"inv_{c}"] = df.home_site.map(inv[c]).values
    F["inv_gouv"] = df.home_site.map(inv["gouvernorat"]).values

    # ---- incidents
    inc = pd.read_csv(D / "incidents/incidents_2026.csv")
    isites = pd.read_csv(D / "incidents/incidents_sites_2026.csv")
    inc["ts"] = pd.to_datetime(inc.date_debut).astype("int64") // 10**9
    inc["te"] = pd.to_datetime(inc.date_fin, errors="coerce").astype("int64") // 10**9
    crit_map = {"Mineur": 1, "Majeur": 2, "Critique": 3}
    inc["crit"] = inc.criticite.map(crit_map).fillna(0)
    isites = isites.merge(inc[["incident_id", "ts", "te", "crit", "duree_min", "famille", "services", "type"]],
                          on="incident_id", how="left")
    isites["te"] = np.where(isites.te < 0, np.nan, isites.te)
    W_INC = {"1d": 86400, "3d": 3 * 86400, "7d": 7 * 86400, "30d": 30 * 86400}
    for key, kname in [(df.home_site.values, "inc_home"), (df.site_mentionne.values, "inc_sitem")]:
        h = window_counts(isites.site_code.values, isites.ts.values, key, df.t.values, W_INC, prefix=kname)
        F = F.join(h)
    # incidents ongoing at t on home site + severity and duration of last incident
    isx = isites.dropna(subset=["site_code"]).sort_values("ts")
    q = pd.DataFrame({"site_code": df.home_site.values, "t": df.t.values, "i": np.arange(len(df))}).dropna()
    q = q.sort_values("t")
    m = pd.merge_asof(q, isx[["site_code", "ts", "te", "crit", "duree_min"]].rename(columns={"ts": "t"}).assign(tstart=lambda x: x.t),
                      on="t", by="site_code", direction="backward")
    m = m.set_index("i").reindex(np.arange(len(df)))
    F["inc_home_last_crit"] = m.crit.values
    F["inc_home_last_dur"] = m.duree_min.values
    F["inc_home_ongoing"] = ((m.te.values > df.t.values) | (m.te.isna().values & m.tstart.notna().values)).astype(int)
    F["inc_home_secs_since_end"] = df.t.values - m.te.values
    # incidents anywhere in governorate in last 1d / 3d
    site_gouv = inv["gouvernorat"]
    isites["gouv"] = isites.site_code.map(site_gouv)
    h = window_counts(isites.gouv.values, isites.ts.values, F.inv_gouv.values, df.t.values,
                      {"1d": 86400, "3d": 3 * 86400}, prefix="inc_gouv")
    F = F.join(h[["inc_gouv_1d", "inc_gouv_3d"]])
    # service-type (national) incidents in last 1d/3d
    srv = inc[inc.type == "service"]
    h = window_counts(np.zeros(len(srv)), srv.ts.values, np.zeros(len(df)), df.t.values,
                      {"1d": 86400, "3d": 3 * 86400}, prefix="inc_srv")
    F = F.join(h[["inc_srv_1d", "inc_srv_3d"]])
    # incidents hitting 5G / 4G at home site in 7d
    for tech in ["5G", "4G"]:
        sub = isites[isites.services.fillna("").str.contains(tech)]
        h = window_counts(sub.site_code.values, sub.ts.values, df.home_site.values, df.t.values,
                          {"7d": 7 * 86400}, prefix=f"inc_home_{tech}")
        F[f"inc_home_{tech}_7d"] = h[f"inc_home_{tech}_7d"].values

    # ---- site / network-level complaint volume (timestamps of all complaints, any customer)
    # map each complaint to the customer's home site of the previous month
    r["cmonth"] = r.dt.dt.year * 100 + r.dt.dt.month
    r["m1"] = r.cmonth.map(lambda x: month_add(x, -1))
    q = r[["msisdn", "m1"]].reset_index().rename(columns={"m1": "month"}).sort_values("month")
    ls = pd.merge_asof(q, last_site.sort_values("month"), on="month", by="msisdn", direction="backward")
    ls = ls.set_index("index").sort_index()
    r["home_site"] = ls.site.values
    r["home_loc"] = ls.localisation.values
    W_SITE = {"6h": 6 * 3600, "1d": 86400, "3d": 3 * 86400, "7d": 7 * 86400}
    h = window_counts(r.home_site.values, r.t.values, df.home_site.values, df.t.values, W_SITE, prefix="site_c")
    F = F.join(h)
    h = window_counts(r.home_loc.values, r.t.values, df.home_loc.values, df.t.values,
                      {"1h": 3600, "6h": 6 * 3600, "1d": 86400}, prefix="loc_c")
    F = F.join(h[["loc_c_1h", "loc_c_6h", "loc_c_1d"]])
    for p in ["mobile", "maxbox"]:
        sub = r[r["prod"] == p]
        h = window_counts(np.zeros(len(sub)), sub.t.values, np.zeros(len(df)), df.t.values,
                          {"1h": 3600, "6h": 6 * 3600, "1d": 86400, "7d": 7 * 86400}, prefix=f"net_{p}")
        F = F.join(h.drop(columns=[f"net_{p}_prev_all", f"net_{p}_secs_since_prev"]))
    # T2-family contacts network-wide (vs "autre")
    h = window_counts(np.zeros(len(rt2)), rt2.t.values, np.zeros(len(df)), df.t.values,
                      {"1h": 3600, "1d": 86400}, prefix="net_t2")
    F = F.join(h[["net_t2_1h", "net_t2_1d"]])
    F["site_c_ratio_1d_7d"] = F.site_c_1d / (F.site_c_7d + 1)
    F["net_ratio_1d_7d"] = F.net_maxbox_1d / (F.net_maxbox_7d + 1)

    # store helper columns for label-based (out-of-fold) features
    F["t"] = df.t.values
    F["home_site_key"] = df.home_site.values
    F["home_loc_key"] = df.home_loc.values
    F.to_parquet(D / out_name)
    print(F.shape)
    return F


if __name__ == "__main__":
    build()
