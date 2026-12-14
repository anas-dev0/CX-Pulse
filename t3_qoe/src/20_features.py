"""Per-customer QoE / QoS indicators (one row per customer of customers.csv).
Every indicator is a rate of bad events ("higher = worse"), smoothed toward the product average
with a prior of PRIOR events so that customers with few sessions are not pushed to extremes."""
import duckdb, glob, numpy as np, pandas as pd

PRIOR = 20
c = duckdb.connect()
c.execute("SET threads=3")
import os
MB = sorted(f for f in glob.glob("data/up_maxbox_2026-*.parquet") if os.path.getsize(f) > 1000)  # finished day files only
UPSRC = "SELECT *, 'mobile' prod FROM 'data/up_mobile.parquet'" + (
    f" UNION ALL BY NAME SELECT *, 'maxbox' prod FROM read_parquet({MB})" if MB else "")
UPCELL = "SELECT msisdn, day, cell, n FROM 'data/up_mobile.parquet'" + (
    f" UNION ALL SELECT msisdn, day, cell, n FROM read_parquet({MB})" if MB else "")
print("maxbox day files:", len(MB))

# ---- data sessions: sum the (customer, day, cell) counts --------------------------------------------------------
up = c.execute(f"""
SELECT msisdn, any_value(prod) prod, count(DISTINCT day) up_days, count(DISTINCT cell) up_cells,
  sum(n) n, sum(dl_kb) dl_kb, sum(n_2g) n_2g, sum(n_3g) n_3g, sum(n_4g) n_4g, sum(n_5g) n_5g,
  sum(thr_n) thr_n, sum(thr_lnsum) thr_lnsum, sum(thr_lt500) thr_lt500, sum(thr_lt1000) thr_lt1000,
  sum(thr_lt2000) thr_lt2000, sum(thr_lt5000) thr_lt5000, sum(ulthr_n) ulthr_n, sum(ulthr_lt100) ulthr_lt100,
  sum(rtt_n) rtt_n, sum(rtt_sum_ms) rtt_sum_ms, sum(rtt_gt100) rtt_gt100, sum(rtt_gt200) rtt_gt200, sum(rtt_gt500) rtt_gt500,
  sum(rtx_n) rtx_n, sum(rtx_sum) rtx_sum, sum(rtx_gt1) rtx_gt1, sum(rtx_gt5) rtx_gt5, sum(ulrtx_gt5) ulrtx_gt5,
  sum(loss_n) loss_n, sum(loss_gt0) loss_gt0, sum(loss_gt1) loss_gt1, sum(ulloss_gt1) ulloss_gt1,
  sum(jit_n) jit_n, sum(uljit_gt100) uljit_gt100, sum(dljit_gt30) dljit_gt30,
  sum(dns_n) dns_n, sum(dns_fail) dns_fail, sum(dns_slow) dns_slow,
  sum(page_n) page_n, sum(page_fail) page_fail, sum(resp_fail) resp_fail,
  sum(get_req) get_req, sum(get_ok) get_ok, sum(presp_n) presp_n, sum(presp_gt1s) presp_gt1s, sum(pbrow_gt3s) pbrow_gt3s,
  sum(http_n) http_n, sum(http_err) http_err, sum(strm_n) strm_n, sum(strm_stall) strm_stall,
  sum(im_n) im_n, sum(im_slow) im_slow, sum(voip_n) voip_n, sum(voipq_sum) voipq_sum
FROM ({UPSRC})
GROUP BY msisdn""").df()

# ---- network exposure: the KPI grade of the exact cell on the exact day of each session ------------------------
net = c.execute(f"""
WITH s AS (
  {UPCELL}
  UNION ALL SELECT msisdn, day, cell, calls AS n FROM 'data/voice.parquet'
), kd AS (SELECT cell, day, avg(kpi_score) kpi_score, max(n_bad) n_bad, max(g_thr) g_thr, max(g_prb) g_prb,
                 max(g_cqi) g_cqi, max(g_drop) g_drop FROM 'data/kpi_cellday.parquet' GROUP BY ALL),
kh AS (SELECT cell, day, sum(bh_degr) bh_degr, sum(bh) bh, sum(h_down) h_down, sum(h_cong) h_cong, sum(hours) AS n_hours
       FROM 'data/kpi_cellday_hourly.parquet' GROUP BY ALL),
inc AS (SELECT site_code, day, sum(inc_min) inc_min, sum(n_inc_major) n_inc_major FROM 'data/incidents_siteday.parquet' GROUP BY ALL)
SELECT s.msisdn,
  sum(s.n) FILTER (kd.kpi_score IS NOT NULL) net_n,
  sum(s.n * kd.kpi_score) / nullif(sum(s.n) FILTER (kd.kpi_score IS NOT NULL), 0) net_kpi_score,
  sum(s.n) FILTER (kd.n_bad > 0) net_badday_n,
  sum(s.n) FILTER (kd.g_thr = 2) net_thrbad_n, sum(s.n) FILTER (kd.g_prb = 2) net_prbbad_n,
  sum(s.n) FILTER (kd.g_cqi = 2) net_cqibad_n, sum(s.n) FILTER (kd.g_drop = 2) net_dropbad_n,
  sum(s.n) FILTER (kh.bh > 0) neth_n, sum(s.n * kh.bh_degr / kh.bh) FILTER (kh.bh > 0) neth_bhdegr_w,
  sum(s.n) FILTER (kh.h_down > 0) neth_down_n, sum(s.n) FILTER (kh.h_cong > 0) neth_cong_n,
  sum(s.n) all_n, sum(s.n) FILTER (inc.inc_min > 0) inc_n, sum(s.n) FILTER (inc.n_inc_major > 0) incmaj_n,
  count(DISTINCT left(s.cell, 8)) n_sites
FROM s LEFT JOIN kd USING (cell, day) LEFT JOIN kh USING (cell, day)
LEFT JOIN inc ON inc.site_code = left(s.cell, 8) AND inc.day = s.day
GROUP BY s.msisdn""").df()

vo = c.execute("""
SELECT msisdn, sum(calls) calls, sum(mo) mo, sum(ok) ok, sum(net_fail) net_fail, sum(user_fail) user_fail,
  sum(drops) drops, sum(net_release) net_release, sum(on_2g) on_2g, sum(tech_change) tech_change,
  sum(alert_n) alert_n, sum(alert_gt10s) alert_gt10s, count(DISTINCT day) vo_days
FROM 'data/voice.parquet' GROUP BY msisdn""").df()

lab = pd.read_parquet("data/labels.parquet")
df = lab.merge(up.drop(columns="prod"), on="msisdn", how="left").merge(net, on="msisdn", how="left").merge(vo, on="msisdn", how="left")


def rate(bad, n, by="product"):
    """smoothed bad-event rate: (bad + PRIOR * mean) / (n + PRIOR), mean taken per product"""
    bad, n = df[bad].astype(float), df[n].astype(float)
    m = (bad.groupby(df[by]).transform("sum") / n.groupby(df[by]).transform("sum"))
    r = (bad.fillna(0) + PRIOR * m) / (n.fillna(0) + PRIOR)
    return r.where(n > 0)


F = pd.DataFrame({"msisdn": df.msisdn, "product": df["product"]})
# data experience
F["thr_lt1000"] = rate("thr_lt1000", "thr_n")
F["thr_lt2000"] = rate("thr_lt2000", "thr_n")
F["thr_lt5000"] = rate("thr_lt5000", "thr_n")
F["thr_geo_neg"] = -np.exp(df.thr_lnsum / df.thr_n.replace(0, np.nan))          # negative geometric mean throughput
F["ulthr_lt100"] = rate("ulthr_lt100", "ulthr_n")
F["rtt_gt100"] = rate("rtt_gt100", "rtt_n")
F["rtt_gt200"] = rate("rtt_gt200", "rtt_n")
F["rtt_gt500"] = rate("rtt_gt500", "rtt_n")
F["rtt_mean"] = df.rtt_sum_ms / df.rtt_n.replace(0, np.nan)
F["rtx_gt1"] = rate("rtx_gt1", "rtx_n")
F["rtx_gt5"] = rate("rtx_gt5", "rtx_n")
F["ulrtx_gt5"] = rate("ulrtx_gt5", "rtx_n")
F["loss_gt0"] = rate("loss_gt0", "loss_n")
F["loss_gt1"] = rate("loss_gt1", "loss_n")
F["ulloss_gt1"] = rate("ulloss_gt1", "loss_n")
F["uljit_gt100"] = rate("uljit_gt100", "jit_n")
F["dljit_gt30"] = rate("dljit_gt30", "jit_n")
F["dns_fail"] = rate("dns_fail", "dns_n")
F["dns_slow"] = rate("dns_slow", "dns_n")
F["page_fail"] = rate("page_fail", "page_n")
F["resp_fail"] = rate("resp_fail", "page_n")
df["get_bad"] = (df.get_req - df.get_ok).clip(lower=0)
F["get_fail"] = rate("get_bad", "get_req")
F["presp_gt1s"] = rate("presp_gt1s", "presp_n")
F["pbrow_gt3s"] = rate("pbrow_gt3s", "presp_n")
F["http_err"] = rate("http_err", "http_n")
F["stall"] = rate("strm_stall", "strm_n")
F["im_slow"] = rate("im_slow", "im_n")
df["n_legacy"] = df.n_2g.fillna(0) + df.n_3g.fillna(0)
F["share_2g3g"] = rate("n_legacy", "n")
df["n_not5g"] = df.n - df.n_5g
F["share_not5g"] = rate("n_not5g", "n")
# voice experience
F["vo_netfail"] = rate("net_fail", "calls")
F["vo_userfail"] = rate("user_fail", "calls")
F["vo_drop"] = rate("drops", "ok")
F["vo_netrel"] = rate("net_release", "calls")
F["vo_2g"] = rate("on_2g", "calls")
F["vo_techchg"] = rate("tech_change", "calls")
F["vo_alert10"] = rate("alert_gt10s", "alert_n")
# network the customer actually used (cell-day)
F["net_kpi_bad"] = 100 - df.net_kpi_score
F["net_badday"] = rate("net_badday_n", "net_n")
F["net_thrbad"] = rate("net_thrbad_n", "net_n")
F["net_prbbad"] = rate("net_prbbad_n", "net_n")
F["net_cqibad"] = rate("net_cqibad_n", "net_n")
F["net_dropbad"] = rate("net_dropbad_n", "net_n")
df["neth_bhdegr_w"] = df.neth_bhdegr_w
F["neth_bhdegr"] = df.neth_bhdegr_w / df.neth_n.replace(0, np.nan)
F["neth_down"] = rate("neth_down_n", "neth_n")
F["neth_cong"] = rate("neth_cong_n", "neth_n")
F["inc_exposure"] = rate("inc_n", "all_n")
F["incmaj_exposure"] = rate("incmaj_n", "all_n")
# context (NOT formula inputs: used only to build matched pairs like the hidden set)
for k in ["churn_oct", "churn_sep", "churn_aug", "churn_6m", "offer", "type_offre", "tenure", "data_3m", "voice_3m",
          "status_oct", "home_site", "gov"]:
    F["ctx_" + k] = df[k]
F["ctx_n"] = df.n
F["ctx_dl_kb"] = df.dl_kb
F["ctx_calls"] = df.calls
F["ctx_days"] = df[["up_days", "vo_days"]].max(axis=1)
F["ctx_has_up"] = df.n.fillna(0) > 0
F["ctx_has_vo"] = df.calls.fillna(0) > 0
F.to_parquet("data/features.parquet", index=False)
print(F.shape)
print(F.groupby("product")[["ctx_has_up", "ctx_has_vo"]].mean())
