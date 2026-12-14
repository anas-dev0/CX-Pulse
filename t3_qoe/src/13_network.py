"""Network side, cell x day, over the QoE window (01/11 -> 10/12):
- daily radio KPIs 2G/3G/4G/5G graded good / degraded / bad with the dictionary thresholds,
- hourly 4G/5G (November): busy-hour degradation, congestion and site-down hours,
- incidents: minutes of outage per site and day.
Customers are later attached to the exact cells (and days) they used in SmartCare."""
import time
from common import con, B

c = con(threads=3, mem="10GB")
t = time.time()
W0, W1 = "2026-11-01", "2026-12-10"


def grade(expr_bad, expr_deg):
    # 2 = bad, 1 = degraded, 0 = good, NULL = no measure
    return f"CASE WHEN {expr_bad} THEN 2 WHEN {expr_deg} THEN 1 WHEN ({expr_bad}) IS NOT NULL THEN 0 END"


KPIS = {
    "4g": {
        "thr": ("dl_user_thr_mbps < 4", "dl_user_thr_mbps < 5"),
        "prb": ("dl_prb_load_pct > 80", "dl_prb_load_pct > 78"),
        "cqi": ("avg_cqi < 7", "avg_cqi < 7.5"),
        "drop": ("drop_rate_pct > 2", "drop_rate_pct > 1.5"),
        "erab": ("erab_sr_pct < 96", "erab_sr_pct < 98"),
        "rrc": ("rrc_sr_pct < 97", "rrc_sr_pct < 98"),
        "s1": ("s1_sr_pct < 97", "s1_sr_pct < 98"),
        "ulint": ("ul_interference_dbm > -100", "ul_interference_dbm > -105"),
        "delay": ("dl_radio_delay_ms > 200", "dl_radio_delay_ms > 190"),
        "csfb": ("csfb_sr_pct < 95", "csfb_sr_pct < 98"),
    },
    "5g": {
        "thr": ("dl_user_thr_kbps < 10000", "dl_user_thr_kbps < 15000"),
        "prb": ("dl_prb_load_pct > 85", "dl_prb_load_pct > 80"),
        "cqi": ("avg_cqi < 9", "avg_cqi < 10"),
        "sgnb": ("sgnb_add_sr_pct < 97", "sgnb_add_sr_pct < 98"),
        "drbsr": ("drb_setup_sr_pct < 97", "drb_setup_sr_pct < 98"),
        "drop": ("drb_drop_rate_pct > 10", "drb_drop_rate_pct > 8"),
        "ulint": ("ul_interference_dbm >= -98", "ul_interference_dbm > -100"),
        # service_delay is exported in microseconds (median ~16 000): dictionary thresholds are 45 / 50 ms
        "delay": ("service_delay / 1000 > 50", "service_delay / 1000 > 45"),
    },
    "3g": {
        "thr": ("hsdpa_user_thr_kbps < 1000", "hsdpa_user_thr_kbps < 1200"),
        # no dictionary threshold for congestion columns: 2 % bad / 1 % degraded, same as 2G TCH congestion
        "cong": ("greatest(radio_congestion_pct, ce_congestion_pct, code_congestion_pct) > 2",
                 "greatest(radio_congestion_pct, ce_congestion_pct, code_congestion_pct) > 1"),
    },
    "2g": {
        "cssr": ("cssr_speech_pct < 97", "cssr_speech_pct < 98"),
        "drop": ("drop_rate_speech_pct > 3", "drop_rate_speech_pct > 2"),
        "tchblk": ("tch_blocking_pct > 2", "tch_blocking_pct > 1"),
        "sdblk": ("sdcch_blocking_pct > 2", "sdcch_blocking_pct > 1"),
        "ho": ("ho_sr_pct < 90", "ho_sr_pct < 95"),
        "tchint": ("tch_interference_pct > 6", "tch_interference_pct > 5"),
        "tchas": ("tch_assign_sr_pct < 97", "tch_assign_sr_pct < 98"),
    },
}

parts = []
for tech, kpis in KPIS.items():
    g = ", ".join(f"{grade(b, d)} AS g_{k}" for k, (b, d) in kpis.items())
    cols = [f"g_{k}" for k in kpis]
    n = " + ".join(f"({x} IS NOT NULL)::INT" for x in cols)
    pts = " + ".join(f"coalesce(CASE {x} WHEN 0 THEN 1.0 WHEN 1 THEN 0.5 ELSE 0 END, 0)" for x in cols)
    nbad = " + ".join(f"({x} = 2)::INT" for x in cols)
    # keep the per-family grades that matter most for the customer, named the same across techs where possible
    keep = ", ".join(f"g_{k}" for k in kpis if k in ("thr", "prb", "cqi", "drop", "cong", "cssr"))
    parts.append(f"""
      SELECT '{tech}' AS tech, cell, CAST(date AS DATE) AS day,
             CASE WHEN ({n}) > 0 THEN 100.0 * ({pts}) / ({n}) END AS kpi_score, ({nbad}) AS n_bad, ({n}) AS n_kpi
             {', ' + keep if keep else ''}
      FROM (SELECT cell, date, {g} FROM read_csv_auto('{B}/kpi_radio/kpi_radio_{tech}_daily.csv', sample_size=-1)
            WHERE CAST(date AS DATE) BETWEEN '{W0}' AND '{W1}')""")

c.execute("CREATE TABLE kd AS " + " UNION ALL BY NAME ".join(parts))
c.execute("COPY kd TO 'data/kpi_cellday.parquet' (FORMAT parquet)")
print("daily", round(time.time() - t), "s",
      c.execute("SELECT tech, count(*), count(DISTINCT cell), avg(kpi_score), avg((n_bad > 0)::INT) FROM kd GROUP BY 1").fetchall(),
      flush=True)

hp = []
for tech, cong in [("4g", "congested_cell_rate_pct > 0"), ("5g", "congestion_flag = 1")]:
    hp.append(f"""
      SELECT '{tech}' AS tech, cell, CAST(date AS DATE) AS day, count(*) AS hours,
        count(*) FILTER (busy_hour = 1) AS bh, count(*) FILTER (busy_hour = 1 AND degradation_flag = 1) AS bh_degr,
        count(*) FILTER (degradation_flag = 1) AS h_degr, count(*) FILTER (site_down_flag = 1) AS h_down,
        count(*) FILTER ({cong}) AS h_cong
      FROM read_csv_auto('{B}/kpi_radio_hourly/kpi_{tech}_hourly_2026-11.csv.gz', sample_size=200000)
      GROUP BY ALL""")
c.execute("CREATE TABLE kh AS " + " UNION ALL ".join(hp))
c.execute("COPY kh TO 'data/kpi_cellday_hourly.parquet' (FORMAT parquet)")
print("hourly", round(time.time() - t), "s",
      c.execute("SELECT tech, count(*), count(DISTINCT cell), sum(bh_degr)/sum(bh), sum(h_down)/sum(hours) FROM kh GROUP BY 1").fetchall(),
      flush=True)

# incidents: outage minutes per site and day inside the window (incidents spanning days are split by day)
c.execute(f"""
CREATE TABLE inc AS
WITH s AS (
  SELECT si.site_code, i.incident_id, i.criticite, i.type,
         greatest(CAST(i.date_debut AS TIMESTAMP), TIMESTAMP '{W0}') AS t0,
         least(coalesce(CAST(i.date_fin AS TIMESTAMP), TIMESTAMP '{W1} 23:59:59'), TIMESTAMP '{W1} 23:59:59') AS t1
  FROM read_csv_auto('{B}/incidents/incidents_sites_2026.csv', sample_size=-1) si
  JOIN read_csv_auto('{B}/incidents/incidents_2026.csv', sample_size=-1) i USING (incident_id)
), d AS (
  SELECT s.*, unnest(generate_series(CAST(t0 AS DATE), CAST(t1 AS DATE), INTERVAL 1 DAY))::DATE AS day FROM s WHERE t1 > t0
)
SELECT site_code, day,
  count(DISTINCT incident_id) AS n_inc,
  count(DISTINCT incident_id) FILTER (criticite IN ('Majeur', 'Critique')) AS n_inc_major,
  sum(date_diff('minute', greatest(t0, CAST(day AS TIMESTAMP)), least(t1, CAST(day AS TIMESTAMP) + INTERVAL 1 DAY))) AS inc_min
FROM d GROUP BY ALL""")
c.execute("COPY inc TO 'data/incidents_siteday.parquet' (FORMAT parquet)")
print("incidents", round(time.time() - t), "s",
      c.execute("SELECT count(*), count(DISTINCT site_code), sum(n_inc), sum(inc_min) FROM inc").fetchall(), flush=True)
