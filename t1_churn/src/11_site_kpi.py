"""Home-site network quality per site x month from daily 4G / 5G KPIs (site = first 8 chars of the cell name).
Thresholds from the dictionary (4G thr in Mbit/s: bad < 4; 5G daily thr in kbit/s: bad < 10,000)."""
import duckdb
c = duckdb.connect(); c.execute("SET threads=3; SET memory_limit='6GB'; SET preserve_insertion_order=false")
c.execute("""CREATE TABLE k4 AS SELECT left(cell, 8) site, year(date::DATE)*100+month(date::DATE) AS "month",
  avg(dl_user_thr_mbps) thr4, quantile_cont(dl_user_thr_mbps, 0.1) thr4_p10, avg((dl_user_thr_mbps < 4)::INT) bad_thr4,
  avg(dl_prb_load_pct) prb4, avg((dl_prb_load_pct > 80)::INT) cong4, avg(avg_cqi) cqi4, avg((avg_cqi < 7)::INT) badcqi4,
  avg(drop_rate_pct) drop4, avg((drop_rate_pct > 2)::INT) baddrop4, avg(erab_sr_pct) erab4, avg(rrc_sr_pct) rrc4,
  avg(dl_radio_delay_ms) delay4, avg(ul_interference_dbm) ulint4, sum(dl_volume_gb) vol4, avg(avg_rrc_users) users4,
  avg(integrity_pct) integ4, count(DISTINCT cell) ncell4, count(*) ncd4
  FROM read_csv_auto('data/kpi_radio_4g_daily.csv') GROUP BY ALL""")
c.execute("""CREATE TABLE k5 AS SELECT left(cell, 8) site, year(date::DATE)*100+month(date::DATE) AS "month",
  avg(dl_user_thr_kbps)/1000 thr5, quantile_cont(dl_user_thr_kbps, 0.1)/1000 thr5_p10, avg((dl_user_thr_kbps < 10000)::INT) bad_thr5,
  avg(dl_prb_load_pct) prb5, avg((dl_prb_load_pct > 80)::INT) cong5, avg(avg_cqi) cqi5, avg((avg_cqi < 9)::INT) badcqi5,
  avg(drb_drop_rate_pct) drop5, avg(sgnb_add_sr_pct) sgnb5, avg(service_delay) delay5, avg(ul_rbler) ulbler5,
  sum(dl_volume_gb) vol5, avg(avg_nsa_users) users5, avg(integrity_pct) integ5, count(DISTINCT cell) ncell5
  FROM read_csv_auto('data/kpi_radio_5g_daily.csv') GROUP BY ALL""")
c.execute("""COPY (SELECT * FROM k4 FULL OUTER JOIN k5 USING (site, "month")) TO 'data/site_kpi.parquet' (FORMAT parquet)""")
print(c.execute("""SELECT "month", count(*), count(thr4), count(thr5), avg(thr4), avg(thr5), avg(bad_thr4), avg(bad_thr5)
                   FROM 'data/site_kpi.parquet' GROUP BY 1 ORDER BY 1""").df().to_string())
