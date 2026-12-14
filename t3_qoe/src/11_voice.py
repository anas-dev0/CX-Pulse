"""SmartCare voice CDRs -> per (customer, day, initial cell) call outcome counts."""
from common import con, B, C

c = con(threads=3)
c.execute(f"CREATE TABLE cust AS SELECT msisdn FROM read_csv_auto('{C}/t3_segmentation/customers.csv')")
SRC = f"read_csv_auto('{B}/smartcare/smartcare_voix_cdr.csv', sample_size=-1)"
c.execute(f"""COPY (
SELECT v.msisdn, CAST(start_time AS DATE) AS day, coalesce(initial_cell, '?') AS cell,
  count(*) AS calls, count(*) FILTER (direction = 'MO') AS mo,
  count(*) FILTER (connection_status = 'success') AS ok,
  count(*) FILTER (connection_status = 'failure') AS net_fail,
  count(*) FILTER (connection_status = 'user_failure') AS user_fail,
  count(*) FILTER (connection_status = 'handover_out') AS ho_out,
  count(*) FILTER (cdr_status = 'timeout') AS timeouts, count(*) FILTER (cdr_status = 'incomplete') AS incomplete,
  count(*) FILTER (wireless_drop_time_ms IS NOT NULL) AS drops,
  count(*) FILTER (release_direction = 'intelligent') AS net_release,
  count(*) FILTER (initial_access_type = '2G') AS on_2g,
  count(*) FILTER (initial_access_type <> last_access_type) AS tech_change,
  count(alerting_time_ms) AS alert_n, sum(alerting_time_ms) AS alert_sum,
  count(*) FILTER (alerting_time_ms > 10000) AS alert_gt10s
FROM {SRC} v SEMI JOIN cust USING (msisdn)
GROUP BY ALL) TO 'data/voice.parquet' (FORMAT parquet)""")
print(c.execute("SELECT count(*), count(DISTINCT msisdn), min(day), max(day), sum(calls), sum(net_fail), "
                "sum(user_fail), sum(drops), sum(timeouts), sum(net_release) FROM 'data/voice.parquet'").fetchall())
print(c.execute(f"SELECT connection_status, cdr_status, release_direction, count(*) n FROM {SRC} "
                "GROUP BY ALL ORDER BY n DESC LIMIT 20").df().to_string())
