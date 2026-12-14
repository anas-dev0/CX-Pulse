"""Per (customer, day): calls, outgoing, outgoing network failures, successfully received calls -> data/voice_daily.parquet"""
from common import con, B, C
c = con(threads=3)
c.execute(f"CREATE TABLE cust AS SELECT msisdn FROM read_csv_auto('{C}/t3_segmentation/customers.csv')")
c.execute(f"""COPY (SELECT v.msisdn, CAST(start_time AS DATE) AS day, count(*) AS calls,
  count(*) FILTER (direction = 'MO') AS mo,
  count(*) FILTER (direction = 'MO' AND connection_status = 'failure') AS mo_fail,
  count(*) FILTER (direction = 'MT' AND connection_status = 'success') AS mt_ok
FROM read_csv_auto('{B}/smartcare/smartcare_voix_cdr.csv', sample_size=-1) v SEMI JOIN cust USING (msisdn)
GROUP BY ALL) TO 'data/voice_daily.parquet' (FORMAT parquet)""")
print(c.execute("SELECT count(*), sum(calls), sum(mt_ok), min(day), max(day) FROM 'data/voice_daily.parquet'").fetchall())
