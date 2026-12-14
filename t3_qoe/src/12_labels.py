"""Proxy labels for weight checking only (never used inside the formula): past churn from BSS, plus the
matching variables of the hidden set (product, offer, tenure, traffic)."""
from common import *
c = con(threads=2)
c.execute(f"CREATE TABLE cust AS SELECT * FROM read_csv_auto(\x27{C}/t3_segmentation/customers.csv\x27)")
parts = []
for p, f, col in [("mobile", "bss_mobile_2026.csv", "churn_mobile"), ("maxbox", "bss_maxbox_2026.csv", "churn_max")]:
    parts.append(f"""SELECT msisdn, \x27{p}\x27 product, month, {col}::INT churn, offer_name, type_offre, life_time, site,
        localisation, total_usage_data, usage_voix, contract_status FROM read_csv_auto(\x27{B}/bss/{f}\x27, sample_size=-1)""")
c.execute("CREATE TABLE b AS " + " UNION ALL ".join(parts))
c.execute("""COPY (
SELECT k.msisdn, k.product,
  max(churn) FILTER (month = 202610) churn_oct, max(churn) FILTER (month = 202609) churn_sep,
  max(churn) FILTER (month = 202608) churn_aug, sum(churn) FILTER (month BETWEEN 202605 AND 202610) churn_6m,
  any_value(offer_name) FILTER (month = 202610) offer, any_value(type_offre) FILTER (month = 202610) type_offre,
  max(life_time) FILTER (month = 202610) tenure, any_value(site) FILTER (month = 202610) home_site,
  any_value(localisation) FILTER (month = 202610) gov,
  avg(total_usage_data) FILTER (month BETWEEN 202608 AND 202610) data_3m,
  avg(usage_voix) FILTER (month BETWEEN 202608 AND 202610) voice_3m,
  any_value(contract_status) FILTER (month = 202610) status_oct
FROM cust k LEFT JOIN b USING (msisdn, product) GROUP BY ALL) TO \x27data/labels.parquet\x27 (FORMAT parquet)""")
print(c.execute("""SELECT product, count(*), count(churn_oct), avg(churn_oct), avg(churn_sep), avg(churn_aug), avg((churn_6m>0)::INT),
   count(home_site), count(DISTINCT offer) FROM \x27data/labels.parquet\x27 GROUP BY 1""").fetchall())
