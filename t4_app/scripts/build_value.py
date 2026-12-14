"""Customer value and September home site, from the raw BSS (run once, ~1 min).

Writes cache/base/cust_value.parquet:  msisdn, product, rev_3m, recharge_3m, n_months, value_source
  rev_3m   = mean of `revenu_total` over the customer's last 3 BSS months (monthly revenue, BSS units)
  Maxbox   = the BSS holds 0 in every monetary field for Maxbox, so its value is "not in BSS" (NaN), never 0.
Writes cache/base/cust_sep_site.parquet: msisdn, site  (home site in the September BSS, used to link QoS to October churn)

usage: python scripts/build_value.py
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, BASE = ROOT / "cache" / "raw", ROOT / "cache" / "base"


def main():
    c = duckdb.connect()
    c.execute("SET threads=2; SET memory_limit='6GB'")
    parts, sep = [], []
    for prod in ("mobile", "maxbox"):
        f = f"{RAW}/bss_{prod}_2026.csv"
        parts.append(f"""select msisdn, '{prod}' as product, revenu_total, total_recharge, month,
                         row_number() over (partition by msisdn order by month desc) rn from read_csv_auto('{f}')""")
        sep.append(f"select msisdn, site from read_csv_auto('{f}') where month = 202609 and site is not null")
    v = c.execute(f"""select msisdn, any_value(product) product,
        avg(revenu_total) filter (where rn <= 3) rev_3m, avg(total_recharge) filter (where rn <= 3) recharge_3m,
        count(*) filter (where rn <= 3) as n_months from ({' union all '.join(parts)}) group by 1""").df()
    mb = v["product"] == "maxbox"
    v["value_source"] = np.where(mb, "not in BSS", "BSS revenu_total")
    v.loc[mb, ["rev_3m", "recharge_3m"]] = np.nan
    v.to_parquet(BASE / "cust_value.parquet")
    s = c.execute(" union all ".join(sep)).df().drop_duplicates("msisdn")
    s.to_parquet(BASE / "cust_sep_site.parquet")
    m = v[~mb]
    print({"customers": len(v), "mobile": len(m), "mobile_mean_rev_3m": round(m.rev_3m.mean(), 3),
           "mobile_share_zero_rev": round((m.rev_3m == 0).mean(), 3), "mobile_p99_rev": round(m.rev_3m.quantile(.99), 2),
           "maxbox_value": "not in BSS", "sep_site_rows": len(s)})


if __name__ == "__main__":
    main()
