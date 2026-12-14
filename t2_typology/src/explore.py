"""T2 data exploration: every check that shaped the approach. Prints aggregates only (no rows, no tokens).

usage: python src/explore.py
"""
import pandas as pd

from common import D


def section(t):
    print(f"\n=== {t}")


tr = pd.read_csv(D / "t2/train.csv")
te = pd.read_csv(D / "t2/test.csv")
tr["code"] = tr.typologie.str.split("-").str[0]
tr["fam"] = tr.code.str[:3]
tr["dt"] = pd.to_datetime(tr.creation_date)

section("1. sizes and split")
print("train", tr.shape, "test", te.shape)
print("customers train/test", tr.msisdn.nunique(), te.msisdn.nunique(),
      "overlap", len(set(tr.msisdn) & set(te.msisdn)))
print(pd.concat([tr["product"].value_counts(normalize=True).rename("train"),
                 te["product"].value_counts(normalize=True).rename("test")], axis=1).round(3))
print("date range train", tr.creation_date.min()[:10], tr.creation_date.max()[:10],
      "test", te.creation_date.min()[:10], te.creation_date.max()[:10])

section("2. target")
vc = tr.code.value_counts(normalize=True)
print("n codes", tr.code.nunique(), "| families", tr.fam.value_counts(normalize=True).round(3).to_dict())
print(vc.head(10).round(3).to_string())
print("codes with >=15 examples:", (tr.code.value_counts() >= 15).sum(),
      "covering", round(vc[tr.code.value_counts() >= 15].sum(), 4))
odd = tr.code[tr.code != tr.code.str.strip()].value_counts()
print("codes stored with trailing space:", odd.to_dict())

section("3. complaints files vs T2 (other contacts of test customers are hidden too)")
r = pd.concat([pd.read_csv(D / "reclamations/reclamations_mobile_2026.csv"),
               pd.read_csv(D / "reclamations/reclamations_maxbox_2026.csv")], ignore_index=True)
in_t2 = r.contact_id.isin(set(tr.contact_id) | set(te.contact_id))
for name, cust in [("train customers", r.msisdn.isin(tr.msisdn)), ("test customers", r.msisdn.isin(te.msisdn))]:
    other = cust & ~in_t2
    print(f"{name}: non-T2 contacts {other.sum()}, of which with typology {r[other].typologie.notna().sum()}")

section("4. contact_id is a date-ordered counter")
r["idn"] = r.contact_id.str[1:].astype(int)
r = r.sort_values("idn")
print("share of consecutive ids with non-decreasing date:",
      round((pd.to_datetime(r.creation_date).diff().dt.total_seconds().dropna() >= 0).mean(), 5))

section("5. per-family signals")
tr["crm_lag"] = (tr.mois_crm // 100 * 12 + tr.mois_crm % 100) - (tr.dt.dt.year * 12 + tr.dt.dt.month)
print("site_mentionne filled by family:", tr.groupby("fam").site_mentionne.apply(lambda s: round(s.notna().mean(), 3)).to_dict())
print("CRM-month lag > 0 by family:", tr.groupby("fam").crm_lag.apply(lambda s: round((s > 0).mean(), 3)).to_dict())
print("weekday mix by family:\n", pd.crosstab(tr.fam, tr.dt.dt.dayofweek, normalize="index").round(3))

section("6. typology persistence within a customer")
s = tr.sort_values(["msisdn", "dt"])
s["prev"] = s.groupby("msisdn").code.shift()
s["gap_d"] = (s.dt - s.groupby("msisdn").dt.shift()).dt.total_seconds() / 86400
h = s[s.prev.notna()]
print("contacts with an earlier T2 contact:", round(len(h) / len(s), 3),
      "| same code:", round((h.code == h.prev).mean(), 3), "| same family:", round((h.fam == h.prev.str[:3]).mean(), 3))
for lo, hi in [(0, 1), (1, 7), (7, 30), (30, 400)]:
    x = h[(h.gap_d >= lo) & (h.gap_d < hi)]
    print(f"  gap {lo}-{hi} days: n={len(x)} same code={(x.code == x.prev).mean():.3f}")

section("7. feature coverage (from data/feat_base.parquet)")
F = pd.read_parquet(D / "feat_base.parquet")
print(F.groupby("is_train")[["b_in_bss", "c_prev_all", "c_30d", "inc_home_7d", "site_c_1d"]].mean().round(3))
print("home site known:", F.groupby("is_train").home_site.apply(lambda s: round(s.notna().mean(), 3)).to_dict())
