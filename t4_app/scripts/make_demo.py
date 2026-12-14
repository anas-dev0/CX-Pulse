"""Synthetic demo dataset with the same schemas as the real tables (for UI checks, screenshots and demos without
exposing customer data). Writes cache/demo/base/* and cache/demo/results/*; run the API with CXP_DEMO=1.
Site positions are random points around public city coordinates; tokens are fake (MSI_DEMO..., Z90_....)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
import qos_spec as QS  # noqa: E402

OUT = ROOT / "cache" / "demo"
rng = np.random.default_rng(7)

CITIES = {  # governorate: (lat, lon, weight)  - public city centres
    "Tunis": (36.80, 10.18, 9), "Ariana": (36.86, 10.19, 4), "Ben Arous": (36.75, 10.22, 4), "Manouba": (36.81, 10.10, 2),
    "Nabeul": (36.45, 10.73, 4), "Zaghouan": (36.40, 10.14, 1), "Bizerte": (37.27, 9.87, 3), "Beja": (36.73, 9.18, 1.5),
    "Jendouba": (36.50, 8.78, 1.5), "Le Kef": (36.17, 8.71, 1.2), "Siliana": (36.08, 9.37, 1), "Sousse": (35.83, 10.64, 5),
    "Monastir": (35.77, 10.83, 3), "Mahdia": (35.50, 11.06, 2), "Kairouan": (35.68, 10.10, 2.5), "Kasserine": (35.17, 8.83, 1.5),
    "Sidi Bouzid": (35.04, 9.48, 1.5), "Sfax": (34.74, 10.76, 6), "Gafsa": (34.42, 8.78, 1.5), "Tozeur": (33.92, 8.13, 0.8),
    "Kebili": (33.70, 8.97, 0.8), "Gabes": (33.88, 10.10, 2), "Medenine": (33.35, 10.50, 2.5), "Tataouine": (32.93, 10.45, 0.8),
}
CODES = [("RET632", "Echec de connexion", 0.28), ("RET634", "Lenteur", 0.25), ("RET633", "Déconnexion", 0.10),
         ("RES761", "Autre motif", 0.06), ("REC543", "Contestation facture", 0.05), ("REC541", "Perte de solde", 0.04),
         ("REC5101", "Installation/ Désinstallation", 0.04), ("RET635", "Navigation", 0.03), ("INF100", "Information", 0.15)]


def main():
    base, res = OUT / "base", OUT / "results"
    shutil.rmtree(OUT, ignore_errors=True)
    base.mkdir(parents=True)
    res.mkdir(parents=True)
    govs = list(CITIES)
    w = np.array([CITIES[g][2] for g in govs]); w = w / w.sum()
    n_sites = 1400
    g_idx = rng.choice(len(govs), n_sites, p=w)
    sites = pd.DataFrame({
        "site_code": [f"Z90_{i:04d}" for i in range(n_sites)],
        "lat": [CITIES[govs[g]][0] + rng.normal(0, 0.16) for g in g_idx],
        "lon": [CITIES[govs[g]][1] + rng.normal(0, 0.16) for g in g_idx],
        "gov": [govs[g] for g in g_idx], "ville": [f"Town {i % 37}" for i in range(n_sites)],
        "cellules_2g": 3, "cellules_3g": 3, "cellules_4g": rng.integers(3, 9, n_sites), "cellules_5g": rng.integers(0, 4, n_sites),
        "technos": "2G/3G/4G/5G"})
    sites.to_parquet(base / "sites.parquet")
    cells = []
    for s in sites.site_code:
        off = rng.uniform(0, 120)
        for k in range(rng.choice([2, 3, 3, 4])):
            for tech in ["2G", "4G", "5G"][: rng.integers(1, 4)]:
                cells.append({"site_code": s, "techno": tech, "bande": "B3", "azimut": (off + k * 120 + rng.normal(0, 8)) % 360,
                              "tilt_elec": float(rng.integers(2, 9)), "secteur": k + 1, "active": 1})
    pd.DataFrame(cells).to_parquet(base / "cells.parquet")
    shutil.copy(ROOT / "cache" / "base" / "govs.geojson", base / "govs.geojson") if (ROOT / "cache/base/govs.geojson").exists() else None

    n = 40000
    home = rng.choice(n_sites, n)
    site_risk = rng.gamma(2, 1, n_sites)
    cust = pd.DataFrame({
        "msisdn": [f"MSI_DEMO{i:07d}" for i in range(n)], "product": rng.choice(["mobile", "maxbox"], n, p=[0.47, 0.53]),
        "last_month": 202610, "life_time": rng.integers(1, 120, n), "offer_name": rng.choice(["Offre A", "Offre B", "Box 5G"], n),
        "type_offre": "PREPAYE", "prgname": "Grand public", "contract_status": rng.choice(["a", "s"], n, p=[0.9, 0.1]),
        "flag_30": rng.choice([1, 0], n, p=[0.85, 0.15]), "churn_last_month": 0, "home_site": sites.site_code.values[home],
        "entity_type_name": rng.choice(["BOUTIQUE", "FRANCHISE", "INDIRECT"], n), "total_usage_data": rng.gamma(2, 1e6, n),
        "usage_voix": rng.gamma(2, 100, n), "months_seen": 10, "churn_months": rng.poisson(0.3, n),
        "gov": sites.gov.values[home], "data_trend": rng.normal(0, 0.5, n),
        "months_since_churn": np.where(rng.random(n) < 0.1, rng.integers(1, 6, n), np.nan)})
    cust.to_parquet(base / "customers.parquet")
    si = pd.DataFrame({"site_code": sites.site_code, "inc_n_30d": rng.poisson(0.6, n_sites), "inc_minutes_30d": 0.0,
                       "inc_major_30d": rng.poisson(0.1, n_sites), "inc_n_90d": rng.poisson(1.8, n_sites), "inc_minutes_90d": 0.0,
                       "inc_major_90d": 0, "inc_open": rng.poisson(0.05, n_sites), "inc_last": "2026-12-01", "inc_top_family_90d": "Env Tech"})
    si["inc_minutes_30d"] = si.inc_n_30d * rng.gamma(2, 90, n_sites)
    si.to_parquet(base / "site_incidents.parquet")
    m = 30000
    who = rng.choice(n, m)
    code_p = np.array([c[2] for c in CODES]); code_p /= code_p.sum()
    codes = np.array([c[0] for c in CODES])[rng.choice(len(CODES), m, p=code_p)]
    hidden = rng.random(m) < 0.2
    contacts = pd.DataFrame({"contact_id": [f"K9{i:06d}" for i in range(m)], "msisdn": cust.msisdn.values[who],
                             "date": pd.to_datetime("2026-01-01") + pd.to_timedelta(rng.integers(0, 330, m), "D"),
                             "product": cust["product"].values[who], "code": np.where(hidden, None, codes)})
    contacts["date"] = contacts.date.dt.strftime("%Y-%m-%d")
    contacts.to_parquet(base / "contacts.parquet")

    # results files, same formats as the teams' outputs
    scored = cust.sample(18000, random_state=1)
    risk = 1 / (1 + np.exp(-(rng.normal(-2.4, 1, len(scored)) + 0.4 * site_risk[home[scored.index]]
                             + 1.4 * (scored.flag_30.values == 0))))
    sc = pd.Series(risk).rank(pct=True).values
    sc[rng.random(len(sc)) < 0.25] = -1
    pd.DataFrame({"msisdn": scored.msisdn.values, "score": sc}).to_csv(res / "t1_sub_demo.csv", index=False)
    # synthetic site QoS (two windows) and customer value; the churn labels below carry a planted Maxbox-only network effect
    fam_means = {"accessibilite": 97, "maintien": 96, "radio": 95, "charge": 94, "debit": 90, "disponibilite": 99}
    qrows = []
    for win in ("assoc", "current"):
        for k, s_ in enumerate(sites.site_code):
            bad = site_risk[k] / 6.0   # 0..~1: worse network where site_risk is high
            q = {f: float(np.clip(m - 40 * bad * rng.random() + rng.normal(0, 2), 20, 100)) for f, m in fam_means.items()}
            qos = QS.combine(q)
            wf, ws = QS.weakest(q)
            qrows.append({"site_code": s_, "window": win, **{f"q_{f}": v for f, v in q.items()}, "traffic": 1000.0,
                          "n_days": 28, "techs": "2G/3G/4G/5G", "qos": qos, "weakest_family": wf, "weakest_score": ws})
    qdf = pd.DataFrame(qrows)
    qdf.to_parquet(base / "site_qos.parquet")
    qa = qdf[qdf.window == "assoc"].set_index("site_code").qos
    mob_mask = cust["product"] == "mobile"
    pd.DataFrame({"msisdn": cust.msisdn, "product": cust["product"],
                  "rev_3m": np.where(mob_mask, rng.gamma(0.7, 4.0, n) * (rng.random(n) > 0.55), np.nan),
                  "recharge_3m": np.where(mob_mask, rng.gamma(0.7, 4.0, n), np.nan), "n_months": 3,
                  "value_source": np.where(mob_mask, "BSS revenu_total", "not in BSS")}).to_parquet(base / "cust_value.parquet")
    cust[["msisdn"]].assign(site=cust.home_site.values).to_parquet(base / "cust_sep_site.parquet")
    oof = cust.sample(30000, random_state=2)
    pr = rng.random(len(oof))
    q_of = oof.home_site.map(qa).values
    net = np.where(oof["product"].values == "maxbox", np.exp(-0.05 * (q_of - 85)), 1.0)
    pd.DataFrame({"msisdn": oof.msisdn.values, "oof": pr}).to_parquet(res / "t1_oof_demo.parquet")
    pd.DataFrame({"msisdn": oof.msisdn.values, "ligne_pdt": np.where(oof["product"] == "maxbox", "FWA 5G", "Mobile"),
                  "churn_oct": (rng.random(len(oof)) < np.clip((0.01 + 0.2 * pr ** 4) * net, 0, 0.95)).astype(int)}).to_parquet(res / "t1_train_demo.parquet")
    sub = contacts[hidden][["contact_id"]].copy()
    sub["typologie"] = np.array([c[0] for c in CODES[:8]])[rng.integers(0, 8, len(sub))]
    sub.to_csv(res / "t2_sub_demo.csv", index=False)
    pd.DataFrame({"code": [c[0] for c in CODES], "libelle": [f"{c[0]}-{c[1]}" for c in CODES]}).to_csv(res / "t2_labels_demo.csv", index=False)
    mob = cust[cust["product"] == "mobile"].sample(12000, random_state=3)
    sub_s = rng.uniform(0, 100, (len(mob), 3))
    lin = 0.6 * sub_s[:, 0] + 0.25 * sub_s[:, 1] + 0.15 * sub_s[:, 2] - 4 * site_risk[home[mob.index]] + 6
    names = np.array(["unreachability", "calls not completed", "network setup failures"])
    pd.DataFrame({"msisdn": mob.msisdn.values, "product": "mobile", "qoe_score": 100 * (np.clip(lin, 0, 100) / 100) ** 4,
                  "qoe_score_linear": np.clip(lin, 0, 100), "evaluated": True, "confidence": rng.uniform(0.5, 0.99, len(mob)),
                  "calls": rng.integers(5, 300, len(mob)), "sub_mt_unreach": sub_s[:, 0], "sub_mo_incompl": sub_s[:, 1],
                  "sub_mo_netfail": sub_s[:, 2], "main_driver": names[sub_s.argmin(1)]}).to_parquet(res / "t3_customers_demo.parquet")
    (ROOT / "config" / "results.demo.yaml").write_text(f"""# demo mode (CXP_DEMO=1): synthetic results
t1_churn:
  label: "Churn risk, October (T1)"
  scores: cache/demo/results/t1_sub_demo*.csv
  calibration_oof: cache/demo/results/t1_oof_demo.parquet
  calibration_labels: cache/demo/results/t1_train_demo.parquet
t2_typology:
  label: "Contact reason (T2)"
  submission: cache/demo/results/t2_sub_demo*.csv
  labels: cache/demo/results/t2_labels_demo.csv
t3_qoe:
  label: "Experience score (T3)"
  customers: cache/demo/results/t3_customers_demo*.parquet
  formula_note: "Demo formula"
""")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_assoc.py"), "--demo"], check=True)
    print("demo written:", n_sites, "sites,", n, "customers")


if __name__ == "__main__":
    main()
