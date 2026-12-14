"""Build the static base tables of the CX Pulse app (run once, ~1-2 min).

Reads the hackathon data from S3 (s3://odc-hackathon-tn-2026-assets, eu-north-1) into cache/raw/ (stays on the
instance) and writes compact tables to cache/base/:
  sites.parquet        site_code, lat, lon, gov, ville, cell counts, technos
  cells.parquet        site_code, techno, bande, azimut, tilt, secteur, active   (3D mast of the site view)
  customers.parquet    one row per customer: latest BSS profile + history flags used by segments
  site_incidents.parquet  incidents per site over the last 30 / 90 days before the data end
  contacts.parquet     every complaint contact: msisdn, contact_id, date, known typology code (if any)
  t1_train.parquet     T1 train labels (msisdn, product, churn_oct) for score calibration
  govs.geojson         governorate polygons (geoBoundaries TUN ADM1, open licence) keyed by canonical name

usage: python scripts/prepare_base.py
"""
import json
import sys
import unicodedata
from pathlib import Path

import boto3
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "cache" / "raw"
BASE = ROOT / "cache" / "base"
BUCKET = "odc-hackathon-tn-2026-assets"
FILES = {
    "inventaire_sites.csv": "Data/lot_teams/inventaire/inventaire_sites.csv",
    "inventaire_cellules.csv": "Data/lot_teams/inventaire/inventaire_cellules.csv",
    "bss_mobile_2026.csv": "Data/lot_teams/bss/bss_mobile_2026.csv",
    "bss_maxbox_2026.csv": "Data/lot_teams/bss/bss_maxbox_2026.csv",
    "incidents_2026.csv": "Data/lot_teams/incidents/incidents_2026.csv",
    "incidents_sites_2026.csv": "Data/lot_teams/incidents/incidents_sites_2026.csv",
    "reclamations_mobile_2026.csv": "Data/lot_teams/reclamations/reclamations_mobile_2026.csv",
    "reclamations_maxbox_2026.csv": "Data/lot_teams/reclamations/reclamations_maxbox_2026.csv",
    "t1_train.csv": "Data/competition/t1_churn/train.csv",
}
DATA_END = pd.Timestamp("2026-12-11")

GOV_ALIASES = {"KAIROUANE": "Kairouan", "KASERINE": "Kasserine", "KEBELI": "Kebili", "KEF": "Le Kef",
               "EL KEF": "Le Kef", "MANNOUBA": "Manouba", "MEDNINE": "Medenine"}


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def canon_gov_factory(canon_names):
    lut = {strip_accents(n).upper(): n for n in canon_names}

    def canon(x):
        if not isinstance(x, str) or not x.strip():
            return None
        k = strip_accents(x).upper().strip()
        return GOV_ALIASES.get(k, lut.get(k))
    return canon


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", region_name="eu-north-1")
    for name, key in FILES.items():
        dst = RAW / name
        if not dst.exists():
            print("downloading", key, flush=True)
            s3.download_file(BUCKET, key, str(dst))


def build():
    BASE.mkdir(parents=True, exist_ok=True)
    # ---------------------------------------------------------------- sites, cells, governorates
    inv = pd.read_csv(RAW / "inventaire_sites.csv")
    canon = canon_gov_factory(sorted(inv.gouvernorat.dropna().unique()))
    sites = inv.rename(columns={"latitude": "lat", "longitude": "lon"})
    sites["gov"] = sites.gouvernorat.map(canon)
    sites = sites[["site_code", "lat", "lon", "gov", "ville", "cellules_2g", "cellules_3g", "cellules_4g",
                   "cellules_5g", "technos"]].dropna(subset=["lat", "lon"])
    sites.to_parquet(BASE / "sites.parquet")
    cells = pd.read_csv(RAW / "inventaire_cellules.csv",
                        usecols=["site_code", "techno", "bande", "azimut", "tilt_elec", "secteur", "active"])
    cells.to_parquet(BASE / "cells.parquet")

    geo = json.load(open(ROOT / "cache" / "geo_dl" / "tun_adm1.geojson"))
    feats = []
    for f in geo["features"]:
        name = canon(f["properties"]["shapeName"])
        if name is None:
            sys.exit(f"unmapped governorate {f['properties']['shapeName']}")

        def rnd(c):
            return [rnd(x) for x in c] if isinstance(c[0], list) else [round(c[0], 4), round(c[1], 4)]
        feats.append({"type": "Feature", "properties": {"gov": name},
                      "geometry": {"type": f["geometry"]["type"], "coordinates": rnd(f["geometry"]["coordinates"])}})
    json.dump({"type": "FeatureCollection", "features": feats}, open(BASE / "govs.geojson", "w"))

    # ---------------------------------------------------------------- customers (latest BSS row + history)
    cols = ["month", "msisdn", "life_time", "offer_name", "type_offre", "ligne_pdt", "prgname", "contract_status",
            "flag_30", "churn_max", "churn_mobile", "localisation", "site", "entity_type_name", "total_usage_data",
            "usage_voix", "revenu_total"]
    b = pd.concat([pd.read_csv(RAW / "bss_mobile_2026.csv", usecols=cols),
                   pd.read_csv(RAW / "bss_maxbox_2026.csv", usecols=cols)], ignore_index=True)
    b["product"] = np.where(b.ligne_pdt.str.upper().str.contains("FWA"), "maxbox", "mobile")
    b["churn"] = ((b.churn_max == 1) | (b.churn_mobile == 1)).astype(int)
    b = b.sort_values(["msisdn", "month"])
    g = b.groupby("msisdn")
    last = g.tail(1).set_index("msisdn")
    hist = pd.DataFrame({
        "months_seen": g.size(),
        "churn_months": g.churn.sum(),
        "last_churn_month": b[b.churn == 1].groupby("msisdn").month.max(),
        "data_prev3": b.groupby("msisdn").total_usage_data.apply(lambda s: s.iloc[-4:-1].mean() if len(s) > 1 else np.nan),
    })
    cust = last[["product", "month", "life_time", "offer_name", "type_offre", "prgname", "contract_status", "flag_30",
                 "churn", "localisation", "site", "entity_type_name", "total_usage_data", "usage_voix"]].join(hist)
    cust = cust.rename(columns={"month": "last_month", "churn": "churn_last_month", "site": "home_site"})
    cust["gov"] = cust.localisation.map(canon)
    cust["data_trend"] = np.log1p(cust.total_usage_data.fillna(0)) - np.log1p(cust.data_prev3.fillna(0))
    # months between last churn and last BSS month (1-2 = recently reactivated if active now)
    lm = cust.last_month // 100 * 12 + cust.last_month % 100
    lc = cust.last_churn_month // 100 * 12 + cust.last_churn_month % 100
    cust["months_since_churn"] = lm - lc
    cust = cust.drop(columns=["localisation", "data_prev3", "last_churn_month"]).reset_index()
    cust.to_parquet(BASE / "customers.parquet")

    # ---------------------------------------------------------------- incidents per site
    inc = pd.read_csv(RAW / "incidents_2026.csv", usecols=["incident_id", "date_debut", "date_fin", "duree_min",
                                                           "en_cours", "criticite", "famille"])
    isites = pd.read_csv(RAW / "incidents_sites_2026.csv", usecols=["incident_id", "site_code"])
    x = isites.merge(inc, on="incident_id", how="left")
    x["start"] = pd.to_datetime(x.date_debut, errors="coerce")
    x["major"] = x.criticite.isin(["Majeur", "Critique"]).astype(int)
    out = []
    for days in (30, 90):
        w = x[x.start >= DATA_END - pd.Timedelta(days=days)]
        a = w.groupby("site_code").agg(n=("incident_id", "nunique"), minutes=("duree_min", "sum"), major=("major", "sum"))
        a.columns = [f"inc_{c}_{days}d" for c in a.columns]
        out.append(a)
    si = pd.concat(out, axis=1).fillna(0)
    si["inc_open"] = x[x.en_cours == 1].groupby("site_code").incident_id.nunique().reindex(si.index).fillna(0)
    si["inc_last"] = x.groupby("site_code").start.max().reindex(si.index).dt.strftime("%Y-%m-%d")
    top_fam = x[x.start >= DATA_END - pd.Timedelta(days=90)].groupby("site_code").famille.agg(
        lambda s: s.value_counts().index[0] if s.notna().any() else None)
    si["inc_top_family_90d"] = top_fam.reindex(si.index)
    si.reset_index().to_parquet(BASE / "site_incidents.parquet")

    # ---------------------------------------------------------------- complaint contacts
    r = pd.concat([pd.read_csv(RAW / "reclamations_mobile_2026.csv").assign(product="mobile"),
                   pd.read_csv(RAW / "reclamations_maxbox_2026.csv").assign(product="maxbox")], ignore_index=True)
    r["date"] = pd.to_datetime(r.creation_date).dt.strftime("%Y-%m-%d")
    r["code"] = r.typologie.str.split("-").str[0].str.strip()
    r[["contact_id", "msisdn", "date", "product", "code"]].to_parquet(BASE / "contacts.parquet")

    t1 = pd.read_csv(RAW / "t1_train.csv")
    t1.to_parquet(BASE / "t1_train.parquet")
    print("sites", len(sites), "cells", len(cells), "customers", len(cust), "contacts", len(r),
          "sites with incidents", len(si), "t1 train", len(t1))


if __name__ == "__main__":
    fetch()
    build()
