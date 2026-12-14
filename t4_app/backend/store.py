"""Data layer of CX Pulse: static base tables + swappable T1/T2/T3 results, joined into the tables the API serves.

Registry resolves each configured path (glob -> newest file) and reports a signature; Store.refresh() rebuilds the
derived tables only when that signature changes, so new submissions appear without a restart.
"""
import glob
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEMO = os.environ.get("CXP_DEMO") == "1"
BASE = ROOT / "cache" / ("demo/base" if DEMO else "base")
CONFIG = ROOT / "config" / ("results.demo.yaml" if DEMO else "results.yaml")

POOR_QOE = 25.0           # worst quarter: qoe_score_linear is a percentile among evaluated customers (T3 handover v30c)
FAMILY = {"RET": "Technical", "REC": "Commercial", "RES": "Cancellation"}
RECENT_FROM = "2026-09-01"  # "recent contacts" window for site mixes


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def newest(pattern):
    if not pattern:
        return None
    files = [f for f in glob.glob(str(_abs(pattern))) if os.path.isfile(f)]
    return max(files, key=os.path.getmtime) if files else None


class Registry:
    def __init__(self, path=CONFIG):
        self.path = path

    def resolve(self):
        cfg = yaml.safe_load(open(self.path))
        out = {}
        for task, entries in cfg.items():
            out[task] = {}
            for k, v in entries.items():
                if k in ("label", "formula_note"):
                    out[task][k] = v
                    continue
                f = newest(v)
                out[task][k] = {"pattern": v, "path": f, "mtime": os.path.getmtime(f) if f else None}
        return out

    @staticmethod
    def signature(res):
        return tuple(sorted((t, k, v["path"], v["mtime"]) for t, e in res.items() for k, v in e.items()
                            if isinstance(v, dict)))


def _read(path):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


@dataclass
class Snapshot:
    cust: pd.DataFrame
    sites: pd.DataFrame
    govs: pd.DataFrame
    contacts: pd.DataFrame
    versions: dict
    labels: dict
    built_at: float = field(default_factory=time.time)
    cache: dict = field(default_factory=dict)  # derived tables, valid for this snapshot only


class Store:
    def __init__(self):
        self.registry = Registry()
        self.lock = threading.Lock()
        self.sig = None
        self.snap = None
        self.events = []  # history of reloads (shown as toasts in the UI)
        self._load_base()
        self.refresh(force=True)

    # ------------------------------------------------------------------ base
    def _load_base(self):
        self.base_sites = pd.read_parquet(BASE / "sites.parquet")
        self.cells = pd.read_parquet(BASE / "cells.parquet")
        self.base_cust = pd.read_parquet(BASE / "customers.parquet")
        self.site_inc = pd.read_parquet(BASE / "site_incidents.parquet")
        self.base_contacts = pd.read_parquet(BASE / "contacts.parquet")
        self.geojson_path = BASE / "govs.geojson"
        self.network = self._network()
        # optional tables built by scripts/build_qos.py, build_value.py, build_assoc.py: the features that need
        # them switch off (with a message) when they are missing
        opt = lambda n: pd.read_parquet(BASE / n) if (BASE / n).exists() else None
        q = opt("site_qos.parquet")
        self.qos = None if q is None else q[q.window == "current"].set_index("site_code").drop(columns="window")
        self.qos_file = "site_qos.parquet (radio KPI daily, 12 Nov to 10 Dec 2026)" if not DEMO else "site_qos.parquet (synthetic)"
        v = opt("cust_value.parquet")
        self.value = None if v is None else v.set_index("msisdn")
        self.assoc = json.load(open(BASE / "qos_assoc.json")) if (BASE / "qos_assoc.json").exists() else None

    # indicative macro-cell reach by band (metres); capped later by the distance to the nearest site
    BAND_RANGE = {"GSM900": 6000, "DCS1800": 3000, "Band8": 5000, "Band1": 2500, "20": 6000, "28": 7000, "3": 3000,
                  "1": 2500, "42": 1000, "n28": 7000, "n3": 3000, "n41": 1500, "n78": 1000}
    TECH_RANGE = {"2G": 5000, "3G": 3500, "4G": 3000, "5G": 1200}

    def _network(self):
        """Per governorate: every site with its sectors (azimuth, technology, indicative reach)."""
        sites = self.base_sites.dropna(subset=["lat", "lon"]).reset_index(drop=True)
        lat, lon = np.radians(sites.lat.values), np.radians(sites.lon.values)
        # nearest-neighbour distance (haversine, metres)
        nn = np.full(len(sites), 1e9)
        for i in range(0, len(sites), 400):
            dlat = lat[i:i + 400, None] - lat[None, :]
            dlon = lon[i:i + 400, None] - lon[None, :]
            a = np.sin(dlat / 2) ** 2 + np.cos(lat[i:i + 400, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
            d = 2 * 6371000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
            d[d < 1] = np.inf
            nn[i:i + 400] = d.min(1)
        cap = dict(zip(sites.site_code, np.clip(nn * 1.3, 700, 9000)))
        c = self.cells.copy()
        c = c[c.active.fillna(1).astype(int) == 1] if "active" in c else c
        c["tech"] = c.techno.astype(str).str.upper().str[:2]
        c["reach"] = c.bande.astype(str).map(self.BAND_RANGE).fillna(c.tech.map(self.TECH_RANGE)).fillna(2500)
        c["reach"] = np.minimum(c.reach, c.site_code.map(cap).fillna(3000))
        c["az"] = (c.azimut // 10 * 10)
        sec = c.dropna(subset=["az"]).groupby(["site_code", "tech", "az"]).agg(reach=("reach", "max"), n=("reach", "size")).reset_index()
        omni = c[c.az.isna()].groupby(["site_code", "tech"]).reach.max().reset_index()
        by_site = {}
        for r in sec.itertuples(index=False):
            by_site.setdefault(r.site_code, {"s": [], "o": []})["s"].append([int(r.az), r.tech, int(r.reach)])
        for r in omni.itertuples(index=False):
            by_site.setdefault(r.site_code, {"s": [], "o": []})["o"].append([r.tech, int(r.reach)])
        out = {}
        for r in sites.itertuples(index=False):
            d = by_site.get(r.site_code, {"s": [], "o": []})
            reach = max([x[2] for x in d["s"]] + [x[1] for x in d["o"]] + [0]) or int(cap.get(r.site_code, 1500))
            out.setdefault(r.gov, []).append({"site_code": r.site_code, "lat": r.lat, "lon": r.lon, "ville": r.ville,
                                              "technos": r.technos, "reach": reach, "sectors": d["s"], "omni": d["o"]})
        return out

    # ------------------------------------------------------------------ results
    def refresh(self, force=False):
        res = self.registry.resolve()
        sig = Registry.signature(res)
        if not force and sig == self.sig:
            return False
        snap = self._build(res)
        with self.lock:
            old = self.snap
            self.snap, self.sig = snap, sig
        if old is not None:
            for task, v in snap.versions.items():
                if v.get("file") != old.versions.get(task, {}).get("file") or v.get("mtime") != old.versions.get(task, {}).get("mtime"):
                    self.events.append({"t": time.time(), "task": task, "file": v.get("file"), "label": v.get("label")})
        return True

    def watch(self, every=15):
        def loop():
            while True:
                time.sleep(every)
                try:
                    self.refresh()
                except Exception as e:  # keep serving the last good snapshot
                    print("refresh failed:", e, flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def _build(self, res):
        cust = self.base_cust.copy().set_index("msisdn")
        if self.value is not None:
            cust = cust.join(self.value[["rev_3m", "value_source"]], how="left")
            cust["rev_3m"] = cust.rev_3m.clip(lower=0)   # refunds make a few 3-month means negative: no revenue to protect
        versions = {}
        # ---------------- T1 churn
        t1 = res.get("t1_churn", {})
        cust["churn_score"] = np.nan
        cust["churn_p"] = np.nan
        cust["churn_pct"] = np.nan
        cust["churn_status"] = "not scored"
        if t1.get("scores", {}).get("path"):
            s = _read(t1["scores"]["path"])[["msisdn", "score"]].set_index("msisdn").score
            cust = cust.reindex(cust.index.union(s.index))
            cust["churn_score"] = s.reindex(cust.index)
            scored = cust.churn_score.notna()
            in_rs = scored & (cust.churn_score >= 0)
            cust.loc[scored & ~in_rs, "churn_status"] = "already inactive"
            cust.loc[in_rs, "churn_status"] = "at risk set"
            cust.loc[in_rs, "churn_pct"] = cust.loc[in_rs, "churn_score"].rank(pct=True)
            cust.loc[in_rs, "churn_p"] = self._calibrate(t1, cust.loc[in_rs])
            versions["t1_churn"] = dict(label=t1.get("label"), file=Path(t1["scores"]["path"]).name,
                                        path=t1["scores"]["path"], mtime=t1["scores"]["mtime"],
                                        rows=int(scored.sum()), calibrated=bool(cust.churn_p.notna().any()))
        # ---------------- T3 QoE
        t3 = res.get("t3_qoe", {})
        if t3.get("customers", {}).get("path"):
            q = _read(t3["customers"]["path"]).set_index("msisdn")
            keep = ["qoe_score", "qoe_score_linear", "evaluated", "eval_status", "confidence", "calls", "voice_evaluated",
                    "sub_received", "sub_netfail", "never_called", "blk_state", "blk_voice", "blk_history", "blk_trend",
                    "blk_never", "main_driver"]
            q = q[[c for c in keep if c in q.columns]]
            cust = cust.reindex(cust.index.union(q.index))
            for c in q.columns:
                cust[c] = q[c].reindex(cust.index)
            if "home_site" in _read(t3["customers"]["path"]).columns:
                pass
            versions["t3_qoe"] = dict(label=t3.get("label"), file=Path(t3["customers"]["path"]).name,
                                      path=t3["customers"]["path"], mtime=t3["customers"]["mtime"],
                                      rows=int(len(q)), note=t3.get("formula_note"))
        # ---------------- T2 typology
        t2 = res.get("t2_typology", {})
        labels = {}
        if t2.get("labels", {}).get("path"):
            ty = _read(t2["labels"]["path"])
            labels = dict(zip(ty.code.str.strip(), ty.libelle.str.split("-", n=1).str[-1].str.strip()))
        contacts = self.base_contacts.copy()
        contacts["source"] = np.where(contacts.code.notna(), "CRM", None)
        if t2.get("submission", {}).get("path"):
            sub = _read(t2["submission"]["path"])
            sub["pred"] = sub.typologie.astype(str).str.split("-").str[0].str.strip()
            pm = dict(zip(sub.contact_id, sub.pred))
            miss = contacts.code.isna() & contacts.contact_id.isin(pm)
            contacts.loc[miss, "code"] = contacts.loc[miss, "contact_id"].map(pm)
            contacts.loc[miss, "source"] = "T2 model"
            versions["t2_typology"] = dict(label=t2.get("label"), file=Path(t2["submission"]["path"]).name,
                                           path=t2["submission"]["path"], mtime=t2["submission"]["mtime"],
                                           rows=int(len(sub)))
        contacts["family"] = contacts.code.str[:3].map(FAMILY)
        contacts.loc[contacts.family.isna() & contacts.code.notna(), "family"] = "Other request"
        # likely next contact reason per customer
        nxt = None
        if t2.get("next_contact", {}).get("path"):
            nxt = _read(t2["next_contact"]["path"]).set_index("msisdn")
            versions.setdefault("t2_typology", {})["next_contact_file"] = Path(t2["next_contact"]["path"]).name
        t2c = contacts[contacts.code.str[:3].isin(FAMILY)].sort_values("date")
        last = t2c.groupby("msisdn").tail(1).set_index("msisdn")
        cust = cust.reindex(cust.index.union(last.index))
        cust["last_reason"] = last.code.reindex(cust.index)
        cust["last_reason_date"] = last.date.reindex(cust.index)
        cust["last_reason_source"] = last.source.reindex(cust.index)
        if nxt is not None:
            for c in ["code1", "p1", "code2", "p2", "code3", "p3", "distinct_code", "distinct_p", "distinct_lift"]:
                if c in nxt.columns:
                    cust[f"next_{c}"] = nxt[c].reindex(cust.index)
        n90 = contacts[contacts.date >= RECENT_FROM].groupby("msisdn").size()
        cust["contacts_recent"] = n90.reindex(cust.index).fillna(0).astype(int)
        cust["contacts_total"] = contacts.groupby("msisdn").size().reindex(cust.index).fillna(0).astype(int)

        # ---------------- segments (flags behind the marketing actions)
        act = cust.contract_status.eq("a")
        cust["seg_reactivated"] = (cust["product"].eq("mobile") & act & cust.months_since_churn.between(1, 2)).astype(int)
        cust["seg_box_unused"] = (cust["product"].eq("maxbox") & act & cust.flag_30.eq(0)).astype(int)
        cust["seg_heavy_contacts"] = (cust.contacts_recent >= 3).astype(int)
        # poor voice = worst quarter of the T3 score AND voice is what drags it down (v30c also has line-state / usage drivers)
        cust["seg_poor_voice"] = ((cust.get("qoe_score_linear", pd.Series(np.nan, index=cust.index)) <= POOR_QOE)
                                  & cust.get("main_driver", pd.Series("", index=cust.index)).isin(["voice", "never_called"])).astype(int)
        cust.index.name = "msisdn"

        sites, govs = self._aggregate(cust, contacts)
        return Snapshot(cust=cust, sites=sites, govs=govs, contacts=contacts, versions=versions, labels=labels)

    def _calibrate(self, t1, rs):
        """rank -> probability per product, from OOF predictions vs October labels (isotonic)."""
        from sklearn.isotonic import IsotonicRegression
        p = pd.Series(np.nan, index=rs.index)
        oof_path = t1.get("calibration_oof", {}).get("path")
        lab_path = t1.get("calibration_labels", {}).get("path")
        if not oof_path or not lab_path:
            return p
        oof = _read(oof_path).merge(_read(lab_path), on="msisdn")
        oof["product"] = np.where(oof.ligne_pdt.astype(str).str.upper().str.contains("FWA"), "maxbox", "mobile")
        for prod in ("mobile", "maxbox"):
            o = oof[oof["product"] == prod]
            m = rs["product"].eq(prod)
            if len(o) < 100 or not m.any():
                continue
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
            iso.fit(o.oof.rank(pct=True), o.churn_oct)
            p[m] = iso.predict(rs.loc[m, "churn_score"].rank(pct=True))
        return p

    def _aggregate(self, cust, contacts):
        c = cust.reset_index()
        c["poor"] = (c.get("qoe_score_linear") <= POOR_QOE) & c.get("evaluated", False).fillna(False).astype(bool)
        c["evald"] = c.get("evaluated", False).fillna(False).astype(bool)
        c["high_risk"] = c.churn_pct >= 0.9
        rc = contacts[contacts.date >= RECENT_FROM].merge(c[["msisdn", "home_site", "gov"]], on="msisdn", how="left")

        def agg(key, frame_contacts):
            g = c.groupby(key)
            a = pd.DataFrame({
                "customers": g.size(),
                "mobile": g["product"].apply(lambda s: (s == "mobile").sum()),
                "scored": g.churn_p.count(),
                "expected_churners": g.churn_p.sum(),
                "mean_churn_p": g.churn_p.mean(),
                "high_risk": g.high_risk.sum(),
                "qoe_evaluated": g.evald.sum(),
                "mean_qoe": c[c.evald].groupby(key).qoe_score_linear.mean() if "qoe_score_linear" in c else np.nan,
                "poor_qoe": g.poor.sum(),
                "box_unused": g.seg_box_unused.sum(),
                "reactivated": g.seg_reactivated.sum(),
            })
            fam = frame_contacts.groupby([key, "family"]).size().unstack(fill_value=0)
            for f in ["Technical", "Commercial", "Cancellation"]:
                a[f"contacts_{f.lower()}"] = fam[f].reindex(a.index).fillna(0) if f in fam else 0
            a["contacts_recent"] = frame_contacts.groupby(key).size().reindex(a.index).fillna(0)
            top = frame_contacts[frame_contacts.code.str[:3].isin(FAMILY)].groupby(key).code.agg(
                lambda s: s.value_counts().index[0])
            a["top_reason"] = top.reindex(a.index)
            return a

        s = agg("home_site", rc)
        s.index.name = "site_code"
        sites = self.base_sites.set_index("site_code").join(s, how="left").join(
            self.site_inc.set_index("site_code"), how="left")
        num = sites.select_dtypes("number").columns.drop(["lat", "lon"])
        sites[num] = sites[num].fillna(0)
        sites["mean_churn_p"] = s.mean_churn_p.reindex(sites.index)
        sites["mean_qoe"] = s.mean_qoe.reindex(sites.index)
        sites["share_poor_qoe"] = sites.poor_qoe / sites.qoe_evaluated.where(sites.qoe_evaluated > 0)
        # fix-first priority: transparent mix of percentile ranks
        pr = lambda x: x.rank(pct=True)
        if self.qos is not None:
            keep = ["qos", "weakest_family", "weakest_score"] + [c for c in self.qos.columns if c.startswith("q_")]
            sites = sites.join(self.qos[keep], how="left")   # sites without radio KPI stay NaN = "non évalué"
        sites["priority"] = (0.4 * pr(sites.expected_churners) + 0.4 * pr(sites.poor_qoe) +
                             0.2 * pr(sites.inc_minutes_30d if "inc_minutes_30d" in sites else sites.customers * 0))
        sites.loc[sites.customers == 0, "priority"] = 0
        g = agg("gov", rc)
        g.index.name = "gov"
        g["share_poor_qoe"] = g.poor_qoe / g.qoe_evaluated.where(g.qoe_evaluated > 0)
        inc_g = sites.groupby("gov")[["inc_n_30d", "inc_minutes_30d", "inc_major_30d", "inc_n_90d", "inc_open"]].sum() \
            if "inc_n_30d" in sites else None
        if inc_g is not None:
            g = g.join(inc_g, how="left")
        g["sites"] = self.base_sites.groupby("gov").size().reindex(g.index)
        return sites.reset_index(), g.reset_index()

    # ------------------------------------------------------------------ accessors
    def get(self):
        with self.lock:
            return self.snap
