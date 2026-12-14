"""Build site QoS (network quality) tables from the daily radio KPIs (run once, a few minutes).

Reads cache/raw/kpi_radio_{2g,3g,4g,5g}_daily.csv (downloaded from S3 if missing, stays on the instance) and
cache/raw/incidents*.csv; writes cache/base/site_qos.parquet (one row per site and window) and
cache/base/qos_meta.json (thresholds, weights, windows, coverage). Method: backend/qos_spec.py.

usage: python scripts/build_qos.py
"""
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
import qos_spec as S  # noqa: E402

RAW, BASE = ROOT / "cache" / "raw", ROOT / "cache" / "base"
BUCKET, REGION = "odc-hackathon-tn-2026-assets", "eu-north-1"
KPI_KEY = "Data/lot_teams/kpi_radio/kpi_radio_{t}_daily.csv"
SITE_RE = r"^Z\d{2}_\d{4}$"
FAMS = ["accessibilite", "maintien", "radio", "charge", "debit"]


def fetch():
    missing = [t for t in S.TRAFFIC if not (RAW / f"kpi_radio_{t}_daily.csv").exists()]
    if not missing:
        return
    import boto3
    s3 = boto3.client("s3", region_name=REGION)
    RAW.mkdir(parents=True, exist_ok=True)
    for t in missing:
        print("downloading", KPI_KEY.format(t=t), flush=True)
        s3.download_file(BUCKET, KPI_KEY.format(t=t), str(RAW / f"kpi_radio_{t}_daily.csv"))


def main():
    fetch()
    BASE.mkdir(parents=True, exist_ok=True)
    inv = set(pd.read_parquet(BASE / "sites.parquet").site_code)
    c = duckdb.connect()
    c.execute("SET threads=2; SET memory_limit='6GB'; SET preserve_insertion_order=false")
    d0 = min(w[0] for w in S.WINDOWS.values())
    d1 = max(w[1] for w in S.WINDOWS.values())
    parts, cover = [], {}
    for t in S.TRAFFIC:
        sel = []
        for fam in FAMS:
            ns = [S.note_sql(col, d, g, b, s) for tt, col, d, g, b, s, ff, _ in S.THRESHOLDS if tt == t and ff == fam]
            if not ns:
                sel.append(f"null::double as {fam}")
                continue
            num = " + ".join(f"coalesce({n}, 0)" for n in ns)
            den = " + ".join(f"(({n}) is not null)::int" for n in ns)
            sel.append(f"({num}) / nullif({den}, 0) as {fam}")
        w = S.TRAFFIC[t]
        parts.append(f"""select {S.SITE_EXPR[t]} as site, date::date as date, '{t}' as tech, ({w}) as w, {', '.join(sel)}
            from read_csv_auto('{RAW}/kpi_radio_{t}_daily.csv')
            where date::date between date '{d0}' and date '{d1}' and integrity_pct >= 80 and ({w}) > 0""")
        print("scanning", t, flush=True)
    c.execute(f"create table cell_day as {' union all by name '.join(parts)}")
    for t, n, ok in c.execute(f"""select tech, count(*), sum(regexp_matches(site, '{SITE_RE}')::int)
                                  from cell_day group by 1""").fetchall():
        cover[t] = {"cell_days": int(n), "valid_site_code": round(ok / n, 4)}
    c.execute(f"delete from cell_day where not regexp_matches(site, '{SITE_RE}')")
    c.register("inv", pd.DataFrame({"site": sorted(inv)}))
    for t in cover:
        n_in, n_all = c.execute(f"select count(distinct site) filter (where site in (select site from inv)), count(distinct site) from cell_day where tech='{t}'").fetchone()
        cover[t]["sites_in_inventory"] = f"{n_in}/{n_all}"

    # incidents: major and critical ones count as unavailability (minor = no service loss by definition)
    inc = pd.read_csv(RAW / "incidents_2026.csv", usecols=["incident_id", "date_debut", "date_fin", "criticite"])
    isites = pd.read_csv(RAW / "incidents_sites_2026.csv", usecols=["incident_id", "site_code"])
    x = isites.merge(inc[inc.criticite.isin(["Majeur", "Critique"])], on="incident_id")
    x["start"] = pd.to_datetime(x.date_debut, errors="coerce")
    x["end"] = pd.to_datetime(x.date_fin, errors="coerce").fillna(pd.Timestamp("2026-12-11"))

    out = []
    for win, (a, b) in S.WINDOWS.items():
        fam_sql = ", ".join(
            f"100 * sum(w * {f}) filter (where {f} is not null) / nullif(sum(w) filter (where {f} is not null), 0) as q_{f}"
            for f in FAMS)
        df = c.execute(f"""select site as site_code, {fam_sql}, sum(w) as traffic, count(distinct date) as n_days,
                           string_agg(distinct tech, '/' order by tech) as techs
                           from cell_day where date between date '{a}' and date '{b}' group by 1""").df()
        lo, hi = pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1)
        ov = (x.end.clip(upper=hi) - x.start.clip(lower=lo)).dt.total_seconds().div(60).clip(lower=0)
        down = ov.groupby(x.site_code).sum().clip(upper=(hi - lo).total_seconds() / 60)
        df["q_disponibilite"] = 100 * (1 - down.reindex(df.site_code).fillna(0).values / ((hi - lo).total_seconds() / 60))
        df["window"] = win
        out.append(df)
    q = pd.concat(out, ignore_index=True)
    q["qos"] = [S.combine({f: r[f"q_{f}"] for f in S.FAMILY_WEIGHTS}) for r in q.to_dict("records")]
    wk = [S.weakest({f: r[f"q_{f}"] for f in S.FAMILY_WEIGHTS}) for r in q.to_dict("records")]
    q["weakest_family"] = [w[0] for w in wk]
    q["weakest_score"] = [w[1] for w in wk]
    q.to_parquet(BASE / "site_qos.parquet")

    cur, ass = (q[q.window == k].set_index("site_code") for k in ("current", "assoc"))
    both = cur.qos.dropna().index.intersection(ass.qos.dropna().index)
    meta = {"windows": S.WINDOWS, "weights": S.FAMILY_WEIGHTS, "action_threshold": S.ACTION_THRESHOLD,
            "repair_target": S.REPAIR_TARGET, "coverage": cover,
            "thresholds": [dict(zip(["tech", "column", "dir", "good", "bad", "scale", "family", "src"], r)) for r in S.THRESHOLDS],
            "sites": {k: int(q[q.window == k].qos.notna().sum()) for k in S.WINDOWS},
            "inventory_sites": len(inv),
            "share_below_65": {k: round(float((q[q.window == k].qos < S.ACTION_THRESHOLD).mean()), 4) for k in S.WINDOWS},
            "mean_qos": {k: round(float(q[q.window == k].qos.mean()), 2) for k in S.WINDOWS},
            "site_corr_sep_vs_nov": round(float(cur.loc[both].qos.corr(ass.loc[both].qos)), 3)}
    json.dump(meta, open(BASE / "qos_meta.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("thresholds",)}, indent=1))
    for k in S.WINDOWS:
        print(k, "qos quantiles", q[q.window == k].qos.quantile([.05, .25, .5, .75, .95]).round(1).tolist(),
              "weakest family mix", q[q.window == k].weakest_family.value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
