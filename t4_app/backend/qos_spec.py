"""QoS (network quality) score specification, shared by scripts/build_qos.py and the API.

Method (M2): every KPI that has a threshold gets a note per cell-day: 1 = bon, 0.5 = dégradé, 0 = mauvais
(= 100 x (bons + 0.5 x dégradés) / éligibles once averaged). Notes are averaged per family, traffic-weighted over
cells, technologies and days; the site score is the weighted mean of the families that could be evaluated.
A family with no data is "non évalué" (never 0). Availability comes from major and critical incidents.
src = 'dico' when the threshold is in the dictionary, 'team' when we had to propose one."""

WINDOWS = {
    # before the October churn question: used only to estimate how network quality relates to churn
    "assoc": ("2026-09-01", "2026-09-30"),
    # what the map shows: the last 4 weeks of KPI data, aligned with the SmartCare voice window of T3
    "current": ("2026-11-12", "2026-12-10"),
}

ACTION_THRESHOLD = 65.0   # cahier des charges: seuil d'action < 65
REPAIR_TARGET = 90.0      # "très bonne" starts at 90: the scenario value a repaired family reaches

FAMILY_WEIGHTS = {"accessibilite": 0.10, "maintien": 0.10, "radio": 0.15, "charge": 0.25, "debit": 0.25,
                  "disponibilite": 0.15}
FAMILY_LABELS = {"accessibilite": "Access (call and session set-up)", "maintien": "Retention (drops, handovers)",
                 "radio": "Radio quality (CQI, interference)", "charge": "Load (congestion, PRB)",
                 "debit": "Throughput and latency", "disponibilite": "Availability (major incidents)"}
FAMILY_CAUSE = {"accessibilite": "coverage / access", "maintien": "coverage / retention", "radio": "coverage / radio",
                "charge": "saturation", "debit": "saturation / throughput", "disponibilite": "availability"}

# techno, column, dir, good, bad, scale, family, src.  dir 'H' higher is better, 'L' lower is better.
# `scale` converts the column unit into the threshold unit.
THRESHOLDS = [
    ("2g", "cssr_speech_pct", "H", 98, 97, 1, "accessibilite", "dico"),
    ("2g", "sdcch_assign_sr_pct", "H", 97, 95, 1, "accessibilite", "dico"),
    ("2g", "tch_assign_sr_pct", "H", 98, 97, 1, "accessibilite", "dico"),
    ("2g", "drop_rate_speech_pct", "L", 2, 3, 1, "maintien", "dico"),
    ("2g", "sdcch_drop_rate_pct", "L", 2, 3, 1, "maintien", "dico"),
    ("2g", "ho_sr_pct", "H", 95, 90, 1, "maintien", "dico"),
    ("2g", "tch_interference_pct", "L", 5, 6, 1, "radio", "dico"),
    ("2g", "tch_blocking_pct", "L", 1, 2, 1, "charge", "dico"),
    ("2g", "sdcch_blocking_pct", "L", 1, 2, 1, "charge", "dico"),
    ("3g", "hsdpa_user_thr_kbps", "H", 1200, 1000, 1, "debit", "dico"),
    ("3g", "radio_congestion_pct", "L", 1, 2, 1, "charge", "team"),
    ("3g", "code_congestion_pct", "L", 1, 2, 1, "charge", "team"),
    ("3g", "ce_congestion_pct", "L", 1, 2, 1, "charge", "team"),
    ("4g", "erab_sr_pct", "H", 98, 96, 1, "accessibilite", "dico"),
    ("4g", "rrc_sr_pct", "H", 98, 97, 1, "accessibilite", "dico"),
    ("4g", "s1_sr_pct", "H", 98, 97, 1, "accessibilite", "dico"),
    ("4g", "csfb_sr_pct", "H", 98, 95, 1, "accessibilite", "dico"),
    ("4g", "drop_rate_pct", "L", 1.5, 2, 1, "maintien", "dico"),
    ("4g", "ul_interference_dbm", "L", -105, -100, 1, "radio", "dico"),
    ("4g", "avg_cqi", "H", 7.5, 7, 1, "radio", "dico"),
    ("4g", "dl_prb_load_pct", "L", 78, 80, 1, "charge", "dico"),
    ("4g", "ul_prb_load_pct", "L", 78, 80, 1, "charge", "dico"),
    ("4g", "dl_user_thr_mbps", "H", 5000, 4000, 1000, "debit", "dico"),
    ("4g", "ul_user_thr_mbps", "H", 1200, 1000, 1000, "debit", "dico"),
    ("4g", "dl_radio_delay_ms", "L", 190, 200, 1, "debit", "dico"),
    ("5g", "sgnb_add_sr_pct", "H", 98, 97, 1, "accessibilite", "dico"),
    ("5g", "drb_setup_sr_pct", "H", 98, 97, 1, "accessibilite", "dico"),
    ("5g", "drb_drop_rate_pct", "L", 8, 10, 1, "maintien", "dico"),
    ("5g", "ul_interference_dbm", "L", -100, -98, 1, "radio", "dico"),
    ("5g", "avg_cqi", "H", 10, 9, 1, "radio", "dico"),
    ("5g", "ul_rbler", "L", 10, 15, 100, "radio", "dico"),
    ("5g", "dl_prb_load_pct", "L", 80, 85, 1, "charge", "dico"),
    ("5g", "ul_prb_load_pct", "L", 80, 85, 1, "charge", "dico"),
    ("5g", "dl_user_thr_kbps", "H", 15, 10, 0.001, "debit", "dico"),
    ("5g", "ul_user_thr_kbps", "H", 3, 2, 0.001, "debit", "dico"),
    ("5g", "service_delay", "L", 45, 50, 0.001, "debit", "dico"),
]

# traffic weight of a cell-day, per technology (KPIs without a threshold are weights, not scores)
TRAFFIC = {"2g": "speech_traffic_erl*0.1 + edge_dl_volume_gb + edge_ul_volume_gb",
           "3g": "data_volume_dlul + speech_traffic_erl*0.1",
           "4g": "dl_volume_gb + ul_volume_gb", "5g": "dl_volume_gb + ul_volume_gb"}
# column that holds the site code, per technology
# (4G/5G enodeb/gnodeb look like Z10_0050_TF, 3G cells like Z02_0003_..: the site code is the first 8 characters)
SITE_EXPR = {"2g": "left(site, 8)", "3g": "left(cell, 8)", "4g": "left(enodeb, 8)", "5g": "left(gnodeb, 8)"}


def note_sql(col, d, good, bad, scale):
    """SQL expression: 1 bon / 0.5 dégradé / 0 mauvais / NULL not evaluated."""
    v = f"({col}*{scale})"
    if d == "H":
        return f"case when {col} is null then null when {v}>={good} then 1.0 when {v}>={bad} then 0.5 else 0.0 end"
    return f"case when {col} is null then null when {v}<={good} then 1.0 when {v}<={bad} then 0.5 else 0.0 end"


def combine(q):
    """q: dict family -> score (0-100) or None. Weighted mean over the families that were evaluated, else None."""
    num = den = 0.0
    for f, w in FAMILY_WEIGHTS.items():
        v = q.get(f)
        if v is not None and v == v:  # not None, not NaN
            num += w * v
            den += w
    return None if den == 0 else num / den


def weakest(q):
    """(family, score) of the lowest evaluated family, ties broken by the larger weight."""
    cands = [(v, -FAMILY_WEIGHTS[f], f) for f, v in q.items() if f in FAMILY_WEIGHTS and v is not None and v == v]
    if not cands:
        return None, None
    v, _, f = min(cands)
    return f, v


def repaired(q, family, target=REPAIR_TARGET):
    """QoS after lifting one family to `target` (never lowers it). Returns (new_qos, new_family_scores)."""
    q2 = dict(q)
    if q2.get(family) is not None and q2[family] == q2[family]:
        q2[family] = max(q2[family], target)
    return combine(q2), q2


if __name__ == "__main__":
    # self-check of the helpers and of the SQL note thresholds
    import duckdb
    c = duckdb.connect()
    t = {(a, b): (d, g, bd, s) for a, b, d, g, bd, s, *_ in THRESHOLDS}
    chk = lambda k, x: c.execute(f"select {note_sql('x', *t[k])} from (select {x} as x)").fetchone()[0]
    assert chk(("4g", "dl_user_thr_mbps"), 4.5) == 0.5      # 4.5 Mbps = 4500 kbit/s -> degraded
    assert chk(("4g", "dl_user_thr_mbps"), 12) == 1.0
    assert chk(("5g", "dl_user_thr_kbps"), 9000) == 0.0     # 9 Mbps -> bad
    assert chk(("4g", "ul_interference_dbm"), -102) == 0.5
    assert chk(("4g", "ul_interference_dbm"), -99) == 0.0
    assert chk(("5g", "service_delay"), 15000) == 1.0       # 15 ms
    assert chk(("4g", "erab_sr_pct"), "null") is None
    assert abs(sum(FAMILY_WEIGHTS.values()) - 1) < 1e-9
    q = {"accessibilite": 100, "maintien": 100, "radio": 100, "charge": 40, "debit": 80, "disponibilite": None}
    assert combine(q) == (10 + 10 + 15 + 10 + 20) / 0.85
    assert weakest(q) == ("charge", 40)
    new, q2 = repaired(q, "charge")
    assert q2["charge"] == 90 and new > combine(q)
    assert repaired(q, "accessibilite")[1]["accessibilite"] == 100   # never lowers a family
    assert combine({}) is None and weakest({"charge": None}) == (None, None)
    print("qos_spec self-check OK")
