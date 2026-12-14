"""T1 feature store: one row per (msisdn, as-of month M), features from rows <= M only, label y_next = product churn
flag at M+1 (Mobile: churn_mobile, FWA 5G: churn_max). Covers every customer in bss_history (train, test, other).
Train customers' October rows are used ONLY as the label of their M=Sep snapshot, never as features.
Output: data/feat.parquet (as-of months 202602..202609).
"""
import duckdb

NUM = ["usage_voix", "total_in", "outgoing_contacts", "incoming_contacts", "total_contacts", "outgoing_messages",
       "incoming_messages", "total_usage_data", "total_option", "total_sos", "total_bonus", "total_transfert",
       "total_forfait", "total_others", "revenu_op_voix", "revenu_op_data", "revenu_op_2en1", "rev_data",
       "total_rev_rbt", "revenu_conso", "total_rev_api", "total_rev_vas", "revenu_total", "total_recharge",
       "sos_buy", "sos_rep"]
# key series get the full window treatment; the rest get lags only
KEY = ["usage_voix", "total_in", "total_contacts", "outgoing_messages", "total_usage_data", "total_option",
       "total_sos", "total_bonus", "total_forfait", "revenu_total", "total_recharge", "rev_data", "revenu_conso",
       "sos_buy", "incoming_messages"]

KPI_D = ["thr4", "bad_thr4", "prb4", "cqi4", "drop4", "thr5", "bad_thr5", "prb5", "drop5", "sgnb5", "vol4", "vol5"]

c = duckdb.connect()
c.execute("SET threads=4; SET memory_limit='8GB'; SET preserve_insertion_order=false")

c.execute("""CREATE TABLE b AS SELECT h.* EXCLUDE (contrat_change),
  CASE WHEN ligne_pdt='Mobile' THEN churn_mobile ELSE churn_max END y,
  montant_achat_sos_data+montant_achat_sos_voix+montant_achat_sos_2en1 sos_buy,
  montant_remb_sos_data+montant_remb_sos_voix+montant_remb_sos_2en1 sos_rep,
  (month//100-2026)*12 + month%100 mi,
  CASE WHEN ligne_pdt='Mobile' THEN flag_30=1 ELSE contract_status='a' END at_risk
  FROM 'data/bss_history.parquet' h""")

# ---------- group-level historical hazards (observable at end of M: only labels <= M) ----------
def hazard(key, name, prior=30):
    """cumulative churn hazard of a group up to month M, shrunk toward the product mean (empirical Bayes)."""
    c.execute(f"""CREATE TABLE {name} AS
      WITH g AS (SELECT ligne_pdt, {key} k, month, sum(y) s, count(*) n FROM b
                 WHERE prev_risk GROUP BY ALL),
      gm AS (SELECT ligne_pdt, month, sum(s)/sum(n) p FROM g GROUP BY ALL),
      cum AS (SELECT ligne_pdt, k, month, s m_s, n m_n,
              sum(s) OVER (PARTITION BY ligne_pdt, k ORDER BY month) cs,
              sum(n) OVER (PARTITION BY ligne_pdt, k ORDER BY month) cn FROM g)
      SELECT cum.ligne_pdt, k, cum.month, (cs + {prior}*p)/(cn+{prior}) {name}_cum,
             (m_s + {prior}*p)/(m_n+{prior}) {name}_m, cn {name}_n
      FROM cum JOIN (SELECT ligne_pdt, month, avg(p) OVER (PARTITION BY ligne_pdt ORDER BY month) p FROM gm) USING (ligne_pdt, month)""")

# prev_risk: the row was in the risk set the month before (so y is a proper hazard event)
c.execute("""ALTER TABLE b ADD COLUMN prev_risk BOOLEAN""")
c.execute("""UPDATE b SET prev_risk = x.pr FROM (SELECT msisdn, month, lag(at_risk) OVER (PARTITION BY msisdn ORDER BY month) pr FROM b) x
             WHERE b.msisdn=x.msisdn AND b.month=x.month""")
for key, name in [("site", "hz_site"), ("localisation", "hz_gov"), ("entity_name", "hz_pdv"),
                  ("offer_name", "hz_offer"), ("entity_type_name", "hz_pdvtype")]:
    hazard(key, name)

# site-level share of inactive customers this month (local signal, all customers, observable at M)
c.execute("""CREATE TABLE site_act AS SELECT site, month, avg(flag_30) site_act_m, avg((contract_status='a')::INT) site_a_m,
             count(*) site_cust FROM b GROUP BY ALL""")

# ---------- complaints (cut by creation_date) ----------
# Maxbox contacts carry no typology in lot_teams; the T2 training labels (by contact_id) fill ~42 % of them (RES: hazard x5)
c.execute("""CREATE TABLE cr AS SELECT msisdn, creation_date d, plusieurs_lignes pl, site_mentionne IS NOT NULL sm,
  CASE WHEN typ LIKE 'RES%' THEN 'res' WHEN typ LIKE 'RET%' THEN 'ret' WHEN typ LIKE 'REC%' THEN 'rec'
       WHEN typ IS NULL THEN 'unk' ELSE 'oth' END fam,
  regexp_matches(coalesce(typ,''), '^(RES761|RES728|RES773|REC543|REC5101|RET633)') hi
  FROM (SELECT r.*, coalesce(r.typologie, t2.typologie) typ FROM (SELECT * FROM 'data/reclamations_mobile_2026.parquet'
        UNION ALL SELECT * FROM 'data/reclamations_maxbox_2026.parquet') r
        LEFT JOIN 'data/t2_train.parquet' t2 USING (contact_id))""")
c.execute("""CREATE TABLE months AS SELECT DISTINCT month, last_day(strptime(month::VARCHAR||'01','%Y%m%d'))::TIMESTAMP + INTERVAL 1 DAY eom FROM b""")
c.execute("""CREATE TABLE crf AS SELECT cr.msisdn, m.month,
  count(*) FILTER (WHERE d >= eom - INTERVAL 30 DAY) c30,
  count(*) FILTER (WHERE d >= eom - INTERVAL 90 DAY) c90,
  count(*) c_all,
  count(*) FILTER (WHERE fam='res') c_res_all,
  count(*) FILTER (WHERE fam='res' AND d >= eom - INTERVAL 90 DAY) c_res90,
  count(*) FILTER (WHERE fam='res' AND d >= eom - INTERVAL 30 DAY) c_res30,
  count(*) FILTER (WHERE hi AND d >= eom - INTERVAL 30 DAY) c_hi30,
  count(*) FILTER (WHERE hi AND d >= eom - INTERVAL 90 DAY) c_hi90,
  count(*) FILTER (WHERE fam='unk' AND d >= eom - INTERVAL 30 DAY) c_unk30,
  count(*) FILTER (WHERE fam='ret' AND d >= eom - INTERVAL 90 DAY) c_ret90,
  count(*) FILTER (WHERE fam='rec' AND d >= eom - INTERVAL 90 DAY) c_rec90,
  count(*) FILTER (WHERE fam='ret') c_ret_all,
  count(*) FILTER (WHERE fam='rec') c_rec_all,
  sum(pl) c_pl, sum(sm::INT) c_sm,
  date_diff('day', max(d), eom) d_last_cont,
  date_diff('day', max(d) FILTER (WHERE fam='res'), eom) d_last_res
  FROM cr JOIN months m ON cr.d < m.eom GROUP BY cr.msisdn, m.month, m.eom""")

# ---------- incidents on the home site ----------
c.execute("""CREATE TABLE inc AS SELECT s.site_code site, year(s.date_debut)*100+month(s.date_debut) AS "month",
  count(*) n_inc, sum(coalesce(i.duree_min,0)) inc_min, count(*) FILTER (WHERE i.criticite IN ('Majeur','Critique')) n_inc_maj
  FROM 'data/incidents_sites_2026.parquet' s JOIN 'data/incidents_2026.parquet' i USING (incident_id) GROUP BY ALL""")

# ---------- per-customer windows ----------
W = "OVER (PARTITION BY b.msisdn ORDER BY b.month"
def win(frame): return f"{W} ROWS BETWEEN {frame})"
lags = ",\n".join(f"lag({x},{k}) {W}) {x}_l{k}" for x in NUM for k in (1, 2, 3))
keyw = ",\n".join(
    f"""avg({x}) {win('3 PRECEDING AND 1 PRECEDING')} {x}_m3,
    {x} / (avg({x}) {win('3 PRECEDING AND 1 PRECEDING')} + 1) {x}_r3,
    {x} / (lag({x}) {W}) + 1) {x}_r1,
    min({x}) {win('2 PRECEDING AND CURRENT ROW')} {x}_min3,
    max({x}) {win('5 PRECEDING AND CURRENT ROW')} {x}_max6,
    {x} / (max({x}) {win('5 PRECEDING AND CURRENT ROW')} + 1) {x}_rmax6,
    stddev_samp({x}) {win('5 PRECEDING AND CURRENT ROW')} / (avg({x}) {win('5 PRECEDING AND CURRENT ROW')} + 1) {x}_cv6,
    regr_slope({x}, mi) {win('3 PRECEDING AND CURRENT ROW')} {x}_slope4,
    mi - max(CASE WHEN {x} > 0 THEN mi END) {W} ROWS UNBOUNDED PRECEDING) {x}_m_since_pos,
    percent_rank() OVER (PARTITION BY b.month, b.ligne_pdt ORDER BY {x}) {x}_pr"""
    for x in KEY)

c.execute(f"""CREATE TABLE f AS SELECT
  b.msisdn, b.month, b.mi, b.ligne_pdt, b.at_risk, b.y y0,
  lead(b.y) {W}) y_next, lead(b.month) {W}) month_next,
  b.offer_name, b.type_offre, b.prgname, b.entity_type_name, b.entity_name, b.localisation, b.site,
  b.contract_status cs0, lag(b.contract_status,1) {W}) cs1, lag(b.contract_status,2) {W}) cs2, lag(b.contract_status,3) {W}) cs3,
  b.flag_30 f0, lag(b.flag_30,1) {W}) f1, lag(b.flag_30,2) {W}) f2, lag(b.flag_30,3) {W}) f3, lag(b.flag_30,4) {W}) f4, lag(b.flag_30,5) {W}) f5,
  b.flag_facturation ff0, lag(b.flag_facturation,1) {W}) ff1, lag(b.flag_facturation,2) {W}) ff2,
  lag(b.y,1) {W}) y1, lag(b.y,2) {W}) y2, lag(b.y,3) {W}) y3,
  sum(b.y) {W} ROWS UNBOUNDED PRECEDING) y_cum,
  b.mi - max(CASE WHEN b.y=1 THEN b.mi END) {W} ROWS UNBOUNDED PRECEDING) m_since_churn,
  b.mi - max(CASE WHEN b.flag_30=0 THEN b.mi END) {W} ROWS UNBOUNDED PRECEDING) act_streak,
  b.mi - max(CASE WHEN b.contract_status<>'a' THEN b.mi END) {W} ROWS UNBOUNDED PRECEDING) a_streak,
  b.mi - max(CASE WHEN b.flag_30=1 THEN b.mi END) {W} ROWS UNBOUNDED PRECEDING) m_since_active,
  b.mi - max(CASE WHEN b.flag_facturation=1 THEN b.mi END) {W} ROWS UNBOUNDED PRECEDING) m_since_fact,
  sum(1-b.flag_30) {W} ROWS UNBOUNDED PRECEDING) inact_all,
  sum(1-b.flag_30) {win('5 PRECEDING AND CURRENT ROW')} inact6,
  sum((b.contract_status<>'a')::INT) {W} ROWS UNBOUNDED PRECEDING) nona_all,
  sum((b.contract_status <> lag_cs)::INT) {W} ROWS UNBOUNDED PRECEDING) n_status_changes,
  sum((b.flag_30 <> lag_f)::INT) {W} ROWS UNBOUNDED PRECEDING) n_flag_changes,
  count(*) {W} ROWS UNBOUNDED PRECEDING) n_obs,
  b.mi - min(b.mi) {W} ROWS UNBOUNDED PRECEDING) panel_age,
  b.life_time, b.life_time % 12 lt_mod12, b.life_time - lag(b.life_time) {W}) lt_step,
  b.site IS NULL no_site, (b.site <> lag(b.site) {W}))::INT site_changed,
  (b.offer_name <> lag(b.offer_name) {W}))::INT offer_changed,
  (b.localisation <> lag(b.localisation) {W}))::INT gov_changed,
  {", ".join(f"b.{x}" for x in NUM)},
  {lags},
  {keyw},
  b.total_in / (b.usage_voix + b.total_in + 1) in_share_voice,
  b.incoming_contacts / (b.total_contacts + 1) in_share_contacts,
  b.incoming_messages / (b.outgoing_messages + b.incoming_messages + 1) in_share_sms,
  b.sos_buy / (b.total_recharge + 1) sos_per_recharge, (b.sos_buy - b.sos_rep) sos_debt,
  sum(b.sos_buy - b.sos_rep) {win('5 PRECEDING AND CURRENT ROW')} sos_debt6,
  b.revenu_total / (b.total_recharge + 1) rev_per_recharge,
  b.total_usage_data / (b.total_forfait + b.total_bonus + b.total_option + 1) data_per_alloc,
  (b.usage_voix + b.total_in + b.total_usage_data + b.outgoing_messages = 0)::INT all_zero,
  sum((b.usage_voix + b.total_in + b.total_usage_data + b.outgoing_messages = 0)::INT) {win('5 PRECEDING AND CURRENT ROW')} all_zero6
  FROM (SELECT *, lag(contract_status) OVER (PARTITION BY msisdn ORDER BY month) lag_cs,
               lag(flag_30) OVER (PARTITION BY msisdn ORDER BY month) lag_f FROM b) b""")

joins = """
  LEFT JOIN crf USING (msisdn, month)
  LEFT JOIN site_act USING (site, month)
  LEFT JOIN inc i0 ON i0.site=f.site AND i0.month=f.month
  LEFT JOIN inc i1 ON i1.site=f.site AND i1.month=f.month-1
  LEFT JOIN hz_site hs ON hs.ligne_pdt=f.ligne_pdt AND hs.k=f.site AND hs.month=f.month
  LEFT JOIN hz_gov hg ON hg.ligne_pdt=f.ligne_pdt AND hg.k=f.localisation AND hg.month=f.month
  LEFT JOIN hz_pdv hp ON hp.ligne_pdt=f.ligne_pdt AND hp.k=f.entity_name AND hp.month=f.month
  LEFT JOIN hz_offer ho ON ho.ligne_pdt=f.ligne_pdt AND ho.k=f.offer_name AND ho.month=f.month
  LEFT JOIN hz_pdvtype ht ON ht.ligne_pdt=f.ligne_pdt AND ht.k=f.entity_type_name AND ht.month=f.month"""
c.execute(f"""COPY (SELECT f.*, (f.month % 100) + 1 AS target_m,
  coalesce(c30,0) c30, coalesce(c90,0) c90, coalesce(c_all,0) c_all, coalesce(c_res_all,0) c_res_all,
  coalesce(c_res90,0) c_res90, coalesce(c_ret90,0) c_ret90, coalesce(c_rec90,0) c_rec90,
  coalesce(c_res30,0) c_res30, coalesce(c_hi30,0) c_hi30, coalesce(c_hi90,0) c_hi90, coalesce(c_unk30,0) c_unk30,
  coalesce(c_ret_all,0) c_ret_all, coalesce(c_rec_all,0) c_rec_all, coalesce(c_pl,0) c_pl, coalesce(c_sm,0) c_sm,
  d_last_cont, d_last_res,
  site_act_m, site_a_m, site_cust,
  coalesce(i0.n_inc,0) n_inc0, coalesce(i0.inc_min,0) inc_min0, coalesce(i0.n_inc_maj,0) n_inc_maj0,
  coalesce(i1.n_inc,0) n_inc1, coalesce(i1.inc_min,0) inc_min1,
  hz_site_cum, hz_site_m, hz_site_n, hz_gov_cum, hz_gov_m, hz_pdv_cum, hz_pdv_m, hz_pdv_n,
  hz_offer_cum, hz_offer_m, hz_pdvtype_cum,
  k0.* EXCLUDE (site, "month"),
  {", ".join(f"k0.{x} - k1.{x} AS {x}_d1" for x in KPI_D)}
  FROM f {joins}
  LEFT JOIN 'data/site_kpi.parquet' k0 ON k0.site=f.site AND k0.month=f.month
  LEFT JOIN 'data/site_kpi.parquet' k1 ON k1.site=f.site AND k1.month=f.month-1
  WHERE f.month BETWEEN 202602 AND 202609) TO 'data/feat.parquet' (FORMAT parquet)""")

print(c.execute("""SELECT month, ligne_pdt, count(*) n, sum(at_risk::INT) risk, sum(y_next) FILTER (WHERE at_risk) pos,
  sum(y_next) FILTER (WHERE NOT at_risk) pos_out FROM 'data/feat.parquet' GROUP BY ALL ORDER BY 2,1""").df().to_string())
print("n columns:", len(c.execute("DESCRIBE SELECT * FROM 'data/feat.parquet'").fetchall()))
