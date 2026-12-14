# Handover: T1 churn (October 2026) → for the T4 web app

> Written 14 Dec 2026 ~00:40 by the Claude session working on T1. Audience: the Claude session building **T4 (web app)**.
> Contains **aggregate numbers only**. The data itself never leaves the EC2 workspace (NDA, see §9).

## 0. TL;DR

- **Task.** Rank the 47,750 T1 test customers by their risk of churning in October 2026. The metric is average precision (PR-AUC). Random ranking scores about 0.026.
- **Best submission so far.** `~/t1_churn/out/sub_02_ens.csv` on EC2 (`ssh odc-hackathon`, user `ubuntu`).
  - Rank ensemble of LightGBM + XGBoost + a custom axial Transformer.
  - **OOF AP 0.5275** (Mobile 0.684, Maxbox 0.168). Lift in the top 1 % is about 30×.
- **What drives the score.** The label is a **state transition**: Mobile churn means the line goes active→inactive, Maxbox churn means the box goes active→suspended. So the model is a **discrete-time hazard model** on an explicit risk set.
- **For T4.** Use `out/test_*.parquet` for the test customers' scores, and the per-customer drivers listed in §7.

## 1. Where everything is (EC2 `~/t1_churn/`)

| Path | What |
|---|---|
| `t1/` | All scripts (local mirror: `/home/skan/Github/OrangeAIHack/t1/` on the laptop, synced with `scp`) |
| `data/*.parquet` | Copies of the S3 inputs plus the feature stores. **Never copy them off EC2.** |
| `data/feat.parquet` | Main feature store: one row per (msisdn, as-of month 202602–202609), about 393 columns, label `y_next` |
| `data/feat_x.parquet`, `data/feat_c.parquet` | Extra peer-relative and cohort blocks. Tested and found neutral (§5). |
| `out/oof_<model>.parquet` | Out-of-fold October predictions (`msisdn, oof`), 73,735 train customers in the risk set |
| `out/test_<model>.parquet` | Test predictions (`msisdn, score`), 31,723 test customers in the risk set |
| `out/sub_02_ens.csv` | **Best submission** (`msisdn, score`, 47,750 rows; customers outside the risk set get −1) |
| `out/*.log`, `out/queue.log` | Training logs and job timeline |
| `.venv/` | My own venv. A `.pth` file exposes the shared `~/.venvs/odc-hackathon`, and I added lightgbm 4.7, xgboost 3.4, catboost 1.2, `structured-data-models` (NVIDIA Kumo). |

## 2. The data that matters for T1

- **Main table.** `Data/competition/t1_churn/bss_history.csv`: 1.48 M rows, one per customer × month, Jan–Oct 2026, 47 columns.
  - Test customers stop in September. Train customers (111,307) have October too.
  - Join keys: `msisdn` (customer), `site` (home site = `site_code`, the first 8 characters of a cell name), `entity_name` (point of sale `PDV_…`).
- **Sizes.** Train: Mobile 52,810 (3.64 % churn), FWA 5G / Maxbox 58,497 (1.69 %). Test: Mobile 22,625, Maxbox 25,125.
- **Maxbox rows** only carry data usage (`total_usage_data`). Voice, SMS and revenue are empty for Maxbox, and all amounts are scaled by a secret factor.
- **Side tables actually used:**
  - Complaints (`lot_teams/reclamations/*`), cut by `creation_date` ≤ the as-of month. About 60 % of contacts carry a typology, giving the RET / REC / RES families.
  - Incidents (`incidents_*`), joined through the home site.
- **Unusable for T1.** SmartCare voice and data (they start 12 Nov and 22 Nov). For test customers, nothing dated after 30 Sep may be used.

## 3. The key discovery: label mechanics and risk set

Measured on the data:

| Product | Churn in month m means | Holds on |
|---|---|---|
| Mobile | `flag_30` goes 1 → 0 (active line becomes inactive for 30 days) | 31,358 / 31,358 rows |
| Maxbox (FWA 5G) | `contract_status` goes `a` → `s`/`d` | 99 % |

- A customer **cannot churn two months in a row**, and churn is reversible: many come back.
- **October risk set**: Mobile with `flag_30(Sep) = 1`, Maxbox with status `a` in September.
  - It holds **≈ 99.9 % of October churners** on 66 % of customers.
  - Everyone outside it is put at the bottom of the ranking.

**September state vs October churn rate** (train customers; useful app/pitch facts):

| September state | October churn |
|---|---|
| Mobile active, status `a` | 7.0 % |
| Mobile active, status `s` | 22 % |
| Mobile active, status `d` | 100 % (42/42) |
| Maxbox status `a`, `flag_30 = 1` | 1.8 % |
| Maxbox status `a`, **`flag_30 = 0` (box unused)** | **25 %** |

**Other measured drivers** (risk-set hazards; from `research/engine_M6_M10.md` and confirmed here):
- **Reactivation.** A Mobile line that just came back from inactivity churns 42–47 % in the next 2 months, against 5 % for lines that never lapsed. This is the #1 retention segment.
- **Tenure.** Mobile lines aged 1–3 months churn about 6× more than lines older than 25 months.
- **Acquisition channel and offer.** The point-of-sale type changes churn by up to 8×, and the offer by up to 180× ("New 3alami" offer: 52 %).
- **Social graph (Mobile).** A falling count of distinct people contacted and falling incoming voice come before inactivity.
- **Complaints.**
  - Maxbox customers with 3 or more contacts in a month: hazard × 2.
  - Mobile complainers churn *less* (they are engaged).
- **Network.** An incident on the home site raises Maxbox churn by about 9 % relative. The effect is small, and Maxbox only.
- **Seasonality.** Churn peaks in July (Mobile) and August (Maxbox). October is a quiet month.

## 4. Method (what produced 0.5275)

1. **Hazard framing with snapshot augmentation.**
   - Each training row is (customer, as-of month M). Features use rows ≤ M only; label = product churn flag at M+1. Training rows are restricted to the risk set at M.
   - As-of months Feb–Aug cover **all customers**, test included (their own history up to September is legal). That gives about 780k rows and 37k events.
   - Train customers' October rows are added with weight 3.
2. **Validation that mimics the hub.**
   - 5 stratified folds over the train customers' October labels. Folds are deterministic by `msisdn` (`common.folds`) and shared by every model.
   - Each fit sees all snapshots plus the in-fold October rows, and predicts the held-out October.
   - OOF AP is computed on all 111,307 train customers, with non-risk customers at the bottom (`common.full_eval`).
3. **Features** (`t1/10_features.py`), about 340 in the final set, all computed as-of M:
   - Status and activity: `contract_status` lags, `flag_30` lags, billing flag; `act_streak` (months since last inactive month), `a_streak`, `inact6`, number of status and flag changes, months since last activity.
   - Usage and revenue, for about 26 numeric series: lags 1–3. For 15 key series also: 3-month mean, ratio to last month and to the 3-month mean, 3-month min, 6-month max, ratio to the 6-month max, CV, 4-month slope, months since the value was last positive, percentile within (month, product).
   - Ratios: incoming share of voice, contacts and SMS; SOS purchases vs repayment (debt) and SOS per recharge; revenue per recharge; data per allowance; all-usage-zero streak.
   - Churn history: product flag lags, cumulative count, months since last churn.
   - Group hazards (empirical-Bayes shrunk, using labels ≤ M only): site, governorate, point of sale, offer, point-of-sale type. Plus the site's share of active customers.
   - Complaints: counts over 30 and 90 days and in total; RES / RET / REC family counts; multi-line and site-mentioned counts; days since last contact and since last cancellation (RES) contact.
   - Incidents on the home site: count, minutes, major-incident count, for M and M−1.
   - Tenure: `life_time`, `life_time % 12`, step change. Categoricals: offer, offer type, customer group, point-of-sale type, governorate, product.
4. **Models**, all scored on the same folds:

| Model | Script | OOF AP | Mobile | Maxbox | Note |
|---|---|---|---|---|---|
| LightGBM v1 | `20_lgb.py` | 0.522 | 0.678 | 0.164 | lr 0.03, 63 leaves, min_child 200, ff 0.5 |
| XGBoost v1 | `21_xgb_cat.py xgb` | 0.5235 | 0.680 | 0.161 | GPU hist, depth 7, eta 0.03 |
| Axial Transformer `ax_v1` | `23_axial_tf.py` | 0.514 | 0.671 | 0.158 | see below |
| **Ensemble (sub_02)** | `30_ensemble.py` | **0.5275** | 0.684 | 0.168 | rank average, weights lgb 0.31 / xgb 0.38 / ax 0.31 |

   - **Custom axial Transformer.** Each customer is 9 monthly steps. Each step is a set of tokens:
     - a CLS token
     - one token per raw BSS scalar (FT-Transformer-style tokenizer)
     - one per categorical column
     - one for the engineered snapshot vector

     The layers alternate attention across features within a month and causal attention across months. There are product-specific hazard heads, auxiliary next-month targets (`flag_30`, status, usage change), EMA weights, and 6 epochs at dropout 0.2.
   - Its value is **diversity**: rank correlation with the GBDTs is about 0.82, against 0.95–0.97 between the GBDTs.

## 5. Tested and rejected, with evidence (useful for the jury and the app's "method" page)

Every result below is on the same folds or measured as incremental AP on top of the ensemble.

| Idea | Result | Decision |
|---|---|---|
| Home-site daily 4G/5G radio KPIs (site × month) | XGB 0.5185 vs 0.5235 | dropped |
| Peer-relative features (own trend vs site / offer / point-of-sale median) | 0.5204, ensemble weight 0 | dropped |
| Activation cohorts (point of sale × offer × activation month). Univariate AP 0.36 on Mobile! | 0.5206, already captured by tenure + point-of-sale/offer hazards | neutral |
| Signal hunt, incremental AP over the ensemble: hourly KPIs with degradation / site-down / RCA labels; daily KPIs for the last 7 days; incident recency; complaint codes; inventory (5G on site); point-of-sale dynamics; mobility | all within ±0.002 (noise) | no new signal in pre-October data |
| GBDT → Transformer distillation (`ax_v2`, teacher out-of-fold inside each fold) | folds +0.005 / −0.001 / −0.001 | running, decided in the ensemble |
| NVIDIA Kumo Tabular (open weights, local, no training) | fold APs 0.52 / 0.47 vs about 0.54 / 0.50 for the trees | running as a possible ensemble member |
| Any October-dated information (e.g. train customers' October churn by site) | would likely help a lot | **forbidden by the rules, not used** |

**Takeaway for the narrative.** Mobile churn is behavioural and very predictable (AP about 0.68). Maxbox is hard (about 0.17) because its BSS is thin. Network quality has a measurable but small effect on churn; it matters for **QoE / complaints (T3, T4)** rather than for T1.

## 6. Things still running (as of 00:40)

`ax_v2` (distilled Transformer), its extra seeds `ax_v2b` / `ax_v2c`, `cat_v4` (CatBoost) and `kumo_s` (Kumo Tabular). Ensemble #3 is built automatically from `out/test_ax_v2.parquet` into `out/sub_03_ens.csv`. To check progress, look at `out/queue.log`, `grep OOF out/*.log`, and the per-model logs.

## 7. What T4 needs from T1, and how to get it

- **Churn risk for test customers.** Use the ensemble score from `out/sub_02_ens.csv` (or the latest `sub_0N_ens.csv`), joined on `msisdn`.
  - −1 means "not in the risk set": already inactive or suspended. Show these as "à reconquérir", not as "low risk".
  - Scores are rank-based in [0,1]. For a "probability" display, calibrate per product on OOF with isotonic regression (`out/oof_*` against `train.churn_oct`).
- **Risk for train customers (October backtest).** Use `out/oof_<model>.parquet`.
- **Risk for every customer *now* (November, for the live app).**
  - Re-run `t1/10_features.py` with the final `WHERE f.month BETWEEN 202602 AND 202609` raised to `202610`. That gives the as-of-October feature rows of train customers; test customers have no October data.
  - Then refit or predict with the saved logic in `20_lgb.py` / `21_xgb_cat.py`.
  - Label this "risque de churn novembre".
- **Per-customer drivers ("variable par variable").**
  - LightGBM: `model.predict(X, pred_contrib=True)` (TreeSHAP; the last column is the bias).
  - XGBoost: `booster.predict(DMatrix, pred_contribs=True)`.
  - Map features to the families in §4.3 for human-readable reasons: "réactivé récemment", "baisse d'usage data", "box inactive ce mois", "offre à fort churn", etc.
- **Aggregates for the map.** Mean risk and expected churners (Σ p) by home `site` and by `localisation` (governorate). Join sites to `inventaire_sites.csv` for lat / lon.
  - Spelling trap: BSS governorates are uppercase with variants (`KAIROUANE`, `MANNOUBA`, `MEDNINE`) and must be normalised to the inventory's names.
- **Action lists.**
  1. Recently reactivated Mobile lines (`act_streak` 1–2): about 45 % hazard, "30-day re-engagement".
  2. Maxbox active but `flag_30 = 0`: 25 % hazard, "box unused → call before suspension".
  3. Maxbox customers with 3 or more contacts in a month: hazard × 2.

## 8. Shared-box etiquette (another teammate trains T2 on the same EC2)

- **Machine:** g4dn.2xlarge (8 vCPU, 30 GB RAM, 1 × T4 16 GB), shared.
  - Don't touch `~/hackathon_guide` or the teammate's `bench.py` / `dl.py` / `stack.py` jobs.
- **GPU memory is the scarce resource.**
  - CatBoost GPU grabs about 95 % of VRAM unless given `gpu_ram_part=0.3`.
  - My lane scripts wait for free VRAM (`common.wait_gpu`) and retry on OOM. The Transformer drops to gradient-accumulation micro-batches when it OOMs.
- **Never `pkill -f <pattern>` / `pgrep -f` inside an ssh command whose own text contains the pattern.** It kills your ssh shell. Kill by PID.
- If SSH says the SSO token expired, the user must run `aws sso login --profile odc-hackathon` on the laptop. Jobs on EC2 keep running.

## 9. Rules that constrain the app (NDA)

- Data stays in the team's AWS workspace. No download to laptops, no GitHub, no public AI service.
  - Bedrock in the team account, used from EC2, is allowed. NVIDIA Kumo is used as local open weights, offline.
- Show tokens only (`MSI_…`, `PDV_…`, `Z02_0003`), with no attempt at re-identification. All data is deleted at the end of the event.
- Fair play for T1: test-customer features use information up to 30 Sep only.
- The app's agent must answer with computed numbers and their source, never invented ones.
