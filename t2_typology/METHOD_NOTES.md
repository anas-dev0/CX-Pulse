# T2 · Typology of a contact: method note and reproduction

Predict the CRM typology code (e.g. `RET632`) of each test contact, without text, from what is known about the
customer and the network **before** the contact. Metric: weighted F1 over codes (baseline "always RET632" = 0.122).

**Result:** 5-fold customer-grouped CV weighted F1 **0.396** (blend of 6 models + per-class decision weights, estimated
on held-out halves). Public leaderboard: v1 blend = **0.400**. Best single model: XGBoost 0.371 raw / 0.389 tuned.

## Setup

```bash
source ~/.venvs/odc-hackathon/bin/activate
pip install lightgbm xgboost catboost duckdb pyarrow scikit-learn torch   # torch with CUDA for dl.py
# data (stays on the instance), from s3://odc-hackathon-tn-2026-assets (eu-north-1)
cd /home/ubuntu/t2_typology/data
aws s3 cp --recursive s3://odc-hackathon-tn-2026-assets/Data/competition/t2_typology/ t2/
for d in reclamations bss incidents inventaire; do
  aws s3 cp --recursive s3://odc-hackathon-tn-2026-assets/Data/lot_teams/$d/ $d/; done
# only for the (rejected) KPI experiment:
aws s3 cp s3://odc-hackathon-tn-2026-assets/Data/lot_teams/kpi_radio/kpi_radio_4g_daily.csv kpi/
aws s3 cp s3://odc-hackathon-tn-2026-assets/Data/lot_teams/kpi_radio/kpi_radio_5g_daily.csv kpi/
```

## Reproduce the submission

```bash
cd /home/ubuntu/t2_typology/src
python features.py                                   # -> data/feat_base.parquet (166 features, ~40 s)
python features2.py                                  # -> data/feat_v2.parquet (32 round-2 features)
python bench.py xgb xgbfast et cat                   # GPU XGBoost x2, ExtraTrees, GPU CatBoost (OOF + test probs in outputs/)
python dl.py ftt seqtr --extra "" --seeds 3 --tag _base3   # the two Transformers, 3 seeds each (GPU)
python bench.py xgb xgbfast cat et --extra v2 --tag _v2      # round-2 versions (tags: xgb_v2, xgbfast_v2, cat_v2, et_v2)
python dl.py ftt seqtr --extra v2 --seeds 3 --tag _v2s3
python dl.py tabm --extra "" --seeds 3 --tag _base3
# final (v5): every model on base + round-2 features, plus the base-feature Transformers/TabM
python ensemble.py xgb_v2 xgbfast_v2 cat_v2 et_v2 ftt_v2s3 seqtr_v2s3 ftt_base3 seqtr_base3 tabm_base3 --out submission_t2_v5.csv
# v6: same blend and weights as v5, but the boosted models are refit on 100% of train
# (rounds from fold-0 early stopping x 1.15; XGBoost averaged over 5 seeds). OOF predictions stay the 5-fold ones.
python refit_full.py cat_v2 xgb_v2_bag xgbfast_v2_bag
python ensemble.py xgb_v2_bag xgbfast_v2_bag cat_v2_full et_v2 ftt_v2s3 seqtr_v2s3 ftt_base3 seqtr_base3 tabm_base3 --out submission_t2_v6.csv
# v7: tuned deep XGBoost (5-fold name xgbp_deepg; full refit, 5 seeds) + the v6 models
XGB_PARAMS='{"lr":0.05,"max_depth":10,"colsample_bytree":0.6,"reg_lambda":40,"gamma":1.0,"random_state":7}' \
  python bench.py xgbp --extra v2 --tag _deepg
python refit_full.py xgbp_deepg_bag
python ensemble.py xgbp_deepg_bag xgb_v2_bag xgbfast_v2_bag cat_v2_full et_v2 ftt_v2s3 seqtr_v2s3 ftt_base3 seqtr_base3 tabm_base3 --out submission_t2_v7.csv
# v10 (recommended) = v9 with the leaf-wise CatBoost averaged over 2 seeds (catp_lg2 = mean of catp_lg, catp_lg_s77):
CAT_PARAMS='{"grow_policy":"Lossguide","max_leaves":48,"depth":10,"min_data_in_leaf":20,"random_seed":77}' python bench.py catp --extra v2 --tag _lg_s77
python ensemble.py xgbp_deepg3_full catp_lg2 cat_v2_full xgb_v2_bag et_v2 ftt_v2s3 seqtr_v2s6 seqtr_base3 tabm_base3 --bag 20 --out submission_t2_v10.csv
# v9: + leaf-wise CatBoost, deep XGBoost averaged over 3 seeds (5-fold OOF; test = 5-seed full refit),
# sequence Transformer averaged over 6 seeds, and per-class weights bagged over 20 customer bootstraps
XGB_PARAMS='{"lr":0.05,"max_depth":10,"colsample_bytree":0.6,"reg_lambda":40,"gamma":1.0,"random_state":11}' python bench.py xgbp --extra v2 --tag _deepg_s11
XGB_PARAMS='{"lr":0.05,"max_depth":10,"colsample_bytree":0.6,"reg_lambda":40,"gamma":1.0,"random_state":23}' python bench.py xgbp --extra v2 --tag _deepg_s23
CAT_PARAMS='{"grow_policy":"Lossguide","max_leaves":48,"depth":10,"min_data_in_leaf":20}' python bench.py catp --extra v2 --tag _lg
DL_SEED_OFFSET=3 python dl.py seqtr --extra v2 --seeds 3 --tag _v2s3b
#   then average: oof/test_xgbp_deepg3 = mean(xgbp_deepg, _s11, _s23); oof_xgbp_deepg3_full = oof_xgbp_deepg3,
#   test_xgbp_deepg3_full = test_xgbp_deepg_bag; oof/test_seqtr_v2s6 = mean(seqtr_v2s3, seqtr_v2s3b)
python ensemble.py xgbp_deepg3_full catp_lg cat_v2_full xgb_v2_bag et_v2 ftt_v2s3 seqtr_v2s6 seqtr_base3 tabm_base3 --bag 20 --out submission_t2_v9_bagged.csv
# earlier selection (v3, public 0.4041):
python ensemble.py xgb xgbfast_base et cat ftt_base3 seqtr_base3 --out submission_t2_v3.csv
```
`python explore.py` re-prints every data check behind the design (aggregates only).
`python bench.py prior prior_product logreg rf mlp` re-runs the rest of the benchmark.

## Method

**Time rule.** Every feature of a contact at time *t* uses events in `[t − w, t)`; BSS comes from month M-1 and earlier
(month M summarises days after the contact). Test customers' other typologies are hidden in the complaint files, so
no feature uses any customer's own past typology — only timestamps and flags of past contacts.

**Features (`features.py`, 166):**

| Group | Content |
|---|---|
| Contact | product, hour/minute, weekday, day of month/year, CRM-month lag, site mentioned, several lines |
| Customer contact history | counts of earlier contacts (1h…90d), time since previous contact (any / T2-type / other), contacts in the same second, days since first contact |
| BSS M-1/M-2/M-3 | offer, segment, status, channel, tenure, churn/suspension history, offer & site changes, usage/revenue/recharge, log-changes, within-product percentiles, data option/bonus/SOS shares |
| Incidents | incidents on home and mentioned site (1d…30d), ongoing at *t*, last severity/duration, same governorate, national service incidents, 4G/5G incidents |
| Site & network load | complaints from the same home site / area / whole network in the hours and days before (outage bursts), site inventory |

Amounts are masked, so only ratios, log-differences and ranks are used. Missing values stay NaN (trees) or are
median-imputed with missing flags (neural nets, after a quantile-normal transform).

**Validation.** 5-fold `StratifiedGroupKFold` grouped by customer (test customers never appear in train). Codes with
fewer than 15 examples (0.5 % of contacts) are pooled for training and never predicted.

**Models.** See the benchmark below. The two custom Transformers (`dl.py`): an FT-Transformer whose tokens are
blocks of 8 features, and a hybrid that adds one token per earlier contact of the customer.

**Blend and decision rule (`ensemble.py`).** Probabilities are averaged with weights that minimise OOF log-loss; then
each class probability is multiplied by a weight found by coordinate ascent to maximise weighted F1 (gain measured
honestly: fit on half the OOF, score on the other half). The CSV holds full typology labels copied from train, so
codes stored with a trailing space (`RES773 - …`) match whatever the scorer strips.

## Benchmark (5-fold CV, weighted F1)

| Model | raw | with decision weights |
|---|---|---|
| Always RET632 | 0.122 | – |
| Most frequent code per product | 0.147 | – |
| Logistic regression | 0.347 | 0.358 |
| MLP | 0.356 | 0.367 |
| Random forest | 0.359 | 0.380 |
| Extra trees | 0.359 | 0.376 |
| FT-Transformer (3 seeds) | 0.364 | 0.383 |
| Sequence Transformer (3 seeds) | 0.365 | 0.383 |
| CatBoost | 0.368 | 0.386 |
| XGBoost | **0.371** | **0.389** |
| Blend v1 (7 models, submitted: public LB 0.400) | 0.371 | 0.395 |
| Blend v3 (XGB x2, CatBoost, ExtraTrees, 2 Transformers x3 seeds; public LB 0.4041) | 0.371 | 0.396 |
| XGBoost, base + round-2 features | 0.374 | 0.389 |
| TabM (3 seeds) | 0.367 | 0.383 |
| **Blend v5 (all models with round-2 features + base Transformers/TabM)** | 0.373 | **0.397** |
| XGBoost tuned "deep" (depth 10, lambda 40, gamma 1, colsample 0.6; `xgbp_deepg`) | **0.377** | 0.393 |
| CatBoost leaf-wise (Lossguide, 48 leaves; `catp_lg`) | 0.373 | 0.386 |
| Blend v7 (deep XGBoost + v5 models, boosted models refit on 100% of train) | 0.374 | 0.397 |
| Blend v9 (deep XGBoost x3 seeds, leaf-wise CatBoost, seq-Transformer x6 seeds, …) | 0.376 | 0.398 |
| **Blend v10 (v9 with leaf-wise CatBoost x2 seeds; bagged decision weights)** | 0.375 | **0.399** |

More seeds no longer help: deep XGBoost x5 + CatBoost x4 seeds gives 0.3988 ± 0.0006 vs 0.3989 ± 0.0003 (v10).
Public leaderboard (30%): v9_bagged 0.4053 (best), v3 0.4041, v7–v10 between 0.4022 and 0.4047 — all within the
±0.008 sampling noise of a 3,572-contact public split.

Per-class decision weights: a single coordinate-ascent fit lands in different near-equal optima from one blend to the
next (the RET632/RET634/RET633 mix swings by ±3 points). Bagging the fit over 20 customer bootstraps (geometric mean)
measured on 4 honest half-splits: 0.3985 ± 0.0008 vs 0.3978 ± 0.0021 for a single fit — slightly better and 2.5x stabler.

Run-to-run noise: the same XGBoost config on the same folds moves by about ±0.002 raw wF1 (GPU histogram + subsampling),
so single-config differences below ~0.003 are not meaningful; log-loss is the steadier yardstick.
Hyper-parameter search (`xgb_search.py`, `xgb_search2.py`, 2 folds): strong L2 (lambda 40–80) with deep trees (8–10)
was the only clear win; shallow trees, low column sampling and depth 12 were worse.

LightGBM was dropped: with 64 classes it did not finish a fold in 50 min on the shared CPU.

## Tried and rejected (measured on the same folds)

| Idea | Result |
|---|---|
| Home-site daily 4G/5G radio KPIs (`kpi_features.py`) | 0.368 vs 0.371 — worse |
| Other customers' earlier typologies at site / area / network (`ctx_features.py`, out-of-fold) | 0.367 — worse |
| Stage-2 stacking on the customer's earlier contacts' predictions (`stack.py`) | no gain (0.368 vs 0.368) |
| Home-site hourly 4G/5G KPIs and root causes, 6 h / 24 h / 72 h before the contact (`features_hourly.py`, 22% coverage) | folds 0–1: 0.3684 / 0.3683 vs 0.3700 / 0.3704 — worse, stopped |
| Extra labelled contacts of customers outside train/test (`reclamations_*`) | 98% are "autre" codes; only 189 usable rows — not used |
| Label agreement with other customers' contacts just before (network / same site) | network: 23–28% vs 19% chance; same site < 1 h: 36% but only 2.4% of contacts — too little signal |
| `contact_id` number | a running number over all complaints, ordered by product then time: no information beyond timestamps |
| Per-product decision weights (`pp_segment.py`) | +0.0003 (noise) |
| Specialist RET632-vs-RET634 model | AUC 0.779 vs 0.782 already implied by the blend |
| Distinct codes for same-customer same-second T2 records | worse (accuracy on those rows 0.236 vs 0.264) |
| Feature pruning (drop weakest 25% by gain, `feat_prune.py`) | 0.3712 vs 0.3719 — no gain |
| CatBoost with home site / locality as categoricals (`cat_search.py site`) | 0.3636 vs 0.3656 — worse |
| Logistic-regression stacking on all models' log-probabilities (`stack_meta.py`) | log-loss 1.995 vs 1.851 for the linear blend — worse |
| Sequence Transformer with stronger regularisation (dropout 0.3, weight decay 0.01) | fold 0: 0.353 vs ~0.360 — worse, stopped |
| Daily radio KPIs re-tested with the tuned deep XGBoost | log-loss 1.888 vs 1.876 without — confirmed worse |
| Dedicated mobile-only model (`mobile_only.py`) | mobile wF1 0.258 vs 0.272 for the global model — worse |
| Using the customer's LATER contacts (diagnostic only, breaks the fair-play rule, never submitted) | fold 0: +0.006 |

## Files

| Path | Role |
|---|---|
| `src/explore.py` | data checks (aggregates only); output in `outputs/explore_output.txt` |
| `src/features.py` | base features |
| `src/common.py` | folds, metric, decision-weight optimiser |
| `src/bench.py` | baselines, linear, forests, boosting, MLP |
| `src/dl.py` | FT-Transformer and sequence Transformer |
| `src/ensemble.py` | blend, decision weights, submission writer |
| `src/features2.py` | round-2 features (fine-grained bursts, contact-history detail, BSS recency): +0.0025 wF1 |
| `src/next_contact.py`, `src/next_contact_rescore.py` | per-customer forecast of the next contact reason for the T4 app (top 3 + the reason that stands out vs the product average) |
| `src/kpi_features.py`, `src/ctx_features.py`, `src/stack.py` | rejected experiments |
| `outputs/bench_results.csv` | every benchmark row |
| `outputs/xgb_feature_importance.csv` | XGBoost gain importance |
| `submissions/` | submission files |
