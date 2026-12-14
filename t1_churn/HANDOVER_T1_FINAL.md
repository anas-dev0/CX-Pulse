# T1 churn: final model handover and report

> Written 14 Dec 2026. Aggregate numbers only: no customer rows, no data. The data stays on the team's EC2 workspace (`ssh odc-hackathon`, `~/t1_churn/`).
> This file supersedes `HANDOVER_T1.md` for the model choice. That older file is still the reference for the T4 web app (drivers, aggregates, action lists).

## 1. What to submit

**`~/t1_churn/out/sub_06_ens.csv`** (copy: `out/FINAL_sub_06.csv`). 47,750 rows, every test `msisdn` once, no NaN, `score` in [0.003, 1.0] for the 31,723 customers in the October risk set and `-1` for the other 16,027.

| Metric | Value |
|---|---|
| Out-of-fold AP (all 111,307 train customers) | **0.5278** |
| Mobile / Maxbox AP (within product) | 0.6842 / 0.1684 |
| Lift in the top 1 % | 30.2× |
| Public leaderboard (30 % of test) | **0.5607** |
| Random ranking | about 0.026 |

**Hub action: select this submission on the Submissions page.** The final ranking uses the private score of the submission you *select*, otherwise your best *public* one, and that default could pick something we have not validated (5 submissions per task per day).

Expected private score: 0.53 to 0.56. The public score has noise of about ±0.02, so a few thousandths on the leaderboard mean nothing.

## 2. Why this file (and not a later or more tuned one)

- **Equal weights, nothing fitted on the OOF**: sub_02 to sub_06 are within 0.001 OOF of each other (0.5275 to 0.5278, rank correlation 0.995, 96.5 % overlap in the top 1 %). With no measurable difference, the file with the least selection risk wins.
- **Diverse members**: three tree learners and two Transformer runs (rank correlation Transformer vs trees about 0.82; trees vs trees 0.95 to 0.97). The Transformer is the only member that ever added to the blend (about +0.004).
- **Clean inputs**: only records up to 30 September for test customers. No SmartCare (Nov to Dec), no October-dated information of any kind.
- **No leak**: see §5 (the early fold numbers that looked too good came from a different fold partition, verified).

## 3. The model

### Framing
The label is a **state transition**, so this is a discrete-time hazard model:
- Mobile churn in month m means `flag_30` goes 1 → 0. Maxbox churn means `contract_status` goes `a` → `s`/`d`.
- **October risk set**: Mobile with `flag_30(Sep) = 1`, Maxbox with status `a` in September. It holds about 99.9 % of October churners on 66 % of customers. Everyone else is scored `-1`.
- **Training rows**: (customer, as-of month M) for M = Feb to Aug, **all customers including test** (their own history up to September is legal), label = churn at M+1, restricted to the risk set at M (about 780k rows, 37k events). Plus the train customers' October rows (as-of September, label = churn in October), weight 3, only the in-fold ones during validation.
- **Features** (`t1/10_features.py`, about 340 after dropping the radio-KPI block): status and flag lags, streaks and change counts; about 26 usage and revenue series with lags, 3-month means, ratios, slopes, percentiles; ratios (SOS, recharge, incoming share); churn history; shrunk group hazards by site, governorate, point of sale, offer and point-of-sale type (labels up to M only); complaint counts and typology families; incident counts at the home site; tenure and categoricals. All computed as of M, never using later rows.

### Members of sub_06 (equal weight 1/4 each, ranks averaged)

| Member | Script and command (run from `~/t1_churn`) | OOF AP | Mobile | Maxbox |
|---|---|---|---|---|
| `lgb_v1` LightGBM | `python t1/20_lgb.py lgb_v1` (original run used the feature store before the KPI block was added; today use `EXCL=kpi`) | 0.522 | 0.678 | 0.164 |
| `xgb_v1` XGBoost GPU, depth 7, eta 0.03 | `python t1/21_xgb_cat.py xgb xgb_v1` | 0.5235 | 0.680 | 0.161 |
| `cat_v4` CatBoost GPU, depth 7 | `EXCL=kpi python t1/21_xgb_cat.py cat cat_v4` | 0.518 | 0.673 | 0.162 |
| `ax_v1` + `ax_v2` (one member) custom axial Transformer, 6 epochs | `python t1/23_axial_tf.py ax_v1 1 ep=6 drop=0.2 wd=0.05 bs=512 lr=1.5e-3`; `ax_v2` adds `kd=0.5` and the GBDT teacher (`t1/24_teacher.py`) | 0.514 / 0.515 | 0.671 | 0.158 / 0.161 |

Commands for `ax_v1` and the original `xgb_v1` run are reconstructed from the parameters printed in their logs (`out/ax_v1.log`, `out/ax_v2.log`) and the lane scripts (`run_laneB2.sh`, `run_laneB3.sh`), not read from a saved launch line. The saved predictions (`out/test_*.parquet`) are the source of truth, so rebuild the final file from them (below) and do not retrain.

The Transformer reads each customer as 9 monthly steps. Each step is a set of tokens (CLS, one per raw BSS scalar, one per categorical, one for the engineered vector). Layers alternate attention across features within a month and causal attention across months. It has product-specific hazard heads, auxiliary next-month targets and EMA weights.

### Rebuild the final file

```bash
cd ~/t1_churn && .venv/bin/python t1/64_rebuild_sub06.py out/sub_06_rebuilt.csv
```
Verified: rank correlation 0.999997 with `sub_06_ens.csv`, identical risk set. It needs `out/test_<member>.parquet` for the four members above.

## 4. Validation scheme

- 5 stratified folds over the train customers' October labels, **deterministic by `msisdn`** (`common.folds`), shared by every model. Each fit sees all snapshot rows plus the in-fold October rows and predicts the held-out October.
- OOF AP is computed on all 111,307 train customers, non-risk customers at the bottom (`common.full_eval`).
- Compare models with a **paired bootstrap** over customers (`t1/55_blend_add.py`, `t1/61_pair.py`). Fold-level numbers swing by ±0.02 to ±0.04 between runs, and differences under about 0.003 in pooled OOF are noise.
- Caveat: `lgb_v1` and `xgb_v1` were run before folds were made deterministic, so their logged per-fold scores are not comparable with later runs (their fold-1 score of 0.543 was a different partition). On the current folds they read 0.5056 on fold 1 like every other model (`t1/57_fold_check.py`).

## 5. What was tried and rejected (all on the same folds)

| Idea | Result | Evidence |
|---|---|---|
| Other merge methods (probability, logit, per-product stacker) | 0.527 to 0.528, same as rank average | `51_merge_study.py` |
| Adding any other GBDT variant (seeds, depth 9, shallow, extra trees, October weight 1.5, recency weights) | blend change −0.0002 to −0.0009, all together −0.0022 | `55_blend_add.py` |
| Mobile-only LightGBM | Mobile AP 0.6736 vs 0.6775 | `PROD=Mobile` |
| Maxbox-only models | Maxbox AP 0.162 to 0.165 vs 0.164 | `48_maxbox*.py`, `49_maxbox_blend.py` |
| T2 typology labels for Maxbox complaints | OOF 0.5198 vs 0.522. **Near no-op**: the complaint files already carry typology on 56 % (Maxbox) and 78 % (Mobile) of contacts, the T2 file typed only about 2 % more | `10_features.py` |
| Home-site 4G/5G radio KPIs | XGB 0.5185 vs 0.5235 (small penalty, so models are trained with `EXCL=kpi`) | |
| Peer-relative features, activation cohorts, hourly KPIs, incident recency, complaint codes, inventory, point-of-sale dynamics, mobility | all within ±0.002 | `40_` to `42_`, `41_signal_hunt.py` |
| Interaction hazards (offer, point of sale, group, governorate × tenure band) | +0.0004 ± 0.0016, wins 59 % of resamples: no effect | `59_interactions.py`, `lgb_ki` vs `lgb_k0` |
| Kumo tabular foundation model | OOF 0.509, ensemble weight 0 | `50_kumo.py` |
| Distilled Transformer seeds | 0.98 correlated with each other, dropped | |

**Finished (paired against `lgb_k0`, same folds; bar = +0.003 and a win rate near 100 %): all three blocks are neutral, none goes into the model.** Interaction hazards (`INT=1`): AP 0.5204 vs 0.5198, diff +0.0004, wins 59 %. 2G/3G home-site KPIs (`K23=1`, `60_site_kpi23.py`): 0.5195, diff -0.0007, wins 30 %. Incident detail plus site inventory (`J=1`, `63_incident_inventory.py`): 0.5206, diff +0.0005, wins 65 %. Mobile and Maxbox move in opposite directions by about 0.002-0.004, which is the fold noise. sub_06 stays final.

## 6. Why the ceiling is about 0.53 on clean data

- **Residual test** (`58_resid_signal.py`): boosting a small tree model with all 384 features on top of the blend's calibrated logit gives ΔAP −0.0002 and worse logloss in 5 of 5 folds. The features are exhausted.
- **Calibration check**: if the blend's isotonic-calibrated probabilities were the truth, the expected AP would be 0.5317 ± 0.0076 against 0.5285 realized (risk-set AP). The ranking is as sharp as its own probabilities.
- **Where the headroom is**: the Mobile top decile has a 57 % churn rate and holds 66 % of Mobile churners; only 3 % of Mobile churners sit in the bottom half. If the order inside that top decile were perfect, Mobile AP would be 0.78 against 0.68. Telling those apart needs information the data lacks: the day inside the month a line went quiet, and Maxbox payment status (revenues are empty).
- **Maxbox**: 92.5 % of Maxbox churners are *active* boxes (churn rate 1.8 %), silent suspensions, probably non-payment. The model ranks them 7× above base rate (top 25 % catches 66 %). Boxes with `flag_30 = 0` (unused) churn at 25 % and are only 7.5 % of churners.

## 7. Data audit (14 Dec)

- **Used**: BSS history, complaints, incidents, home-site daily 4G/5G KPIs, hourly KPIs (Aug and Sep), inventory (tested).
- **Dead column**: `contrat_change` is 0 on every row but one.
- **Never usable for T1 test customers**: SmartCare voice and data (12 Nov onward), any record after 30 September.
- **Known limit of the data**: the BSS lists only customers present in April 2026, so February and March snapshots are survivor-filtered.
- **Clean-data gap to the leaderboard top (about 0.66)**: almost surely the SmartCare user-plane data, which still contains T1 test customers (a crude use lifted Maxbox AP from 0.17 to 0.26 in our audit). It is forbidden by the fair-play rule ("test customers: information up to 30 September"). **Report it to the organisers; do not use it unless they say so in writing.**
- **`Data/lot_hackathon/`**: a second, larger copy of the data (bigger complaints, BSS and voice files). The workspace role can list it but not read it (403). The team was told by the organisers that it can be used, but access has not been granted, and nothing from it was read or downloaded. Even if it opens up, the T1 rule stays: nothing dated after 30 September for test customers, and note it may contain the hidden T2 typology answers, so keep it out of T2 unless the organisers allow that too.

## 8. Rules that still bind

- NDA: no data copied off the workspace, no public AI service, tokens only (`MSI_…`, `PDV_…`), all data deleted at the end.
- Fair play: test-customer features use information up to 30 September only.
- Shared box: the T2 teammate's files and jobs (`~/hackathon_guide`, `bench.py`, `dl.py`, `stack.py`) are off limits. CatBoost GPU needs `gpu_ram_part=0.3`. Never `pkill -f` with a pattern that appears in the ssh command itself; kill by PID. If SSH reports an expired token, run `aws sso login --profile odc-hackathon` on the laptop.

## 9. File map (EC2 `~/t1_churn/`, local mirror `/home/skan/Github/OrangeAIHack/t1/`)

| Path | What |
|---|---|
| `out/sub_06_ens.csv`, `out/FINAL_sub_06.csv` | the final submission |
| `out/oof_<model>.parquet`, `out/test_<model>.parquet` | out-of-fold and test predictions per model |
| `out/*.log`, `out/queue.log` | training logs and timeline |
| `data/feat.parquet` (baseline feature store), `data/feat_v1_backup.parquet` (identical copy) | features; `feat_x`, `feat_c`, `feat_i`, `feat_k23`, `feat_j` are optional extra blocks (switches `EXTRA`, `COH`, `INT`, `K23`, `J` in `common.load`) |
| `t1/common.py` | loader, folds, metrics, environment switches (`EXCL=kpi`, `PROD=`, …) |
| `t1/10_features.py` | feature store build |
| `t1/20_lgb.py`, `21_xgb_cat.py`, `23_axial_tf.py`, `24_teacher.py` | the models |
| `t1/30_ensemble.py`, `64_rebuild_sub06.py` | blending, exact rebuild of the final file |
| `t1/55_blend_add.py`, `61_pair.py`, `57_fold_check.py`, `58_resid_signal.py` | validation and ceiling tools |

Never copy `data/` off the box.
