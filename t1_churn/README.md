# T1 · Customer churn in October 2026

Final submission: **`sub_06_ens.csv`**. Public leaderboard **0.5607** average precision (random ranking ≈ 0.026);
out-of-fold AP on all 111,307 train customers **0.5278** (Mobile 0.684, Maxbox 0.168), lift ×30 in the top 1 %.

The file itself is not in this repository (it holds customer tokens). It is on the team's EC2 workspace at
`/home/ubuntu/t1_churn/out/sub_06_ens.csv`, and the commands below rebuild it. Full report:
[`HANDOVER_T1_FINAL.md`](HANDOVER_T1_FINAL.md); the earlier handover that the web app reads for drivers and action
lists: [`HANDOVER_T1_app_reference.md`](HANDOVER_T1_app_reference.md).

## Method in one paragraph

Churn is a monthly state transition (a mobile line goes inactive, a Maxbox is suspended), so the model is a
**discrete-time hazard model**: one row per customer and as-of month (Feb–Aug, all customers, plus the train customers'
October rows), label = churn the next month, restricted to the risk set (lines active in September; others are scored −1).
About 340 features are computed strictly as of each month: status and flag lags, streaks, usage and revenue series with
lags, means, slopes and ratios, churn history, shrunk group hazards (site, governorate, point of sale, offer), complaint
counts and typology families, incidents at the home site. The final file is the **equal-weight rank average of four
members**: LightGBM, GPU XGBoost, GPU CatBoost and a custom **axial Transformer** (attention across a month's feature
tokens, causal attention across 9 months, product-specific hazard heads; two runs averaged, one of them distilled from a
GBDT teacher). Nothing is fitted on the out-of-fold predictions; sub_02 to sub_06 were within 0.001 OOF of each other and
this one carries the least selection risk.

| Member | Command (from `t1_churn/`) | OOF AP |
|---|---|---|
| `lgb_v1` LightGBM | `EXCL=kpi python src/20_lgb.py lgb_v1` | 0.522 |
| `xgb_v1` XGBoost GPU, depth 7, eta 0.03 | `python src/21_xgb_cat.py xgb xgb_v1` | 0.5235 |
| `cat_v4` CatBoost GPU, depth 7 | `EXCL=kpi python src/21_xgb_cat.py cat cat_v4` | 0.518 |
| `ax_v1` + `ax_v2` axial Transformer (one member) | see below | 0.514 / 0.515 |

## Files

| File | Role |
|---|---|
| `src/00_prepare_data.sh` | downloads the competition files and the team lot from S3 into `data/`, converts to Parquet |
| `src/11_site_kpi.py` | monthly home-site 4G/5G KPI table (joined by the features; the final models drop it with `EXCL=kpi` where noted) |
| `src/10_features.py` | the feature store `data/feat.parquet` |
| `src/common.py` | loader, deterministic folds by `msisdn`, metrics, environment switches |
| `src/20_lgb.py`, `src/21_xgb_cat.py` | gradient-boosting members |
| `src/24_teacher.py`, `src/23_axial_tf.py` | GBDT teacher and the axial Transformer |
| `src/30_ensemble.py` | rank-average ensembles |
| `src/64_rebuild_sub06.py` | exact rebuild of the final file from the members' saved test predictions |

## Reproduce `sub_06_ens.csv`

Python 3.12 with `requirements.txt` at the repository root and a CUDA GPU. Run everything from `t1_churn/` (the scripts
use the relative folders `data/` and `out/`); scripts are in `src/` here (they were in `t1/` on the workspace).

```bash
bash src/00_prepare_data.sh
python src/11_site_kpi.py
python src/10_features.py
EXCL=kpi python src/20_lgb.py lgb_v1
python src/21_xgb_cat.py xgb xgb_v1
EXCL=kpi python src/21_xgb_cat.py cat cat_v4
EXCL=kpi python src/24_teacher.py                                   # writes out/teacher_*.parquet
python src/23_axial_tf.py ax_v1 1 ep=6 drop=0.2 wd=0.05 bs=512 lr=1.5e-3
python src/23_axial_tf.py ax_v2 1 ep=6 drop=0.2 wd=0.05 bs=512 lr=1.5e-3 kd=0.5
python src/64_rebuild_sub06.py out/sub_06_rebuilt.csv
```

On the workspace, `64_rebuild_sub06.py` run on the saved member predictions gives a rank correlation of 0.999997 with the
submitted file and the identical risk set. Retraining from scratch on a GPU is not bit-for-bit deterministic, and the
`ax_v1` / `xgb_v1` commands were reconstructed from their logged parameters (see the final handover, section 3).

## Fair play

Test customers' records stop on 30 September; only information up to then is used for them. No SmartCare data
(November–December) and no October information of any kind enters the features.
