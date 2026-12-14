# T2 · Typology of a contact

Final submission: **`submission_t2_v9_bagged.csv`**. Public leaderboard **0.4053** weighted F1 (always answering RET632: 0.1229).
Validation (5-fold, customer-grouped, decision weights fitted on one half of the customers and scored on the other): about 0.398.

The file itself is not in this repository (it holds customer tokens). It is on the team's EC2 workspace at
`/home/ubuntu/t2_typology/submissions/submission_t2_v9_bagged.csv`, and the commands below rebuild it.

## Method in one paragraph

198 features per contact, all dated before the contact (calendar; the customer's own contact history from timestamps only;
BSS profile and usage for the 1–3 months before; incidents and inventory of the home site; complaint bursts network-wide,
per product and at the home site). Nine models are trained with 5 customer-grouped folds: a tuned deep XGBoost
(depth 10, λ 40, γ 1; 3 seeds), a leaf-wise CatBoost, a standard XGBoost and CatBoost, Extra Trees, two custom
Transformers (FT-Transformer and a sequence Transformer that adds one token per earlier contact; 3–6 seeds) and TabM.
Their probabilities are averaged with weights that minimise out-of-fold log-loss. Per-class multiplicative weights then
maximise weighted F1; they are fitted on 20 customer bootstraps and combined by geometric mean, which makes the decision
rule stable (0.3985 ± 0.0008 vs 0.3978 ± 0.0021 for a single fit on held-out halves). The boosted models' test predictions
come from refits on 100 % of train. Full method, benchmark and rejected ideas: [`METHOD_NOTES.md`](METHOD_NOTES.md)
(it also mentions experiment scripts that are not kept here).

| Member of the blend | Weight |
|---|---|
| Deep XGBoost, 3 seeds (test: 5-seed refit on all train) `xgbp_deepg3_full` | 0.255 |
| Sequence Transformer, 6 seeds `seqtr_v2s6` | 0.234 |
| Leaf-wise CatBoost `catp_lg` | 0.198 |
| XGBoost depth 6 (5-seed refit) `xgb_v2_bag` | 0.096 |
| Extra Trees `et_v2` | 0.073 |
| FT-Transformer, 3 seeds `ftt_v2s3` | 0.059 |
| Sequence Transformer on base features, 3 seeds `seqtr_base3` | 0.059 |
| CatBoost depth 7 (refit) `cat_v2_full` | 0.019 |
| TabM, 3 seeds `tabm_base3` | 0.007 |

## Files

| File | Role |
|---|---|
| `src/common.py` | loading, customer-grouped folds, weighted F1, per-class decision weights |
| `src/features.py`, `src/features2.py` | base (166) and round-2 (32) features → `data/feat_base.parquet`, `data/feat_v2.parquet` |
| `src/bench.py` | tree models (`xgb`, `cat`, `et`, configurable `xgbp` / `catp`), 5-fold OOF + test probabilities |
| `src/dl.py` | FT-Transformer, sequence Transformer, TabM (GPU) |
| `src/refit_full.py` | refits on 100 % of train (rounds from fold-0 early stopping × 1.15), seed bags |
| `src/average_members.py` | averages the seed runs into the blend members |
| `src/ensemble.py` | blend weights, bagged decision weights, writes and checks the submission |
| `src/blend_eval.py` | compares blends (log-loss, honest post-processed score) |
| `src/explore.py` | the data checks behind the design (aggregates only) |
| `src/next_contact.py`, `src/next_contact_rescore.py` | per-customer next-contact reason forecast used by the web app (T4) |

## Reproduce `submission_t2_v9_bagged.csv`

Environment: Python 3.12 with `requirements.txt` at the repository root, a CUDA GPU (XGBoost, CatBoost and the
Transformers run on it). Data, downloaded on the workspace only (never into this repository):

```bash
cd t2_typology && mkdir -p data && cd data
aws s3 cp --recursive s3://odc-hackathon-tn-2026-assets/Data/competition/t2_typology/ t2/
for d in reclamations bss incidents inventaire; do
  aws s3 cp --recursive s3://odc-hackathon-tn-2026-assets/Data/lot_teams/$d/ $d/; done
```

Then, from `t2_typology/src` (outputs go to `t2_typology/outputs/`, the file to `t2_typology/submissions/`):

```bash
python features.py && python features2.py
# tree models, 5-fold
python bench.py xgb cat et --extra v2 --tag _v2                                   # xgb_v2, cat_v2, et_v2
for s in 7 11 23; do t=$([ $s = 7 ] && echo _deepg || echo _deepg_s$s)
  XGB_PARAMS="{\"lr\":0.05,\"max_depth\":10,\"colsample_bytree\":0.6,\"reg_lambda\":40,\"gamma\":1.0,\"random_state\":$s}" \
  python bench.py xgbp --extra v2 --tag $t; done                                  # xgbp_deepg, _s11, _s23
CAT_PARAMS='{"grow_policy":"Lossguide","max_leaves":48,"depth":10,"min_data_in_leaf":20}' \
  python bench.py catp --extra v2 --tag _lg                                       # catp_lg
# neural models (GPU)
python dl.py ftt seqtr --extra v2 --seeds 3 --tag _v2s3                           # ftt_v2s3, seqtr_v2s3
DL_SEED_OFFSET=3 python dl.py seqtr --extra v2 --seeds 3 --tag _v2s3b             # seqtr_v2s3b
python dl.py seqtr tabm --extra "" --seeds 3 --tag _base3                         # seqtr_base3, tabm_base3
# refits on all of train, averaged members, final file
python refit_full.py cat_v2 xgb_v2_bag xgbp_deepg_bag
python average_members.py
python ensemble.py xgbp_deepg3_full catp_lg cat_v2_full xgb_v2_bag et_v2 ftt_v2s3 seqtr_v2s6 seqtr_base3 tabm_base3 \
  --bag 20 --out submission_t2_v9_bagged.csv
```

GPU training is not bit-for-bit deterministic: a rebuild agrees with the submitted file on the large majority of contacts
and scores within noise of it.

## Fair play

Every feature uses only information dated before the contact. Test customers' typologies are hidden in the team's copy
of the data and were never used. The organisers' unredacted folder `Data/lot_hackathon/` was never read.
