# T3 · Segmentation: a 0–100 experience (QoE) score

Final submission: **`t3_v30c_repro_trend05_voice15.csv`** (version v30c). Public leaderboard Pearson **0.6243**
(correlation with November churn). It is presented to the jury with its formula.

The file itself is not in this repository (it holds customer tokens). It is on the team's EC2 workspace at
`/home/ubuntu/t3_qoe/submissions/t3_v30c_repro_trend05_voice15.csv`. Full report and jury answers:
[`HANDOVER_TASK3.md`](HANDOVER_TASK3.md) and [`notes/report_v30c.md`](notes/report_v30c.md).

## The formula (no model, hand-set weights)

```
L     = S(line state)  +  1.5 × voice QoE  −  0.5 × churn history  +  0.5 × usage trend  −  1 × never called
score = 100 / (1 + e^(−L))          0 = bad, 100 = good; reads as a probability of staying
```

| Block | Source and period | Definition | Weight |
|---|---|---|---|
| S: line state | BSS status (+ mobile "used in 30 days" flag), Aug–Oct | log-odds of staying observed for the status path on Jul→Aug, Aug→Sep, Sep→Oct matched pairs; fixed lookup table (26 mobile / 14 Maxbox rows); states with fewer than 30 pairs fall back to the current status | lookup |
| Voice QoE | SmartCare voice, 26/11–09/12 (12–25/11 fallback) | v23 voice score (0.8 received-call share + 0.2 outgoing network failures, confidence calls/(calls+30), power 2) as a z-score; 0 if no calls | +1.5 |
| Churn history | BSS, May–Sep | number of earlier churn flags, z-score | −0.5 |
| Usage trend | BSS, Oct vs Jul–Sep | log ratio of incoming voice minutes (mobile) / data volume (Maxbox), z-score | +0.5 |
| Never called | SmartCare, 26/11–09/12 | calls made, none received | −1 |

## Files and reproduction

The scripts keep the absolute workspace paths they were run with (`/home/ubuntu/t3_qoe`, BSS and complaints read from
`/home/ubuntu/t1_churn/data`, see `src/09_bss_feats_teammate.py`), so they run on the team's EC2 workspace.
Python 3.12 with `requirements.txt` at the repository root; data under `data/` on the workspace, never in this repository.

| Step | Command (from the T3 folder, `PYTHONPATH=src`) | Output |
|---|---|---|
| 1 | `python src/10_userplane.py mobile`, `sh src/run_up.sh` (Maxbox, one day file at a time), `python src/13_network.py` | session counts per customer, day and cell; cell-day KPIs; outage minutes per site-day |
| 2 | `python src/12_labels.py`, `python src/11_voice.py`, `python src/20_features.py`, `python src/42_voice_daily.py` | `data/labels.parquet`, `voice.parquet`, `features.parquet`, `voice_daily.parquet` |
| 3 | `python src/23_voice_rates.py` | `data/voice_rates.parquet` (input of the voice formula) |
| 4 | `python src/56_qoe.py export`, then `cp out/handover_v23/t3_scores_customer.parquet data/t3_v23_voice_customer.parquet` | v23 voice tables, the voice input of v30c |
| 5 | `python src/64_v30.py` | `submissions/t3_v30{a,b,c}_*.csv`, byte-identical on every run |
| 6 | `python src/66_export_v30c.py` | `out/handover/*`: the tables the web app reads (customer, site, governorate) |
| check | `python src/65_verify_v30c.py` | rebuild and share of each block |

`common.py` (DuckDB connection, paths), `evalkit.py` (the two leaderboard measures) and `30_formula.py` (loaded by
`56_qoe.py`) are helpers. `09_bss_feats_teammate.py` is the BSS feature code from the teammate's folder, copied in so
the chain rebuilds from this code alone.

## Not used, on purpose

November contacts (they include cancellation requests made in the churn month), reversed December Maxbox KPIs, site or
offer churn rates, recharges, any fitted model.
