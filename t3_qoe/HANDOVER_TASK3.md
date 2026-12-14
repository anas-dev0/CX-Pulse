# HANDOVER · Task 3 (QoE score) → Task 4 (web app)

**Team:** khaliha ala allah · **Frozen:** 14/12/2026 · **Version frozen:** v30c (public Pearson 0.6243)
**Status:** frozen snapshot. Do not edit: the T3 owner updates it when a better version is confirmed.
Git tags: this version `handover-t3-v30c`; earlier `handover-t3-v23`, `handover-t3-v21b`, `handover-t3-v07p4`.
Full review of this version (strengths, drawbacks, jury answers): `notes/report_v30c.md`.

> ### What T4 must change (since the v23 handover)
> 1. **Every customer now has a real score.** `evaluated` = active line (72,060). Inactive lines (37,403: mobile
>    unused for 30 days, Maxbox suspended or deactivated) are `evaluated = False`, `eval_status = "inactive_line"`:
>    show them as **"n.é. – ligne inactive"**, with or without the number (they score ~98: no degradation observed).
> 2. **`qoe_score_linear` is now a percentile** among evaluated customers (0–100, 50 = median, NaN if not evaluated).
>    Worst quarter = `qoe_score_linear <= 25`: set `POOR_QOE = 25` in `backend/store.py` (was 39.73).
> 3. **`main_driver`** now names the block that drags the customer down most: `line_state`, `voice`, `usage_trend`,
>    `history`, `never_called`, or `none`. The voice sub-scores (`sub_received`, `sub_netfail`) are unchanged.
> 4. **Formula text** in `config/results.yaml` (`formula_note`) is outdated: use the line in section 2.
> 5. Maxbox customers are now scored too (by line state, history and data-usage trend).

**Scope (per the cahier des charges):** the score combines network QoE (SmartCare voice) with service continuity
(line state) and usage behaviour (BSS, before November). Per the cahier, history and usage trend belong to the
behavioural score; they are kept in the T3 score because they rank churn far better, and this is said openly to the jury.

---

## 1. Result

| Version | Public Pearson | What changed |
|---|---:|---|
| **v30c (frozen here)** | **0.6243** | voice weight 1.5, trend 0.5, reproducible build |
| v30a | 0.6189 | v29a made reproducible (sorted pairs, rare states pooled) |
| v29a | 0.6184 | + never called −1 |
| v27c | 0.6144 | hand-set weights instead of the teammate's regression |
| v26c | 0.6053 | teammate's version without November contacts and reversed Maxbox term |
| t3i_v01 (teammate, not used) | 0.6341 | contains label-month contacts (leakage), a fitted regression and a reversed term |
| v23 (previous handover) | 0.2080 | SmartCare voice only |

## 2. The formula

```
L     = S(line state)  +  1.5 × voice QoE  −  0.5 × churn history  +  0.5 × usage trend  −  1 × never called
score = 100 / (1 + e^(−L))                       (0 = bad, 100 = good; reads as a probability of staying)
```
One-line note for the app: *"Line state (stay rate, Jul–Oct) + 1.5 × SmartCare voice QoE − 0.5 × past churns +
0.5 × usage trend (Oct vs Jul–Sep) − 1 if never called; logistic link. No model, hand-set weights."*

| Block | Source and period | Definition | Weight |
|---|---|---|---|
| S: line state | BSS status (+ mobile "used in 30 days" flag), Aug–Oct | log-odds of staying observed for the status path on Jul→Aug, Aug→Sep, Sep→Oct matched pairs; fixed table (26 mobile / 14 Maxbox rows); states with < 30 pairs fall back to the current status | lookup |
| Voice QoE | SmartCare voice, 26/11–09/12 (12–25/11 fallback) | v23 score (0.8 received share + 0.2 outgoing network failures, confidence calls/(calls+30), power 2) as a z-score; 0 if no calls | +1.5 |
| Churn history | BSS, May–Sep | number of earlier churn flags, z-score | −0.5 |
| Usage trend | BSS, Oct vs Jul–Sep | log ratio of incoming voice minutes (mobile) / data volume (Maxbox), z-score | +0.5 |
| Never called | SmartCare, 26/11–09/12 | calls made, none received (971 lines) | −1 |

Not used: November contacts (they include cancellation requests made in the churn month), reversed December Maxbox
KPIs, site / offer churn rates, recharges, any fitted model.

## 3. Ready-to-use tables (on the workspace, do not download)

Folder `/home/ubuntu/t3_qoe/out/handover/` (built by `src/66_export_v30c.py`, which asserts `qoe_score` equals the submitted file).

**`t3_scores_customer.parquet`**: 109,465 rows, one per customer

| Column | Meaning |
|---|---|
| `msisdn`, `product` | customer token, `mobile` / `maxbox` |
| `qoe_score` | submitted score 0–100 (= `t3_v30c_repro_trend05_voice15.csv`) |
| `qoe_score_linear` | percentile among evaluated customers (≤ 25 = worst quarter); NaN if not evaluated |
| `evaluated`, `eval_status` | True for active lines (72,060); `inactive_line` (37,403), `no_bss_record` (2) |
| `voice_evaluated`, `calls`, `confidence`, `window` | SmartCare voice coverage (22,508 mobile customers) |
| `sub_received`, `sub_netfail`, `rate_received`, `rate_netfail` | voice sub-scores (0–100) and raw rates, as in v23 |
| `never_called` | calls made, none received |
| `line_state`, `churn_prev5`, `usage_trend_log` | raw inputs of the BSS blocks |
| `blk_state`, `blk_voice`, `blk_history`, `blk_trend`, `blk_never`, `logit` | each block's contribution; `logit` = their sum |
| `main_driver` | block furthest below the average of active customers of the same product (`none` if none is below) |
| `home_site`, `governorate` | from BSS (October), for the map |

Evaluated customers: mobile median 54.4 (quartiles 27.1 / 74.6), Maxbox median 54.6 (quartiles 54.0 / 55.1: Maxbox
is bunched, it has no network QoE term). `main_driver` among evaluated mobile: voice 9,905, usage_trend 4,243,
line_state 2,021, history 1,231, never_called 240, none 3,507.

**`t3_scores_site.parquet`** (2,550 sites) and **`t3_scores_gov.parquet`** (24 governorates): `customers`,
`customers_evaluated`, `share_inactive`, `mean_qoe_score`, `mean_qoe_score_linear`, `share_worst_quarter`,
`mean_sub_received`, `mean_sub_netfail`, `mean_blk_voice`, `mean_blk_state` (means over evaluated customers).

```python
import pandas as pd
cust = pd.read_parquet("/home/ubuntu/t3_qoe/out/handover/t3_scores_customer.parquet")
```

## 4. Reproduce from scratch

Python `~/.venvs/odc-hackathon/bin/python`, from `~/t3_qoe`. BSS and complaints come from `/home/ubuntu/t1_churn/data`.

| Step | Script | Output |
|---|---|---|
| 1 | `src/12_labels.py`, `src/11_voice.py`, `src/20_features.py`, `src/42_voice_daily.py` (PYTHONPATH=src) | `data/*.parquet` |
| 2 | `PYTHONPATH=src python src/56_qoe.py export`, then `cp out/handover_v23/t3_scores_customer.parquet data/t3_v23_voice_customer.parquet` | v23 voice tables (input of v30c) |
| 3 | `python src/64_v30.py` | `submissions/t3_v30{a,b,c}_*.csv` (byte-identical on every run) |
| 4 | `python src/66_export_v30c.py` | `out/handover/*` |
| check | `python src/65_verify_v30c.py` (from `~/t3_qoe_v2`) | rebuild + block shares |

`src/09_bss_feats_teammate.py` is the teammate's BSS feature code, copied in so this repo rebuilds on its own.

## 5. Tested and NOT used
* November contacts (cancellation requests in the churn month: leakage), reversed Maxbox off-main-cell (+0.002, noise).
* Teammate's ridge regression weights: hand-set round weights score higher (0.6144 vs 0.6053).
* Two plain rules instead of the state table (0.556); dormant lines neutral (0.351); recharge trend (−0.07).
* Radio KPIs, incidents, data-session quality, December Maxbox KPIs (reversed).

## 6. Data rules reminder
Data and these tables stay on the workspace. Show tokens only, never try to re-identify anyone.
