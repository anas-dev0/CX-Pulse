# T4 app: switch to the T3 v30c handover (14/12/2026)

The T3 final changed from v23 (voice only, public 0.208) to **v30c** (public 0.6243). For details, see
`/home/ubuntu/t3_qoe/HANDOVER_TASK3.md` (git tag `handover-t3-v30c`). Every file changed here has a backup in
`/home/ubuntu/t4_app_backups/2026-12-14_pre_t3v30c/`.

## Changed in this folder

| File | Change |
|---|---|
| `backend/store.py` | `POOR_QOE`: 39.73 → **25**, because `qoe_score_linear` is now a percentile among evaluated customers. Loads the new T3 columns (`eval_status`, `voice_evaluated`, `sub_received`, `sub_netfail`, `never_called`, `blk_*`). `seg_poor_voice` now means: worst quarter **and** `main_driver` is `voice` or `never_called`. |
| `backend/queries.py` | Customer and site QoE drivers use `sub_received` ("Calls received") and `sub_netfail` ("Call setup") instead of the three old sub-scores. The customer `qoe` object now carries `eval_status`. |
| `config/results.yaml` | `formula_note` describes v30c. |
| `README.md` | T3 lines updated. |

**Checked:** the backend was loaded (`Store().refresh(force=True)`) and overview, customer, site, governorate, fix list and segments were called; all work.
- 72,060 evaluated customers;
- 18,015 of them in the worst quarter;
- 6,964 of those voice-driven.

## Still to do on the frontend (not touched: it needs `npm run build`)

* **Inactive lines.** They come with `qoe.evaluated = false` and `qoe.eval_status = "inactive_line"`. Show them as **"n.é. – ligne inactive"**: the cahier des charges asks for "client sans donnée = non évalué". Their `qoe.score` is about 98; hide it or grey it out.
* **"mean voice QoE" / "poor voice QoE" labels.**
  * Site and governorate `mean_qoe` is now the mean T3 percentile of evaluated customers, across all drivers. "Mean experience score" would be more accurate.
  * `poor_qoe` counts the worst quarter across all drivers, while the overview's `poor` and the segment use only the voice-driven subset.
* **`main_driver` values** are now `line_state`, `voice`, `usage_trend`, `history`, `never_called` and `none`. Map them to display labels.
* **The overview's `qoe.mean`** is about 50 by construction, since it's a percentile. Show the share in the worst quarter instead.

## Data-scope fact (not caused by this change)

The T1 churn risk set (31,723 customers) and the T3 customer list (109,465) do not overlap. No T3 customer has a T1 churn probability, so the "poor voice" segment shows 0 scored customers.
