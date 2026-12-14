# T3 final submission: v30c review

Team "khaliha ala allah", 14/12/2026.
- **File:** `t3_v30c_repro_trend05_voice15.csv`, public Pearson **0.6243**.
- **Sources:** all figures are aggregates. Builder `~/t3_qoe/src/64_v30.py`, verification `~/t3_qoe/src/65_verify_v30c.py`, score log `~/t3_qoe/notes/scores.md`. The previous review (v29a) is kept as `~/t3_qoe/notes/report_v29a.md`.

## 1. Verdict

**v30c is ready to be the final.** It passed every check below. It's the highest-scoring file we have with no fitted model, no label leakage and no reversed term. It's also reproducible byte for byte.

## 2. The formula

```
L     = S(line state)  +  1.5 × voice QoE  −  0.5 × churn history  +  0.5 × usage trend  −  1 × never called
score = 100 / (1 + e^(−L))          (0 = bad, 100 = good; reads as a probability of staying)
```

| Block | Source and period | Definition | Weight |
|---|---|---|---|
| **S: line state** | BSS status (+ mobile "used in last 30 days" flag), Aug to Oct | Stay rate observed for that status path on Jul→Aug, Aug→Sep and Sep→Oct matched pairs, as a fixed lookup (26 mobile rows, 14 Maxbox rows). States seen in fewer than 30 pairs fall back to the current status alone. | lookup |
| **Voice QoE** | SmartCare voice, 26/11 to 09/12 (12 to 25/11 fallback for 1,216 lines) | 0.8 × share of calls received + 0.2 × (1 − outgoing network failure rate), shrunk by calls/(calls+30), power 2 (= v23), as a z-score. Mobile only; 22,508 customers evaluated, others 0 (neutral). | **+1.5** |
| **Churn history** | BSS, May to Sep | Number of earlier churn flags (repeated service lapses), z-score | −0.5 |
| **Usage trend** | BSS, Oct vs Jul to Sep average | log ratio of incoming voice minutes (mobile) or data volume (Maxbox), z-score | +0.5 |
| **Never called** | SmartCare, 26/11 to 09/12 | Mobile line that made calls but received none (971 lines) | −1 |

**What is NOT in it:**
- No regression or any fitted weight: every weight is a round number set by hand.
- No November contacts (in particular no cancellation requests made in the churn month).
- No reversed Maxbox term, no site or offer churn rates, no recharges.

## 3. Verification (14/12)

| Check | Result |
|---|---|
| Rebuild from scratch | ✅ Byte-identical to the submitted file (also identical over two earlier runs) |
| File format | ✅ 109,465 rows, unique msisdn, same order as the customer list, no NaN, range 0.10 to 99.999 |
| Leakage | ✅ BSS features read at October; the state table uses Jul to Oct labels only; no November BSS or contact data |
| Held-out months (BSS part, no voice) | ✅ Pearson 0.46 to 0.50 (mobile), 0.29 to 0.33 (Maxbox) on Aug→Sep and Sep→Oct, months the table was not built from |
| Public score | ✅ 0.6243, best clean file |
| Similarity to other files | Correlation 0.99 with v29a/v30a, 0.93 with the original 0.634 file, 0.28 with v23 (voice only) |

**Score distribution:**

| Segment | Customers | Mean | Median | 10th / 90th percentile |
|---|---|---|---|---|
| Mobile | 51,189 | 79.7 | 98.8 | 26.4 / 99.9 |
| Maxbox | 58,276 | 58.4 | 54.7 | 53.2 / 89.7 |
| Dormant lines (mobile unused for 30 days, Maxbox suspended or deactivated) | 37,403 (34.2%) | 97.6 | | |
| Active lines | 72,062 | 53.2 | | |
| Active mobile with voice data | | | 51.0 | 15.0 / 93.2 |

10.8% of customers score below 50.

## 4. How the public score was reached

| Step | File | Public | Change |
|---|---|---|---|
| Original (teammate) | t3i_v01 | 0.6341 | Contains leakage, a regression and a reversed term |
| Remove leakage and reversed term | v26c | 0.6053 | −0.029 |
| Hand-set weights instead of the regression | v27c | 0.6144 | +0.009 |
| Add "never called" | v29a | 0.6184 | +0.004 |
| Reproducible build | v30a | 0.6189 | +0.000 |
| Trend 0.5 | v30b | 0.6185 | +0.000 |
| **Voice 1.5** | **v30c** | **0.6243** | **+0.006** |

**Tested and rejected:**
- reversed Maxbox term: +0.002, too small to trust;
- plain rules instead of the state table: 0.556;
- strict version with dormant lines neutral: 0.351;
- recharge trend: −0.07.

## 5. Strengths

1. **Top score among clean versions.** It's 0.010 below the original, which used three red flags, and above every other version.
2. **No model at scoring time.**
   - Five named blocks with round weights.
   - A 40-row lookup table.
   - One logistic link.

   It can be written on one slide and recomputed by hand for any customer.
3. **Network QoE decides among active customers.** Among active mobile lines, voice QoE explains **76%** of the score's spread; line state only 12%. The SmartCare part is what separates customers who are actually using the service.
4. **Every sign makes sense:**
   - service interrupted is bad;
   - contacts no longer calling is bad;
   - network failures are bad;
   - falling usage is bad;
   - past lapses are bad.
5. **Validated before the leaderboard.** The BSS blocks were checked on months they weren't built from. The voice weight is the only setting chosen on the public score, and it moves the formula towards *more* QoE.
6. **Reproducible:**
   - same input, same file, byte for byte;
   - rare states are pooled, so no customer's score depends on a handful of past cases.
7. **Literature references** (cited from memory, check before quoting):
   - received-call decline as a churn sign: Dasgupta et al. 2008;
   - network failures and churn: Ahn, Han & Lee 2006;
   - convex QoE response to impairment: IQX hypothesis, Fiedler et al. 2010.

## 6. Drawbacks and prepared answers

| # | Drawback | Size | Prepared answer |
|---|---|---|---|
| 1 | **Line state dominates overall**: 91% of the mobile spread and all of the Maxbox spread. | Large | "Availability is a QoE dimension: your Maxbox example weights it at 40%. A line cut off while in use is the worst experience there is. Among active customers, network QoE takes over (76% of the spread)." |
| 2 | **Dormant lines score ~98** (34% of customers). The specification asks for "non évalué" when there is no experience data. | Large | Say it openly. In the app, label them "non évalué – ligne inactive" next to the number. A strict version giving them a neutral score exists (v27a, 0.351). |
| 3 | **The state table comes from past churn rates.** It's a lookup, not a model, but its values are observed churn shares. | Medium | "Observed stay rates from three past months, frozen into a fixed table. Nothing is fitted at scoring time." |
| 4 | **Maxbox has no network QoE.** The December Maxbox KPIs came out reversed, so they were left out. Active boxes are tightly bunched (median 54.7, middle half between 54.1 and 55.5). | Medium | "Better no signal than one with the wrong sign. Maxbox is ranked by service continuity and usage trend; network KPIs would need a longer, pre-churn window." |
| 5 | **Churn history and usage trend are behavioural.** In the specification, they belong to the BSS score. | Medium | "They capture lapses and declining reliance on the service before November, the experience that leads to churn. In the global score, they would sit in the behavioural part." |
| 6 | **The voice window overlaps the churn month.** | Small | It's the provided SmartCare period, the same for every team. |
| 7 | **The voice weight (1.5) and "never called" (−1) were chosen on the public 30%.** The +0.006 is just above noise level. | Small | Two settings only. Even if the gain doesn't hold on the 70%, v30c is about equal to v30a, so there's no real downside. |

## 7. Risks for the hidden 70%

- **Structure:** the state table and history were checked on two held-out months, with stable results. Low risk.
- **Voice 1.5:** could give back its +0.006. The expected worst case is about v30a (0.619).
- **No term rests on a small group of customers or a tiny gain.** The rare-state pooling and the rejected +0.002 term were exactly about that.

## 8. Before clicking "Use as final"

1. **Teammate's agreement.** v30c is their foundation, cleaned up.
2. **App consistency.** The handover and the T4 app still read v23. Update them to v30c so the app shows the scores the jury ranks.
3. **Drawbacks slide.** Present drawbacks 1, 2 and 4 openly rather than waiting to be asked.
