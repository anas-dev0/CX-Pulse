# CX Pulse · Orange AI Hackathon 2026

One project for the four challenges of the Orange AI Hackathon 2026 (Orange Tunisia, pseudonymised mobile and Maxbox
5G-box customers): predict churn (T1), predict why a customer contacts Orange (T2), score each customer's experience (T3),
and bring the three together in a web app with a map and an AI assistant (T4).

This repository keeps **only the code that produced the final result of each challenge**, plus its method notes.
Exploration and rejected experiments stayed on the team's workspace.

| Challenge | Final result | Score | Folder |
|---|---|---|---|
| T1 · Churn in October | `sub_06_ens.csv`: rank average of LightGBM, XGBoost, CatBoost and a custom axial Transformer (discrete-time hazard model) | public AP **0.5607** (out-of-fold 0.528; random ≈ 0.026) | [`t1_churn/`](t1_churn/) |
| T2 · Contact typology | `submission_t2_v9_bagged.csv`: blend of 9 models (tuned deep XGBoost, CatBoost, two custom Transformers, TabM…) with bootstrap-bagged per-class decision weights | public weighted F1 **0.4053** (always RET632: 0.1229) | [`t2_typology/`](t2_typology/) |
| T3 · Experience score | `t3_v30c_repro_trend05_voice15.csv`: explainable formula, line state + voice QoE + churn history + usage trend | public Pearson **0.6243** | [`t3_qoe/`](t3_qoe/) |
| T4 · Web app | CX Pulse: 3D map of sites and governorates, customer view, action lists (who to call, sites to fix, segments, value at risk, network impact, measured campaigns), assistant on Amazon Bedrock | jury | [`t4_app/`](t4_app/) |

## How the parts connect

```
t1_churn  ── churn scores ───────────┐
t2_typology ── typology + next-contact forecast ──┼──►  t4_app (FastAPI + React/MapLibre/deck.gl/three.js)
t3_qoe   ── QoE scores, site and governorate tables ┘      reads the newest result files, reloads them live
```

The web app reads each challenge's output files on the workspace through `t4_app/config/results.yaml` (paths or globs,
checked every 15 s), so a better submission appears in the app without a restart.

## Data and confidentiality

No data is in this repository: no raw files, no features, no predictions, no submissions (they all contain customer
tokens), and `.gitignore` blocks data formats. Each challenge README gives the S3 paths (`Data/lot_teams/`,
`Data/competition/`) to download the data on the workspace, and where its final file sits on the EC2 instance.
Code and documents refer to customers, sites and cells by their tokens only, as the rules require.

## Where it runs

Team EC2 workspace `i-06c266d6806193cae` (eu-north-1, NVIDIA T4 GPU). On it the four challenges live in
`/home/ubuntu/t1_churn`, `/home/ubuntu/t2_typology`, `/home/ubuntu/t3_qoe` and `/home/ubuntu/t4_app`; this repository
mirrors their final code. Python 3.12 (`requirements.txt`), Node 20+ for the app's frontend.

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt   # torch with CUDA for the GPU models
```

Each folder's README has the exact commands: `t1_churn/README.md`, `t2_typology/README.md`, `t3_qoe/README.md`,
`t4_app/README.md` (start: `t4_app/scripts/start.sh 8050`, or `scripts/start.sh 8060 demo` for synthetic data).
