# CX Pulse · T4 web app (Orange AI Hackathon 2026)

One web app that brings the three challenges together for Orange Tunisia's customer care, network and marketing
teams: a 3D map of sites and governorates, a customer view, ranked actions, and an assistant that answers with
computed numbers and their source.

## Where the code is

| EC2 instance | Instance ID | Folder |
|---|---|---|
| team workspace (Orange AI Hackathon - Workspace) | `i-06c266d6806193cae` | `/home/ubuntu/t4_app` |

The challenge results it reads live in the same instance: `/home/ubuntu/t1_churn`, `/home/ubuntu/t2_typology`,
`/home/ubuntu/t3_qoe`.

## Spin it up

Requirements: Python 3.12 with the packages in `backend/requirements.txt` (the workspace venv
`~/.venvs/odc-hackathon` already has them after `pip install -r backend/requirements.txt`), Node 20+.

```bash
cd /home/ubuntu/t4_app
~/.venvs/odc-hackathon/bin/pip install -r backend/requirements.txt
(cd frontend && npm ci && npm run build)        # builds the web app into frontend/dist
~/.venvs/odc-hackathon/bin/python scripts/prepare_base.py   # once: base tables from S3 -> cache/base (~1 min)
scripts/start.sh                                 # API + web app on port 8050
```

Open `http://localhost:8050` (from a laptop: `ssh -L 8050:localhost:8050 odc-hackathon`, or the VS Code port
forward). `scripts/start.sh 8060 demo` starts the same app on synthetic data (no customer data on screen), for
screen recordings outside the team.

Development: `scripts/start.sh` in one terminal, `cd frontend && npm run dev` in another (Vite on port 5173,
proxying `/api` to 8050).

## Data it reads

From S3 (`s3://odc-hackathon-tn-2026-assets`, region `eu-north-1`), downloaded once by `scripts/prepare_base.py`
into `cache/raw` on the instance:

| S3 path | Used for |
|---|---|
| `Data/lot_teams/inventaire/inventaire_sites.csv`, `inventaire_cellules.csv` | site positions, governorates, cells for the 3D mast |
| `Data/lot_teams/bss/bss_mobile_2026.csv`, `bss_maxbox_2026.csv` | customer profile, home site, segments |
| `Data/lot_teams/incidents/incidents_2026.csv`, `incidents_sites_2026.csv` | incidents per site (last 30 / 90 days) |
| `Data/lot_teams/reclamations/reclamations_*_2026.csv` | contacts and their CRM typology |
| `Data/competition/t1_churn/train.csv` | calibration of T1 ranks into probabilities |

Governorate outlines: geoBoundaries `TUN ADM1` (open licence), stored in `cache/base/govs.geojson`.
Basemaps (switch at the bottom of the map, remembered per browser; no API key, only tile coordinates leave the
browser): **Map** = OpenFreeMap Positron re-tinted, **Streets** = OpenFreeMap Liberty (buildings, roads, POIs),
**Satellite** = Esri World Imagery with OpenFreeMap vector place names.

## Swapping the challenge results (no restart)

`config/results.yaml` names the file each layer uses. Paths are globs and the **newest matching file wins**; the
server checks every 15 s and rebuilds a layer when a file is added or changed, the web app refetches and shows a
toast ("Churn updated from sub_03_ens.csv"). The **Results live** button lists the file, row count and age of each.

| Challenge | Default | Format |
|---|---|---|
| T1 churn | `/home/ubuntu/t1_churn/out/sub_*_ens.csv` | `msisdn,score` (-1 = not in risk set); OOF `msisdn,oof` for calibration |
| T2 typology | `/home/ubuntu/t2_typology/submissions/submission_t2_v*.csv` + `outputs/next_contact_customers.parquet` | `contact_id,typologie`; per-customer forecast `msisdn,code1,p1,code2,p2,code3,p3` |
| T3 QoE | `/home/ubuntu/t3_qoe/out/handover/t3_scores_customer.parquet` | one row per customer: T3 v30c score, eval status, voice sub-scores, block contributions, main driver |

`POST /api/reload` forces a rebuild.

## The assistant (Amazon Bedrock)

`backend/agent.py` calls Bedrock's Converse API with tool use. The model only sees what its tools return
(computed totals, rankings, one customer's card), each with a `source` it must quote. Tools: overview, customer
lookup, call list, sites to fix, segments, governorate, site, contact-reason mix, data versions.

Copy `config/agent.env.example` to `config/agent.env` and set `BEDROCK_MODEL_ID` plus credentials allowed to call
`bedrock:InvokeModel` (the workspace instance role is not). Without it, a built-in router answers the same
questions from the same tools, so the demo never depends on network access.

## What the app shows

* **Map**: national view tilted at 30 degrees, every site as a hexagonal column; four lenses morph heights and colours:
  churn risk (T1), contact reasons (T2), voice experience (T3), network incidents. Click a governorate or a site
  to fly to it. Keys 1-4 switch lenses, Esc goes back.
* **Governorate view** (top-down): every base station with its sectors (real azimuths) and indicative reach, pulsing
  reach rings, KPI bubbles (size and colour = active lens) and labels on the 5 sites that weigh most.
* **Site view**: a three.js model of the site's mast, with sectors at the inventory azimuths, beams tinted by the
  site's voice QoE and signal rings that turn ember when the site had incidents; customers to call on the site.
* **Customer view**: churn probability and percentile (T1), likely reason of the next contact (T2 forecast),
  experience score (T3 v30c) with its two voice sub-scores and main driver, contact history, recommended action.
* **Actions**: who to call first (CSV export), which sites to fix first (transparent priority formula), which
  segments to target (size, risk, expected churners, action).

## Value, network impact and campaigns (added features)

Four decision features sit in the actions drawer (tabs **Value at risk**, **Network impact**, **Campaigns**) and in the site panel
(**Network quality** with a repair simulator). Run once, after `prepare_base.py`:

```bash
~/.venvs/odc-hackathon/bin/python scripts/build_value.py    # customer revenue (BSS) + September home site
~/.venvs/odc-hackathon/bin/python scripts/build_qos.py      # site QoS from the daily radio KPIs (needs kpi_radio_*_daily.csv in cache/raw, fetched from S3)
~/.venvs/odc-hackathon/bin/python scripts/build_assoc.py    # churn-vs-QoS association from the T1 training labels (needs the T1 OOF file)
~/.venvs/odc-hackathon/bin/python scripts/selfcheck.py      # 48 checks; add --demo for the synthetic data
```

| Feature | What it computes | What it does not claim |
|---|---|---|
| **Value at risk** | churn probability x mean monthly `revenu_total` (last 3 BSS months) x months ahead; budget slider shows expected churners, churners kept and revenue protected, and how much more revenue at risk a value ranking reaches than a risk ranking | Maxbox has **no revenue in the BSS** (every monetary field is 0): Maxbox is left out until a monthly value is typed in. The save rate (default 10 %) is an **assumption** until a campaign measures it. Revenue is in BSS units (the dictionary gives no currency) |
| **Network impact** | per site: high-risk customers on a site below the degraded line (90), QoS from the KPI thresholds of the dictionary (`backend/qos_spec.py`), expected churners avoided by repairing the weakest KPI family to 90, with a range | An **association** (logit with the T1 calibrated probability as offset, site-clustered errors, `scripts/build_assoc.py`), applied only where its 95 % interval excludes zero: **Maxbox yes, mobile no**. Voice QoE is not evaluated for the T1 test customers (SmartCare covers customers present in Nov-Dec), shown as "not evaluated", not 0 |
| **Repair what-if** | site panel: lift a KPI family, see QoS, customers under the line and expected churners before/after, with the range; `GET /api/whatif/{site}` | same caveat; the 65 action threshold is reached by no site, hence the configurable 90 line |
| **Campaigns** | plan a list with a holdout group (exact size, assigned by sha256 of campaign id + token, no customer in two open campaigns), power preview (smallest detectable churn cut), lists saved on the server disk (`exports/`), uplift with a 95 % interval once an outcome CSV (`msisdn,churned`) exists | nothing is simulated: with no outcome file the status stays "awaiting outcomes" |

Optional settings: `config/value.yaml` (see `config/value.yaml.example`). Campaign records live in `data/campaigns/`, lists in `exports/`
(both gitignored; demo mode uses `data/demo_*` and `demo_exports/`). The assistant has four matching tools (`value_at_risk_list`,
`network_impact`, `simulate_repair`, `campaign_status`).

## Layout

```
backend/   app.py (FastAPI), store.py (results registry + joins), queries.py (shared answers), agent.py (Bedrock)
frontend/  React + Vite; MapView (MapLibre + deck.gl), Tower3D (three.js), Panels, Actions, Assistant
scripts/   prepare_base.py (S3 -> cache/base), make_demo.py (synthetic data), start.sh
config/    results.yaml (which result files), agent.env.example (Bedrock)
```

Confidentiality: data stays on the instance (`cache/` is never committed), screens show tokens only
(`MSI_…`, `Z02_0003`).
