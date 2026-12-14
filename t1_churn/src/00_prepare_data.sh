#!/usr/bin/env bash
# Prepare t1_churn/data/ on the workspace (the data never goes into this repository).
# Downloads the competition files and the team's lot from S3, then converts each CSV to Parquet with DuckDB.
# Reconstructed from the files the scripts read: on the original workspace the conversion was done interactively.
# usage (from t1_churn/):  bash src/00_prepare_data.sh
set -euo pipefail
B=s3://odc-hackathon-tn-2026-assets/Data
mkdir -p data out && cd data
for f in bss_history train test sample_submission; do aws s3 cp "$B/competition/t1_churn/$f.csv" "$f.csv"; done
aws s3 cp "$B/competition/t2_typology/train.csv" t2_train.csv
aws s3 cp "$B/competition/t2_typology/test.csv" t2_test.csv
for f in reclamations/reclamations_mobile_2026 reclamations/reclamations_maxbox_2026 incidents/incidents_2026 \
         incidents/incidents_sites_2026 inventaire/inventaire_sites kpi_radio/kpi_radio_4g_daily kpi_radio/kpi_radio_5g_daily; do
  aws s3 cp "$B/lot_teams/$f.csv" "$(basename $f).csv"; done
python - <<'PY'
import duckdb, glob
for f in glob.glob("*.csv"):
    if f.startswith("kpi_radio_"):
        continue  # read as CSV by 11_site_kpi.py
    duckdb.execute(f"COPY (SELECT * FROM read_csv_auto('{f}')) TO '{f[:-4]}.parquet' (FORMAT parquet)")
    print("parquet:", f[:-4])
PY
