#!/usr/bin/env bash
# Rebuilds every result from the raw CSV files in data/ (about two minutes).
set -euo pipefail
cd "$(dirname "$0")"
python src/claims.py              # every guide claim recomputed -> outputs/guide_checks.csv
python src/independent_check.py   # csv + math only re-computation, compared with the pandas results
python src/eda.py                 # charts (images/) and tables (outputs/)
python src/build_notebook.py      # executes pkl_eda.ipynb
python src/build_report.py        # two-page PDF report in docs/
python -m pytest -q
echo ALL DONE
