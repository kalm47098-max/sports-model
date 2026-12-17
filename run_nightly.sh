#!/usr/bin/env bash
# Nightly review: fetch data, rebuild features, compare today's games and the rest of the season with Kalshi.
# Read-only. Never signs in to Kalshi and never trades.
# Before running, save Kalshi prices to data/kalshi_today.csv (see README step 1) and, optionally,
# NBA players ruled out to data/outs_today.txt.
set -euo pipefail
cd "$(dirname "$0")"
python3 -m pip install -q -r requirements.txt
python3 src/fetch_data.py
python3 -W ignore src/daily.py "$@"
python3 -W ignore src/season.py
python3 src/grade.py
