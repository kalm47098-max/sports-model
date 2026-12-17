"""Fit final models on all completed games and predict upcoming games.
Usage: python3 predict.py nba 2026-12-16 2026-12-17 [--out "Player Name" ...]
       python3 predict.py nfl 2026-12-17 2026-12-22
NBA lineup assumption: each team plays the roster from its most recent game, minus any --out players."""
import sys, argparse
import numpy as np, pandas as pd
from common import make_models

import os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{BASE}/data"
ap = argparse.ArgumentParser(); ap.add_argument("sport"); ap.add_argument("start"); ap.add_argument("end")
ap.add_argument("--out", nargs="*", default=[]); ap.add_argument("--debug", action="store_true")
a = ap.parse_args()

if a.sport == "nba":
    from nba_features import FEATURES
    df = pd.read_parquet(f"{D}/nba_features.parquet"); min_train = 2006
    train = df[df.done & df.has_box & (df.season >= min_train)]
else:
    from nfl_features import FEATURES
    df = pd.read_parquet(f"{D}/nfl_features.parquet"); min_train = 2002
    train = df[df.done & (df.season >= min_train)]
up = df[(~df.done) & (df.date >= a.start) & (df.date <= a.end)].copy()

if a.sport == "nba":
    pv = pd.read_parquet(f"{D}/nba_player_values.parquet").set_index("athlete_id")
    rec = pd.read_parquet(f"{D}/nba_team_recent_lineup.parquet").set_index("team_id").recent
    pb = pd.read_parquet(f"{D}/nba_espn_player/player_box_2027.parquet", columns=["game_id", "game_date", "athlete_id", "athlete_display_name", "team_id", "minutes"])
    pb = pb[pd.to_numeric(pb.minutes, errors="coerce") > 0]
    pb["team_id"] = pb.team_id.astype(int)
    outs = {n.lower() for n in a.out}
    def lineup(team):
        last = pb[pb.team_id == team]
        last = last[last.game_date == last.game_date.max()]
        ids = [i for i, n in zip(last.athlete_id, last.athlete_display_name) if n.lower() not in outs]
        return float(pv.reindex(ids).contrib.fillna(0).sum())
    for i, r in up.iterrows():
        lh, la = lineup(r.home_id), lineup(r.away_id)
        up.loc[i, "lineup_val_diff"] = lh - la
        up.loc[i, "lineup_delta_diff"] = (lh - rec.get(r.home_id, lh)) - (la - rec.get(r.away_id, la))

print(up[["away","home"] + FEATURES].round(2).to_string()) if "--debug" in sys.argv else None
ps = []
for name, m in make_models(a.sport).items():
    m.fit(train[FEATURES], train.home_win); ps.append(m.predict_proba(up[FEATURES])[:, 1])
up["p_home"] = np.mean(ps, axis=0)
cols = ["date", "away" if a.sport == "nba" else "away_team", "home" if a.sport == "nba" else "home_team", "p_home"]
if a.sport == "nfl":
    cols += ["spread_line", "home_moneyline", "away_moneyline", "p_mkt", "home_qb_name", "away_qb_name"]
res = up[cols].copy(); res["p_away"] = 1 - res.p_home
print(res.round(3).to_string(index=False))
res.to_csv(f"{BASE}/reports/{a.sport}_predictions_{a.start}_{a.end}.csv", index=False)
