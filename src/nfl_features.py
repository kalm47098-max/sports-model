"""Build the NFL game table (nflverse) with pre-game features and market odds."""
import numpy as np, pandas as pd
from common import run_ratings, devig, american_to_decimal
from nba_features import add_season_margin

import os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{BASE}/data"
FR = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

def build():
    g = pd.read_csv(f"{D}/nfl_games.csv")
    g["home_id"] = g.home_team.replace(FR); g["away_id"] = g.away_team.replace(FR)
    g["t"] = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00"), errors="coerce")
    g["date"] = pd.to_datetime(g.gameday)
    g["neutral"] = g.location.eq("Neutral")
    g["done"] = g.home_score.notna() & g.away_score.notna()
    g = g.sort_values(["t", "game_id"]).reset_index(drop=True)
    g["home_win"] = (g.home_score > g.away_score).astype(int)
    g = run_ratings(g, "nfl")
    g = add_season_margin(g)
    g["playoff"] = (g.game_type != "REG").astype(int)
    g["rest_diff"] = (g.home_rest.clip(upper=14) - g.away_rest.clip(upper=14)).fillna(0)
    g["div_game"] = g.div_game.fillna(0)
    # QB features (starting QB as listed by nflverse; for upcoming games it is the projected starter)
    last_qb, starts = {}, {}
    qc_h, qc_a, qe_h, qe_a = [], [], [], []
    for r in g.itertuples(index=False):
        for side, team, qb, qc, qe in (("h", r.home_id, r.home_qb_id, qc_h, qe_h), ("a", r.away_id, r.away_qb_id, qc_a, qe_a)):
            qc.append(int(pd.notna(qb) and team in last_qb and last_qb[team] != qb))
            qe.append(np.log1p(starts.get(qb, 0)) if pd.notna(qb) else 0.0)
        if r.done:
            for team, qb in ((r.home_id, r.home_qb_id), (r.away_id, r.away_qb_id)):
                if pd.notna(qb):
                    last_qb[team] = qb; starts[qb] = starts.get(qb, 0) + 1
    g["qb_change_home"], g["qb_change_away"] = qc_h, qc_a
    g["qb_exp_diff"] = np.array(qe_h) - np.array(qe_a)
    import nfl_extra
    g = nfl_extra.add(g)
    g["p_mkt"] = devig(g.home_moneyline, g.away_moneyline)
    g["dec_home"] = american_to_decimal(g.home_moneyline); g["dec_away"] = american_to_decimal(g.away_moneyline)
    # ties: drop from training labels (rare)
    g = g[~(g.done & (g.home_score == g.away_score))]
    return g

FEATURES = ["elo_diff", "mr_fast", "mr_slow", "season_margin_diff", "rest_diff", "div_game", "playoff", "hca",
            "qb_change_home", "qb_change_away", "qb_exp_diff", "qb_val_diff", "inj_out_diff", "inj_skill_diff"]
FEATURES_BASE = FEATURES[:11]

if __name__ == "__main__":
    g = build()
    g.to_parquet(f"{D}/nfl_features.parquet")
    print(g.shape, g.done.sum(), g[g.season == 2026].done.sum())
