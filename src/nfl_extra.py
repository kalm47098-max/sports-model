"""Pre-game NFL availability and QB-quality features from nflverse:
- qb_val: the listed starting QB's EPA per play (pass + run), exponentially decayed over his earlier games and
  shrunk toward replacement level, times a typical 35 plays. Uses only games before the one being predicted.
- inj_out: number of non-QB players listed Out or Doubtful on that week's official injury report (pre-game).
- inj_skill: share of the team's recent scrimmage yards held by skill players listed Out/Doubtful."""
import glob
import numpy as np, pandas as pd

import os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{BASE}/data/nfl_extra"
FR = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

def stats():
    s = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{D}/stats_player_week_*.parquet"))], ignore_index=True)
    s["team"] = s.team.replace(FR)
    for c in ["passing_epa", "rushing_epa", "attempts", "sacks_suffered", "carries", "rushing_yards", "receiving_yards"]:
        s[c] = pd.to_numeric(s.get(c), errors="coerce").fillna(0)
    return s

def qb_values(s, games):
    """Return dict (game_id, qb_id) -> pre-game QB value."""
    q = s[s.position == "QB"].copy()
    q["epa"] = q.passing_epa + q.rushing_epa
    q["plays"] = q.attempts + q.sacks_suffered + q.carries
    q = q[q.plays > 0].sort_values(["season", "week"])
    REPL, PRIOR, DEC = -0.12, 120.0, 0.96
    state, out = {}, {}
    order = games.sort_values("t")
    # stats rows keyed by (season, week, player)
    key = {(r.season, r.week, r.player_id): (r.epa, r.plays) for r in q.itertuples(index=False)}
    for g in order.itertuples(index=False):
        for qb in (g.home_qb_id, g.away_qb_id):
            if pd.isna(qb):
                continue
            st = state.get(qb, [0.0, 0.0])
            out[(g.game_id, qb)] = 35 * ((st[0] + REPL * PRIOR) / (st[1] + PRIOR) - REPL)
        if g.done:
            for qb in (g.home_qb_id, g.away_qb_id):
                k = key.get((g.season, g.week, qb))
                if k is not None:
                    st = state.setdefault(qb, [0.0, 0.0])
                    st[0] = st[0] * DEC + k[0]; st[1] = st[1] * DEC + k[1]
    return out

def injury_features(s):
    inj = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{D}/injuries_*.parquet"))], ignore_index=True)
    inj["team"] = inj.team.replace(FR)
    inj = inj[inj.report_status.isin(["Out", "Doubtful"]) & (inj.position != "QB")]
    # each skill player's share of team scrimmage yards over his team's previous 8 weeks
    sk = s[s.position.isin(["WR", "TE", "RB"])].copy()
    sk["yds"] = sk.rushing_yards + sk.receiving_yards
    sk["wk"] = sk.season * 100 + sk.week
    tot = sk.groupby(["team", "wk"]).yds.sum().rename("tyds").reset_index()
    sk = sk.merge(tot, on=["team", "wk"])
    rows = []
    for (season, week, team), grp in inj.groupby(["season", "week", "team"]):
        wk = season * 100 + week
        hist = sk[(sk.team == team) & (sk.wk < wk) & (sk.wk >= wk - 100)]
        hist = hist[hist.wk.isin(sorted(hist.wk.unique())[-8:])]
        share = 0.0
        if len(hist):
            ty = hist.drop_duplicates("wk").tyds.sum()
            py = hist[hist.player_id.isin(grp.gsis_id)].yds.sum()
            share = py / ty if ty > 0 else 0.0
        rows.append(dict(season=season, week=week, team=team, inj_out=len(grp), inj_skill=share))
    return pd.DataFrame(rows)

def add(g):
    s = stats()
    qv = qb_values(s, g)
    g["qb_val_home"] = [qv.get((a, b), np.nan) for a, b in zip(g.game_id, g.home_qb_id)]
    g["qb_val_away"] = [qv.get((a, b), np.nan) for a, b in zip(g.game_id, g.away_qb_id)]
    g["qb_val_diff"] = (g.qb_val_home.fillna(0) - g.qb_val_away.fillna(0))
    inj = injury_features(s)
    for side in ["home", "away"]:
        m = g[["season", "week", f"{side}_id"]].merge(inj, left_on=["season", "week", f"{side}_id"], right_on=["season", "week", "team"], how="left")
        g[f"inj_out_{side}"] = m.inj_out.values; g[f"inj_skill_{side}"] = m.inj_skill.values
    for c in ["inj_out_home", "inj_out_away", "inj_skill_home", "inj_skill_away"]:
        g[c] = g[c].fillna(0.0)   # no report row = nobody Out/Doubtful (reports start 2009)
    g["inj_out_diff"] = g.inj_out_home - g.inj_out_away
    g["inj_skill_diff"] = g.inj_skill_home - g.inj_skill_away
    return g
