"""Build the NBA game table with pre-game features (ratings, lineup-adjusted strength, rest) and market odds."""
import glob, sqlite3, re
import numpy as np
import pandas as pd
from common import run_ratings, devig, american_to_decimal

import os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{BASE}/data"

def load_games():
    s = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{D}/nba_espn/nba_schedule_*.parquet"))], ignore_index=True)
    s = s[s.season_type.isin([2, 3])].copy()              # regular season + playoffs (drops All-Star, preseason)
    s = s[~s.home_abbreviation.isin(["EAST", "WEST", "LEB", "GIA", "USA", "WORLD", "DUR", "STE"])]
    s["game_id"] = s.game_id.astype(int)
    s["t"] = pd.to_datetime(s.game_date_time, utc=True, errors="coerce")
    s["date"] = pd.to_datetime(s.game_date)
    g = pd.DataFrame(dict(game_id=s.game_id, season=s.season.astype(int), season_type=s.season_type, t=s.t, date=s.date,
                          home_id=s.home_id.astype(int), away_id=s.away_id.astype(int),
                          home=s.home_abbreviation, away=s.away_abbreviation,
                          home_name=s.home_display_name, away_name=s.away_display_name,
                          home_score=pd.to_numeric(s.home_score, errors="coerce"),
                          away_score=pd.to_numeric(s.away_score, errors="coerce"),
                          neutral=s.neutral_site.fillna(False).astype(bool),
                          done=s.status_type_completed.fillna(False).astype(bool)))
    g = g.drop_duplicates("game_id").sort_values(["t", "game_id"]).reset_index(drop=True)
    g.loc[g.done & (g.home_score + g.away_score == 0), "done"] = False
    g["home_win"] = (g.home_score > g.away_score).astype(int)
    g["playoff"] = (g.season_type == 3).astype(int)
    return g

def add_rest(g):
    long = pd.concat([g[["game_id", "date", "season", "home_id"]].rename(columns={"home_id": "team"}),
                      g[["game_id", "date", "season", "away_id"]].rename(columns={"away_id": "team"})])
    long = long.sort_values(["team", "date"])
    long["rest"] = long.groupby("team").date.diff().dt.days.clip(upper=7).fillna(7)
    long["gnum"] = long.groupby(["team", "season"]).cumcount()
    # games in previous 7 days (fatigue)
    long["g7"] = long.groupby("team", group_keys=False).apply(
        lambda x: x.set_index("date").game_id.rolling("7D").count().shift(1).fillna(0).values if len(x) else [])  \
        .explode().astype(float).values
    r = long.set_index(["game_id", "team"])
    for side in ["home", "away"]:
        k = list(zip(g.game_id, g[f"{side}_id"]))
        g[f"{side}_rest"] = r.loc[k, "rest"].values
        g[f"{side}_gnum"] = r.loc[k, "gnum"].values
        g[f"{side}_g7"] = r.loc[k, "g7"].values
    g["rest_diff"] = g.home_rest - g.away_rest
    g["b2b_home"] = (g.home_rest <= 1).astype(int)
    g["b2b_away"] = (g.away_rest <= 1).astype(int)
    g["g7_diff"] = g.home_g7 - g.away_g7
    g["early"] = np.clip(1 - np.minimum(g.home_gnum, g.away_gnum) / 20, 0, 1)
    return g

def add_season_margin(g):
    """Season-to-date average margin (shrunk toward 0 by 5 games of prior), pre-game only."""
    long = pd.concat([pd.DataFrame(dict(game_id=g.game_id, team=g.home_id, season=g.season, t=g.t, m=g.home_score - g.away_score, done=g.done)),
                      pd.DataFrame(dict(game_id=g.game_id, team=g.away_id, season=g.season, t=g.t, m=g.away_score - g.home_score, done=g.done))])
    long = long.sort_values(["t", "game_id"])
    long["m"] = long.m.where(long.done, 0.0)
    long["cnt"] = long.done.astype(float)
    grp = long.groupby(["team", "season"])
    long["cum_m"] = grp.m.cumsum() - long.m
    long["cum_n"] = grp.cnt.cumsum() - long.cnt
    long["sm"] = long.cum_m / (long.cum_n + 5)
    r = long.set_index(["game_id", "team"]).sm
    g["season_margin_diff"] = r.loc[list(zip(g.game_id, g.home_id))].values - r.loc[list(zip(g.game_id, g.away_id))].values
    return g

def add_lineup(g):
    """Lineup-adjusted strength. Each player gets a value: minutes-weighted, exponentially decayed Game Score per minute,
    shrunk toward replacement level. A team's lineup value for a game = sum over players who played of
    (value - replacement) x their usual minutes. Only values from *earlier* games are used.
    lineup_delta = today's lineup value minus the team's recent average lineup value, i.e. how much stronger or
    weaker tonight's roster is than the roster behind the team's recent results (stars returning or missing).
    Note: who played is taken from the box score, standing in for the pre-tip injury report."""
    files = sorted(glob.glob(f"{D}/nba_espn_player/player_box_*.parquet"))
    cols = ["game_id", "athlete_id", "team_id", "minutes", "points", "field_goals_made", "field_goals_attempted",
            "free_throws_made", "free_throws_attempted", "offensive_rebounds", "defensive_rebounds", "steals",
            "assists", "blocks", "fouls", "turnovers", "plus_minus"]
    pb = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    for c in cols[3:]:
        pb[c] = pd.to_numeric(pb[c], errors="coerce").fillna(0)
    pb = pb[pb.minutes > 0].copy()
    pb["game_id"] = pb.game_id.astype(int); pb["team_id"] = pb.team_id.astype(int)
    pb["gs"] = (pb.points + 0.4 * pb.field_goals_made - 0.7 * pb.field_goals_attempted
                - 0.4 * (pb.free_throws_attempted - pb.free_throws_made) + 0.7 * pb.offensive_rebounds
                + 0.3 * pb.defensive_rebounds + pb.steals + 0.7 * pb.assists + 0.7 * pb.blocks
                - 0.4 * pb.fouls - pb.turnovers)
    REPL, PRIOR_MIN, DECAY_MIN, DECAY_G = 0.24, 250.0, 0.985, 0.92
    by_game = {k: v for k, v in pb.groupby("game_id")}
    pv = {}          # athlete -> [w_gs, w_min, ew_minutes, w_pm]
    PM_PRIOR = 600.0
    pm_h, pm_a, pmd_h, pmd_a = (np.full(len(g), np.nan) for _ in range(4))
    team_recent_pm = {}
    team_recent = {}  # team -> EW of lineup value
    have = np.zeros(len(g), bool)
    lv_h, lv_a, ld_h, ld_a = (np.full(len(g), np.nan) for _ in range(4))
    for i, r in enumerate(g.itertuples(index=False)):
        rows = by_game.get(r.game_id)
        if rows is None or not r.done:
            continue
        have[i] = True
        vals, pms = {}, {}
        for tid in (r.home_id, r.away_id):
            tr = rows[rows.team_id == tid]
            tot = 0.0; totpm = 0.0
            for a in tr.athlete_id.values:
                s = pv.get(a)
                if s is None:
                    continue   # rookies / first appearance: treated as replacement level
                v = (s[0] + REPL * PRIOR_MIN) / (s[1] + PRIOR_MIN)
                tot += (v - REPL) * s[2]
                totpm += (s[3] / (s[1] + PM_PRIOR)) * s[2]   # shrunk on-court +/- per minute x usual minutes
            vals[tid] = tot; pms[tid] = totpm
        for tid, a1, a2 in ((r.home_id, pm_h, pmd_h), (r.away_id, pm_a, pmd_a)):
            rec = team_recent_pm.get(tid, pms[tid])
            a1[i] = pms[tid]; a2[i] = pms[tid] - rec
            team_recent_pm[tid] = 0.85 * rec + 0.15 * pms[tid]
        for tid, lv_arr, ld_arr in ((r.home_id, lv_h, ld_h), (r.away_id, lv_a, ld_a)):
            rec = team_recent.get(tid, vals[tid])
            lv_arr[i] = vals[tid]; ld_arr[i] = vals[tid] - rec
            team_recent[tid] = 0.85 * rec + 0.15 * vals[tid]
        # update players after the game
        for a, m, x, pmv in zip(rows.athlete_id.values, rows.minutes.values, rows.gs.values, rows.plus_minus.values):
            s = pv.setdefault(a, [0.0, 0.0, m, 0.0])
            s[0] = s[0] * DECAY_MIN + x; s[1] = s[1] * DECAY_MIN + m; s[3] = s[3] * DECAY_MIN + pmv
            s[2] = DECAY_G * s[2] + (1 - DECAY_G) * m
    # save current player values and team recent lineup values for live predictions
    names = pd.concat([pd.read_parquet(f, columns=["athlete_id", "athlete_display_name", "team_abbreviation", "game_date"]) for f in files[-2:]])
    names = names.sort_values("game_date").drop_duplicates("athlete_id", keep="last").set_index("athlete_id")
    rows_pv = [dict(athlete_id=a, value=(s[0] + REPL * PRIOR_MIN) / (s[1] + PRIOR_MIN) - REPL, usual_min=s[2],
                    pm_value=s[3] / (s[1] + PM_PRIOR)) for a, s in pv.items()]
    pvd = pd.DataFrame(rows_pv).join(names, on="athlete_id")
    pvd["contrib"] = pvd.value * pvd.usual_min
    pvd["pm_contrib"] = pvd.pm_value * pvd.usual_min
    pvd.dropna(subset=["athlete_display_name"]).to_parquet(f"{D}/nba_player_values.parquet")
    pd.DataFrame(dict(team_id=list(team_recent), recent=list(team_recent.values()),
                      recent_pm=[team_recent_pm.get(t, 0.0) for t in team_recent])).to_parquet(f"{D}/nba_team_recent_lineup.parquet")
    g["lineup_val_home"], g["lineup_val_away"] = lv_h, lv_a
    g["lineup_val_diff"] = lv_h - lv_a
    g["lineup_pm_diff"] = pm_h - pm_a
    g["lineup_pm_delta_diff"] = pmd_h - pmd_a
    g["lineup_delta_diff"] = ld_h - ld_a
    g["has_box"] = have
    return g

TEAM_FIX = {"LA Clippers": "Los Angeles Clippers", "L.A. Clippers": "Los Angeles Clippers",
            "LA Lakers": "Los Angeles Lakers", "L.A. Lakers": "Los Angeles Lakers"}

FRANCHISE = {"Charlotte Bobcats": "CHA", "Charlotte Hornets": "CHA", "New Orleans Hornets": "NOP",
             "New Orleans Pelicans": "NOP", "New Orleans/Oklahoma City Hornets": "NOP", "NO/Oklahoma City Hornets": "NOP",
             "Seattle SuperSonics": "OKC", "Oklahoma City Thunder": "OKC", "New Jersey Nets": "BKN", "Brooklyn Nets": "BKN"}

def fkey(series):
    s = series.replace(TEAM_FIX)
    return s.map(lambda x: FRANCHISE.get(x, x))

def load_odds():
    c = sqlite3.connect(f"file:{D}/nba_odds_kyleskom.sqlite?mode=ro", uri=True)
    names = pd.read_sql("select name from sqlite_master where type='table'", c).name
    keep = [n for n in names if n.endswith("_new") or n in ("2023-24", "2024-25", "odds_2025-26")]
    keep = [n for n in keep if n != "odds_2023-24_new"]  # duplicate of 2023-24 (fewer rows)
    o = pd.concat([pd.read_sql(f'select Date, Home, Away, Spread, ML_Home, ML_Away from "{n}"', c) for n in keep])
    o["date"] = pd.to_datetime(o.Date, errors="coerce")
    o["Home"] = fkey(o.Home); o["Away"] = fkey(o.Away)
    o = o.dropna(subset=["date"]).drop_duplicates(["date", "Home", "Away"])
    return o

def build():
    g = load_games()
    g = run_ratings(g, "nba")
    g = add_rest(g)
    g = add_season_margin(g)
    g = add_lineup(g)
    o = load_odds()
    g["home_name_n"] = fkey(g.home_name); g["away_name_n"] = fkey(g.away_name)
    m = g.merge(o, left_on=["date", "home_name_n", "away_name_n"], right_on=["date", "Home", "Away"], how="left")
    # ESPN dates are US local; odds dates occasionally differ by a day -> second pass on date-1
    for shift in (1, -1):
        miss = m.ML_Home.isna()
        o2 = o.copy(); o2["date"] = o2.date + pd.Timedelta(days=shift)
        m2 = g.merge(o2, left_on=["date", "home_name_n", "away_name_n"], right_on=["date", "Home", "Away"], how="left")
        for c in ["Spread", "ML_Home", "ML_Away"]:
            m.loc[miss, c] = m2.loc[miss, c].values
    m["Spread"] = pd.to_numeric(m.Spread, errors="coerce")
    m["ML_Home"] = pd.to_numeric(m.ML_Home, errors="coerce"); m["ML_Away"] = pd.to_numeric(m.ML_Away, errors="coerce")
    bad = (m.ML_Home.abs() < 100) | (m.ML_Away.abs() < 100)
    m.loc[bad, ["ML_Home", "ML_Away"]] = np.nan
    m["p_mkt"] = devig(m.ML_Home, m.ML_Away)
    m["dec_home"] = american_to_decimal(m.ML_Home); m["dec_away"] = american_to_decimal(m.ML_Away)
    return m

FEATURES = ["elo_diff", "mr_fast", "mr_slow", "season_margin_diff", "lineup_val_diff", "lineup_delta_diff",
            "rest_diff", "b2b_home", "b2b_away", "g7_diff", "early", "playoff", "hca",
            "lineup_pm_diff", "lineup_pm_delta_diff"]
FEATURES_BASE = FEATURES[:13]

if __name__ == "__main__":
    g = build()
    g.to_parquet(f"{D}/nba_features.parquet")
    print(g.shape, g.done.sum())
    print(g.groupby("season").agg(n=("game_id", "size"), done=("done", "sum"), odds=("p_mkt", lambda x: x.notna().mean()), box=("has_box", "mean")).tail(22))
