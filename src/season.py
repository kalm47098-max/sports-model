"""Rest-of-season predictions for every remaining NBA and NFL game, plus projected team records.

    python3 /mnt/project-files/sports-model/src/season.py [--date YYYY-MM-DD] [--kalshi FILE]

Uses the saved feature files (run daily.py first so they are fresh). For NBA games more than two days out,
team strength uses each team's recent typical lineup (who has actually been playing), not tonight's injuries.
NFL games use the current starting QB and no injury report. Games with an open Kalshi market get the price
and the edge after fee. Writes reports/season/<date>_games.csv, _nba_teams.csv, _nfl_teams.csv and .md.
"""
import argparse, datetime as dt, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import make_models
import daily

D = daily.D; R = os.path.join(os.path.dirname(D), "reports", "season")

def nba(start):
    from nba_features import FEATURES
    df = pd.read_parquet(f"{D}/nba_features.parquet")
    train = df[df.done & df.has_box & (df.season >= 2006)]
    season = int(df[df.date >= start].season.min())
    up = df[(~df.done) & (df.date >= start) & (df.season == season)].copy()
    rec = pd.read_parquet(f"{D}/nba_team_recent_lineup.parquet").set_index("team_id")
    g = lambda t, c: float(rec.loc[t, c]) if t in rec.index else 0.0
    up["lineup_val_diff"] = [g(h, "recent") - g(a, "recent") for h, a in zip(up.home_id, up.away_id)]
    up["lineup_pm_diff"] = [g(h, "recent_pm") - g(a, "recent_pm") for h, a in zip(up.home_id, up.away_id)]
    up["lineup_delta_diff"] = 0.0; up["lineup_pm_delta_diff"] = 0.0
    ps = [m.fit(train[FEATURES], train.home_win).predict_proba(up[FEATURES])[:, 1] for m in make_models("nba").values()]
    up["p_home"] = np.mean(ps, axis=0)
    done = df[df.done & (df.season == season) & ~df.playoff.astype(bool)]
    return up.assign(sport="nba", away_c=up.away, home_c=up.home), done.assign(away_c=done.away, home_c=done.home)

def nfl(start):
    from nfl_features import FEATURES
    df = pd.read_parquet(f"{D}/nfl_features.parquet")
    train = df[df.done & (df.season >= 2002)]
    season = int(df[df.date >= start].season.min())
    up = df[(~df.done) & (df.date >= start) & (df.season == season)].copy()
    up[["inj_out_diff", "inj_skill_diff"]] = 0.0           # no injury reports yet for future weeks
    ps = [m.fit(train[FEATURES], train.home_win).predict_proba(up[FEATURES])[:, 1] for m in make_models("nfl").values()]
    up["p_home"] = np.mean(ps, axis=0)
    fx = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
    up = up.assign(sport="nfl", away_c=up.away_team.replace(fx), home_c=up.home_team.replace(fx))
    done = df[df.done & (df.season == season) & (df.game_type == "REG")] if "game_type" in df else df[df.done & (df.season == season)]
    return up, done.assign(away_c=done.away_team.replace(fx), home_c=done.home_team.replace(fx))

def table(up, done):
    teams = sorted(set(up.home_c) | set(up.away_c) | set(done.home_c) | set(done.away_c))
    rows = []
    for t in teams:
        w = int(((done.home_c == t) & (done.home_win == 1)).sum() + ((done.away_c == t) & (done.home_win == 0)).sum())
        l = int(((done.home_c == t) | (done.away_c == t)).sum()) - w
        xr = float(up.loc[up.home_c == t, "p_home"].sum() + (1 - up.loc[up.away_c == t, "p_home"]).sum())
        n = int(((up.home_c == t) | (up.away_c == t)).sum())
        rows.append(dict(team=t, wins=w, losses=l, games_left=n, proj_wins=round(w + xr, 1), proj_losses=round(l + n - xr, 1)))
    return pd.DataFrame(rows).sort_values("proj_wins", ascending=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=(pd.Timestamp.now(tz="America/New_York").date()).isoformat())
    ap.add_argument("--kalshi", default=f"{D}/kalshi_today.csv")
    a = ap.parse_args(); start = pd.Timestamp(a.date); os.makedirs(R, exist_ok=True)
    out, md = [], [f"# Rest-of-season predictions from {a.date}",
                   "Review only; nothing is traded. Games more than two days out use each team's usual recent lineup, so injuries will move them.", ""]
    for name, fn in (("NBA", nba), ("NFL", nfl)):
        up, done = fn(start)
        t = table(up, done); t.to_csv(f"{R}/{a.date}_{name.lower()}_teams.csv", index=False)
        md += [f"## {name} projected records ({len(up)} games left)", daily.md(t), ""]
        out.append(up[["sport", "date", "away_c", "home_c", "p_home"]])
    g = pd.concat(out, ignore_index=True)
    g["sport"] = g.sport.str.upper(); g["game"] = g.away_c + " at " + g.home_c
    dpath = os.path.join(os.path.dirname(D), "reports", "daily", f"{a.date}.csv")
    if os.path.exists(dpath):   # next 1-2 days: use the daily sheet, which applies tonight's injury list
        dd = pd.read_csv(dpath); dd = dd[dd.team == dd.game.str.split(" at ").str[1]]
        dd = dd.assign(date=pd.to_datetime(dd.date))[["sport", "date", "game", "model"]]
        g = g.merge(dd, on=["sport", "date", "game"], how="left")
        g["p_home"] = g.model.fillna(g.p_home); g = g.drop(columns="model")
    g["fav"] = np.where(g.p_home >= 0.5, g.home_c, g.away_c); g["fav_p"] = np.where(g.p_home >= 0.5, g.p_home, 1 - g.p_home).round(3)
    g["p_home"] = g.p_home.round(3)
    # attach Kalshi prices where markets are open
    if os.path.exists(a.kalshi):
        k = pd.read_csv(a.kalshi); pt = [daily.parse_ticker(t) for t in k.ticker]
        k = pd.concat([k[[x is not None for x in pt]].reset_index(drop=True), pd.DataFrame([x for x in pt if x])], axis=1)
        k = k.rename(columns={"date": "kdate", "side": "team"}); k["sport"] = k.sport.str.upper(); k["kdate"] = pd.to_datetime(k.kdate)
        for side in ("home", "away"):
            kk = k[k.team == k[side]][["sport", "kdate", "away", "home", "yes_ask"]].rename(
                columns={"yes_ask": f"ask_{side}", "kdate": "date", "away": "away_c", "home": "home_c"})
            g = g.merge(kk.drop_duplicates(["sport", "date", "away_c", "home_c"]), on=["sport", "date", "away_c", "home_c"], how="left")
        fee = lambda p: np.ceil(7 * p * (1 - p) - 1e-9) / 100
        g["edge_home"] = (g.p_home - g.ask_home - fee(g.ask_home)).round(3)
        g["edge_away"] = ((1 - g.p_home) - g.ask_away - fee(g.ask_away)).round(3)
    g = g.sort_values(["date", "sport"]).drop_duplicates(["sport", "date", "game"]); g["date"] = pd.to_datetime(g.date).dt.strftime("%Y-%m-%d")
    g.to_csv(f"{R}/{a.date}_games.csv", index=False)
    priced = g.dropna(subset=["ask_home"]) if "ask_home" in g else g.iloc[:0]
    if len(priced):
        p = priced.assign(best=priced[["edge_home", "edge_away"]].max(axis=1)).sort_values("best", ascending=False)
        md += [f"## Games with a Kalshi market ({len(p)}), biggest model-vs-price gap first",
               daily.md(p[["sport", "date", "game", "p_home", "ask_home", "ask_away", "edge_home", "edge_away"]].head(20)), ""]
    open(f"{R}/{a.date}.md", "w").write("\n".join(md))
    print("\n".join(md))

if __name__ == "__main__":
    main()
