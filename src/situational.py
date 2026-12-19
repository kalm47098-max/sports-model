"""Team situational records computed from the model's own game results (not from a web page).

    python3 src/situational.py LAL [--opp DEN] [--season 2027]

Prints, for the season so far: overall, home/away, second night of a back-to-back, by days of rest, last 10,
and head-to-head with --opp. Every line says which games it covers and the date of the latest game in the data,
so a stale data file shows up instead of passing as current.
"""
import argparse, datetime as dt, os, sys
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def team_games(team, season=None):
    f = pd.read_parquet(f"{BASE}/data/nba_features.parquet")
    season = season or int(f[f.done].season.max())
    f = f[(f.season == season) & (f.season_type == 2)]
    rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        x = f[f[side] == team]
        rows.append(pd.DataFrame({"date": x.date, "done": x.done, "side": side, "opp": x[opp], "b2b": x[f"b2b_{side}"],
                                  "rest": x[f"{side}_rest"],
                                  "won": (x.home_win == 1) if side == "home" else (x.home_win == 0),
                                  "pts": x[f"{side}_score"], "opp_pts": x[f"{opp}_score"]}))
    g = pd.concat(rows).sort_values("date")
    return g, season, f[f.done].date.max()


def rec(x):
    w = int(x.won.sum()); return f"{w}-{len(x) - w}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("team"); ap.add_argument("--opp"); ap.add_argument("--season", type=int)
    a = ap.parse_args(); team = a.team.upper()
    g, season, latest = team_games(team, a.season)
    if g.empty: sys.exit(f"No games for {team} in season {season}.")
    p = g[g.done]
    mtime = dt.datetime.fromtimestamp(os.path.getmtime(f"{BASE}/data/nba_features.parquet"), dt.timezone.utc)
    print(f"{team}, {season - 1}-{str(season)[2:]} regular season, from the model's own results "
          f"(latest game in data: {latest:%b %d, %Y}; data file built {mtime:%Y-%m-%d %H:%M} UTC).")
    print(f"Games covered: {len(p)}, {p.date.min():%b %d} to {p.date.max():%b %d}.")
    print(f"- Overall: {rec(p)}")
    print(f"- Home: {rec(p[p.side == 'home'])}; away: {rec(p[p.side == 'away'])}")
    b = p[p.b2b == 1]
    print(f"- Second night of a back-to-back: {rec(b)}" + ("" if b.empty else
          "  (" + ", ".join(f"{d:%b %d} {'vs' if s == 'home' else 'at'} {o} {'W' if w else 'L'}" for d, s, o, w in zip(b.date, b.side, b.opp, b.won)) + ")"))
    for lo, hi, lab in ((1, 1, "1 day of rest (back-to-back)"), (2, 2, "2 days"), (3, 99, "3+ days")):
        x = p[(p.rest >= lo) & (p.rest <= hi)]
        if len(x): print(f"- {lab}: {rec(x)}")
    print(f"- Last 10: {rec(p.tail(10))}")
    if a.opp:
        h = p[p.opp == a.opp.upper()]
        print(f"- Head-to-head vs {a.opp.upper()}: {rec(h)}" + ("" if h.empty else
              "  (" + ", ".join(f"{d:%b %d} {int(x)}-{int(y)}" for d, x, y in zip(h.date, h.pts, h.opp_pts)) + ")"))
    nxt = g[~g.done].head(1)
    if len(nxt): print(f"Next game: {nxt.date.iloc[0]:%b %d} {'vs' if nxt.side.iloc[0] == 'home' else 'at'} {nxt.opp.iloc[0]}"
                       + (" (second night of a back-to-back)" if nxt.b2b.iloc[0] == 1 else ""))
    if (dt.date.today() - latest.date()).days > 2:
        print(f"WARNING: the latest game in the data is {latest:%b %d}; results after that are missing. Run fetch first.")


if __name__ == "__main__":
    main()
