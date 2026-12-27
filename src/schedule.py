"""Start times (UTC) for the next days, grouped into shared start times, with the run times the alerts need.

    python3 src/schedule.py [--days 7] [--from 2026-12-27] [--no-fetch]

Sources: ESPN's NBA schedule (sportsdataverse, updated daily) and nflverse's NFL schedule (kickoff in US Eastern time).
Pregame run: 30 minutes before each shared start time. Halftime run: NBA about 70 minutes after tip, NFL about
95 minutes after kickoff (typical; halftime drifts, so the halftime check itself confirms the game is at halftime).
"""
import argparse, datetime as dt, os, subprocess, sys
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{BASE}/data"
NBA_HALF_MIN, NFL_HALF_MIN, PRE_MIN = 70, 95, 30


def fetch():
    """Only the two small schedule files (about 1 MB and 2 MB), not the full data download."""
    yr = dt.date.today().year + (1 if dt.date.today().month >= 8 else 0)
    jobs = [(f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_schedules/nba_schedule_{yr}.parquet",
             f"{D}/nba_espn/nba_schedule_{yr}.parquet"),
            ("https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv", f"{D}/nfl_games.csv")]
    for url, path in jobs:
        os.makedirs(os.path.dirname(path), exist_ok=True); tmp = path + ".tmp"
        r = subprocess.run(["curl", "-sfL", "-m", "60", "--retry", "2", "-o", tmp, url])
        if r.returncode == 0 and os.path.getsize(tmp) > 1000: os.replace(tmp, path)
        else:
            print(f"warning: could not refresh {os.path.basename(path)}; using the saved copy", file=sys.stderr)
            if os.path.exists(tmp): os.remove(tmp)


def games(start, days):
    """Every NBA and NFL game starting from start (UTC) for days, with tip_utc and codes matching Kalshi parsing."""
    yr = start.year + (1 if start.month >= 8 else 0)
    rows = []
    p = f"{D}/nba_espn/nba_schedule_{yr}.parquet"
    if os.path.exists(p):
        s = pd.read_parquet(p, columns=["date", "home_abbreviation", "away_abbreviation", "status_type_name", "game_id"])
        s["tip_utc"] = pd.to_datetime(s.date, utc=True)
        for r in s.itertuples():
            rows.append(dict(sport="NBA", game_id=r.game_id, away=r.away_abbreviation, home=r.home_abbreviation, tip_utc=r.tip_utc,
                             date=(r.tip_utc - pd.Timedelta(hours=5)).date(), status=r.status_type_name))
    p = f"{D}/nfl_games.csv"
    if os.path.exists(p):
        g = pd.read_csv(p, usecols=["game_id", "gameday", "gametime", "away_team", "home_team", "result"])
        g = g[g.gametime.notna()]
        g["tip_utc"] = pd.to_datetime(g.gameday + " " + g.gametime).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
        for r in g.itertuples():
            rows.append(dict(sport="NFL", game_id=r.game_id, away=r.away_team, home=r.home_team, tip_utc=r.tip_utc,
                             date=pd.Timestamp(r.gameday).date(), status="final" if pd.notna(r.result) else "scheduled"))
    d = pd.DataFrame(rows)
    start = pd.Timestamp(start).tz_convert("UTC") if pd.Timestamp(start).tzinfo else pd.Timestamp(start, tz="UTC")
    return d[(d.tip_utc >= start) & (d.tip_utc < start + pd.Timedelta(days=days))].sort_values(["tip_utc", "sport"]).reset_index(drop=True)


def plan(g, merge_min=60):
    """One pregame run per group of starts that fall within merge_min of the group's first start (both sports together).
    A run at the first start minus 30 minutes covers every game in its group (pregame.py --window covers the rest)."""
    out, cur = [], None
    for t, x in g.groupby("tip_utc"):
        if cur is None or (t - cur["first"]).total_seconds() / 60 > merge_min:
            cur = dict(first=t, last=t, games=[]); out.append(cur)
        cur["last"] = t; cur["games"] += [(r.sport, f"{r.away} at {r.home}", t) for r in x.itertuples()]
    rows = []
    for c in out:
        win = int((c["last"] - c["first"]).total_seconds() / 60) + PRE_MIN + 15
        rows.append(dict(start_utc=c["first"], last_start_utc=c["last"], games=len(c["games"]),
                         sports="+".join(sorted({sp for sp, *_ in c["games"]})), window_min=win,
                         matchups=", ".join(f"{gm} ({t:%H:%M})" for sp, gm, t in c["games"]),
                         pregame_run_utc=c["first"] - pd.Timedelta(minutes=PRE_MIN)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--days", type=int, default=7); ap.add_argument("--from", dest="start")
    ap.add_argument("--no-fetch", action="store_true"); ap.add_argument("--merge", type=int, default=60,
                    help="starts within this many minutes share one pregame run (0 = one run 30 minutes before every start)")
    a = ap.parse_args()
    if not a.no_fetch: fetch()
    start = pd.Timestamp(a.start, tz="UTC") if a.start else pd.Timestamp.now(tz="UTC")
    p = plan(games(start, a.days), a.merge)
    f = lambda t: t.strftime("%a %b %d %H:%M")
    print(f"Start times from {f(start)} UTC for {a.days} days (ESPN NBA schedule, nflverse NFL schedule). All times UTC.\n")
    print("| pregame run | --window | starts | sports | games | matchups (start UTC) |\n|---|---|---|---|---|---|")
    for r in p.itertuples():
        print(f"| {f(r.pregame_run_utc)} | {r.window_min} | {r.start_utc:%H:%M}-{r.last_start_utc:%H:%M} | {r.sports} | {r.games} | {r.matchups} |")
    print(f"\n{len(p)} pregame runs. Halftime runs are set only for games a pregame run lists for halftime: NBA about "
          f"{NBA_HALF_MIN} minutes after tip, NFL about {NFL_HALF_MIN} minutes after kickoff.")


if __name__ == "__main__":
    main()
