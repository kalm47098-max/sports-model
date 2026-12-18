"""Download every data file the model needs from public GitHub sources (no sign-in).

    python3 src/fetch_data.py            # fetch only files that are missing (first run is about 70 MB)
    python3 src/fetch_data.py --current  # also re-download the current season's files (daily.py does this too)

Sources: sportsdataverse (ESPN NBA schedules and player box scores), nflverse (NFL games, injuries,
player stats), kyleskom/NBA-Machine-Learning-Sports-Betting (historical NBA moneylines).
"""
import datetime as dt, os, subprocess, sys
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{BASE}/data"
SDV = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
NV = "https://github.com/nflverse/nflverse-data/releases/download"

def jobs(research=False):
    t = dt.date.today()
    nba_last = t.year + (1 if t.month >= 8 else 0); nfl_last = t.year if t.month >= 3 else t.year - 1
    j = [("https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv", "nfl_games.csv", True),
         ("https://raw.githubusercontent.com/kyleskom/NBA-Machine-Learning-Sports-Betting/master/Data/OddsData.sqlite", "nba_odds_kyleskom.sqlite", False)]
    for y in range(2004, nba_last + 1):
        j.append((f"{SDV}/espn_nba_schedules/nba_schedule_{y}.parquet", f"nba_espn/nba_schedule_{y}.parquet", y == nba_last))
    for y in range(2005, nba_last + 1):
        j.append((f"{SDV}/espn_nba_player_boxscores/player_box_{y}.parquet", f"nba_espn_player/player_box_{y}.parquet", y == nba_last))
    for y in range(2001, nfl_last + 1):
        j.append((f"{NV}/stats_player/stats_player_week_{y}.parquet", f"nfl_extra/stats_player_week_{y}.parquet", y == nfl_last))
    for y in range(2009, nfl_last + 1):
        j.append((f"{NV}/injuries/injuries_{y}.parquet", f"nfl_extra/injuries_{y}.parquet", y == nfl_last))
    if research:  # only for src/research_*.py: team box scores and three seasons of play-by-play (about 90 MB)
        for y in range(2008, nba_last + 1):
            j.append((f"{SDV}/espn_nba_team_boxscores/team_box_{y}.parquet", f"nba_espn_team/team_box_{y}.parquet", y == nba_last))
        for y in range(2024, nba_last + 1):
            j.append((f"{SDV}/espn_nba_pbp/play_by_play_{y}.parquet", f"nba_pbp/play_by_play_{y}.parquet", y == nba_last))
    return j

def main(current=False, research=False):
    bad = 0
    for url, rel, cur in jobs(research):
        path = f"{D}/{rel}"
        if os.path.exists(path) and not (current and cur):
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True); tmp = path + ".tmp"
        r = subprocess.run(["curl", "-sfL", "-m", "180", "--retry", "2", "-o", tmp, url])
        if r.returncode == 0 and os.path.getsize(tmp) > 1000:
            os.replace(tmp, path); print("got", rel)
        else:
            bad += 1; print("warning: could not download", rel, file=sys.stderr)
            if os.path.exists(tmp): os.remove(tmp)
    return bad

if __name__ == "__main__":
    sys.exit(1 if main("--current" in sys.argv, "--research" in sys.argv) > 3 else 0)
