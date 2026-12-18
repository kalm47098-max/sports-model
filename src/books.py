"""Sportsbook odds: load, check and match them to Kalshi games, so a bad or missing line never turns into a pick.

data/books_today.csv columns: sport,date,away,home,ml_home,ml_away[,source,retrieved_at]
  - sport NBA or NFL; date = US (Eastern) game date YYYY-MM-DD
  - away/home: team codes (ATL, GS, UTAH, NY ...) or nicknames (Hawks, Warriors); common variants are accepted
  - ml_home/ml_away: American moneylines like -178,149
  - source: where the line came from (e.g. DraftKings via ESPN); retrieved_at: when it was read, UTC, e.g. 2026-12-18 15:45
  One row per game per source. Several sources per game are welcome: the median no-vig chance is used.

Checks on every row: numbers make sense, bookmaker margin 0-12%, not older than 12 hours (when retrieved_at is given),
sources agree within 5 points, and home/away is not flipped compared with Kalshi (a flipped row is dropped, never used).

Run before the review to see which Kalshi games still need a line:
    python3 src/books.py check [--date YYYY-MM-DD]   (uses data/kalshi_today.csv and data/books_today.csv)
Exit code 0 when every game that needs a line has one, 2 when some are still missing.
"""
import datetime as dt, os, re, sys
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_AGE_H = 12
MAX_SOURCE_SPREAD = 0.05
SWAP_GAP = 0.20

NBA_ALIAS = {"SAS": "SA", "NYK": "NY", "NOP": "NO", "GSW": "GS", "UTA": "UTAH", "UTH": "UTAH", "WAS": "WSH", "PHO": "PHX",
             "BRK": "BKN", "BRO": "BKN", "CHO": "CHA", "NOR": "NO", "GOS": "GS", "SAN": "SA", "NWY": "NY"}
NBA_NAMES = {"hawks": "ATL", "celtics": "BOS", "nets": "BKN", "hornets": "CHA", "bulls": "CHI", "cavaliers": "CLE", "cavs": "CLE",
             "mavericks": "DAL", "mavs": "DAL", "nuggets": "DEN", "pistons": "DET", "warriors": "GS", "rockets": "HOU", "pacers": "IND",
             "clippers": "LAC", "lakers": "LAL", "grizzlies": "MEM", "heat": "MIA", "bucks": "MIL", "timberwolves": "MIN", "wolves": "MIN",
             "pelicans": "NO", "knicks": "NY", "thunder": "OKC", "magic": "ORL", "76ers": "PHI", "sixers": "PHI", "suns": "PHX",
             "trail blazers": "POR", "blazers": "POR", "kings": "SAC", "spurs": "SA", "raptors": "TOR", "jazz": "UTAH", "wizards": "WSH"}
NFL_ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS", "LVR": "LV", "OAK": "LV", "GNB": "GB", "KAN": "KC", "NWE": "NE", "NOR": "NO",
             "SFO": "SF", "TAM": "TB", "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU", "SD": "LAC", "STL": "LA"}
NFL_NAMES = {"cardinals": "ARI", "falcons": "ATL", "ravens": "BAL", "bills": "BUF", "panthers": "CAR", "bears": "CHI", "bengals": "CIN",
             "browns": "CLE", "cowboys": "DAL", "broncos": "DEN", "lions": "DET", "packers": "GB", "texans": "HOU", "colts": "IND",
             "jaguars": "JAX", "chiefs": "KC", "chargers": "LAC", "rams": "LA", "raiders": "LV", "dolphins": "MIA", "vikings": "MIN",
             "patriots": "NE", "saints": "NO", "giants": "NYG", "jets": "NYJ", "eagles": "PHI", "steelers": "PIT", "seahawks": "SEA",
             "49ers": "SF", "niners": "SF", "buccaneers": "TB", "bucs": "TB", "titans": "TEN", "commanders": "WAS"}


def team_code(x, sport):
    s = str(x).strip(); up = s.upper()
    alias, names = (NBA_ALIAS, NBA_NAMES) if sport == "NBA" else (NFL_ALIAS, NFL_NAMES)
    if up in alias: return alias[up]
    low = s.lower()
    for nick in sorted(names, key=len, reverse=True):      # "Golden State Warriors", "LA Clippers", "Trail Blazers"
        if re.search(rf"\b{re.escape(nick)}\b", low): return names[nick]
    return up


def implied(ml):
    ml = float(ml)
    if abs(ml) < 100: return np.nan
    return -ml / (-ml + 100) if ml < 0 else 100 / (ml + 100)


def load(path, now=None):
    """Return (good rows with p_home, list of (row text, reason) rejected)."""
    if not os.path.exists(path): return pd.DataFrame(), []
    now = now or dt.datetime.now(dt.timezone.utc)
    b = pd.read_csv(path, dtype=str).fillna("")
    good, bad = [], []
    for _, r in b.iterrows():
        txt = ",".join(str(v) for v in r.values)
        sp = r.get("sport", "").strip().upper()
        if sp not in ("NBA", "NFL"): bad.append((txt, "sport must be NBA or NFL")); continue
        try:
            d = pd.Timestamp(r["date"]).date()
            ih, ia = implied(r["ml_home"]), implied(r["ml_away"])
        except Exception:
            bad.append((txt, "date or moneyline is not a number")); continue
        if np.isnan(ih) or np.isnan(ia): bad.append((txt, "moneyline between -100 and 100")); continue
        vig = ih + ia - 1
        if not (-0.005 <= vig <= 0.12): bad.append((txt, f"bookmaker margin {vig:.1%} is outside 0-12%, likely a typo")); continue
        ra = str(r.get("retrieved_at", "")).strip()
        if ra:
            try:
                t = pd.Timestamp(ra); t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
                age = (now - t.to_pydatetime()).total_seconds() / 3600
                if age > MAX_AGE_H: bad.append((txt, f"line is {age:.0f} hours old (limit {MAX_AGE_H})")); continue
            except Exception:
                bad.append((txt, "retrieved_at is not a date and time")); continue
        good.append(dict(sport=sp, date=d, away=team_code(r["away"], sp), home=team_code(r["home"], sp),
                         p_home=ih / (ih + ia), source=str(r.get("source", "")).strip() or "unnamed", retrieved_at=ra))
    return pd.DataFrame(good), bad


def consensus(good):
    """One line per game: median no-vig home chance across sources, and how far the sources disagree."""
    if good.empty: return good
    g = good.groupby(["sport", "date", "away", "home"]).agg(p_home=("p_home", "median"), lo=("p_home", "min"),
                                                           hi=("p_home", "max"), n=("p_home", "size"),
                                                           sources=("source", lambda s: ", ".join(sorted(set(s))))).reset_index()
    g["spread"] = g.hi - g.lo
    return g


def match(games, cons, kalshi_home_mid=None):
    """games: DataFrame sport,date,away,home (one row per game). Returns games with books_p_home and odds_status columns.
    kalshi_home_mid: optional dict (sport,date,away,home) -> Kalshi mid price for the home team, used to catch flipped rows."""
    out = games.copy(); out["books_p_home"] = np.nan; out["books_sources"] = ""; out["odds_status"] = ""
    for i, r in out.iterrows():
        near = lambda c: c[(c.sport == r.sport) & (pd.to_datetime(c.date).sub(pd.Timestamp(r.date)).abs() <= pd.Timedelta(days=1))] if len(c) else c
        c = near(cons)
        m = c[(c.away == r.away) & (c.home == r.home)] if len(c) else c
        flipped = c[(c.away == r.home) & (c.home == r.away)] if len(c) else c
        if len(m) == 0 and len(flipped):
            out.loc[i, "odds_status"] = "dropped: the odds row lists home and away the other way round from Kalshi"; continue
        if len(m) == 0:
            out.loc[i, "odds_status"] = "no line"; continue
        m = m.iloc[0]
        if m.spread > MAX_SOURCE_SPREAD:
            out.loc[i, "odds_status"] = f"dropped: sources disagree by {m.spread:.0%} ({m.sources})"; continue
        km = (kalshi_home_mid or {}).get((r.sport, pd.Timestamp(r.date).date(), r.away, r.home))
        if km is not None and abs(m.p_home - km) > SWAP_GAP and abs((1 - m.p_home) - km) < abs(m.p_home - km):
            out.loc[i, "odds_status"] = (f"dropped: sportsbooks give the home team {m.p_home:.0%} but Kalshi {km:.0%}; "
                                         "home and away look swapped"); continue
        out.loc[i, "books_p_home"] = round(m.p_home, 3); out.loc[i, "books_sources"] = m.sources
        out.loc[i, "odds_status"] = "ok" + (f" ({int(m.n)} sources)" if m.n > 1 else "")
    return out


def why_missing(game_date, run_date, sport="NBA"):
    if sport == "NBA" and pd.Timestamp(game_date).date() > pd.Timestamp(run_date).date():
        return "not posted yet (NBA lines for the next day usually appear that evening); the next nightly run prices it before tip"
    return "missing: try the next odds source in the README"


def check(kalshi_csv=f"{BASE}/data/kalshi_today.csv", books_csv=f"{BASE}/data/books_today.csv", run_date=None):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from daily import parse_ticker
    run_date = run_date or dt.datetime.now(dt.timezone(dt.timedelta(hours=-5))).date()
    k = pd.read_csv(kalshi_csv)
    rows = [dict(p, ticker=t, bid=b, ask=a) for t, b, a in zip(k.ticker, k.yes_bid, k.yes_ask) if (p := parse_ticker(t))]
    k = pd.DataFrame(rows); k["sport"] = k.sport.str.upper()
    k = k[(pd.to_datetime(k.date) >= pd.Timestamp(run_date)) &
          (pd.to_datetime(k.date) <= pd.Timestamp(run_date) + pd.Timedelta(days=6))]
    games = k[["sport", "date", "away", "home"]].drop_duplicates()
    hm = {(r.sport, r.date, r.away, r.home): (r.bid + r.ask) / 2 for r in k[k.side == k.home].itertuples()}
    good, bad = load(books_csv)
    res = match(games, consensus(good), hm)
    nba_window = pd.to_datetime(res.date) <= pd.Timestamp(run_date) + pd.Timedelta(days=1)
    res = res[(res.sport == "NFL") | nba_window].copy()
    res.loc[res.odds_status == "no line", "odds_status"] = [why_missing(d, run_date, sp) for d, sp in res.loc[res.odds_status == "no line", ["date", "sport"]].values]
    return res.sort_values(["sport", "date"]), bad


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        dd = sys.argv[sys.argv.index("--date") + 1] if "--date" in sys.argv else None
        res, bad = check(run_date=pd.Timestamp(dd).date() if dd else None)
        for txt, why in bad: print(f"REJECTED ROW  {txt}  ->  {why}")
        need = res[~res.odds_status.str.startswith("ok")]
        print(f"{len(res) - len(need)} of {len(res)} Kalshi games have a usable sportsbook line.")
        for r in need.itertuples(): print(f"  {r.sport} {r.date} {r.away} at {r.home}: {r.odds_status}")
        sys.exit(2 if (need.odds_status.str.startswith("missing") | need.odds_status.str.startswith("dropped")).any() or bad else 0)
    print(__doc__)
