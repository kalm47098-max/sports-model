"""Live NBA tracker: score, time left, the in-game model's win chance, Kalshi bid/ask, and edge after the fee.

Read only. Never signs in to Kalshi and never trades.

    python3 src/live.py --game "LAL at MIN" [--date 2026-12-18]
        [--score "LAL 66 MIN 60 Q3 10:21" --score-time "2026-12-19 02:25"]
        [--kalshi "MIN 29,30" --kalshi-time "2026-12-19 02:25"]  (one team's yes bid,ask in cents, team named)
        [--pregame 0.52]                                          (home team's chance before tip)
        [--watch 120 --alert-at 0.10]   repeat every 120 seconds until the game ends; print ALERT when a side's edge
                                        after the fee reaches 10 points on fresh data (needs direct access to both APIs,
                                        for example on your own computer)

Score and price are read straight from ESPN's and Kalshi's public APIs when this machine can reach them. When it can't,
pass them in (read them with a web-fetch tool) together with the time they were read; anything older than 3 minutes is
called stale and no edge is shown. The pregame chance defaults to Kalshi's last pre-tip price if given, else today's
review sheet (sportsbooks first, then the model). Every check is appended to reports/live_log.csv.
"""
import argparse, datetime as dt, json, os, re, sys, urllib.request
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from live_model import features, BASE

MAX_AGE_MIN = 3
E2K = {"GS": "GSW", "NY": "NYK", "SA": "SAS", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS"}
MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
fee = lambda p: np.ceil(round(7 * p * (1 - p), 6)) / 100
now = lambda: dt.datetime.now(dt.timezone.utc)


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "sports-model"}), timeout=15) as r:
        return json.load(r)


def age_min(t):
    t = pd.Timestamp(t); t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return (now() - t.to_pydatetime()).total_seconds() / 60


def clock_to_secs(period, clock):
    m, s = (clock.split(":") + ["0"])[:2]
    left_in_q = int(m) * 60 + float(s)
    return 0 if period > 4 else (4 - period) * 720 + left_in_q


def espn_score(date, away, home):
    d = get_json(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={date:%Y%m%d}")
    for e in d.get("events", []):
        c = e["competitions"][0]; t = {x["homeAway"]: x for x in c["competitors"]}
        if t["home"]["team"]["abbreviation"] == home and t["away"]["team"]["abbreviation"] == away:
            st = c["status"]; poss = c.get("situation", {}).get("possession")
            p = 1 if poss == t["home"]["team"]["id"] else -1 if poss == t["away"]["team"]["id"] else 0
            return dict(away_score=int(t["away"]["score"]), home_score=int(t["home"]["score"]), period=int(st["period"]),
                        clock=st["displayClock"], state=st["type"]["state"], poss=p, source="ESPN scoreboard API (live)", age=0.0)
    raise LookupError("game not on ESPN's scoreboard")


def kalshi_price(date, away, home):
    ev = f"KXNBAGAME-{date:%y}{MON[date.month-1]}{date:%d}{E2K.get(away, away)}{E2K.get(home, home)}"
    d = get_json(f"https://external-api.kalshi.com/trade-api/v2/markets?event_ticker={ev}")
    for m in d.get("markets", []):
        if m["ticker"].endswith("-" + E2K.get(home, home)):
            tr = get_json(f"https://external-api.kalshi.com/trade-api/v2/markets/trades?ticker={m['ticker']}&limit=1").get("trades", [])
            last = age_min(tr[0]["created_time"]) if tr else None
            return dict(bid=float(m["yes_bid_dollars"]), ask=float(m["yes_ask_dollars"]), source="Kalshi public API (live)",
                        age=0.0, last_trade_min=last)
    raise LookupError("no Kalshi market " + ev)


def parse_score(s, away, home):
    m = re.match(r"\s*(\w+)\s+(\d+)\s+(\w+)\s+(\d+)\s+(?:Q|OT)?(\d)\s+(\d+:\d+(?:\.\d)?)", s, re.I)
    if not m: raise ValueError('score should look like "LAL 66 MIN 60 Q3 10:21"')
    a, a_s, h, h_s, q, clk = m.groups()
    if (a.upper(), h.upper()) != (away, home): raise ValueError(f"score teams {a} {h} don't match {away} at {home}")
    return dict(away_score=int(a_s), home_score=int(h_s), period=int(q) + (4 if s.upper().count("OT") else 0), clock=clk,
                state="in", poss=0)


def pregame_default(date, game, home):
    f = f"{BASE}/reports/daily/{date}.csv"
    if not os.path.exists(f): return None, "none"
    d = pd.read_csv(f); r = d[(d.game == game) & (d.team == home)]
    if r.empty: return None, "none"
    r = r.iloc[0]
    made = dt.datetime.fromtimestamp(os.path.getmtime(f), dt.timezone.utc)
    if pd.notna(r.get("books_p")): return float(r.books_p), f"sportsbooks, review sheet made {made:%Y-%m-%d %H:%M} UTC"
    return float(r.model), f"pregame model, review sheet made {made:%Y-%m-%d %H:%M} UTC"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True); ap.add_argument("--date")
    ap.add_argument("--score"); ap.add_argument("--score-time")
    ap.add_argument("--kalshi"); ap.add_argument("--kalshi-time")
    ap.add_argument("--pregame", type=float)
    ap.add_argument("--watch", type=int, default=0); ap.add_argument("--alert-at", type=float, default=0.10)
    a = ap.parse_args()
    if a.watch:
        import time
        while True:
            row = check(a)
            if row.get("state") == "post": break
            time.sleep(max(30, a.watch))
        return
    check(a)


def check(a):
    away, home = [x.strip().upper() for x in a.game.split(" at ")]
    date = pd.Timestamp(a.date).date() if a.date else (now() - dt.timedelta(hours=5)).date()   # US date of the game
    notes = []

    try: sc = espn_score(date, away, home)
    except Exception as e:
        if not a.score: sys.exit(f"Can't read the live score from ESPN here ({type(e).__name__}). Pass --score and --score-time.")
        sc = parse_score(a.score, away, home)
        sc["age"] = age_min(a.score_time) if a.score_time else None
        sc["source"] = "score given by hand" + (f", read {sc['age']:.0f} min ago" if sc["age"] is not None else ", read time unknown")
    try: kp = kalshi_price(date, away, home)
    except Exception as e:
        if not a.kalshi: kp = None; notes.append(f"Kalshi price not available here ({type(e).__name__}); pass --kalshi and --kalshi-time.")
        else:
            m = re.match(r"\s*([A-Za-z]+)\s+(\d+)\s*,\s*(\d+)\s*$", a.kalshi)
            if not m or m.group(1).upper() not in (home, away):
                sys.exit(f'--kalshi should name the team, like "{home} 29,30"')
            b, k = int(m.group(2)) / 100, int(m.group(3)) / 100
            if m.group(1).upper() == away: b, k = 1 - k, 1 - b         # turn the away team's price into the home team's
            kp = dict(bid=b, ask=k, age=age_min(a.kalshi_time) if a.kalshi_time else None, last_trade_min=None)
            kp["source"] = "price given by hand" + (f", read {kp['age']:.0f} min ago" if kp["age"] is not None else ", read time unknown")

    pre, pre_src = (a.pregame, "given") if a.pregame is not None else pregame_default(date, f"{away} at {home}", home)
    if pre is None: pre, pre_src = 0.5, "unknown, so 50% was used (pass --pregame)"; notes.append("Pregame chance unknown; early-game numbers are rough.")

    secs = clock_to_secs(sc["period"], sc["clock"])
    margin = sc["home_score"] - sc["away_score"]
    p = float(1 / (1 + np.exp(-(features([margin], [secs], [pre], [sc["poss"]]) @ np.array(json.load(open(f"{BASE}/data/live_model.json"))["coef"])
                                + json.load(open(f"{BASE}/data/live_model.json"))["intercept"])))[0])
    if sc["state"] == "post": p = float(margin > 0)

    stale_score = sc.get("age") is None or sc["age"] > MAX_AGE_MIN
    stale_price = kp is None or kp.get("age") is None or kp["age"] > MAX_AGE_MIN
    print(f"{away} {sc['away_score']} at {home} {sc['home_score']}, {'OT' if sc['period'] > 4 else 'Q' + str(sc['period'])} {sc['clock']}"
          f"  ({sc['source']}{' - STALE' if stale_score else ''})")
    print(f"Model: {home} {p:.0%}, {away} {1-p:.0%}  (pregame {home} {pre:.0%}: {pre_src})")
    row = dict(checked_at=now().strftime("%Y-%m-%d %H:%M:%S"), game=f"{away} at {home}", date=str(date), period=sc["period"],
               clock=sc["clock"], away_score=sc["away_score"], home_score=sc["home_score"], model_home=round(p, 3), pregame_home=pre)
    if kp:
        bid, ask = kp["bid"], kp["ask"]
        e_home = p - ask - fee(ask); e_away = (1 - p) - (1 - bid) - fee(1 - bid)
        print(f"Kalshi {home}: bid {bid*100:.0f}c / ask {ask*100:.0f}c  ({kp['source']}{' - STALE' if stale_price else ''})")
        if kp.get("last_trade_min") is not None and kp["last_trade_min"] > 5: notes.append(f"Last Kalshi trade was {kp['last_trade_min']:.0f} min ago.")
        if abs(p - (bid + ask) / 2) > 0.30: notes.append("Model and Kalshi differ by 30+ points: one of the two readings is probably out of date.")
        if stale_score or stale_price:
            print("Edge: not shown, because the score or the price is older than 3 minutes (or its read time is unknown).")
        else:
            print(f"Edge after fee: buy {home} at {ask*100:.0f}c -> {e_home*100:+.1f} pts;  buy {away} at {(1-bid)*100:.0f}c -> {e_away*100:+.1f} pts")
        row.update(kalshi_bid=bid, kalshi_ask=ask, edge_home=round(e_home, 3), edge_away=round(e_away, 3),
                   stale=int(stale_score or stale_price))
        best = max(e_home, e_away)
        if a.watch and not (stale_score or stale_price) and best >= a.alert_at:
            print(f"ALERT: buy {home if e_home >= e_away else away}, edge {best*100:.1f} pts after fee")
    row["state"] = sc["state"]
    for n in notes: print("Note:", n)
    print("Backtest (31 games, Dec 2026): gaps like these did not show a reliable profit; treat any gap as a prompt to look, not a sure bet.")
    log = f"{BASE}/reports/live_log.csv"
    pd.DataFrame([row]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
    return row


if __name__ == "__main__":
    main()
