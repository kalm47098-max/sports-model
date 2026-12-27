"""Halftime alert check for one game. Read only: never trades.

    python3 src/halftime.py --sport NBA --game "MIN at GS" --score "MIN 55 GS 50 HALF" --score-time "2026-12-28 02:42"
        --kalshi "GS 40,41" --kalshi-time "2026-12-28 02:43" --pregame 0.42 [--now "..."]

--score must say HALF (or Q2 0:00) and the page it came from must show the game at halftime. --pregame is the home team's
sportsbook chance before the game (the pregame check prints it). --kalshi is one team's yes bid,ask in cents.
Hard gates, or no alert goes out (output starts "HALFTIME ALERT: none" with the reason):
  - the score must be read at halftime and no more than 10 minutes ago (the score doesn't change during halftime);
  - the Kalshi price must be no more than 3 minutes old;
  - every read time must be given.
NBA uses the in-game model (data/live_model.json). NFL uses a simple estimate: final margin ~ normal, mean = current margin
+ half of the pregame expected margin, sd 13.5 points times the square root of the time left.
"""
import argparse, json, math, os, re, sys
import numpy as np, pandas as pd

SRC = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(SRC); sys.path.insert(0, SRC)
SCORE_MAX_MIN, PRICE_MAX_MIN, SELL_AT, NFL_SD = 10, 3, 0.85, 13.5
fee = lambda p: math.ceil(round(7 * p * (1 - p), 6)) / 100
Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))


def ts(x): t = pd.Timestamp(x.replace(" UTC", "")); return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def main():
    ap = argparse.ArgumentParser()
    for k in ("--sport", "--game", "--score", "--score-time", "--kalshi", "--kalshi-time", "--now"): ap.add_argument(k)
    ap.add_argument("--pregame", type=float)
    a = ap.parse_args()
    now = ts(a.now) if a.now else pd.Timestamp.now(tz="UTC")
    away, home = [x.strip().upper() for x in a.game.split(" at ")]
    sport = (a.sport or "NBA").upper()
    why = []
    m = re.match(r"\s*(\w+)\s+(\d+)\s+(\w+)\s+(\d+)\s+(HALF|HALFTIME|Q2\s+0:00)\s*$", a.score or "", re.I)
    if not m: why.append('the score must look like "MIN 55 GS 50 HALF" and show halftime')
    elif (m.group(1).upper(), m.group(3).upper()) != (away, home): why.append("the score's teams don't match the game")
    if not a.score_time: why.append("no read time for the score")
    elif (now - ts(a.score_time)).total_seconds() / 60 > SCORE_MAX_MIN:
        why.append(f"the score was read {(now - ts(a.score_time)).total_seconds()/60:.0f} minutes ago (limit {SCORE_MAX_MIN})")
    k = re.match(r"\s*([A-Za-z]+)\s+(\d+)\s*,\s*(\d+)\s*$", a.kalshi or "")
    if not k or k.group(1).upper() not in (home, away): why.append(f'the Kalshi price must name a team, like "{home} 40,41"')
    if not a.kalshi_time: why.append("no read time for the Kalshi price")
    elif (now - ts(a.kalshi_time)).total_seconds() / 60 > PRICE_MAX_MIN:
        why.append(f"the Kalshi price was read {(now - ts(a.kalshi_time)).total_seconds()/60:.0f} minutes ago (limit {PRICE_MAX_MIN})")
    if a.pregame is None: why.append("no pregame chance given")
    if why:
        print("HALFTIME ALERT: none\nNot sent because " + "; ".join(why) + ".")
        return
    a_s, h_s = int(m.group(2)), int(m.group(4)); margin = h_s - a_s
    if sport == "NBA":
        from live_model import features
        mj = json.load(open(f"{BASE}/data/live_model.json"))
        p = float(1 / (1 + np.exp(-(features([margin], [1440], [a.pregame], [0]) @ np.array(mj["coef"]) + mj["intercept"])))[0])
        how = "in-game model"
    else:
        from statistics import NormalDist
        exp = NFL_SD * NormalDist().inv_cdf(min(max(a.pregame, 0.01), 0.99))   # pregame expected home margin
        p = Phi((margin + 0.5 * exp) / (NFL_SD * math.sqrt(0.5))); how = "simple estimate"
    b, s_ = int(k.group(2)) / 100, int(k.group(3)) / 100
    hb, ha = (b, s_) if k.group(1).upper() == home else (1 - s_, 1 - b)
    e_home = p - ha - fee(ha); e_away = (1 - p) - (1 - hb) - fee(1 - hb)
    side, edge, ask = (home, e_home, ha) if e_home >= e_away else (away, e_away, 1 - hb)
    lines = [f"{sport} {away} {a_s} at {home} {h_s}, halftime (score read {ts(a.score_time):%H:%M} UTC; Kalshi read {ts(a.kalshi_time):%H:%M} UTC)",
             f"Chance ({how}): {home} {p:.0%}, {away} {1-p:.0%}; pregame {home} {a.pregame:.0%}",
             f"Kalshi {home}: bid {hb*100:.0f}c / ask {ha*100:.0f}c; {away}: bid {(1-ha)*100:.0f}c / ask {(1-hb)*100:.0f}c"]
    sells = [t for t, bid in ((home, hb), (away, 1 - ha)) if bid >= SELL_AT]
    if sells: lines.append(f"Sell target reached: {', '.join(sells)} bid at or above {int(SELL_AT*100)}c. If you hold it, this is the time to sell.")
    if edge >= 0.03:
        lines.insert(0, f"HALFTIME ALERT: {side} looks cheap, {edge*100:+.1f} pts after fee at {ask*100:.0f}c (a prompt to look, not a sure bet)")
    else:
        lines.insert(0, "HALFTIME ALERT: " + ("sell target" if sells else "none") + f" (best gap {edge*100:+.1f} pts after fee)")
    lines.append("In-game backtests (31 games, Dec 2026) found no reliable profit from such gaps.")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
