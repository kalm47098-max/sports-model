"""Pregame alert check, about 30 minutes before tip or kickoff. Short: no model refit, only two small schedule files.

    python3 src/pregame.py [--window 45] [--now "2026-12-27 20:00"] [--kalshi data/kalshi_today.csv]
                           [--books data/books_today.csv] [--outs data/outs_today.txt] [--games flags|flags_and_warriors|all]

Covers games starting in the next --window minutes. Rule (same as the nightly review): the sportsbooks' no-vig chance
beats the Kalshi ask plus the fee by 3+ points. Which games are reported comes from alerts.txt (or --games).
Inputs carry read times; near tip Kalshi prices must be under 30 minutes old, sportsbook odds under 2 hours, the injury
report under 3 hours, or no alert goes out for that game. Price rows are saved as the nightly review saves them.
The first output line is "ALERTS: <n>" so a scheduled run can stay silent when it is 0. Read only: never trades.
"""
import argparse, datetime as dt, os, re, sys
import numpy as np, pandas as pd

SRC = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SRC)
BASE = os.path.dirname(SRC); D = f"{BASE}/data"
import schedule as sch, freshness as fr, books as bk, price_log as pl
from daily import kalshi_prices, kalshi_fee, BOOK_FLAG, SELL_AT

WARRIORS = {"NBA": {"GS"}}
STARS = {"GS": ["Stephen Curry"]}


def setting(path=f"{BASE}/alerts.txt"):
    if os.path.exists(path):
        for line in open(path):
            m = re.match(r"\s*games:\s*(\w+)", line)
            if m: return m.group(1)
    return "flags_and_warriors"


def star_status(team, outs_lines):
    """For each star of this team: OUT if listed in the injury file, CONFIRMED PLAYING if '+Name', else not listed."""
    out = []
    low = [l.lower() for l in outs_lines]
    for name in STARS.get(team, []):
        n = name.lower()
        if any(l.lstrip("+").split("@")[0].strip() == n and l.startswith("+") for l in low): st = "confirmed playing"
        elif any(l == n for l in low): st = "OUT"
        else: st = "not on the injury list in the file (check the latest report)"
        out.append(f"{name}: {st}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=45); ap.add_argument("--now")
    ap.add_argument("--kalshi", default=f"{D}/kalshi_today.csv"); ap.add_argument("--books", default=f"{D}/books_today.csv")
    ap.add_argument("--outs", default=f"{D}/outs_today.txt"); ap.add_argument("--games", choices=["flags", "flags_and_warriors", "all"])
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args()
    now = pd.Timestamp(a.now, tz="UTC") if a.now else pd.Timestamp.now(tz="UTC")
    mode = a.games or setting()
    if not a.no_fetch: sch.fetch()
    g = sch.games(now, 1)
    g = g[(g.tip_utc >= now) & (g.tip_utc <= now + pd.Timedelta(minutes=a.window))]
    L = []
    if g.empty:
        print("ALERTS: 0\nNo NBA or NFL game starts in the next %d minutes (from %s UTC)." % (a.window, now.strftime("%Y-%m-%d %H:%M")))
        return
    k, ksrc = kalshi_prices(a.kalshi)
    good, rejected = bk.load(a.books)
    gm_in = g.assign(game=g.away + " at " + g.home)[["sport", "date", "away", "home", "game"]]
    hm = {}
    if not k.empty:
        for r in k.itertuples():
            if r.side == r.home: hm[(r.sport.upper(), r.date, r.away, r.home)] = (r.yes_bid + r.yes_ask) / 2
    gm = bk.match(gm_in, bk.consensus(good), hm)
    k_t, k_how = fr.csv_asof(a.kalshi) if not ksrc.startswith("Kalshi public API") else (now.to_pydatetime(), "API, live")
    b_t, b_how = fr.csv_asof(a.books)
    o_t, o_how, o_src = fr.outs_asof(a.outs)
    first_tip = g.tip_utc.min().to_pydatetime()
    stat = {n: fr.status(n, t, first_tip, now.to_pydatetime()) for n, t in
            (("Kalshi prices", k_t), ("Sportsbook odds", b_t), ("Injury report", o_t))}
    outs_lines = [l.strip() for l in open(a.outs)] if os.path.exists(a.outs) else []
    outs_lines = [l for l in outs_lines if l and not l.startswith("#")]
    bt = good.assign(game=good.away + " at " + good.home).groupby("game").retrieved_at.min().to_dict() if good is not None and len(good) else {}
    sheet, alerts, report = [], [], []
    for r in g.itertuples():
        game = f"{r.away} at {r.home}"
        mrow = gm[gm.game == game]
        bp_home = float(mrow.books_p_home.iloc[0]) if len(mrow) and pd.notna(mrow.books_p_home.iloc[0]) else np.nan
        status_txt = mrow.odds_status.iloc[0] if len(mrow) else "no line"
        best = None
        for side, bp in ((r.home, bp_home), (r.away, 1 - bp_home if pd.notna(bp_home) else np.nan)):
            km = k[(k.sport == r.sport.lower()) & (k.home == r.home) & (k.away == r.away) & (k.side == side)] if not k.empty else k
            bid = float(km.yes_bid.iloc[0]) if len(km) else np.nan; ask = float(km.yes_ask.iloc[0]) if len(km) else np.nan
            gap = round(bp - ask - kalshi_fee(ask), 3) if pd.notna(bp) and pd.notna(ask) else np.nan
            sheet.append(dict(sport=r.sport, date=r.date, game=game, team=side, kalshi_bid=bid, kalshi_ask=ask,
                              kalshi_read=fr.fmt(k_t) if pd.notna(ask) else "", books_p=round(bp, 3) if pd.notna(bp) else np.nan,
                              books_sources=mrow.books_sources.iloc[0] if len(mrow) else "", books_read=bt.get(game, ""),
                              model=np.nan, tip_utc=r.tip_utc))
            if pd.notna(gap) and (best is None or gap > best[3]): best = (side, bp, ask, gap)
        stale = [n for n, (st_, *_) in stat.items() if st_ != "fresh"]
        flag = best is not None and best[3] >= BOOK_FLAG and not ({"Kalshi prices", "Sportsbook odds"} & set(stale))
        warriors = r.home in WARRIORS.get(r.sport, set()) or r.away in WARRIORS.get(r.sport, set())
        show = mode == "all" or flag or (mode == "flags_and_warriors" and warriors)
        line = f"{r.sport} {game}, starts {r.tip_utc:%H:%M} UTC ({r.tip_utc.tz_convert('Asia/Kolkata'):%I:%M %p} IST): "
        if best is None:
            line += f"no pick (missing {'sportsbook line' if pd.isna(bp_home) else 'Kalshi price'}: {status_txt})"
        else:
            side, bp, ask, gap = best
            line += (f"{'ALERT: buy ' + side if flag else 'no pick'}; sportsbooks {bp:.1%} (read {bt.get(game, '?')}), "
                     f"Kalshi ask {ask*100:.0f}c (read {fr.fmt(k_t)}), gap after fee {gap*100:+.1f} pts")
            if flag: line += f"; buy at or below {int(round((bp - BOOK_FLAG - kalshi_fee(ask)) * 100))}c, sell target {int(SELL_AT*100)}c"
            elif best[3] >= BOOK_FLAG: line += f"; not sent because {', '.join(stale)} too old"
            else: line += f" (the bar is +{int(BOOK_FLAG*100)}, so {(BOOK_FLAG - gap)*100:.1f} pts short)"
        news = [s for t in (r.home, r.away) for s in star_status(t, outs_lines)]
        if news: line += "; " + "; ".join(news)
        if "Injury report" in stale and (flag or warriors): line += "; injury report too old: check late news before acting"
        if show: (alerts if flag or warriors else report).append(line)
        else: report.append(line)
    print(f"ALERTS: {len(alerts)}  (setting: {mode})")
    for x in alerts: print("- " + x)
    print(f"\nInputs: Kalshi {stat['Kalshi prices'][0]} (read {fr.fmt(k_t)}), sportsbooks {stat['Sportsbook odds'][0]} "
          f"(read {fr.fmt(b_t)}), injury report {stat['Injury report'][0]} (read {fr.fmt(o_t)}{'; ' + o_src if o_src else ''}).")
    if report:
        print("\nOther games in the window (not alerts):"); [print("- " + x) for x in report]
    half = [x.split(",")[0].split(" starts")[0] for x in alerts]
    if half:
        print("\nHalftime check wanted for: " + "; ".join(half) +
              f" (NBA about {sch.NBA_HALF_MIN} min after tip, NFL about {sch.NFL_HALF_MIN} min after kickoff).")
    rows = pl.rows_from_sheet(pd.DataFrame(sheet), now.to_pydatetime(), ksrc)
    pl.add(rows, f"{BASE}/reports/price_log.csv")
    print("\n" + pl.to_block(rows))


if __name__ == "__main__":
    main()
