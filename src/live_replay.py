"""Replay the live tracker on past games at fixed check intervals, as if it had been watching.

Kalshi prices: data/kalshi_candles_2min/<TICKER>.csv (ts,bid,ask in cents) from Kalshi's public candlesticks endpoint.
The ticker's side may be either team. Game state: ESPN play-by-play (data/nba_pbp), matched by wall-clock time.
Pregame chance = Kalshi mid just before tip. Writes reports/nba_live_replay.md.
Run: python3 src/live_replay.py
"""
import glob, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from live_backtest import model, fee, K2E
from live_model import BASE

D, R = f"{BASE}/data", f"{BASE}/reports"


def game_frames(lag=0):
    pm = model()
    pbp = pd.read_parquet(f"{D}/nba_pbp/play_by_play_2027.parquet",
                          columns=["game_date", "home_team_abbrev", "away_team_abbrev", "home_score", "away_score",
                                   "end_game_seconds_remaining", "period_number", "clock_display_value", "offense_team_id",
                                   "home_team_id", "away_team_id", "wallclock", "sequence_number"])
    pbp["w"] = pd.to_datetime(pbp.wallclock, utc=True, errors="coerce")
    pbp = pbp.dropna(subset=["w", "end_game_seconds_remaining", "home_score"]).sort_values("w")
    out = {}
    for f in sorted(glob.glob(f"{D}/kalshi_candles_2min/*.csv")):
        t = os.path.basename(f)[:-4]
        m = re.match(r"KXNBAGAME-(\d\d)DEC(\d\d)([A-Z]+)-([A-Z]+)$", t)
        pair, side = m.group(3), m.group(4)
        for i in range(2, 5):
            if K2E.get(pair[:i], pair[:i]) and len(pair) - i in (2, 3, 4):
                away_k, home_k = pair[:i], pair[i:]
                g = pbp[(pbp.away_team_abbrev == K2E.get(away_k, away_k)) & (pbp.home_team_abbrev == K2E.get(home_k, home_k)) &
                        (pd.to_datetime(pbp.game_date) == pd.Timestamp(f"2026-12-{m.group(2)}"))]
                if len(g): break
        away, home = K2E.get(away_k, away_k), K2E.get(home_k, home_k)
        c = pd.read_csv(f); c["w"] = pd.to_datetime(c.ts, unit="s", utc=True)
        if side == away_k:                                   # turn the away team's price into the home team's
            c["bid"], c["ask"] = 100 - c.ask, 100 - c.bid
        tip, end = g.w.min(), g.w.max()
        pre = float(((c[c.w <= tip].bid + c[c.w <= tip].ask) / 200).iloc[-1])
        last = g.sort_values("sequence_number").iloc[-1]; won = int(last.home_score > last.away_score)
        c = c[(c.w > tip) & (c.w <= end) & (c.bid > 0) & (c.ask < 100)]
        st = pd.merge_asof(c.assign(wl=c.w - pd.Timedelta(seconds=lag)).sort_values("wl"), g, left_on="wl", right_on="w",
                           direction="backward", suffixes=("", "_p"))
        secs = st.end_game_seconds_remaining.clip(lower=0).where(st.period_number <= 4, 0)
        poss = np.where(st.offense_team_id == st.home_team_id, 1, np.where(st.offense_team_id == st.away_team_id, -1, 0))
        st["p"] = pm(st.home_score - st.away_score, secs, pre, poss)
        st["bid"] /= 100; st["ask"] /= 100
        st["e_home"] = st.p - st.ask - fee(st.ask); st["e_away"] = (1 - st.p) - (1 - st.bid) - fee(1 - st.bid)
        st["secs"] = secs
        out[f"{away} at {home}"] = dict(df=st, home=home, away=away, won=won, pre=pre,
                                        final=f"{away} {int(last.away_score)}, {home} {int(last.home_score)}")
    return out


def simulate(G, thr=0.10, persist=1, min_secs=0, sell_at=None):
    res = []
    for name, x in G.items():
        d = x["df"].reset_index(drop=True)
        for side in ("home", "away"):
            ok = (d[f"e_{side}"] >= thr) & (d.secs >= min_secs)
            run = ok.astype(int).groupby((~ok).cumsum()).cumsum()
            hit = np.where(run >= persist)[0]
            if len(hit) == 0: continue
            i = hit[0]; price = float(d.ask[i] if side == "home" else 1 - d.bid[i])
            team = x[side]; win = x["won"] if side == "home" else 1 - x["won"]
            pay = win; how = "held to the end"
            if sell_at:
                later = d.iloc[i + 1:]; val = later.bid if side == "home" else 1 - later.ask
                if (val >= sell_at).any(): pay = sell_at; how = f"sold at {int(sell_at*100)}c"
            q = int(d.period_number[i]); clk = d.clock_display_value[i]
            res.append(dict(game=name, team=team, when=f"Q{q} {clk}", score=f"{x['away']} {int(d.away_score[i])}-{int(d.home_score[i])} {x['home']}",
                            model=float(d.p[i] if side == "home" else 1 - d.p[i]), price=price, edge=float(d[f"e_{side}"][i]),
                            won=win, how=how, pnl=pay - price - fee(price)))
    return pd.DataFrame(res)


def main():
    G = game_frames(0); G60 = game_frames(60)
    L = ["# Live tracker replayed on the last 4 games (checks every 2 minutes from tip)\n",
         "Pregame chance = Kalshi's price just before tip. An alert is a side whose model chance beats the Kalshi ask plus fee by 10+ points.\n"]
    for name, x in G.items():
        d = x["df"]
        L.append(f"## {name} (final: {x['final']})\n")
        L.append(f"- {len(d)} checks. Model picked the eventual winner at {((d.p > .5) == x['won']).mean():.0%} of checks, "
                 f"Kalshi at {(((d.bid + d.ask) / 2 > .5) == x['won']).mean():.0%}. Largest gap: {(d.p - (d.bid + d.ask) / 2).abs().max():.0%}.")
        a = d[(d.e_home >= .10) | (d.e_away >= .10)]
        L.append(f"- Checks with a 10+ point alert: {len(a)}\n")
    for nm, kw, g in [("Tracker as built (10 points, first alert, hold)", dict(thr=.10), G),
                      ("Same, with the 85c sell target", dict(thr=.10, sell_at=.85), G),
                      ("Same, score feed 1 minute late", dict(thr=.10), G60),
                      ("Gap must last two checks in a row", dict(thr=.10, persist=2), G),
                      ("15 points, no alerts in the last 6 minutes", dict(thr=.15, min_secs=360), G)]:
        t = simulate(g, **kw)
        L.append(f"## {nm}\n")
        if t.empty: L.append("No alerts.\n"); continue
        L.append("| game | buy | when | score | model | price | edge | won | result | profit per $1 |\n|---|---|---|---|---|---|---|---|---|---|")
        for r in t.itertuples():
            L.append(f"| {r.game} | {r.team} | {r.when} | {r.score} | {r.model:.0%} | {r.price*100:.0f}c | {r.edge*100:+.0f} | {'yes' if r.won else 'no'} | {r.how} | {r.pnl:+.2f} |")
        L.append(f"\nTotal: {len(t)} alerts, {int(t.won.sum())} won, profit {t.pnl.sum():+.2f} per $1 contract each.\n")
    open(f"{R}/nba_live_replay.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
