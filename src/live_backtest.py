"""Backtest the in-game model against real Kalshi in-game prices.

Kalshi minute candles for settled NBA games go in data/kalshi_candles/<TICKER>.csv (ts,bid,ask in cents; the TICKER's
side is the home team). They come from Kalshi's public, no-login candlesticks endpoint:
https://external-api.kalshi.com/trade-api/v2/series/KXNBAGAME/markets/<TICKER>/candlesticks?start_ts=..&end_ts=..&period_interval=1
Game state comes from the ESPN play-by-play (data/nba_pbp), matched by each play's wall-clock time.
Pregame chance = Kalshi's mid price just before tip. Writes reports/nba_live_backtest.md.
Run: python3 src/live_backtest.py
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from live_model import features, BASE

D, R = f"{BASE}/data", f"{BASE}/reports"
K2E = {"GSW": "GS", "NYK": "NY", "SAS": "SA", "NOP": "NO", "UTA": "UTAH", "WAS": "WSH"}
fee = lambda p: np.ceil(np.round(7 * p * (1 - p), 6)) / 100           # cents -> dollars, rounded up


def model():
    m = json.load(open(f"{D}/live_model.json")); c = np.array(m["coef"]); b = m["intercept"]
    return lambda margin, secs, pre, poss: 1 / (1 + np.exp(-(features(margin, secs, pre, poss) @ c + b)))


def snapshots(lag=0):
    pm = model()
    pbp = pd.concat([pd.read_parquet(f, columns=["game_id", "game_date", "home_team_abbrev", "away_team_abbrev", "home_score",
                                                "away_score", "end_game_seconds_remaining", "period_number", "offense_team_id",
                                                "home_team_id", "away_team_id", "wallclock", "sequence_number"])
                     for f in glob.glob(f"{D}/nba_pbp/play_by_play_202[67].parquet")])
    pbp["w"] = pd.to_datetime(pbp.wallclock, utc=True, errors="coerce")
    pbp = pbp.dropna(subset=["w", "end_game_seconds_remaining"]).sort_values("w")
    rows = []
    for f in sorted(glob.glob(f"{D}/kalshi_candles/*.csv")):
        t = os.path.basename(f)[:-4]
        m = re.match(r"KXNBAGAME-(\d\d)([A-Z]{3})(\d\d)([A-Z]+)-([A-Z]+)$", t)
        home_k = m.group(5); pair = m.group(4); away_k = pair[:-len(home_k)]
        home, away = K2E.get(home_k, home_k), K2E.get(away_k, away_k)
        g = pbp[(pbp.home_team_abbrev == home) & (pbp.away_team_abbrev == away) &
                (pd.to_datetime(pbp.game_date) == pd.Timestamp(2000 + int(m.group(1)), 12 if m.group(2) == "DEC" else 1, int(m.group(3))))]
        if g.empty: print("no play-by-play for", t); continue
        c = pd.read_csv(f).dropna(); c = c[(c.bid > 0) | (c.ask < 100)]
        c["w"] = pd.to_datetime(c.ts, unit="s", utc=True)
        tip, end = g.w.min(), g.w.max()
        pre_rows = c[c.w <= tip]
        if pre_rows.empty: print("no pre-tip price for", t); continue
        pre = ((pre_rows.bid.iloc[-1] + pre_rows.ask.iloc[-1]) / 200)
        won = int(g.sort_values("sequence_number").iloc[-1].home_score > g.sort_values("sequence_number").iloc[-1].away_score)
        c = c[(c.w > tip) & (c.w < end)]
        st = pd.merge_asof(c.assign(wl=c.w - pd.Timedelta(seconds=lag)).sort_values("wl"), g.sort_values("w"),
                           left_on="wl", right_on="w", direction="backward", suffixes=("", "_p"))
        secs = st.end_game_seconds_remaining.clip(lower=0).where(st.period_number <= 4, 0)
        poss = np.where(st.offense_team_id == st.home_team_id, 1, np.where(st.offense_team_id == st.away_team_id, -1, 0))
        st = st.dropna(subset=["home_score", "away_score"]); secs = secs.loc[st.index]; poss = poss[st.index.values] if False else np.where(st.offense_team_id == st.home_team_id, 1, np.where(st.offense_team_id == st.away_team_id, -1, 0))
        st["p_model"] = pm(st.home_score - st.away_score, secs, pre, poss)
        st["mid"] = (st.bid + st.ask) / 200; st["bid_d"] = st.bid / 100; st["ask_d"] = st.ask / 100
        st["won"] = won; st["game"] = t; st["secs"] = secs; st["margin"] = st.home_score - st.away_score; st["pre"] = pre
        rows.append(st[["game", "w", "secs", "margin", "pre", "p_model", "mid", "bid_d", "ask_d", "won"]])
    return pd.concat(rows)


def trades(s, thr, sell_at=None):
    out = []
    for gname, g in s.groupby("game"):
        g = g.sort_values("w")
        buy_home = g.p_model - g.ask_d - fee(g.ask_d)
        buy_away = (1 - g.p_model) - (1 - g.bid_d) - fee(1 - g.bid_d)
        for side, edge, price in (("home", buy_home, g.ask_d), ("away", buy_away, 1 - g.bid_d)):
            hit = np.where((edge >= thr) & (price > 0.05) & (price < 0.95))[0]
            if len(hit) == 0: continue
            i = hit[0]; p = float(price.iloc[i]); win = g.won.iloc[0] if side == "home" else 1 - g.won.iloc[0]
            payoff = win
            if sell_at is not None:
                later = g.iloc[i + 1:]; val = later.bid_d if side == "home" else 1 - later.ask_d
                if (val >= sell_at).any(): payoff = sell_at
            out.append(dict(game=gname, side=side, price=p, model=float(g.p_model.iloc[i]) if side == "home" else 1 - float(g.p_model.iloc[i]),
                            secs=float(g.secs.iloc[i]), pnl=payoff - p - fee(p)))
            break                                  # at most one trade per game
    return pd.DataFrame(out)


def main():
    lines = ["# In-game model vs Kalshi's in-game price (NBA)\n"]
    for lag in (0, 60):
        s = snapshots(lag)
        s = s[(s.mid > 0.02) & (s.mid < 0.98)]
        n = s.game.nunique()
        lines.append(f"## Score feed {'up to the minute' if lag == 0 else 'one minute behind'} ({n} games, {len(s):,} minute snapshots)\n")
        lines.append(f"- Log loss, model: {log_loss(s.won, s.p_model.clip(1e-4, 1-1e-4)):.4f}; Kalshi mid price: {log_loss(s.won, s.mid):.4f} (lower is better)")
        lines.append(f"- Average gap between model and Kalshi: {(s.p_model - s.mid).abs().mean():.1%}; gaps of 10+ points: {((s.p_model - s.mid).abs() >= .10).mean():.1%} of minutes\n")
        lines.append("| buy when model beats price + fee by | trades | won | avg price | avg profit per $1 contract | with 85c sell target |\n|---|---|---|---|---|---|")
        for thr in (0.05, 0.08, 0.10, 0.15):
            t = trades(s, thr); t2 = trades(s, thr, 0.85)
            if t.empty: lines.append(f"| {thr:.0%} | 0 | - | - | - | - |"); continue
            lines.append(f"| {thr:.0%} | {len(t)} | {(t.pnl > 0).mean():.0%} | {t.price.mean():.2f} | {t.pnl.mean():+.3f} | {t2.pnl.mean():+.3f} |")
        lines.append("")
    open(f"{R}/nba_live_backtest.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
