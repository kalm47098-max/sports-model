"""When to sell a Kalshi NBA position before the game ends: tested on past play-by-play.

    python3 src/research_cashout.py

Kalshi's own in-game price history isn't available here, so the in-game price is a stand-in: a live win-probability model
from the score, time left and the pregame line (normal model, sd 17 points per 48 minutes, from the earlier project; its
calibration is checked first). Bets: the side priced 55-70 cents before tip, bought at the pregame price plus 1 cent spread
plus Kalshi's fee. A rule sells the first time the live price reaches the target, at that price minus 1 cent minus the fee;
otherwise the contract settles at 1 or 0. Writes reports/nba_cashout.md."""
import os, glob
import numpy as np, pandas as pd
from scipy.stats import norm

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{BASE}/data"; R = f"{BASE}/reports"
SD, SPREAD = 17.0, 0.01
fee = lambda p: np.ceil(0.07 * p * (1 - p) * 100) / 100

def live_paths():
    f = pd.read_parquet(f"{D}/nba_features.parquet", columns=["game_id", "p_mkt", "home_win", "season_type"])
    f = f[f.p_mkt.notna() & (f.season_type == 2)]
    paths = []
    for fn in sorted(glob.glob(f"{D}/nba_pbp/play_by_play_*.parquet")):
        p = pd.read_parquet(fn, columns=["game_id", "home_score", "away_score", "period_number", "end_game_seconds_remaining", "sequence_number"])
        p = p.merge(f, on="game_id")
        p["rem"] = pd.to_numeric(p.end_game_seconds_remaining, errors="coerce")
        p.loc[p.period_number > 4, "rem"] = p.rem.clip(lower=0)  # overtime: treat as very little time left
        p = p.dropna(subset=["rem"]).sort_values(["game_id", "period_number", "rem"], ascending=[True, True, False])
        frac = (p.rem.clip(lower=1) / 2880).clip(upper=1)
        s = SD * norm.ppf(p.p_mkt.clip(.01, .99))           # pregame expected home margin implied by the price
        p["p_live"] = norm.cdf(((p.home_score - p.away_score) + s * frac) / (SD * np.sqrt(frac)))
        paths.append(p[["game_id", "p_mkt", "home_win", "rem", "period_number", "p_live"]])
    return pd.concat(paths)

def main():
    p = live_paths()
    games = p.groupby("game_id").agg(p_mkt=("p_mkt", "first"), y=("home_win", "first")).reset_index()
    # 1) calibration of the stand-in price: at each quarter break, bucket the live price and compare with results
    cal = []
    for q, rem in ((1, 2160), (2, 1440), (3, 720)):
        snap = p[p.rem <= rem].groupby("game_id").first().reset_index()
        snap["bin"] = pd.cut(snap.p_live, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1])
        cal.append(snap.groupby("bin", observed=True).agg(n=("home_win", "size"), live=("p_live", "mean"), won=("home_win", "mean")).assign(after=f"Q{q}"))
    cal = pd.concat(cal).reset_index()
    # 2) bets: the side priced 55-70 cents
    bets = []
    for gid, g in p.groupby("game_id", sort=False):
        pm, y = g.p_mkt.iloc[0], g.home_win.iloc[0]
        for side, price in (("home", pm), ("away", 1 - pm)):
            if not .55 <= price <= .70: continue
            path = g.p_live.values if side == "home" else 1 - g.p_live.values
            won = y if side == "home" else 1 - y
            bets.append((gid, price, won, path))
    cost = lambda price: price + SPREAD + fee(price + SPREAD)
    rules = {"hold to the end": None}
    for t in (.75, .80, .85, .90, .95): rules[f"sell at {int(t*100)}%"] = ("up", t, None)
    for t in (.80, .85, .90): rules[f"sell at {int(t*100)}% or cut loss at 25%"] = ("both", t, .25)
    rules["cut loss at 25% only"] = ("down", None, .25)
    rows = []
    for name, rule in rules.items():
        res = []
        for gid, price, won, path in bets:
            c = cost(price); out = float(won); exit_ = "settled"
            if rule:
                kind, up, down = rule
                hit_up = np.argmax(path >= up) if up and (path >= up).any() else None
                hit_dn = np.argmax(path <= down) if down and (path <= down).any() else None
                first = min([h for h in (hit_up, hit_dn) if h is not None], default=None)
                if first is not None:
                    sp = path[first] - SPREAD; out = sp - fee(sp); exit_ = "sold"
            res.append((price, out - c, c, exit_, won))
        r = pd.DataFrame(res, columns=["price", "profit", "cost", "exit", "won"])
        rows.append(dict(rule=name, bets=len(r), avg_return=r.profit.sum() / r.cost.sum(), win_or_locked=(r.profit > 0).mean(),
                         full_losses=(r.profit <= -r.cost + 0.001).mean(), worst_10pct=r.profit.quantile(.10) / r.cost.mean(),
                         sold=(r.exit == "sold").mean(), sd=r.profit.std()))
    t = pd.DataFrame(rows)
    # 3) how often a 55-70 cent pick reaches each level and still loses
    reach = []
    for lvl in (.75, .80, .85, .90, .95):
        hit = [(won) for gid, price, won, path in bets if (path >= lvl).any()]
        reach.append((lvl, len(hit) / len(bets), 1 - np.mean(hit)))
    lines = ["# Selling NBA positions before the end (regular season 2023-24 to Jan 2026)\n",
             f"{len(bets)} bets on the side priced 55-70 cents before tip, bought at the pregame price + 1 cent spread + fee.",
             "Kalshi's own in-game price history isn't available here; the in-game price is a live win-probability model (score, time left, pregame line).\n",
             "| rule | average return on money staked | share ending in profit | share losing the whole stake | worst 10% of bets (share of stake) | share sold early |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r.rule} | {r.avg_return:+.1%} | {r.win_or_locked:.0%} | {r.full_losses:.0%} | {r.worst_10pct:+.0%} | {r.sold:.0%} |" for r in t.itertuples()]
    lines += ["\n## How often a 55-70 cent pick reaches each level, and how often it still loses after that", "| level | share of picks that reach it | lost anyway after reaching it |", "|---|---|---|"]
    lines += [f"| {int(l*100)}% | {a:.0%} | {b:.1%} |" for l, a, b in reach]
    lines += ["\n## Calibration of the stand-in live price (does a live 80% win 80%?)", "| after | live price bucket | games | average live price | actually won |", "|---|---|---|---|---|"]
    lines += [f"| {r.after} | {r.bin} | {r.n} | {r.live:.1%} | {r.won:.1%} |" for r in cal.itertuples() if r.n >= 50]
    open(f"{R}/nba_cashout.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

if __name__ == "__main__":
    main()
