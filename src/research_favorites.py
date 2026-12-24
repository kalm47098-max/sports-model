"""Are top-3 seeds (and the Warriors with or without Steph Curry) priced right by the betting market?

Uses sportsbook no-vig chances (2016-17 to Jan 2026, the history we have) and our own results. A top-3 seed is a team
in the top 3 of its conference by win % before that game (15+ games played). Writes reports/nba_favorites.md.
"""
import glob, os
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EAST = {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NY", "ORL", "PHI", "TOR", "WSH"}
fee = lambda p: np.ceil(np.round(7 * p * (1 - p), 6)) / 100


def team_rows():
    f = pd.read_parquet(f"{BASE}/data/nba_features.parquet")
    f = f[(f.season_type == 2) & f.done].sort_values("date")
    rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        rows.append(pd.DataFrame({"game_id": f.game_id, "season": f.season, "date": f.date, "team": f[side], "opp": f[opp], "side": side,
                                  "won": (f.home_win == 1) if side == "home" else (f.home_win == 0),
                                  "p_mkt": f.p_mkt if side == "home" else 1 - f.p_mkt}))
    r = pd.concat(rows).sort_values(["date", "game_id"])
    r["conf"] = np.where(r.team.isin(EAST), "E", "W")
    r["gp"] = r.groupby(["season", "team"]).cumcount()
    r["wins_before"] = r.groupby(["season", "team"]).won.transform(lambda s: s.shift().fillna(0).cumsum())
    r["pct_before"] = r.wins_before / r.gp.replace(0, np.nan)
    # conference rank before each date: rank teams by pct_before on that date
    r["rank"] = np.nan
    for (season, conf), g in r.groupby(["season", "conf"]):
        last = {}
        for d, gd in g.groupby("date"):
            for i, row in gd.iterrows():
                if row.gp >= 15:
                    others = {t: v for t, v in last.items()}
                    others[row.team] = row.pct_before
                    rk = 1 + sum(v > row.pct_before for t, v in others.items() if t != row.team)
                    r.at[i, "rank"] = rk
            for i, row in gd.iterrows(): last[row.team] = (row.wins_before + row.won) / (row.gp + 1)
    return r


def curry_games():
    pb = pd.concat([pd.read_parquet(f, columns=["game_id", "athlete_display_name", "team_abbreviation", "minutes"])
                    for f in sorted(glob.glob(f"{BASE}/data/nba_espn_player/player_box_20*.parquet"))])
    pb["min"] = pd.to_numeric(pb.minutes, errors="coerce")
    played = set(pb[(pb.athlete_display_name == "Stephen Curry") & (pb["min"] > 0)].game_id)
    return played


def table(x, label):
    x = x.dropna(subset=["p_mkt"])
    out = [f"| {label} | games | market said | won | edge if bought at market +2c (incl. fee) |", "|---|---|---|---|---|"]
    for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)):
        q = x[(x.p_mkt >= lo) & (x.p_mkt < hi)]
        if len(q) < 20: continue
        price = (q.p_mkt + 0.02).clip(upper=0.99)
        pnl = q.won.astype(float) - price - fee(price)
        out.append(f"| {lo:.0%}-{hi:.0%} | {len(q):,} | {q.p_mkt.mean():.1%} | {q.won.mean():.1%} | {pnl.mean()*100:+.1f}c per $1 |")
    return out


def main():
    r = team_rows()
    L = ["# Top-3 seeds and the Warriors: does the market price them right?\n",
         "Sportsbook no-vig chances, 2016-17 to Jan 2026. 'Edge' assumes you pay the market chance plus 2c (a typical Kalshi gap) "
         "and Kalshi's fee. A positive edge means the team won more often than it was priced.\n",
         "## Top-3 seed in its conference (before the game, 15+ games played)\n"]
    top = r[(r["rank"] <= 3) & r.p_mkt.notna()]
    L += table(top, "priced at"); L.append("")
    L.append("## Every favorite, any team (for comparison)\n")
    L += table(r[r.p_mkt >= 0.5], "priced at"); L.append("")
    played = curry_games()
    gs = r[(r.team == "GS") & r.p_mkt.notna()].copy()
    gs["curry"] = gs.game_id.isin(played)
    L.append("## Warriors, with and without Steph Curry\n\n| | games | market said | won | won minus market |\n|---|---|---|---|---|")
    for lab, q in (("Curry played", gs[gs.curry]), ("Curry out", gs[~gs.curry])):
        L.append(f"| {lab} | {len(q)} | {q.p_mkt.mean():.1%} | {q.won.mean():.1%} | {(q.won - q.p_mkt).mean()*100:+.1f} pts |")
    for lab, q in (("Curry played, Warriors favored", gs[gs.curry & (gs.p_mkt >= .5)]), ("Curry played, Warriors underdog", gs[gs.curry & (gs.p_mkt < .5)])):
        L.append(f"| {lab} | {len(q)} | {q.p_mkt.mean():.1%} | {q.won.mean():.1%} | {(q.won - q.p_mkt).mean()*100:+.1f} pts |")
    by = gs[gs.curry].groupby("season").apply(lambda q: pd.Series({"n": len(q), "mkt": q.p_mkt.mean(), "won": q.won.mean()}))
    L.append("\nBy season, Curry playing:\n\n| season | games | market | won |\n|---|---|---|---|")
    for s, q in by.iterrows(): L.append(f"| {s-1}-{str(s)[2:]} | {int(q.n)} | {q.mkt:.0%} | {q.won:.0%} |")
    open(f"{BASE}/reports/nba_favorites.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
