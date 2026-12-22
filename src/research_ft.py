"""Does a team's free-throw shooting change who wins close games late, beyond score and time?

Adds each team's season-to-date free-throw % (from earlier games only) to the in-game model, as a gap that matters more
as the game ends, and compares out-of-sample accuracy on close late moments. Writes reports/nba_ft_research.md.
"""
import os, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from live_model import load_snapshots, features, BASE

D = f"{BASE}/data"


def ft_rates():
    rows = []
    for f in sorted(os.listdir(f"{D}/nba_pbp")):
        p = pd.read_parquet(f"{D}/nba_pbp/{f}", columns=["game_id", "game_date", "season", "season_type", "team_id", "is_free_throw",
                                                       "scoring_play", "home_team_id", "away_team_id"])
        p = p[(p.season_type == 2) & (p.is_free_throw == True)]
        g = p.groupby(["game_id", "game_date", "season", "team_id"]).agg(fta=("is_free_throw", "size"), ftm=("scoring_play", "sum")).reset_index()
        rows.append(g)
    g = pd.concat(rows).sort_values("game_date")
    g["cum_m"] = g.groupby(["season", "team_id"]).ftm.transform(lambda s: s.shift().cumsum())
    g["cum_a"] = g.groupby(["season", "team_id"]).fta.transform(lambda s: s.shift().cumsum())
    g["ft_pct"] = ((g.cum_m + 0.77 * 200) / (g.cum_a + 200))           # shrunk toward the league's ~77%
    g = g.dropna(subset=["team_id"]); g["game_id"] = g.game_id.astype(str); g["team_id"] = g.team_id.astype(int).astype(str)
    return g[["game_id", "team_id", "ft_pct"]]


def main():
    s = load_snapshots()
    s["pre"] = s.p_mkt.fillna(s.p_ens); s = s.dropna(subset=["pre"])
    ids = pd.concat([pd.read_parquet(f"{D}/nba_pbp/{f}", columns=["game_id", "home_team_id", "away_team_id"]).drop_duplicates("game_id")
                     for f in sorted(os.listdir(f"{D}/nba_pbp"))])
    ids = ids.astype(str)
    ft = ft_rates()
    s = s.merge(ids, on="game_id").merge(ft.rename(columns={"team_id": "home_team_id", "ft_pct": "ft_h"}), on=["game_id", "home_team_id"], how="left") \
         .merge(ft.rename(columns={"team_id": "away_team_id", "ft_pct": "ft_a"}), on=["game_id", "away_team_id"], how="left")
    s = s.dropna(subset=["ft_h", "ft_a"])
    frac = s.secs_left / 2880
    s["ftd_late"] = (s.ft_h - s.ft_a) * 100 * (1 - frac) ** 3
    tr, te = s[s.season <= 2025], s[s.season >= 2026]
    X0 = lambda d: features(d.margin, d.secs_left, d.pre, d.poss)
    X1 = lambda d: np.c_[X0(d), d.ftd_late]
    m0 = LogisticRegression(C=10, max_iter=3000).fit(X0(tr), tr.home_win)
    m1 = LogisticRegression(C=10, max_iter=3000).fit(X1(tr), tr.home_win)
    L = ["# Free-throw shooting and close late games (in-game model)\n",
         f"Train 2023-25, test 2025-27. Free-throw % is each team's season to date before the game, shrunk toward 77%.\n",
         "| test moments | snapshots | log loss without FT% | with FT% |\n|---|---|---|---|"]
    for nm, q in [("all", te), ("last 6 minutes, within 8 points", te[(te.secs_left <= 360) & (te.margin.abs() <= 8)]),
                  ("last 3 minutes, within 5 points", te[(te.secs_left <= 180) & (te.margin.abs() <= 5)])]:
        L.append(f"| {nm} | {len(q):,} | {log_loss(q.home_win, m0.predict_proba(X0(q))[:, 1]):.4f} | {log_loss(q.home_win, m1.predict_proba(X1(q))[:, 1]):.4f} |")
    L.append(f"\nFT% coefficient: {m1.coef_[0][-1]:+.4f} per point of FT% gap, at the end of the game.")
    open(f"{BASE}/reports/nba_ft_research.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
