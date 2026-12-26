"""Research round 5 (Dec 26, 2026): can anything beat, or usefully adjust, the sportsbook line?

Development: seasons 2012-13 to 2023-24, walk-forward by season (each season predicted from earlier ones only).
Final untouched check: 2024-25 and 2025-26 (sportsbook lines run to Jan 2026). Variants are counted.
Writes reports/round5_nba.md (and round5_nfl.md with --nfl).
"""
import os, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fee = lambda p: np.ceil(np.round(7 * p * (1 - p), 6)) / 100
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
BASE_F = ["elo_diff", "mr_fast", "mr_slow", "hca", "season_margin_diff", "rest_diff", "b2b_home", "b2b_away", "lineup_val_diff", "lineup_delta_diff"]


def state_space(df, K, carry=0.75, hca=2.5):
    """Kalman-style team ratings in points: after each game, rating += K * (actual margin - expected margin)."""
    r, out, last_season = {}, np.zeros(len(df)), None
    for i, (s, h, a, hm, am) in enumerate(zip(df.season, df.home, df.away, df.home_score, df.away_score)):
        if s != last_season:
            r = {t: v * carry for t, v in r.items()}; last_season = s
        rh, ra = r.get(h, 0.0), r.get(a, 0.0)
        out[i] = rh - ra
        err = (hm - am) - (rh - ra + hca)
        r[h] = rh + K * err; r[a] = ra - K * err
    return out


def walk(df, cols, seasons, offset=False, C=0.1):
    out = []
    for s in seasons:
        tr, te = df[df.season < s].dropna(subset=cols + ["p_mkt"]), df[df.season == s].dropna(subset=cols + ["p_mkt"])
        X = lambda d: np.c_[d[cols].values, lg(d.p_mkt.values)] if offset else d[cols].values
        mu, sd = X(tr).mean(0), X(tr).std(0) + 1e-9
        m = LogisticRegression(C=C, max_iter=3000).fit((X(tr) - mu) / sd, tr.home_win)
        out.append(te.assign(p=m.predict_proba((X(te) - mu) / sd)[:, 1]))
    return pd.concat(out)


def score(r, col="p"):
    return dict(n=len(r), acc=((r[col] > .5) == r.home_win).mean(), ll=log_loss(r.home_win, r[col].clip(1e-4, 1 - 1e-4)))


def boot_diff(r, a="p", b="p_mkt", reps=2000, seed=0):
    rng = np.random.default_rng(seed); y = r.home_win.values
    la = -(y * np.log(r[a].clip(1e-4)) + (1 - y) * np.log((1 - r[a]).clip(1e-4))).values
    lb = -(y * np.log(r[b].clip(1e-4)) + (1 - y) * np.log((1 - r[b]).clip(1e-4))).values
    d = [np.mean((la - lb)[rng.integers(0, len(y), len(y))]) for _ in range(reps)]
    return np.mean(la - lb), np.percentile(d, 2.5), np.percentile(d, 97.5)


def selective(r, col, spread=0.01):
    """Pick the side the model favors; buy on Kalshi at the market chance + spread (Kalshi tracks the books) plus fee."""
    p = r[col]; side_home = p >= 0.5
    conf = np.where(side_home, p, 1 - p)
    price = np.where(side_home, r.p_mkt, 1 - r.p_mkt) + spread
    won = np.where(side_home, r.home_win == 1, r.home_win == 0)
    weeks = (r.date.max() - r.date.min()).days / 7 * (len(r.season.unique()) and 1)
    rows = []
    for lo in (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85):
        k = conf >= lo
        if k.sum() < 30: continue
        pr = price[k].clip(0.02, 0.99)
        pnl = won[k].astype(float) - pr - fee(pr)
        rows.append((lo, k.sum(), won[k].mean(), pr.mean(), pnl.mean(), pnl.std() / np.sqrt(k.sum())))
    return rows


def nba():
    df = pd.read_parquet(f"{BASE}/data/nba_research_features.parquet")
    df = df[df.done & (df.season_type == 2)].sort_values("date").reset_index(drop=True)
    variants = 0
    # new predictor: state-space rating, gain tuned on development seasons only
    dev = list(range(2013, 2025)); final = [2025, 2026]
    best = None
    for K in (0.02, 0.035, 0.05, 0.07, 0.1):
        df[f"ss_{K}"] = state_space(df, K)
        r = walk(df, [f"ss_{K}", "hca"], dev); variants += 1
        ll = score(r)["ll"]
        if best is None or ll < best[1]: best = (K, ll)
    df["ss"] = df[f"ss_{best[0]}"]
    # spread-implied chance (second market number)
    df["spread_p"] = np.where(df.Spread.notna(), 1 / (1 + np.exp(np.clip(pd.to_numeric(df.Spread, errors="coerce"), -40, 40) * 0.155)), np.nan)
    df["tank"] = 0.0                                    # late-season games against very weak teams
    cand = {"current model": (BASE_F, False),
            "current + state-space rating": (BASE_F + ["ss"], False),
            "current + all research factors": (BASE_F + ["ss", "d_net_adj", "d_net_ewm", "d_travel_km", "d_tz_shift", "d_games_prev4d", "altitude_home"], False),
            "market + missing-player adjustment": (["lineup_delta_diff"], True),
            "market + rest and back-to-backs": (["rest_diff", "b2b_home", "b2b_away"], True),
            "market + state-space rating": (["ss"], True),
            "market + current model features": (BASE_F, True),
            "market + spread-implied chance": (["spread_p"], True)}
    L = ["# Round 5: what beats or improves the sportsbook line? (NBA)\n",
         f"Development seasons 2012-13 to 2023-24 (walk-forward). State-space rating gain tuned on development only: K={best[0]}.\n",
         "## Development seasons\n\n| model | games | accuracy | log loss |\n|---|---|---|---|"]
    res = {}
    for nm, (cols, off) in cand.items():
        r = walk(df, cols, dev, off); variants += 1; s = score(r); res[nm] = s
        L.append(f"| {nm} | {s['n']:,} | {s['acc']:.1%} | {s['ll']:.4f} |")
    rm = walk(df, BASE_F, dev); sm = score(rm, "p_mkt")
    L.append(f"| market alone | {sm['n']:,} | {sm['acc']:.1%} | {sm['ll']:.4f} |")
    # carry the two best non-market and the best market-based variant to the untouched seasons
    keep = ["current model", min([k for k in cand if not cand[k][1]], key=lambda k: res[k]["ll"]), min([k for k in cand if cand[k][1]], key=lambda k: res[k]["ll"])]
    L.append(f"\n{variants} variants tried on development seasons. Carried to the final check: {', '.join(dict.fromkeys(keep))}.\n")
    L.append("## Final untouched check: 2024-25 and 2025-26 (to Jan 2026)\n\n| model | games | accuracy | log loss | log loss vs market (95% range) |\n|---|---|---|---|---|")
    fin = {}
    for nm in dict.fromkeys(keep):
        cols, off = cand[nm]
        r = walk(df, cols, final, off); fin[nm] = r; s = score(r); d, lo, hi = boot_diff(r)
        L.append(f"| {nm} | {s['n']:,} | {s['acc']:.1%} | {s['ll']:.4f} | {d:+.4f} ({lo:+.4f} to {hi:+.4f}) |")
    sm = score(fin["current model"], "p_mkt")
    L.append(f"| market alone | {sm['n']:,} | {sm['acc']:.1%} | {sm['ll']:.4f} | 0 |")
    L.append("\n(Positive = worse than the market.)\n")
    r = fin["current model"]; weeks = sum(((g.date.max() - g.date.min()).days for _, g in r.groupby("season"))) / 7
    for nm, col, data in (("market (pick the favorite)", "p_mkt", r), ("current model", "p", r), (keep[-1], "p", fin[keep[-1]])):
        L.append(f"## Picking fewer games by confidence: {nm}\nBuying the chosen side on Kalshi at the sportsbook chance + 1c, plus Kalshi's fee.\n")
        L.append("| confidence at least | picks | per week | won | avg price | profit per $1 (± 1 s.e.) |\n|---|---|---|---|---|---|")
        for lo, n, w, pr, pnl, se in selective(data, col):
            L.append(f"| {lo:.0%} | {n:,} | {n/weeks:.1f} | {w:.1%} | {pr*100:.0f}c | {pnl*100:+.1f}c (± {se*100:.1f}) |")
        L.append("")
    open(f"{BASE}/reports/round5_nba.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__" and "--nfl" not in sys.argv:
    nba()


NFL_F = ["elo_diff", "mr_fast", "mr_slow", "hca", "season_margin_diff", "rest_diff", "qb_change_home", "qb_change_away",
         "qb_exp_diff", "qb_val_diff", "inj_out_diff", "inj_skill_diff"]


def nfl():
    df = pd.read_parquet(f"{BASE}/data/nfl_features.parquet")
    df = df[df.done & (df.game_type == "REG")].sort_values("date").reset_index(drop=True)
    df["wind_n"] = pd.to_numeric(df.wind, errors="coerce").fillna(0); df["temp_n"] = pd.to_numeric(df.temp, errors="coerce").fillna(60)
    df["outdoor"] = (~df.roof.isin(["dome", "closed"])).astype(int); df["div"] = df.div_game.fillna(0)
    df["spread_p"] = 1 / (1 + np.exp(-pd.to_numeric(df.spread_line, errors="coerce").clip(-30, 30) * 0.14))
    dev = list(range(2010, 2023)); final = [2023, 2024, 2025, 2026]
    cand = {"current model": (NFL_F, False), "market + quarterback": (["qb_change_home", "qb_change_away", "qb_val_diff", "qb_exp_diff"], True),
            "market + injuries": (["inj_out_diff", "inj_skill_diff"], True), "market + weather and division": (["wind_n", "temp_n", "outdoor", "div"], True),
            "market + spread-implied chance": (["spread_p"], True), "market + current model features": (NFL_F, True),
            "market + rest": (["rest_diff"], True)}
    L = ["# Round 5: what beats or improves the sportsbook line? (NFL)\n", "Development 2010-2022 walk-forward (lines start in 2008); final untouched check 2023 to 2026 so far.\n",
         "## Development seasons\n\n| model | games | accuracy | log loss |\n|---|---|---|---|"]
    res = {}
    for nm, (cols, off) in cand.items():
        r = walk(df, cols, dev, off, C=0.05); s = score(r); res[nm] = s
        L.append(f"| {nm} | {s['n']:,} | {s['acc']:.1%} | {s['ll']:.4f} |")
    sm = score(walk(df, NFL_F, dev), "p_mkt"); L.append(f"| market alone | {sm['n']:,} | {sm['acc']:.1%} | {sm['ll']:.4f} |")
    keep = ["current model", min([k for k in cand if cand[k][1]], key=lambda k: res[k]["ll"])]
    L.append(f"\n{len(cand)} variants tried. Carried to the final check: {', '.join(keep)}.\n")
    L.append("## Final untouched check: 2023 to 2026 so far\n\n| model | games | accuracy | log loss | vs market (95% range) |\n|---|---|---|---|---|")
    fin = {}
    for nm in keep:
        cols, off = cand[nm]; r = walk(df, cols, final, off, C=0.05); fin[nm] = r; s = score(r); d, lo, hi = boot_diff(r)
        L.append(f"| {nm} | {s['n']:,} | {s['acc']:.1%} | {s['ll']:.4f} | {d:+.4f} ({lo:+.4f} to {hi:+.4f}) |")
    sm = score(fin["current model"], "p_mkt"); L.append(f"| market alone | {sm['n']:,} | {sm['acc']:.1%} | {sm['ll']:.4f} | 0 |\n")
    r = fin["current model"]; weeks = r.groupby("season").week.nunique().sum()
    for nm, col, data in (("market (pick the favorite)", "p_mkt", r), ("current model", "p", r)):
        L.append(f"## Picking fewer games by confidence: {nm}\n\n| confidence at least | picks | per week | won | avg price | profit per $1 (± 1 s.e.) |\n|---|---|---|---|---|---|")
        for lo, n, w, pr, pnl, se in selective(data, col):
            L.append(f"| {lo:.0%} | {n:,} | {n/weeks:.1f} | {w:.1%} | {pr*100:.0f}c | {pnl*100:+.1f}c (± {se*100:.1f}) |")
        L.append("")
    open(f"{BASE}/reports/round5_nfl.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__" and "--nfl" in sys.argv:
    nfl()
