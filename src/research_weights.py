"""Which factors belong in the NBA model, and are their weights right?

Part A (2012-2026 seasons, season-by-season walk-forward):
  - the current model's weights refit each season (are they stable?)
  - forward selection of factors on 2012-2020 only, then a clean test on 2021-2026
  - regularization strength and recency weighting
Part B (Nov 2024 - Jan 2026, month-by-month walk-forward, needs rapm.py test first):
  - player ratings (RAPM) added to, or replacing, the lineup values in the model
Writes reports/nba_weights.md. Run: python3 src/research_weights.py
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

D, R = "data", "reports"
BASE = ["elo_diff", "mr_fast", "mr_slow", "hca", "season_margin_diff", "rest_diff", "b2b_home", "b2b_away", "lineup_val_diff", "lineup_delta_diff"]
EXTRA = ["d_net_adj", "d_net_blend", "d_net_ewm", "d_net_l10", "d_efg_std", "d_o_efg_std", "d_tovp_std", "d_o_tovp_std", "d_orbp_std", "d_o_orbp_std",
         "d_ftr_std", "d_o_ftr_std", "d_travel_km", "d_tz_shift", "d_games_prev4d", "altitude_home", "lineup_pm_diff", "lineup_pm_delta_diff", "g7_diff", "early"]
LABEL = {"elo_diff": "Elo rating gap", "mr_fast": "recent margin rating", "mr_slow": "long-run margin rating", "hca": "home court",
         "season_margin_diff": "season scoring margin gap", "rest_diff": "rest days gap", "b2b_home": "home on back-to-back", "b2b_away": "away on back-to-back",
         "lineup_val_diff": "lineup value gap (who played)", "lineup_delta_diff": "missing-player adjustment", "d_net_adj": "opponent-adjusted net rating",
         "d_net_blend": "net rating blended with last season", "d_net_ewm": "recent-form net rating", "d_net_l10": "last-10 net rating",
         "d_efg_std": "shooting (eFG%)", "d_o_efg_std": "opponent shooting allowed", "d_tovp_std": "turnover rate", "d_o_tovp_std": "turnovers forced",
         "d_orbp_std": "offensive rebounding", "d_o_orbp_std": "offensive rebounds allowed", "d_ftr_std": "free-throw rate", "d_o_ftr_std": "free throws allowed",
         "d_travel_km": "travel distance gap", "d_tz_shift": "time-zone change", "d_games_prev4d": "games in last 4 nights", "altitude_home": "Denver/Utah altitude",
         "lineup_pm_diff": "lineup plus-minus gap", "lineup_pm_delta_diff": "missing-player plus-minus", "g7_diff": "games in last 7 days", "early": "first weeks of season",
         "rapm_played": "player ratings (who played)", "rapm_expected": "player ratings (expected minutes)",
         "rapm_prior_played": "player ratings with box prior (who played)", "rapm_prior_expected": "player ratings with box prior (expected minutes)"}


def fitpred(tr, te, cols, C=0.1, offset=False, w=None):
    X = lambda d: np.c_[d[cols].values, np.log(d.p_mkt / (1 - d.p_mkt))] if offset else d[cols].values
    mu, sd = X(tr).mean(0), X(tr).std(0) + 1e-9
    m = LogisticRegression(C=C, max_iter=3000).fit((X(tr) - mu) / sd, tr.home_win, sample_weight=w)
    return m.predict_proba((X(te) - mu) / sd)[:, 1], m.coef_[0]


def season_walk(df, cols, seasons, C=0.1, offset=False, half_life=None):
    out = []
    for s in seasons:
        tr, te = df[df.season < s].dropna(subset=cols), df[df.season == s].dropna(subset=cols)
        w = None if half_life is None else 0.5 ** ((s - 1 - tr.season.values) / half_life)
        p, _ = fitpred(tr, te, cols, C, offset, w)
        out.append(pd.DataFrame({"p": p, "y": te.home_win.values, "mkt": te.p_mkt.values}))
    r = pd.concat(out)
    return log_loss(r.y, r.p.clip(1e-6, 1 - 1e-6)), ((r.p > .5) == r.y).mean(), r


def main():
    lines = ["# NBA model: which factors to include, and are the weights right? (" + pd.Timestamp.now().strftime("%b %d, %Y") + ")\n"]
    df = pd.read_parquet(f"{D}/nba_research_features.parquet")
    df = df[df.done & (df.season_type == 2) & df.p_mkt.notna()].dropna(subset=BASE).copy()
    for c in EXTRA: df[c] = df[c].fillna(0)
    df = df[df.season >= 2008]
    test_all = list(range(2012, 2027)); sel, hold = list(range(2012, 2021)), list(range(2021, 2027))
    mk = lambda r: log_loss(r.y, r.mkt)

    # A1: weights refit each season
    rows = []
    for s in test_all:
        tr = df[df.season < s]; _, coef = fitpred(tr, tr.head(5), BASE)
        rows.append([s] + list(np.round(coef, 3)))
    W = pd.DataFrame(rows, columns=["season"] + BASE)
    lines.append("## 1. Current model's weights, refit each season (standardized, so they compare)\n")
    lines.append("| factor | 2012 | 2016 | 2020 | 2024 | 2026 | spread |\n|---|---|---|---|---|---|---|")
    for c in BASE:
        v = W.set_index("season")[c]
        lines.append(f"| {LABEL[c]} | {v[2012]:+.3f} | {v[2016]:+.3f} | {v[2020]:+.3f} | {v[2024]:+.3f} | {v[2026]:+.3f} | {v.max()-v.min():.3f} |")
    print("\n".join(lines[-12:]))

    # A2: forward selection on 2012-2020, then holdout 2021-2026
    cands = BASE + EXTRA
    chosen, best = [], 1e9; trail = []
    while True:
        scores = {c: season_walk(df, chosen + [c], sel)[0] for c in cands if c not in chosen}
        c, ll = min(scores.items(), key=lambda kv: kv[1])
        if ll > best - 0.0003: break
        chosen.append(c); best = ll; trail.append((c, ll)); print("add", c, round(ll, 4))
    lines.append("\n## 2. Factor selection (chosen on 2012-2020 only, each kept only if it cut log loss by 0.0003+)\n")
    for c, ll in trail: lines.append(f"- {LABEL[c]}: log loss {ll:.4f}")
    res = {}
    for name, cols in [("current model", BASE), ("selected factors", chosen), ("current + every extra factor", cands)]:
        ll, acc, r = season_walk(df, cols, hold); res[name] = (ll, acc); mll = mk(r); macc = ((r.mkt > .5) == r.y).mean()
    lines.append("\n**Clean test on 2021-2026 (" + f"{len(r):,} games)**\n\n| model | accuracy | log loss |\n|---|---|---|")
    lines.append(f"| market (sportsbooks, no vig) | {macc:.1%} | {mll:.4f} |")
    for k, (ll, acc) in res.items(): lines.append(f"| {k} | {acc:.1%} | {ll:.4f} |")
    print("\n".join(lines[-6:]))

    # A3: regularization and recency
    lines.append("\n## 3. Weight settings (current factors, 2021-2026 test)\n\n| setting | log loss |\n|---|---|")
    for C in (0.003, 0.01, 0.1, 1.0):
        lines.append(f"| regularization C={C} | {season_walk(df, BASE, hold, C=C)[0]:.4f} |")
    for hl in (2, 4, 8):
        lines.append(f"| recent seasons weighted more (half-life {hl} seasons) | {season_walk(df, BASE, hold, half_life=hl)[0]:.4f} |")
    lines.append(f"| train on all seasons equally (current) | {season_walk(df, BASE, hold)[0]:.4f} |")
    for cols, nm in [(BASE, "current"), (chosen, "selected")]:
        ll, _, r = season_walk(df, cols, hold, offset=True)
        lines.append(f"| market + {nm} factors | {ll:.4f} (market alone {mk(r):.4f}) |")
    print("\n".join(lines[-12:]))

    # B: player ratings inside the model (monthly walk, Nov 2024 - Jan 2026)
    F = pd.read_parquet(f"{D}/nba_rapm_features.parquet")
    b = df.merge(F, on="game_id"); b["month"] = b.date.dt.to_period("M")
    def mwalk(cols, offset=False, C=0.1):
        out = []
        for m in sorted(b.month.unique()):
            tr, te = b[b.month < m].dropna(subset=cols), b[b.month == m].dropna(subset=cols)
            if len(tr) < 600 or te.empty: continue
            p, _ = fitpred(tr, te, cols, C, offset)
            out.append(pd.DataFrame({"p": p, "y": te.home_win.values, "mkt": te.p_mkt.values}))
        r = pd.concat(out); return log_loss(r.y, r.p.clip(1e-6, 1 - 1e-6)), ((r.p > .5) == r.y).mean(), r
    noline = [c for c in BASE if not c.startswith("lineup")]
    lines.append("\n## 4. Player ratings inside the model (month by month, Nov 2024 - Jan 2026)\n\n| model | accuracy | log loss |\n|---|---|---|")
    first = True
    for nm, cols, off in [("current model", BASE, False), ("selected factors", chosen, False),
                          ("current, lineup values swapped for player ratings (expected minutes)", noline + ["rapm_prior_expected"], False),
                          ("current, lineup values swapped for player ratings (who played)", noline + ["rapm_prior_played"], False),
                          ("current + player ratings (expected minutes)", BASE + ["rapm_prior_expected"], False),
                          ("selected + player ratings (expected minutes)", chosen + ["rapm_prior_expected"], False),
                          ("selected + player ratings, stronger regularization", chosen + ["rapm_prior_expected"], "C"),
                          ("market + selected + player ratings", chosen + ["rapm_prior_expected"], True)]:
        ll, acc, r = mwalk(cols, off is True, C=0.01 if off == "C" else 0.1)
        if first:
            lines.append(f"| market (sportsbooks, no vig) | {((r.mkt > .5) == r.y).mean():.1%} | {mk(r):.4f} |"); first = False
        lines.append(f"| {nm} | {acc:.1%} | {ll:.4f} |")
    lines.append(f"\n({len(r):,} games with sportsbook prices.)")
    print("\n".join(lines[-12:]))
    open(f"{R}/nba_weights.md", "w").write("\n".join(lines) + "\n")
    pd.Series(chosen).to_csv(f"{R}/nba_selected_factors.csv", index=False, header=["factor"])


if __name__ == "__main__":
    main()
