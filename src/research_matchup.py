"""NBA style-matchup research, tested season by season and against the market.

    python3 src/research_matchup.py

Matchup signals (each uses only earlier games): a team's three-point volume and accuracy against what the opponent
allows, offensive rebounding against the opponent's defensive rebounding, ball security against turnovers forced,
paint scoring against paint defense, pace times strength gap, and head-to-head history (how teams did against each
other versus what their ratings expected). Also tests gradient boosting, which finds interactions by itself.
Writes reports/nba_matchups.md."""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from research_nba import team_games, pregame, game_table, walk, score, D, R

def add_style(tb):
    tb = tb.copy()
    for c in ["three_point_field_goals_attempted", "three_point_field_goals_made", "points_in_paint"]:
        tb[c] = pd.to_numeric(tb[c], errors="coerce")
    o = tb[["game_id", "team_id", "three_point_field_goals_attempted", "three_point_field_goals_made", "points_in_paint"]] \
        .rename(columns={"team_id": "opponent_team_id", "three_point_field_goals_attempted": "o3a", "three_point_field_goals_made": "o3m", "points_in_paint": "opaint"})
    tb = tb.merge(o, on=["game_id", "opponent_team_id"], how="left")
    tb["par3"] = tb.three_point_field_goals_attempted / tb.field_goals_attempted; tb["par3_allowed"] = tb.o3a / tb.o_field_goals_attempted
    tb["pct3"] = tb.three_point_field_goals_made / tb.three_point_field_goals_attempted; tb["pct3_allowed"] = tb.o3m / tb.o3a
    tb["paint"] = tb.points_in_paint / tb.poss; tb["paint_allowed"] = tb.opaint / tb.poss
    tb["drbp"] = 1 - tb.o_orbp; tb["forced"] = tb.o_tovp
    g = tb.groupby(["team_id", "season"])
    for c in ["par3", "par3_allowed", "pct3", "pct3_allowed", "paint", "paint_allowed", "drbp", "forced", "poss", "orbp", "tovp"]:
        tb[f"{c}_s"] = g[c].transform(lambda s: s.shift().ewm(halflife=20, min_periods=3).mean())
    return tb

PAIRS = {"3pt volume vs 3pt volume allowed": ("par3_s", "par3_allowed_s"), "3pt accuracy vs 3pt accuracy allowed": ("pct3_s", "pct3_allowed_s"),
         "offensive vs defensive rebounding": ("orbp_s", "drbp_s"), "ball security vs turnovers forced": ("tovp_s", "forced_s"),
         "paint scoring vs paint defense": ("paint_s", "paint_allowed_s")}

def matchup_table(tb):
    h = tb[tb.team_home_away == "home"].set_index("game_id"); a = tb[tb.team_home_away == "away"].set_index("game_id")
    idx = h.index.intersection(a.index); h, a = h.loc[idx], a.loc[idx]
    m = pd.DataFrame(index=idx); season = h.season
    for name, (off, de) in PAIRS.items():
        mu_o = h.groupby("season")[off].transform("mean"); mu_d = h.groupby("season")[de].transform("mean")
        # interaction: how far home's offense style is from average times how far away's defense lets that style through, minus the reverse
        m[name] = (h[off] - mu_o) * (a[de] - mu_d) - (a[off] - mu_o) * (h[de] - mu_d)
        if name == "offensive vs defensive rebounding":  # good defensive rebounding cancels offensive rebounding
            m[name] = (h[off] - mu_o) * -(a[de] - mu_d) - (a[off] - mu_o) * -(h[de] - mu_d)
    m["pace x strength gap"] = (h.poss_s + a.poss_s) / 2 * (h.net_adj - a.net_adj) / 100
    return m.reset_index()

def head_to_head(df):
    """Average of (actual margin - expected margin) in earlier meetings over the last two seasons, home team's view."""
    df = df.sort_values("date").copy()
    df["exp_margin"] = df.d_net_adj * 0.98 + 2.5
    df["resid"] = (df.home_score - df.away_score) - df.exp_margin
    out, hist = [], {}
    for r in df.itertuples():
        key = tuple(sorted((r.home, r.away))); past = [x for x in hist.get(key, []) if r.season - x[0] <= 1]
        out.append(np.mean([x[1] if x[2] == r.home else -x[1] for x in past]) if past else 0.0)
        hist.setdefault(key, []).append((r.season, r.resid, r.home))
    df["h2h_resid"] = out; df["h2h_n"] = [0] * len(df)
    return df

def main():
    tb = add_style(pregame(team_games()))
    g = game_table(tb).merge(matchup_table(tb), on="game_id")
    f = pd.read_parquet(f"{D}/nba_features.parquet"); f = f[f.done & (f.season_type == 2)]
    df = head_to_head(f.merge(g, on="game_id"))
    mk = df[df.p_mkt.notna()].copy()
    base = ["elo_diff", "mr_fast", "mr_slow", "hca", "season_margin_diff", "rest_diff", "b2b_home", "b2b_away", "lineup_val_diff", "lineup_delta_diff", "d_net_adj"]
    mcols = list(PAIRS) + ["pace x strength gap", "h2h_resid"]
    t = mk[mk.season >= 2012]; mkt_ll = log_loss(t.home_win, t.p_mkt)
    rows = [("team strength only (current model + adjusted net rating)", score(walk(mk, base)), score(walk(mk, ["d_net_adj"], offset=True)))]
    for c in mcols:
        rows.append((c, score(walk(mk, base + [c])), score(walk(mk, [c], offset=True))))
    rows.append(("all matchup signals together", score(walk(mk, base + mcols)), score(walk(mk, mcols, offset=True))))
    # gradient boosting on everything, walk-forward
    import lightgbm as lgb
    allc = base + mcols; out = []
    for s in range(2012, 2027):
        tr, te = mk[mk.season < s], mk[mk.season == s]
        if len(te) < 100: continue
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=80, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, reg_lambda=5, verbose=-1).fit(tr[allc], tr.home_win)
        out.append(pd.DataFrame({"season": s, "p": m.predict_proba(te[allc])[:, 1], "y": te.home_win.values, "mkt": te.p_mkt.values}))
    gb = score(pd.concat(out))
    base_acc = rows[0][1]["acc"]; base_ll = rows[0][1]["ll"]
    lines = ["# Do style matchups predict NBA winners beyond team strength? (regular season, test seasons 2012-2026)\n",
             f"Market: log loss {mkt_ll:.4f}, accuracy {((t.p_mkt > .5) == t.home_win).mean():.1%}.",
             f"Team strength only: log loss {base_ll}, accuracy {base_acc:.1%}.",
             f"Gradient boosting with strength and every matchup signal (finds interactions itself): log loss {gb['ll']}, accuracy {gb['acc']:.1%}.\n",
             "| signal added to team strength | accuracy | log loss | change vs strength only | market + signal log loss | gain over market |", "|---|---|---|---|---|---|"]
    for name, a, b in rows:
        lines.append(f"| {name} | {a['acc']:.1%} | {a['ll']} | {a['ll'] - base_ll:+.4f} | {b['ll']} | {mkt_ll - b['ll']:+.4f} |")
    # Warriors 2015-2022 check: did their matchup signals explain wins the ratings missed?
    w = mk[((mk.home == "GS") | (mk.away == "GS")) & mk.season.between(2015, 2022)].copy()
    sgn = np.where(w.home == "GS", 1, -1)
    w["gs_resid"] = sgn * ((w.home_score - w.away_score) - w.exp_margin)
    w["gs_3pt_matchup"] = sgn * w["3pt volume vs 3pt volume allowed"]
    corr = w[["gs_resid", "gs_3pt_matchup"]].corr().iloc[0, 1]
    lines.append(f"\nWarriors 2015-2022 ({len(w)} games): correlation between their 3-point matchup edge and how much they beat their rating-based margin: {corr:+.3f}.")
    open(f"{R}/nba_matchups.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

if __name__ == "__main__":
    main()
