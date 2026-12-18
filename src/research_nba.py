"""NBA research: which pre-game stats predict winners, tested season by season and against the market.

    python3 src/research_nba.py

Builds candidate features from ESPN team box scores (possession-based net rating, opponent-adjusted rating,
four factors, travel, altitude, schedule density), then for each test season trains only on earlier seasons and reports:
  A) the model on its own: accuracy and log loss
  B) market + feature: does the feature predict what the market price misses? (logistic with the market's log-odds
     as an offset; if log loss doesn't drop below the market's own, the feature has no edge)
Writes reports/nba_research.md and data/nba_research_features.parquet."""
import os, glob, math
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{BASE}/data"; R = f"{BASE}/reports"

# approximate arena coordinates (lat, lon) and elevation in metres
ARENA = {"ATL": (33.757, -84.396, 300), "BOS": (42.366, -71.062, 5), "BKN": (40.683, -73.976, 10), "NJ": (40.734, -74.171, 10),
 "CHA": (35.225, -80.839, 230), "CHI": (41.881, -87.674, 180), "CLE": (41.496, -81.688, 200), "DAL": (32.790, -96.810, 140),
 "DEN": (39.749, -105.008, 1609), "DET": (42.341, -83.055, 190), "GS": (37.768, -122.388, 5), "HOU": (29.751, -95.362, 15),
 "IND": (39.764, -86.155, 220), "LAC": (34.043, -118.267, 90), "LAL": (34.043, -118.267, 90), "MEM": (35.138, -90.051, 80),
 "MIA": (25.781, -80.188, 2), "MIL": (43.045, -87.917, 190), "MIN": (44.979, -93.276, 260), "NO": (29.949, -90.082, 2),
 "NOH": (29.949, -90.082, 2), "NOK": (35.463, -97.515, 360), "NY": (40.751, -73.993, 10), "OKC": (35.463, -97.515, 360),
 "SEA": (47.622, -122.354, 50), "ORL": (28.539, -81.384, 30), "PHI": (39.901, -75.172, 10), "PHX": (33.446, -112.071, 340),
 "POR": (45.532, -122.667, 15), "SAC": (38.580, -121.500, 10), "SA": (29.427, -98.438, 200), "TOR": (43.643, -79.379, 80),
 "UTAH": (40.768, -111.901, 1288), "UTA": (40.768, -111.901, 1288), "WSH": (38.898, -77.021, 20)}

def km(a, b):
    if a not in ARENA or b not in ARENA: return np.nan
    (la1, lo1, _), (la2, lo2, _) = ARENA[a], ARENA[b]
    p1, p2, dl = math.radians(la1), math.radians(la2), math.radians(lo2 - lo1)
    return 6371 * math.acos(min(1, math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)))

def team_games():
    tb = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{D}/nba_espn_team/team_box_*.parquet"))], ignore_index=True)
    tb = tb[tb.season_type.isin([2, 3])].copy()
    num = ["field_goals_attempted", "field_goals_made", "three_point_field_goals_made", "free_throws_attempted",
           "offensive_rebounds", "defensive_rebounds", "total_turnovers", "turnovers", "team_score", "opponent_team_score"]
    for c in num: tb[c] = pd.to_numeric(tb[c], errors="coerce")
    tb["tov"] = tb.total_turnovers.fillna(tb.turnovers)
    tb["poss_raw"] = tb.field_goals_attempted - tb.offensive_rebounds + tb.tov + 0.44 * tb.free_throws_attempted
    opp = tb[["game_id", "team_id", "poss_raw", "field_goals_attempted", "field_goals_made", "three_point_field_goals_made",
              "free_throws_attempted", "offensive_rebounds", "defensive_rebounds", "tov"]].rename(columns=lambda c: c if c in ("game_id",) else "o_" + c)
    tb = tb.merge(opp, left_on=["game_id", "opponent_team_id"], right_on=["game_id", "o_team_id"])
    tb["poss"] = (tb.poss_raw + tb.o_poss_raw) / 2
    tb["net"] = 100 * (tb.team_score - tb.opponent_team_score) / tb.poss
    tb["efg"] = (tb.field_goals_made + 0.5 * tb.three_point_field_goals_made) / tb.field_goals_attempted
    tb["o_efg"] = (tb.o_field_goals_made + 0.5 * tb.o_three_point_field_goals_made) / tb.o_field_goals_attempted
    tb["tovp"] = tb.tov / tb.poss; tb["o_tovp"] = tb.o_tov / tb.poss
    tb["orbp"] = tb.offensive_rebounds / (tb.offensive_rebounds + tb.o_defensive_rebounds)
    tb["o_orbp"] = tb.o_offensive_rebounds / (tb.o_offensive_rebounds + tb.defensive_rebounds)
    tb["ftr"] = tb.free_throws_attempted / tb.field_goals_attempted; tb["o_ftr"] = tb.o_free_throws_attempted / tb.o_field_goals_attempted
    tb["date"] = pd.to_datetime(tb.game_date)
    tb["venue"] = np.where(tb.team_home_away == "home", tb.team_abbreviation, tb.opponent_team_abbreviation)
    return tb.dropna(subset=["poss", "net"]).sort_values(["date", "game_id"]).reset_index(drop=True)

def pregame(tb):
    """Every feature uses only games before this one."""
    tb = tb.copy(); g = tb.groupby(["team_id", "season"])
    k = 5  # shrink toward 0 with 5 games of league-average weight
    for c in ["net", "efg", "o_efg", "tovp", "o_tovp", "orbp", "o_orbp", "ftr", "o_ftr"]:
        cs = g[c].transform(lambda s: s.shift().expanding().sum()); n = g[c].transform(lambda s: s.shift().expanding().count())
        tb[f"{c}_std"] = cs / n
    n = g.net.transform(lambda s: s.shift().expanding().count()).fillna(0)
    tb["net_std_shr"] = (tb.net_std.fillna(0) * n) / (n + k)
    tb["net_ewm"] = g.net.transform(lambda s: s.shift().ewm(halflife=10, min_periods=1).mean())
    tb["net_l10"] = g.net.transform(lambda s: s.shift().rolling(10, min_periods=3).mean())
    # carry part of last season's rating into the first weeks
    last = tb.groupby(["team_id", "season"]).net.mean().rename("prev_net").reset_index(); last["season"] += 1
    tb = tb.merge(last, on=["team_id", "season"], how="left")
    w = 10 / (n + 10)
    tb["net_blend"] = (1 - w) * tb.net_std.fillna(0) + w * 0.5 * tb.prev_net.fillna(0)
    # opponent-adjusted: add the average pre-game rating of opponents faced so far (one pass, like SRS)
    tb = tb.merge(tb[["game_id", "team_id", "net_blend"]].rename(columns={"team_id": "opponent_team_id", "net_blend": "opp_rating"}),
                  on=["game_id", "opponent_team_id"], how="left")
    tb["sos"] = tb.groupby(["team_id", "season"]).opp_rating.transform(lambda s: s.shift().expanding().mean()).fillna(0)
    tb["net_adj"] = tb.net_blend + tb.sos
    # schedule and travel
    tb["prev_venue"] = tb.groupby("team_id").venue.shift(); tb["prev_date"] = tb.groupby("team_id").date.shift()
    tb["rest"] = (tb.date - tb.prev_date).dt.days.clip(upper=7)
    tb["travel_km"] = [km(a, b) if isinstance(a, str) else np.nan for a, b in zip(tb.prev_venue, tb.venue)]
    tb.loc[tb.rest > 3, "travel_km"] = 0
    tb["tz_shift"] = [abs(ARENA[b][1] - ARENA[a][1]) / 15 if isinstance(a, str) and a in ARENA and b in ARENA else np.nan
                      for a, b in zip(tb.prev_venue, tb.venue)]
    tb["games_last5d"] = tb.groupby("team_id").date.transform(lambda s: s.rolling("5D", on=s).count() if False else
                          s.apply(lambda d: 0)) if False else np.nan
    dates = tb.groupby("team_id").date.apply(list).to_dict()
    cnt = []
    for tid, d in zip(tb.team_id, tb.date):
        arr = np.array(dates[tid], dtype="datetime64[ns]"); cnt.append(int(((arr < np.datetime64(d)) & (arr >= np.datetime64(d - pd.Timedelta(days=4)))).sum()))
    tb["games_prev4d"] = cnt
    return tb

FEATS = ["net_adj", "net_blend", "net_ewm", "net_l10", "efg_std", "o_efg_std", "tovp_std", "o_tovp_std", "orbp_std", "o_orbp_std",
         "ftr_std", "o_ftr_std", "rest", "travel_km", "tz_shift", "games_prev4d"]

def game_table(tb):
    h = tb[tb.team_home_away == "home"].set_index("game_id"); a = tb[tb.team_home_away == "away"].set_index("game_id")
    g = pd.DataFrame(index=h.index.intersection(a.index))
    for c in FEATS: g[f"d_{c}"] = h.loc[g.index, c] - a.loc[g.index, c]
    g["altitude_home"] = h.loc[g.index, "venue"].map(lambda v: ARENA.get(v, (0, 0, 0))[2] > 1000).astype(int)
    g["away_travel_km"] = a.loc[g.index, "travel_km"]; g["away_tz"] = a.loc[g.index, "tz_shift"]
    return g.reset_index()

def walk(df, cols, offset=False, seasons=range(2012, 2027)):
    out = []
    for s in seasons:
        tr, te = df[(df.season < s)].dropna(subset=cols), df[df.season == s].dropna(subset=cols)
        if len(te) < 100 or len(tr) < 1000: continue
        if offset:  # fit the market's miss: x = feature, offset = logit(p_mkt)
            Xtr = np.c_[tr[cols].values, np.log(tr.p_mkt / (1 - tr.p_mkt))]; Xte = np.c_[te[cols].values, np.log(te.p_mkt / (1 - te.p_mkt))]
        else:
            Xtr, Xte = tr[cols].values, te[cols].values
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        m = LogisticRegression(C=0.1, max_iter=2000).fit((Xtr - mu) / sd, tr.home_win)
        p = m.predict_proba((Xte - mu) / sd)[:, 1]
        out.append(pd.DataFrame({"season": s, "p": p, "y": te.home_win.values, "mkt": te.p_mkt.values}))
    return pd.concat(out)

def score(r):
    return dict(games=len(r), acc=round(((r.p > .5) == r.y).mean(), 4), ll=round(log_loss(r.y, r.p.clip(1e-6, 1 - 1e-6)), 4))

def main():
    tb = pregame(team_games())
    g = game_table(tb)
    f = pd.read_parquet(f"{D}/nba_features.parquet")
    f = f[f.done & (f.season_type == 2)]
    df = f.merge(g, on="game_id", how="inner")
    df.to_parquet(f"{D}/nba_research_features.parquet")
    mk = df[df.p_mkt.notna()].copy()
    print("games with market price:", len(mk), mk.season.min(), mk.season.max())
    base = ["elo_diff", "mr_fast", "mr_slow", "hca", "season_margin_diff", "rest_diff", "b2b_home", "b2b_away", "lineup_val_diff", "lineup_delta_diff"]
    cand = {"net rating, opponent-adjusted": ["d_net_adj"], "net rating, recent (10-game half-life)": ["d_net_ewm"],
            "net rating, last 10": ["d_net_l10"], "four factors (shooting, turnovers, rebounds, free throws)":
            ["d_efg_std", "d_o_efg_std", "d_tovp_std", "d_o_tovp_std", "d_orbp_std", "d_o_orbp_std", "d_ftr_std", "d_o_ftr_std"],
            "rest days": ["d_rest"], "travel distance and time zones": ["away_travel_km", "away_tz", "d_travel_km"],
            "altitude (Denver, Utah at home)": ["altitude_home"], "3 games in 4 nights": ["d_games_prev4d"],
            "lineup value (who plays, from box scores)": ["lineup_val_diff", "lineup_delta_diff"],
            "Elo": ["elo_diff"], "season scoring margin": ["season_margin_diff"]}
    rows = []
    mkt_ll = log_loss(mk[mk.season >= 2012].home_win, mk[mk.season >= 2012].p_mkt)
    mkt_acc = ((mk[mk.season >= 2012].p_mkt > .5) == mk[mk.season >= 2012].home_win).mean()
    alone_base = score(walk(mk, base))
    for name, cols in cand.items():
        a = score(walk(mk, cols)); b = score(walk(mk, cols, offset=True))
        withbase = score(walk(mk, sorted(set(base + cols))))
        rows.append(dict(signal=name, alone_acc=a["acc"], alone_ll=a["ll"], with_base_ll=withbase["ll"], mkt_plus_ll=b["ll"],
                         beats_market=round(mkt_ll - b["ll"], 4)))
    res = pd.DataFrame(rows).sort_values("alone_ll")
    allc = sorted(set(base + sum(cand.values(), [])))
    full = score(walk(mk, allc)); fullm = walk(mk, allc, offset=True); fullm_s = score(fullm)
    by = walk(mk, allc).groupby("season").apply(lambda r: pd.Series(score(r))).reset_index()
    by["market_ll"] = [round(log_loss(mk[mk.season == s].dropna(subset=allc).home_win, mk[mk.season == s].dropna(subset=allc).p_mkt), 4) for s in by.season]
    # does the market+features model find bets? flag when it beats the price by 5 points after a 2-point fee
    fm = fullm.copy(); fm["edge_home"] = fm.p - fm.mkt - 0.02; fm["edge_away"] = (1 - fm.p) - (1 - fm.mkt) - 0.02
    bets = pd.concat([fm[fm.edge_home >= .05].assign(win=lambda x: x.y, price=lambda x: x.mkt),
                      fm[fm.edge_away >= .05].assign(win=lambda x: 1 - x.y, price=lambda x: 1 - x.mkt)])
    lines = ["# NBA research: what predicts winners (regular season, test seasons 2012-2026, each trained only on earlier seasons)\n",
             f"Market (closing moneyline, no vig): accuracy {mkt_acc:.1%}, log loss {mkt_ll:.4f}.",
             f"Current model's features alone: accuracy {alone_base['acc']:.1%}, log loss {alone_base['ll']:.4f}.",
             f"All signals together: accuracy {full['acc']:.1%}, log loss {full['ll']:.4f}.",
             f"Market plus all signals: log loss {fullm_s['ll']:.4f} (market alone {mkt_ll:.4f}; lower is better).",
             f"Bets where market-plus-signals beats the price by 5+ points after fee: {len(bets)}, won {bets.win.mean():.1%} vs price {bets.price.mean():.1%}.\n" if len(bets) else "No bets at a 5-point edge.\n",
             "| signal | accuracy alone | log loss alone | log loss with current model | log loss market + signal | gain over market |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r.signal} | {r.alone_acc:.1%} | {r.alone_ll} | {r.with_base_ll} | {r.mkt_plus_ll} | {r.beats_market:+.4f} |" for r in res.itertuples()]
    lines += ["\n## By season (all signals vs market)\n", "| season | games | accuracy | log loss | market log loss |", "|---|---|---|---|---|"]
    lines += [f"| {int(r.season)} | {int(r.games)} | {r.acc:.1%} | {r.ll} | {r.market_ll} |" for r in by.itertuples()]
    open(f"{R}/nba_research.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

if __name__ == "__main__":
    main()
