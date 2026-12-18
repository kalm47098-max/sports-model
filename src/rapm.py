"""NBA player ratings from play-by-play (RAPM: regularized adjusted plus-minus), and a test against the market.

    python3 src/rapm.py build      # turn play-by-play into stints (five-man units on court) -> data/nba_stints.parquet
    python3 src/rapm.py test       # walk-forward test by month -> reports/nba_rapm.md
    python3 src/rapm.py current    # ratings from the last 365 days -> data/nba_rapm_current.parquet

A stint is a stretch of play with the same ten players on court. Each stint's point margin per 100 possessions is
regressed on +1 for the home team's five and -1 for the away team's five, with a ridge penalty that pulls players
with little playing time toward average. A team's strength for a game is the sum of its players' ratings weighted
by expected minutes."""
import os, sys, glob
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import log_loss

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{BASE}/data"; R = f"{BASE}/reports"
LAMBDA = float(os.environ.get("RAPM_LAMBDA", 3000))   # ridge penalty, in possessions
SUB = "Substitution"

def clock_secs(c):
    c = str(c)
    if ":" in c: m, s = c.split(":"); return int(m) * 60 + float(s)
    try: return float(c)
    except ValueError: return 0.0

def elapsed(period, clock):
    plen = 720 if period <= 4 else 300
    start = (min(period, 4) - 1) * 720 + max(period - 5, -1) * 300 + (300 if period > 4 else 0)
    start = (period - 1) * 720 if period <= 4 else 2880 + (period - 5) * 300
    return start + (plen - clock_secs(clock))

def game_stints(g, team_of):
    """g: one game's plays sorted in order. team_of: athlete_id -> team_id for this game."""
    hid, aid = int(g.home_team_id.iloc[0]), int(g.away_team_id.iloc[0])
    out = []
    for per, pg in g.groupby("period_number", sort=True):
        # who started the period: anyone seen before they enter the game
        on = {hid: [], aid: []}; entered = set()
        for r in pg.itertuples(index=False):
            if r.type_text == SUB:
                a_in, a_out = r.athlete_id_1, r.athlete_id_2
                if a_out == a_out and a_out not in entered:
                    t = team_of.get(int(a_out))
                    if t in on and int(a_out) not in on[t] and len(on[t]) < 5: on[t].append(int(a_out))
                if a_in == a_in: entered.add(a_in)
            else:
                for a in (r.athlete_id_1, r.athlete_id_2, r.athlete_id_3):
                    if a == a and a not in entered:
                        t = team_of.get(int(a))
                        if t in on and int(a) not in on[t] and len(on[t]) < 5: on[t].append(int(a))
        if len(on[hid]) != 5 or len(on[aid]) != 5: continue
        cur = {hid: list(on[hid]), aid: list(on[aid])}
        t0 = elapsed(per, pg.clock_display_value.iloc[0]); hs0 = pg.home_score.iloc[0]; as0 = pg.away_score.iloc[0]
        prev_h, prev_a = hs0, as0
        def close(t1, hs, as_):
            if t1 > t0 and len(cur[hid]) == 5 and len(cur[aid]) == 5:
                out.append((tuple(sorted(cur[hid])), tuple(sorted(cur[aid])), t1 - t0, (hs - start_h) - (as_ - start_a)))
        start_h, start_a = prev_h, prev_a
        for r in pg.itertuples(index=False):
            t = elapsed(per, r.clock_display_value)
            if r.type_text == SUB and r.athlete_id_1 == r.athlete_id_1 and r.athlete_id_2 == r.athlete_id_2:
                tm = team_of.get(int(r.athlete_id_2))
                if tm in cur and int(r.athlete_id_2) in cur[tm]:
                    # free throws after a substitution at the same time belong to the old unit; close at the last scoring state
                    close(t, prev_h, prev_a); t0 = t; start_h, start_a = prev_h, prev_a
                    cur[tm] = [int(r.athlete_id_1) if x == int(r.athlete_id_2) else x for x in cur[tm]]
            prev_h, prev_a = r.home_score, r.away_score
        close(elapsed(per, "0:00"), prev_h, prev_a)
    return out

def build():
    pb = pd.concat([pd.read_parquet(f, columns=["game_id", "athlete_id", "team_id", "minutes"]) for f in sorted(glob.glob(f"{D}/nba_espn_player/player_box_202[4-7].parquet"))])
    pb = pb[pd.to_numeric(pb.minutes, errors="coerce") > 0]
    teams = pb.groupby("game_id").apply(lambda x: dict(zip(x.athlete_id.astype(int), x.team_id.astype(int)))).to_dict()
    rows = []
    for f in sorted(glob.glob(f"{D}/nba_pbp/play_by_play_*.parquet")):
        p = pd.read_parquet(f, columns=["game_id", "season", "season_type", "game_date", "sequence_number", "period_number", "clock_display_value",
                                        "type_text", "athlete_id_1", "athlete_id_2", "athlete_id_3", "home_score", "away_score", "home_team_id", "away_team_id"])
        p = p[p.season_type.isin([2, 3])].sort_values(["game_id", "sequence_number"])
        n = 0
        for gid, g in p.groupby("game_id", sort=False):
            tm = teams.get(gid)
            if not tm: continue
            for h5, a5, secs, margin in game_stints(g, tm):
                rows.append((gid, g.season.iloc[0], g.game_date.iloc[0], h5, a5, secs, margin))
            n += 1
        print(os.path.basename(f), n, "games", file=sys.stderr)
    st = pd.DataFrame(rows, columns=["game_id", "season", "game_date", "home5", "away5", "secs", "margin"])
    st["game_date"] = pd.to_datetime(st.game_date)
    st["poss"] = st.secs / 2880 * 100     # about 100 possessions per team per 48 minutes
    st.to_parquet(f"{D}/nba_stints.parquet"); print(len(st), "stints,", st.game_id.nunique(), "games,", round(st.secs.sum() / st.game_id.nunique() / 60, 1), "minutes per game covered")

def fit(st, prior=None):
    """prior: athlete_id -> expected rating (points per 100) from box scores; ridge then shrinks toward it instead of 0."""
    st = st[st.poss > 0]
    players = sorted(set(x for t in st.home5 for x in t) | set(x for t in st.away5 for x in t)); ix = {p: i for i, p in enumerate(players)}
    rows, cols, vals = [], [], []
    for r, (h, a) in enumerate(zip(st.home5, st.away5)):
        for p in h: rows.append(r); cols.append(ix[p]); vals.append(1.0)
        for p in a: rows.append(r); cols.append(ix[p]); vals.append(-1.0)
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(len(st), len(players)))
    y = (st.margin / st.poss * 100).clip(-300, 300).values; w = st.poss.values
    pr = np.zeros(len(players)) if prior is None else pd.Series(players).map(prior).fillna(-1.0).values
    m = Ridge(alpha=LAMBDA / w.mean(), fit_intercept=True).fit(X, y - X @ pr, sample_weight=w / w.mean())
    poss = np.asarray(abs(X).multiply(w[:, None]).sum(0)).ravel()
    return pd.DataFrame({"athlete_id": players, "rapm": m.coef_ + pr, "poss": poss}).set_index("athlete_id"), m.intercept_

def box_prior(box, st):
    """Box-score prior (Game Score per 36 minutes over the window), scaled to points per 100 by regressing plain ratings on it."""
    b = box.groupby("athlete_id")[["gs", "min"]].sum(); b = b[b["min"] > 0]
    g36 = (b.gs / b["min"] * 36).clip(-10, 40); wmin = b["min"]
    rat, _ = fit(st); j = rat.join(g36.rename("g"), how="inner"); j = j[j.poss > 500]
    slope, icpt = np.polyfit(j.g, j.rapm, 1, w=np.sqrt(j.poss))
    shrink = wmin / (wmin + 500)            # little playing time: lean toward a below-average default
    return icpt + slope * (shrink * g36 + (1 - shrink) * g36.median() * 0.7)

def team_strength(gids, rat, pb, expected=None):
    """Sum of ratings x minutes/48 for each team in each game. expected: use each player's minutes from his previous games."""
    q = pb[pb.game_id.isin(gids)].copy()
    q["r"] = q.athlete_id.map(rat.rapm).fillna(-1.0)      # unseen players: slightly below average
    mins = q["exp_min"] if expected else q["min"]
    q["contrib"] = q.r * mins / 48
    return q.groupby(["game_id", "team_id"]).contrib.sum()

def test():
    st = pd.read_parquet(f"{D}/nba_stints.parquet")
    bc = ["points", "field_goals_made", "field_goals_attempted", "free_throws_made", "free_throws_attempted", "offensive_rebounds",
          "defensive_rebounds", "steals", "assists", "blocks", "fouls", "turnovers"]
    pb = pd.concat([pd.read_parquet(f, columns=["game_id", "game_date", "athlete_id", "team_id", "minutes"] + bc) for f in sorted(glob.glob(f"{D}/nba_espn_player/player_box_202[3-7].parquet"))])
    pb["min"] = pd.to_numeric(pb.minutes, errors="coerce"); pb = pb[pb["min"] > 0].copy(); pb["game_date"] = pd.to_datetime(pb.game_date)
    for c in bc: pb[c] = pd.to_numeric(pb[c], errors="coerce").fillna(0)
    pb["gs"] = (pb.points + 0.4 * pb.field_goals_made - 0.7 * pb.field_goals_attempted - 0.4 * (pb.free_throws_attempted - pb.free_throws_made)
                + 0.7 * pb.offensive_rebounds + 0.3 * pb.defensive_rebounds + pb.steals + 0.7 * pb.assists + 0.7 * pb.blocks - 0.4 * pb.fouls - pb.turnovers)
    pb = pb.sort_values("game_date")
    pb["exp_min"] = pb.groupby("athlete_id")["min"].transform(lambda s: s.shift().rolling(10, min_periods=1).mean()).fillna(pb["min"].median())
    f = pd.read_parquet(f"{D}/nba_features.parquet"); f = f[f.done & (f.season_type == 2)].copy()
    months = pd.period_range("2024-11", "2026-12", freq="M")
    feats = []
    for mth in months:
        start = mth.start_time; train = st[(st.game_date < start) & (st.game_date >= start - pd.Timedelta(days=365))]
        games = f[(f.date >= start) & (f.date <= mth.end_time)]
        if len(train) < 5000 or games.empty: continue
        rat, hca = fit(train)
        box = pb[(pb.game_date < start) & (pb.game_date >= start - pd.Timedelta(days=365))]
        rat_p, _ = fit(train, box_prior(box, train))
        for kind, exp, rr in (("played", False, rat), ("expected", True, rat), ("prior_played", False, rat_p), ("prior_expected", True, rat_p)):
            rat = rr
            s = team_strength(set(games.game_id), rat, pb, exp)
            h = [s.get((g, t), np.nan) for g, t in zip(games.game_id, games.home_id)]; a = [s.get((g, t), np.nan) for g, t in zip(games.game_id, games.away_id)]
            feats.append(pd.DataFrame({"game_id": games.game_id.values, "kind": kind, "rapm_diff": np.array(h) - np.array(a)}))
        print(mth, len(train), "stints", len(games), "games", file=sys.stderr)
    F = pd.concat(feats).pivot(index="game_id", columns="kind", values="rapm_diff").add_prefix("rapm_").reset_index()
    F.to_parquet(f"{D}/nba_rapm_features.parquet")
    df = f.merge(F, on="game_id")
    df["month"] = df.date.dt.to_period("M")
    base = ["elo_diff", "mr_fast", "mr_slow", "hca", "season_margin_diff", "rest_diff", "b2b_home", "b2b_away", "lineup_val_diff", "lineup_delta_diff"]
    def walk(cols, offset=False, data=None):
        data = df if data is None else data; out = []
        for mth in sorted(data.month.unique()):
            tr, te = data[(data.month < mth)].dropna(subset=cols), data[data.month == mth].dropna(subset=cols)
            if len(tr) < 600 or te.empty: continue
            X = lambda d: np.c_[d[cols].values, np.log(d.p_mkt / (1 - d.p_mkt))] if offset else d[cols].values
            mu, sd = X(tr).mean(0), X(tr).std(0) + 1e-9
            m = LogisticRegression(C=0.1, max_iter=2000).fit((X(tr) - mu) / sd, tr.home_win)
            out.append(pd.DataFrame({"p": m.predict_proba((X(te) - mu) / sd)[:, 1], "y": te.home_win.values, "mkt": te.p_mkt.values, "game_id": te.game_id.values}))
        r = pd.concat(out); return dict(n=len(r), acc=((r.p > .5) == r.y).mean(), ll=log_loss(r.y, r.p.clip(1e-6, 1 - 1e-6)), r=r)
    mk = df[df.p_mkt.notna()]
    res = {}
    for name, cols, off, data in [("current model", base, False, mk), ("player ratings only (minutes they played)", ["rapm_played"], False, mk),
                                  ("player ratings only (expected minutes)", ["rapm_expected"], False, mk),
                                  ("current model + player ratings (played)", base + ["rapm_played"], False, mk),
                                  ("current model + player ratings (expected)", base + ["rapm_expected"], False, mk),
                                  ("market + player ratings (played)", ["rapm_played"], True, mk), ("market + player ratings (expected)", ["rapm_expected"], True, mk),
                                  ("player ratings with box-score prior (played)", ["rapm_prior_played"], False, mk),
                                  ("current model + ratings with box prior (played)", base + ["rapm_prior_played"], False, mk),
                                  ("current model + ratings with box prior (expected)", base + ["rapm_prior_expected"], False, mk),
                                  ("market + ratings with box prior (played)", ["rapm_prior_played"], True, mk),
                                  ("market + ratings with box prior (expected)", ["rapm_prior_expected"], True, mk),
                                  ("market + current model + player ratings", base + ["rapm_played"], True, mk)]:
        res[name] = walk(cols, off, data)
    n = res["current model"]["n"]; r0 = res["current model"]["r"]
    mkt_ll = log_loss(r0.y, r0.mkt); mkt_acc = ((r0.mkt > .5) == r0.y).mean()
    # betting check on the best market-based version
    best = res["market + ratings with box prior (expected)"]["r"]
    bets = pd.concat([best[best.p - best.mkt - .02 >= .03].assign(win=lambda x: x.y, price=lambda x: x.mkt),
                      best[(1 - best.p) - (1 - best.mkt) - .02 >= .03].assign(win=lambda x: 1 - x.y, price=lambda x: 1 - x.mkt)])
    lines = [f"# NBA player ratings from play-by-play (RAPM), walk-forward by month, Nov 2024 to Jan 2026 ({n} games with a market price)\n",
             f"Each month's ratings use only the 365 days before it. Market: accuracy {mkt_acc:.1%}, log loss {mkt_ll:.4f}.\n",
             "| model | accuracy | log loss | vs market |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['acc']:.1%} | {v['ll']:.4f} | {v['ll'] - mkt_ll:+.4f} |" for k, v in res.items()]
    lines.append(f"\nGames where market + player ratings beat the price by 3+ points after a 2-point fee: {len(bets)}, won {bets.win.mean():.1%} vs price {bets.price.mean():.1%}." if len(bets) else "\nNo games at a 3-point edge.")
    # where it should matter most: games with big lineup changes (key players missing or back)
    big = set(mk[mk.lineup_delta_diff.abs() >= mk.lineup_delta_diff.abs().quantile(.85)].game_id)
    lines.append("\n## Games with the biggest lineup changes (top 15%: key players out or back)")
    for k in ("market + player ratings (expected)", "market + ratings with box prior (expected)", "market + player ratings (played)"):
        r = res[k]["r"]; q = r[r.game_id.isin(big)]
        lines.append(f"- {k}: {len(q)} games, log loss {log_loss(q.y, q.p):.4f} vs market {log_loss(q.y, q.mkt):.4f}")
    open(f"{R}/nba_rapm.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

def current():
    st = pd.read_parquet(f"{D}/nba_stints.parquet"); end = st.game_date.max()
    rat, hca = fit(st[st.game_date >= end - pd.Timedelta(days=365)])
    rat.to_parquet(f"{D}/nba_rapm_current.parquet"); print(rat.sort_values("rapm", ascending=False).head(15))

if __name__ == "__main__":
    {"build": build, "test": test, "current": current}[sys.argv[1] if len(sys.argv) > 1 else "test"]()
