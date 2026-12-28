"""Daily review sheet: today's NBA and NFL model probabilities vs Kalshi prices. READ ONLY: no sign-in, no orders.

    python3 /mnt/project-files/sports-model/src/daily.py [--kalshi FILE] [--outs FILE] [--date YYYY-MM-DD] [--no-refresh]

1. Refreshes data from GitHub (ESPN NBA schedules/box scores via sportsdataverse, nflverse games/injuries/stats).
2. Rebuilds features and fits the final models on every completed game.
3. Reads Kalshi game-winner prices: tries the public API directly; if this machine can't reach it, reads --kalshi FILE
   (CSV with columns ticker,yes_bid,yes_ask; prices in dollars, e.g. 0.55). Default FILE: data/kalshi_today.csv.
4. Writes reports/daily/<date>.md and .csv, and prints the review table.
NBA injuries: put names of players ruled out (one per line) in --outs FILE (default data/outs_today.txt).
A line "+Name" means that player is confirmed playing even if they missed the last game.
A line "+Name@TEAM" (e.g. "+Aaron Gordon@LAC") means the player was traded to TEAM: counted there, dropped from his old team.
Without it the model assumes each team plays the roster from its last game."""
import argparse, json, os, re, subprocess, sys, urllib.request, datetime as dt
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{BASE}/data"; SRC = f"{BASE}/src"
sys.path.insert(0, SRC)
EDGE_FLAG = 0.05     # old rule (model beats the ask by 5+ points); kept only for the report text
BOOK_FLAG = 0.03     # pick: sportsbook no-vig chance (the win chance since Dec 27, 2026) beats the Kalshi ask by 3+ points after the fee
SELL_AT = 0.85       # sell before the end if the live price reaches 85 cents (reports/nba_cashout.md)

def kalshi_fee(p):   # Kalshi taker fee per $1 contract: 0.07 * P * (1-P), rounded up to the cent
    return np.ceil(0.07 * p * (1 - p) * 100) / 100

REFRESH_WARNINGS = []

def refresh():
    yr = dt.date.today().year + (1 if dt.date.today().month >= 8 else 0)      # NBA season end year
    nfl_season = dt.date.today().year if dt.date.today().month >= 3 else dt.date.today().year - 1
    rel = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
    nv = "https://github.com/nflverse/nflverse-data/releases/download"
    jobs = [(f"{rel}/espn_nba_schedules/nba_schedule_{yr}.parquet", f"{D}/nba_espn/nba_schedule_{yr}.parquet"),
            (f"{rel}/espn_nba_player_boxscores/player_box_{yr}.parquet", f"{D}/nba_espn_player/player_box_{yr}.parquet"),
            ("https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv", f"{D}/nfl_games.csv"),
            (f"{nv}/injuries/injuries_{nfl_season}.parquet", f"{D}/nfl_extra/injuries_{nfl_season}.parquet"),
            (f"{nv}/stats_player/stats_player_week_{nfl_season}.parquet", f"{D}/nfl_extra/stats_player_week_{nfl_season}.parquet")]
    for url, path in jobs:
        tmp = path + ".tmp"
        r = subprocess.run(["curl", "-sfL", "-m", "120", "-o", tmp, url])
        if r.returncode == 0 and os.path.getsize(tmp) > 1000:
            os.replace(tmp, path)
        else:
            print(f"warning: could not refresh {os.path.basename(path)}; using the saved copy", file=sys.stderr)
            REFRESH_WARNINGS.append(os.path.basename(path))
            if os.path.exists(tmp): os.remove(tmp)
    for mod in ("nba_features.py", "nfl_features.py"):
        subprocess.run([sys.executable, "-W", "ignore", f"{SRC}/{mod}"], cwd=SRC, check=True, stdout=subprocess.DEVNULL)

# Kalshi team codes -> our codes
NBA_K = {"SAS": "SA", "NYK": "NY", "NOP": "NO", "GSW": "GS", "UTA": "UTAH", "WAS": "WSH", "PHX": "PHX", "BKN": "BKN"}
NFL_K = {"JAC": "JAX", "LAR": "LA"}
NBA_CODES = ["ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW", "HOU", "IND", "LAC", "LAL", "MEM", "MIA",
             "MIL", "MIN", "NOP", "NYK", "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS"]
NFL_CODES = ["ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAC", "KC",
             "LAC", "LAR", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS"]
MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}

def parse_ticker(t):
    m = re.match(r"KX(NBA|NFL)GAME-(\d\d)([A-Z]{3})(\d\d)([A-Z]+)-([A-Z]+)$", str(t).strip())
    if not m: return None
    lg, yy, mon, dd, pair, side = m.groups()
    codes = NBA_CODES if lg == "NBA" else NFL_CODES
    for c in codes:
        if pair.startswith(c) and pair[len(c):] in codes:
            away, home = c, pair[len(c):]; break
    else:
        return None
    mp = NBA_K if lg == "NBA" else NFL_K
    return dict(sport=lg.lower(), date=dt.date(2000 + int(yy), MON[mon], int(dd)), away=mp.get(away, away),
                home=mp.get(home, home), side=mp.get(side, side))

def kalshi_prices(path):
    rows = []
    for series in ("KXNBAGAME", "KXNFLGAME"):
        try:
            url = f"https://external-api.kalshi.com/trade-api/v2/markets?series_ticker={series}&status=open&limit=1000"
            with urllib.request.urlopen(url, timeout=20) as r:
                for mk in json.load(r).get("markets", []):
                    rows.append(dict(ticker=mk["ticker"], yes_bid=float(mk.get("yes_bid_dollars") or 0),
                                     yes_ask=float(mk.get("yes_ask_dollars") or 0)))
        except Exception:
            pass
    src = "Kalshi public API (live)"
    if not rows:
        if not os.path.exists(path):
            print(f"Kalshi API not reachable from this machine and {path} not found.\n"
                  "Read https://external-api.kalshi.com/trade-api/v2/markets?series_ticker=KXNBAGAME&status=open and the same "
                  "with KXNFLGAME (add &min_close_ts=<unix time> to get a fresh copy), save ticker,yes_bid,yes_ask to that CSV, "
                  "and run again.", file=sys.stderr)
            return pd.DataFrame(), "none"
        import freshness as fr
        t, how = fr.csv_asof(path)
        age_h = (dt.datetime.now(dt.timezone.utc) - t).total_seconds() / 3600
        if age_h > fr.LIMITS["Kalshi prices"][0]:
            print(f"{path} was read {age_h:.0f} hours ago ({how}); save fresh Kalshi prices first.", file=sys.stderr)
            return pd.DataFrame(), "none (saved prices too old)"
        k = pd.read_csv(path); rows = k.to_dict("records")
        src = f"{os.path.basename(path)} (read {fr.fmt(t)}, {how})"
    k = pd.DataFrame(rows)
    parsed = k.ticker.map(parse_ticker)
    k = k[parsed.notna()].copy()
    k = pd.concat([k.reset_index(drop=True), pd.DataFrame(list(parsed.dropna())).reset_index(drop=True)], axis=1)
    return k, src

def predict(sport, start, end, outs):
    from common import make_models
    if sport == "nba":
        from nba_features import FEATURES
        df = pd.read_parquet(f"{D}/nba_features.parquet"); train = df[df.done & df.has_box & (df.season >= 2006)]
    else:
        from nfl_features import FEATURES
        df = pd.read_parquet(f"{D}/nfl_features.parquet"); train = df[df.done & (df.season >= 2002)]
    up = df[(~df.done) & (df.date >= pd.Timestamp(start)) & (df.date <= pd.Timestamp(end))].copy()
    if up.empty: return up
    notes = {}
    if sport == "nba":
        pv = pd.read_parquet(f"{D}/nba_player_values.parquet").set_index("athlete_id")
        rec = pd.read_parquet(f"{D}/nba_team_recent_lineup.parquet").set_index("team_id")
        yr = int(up.season.max())
        pb = pd.read_parquet(f"{D}/nba_espn_player/player_box_{yr}.parquet", columns=["game_date", "athlete_id", "athlete_display_name", "team_id", "minutes"])
        pb = pb[pd.to_numeric(pb.minutes, errors="coerce") > 0]; pb["team_id"] = pb.team_id.astype(int)
        lo = {o.lower() for o in outs if not o.startswith("+")}
        # "+Name" = confirmed playing; "+Name@TEAM" = traded to TEAM (counted there, dropped from the old team)
        ins = {}
        for o in outs:
            if o.startswith("+"):
                n, _, t = o[1:].partition("@"); ins[n.strip().lower()] = t.strip().upper() or None
        moved = {n for n, t in ins.items() if t}
        latest_team = pb.sort_values("game_date").groupby("athlete_id").team_id.last()   # catches trades once the player has played for his new team
        def lineup(team, ab):
            last = pb[pb.team_id == team]; last = last[last.game_date == last.game_date.max()]
            ids = [i for i, n in zip(last.athlete_id, last.athlete_display_name)
                   if n.lower() not in lo and latest_team.get(i, team) == team and not (n.lower() in moved and ins[n.lower()] != ab)]
            ids += [a for a, r in pv.iterrows() if str(r.athlete_display_name).lower() in ins and a not in ids
                    and (ins[str(r.athlete_display_name).lower()] or r.team_abbreviation) == ab]
            v = pv.reindex(ids)
            return float(v.contrib.fillna(0).sum()), float(v.pm_contrib.fillna(0).sum())
        for i, r in up.iterrows():
            (lh, ph), (la, pa) = lineup(r.home_id, r.home), lineup(r.away_id, r.away)
            rh = rec.loc[r.home_id] if r.home_id in rec.index else None; ra = rec.loc[r.away_id] if r.away_id in rec.index else None
            up.loc[i, "lineup_val_diff"] = lh - la
            up.loc[i, "lineup_delta_diff"] = (lh - (rh.recent if rh is not None else lh)) - (la - (ra.recent if ra is not None else la))
            up.loc[i, "lineup_pm_diff"] = ph - pa
            up.loc[i, "lineup_pm_delta_diff"] = (ph - (rh.recent_pm if rh is not None else ph)) - (pa - (ra.recent_pm if ra is not None else pa))
        # who is assumed missing: valuable players whose latest team is this one but who missed the team's last game
        pvn = pd.read_parquet(f"{D}/nba_player_values.parquet")
        recent = pvn[pd.to_datetime(pvn.game_date) >= pd.Timestamp(start) - pd.Timedelta(days=30)]
        for i, r in up.iterrows():
            miss = []
            for ab, tid in ((r.home, r.home_id), (r.away, r.away_id)):
                last = pb[pb.team_id == tid]; played = set(last[last.game_date == last.game_date.max()].athlete_id)
                top = recent[(recent.team_abbreviation == ab) & (recent.contrib > 4)]
                miss += [f"{n} ({ab})" for a, n in zip(top.athlete_id, top.athlete_display_name) if a not in played and n.lower() not in lo and n.lower() not in ins]
            notes[i] = ("assumed out (missed last game): " + ", ".join(miss)) if miss else ""
    else:
        for i, r in up.iterrows():
            notes[i] = f"QBs: {r.away_qb_name} at {r.home_qb_name}" + ("" if r.inj_out_home or r.inj_out_away else "; injury report not out yet")
    ps = []
    for name, m in make_models(sport).items():
        m.fit(train[FEATURES], train.home_win); ps.append(m.predict_proba(up[FEATURES])[:, 1])
    up["p_home"] = np.mean(ps, axis=0)
    up["note"] = pd.Series(notes)
    up["away_c"] = up.away if sport == "nba" else up.away_team.replace({"OAK": "LV", "SD": "LAC", "STL": "LA"})
    up["home_c"] = up.home if sport == "nba" else up.home_team.replace({"OAK": "LV", "SD": "LAC", "STL": "LA"})
    up["sport"] = sport
    return up[["sport", "date", "away_c", "home_c", "p_home", "note"]]

def md(df):
    if df.empty: return "None."
    df = df.fillna("")
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kalshi", default=f"{D}/kalshi_today.csv"); ap.add_argument("--outs", default=f"{D}/outs_today.txt")
    ap.add_argument("--date", default=dt.datetime.now(dt.timezone(dt.timedelta(hours=-5))).date().isoformat())  # US Eastern date
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--books", default=f"{D}/books_today.csv")
    a = ap.parse_args()
    if not a.no_refresh: refresh()
    outs = [l.strip() for l in open(a.outs)] if os.path.exists(a.outs) else []
    trades = f"{BASE}/trades.txt"   # committed list of recent trades, so a fresh copy knows them
    outs += [l.strip() for l in open(trades)] if os.path.exists(trades) else []
    outs = [o for o in outs if o and not o.startswith("#")]
    day = pd.Timestamp(a.date)
    preds = pd.concat([predict("nba", day, day + pd.Timedelta(days=1), outs),
                       predict("nfl", day, day + pd.Timedelta(days=6), outs)], ignore_index=True)
    k, src = kalshi_prices(a.kalshi)
    rows = []
    for r in preds.itertuples(index=False):
        for side, p in ((r.home_c, r.p_home), (r.away_c, 1 - r.p_home)):
            row = dict(sport=r.sport.upper(), date=r.date.date(), game=f"{r.away_c} at {r.home_c}", team=side, model=round(p, 3), note=r.note)
            if not k.empty:
                m = k[(k.sport == r.sport) & (k.home == r.home_c) & (k.away == r.away_c) & (k.side == side) &
                      (pd.to_datetime(k.date).dt.date.between(r.date.date() - dt.timedelta(days=1), r.date.date() + dt.timedelta(days=1)))]
                if len(m):
                    ask, bid = float(m.yes_ask.iloc[0]), float(m.yes_bid.iloc[0])
                    row.update(kalshi_bid=bid, kalshi_ask=ask, fee=kalshi_fee(ask), edge_after_fee=round(p - ask - kalshi_fee(ask), 3))
            rows.append(row)
    out = pd.DataFrame(rows)
    if "edge_after_fee" not in out: out["edge_after_fee"] = np.nan
    out = out.rename(columns={"edge_after_fee": "model_gap"})
    # Pick rule (changed Dec 18, 2026). In 2016-2026 backtests, games where the model beat the market by 5+ points won at the
    # market's rate, and the best weight on the model on top of the market was 0 in every season. So a model-vs-Kalshi gap
    # alone is not a pick. A pick needs Kalshi to be cheaper than the sportsbooks' consensus (the best predictor we have),
    # with the model on the same side. Sportsbook moneylines go in data/books_today.csv: sport,date,away,home,ml_home,ml_away.
    import books as bk
    good, rejected = bk.load(a.books)
    books = a.books if os.path.exists(a.books) else None
    games = out[["sport", "date", "game"]].drop_duplicates().copy()
    games["away"] = games.game.str.split(" at ").str[0]; games["home"] = games.game.str.split(" at ").str[1]
    hm = {}
    if "kalshi_ask" in out:
        h = out[out.team == out.game.str.split(" at ").str[1]].dropna(subset=["kalshi_ask"])
        hm = {(r.sport, pd.Timestamp(r.date).date(), r.game.split(" at ")[0], r.team): (r.kalshi_bid + r.kalshi_ask) / 2 for r in h.itertuples()}
    gm = bk.match(games[["sport", "date", "away", "home", "game"]], bk.consensus(good), hm)
    gm.loc[gm.odds_status == "no line", "odds_status"] = [bk.why_missing(d, a.date, sp) for d, sp in gm.loc[gm.odds_status == "no line", ["date", "sport"]].values]
    out = out.merge(gm[["sport", "date", "game", "books_p_home", "books_sources", "odds_status"]], on=["sport", "date", "game"], how="left")
    out["books_p"] = np.where(out.team == out.game.str.split(" at ").str[1], out.books_p_home, 1 - out.books_p_home).round(3)
    out = out.drop(columns="books_p_home")
    out["books_gap"] = (out.books_p - out.get("kalshi_ask", np.nan) - out.get("fee", np.nan)).round(3)
    # Dec 27, 2026 (mk's choice): the sportsbooks' no-vig chance is the win chance. The model no longer has to agree:
    # in every backtest the best weight on the model on top of the sportsbook line was 0. Its number stays as information.
    out["win_chance"] = out.books_p
    out["flag"] = np.where(out.books_gap >= BOOK_FLAG, "REVIEW", "")
    out.loc[(out.flag == "REVIEW") & out.note.str.contains("assumed out|not out yet", na=False), "flag"] = "REVIEW (check injuries first)"
    out["edge_after_fee"] = out.books_gap
    os.makedirs(f"{BASE}/reports/daily", exist_ok=True)
    out.to_csv(f"{BASE}/reports/daily/{a.date}.csv", index=False)
    # --- freshness of every input (Dec 19, 2026): each number in the sheet carries the time it was read ---
    import freshness as fr
    now_utc = dt.datetime.now(dt.timezone.utc)
    tips = {}
    for sport in ("nba", "nfl"):
        cols = ["date", "home", "away", "t"] if sport == "nba" else ["date", "home_team", "away_team", "t"]
        ff = pd.read_parquet(f"{D}/{sport}_features.parquet", columns=cols).rename(columns={"home_team": "home", "away_team": "away"})
        tt = pd.to_datetime(ff.t)
        tt = tt.dt.tz_localize("UTC") if sport == "nba" and tt.dt.tz is None else (tt.dt.tz_localize("America/New_York").dt.tz_convert("UTC") if tt.dt.tz is None else tt.dt.tz_convert("UTC"))
        for d0, h0, a0, t0 in zip(pd.to_datetime(ff.date).dt.date, ff.home, ff.away, tt): tips[(sport.upper(), d0, f"{a0} at {h0}")] = t0
    out["tip_utc"] = [tips.get((r.sport, pd.Timestamp(r.date).date(), r.game)) for r in out.itertuples()]
    k_t, k_how = (None, "API, live") if src.startswith("Kalshi public API") else fr.csv_asof(a.kalshi)
    if src.startswith("Kalshi public API"): k_t = now_utc
    b_t, b_how = fr.csv_asof(a.books)
    o_t, o_how, o_src = fr.outs_asof(a.outs)
    first_nba_tip = min([t for t, s_ in zip(out.tip_utc, out.sport) if s_ == "NBA" and t is not None and pd.notna(t) and t > now_utc], default=None)
    inputs = []
    for name, t, how, tip in (("Kalshi prices", k_t, k_how, first_nba_tip), ("Sportsbook odds", b_t, b_how, first_nba_tip),
                              ("Injury report", o_t, o_how + (f"; source: {o_src}" if o_src else ""), first_nba_tip)):
        st_, age, lim = fr.status(name, t, tip, now_utc)
        inputs.append((name, st_, t, how, age, lim))
    latest = {sp: pd.read_parquet(f"{D}/{sp}_features.parquet").query("done").date.max() for sp in ("nba", "nfl")}
    out["kalshi_read"] = np.where(out.get("kalshi_ask", pd.Series(np.nan, index=out.index)).notna(), fr.fmt(k_t), "")
    if good is not None and len(good):
        bt = good.assign(game=good.away + " at " + good.home).groupby("game").retrieved_at.min().to_dict()
        out["books_read"] = out.game.map(bt).fillna("")
    stale = {n for n, st_, *_ in inputs if st_ != "fresh"}
    if "Sportsbook odds" in stale or "Kalshi prices" in stale:
        out.loc[out.flag != "", "flag"] = ""
    elif "Injury report" in stale:
        out.loc[out.flag == "REVIEW", "flag"] = "REVIEW (check injuries first)"
    out["sell_at"] = np.where(out.flag != "", SELL_AT, np.nan)
    flagged = out[out.flag.str.startswith("REVIEW")].sort_values("edge_after_fee", ascending=False)
    with open(f"{BASE}/reports/daily/{a.date}.md", "w") as f:
        f.write(f"# Model vs Kalshi, {a.date}\nPrices: {src}. Review only; nothing was traded.\n"
                f"Win chance = the sportsbooks' no-vig chance. Pick rule: the win chance beats the Kalshi ask plus fee by at least {int(BOOK_FLAG*100)} points. "
                f"Sell target if a pick's live price reaches {int(SELL_AT*100)} cents.\n"
                + ("" if books else "No sportsbook odds file (data/books_today.csv) was given, so nothing can be flagged today.\n")
                + "The model's own chance (model, model_gap) is shown for information only and no longer decides picks: "
                "in 2016-2026 backtests it never added accuracy to the sportsbook line.\n\n")
        f.write(f"## Inputs and when they were read (sheet made {fr.fmt(now_utc)})\n")
        for name, st_, t, how, age, lim in inputs:
            f.write(f"- {name}: {st_.upper()}, read {fr.fmt(t)} ({how})"
                    + (f", {age:.1f} h old, limit {lim:g} h" if age is not None else "") + "\n")
        f.write(f"- Game results: NBA through {latest['nba']:%Y-%m-%d}, NFL through {latest['nfl']:%Y-%m-%d} (ESPN and nflverse data)"
                + (f"; could not refresh {', '.join(REFRESH_WARNINGS)}, so older saved copies were used" if REFRESH_WARNINGS else "") + "\n")
        if stale & {"Sportsbook odds", "Kalshi prices"}:
            f.write(f"- Nothing is flagged because {' and '.join(sorted(stale & {'Sportsbook odds', 'Kalshi prices'}))} "
                    "are missing or too old to act on.\n")
        elif "Injury report" in stale:
            f.write("- The injury report is missing or old, so every flag says check injuries first.\n")
        f.write("\n")
        f.write("## Flagged for review\n" + (md(flagged) if len(flagged) else "None today.") + "\n\n")
        near = out[(out.flag == "") & out.books_gap.notna()].sort_values("books_gap", ascending=False).head(3)
        if len(near):
            f.write(f"## Closest calls (below the bar, not picks)\nThe 3 sides closest to the {int(BOOK_FLAG*100)}-point bar. "
                    "They did not qualify; shown only so you can see where the numbers lean.\n")
            for r in near.itertuples():
                why = "gap below the bar" if r.books_gap < BOOK_FLAG else "an input was stale"
                f.write(f"- {r.sport} {r.date} {r.game}, {r.team}: Kalshi ask {r.kalshi_ask*100:.0f}c (read {r.kalshi_read}), "
                        f"sportsbooks {r.books_p:.1%} (read {getattr(r, 'books_read', '') or 'unknown'}), gap after fee {r.books_gap*100:+.1f} pts "
                        f"(the bar is +{int(BOOK_FLAG*100)}, so {max(BOOK_FLAG - r.books_gap, 0)*100:.1f} pts short; fee {r.fee*100:.0f}c), "
                        f"model {r.model:.0%} (information only); not a pick because: {why}.\n")
            f.write("\n")
        nba_flags = flagged[flagged.sport == "NBA"]
        if len(nba_flags):
            f.write("## Watch during the game (run on a computer that can reach ESPN and Kalshi)\n")
            for r in nba_flags.itertuples():
                home = r.game.split(" at ")[1]
                pre = r.books_p if r.team == home else 1 - r.books_p
                f.write(f"    python3 src/live.py --game \"{r.game}\" --date {r.date} --pregame {pre:.3f} --watch 120\n")
            f.write("Alerts need a fresh score and price; in replays, alerts from a score even a minute late lost money. "
                    f"Sell target for a pick: {int(SELL_AT*100)} cents.\n\n")
        if "kalshi_ask" in out:
            unpriced = gm[~gm.odds_status.str.startswith("ok") & gm.game.isin(out.dropna(subset=["kalshi_ask"]).game)]
            f.write(f"## Sportsbook odds check\n{len(gm[gm.game.isin(out.dropna(subset=['kalshi_ask']).game)]) - len(unpriced)} of "
                    f"{len(gm[gm.game.isin(out.dropna(subset=['kalshi_ask']).game)])} Kalshi games have a usable sportsbook line.\n")
            for r in unpriced.itertuples(): f.write(f"- {r.sport} {r.date} {r.game}: {r.odds_status}\n")
            for txt, why in rejected: f.write(f"- Odds row rejected ({why}): {txt}\n")
            f.write("\n")
        f.write("## All games\n" + md(out) + "\n")
    # running log of every flagged price, so later runs can check results and closing-line value
    if len(flagged):
        log = f"{BASE}/reports/flag_log.csv"
        flagged.assign(logged_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), price_source=src) \
               .to_csv(log, mode="a", header=not os.path.exists(log), index=False)
    # Price pairs (Dec 27, 2026): every game's Kalshi price next to the sportsbook chance, each with its read time, whether
    # or not the inputs were fresh enough to flag. Lets us measure how often and by how much Kalshi is cheaper than the books.
    import price_log as pl
    rows = pl.rows_from_sheet(out, now_utc, src)
    pl.add(rows, f"{BASE}/reports/price_log.csv")
    print(open(f"{BASE}/reports/daily/{a.date}.md").read())
    print(pl.to_block(rows))

if __name__ == "__main__":
    main()
