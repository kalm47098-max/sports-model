"""Saved price pairs: each game's Kalshi price next to the sportsbook no-vig chance, with the time each was read.

One row per game, prices for the home team. The nightly review (src/daily.py) adds tonight's rows to
reports/price_log.csv and prints them between BEGIN PRICE ROWS / END PRICE ROWS, so a run on a fresh copy of the code
can pass them on to be kept elsewhere.

    python3 src/price_log.py add < block.txt     # add rows pasted from a nightly run's output (repeats are ignored)
    python3 src/price_log.py summary              # how often, and by how much, Kalshi was cheaper than the books
"""
import os, sys, io, datetime as dt
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = f"{BASE}/reports/price_log.csv"
COLS = ["logged_at", "sport", "date", "game", "tip_utc", "kalshi_home_bid", "kalshi_home_ask", "kalshi_away_bid",
        "kalshi_away_ask", "kalshi_read", "books_p_home", "books_sources", "books_read", "model_p_home"]
KEY = ["sport", "date", "game", "kalshi_read", "books_read"]


def _fmt(t):
    if t is None or (isinstance(t, float) and np.isnan(t)) or pd.isna(t): return ""
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%d %H:%M UTC") if pd.Timestamp(t).tzinfo else str(t)


def rows_from_sheet(out, now_utc, src=""):
    rows = []
    for (sport, date, game), g in out.groupby(["sport", "date", "game"], sort=False):
        away, home = game.split(" at ")
        h, a_ = g[g.team == home], g[g.team == away]
        get = lambda d, c: (float(d[c].iloc[0]) if len(d) and c in d and pd.notna(d[c].iloc[0]) else np.nan)
        r = dict(logged_at=now_utc.strftime("%Y-%m-%d %H:%M UTC"), sport=sport, date=str(date), game=game,
                 tip_utc=_fmt(h.tip_utc.iloc[0]) if len(h) and "tip_utc" in h else "",
                 kalshi_home_bid=get(h, "kalshi_bid"), kalshi_home_ask=get(h, "kalshi_ask"),
                 kalshi_away_bid=get(a_, "kalshi_bid"), kalshi_away_ask=get(a_, "kalshi_ask"),
                 kalshi_read=(h.kalshi_read.iloc[0] if len(h) and "kalshi_read" in h else "") or "",
                 books_p_home=get(h, "books_p"), books_sources=(h.books_sources.iloc[0] if len(h) and "books_sources" in h and pd.notna(h.books_sources.iloc[0]) else ""),
                 books_read=(h.books_read.iloc[0] if len(h) and "books_read" in h and pd.notna(h.books_read.iloc[0]) else "") or "",
                 model_p_home=get(h, "model"))
        if np.isnan(r["kalshi_home_ask"]) and np.isnan(r["books_p_home"]): continue
        rows.append(r)
    return pd.DataFrame(rows, columns=COLS)


def add(rows, path=LOG):
    rows = rows[COLS]
    old = pd.read_csv(path, dtype=str) if os.path.exists(path) else pd.DataFrame(columns=COLS)
    both = pd.concat([old, rows.astype(str).replace("nan", "")], ignore_index=True)
    both = both.drop_duplicates(subset=KEY, keep="first")
    os.makedirs(os.path.dirname(path), exist_ok=True); both.to_csv(path, index=False)
    return len(both) - len(old)


def to_block(rows):
    return "BEGIN PRICE ROWS\n" + rows[COLS].to_csv(index=False, float_format="%.3f").strip() + "\nEND PRICE ROWS"


def from_block(text):
    a, b = text.find("BEGIN PRICE ROWS"), text.find("END PRICE ROWS")
    body = text[a + len("BEGIN PRICE ROWS"):b] if a >= 0 and b > a else text
    df = pd.read_csv(io.StringIO(body.strip()), dtype=str).fillna("")
    missing = [c for c in COLS if c not in df]
    if missing: raise SystemExit(f"Not price rows: missing columns {missing}")
    return df


def summary(path=LOG):
    fee = lambda p: np.ceil(np.round(7 * p * (1 - p), 6)) / 100
    d = pd.read_csv(path)
    d = d.dropna(subset=["kalshi_home_ask", "kalshi_away_ask", "books_p_home"])
    if d.empty: return "No games yet with both a Kalshi price and a sportsbook chance."
    t = lambda c: pd.to_datetime(d[c].str.replace(" UTC", ""), errors="coerce")
    d["gap_min"] = (t("kalshi_read") - t("books_read")).dt.total_seconds() / 60
    home = d.books_p_home - d.kalshi_home_ask - fee(d.kalshi_home_ask)
    away = (1 - d.books_p_home) - d.kalshi_away_ask - fee(d.kalshi_away_ask)
    d["best"] = np.maximum(home, away)
    L = [f"{len(d)} games with both prices, {d.date.min()} to {d.date.max()}.",
         f"Kalshi cheaper than the books after the fee on either side: {(d.best > 0).mean():.0%}; by 3+ points: {(d.best >= .03).mean():.0%}.",
         f"Median best gap {d.best.median()*100:+.1f} points; median time between the two reads {d.gap_min.abs().median():.0f} minutes."]
    near = d[d.gap_min.abs() <= 60]
    if len(near): L.append(f"Read within an hour of each other ({len(near)} games): 3+ point gap in {(near.best >= .03).mean():.0%}.")
    return "\n".join(L)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if cmd == "add":
        n = add(from_block(sys.stdin.read()))
        print(f"Added {n} new rows to {os.path.relpath(LOG, BASE)}.")
    else:
        print(summary())
