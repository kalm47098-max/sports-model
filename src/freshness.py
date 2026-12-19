"""When was each input read, and is it still fresh enough to act on?

Every external input to the review carries a read time:
  - data/kalshi_today.csv : optional column retrieved_at (UTC). Without it the file's save time is used.
  - data/books_today.csv  : column retrieved_at (UTC), one per row.
  - data/outs_today.txt   : a first line like  "# as of: 2026-12-19 15:40 UTC; source: NBA official injury report"
  - game results          : the latest finished game in the downloaded data.
A web-fetch tool may return a saved copy of a page and say so ("stored copy", with its time). That time, not the time
of the fetch, is the read time to record.
"""
import datetime as dt, os, re
import pandas as pd

# hours an input stays usable: (any time, within 3 hours of tip)
LIMITS = {"Kalshi prices": (6, 0.5), "Sportsbook odds": (12, 2), "Injury report": (12, 3)}
NEAR_TIP_H = 3


def utc(t):
    t = pd.Timestamp(t); return (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")).to_pydatetime()


def file_time(path):
    return dt.datetime.fromtimestamp(os.path.getmtime(path), dt.timezone.utc)


def csv_asof(path):
    """Oldest retrieved_at in the file (the weakest link), else the file's save time. Returns (time, how_known)."""
    if not os.path.exists(path): return None, "missing"
    d = pd.read_csv(path, dtype=str)
    if "retrieved_at" in d and d.retrieved_at.notna().any():
        ts = [utc(x) for x in d.retrieved_at.dropna() if str(x).strip()]
        if ts: return min(ts), "read time in the file"
    return file_time(path), "file save time (read time not recorded)"


def outs_asof(path):
    if not os.path.exists(path): return None, "missing", ""
    for line in open(path):
        m = re.match(r"#\s*as of:\s*([^;]+?)\s*(?:UTC)?\s*(?:;\s*source:\s*(.+))?$", line.strip(), re.I)
        if m: return utc(m.group(1)), "as-of line in the file", (m.group(2) or "").strip()
    return file_time(path), "file save time (no as-of line)", ""


def status(name, t, first_tip=None, now=None):
    """'fresh', 'stale' or 'missing', with the age in hours and the limit that applied."""
    now = now or dt.datetime.now(dt.timezone.utc)
    if t is None: return "missing", None, None
    age = (now - t).total_seconds() / 3600
    lim, near = LIMITS.get(name, (24, 24))
    if first_tip is not None and 0 <= (first_tip - now).total_seconds() / 3600 <= NEAR_TIP_H: lim = near
    return ("fresh" if age <= lim else "stale"), age, lim


def fmt(t): return "unknown" if t is None else f"{t:%Y-%m-%d %H:%M} UTC"
