"""In-game NBA win probability: pregame chance + score margin + time left + possession.

Fit on 2023-24 and 2024-25 play-by-play, tested on 2025-26 and 2026-27 so far.
Writes data/live_model.json (coefficients used by src/live.py) and reports/nba_live_model.md.
Run: python3 src/live_model.py   (needs fetch_data.py --research for the play-by-play)
"""
import json, os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D, R = f"{BASE}/data", f"{BASE}/reports"
TOTAL = 2880.0


def features(margin, secs_left, pre_p, poss):
    """margin = home minus away; secs_left in regulation (0 at the end, overtime counts as 0+);
    pre_p = pregame home chance; poss = +1 home has the ball, -1 away, 0 unknown."""
    frac = np.clip(np.asarray(secs_left, float) / TOTAL, 0, 1)
    s = np.sqrt(frac + 1 / TOTAL * 30)            # floor so the last seconds don't divide by zero
    pre = np.log(np.clip(pre_p, 1e-3, 1 - 1e-3) / (1 - np.clip(pre_p, 1e-3, 1 - 1e-3)))
    m = np.asarray(margin, float); po = np.asarray(poss, float)
    return np.c_[m / s, pre * np.sqrt(frac), pre * frac, po / s, m / s * (1 - frac)]


def load_snapshots():
    pre = pd.read_parquet(f"{D}/nba_backtest_preds.parquet")[["game_id", "p_mkt", "p_ens", "home_win"]]
    pre["game_id"] = pre.game_id.astype(str)
    feats = pd.read_parquet(f"{D}/nba_features.parquet", columns=["game_id", "home_win", "done", "season_type"])
    feats["game_id"] = feats.game_id.astype(str)
    out = []
    for f in sorted(os.listdir(f"{D}/nba_pbp")):
        p = pd.read_parquet(f"{D}/nba_pbp/{f}", columns=["game_id", "season", "season_type", "home_score", "away_score",
                                                       "end_game_seconds_remaining", "period_number", "offense_team_id",
                                                       "home_team_id", "away_team_id", "sequence_number"])
        p = p[p.season_type == 2].copy(); p["game_id"] = p.game_id.astype(str)
        p = p.sort_values(["game_id", "sequence_number"])
        p = p.dropna(subset=["end_game_seconds_remaining", "home_score", "away_score"])
        p["secs_left"] = p.end_game_seconds_remaining.clip(lower=0)
        p.loc[p.period_number > 4, "secs_left"] = 0
        p["bucket"] = (p.secs_left // 20).astype(int)            # one snapshot per 20 seconds of game time
        p = p.groupby(["game_id", "bucket"]).tail(1)
        p["margin"] = p.home_score - p.away_score
        p["poss"] = np.where(p.offense_team_id == p.home_team_id, 1, np.where(p.offense_team_id == p.away_team_id, -1, 0))
        out.append(p[["game_id", "season", "secs_left", "margin", "poss", "period_number"]])
    s = pd.concat(out)
    s = s.merge(feats[feats.done][["game_id", "home_win"]], on="game_id").merge(pre[["game_id", "p_mkt", "p_ens"]], on="game_id", how="left")
    return s


def main():
    s = load_snapshots()
    s["pre"] = s.p_mkt.fillna(s.p_ens)
    s = s.dropna(subset=["pre"])
    tr, te = s[s.season <= 2025], s[s.season >= 2026]
    m = LogisticRegression(C=10, max_iter=3000).fit(features(tr.margin, tr.secs_left, tr.pre, tr.poss), tr.home_win)
    p = m.predict_proba(features(te.margin, te.secs_left, te.pre, te.poss))[:, 1]
    # baseline: normal model, sd 17 over the full game, pregame spread from the pregame chance
    spread = norm.ppf(np.clip(te.pre, 1e-3, 1 - 1e-3)) * 13.5
    frac = te.secs_left / TOTAL
    base = norm.cdf((te.margin + spread * frac) / (17 * np.sqrt(frac + 1e-4)))
    lines = ["# NBA in-game win chance model\n",
             f"Trained on {tr.game_id.nunique():,} games (2023-24, 2024-25), tested on {te.game_id.nunique():,} games "
             "(2025-26 and 2026-27 to date), one snapshot every 20 seconds of game time.\n",
             "| model | log loss | Brier |\n|---|---|---|",
             f"| score + time + pregame (normal model, sd 17) | {log_loss(te.home_win, base.clip(1e-6, 1-1e-6)):.4f} | {brier_score_loss(te.home_win, base):.4f} |",
             f"| fitted: + possession and late-game terms | {log_loss(te.home_win, p):.4f} | {brier_score_loss(te.home_win, p):.4f} |",
             "\n## Calibration on the test games (fitted model)\n", "| predicted | games' actual win rate | snapshots |\n|---|---|---|"]
    te = te.assign(p=p)
    for lo in np.arange(0, 1, 0.1):
        q = te[(te.p >= lo) & (te.p < lo + 0.1)]
        lines.append(f"| {lo:.0%}-{lo+0.1:.0%} | {q.home_win.mean():.1%} | {len(q):,} |")
    lines.append("\n## By quarter (test games)\n\n| quarter | log loss | accuracy |\n|---|---|---|")
    for qn in (1, 2, 3, 4):
        q = te[te.period_number == qn]
        lines.append(f"| {qn} | {log_loss(q.home_win, q.p):.4f} | {((q.p > .5) == q.home_win).mean():.1%} |")
    json.dump({"coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0])}, open(f"{D}/live_model.json", "w"))
    open(f"{R}/nba_live_model.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
