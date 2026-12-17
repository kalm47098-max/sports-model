"""Score past flagged picks against final results. READ ONLY.

    python3 src/grade.py

Reads reports/flag_log.csv (written by daily.py), keeps the first logged price for each pick,
looks up the final score, and writes reports/graded.csv plus a short summary in reports/graded.md.
Profit is per $1 Kalshi contract bought at the logged ask: a win pays 1 - ask - fee, a loss costs ask + fee."""
import os
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = f"{BASE}/data"; R = f"{BASE}/reports"

def results():
    nba = pd.read_parquet(f"{D}/nba_features.parquet", columns=["date", "home", "away", "done", "home_win"])
    nfl = pd.read_parquet(f"{D}/nfl_features.parquet", columns=["date", "home_team", "away_team", "done", "home_win"])
    fix = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
    nfl = nfl.assign(home=nfl.home_team.replace(fix), away=nfl.away_team.replace(fix))
    out = pd.concat([nba.assign(sport="NBA"), nfl.assign(sport="NFL")])[["sport", "date", "home", "away", "done", "home_win"]]
    out["game"] = out.away + " at " + out.home; out["date"] = pd.to_datetime(out.date).dt.date.astype(str)
    return out[out.done]

def main():
    log = f"{R}/flag_log.csv"
    if not os.path.exists(log):
        print("No flagged picks logged yet."); return
    f = pd.read_csv(log).drop_duplicates(["sport", "date", "game", "team"], keep="first")
    g = f.merge(results(), on=["sport", "date", "game"], how="left")
    g["won"] = (g.team == g.home).where(g.home_win == 1, g.team == g.away).where(g.done.notna())
    g["profit"] = (1 - g.kalshi_ask - g.fee).where(g.won == True, -(g.kalshi_ask + g.fee)).where(g.won.notna())
    keep = ["sport", "date", "game", "team", "model", "kalshi_ask", "fee", "edge_after_fee", "flag", "won", "profit"]
    g[keep].to_csv(f"{R}/graded.csv", index=False)
    done = g[g.won.notna()]
    lines = [f"# Flagged picks so far\n", f"{len(g)} picks logged, {len(done)} finished, {len(g) - len(done)} still to play.\n"]
    for name, part in (("All finished", done), ("Injuries confirmed (plain REVIEW)", done[done.flag == "REVIEW"])):
        if len(part):
            lines.append(f"- **{name}:** {int(part.won.sum())}-{int((~part.won.astype(bool)).sum())}, "
                         f"profit {part.profit.sum():+.2f} per $1 contract ({part.profit.sum() / (part.kalshi_ask + part.fee).sum():+.1%} on money staked), "
                         f"model expected {part.model.sum():.1f} wins")
    lines.append("\nAbout 100 finished picks are needed before the record says much about real edge.")
    open(f"{R}/graded.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
