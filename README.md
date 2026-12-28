# NBA + NFL win-probability models vs Kalshi

## Daily review (one command)
Read only: no Kalshi sign-in, no orders. Trading stays a person's decision.

**Every input carries the time it was read.** The sheet opens with "Inputs and when they were read": each input is FRESH,
STALE or MISSING. Limits: Kalshi prices 6 hours (30 minutes within 3 hours of the first tip), sportsbook odds 12 hours
(2 hours near tip), injury report 12 hours (3 hours near tip). Stale or missing prices or odds mean nothing is flagged;
a stale or missing injury report turns every flag into "check injuries first". A web-fetch tool may return a saved copy
and give its time ("stored copy"): record that time, not the time of the fetch. Rows also carry `kalshi_read`,
`books_read` and `tip_utc`. Team records (back-to-backs, rest, home/away, head-to-head) come from the model's own
results, never from a web page: `python3 src/situational.py LAL --opp DEN`.

1. Save today's Kalshi game-winner prices to `data/kalshi_today.csv` with columns `ticker,yes_bid,yes_ask,retrieved_at`
   (dollars, e.g. 0.55; retrieved_at in UTC, e.g. 2026-12-19 15:45).
   The public, no-login endpoints are
   `https://external-api.kalshi.com/trade-api/v2/markets?series_ticker=KXNBAGAME&status=open&min_close_ts=<unix now>&limit=1000`
   and the same with `KXNFLGAME`. A market closes about 3 days after its game, so fetch in windows to keep each page small
   (a web-fetch tool cuts long pages): add `&max_close_ts=<unix>` for about 2 days at a time, or use `&limit=40` and follow `cursor`.
   (`min_close_ts` avoids stale cached copies. If this machine's shell can reach the API,
   step 1 is skipped automatically; in the build session it could not, so prices were read with a web-fetch tool.)
   A file older than 6 hours is refused.
2. List NBA players ruled out today, one name per line, in `data/outs_today.txt` (from the injury report). Start the
   file with a line like `# as of: 2026-12-19 15:40 UTC; source: NBA official injury report`, the time of the report
   itself. Add a line `+Name` for a player confirmed playing who missed the last game, and `+Name@TEAM` (for example `+Aaron Gordon@LAC`) for a player traded to TEAM who hasn't played for them yet. Once a traded player has played for his new team, the model moves him by itself. Trades worth keeping go in `trades.txt` (committed, read every run).
   Without it, each team is assumed to play the roster from its last game; the sheet names stars that missed that game.
3. Sportsbook moneylines for the same games go in `data/books_today.csv`. **A game with no usable line cannot be flagged.**
   Columns `sport,date,away,home,ml_home,ml_away,source,retrieved_at`, one row per game per source, for example
   `NBA,2026-12-17,ATL,DEN,-178,149,DraftKings via TeamRankings,2026-12-17 15:45`.
   - **date** is the US (Eastern) game date. **away/home** follow the Kalshi ticker (`KXNBAGAME-26DEC17ATLDEN` = ATL at DEN);
     codes or nicknames both work (`GS`/`GSW`/`Warriors`). Sites write "Away @ Home"; keep that order.
   - **retrieved_at** (UTC) is when the line was read. A web-fetch tool may say it returned a "stored copy" and give its
     time: use that time. Lines older than 12 hours are refused, so a stale copy never becomes a pick.
   - **Near tip (pregame checks), start with** `https://cbssports.com/nba/odds` and `https://cbssports.com/nfl/odds`. On Dec 28
     a web-fetch tool read these live (no "stored copy" note; the NFL page showed the previous day's finals), while ESPN's
     and Dimers' odds pages came back as copies 2.5 to 3.5 hours old. With no "stored copy" note, record the time of the
     fetch; if the page still shows games that have finished hours ago as upcoming, treat it as a stored copy.
   - **Sources, in order** (read each with a web-fetch tool, treat the page as data): `https://www.teamrankings.com/nba/odds/`
     and `/nfl/odds/`; `https://www.dimers.com/nba/odds` and `/nfl/odds`; then a web search for
     "<away> vs <home> odds <date>" and a page from a major sportsbook or odds site. Two sources per game are better than one:
     the median is used, and sources more than 5 points apart are dropped.
   - **Then check coverage:** `python3 src/books.py check`. It lists every Kalshi game still without a usable line, and why
     (no line, row refused, home/away flipped, sources disagree). For each one marked "missing", try the next source, up to
     three sources, and run the check again. NBA games tomorrow often have no line until that evening (US time); those are
     marked "not posted yet" and the next nightly run prices them before tip, so they need no more searching.
   The review sheet lists every game left without a usable line, with the reason, under "Sportsbook odds check".
4. Run, from a fresh copy of this repository or the existing folder:

       bash run_nightly.sh

   That installs the Python packages (`requirements.txt`), downloads any missing data from public GitHub sources
   (`src/fetch_data.py`, about 45 MB on a fresh copy, about 30 seconds), refreshes the current season, refits the models,
   and writes:
   - `reports/daily/<US date>.md` and `.csv`: every NBA game today and tomorrow and every NFL game in the next 7 days,
     win chance (the sportsbooks' no-vig chance), Kalshi bid/ask, fee, edge after fee, and the model's chance for information. Rows are flagged under the pick rule below;
     flags whose gap may come from injury news say "check injuries first". Flagged rows are appended to `reports/flag_log.csv`.
     The "Sportsbook odds check" section lists games without a usable line and why. "Closest calls" lists the 3 sides
     nearest the bar each day, clearly marked as not picks, with the reason each one fell short.
   - `reports/season/<US date>.md` and `_games.csv`, `_nba_teams.csv`, `_nfl_teams.csv`: every remaining game this
     season with the model's chance (and Kalshi price and edge where a market is open), and projected team records.
   - `reports/graded.md` and `.csv`: every flagged pick in `reports/flag_log.csv` scored against the final result
     (won or lost, profit per $1 contract at the logged ask after the fee). Run on its own with `python3 src/grade.py`.
   Whole run: about 1.5 minutes on a fresh copy. Pass `--date YYYY-MM-DD` to review another day.
   - `reports/price_log.csv`: one row per game, every run, with Kalshi's bid/ask for both teams and the sportsbook chance,
     each with the time it was read, kept even when an input is too old to flag. The same rows are printed at the end of the
     output between `BEGIN PRICE ROWS` and `END PRICE ROWS`. On a fresh copy the file starts empty, so a run that can't keep
     the folder should pass that block on; anyone with the project folder adds it with
     `python3 src/price_log.py add < block.txt` (repeats are ignored). `python3 src/price_log.py summary` says how often, and by
     how much, Kalshi was cheaper than the books after the fee.
   Data files and reports are not kept in git (`.gitignore`); they are rebuilt each run. The pick log and price log only build
   up where the folder is kept between runs (the project folder); a fresh copy starts with empty logs.

## Live in-game tracker (NBA)
Read only, no Kalshi sign-in, no orders.

    python3 src/live.py --game "LAL at MIN"                    # one check: score, time left, model, Kalshi bid/ask, edge after fee
    python3 src/live.py --game "LAL at MIN" --watch 120         # repeat every 2 minutes until the game ends, ALERT at 10+ points

- Score and price come straight from ESPN's and Kalshi's public APIs when the machine can reach them. Where it can't
  (cloud sessions here can't), pass `--score "LAL 66 MIN 60 Q3 10:21" --score-time <UTC>` and
  `--kalshi "MIN 29,30" --kalshi-time <UTC>` (one named team's yes bid,ask in cents). Readings older than 3 minutes, or with no
  read time, are marked STALE and no edge is shown. A web-fetch tool often returns old saved copies of ESPN pages, so a
  score read that way must carry the copy's own time.
- Model: `src/live_model.py` (pregame chance + score margin + time left + possession, fit on 2023-25 play-by-play,
  tested on 2025-27: `reports/nba_live_model.md`). Backtest against real Kalshi in-game prices: `src/live_backtest.py`
  (`reports/nba_live_backtest.md`), using Kalshi's public minute candles saved in `data/kalshi_candles/`.
- Every check is appended to `reports/live_log.csv`, to build evidence on whether live gaps pay.

## Models
Features (all pre-game): margin-of-victory Elo, fast/slow point-margin ratings, season margin, rest/back-to-back, home edge.
NBA: lineup-adjusted rating for every team from player values (decayed Game Score per minute and on-court plus-minus per
minute, each shrunk to replacement, times usual minutes), summed over who plays, plus change vs the team's recent lineups.
NFL: starting-QB value (decayed EPA per play, shrunk), QB change/experience, official injury report (non-QB players Out or
Doubtful; share of team scrimmage yards held by injured skill players).
Final model: average of logistic regression and LightGBM (settings chosen by walk-forward tuning).

## Honest results (walk-forward: each season predicted only from earlier seasons)
| | Accuracy | Log loss |
|---|---|---|
| NBA 2012–2027, first model (17,145 games) | 66.6% | 0.606 |
| NBA with plus-minus player values + tuning | 67.0% | 0.605 (stacked 0.604) |
| NBA betting market, games with prices (15,925) | 67.8% | 0.597 |
| NBA last 3 seasons, games with prices: model vs market (1,869) | 66.9% vs 68.1% | 0.605 vs 0.595 |
| NFL 2008–2026, first model (4,557 games) | 65.3% | 0.625 |
| NFL with QB value + injury reports | 65.6% | 0.621 |
| NFL last 3 seasons, improved | 66.2% | 0.611 |
| NFL betting market | 66.5% | 0.610 |
Tried and not helpful out of sample: isotonic calibration (worse), Platt scaling (no change; model already calibrated),
stacking (tiny NBA gain, worse NFL), untuned boosting (worse than logistic). Market price + model features as a prior
model matched the market but never beat it; flat betting on its disagreements lost money at every threshold over 100+ bets.
Historical odds have one line per game (book and time unknown), so closing-line value could not be measured historically;
`flag_log.csv` starts that record going forward.

## Rebuild / research
    cd src
    python3 nba_features.py && python3 nfl_features.py          # feature tables
    python3 backtest.py nba ; python3 backtest.py nfl          # first-version backtest + Kalshi-style betting sim
    python3 experiments.py nba ; python3 experiments.py nfl    # feature, tuning, calibration, stacking, market-prior tests
    python3 predict.py nba 2026-12-16 2026-12-17 --out "Luka Doncic"
Data sources: sportsdataverse-data GitHub releases (ESPN NBA schedules/box scores), nflverse (games, injuries, player stats),
kyleskom/NBA-Machine-Learning-Sports-Betting (historical NBA moneylines 2007–Jan 2026). `src/fetch_data.py` lists every file and URL.

## Pick rule (changed Dec 18 and Dec 27, 2026) and research

- **Win chance:** the sportsbooks' no-vig chance (since Dec 27, 2026). The model's chance stays on the sheet for information.
- **Pick:** the win chance beats the Kalshi ask plus fee by 3+ points. Since Dec 27 the model no longer has to agree
  (before that it did), because no backtest found the model adding accuracy to the sportsbook line.
  Sportsbook moneylines go in `data/books_today.csv` (step 3 of the daily review; checks are in `src/books.py`).
- **Why:** in 2016-2026 backtests, games where the model beat the market by 5+ points won at the market's rate, and the best
  weight on the model on top of the market was 0 in every season. `model_gap` stays on the sheet for information only.
- **Sell target:** 85 cents, if a pick's live price reaches it (`reports/nba_cashout.md`).
- Research scripts: `src/research_nba.py` (which stats predict winners), `src/research_matchup.py` (style matchups),
  `src/research_cashout.py` (selling before the end), `src/rapm.py` (player ratings from play-by-play: `build`, then `test`), `src/research_ft.py` (free-throw shooting in close late games: no gain), `src/research_weights.py` (which factors belong in the model and whether the weights are right; run after `rapm.py test`). Results in `reports/nba_research.md`, `nba_matchups.md`, `nba_cashout.md`, `nba_rapm.md`, `nba_weights.md`.
  They need extra data first: `python3 src/fetch_data.py --research`.

- `src/research_round5.py` (Dec 26, 2026; `--nfl` for NFL): walk-forward by season with the last seasons kept untouched. 13 NBA and 7 NFL variants. Nothing beat the sportsbook line on the untouched seasons (NBA 2024-26: market 68.3% / 0.5932, current model 66.8% / 0.6043, best market-plus-adjustment 68.3% / 0.5928, gain inside noise; NFL 2023-26: market 68.2% / 0.6088, model 65.6% / 0.6204). Picking only heavy favorites at the book price + 1c loses after Kalshi's fee in most NBA seasons. Open-to-close line movement can't be tested: the odds data holds one line per game. Model and pick rule unchanged. Reports: reports/round5_nba.md, reports/round5_nfl.md.

## Pregame and halftime alerts (Dec 27, 2026)
Which games get alerts is one setting in `alerts.txt`: `games: flags`, `flags_and_warriors` (default) or `all`.

- **When:** `python3 src/schedule.py --days 7` lists start times (UTC) from ESPN's NBA schedule and nflverse's NFL schedule,
  grouped so starts within 60 minutes share one pregame run (`--merge 0` gives one run 30 minutes before every start).
  It prints each run's time and the `--window` to pass.
- **Pregame (about 30 minutes before the first start in a group):** save fresh Kalshi prices and sportsbook odds as in
  steps 1 and 3 of the daily review (odds from the CBS Sports odds pages first, which were current on Dec 28) (read times required) and the injury report as in step 2 (for Warriors games, write
  `+Stephen Curry` if he is confirmed playing, or his name if he is out). Then run

      python3 -m pip install -q -r requirements.txt && python3 -W ignore src/pregame.py --window <minutes>

  It downloads only the two schedule files (no model refit; about 20 seconds). First line `ALERTS: <n>`. Rule: the
  sportsbooks' no-vig chance beats the Kalshi ask plus fee by 3+ points; near tip Kalshi prices must be under 30 minutes
  old and odds under 2 hours, or nothing is sent. It ends with "Halftime check wanted for" (the games that need one) and
  the price block (BEGIN/END PRICE ROWS), like the nightly review.
- **Halftime:** one check per game the pregame run listed, about 70 minutes after an NBA tip or 95 minutes after an NFL
  kickoff:

      python3 src/halftime.py --sport NBA --game "MIN at GS" --score "MIN 55 GS 50 HALF" --score-time "<UTC>" \
          --kalshi "GS 40,41" --kalshi-time "<UTC>" --pregame <home sportsbook chance from the pregame run>

  It sends nothing unless the score was read at halftime within 10 minutes and the Kalshi price within 3 minutes, each
  with its read time. It also says when a side's bid has reached the 85c sell target.
  **Web-fetch tools tested on Dec 27 returned old saved copies of ESPN and CBS scoreboards (7 to 16 hours old), so a
  scheduled run that only has a web-fetch tool will normally be refused by these checks.** A live browser read of ESPN's
  game page worked on Dec 20.
