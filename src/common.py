"""Shared rating systems, metrics and evaluation helpers."""
import math
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb

def american_to_prob(ml):
    ml = pd.to_numeric(ml, errors="coerce")
    return np.where(ml < 0, -ml / (-ml + 100), 100 / (ml + 100))

def american_to_decimal(ml):
    ml = pd.to_numeric(ml, errors="coerce")
    return np.where(ml < 0, 1 + 100 / -ml, 1 + ml / 100)

def devig(ml_home, ml_away):
    ph, pa = american_to_prob(ml_home), american_to_prob(ml_away)
    return ph / (ph + pa)

def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))

def metrics(y, p):
    y = np.asarray(y, float); p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return dict(n=len(y), acc=float(np.mean((p > 0.5) == (y == 1))),
                brier=float(np.mean((p - y) ** 2)),
                logloss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))))

def calibration_table(y, p, bins=10):
    df = pd.DataFrame(dict(y=y, p=p))
    df["bin"] = pd.cut(df.p, np.linspace(0, 1, bins + 1), include_lowest=True)
    return df.groupby("bin", observed=True).agg(n=("y", "size"), pred=("p", "mean"), actual=("y", "mean")).round(3)

def run_ratings(games, sport):
    """games: DataFrame sorted by time with home_id, away_id, home_score, away_score, season, neutral, done.
    Adds pre-game features: elo_diff (incl. home edge), margin-rating diffs (fast & slow), learned hca.
    Ratings update only on completed games, so features are always pre-game."""
    if sport == "nba":
        K, HFA, carry, mean = 20.0, 100.0, 0.75, 1505.0
        k_fast, k_slow, h0 = 0.10, 0.035, 3.0
    else:
        K, HFA, carry, mean = 20.0, 48.0, 2 / 3, 1505.0
        k_fast, k_slow, h0 = 0.12, 0.05, 2.5
    elo, rf, rs = {}, {}, {}
    hca = h0
    last_season = {}
    out = {k: [] for k in ["elo_diff", "elo_p", "mr_fast", "mr_slow", "hca"]}
    for g in games.itertuples(index=False):
        for t in (g.home_id, g.away_id):
            if t not in elo:
                elo[t], rf[t], rs[t] = mean, 0.0, 0.0
            if last_season.get(t) is not None and last_season[t] != g.season:
                elo[t] = carry * elo[t] + (1 - carry) * mean
                rf[t] *= 0.6; rs[t] *= 0.75
            last_season[t] = g.season
        h = 0.0 if g.neutral else HFA
        d = elo[g.home_id] + h - elo[g.away_id]
        hc = 0.0 if g.neutral else hca
        out["elo_diff"].append(d)
        out["elo_p"].append(1 / (1 + 10 ** (-d / 400)))
        out["mr_fast"].append(rf[g.home_id] - rf[g.away_id] + hc)
        out["mr_slow"].append(rs[g.home_id] - rs[g.away_id] + hc)
        out["hca"].append(hc)
        if not g.done:
            continue
        mov = g.home_score - g.away_score
        res = 1.0 if mov > 0 else (0.5 if mov == 0 else 0.0)
        pe = 1 / (1 + 10 ** (-d / 400))
        dw = d if mov > 0 else -d
        if sport == "nba":
            mult = ((abs(mov) + 3) ** 0.8) / (7.5 + 0.006 * dw)
        else:
            mult = math.log(abs(mov) + 1) * 2.2 / (dw * 0.001 + 2.2)
        delta = K * mult * (res - pe)
        elo[g.home_id] += delta; elo[g.away_id] -= delta
        cap = 25 if sport == "nba" else 21
        m = max(-cap, min(cap, mov))
        for r, k in ((rf, k_fast), (rs, k_slow)):
            err = m - (r[g.home_id] - r[g.away_id] + hc)
            r[g.home_id] += k * err / 2; r[g.away_id] -= k * err / 2
        if not g.neutral:
            hca += 0.002 * (m - (rs[g.home_id] - rs[g.away_id] + hca))
    for k, v in out.items():
        games[k] = v
    return games

# LightGBM settings chosen by walk-forward tuning in experiments.py (Dec 16, 2026)
TUNED = {"nba": dict(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=300),
         "nfl": dict(n_estimators=400, learning_rate=0.02, num_leaves=4, min_child_samples=50)}

def make_models(sport=None):
    p = TUNED.get(sport, dict(n_estimators=300, learning_rate=0.02, num_leaves=8, min_child_samples=80))
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)),
        "lightgbm": lgb.LGBMClassifier(**p, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1),
    }

BLEND = {}
def rolling_backtest(df, features, test_seasons, min_train_season):
    """For each test season, train on all completed games from earlier seasons only."""
    preds = []
    for s in test_seasons:
        tr = df[(df.season < s) & (df.season >= min_train_season) & df.done]
        te = df[(df.season == s) & df.done].copy()
        if te.empty:
            continue
        for name, m in make_models().items():
            m.fit(tr[features], tr.home_win)
            te["p_" + name] = m.predict_proba(te[features])[:, 1]
        # Elo-only baseline: one-feature logistic on elo_diff, fit on the same training data
        b = LogisticRegression().fit(tr[["elo_diff"]], tr.home_win)
        te["p_elo"] = b.predict_proba(te[["elo_diff"]])[:, 1]
        te["p_ens"] = (te.p_logistic + te.p_lightgbm) / 2
        # Market blend: does the model add anything to the market? fit on earlier seasons with odds
        trm = tr[tr.p_mkt.notna()]
        if len(trm) > 500 and te.p_mkt.notna().any():
            X = np.c_[logit(trm.p_mkt), logit(_oof_like(trm, features))]
            bl = LogisticRegression().fit(X, trm.home_win)
            tem = te.p_mkt.notna()
            te.loc[tem, "p_blend"] = bl.predict_proba(np.c_[logit(te.loc[tem, "p_mkt"]), logit(te.loc[tem, "p_ens"])])[:, 1]
            te.attrs.setdefault("blend_coef", {})[s] = bl.coef_[0].tolist()
        preds.append(te)
        _bc = te.attrs.get("blend_coef", {}); BLEND.update(_bc)
    out = pd.concat(preds); out.attrs["blend_coef"] = dict(BLEND); return out

def _oof_like(trm, features):
    """Out-of-season predictions for the blend's training rows: for each season, a model fit on earlier seasons."""
    p = pd.Series(np.nan, index=trm.index)
    for s in sorted(trm.season.unique()):
        prior = trm[trm.season < s]
        if len(prior) < 1000:
            prior = trm[trm.season != s]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(prior[features], prior.home_win)
        idx = trm.season == s
        p[idx] = m.predict_proba(trm.loc[idx, features])[:, 1]
    return p.values

def bet_sim(df, pcol, edges=(0.0, 0.02, 0.04, 0.06, 0.08)):
    """Flat 1-unit bets on whichever side the model rates above the *vigged* market price."""
    rows = []
    for e in edges:
        pnl, n, wins = 0.0, 0, 0
        for r in df.itertuples(index=False):
            if np.isnan(r.dec_home) or np.isnan(r.dec_away):
                continue
            p = getattr(r, pcol)
            for side_p, dec, won in ((p, r.dec_home, r.home_win == 1), (1 - p, r.dec_away, r.home_win == 0)):
                if side_p - 1 / dec > e:
                    n += 1; wins += won
                    pnl += (dec - 1) if won else -1
        rows.append(dict(edge=e, bets=n, win_rate=wins / n if n else np.nan, roi=pnl / n if n else np.nan, units=pnl))
    return pd.DataFrame(rows)
