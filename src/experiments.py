"""Walk-forward model comparison: feature sets, tuned boosting, stacking, calibration, and market-as-prior.
Every number is out of time: season s is predicted by models fit only on seasons < s;
calibrators and stackers are fit only on out-of-time predictions from seasons < s."""
import sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression
import lightgbm as lgb
from common import metrics, logit

sport = sys.argv[1]
import os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{BASE}/data"; R = f"{BASE}/reports"
if sport == "nba":
    from nba_features import FEATURES, FEATURES_BASE
    df = pd.read_parquet(f"{D}/nba_features.parquet"); df = df[df.has_box]; first, last, min_train = 2012, 2027, 2006
else:
    from nfl_features import FEATURES, FEATURES_BASE
    df = pd.read_parquet(f"{D}/nfl_features.parquet"); first, last, min_train = 2008, 2026, 2002
df = df[df.done].dropna(subset=FEATURES).copy()

def lr(): return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))
LGB_GRID = [dict(n_estimators=n, learning_rate=0.02, num_leaves=l, min_child_samples=mcs, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)
            for n in (200, 400, 800) for l in (4, 8, 16) for mcs in (50, 150)]
if sport == "nba":   # larger data: smaller grid, tuned every 3 seasons
    LGB_GRID = [dict(n_estimators=n, learning_rate=0.03, num_leaves=l, min_child_samples=mcs, subsample=0.8, subsample_freq=1,
                     colsample_bytree=0.8, reg_lambda=5.0, verbose=-1) for n in (300, 600) for l in (8, 16) for mcs in (100, 300)]

def tune_lgb(tr, feats):
    """Pick LightGBM settings by walk-forward inside the training data (last 2 training seasons as validation)."""
    seasons = sorted(tr.season.unique()); vs = seasons[-2:]
    best, bp = 9, None
    for p in LGB_GRID:
        ll = []
        for v in vs:
            a, b = tr[tr.season < v], tr[tr.season == v]
            m = lgb.LGBMClassifier(**p).fit(a[feats], a.home_win)
            ll.append(metrics(b.home_win, m.predict_proba(b[feats])[:, 1])["logloss"])
        if np.mean(ll) < best: best, bp = np.mean(ll), p
    return bp

rows = []
tuned = {}
for s in range(first, last + 1):
    tr = df[(df.season < s) & (df.season >= min_train)]; te = df[df.season == s].copy()
    if te.empty: continue
    te["p_lr_base"] = lr().fit(tr[FEATURES_BASE], tr.home_win).predict_proba(te[FEATURES_BASE])[:, 1]
    te["p_lr"] = lr().fit(tr[FEATURES], tr.home_win).predict_proba(te[FEATURES])[:, 1]
    te["p_lgb_default"] = lgb.LGBMClassifier(**LGB_GRID[min(7, len(LGB_GRID) - 1)]).fit(tr[FEATURES], tr.home_win).predict_proba(te[FEATURES])[:, 1]
    every = 3 if sport == "nba" else 2
    if (s - first) % every == 0:   # retune periodically to save time
        tuned[s] = tune_lgb(tr, FEATURES)
    else:
        tuned[s] = tuned[max(k for k in tuned if k < s)]
    te["p_lgb_tuned"] = lgb.LGBMClassifier(**tuned[s]).fit(tr[FEATURES], tr.home_win).predict_proba(te[FEATURES])[:, 1]
    te["p_avg"] = (te.p_lr + te.p_lgb_tuned) / 2
    # market as prior: logistic on logit(market) + features, fit on earlier seasons that have prices
    trm = tr[tr.p_mkt.notna()]; tem = te.p_mkt.notna()
    if len(trm) > 300 and tem.any():
        sc = StandardScaler().fit(trm[FEATURES])
        mp = LogisticRegression(C=0.05, max_iter=3000).fit(np.c_[logit(trm.p_mkt), sc.transform(trm[FEATURES])], trm.home_win)
        te.loc[tem, "p_mkt_prior"] = mp.predict_proba(np.c_[logit(te.loc[tem, "p_mkt"]), sc.transform(te.loc[tem, FEATURES])])[:, 1]
    rows.append(te)
oot = pd.concat(rows)

# stacking + calibration, fit on earlier seasons' out-of-time predictions only
for s in sorted(oot.season.unique()):
    prev = oot[(oot.season < s) & (oot.season >= s - 4)]; cur = oot.season == s
    if prev.season.nunique() < 2: continue
    X = lambda d: np.c_[logit(d.p_lr), logit(d.p_lgb_tuned), logit(d.p_elo_raw)] if "p_elo_raw" in d else np.c_[logit(d.p_lr), logit(d.p_lgb_tuned), logit(d.elo_p)]
    st = LogisticRegression().fit(X(prev), prev.home_win)
    oot.loc[cur, "p_stack"] = st.predict_proba(X(oot[cur]))[:, 1]
    pl = LogisticRegression().fit(np.asarray(logit(prev.p_avg)).reshape(-1, 1), prev.home_win)
    oot.loc[cur, "p_platt"] = pl.predict_proba(np.asarray(logit(oot.loc[cur, "p_avg"])).reshape(-1, 1))[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(prev.p_avg, prev.home_win)
    oot.loc[cur, "p_iso"] = iso.predict(oot.loc[cur, "p_avg"])

ev = oot[oot.p_stack.notna()]
models = ["p_lr_base", "p_lr", "p_lgb_default", "p_lgb_tuned", "p_avg", "p_stack", "p_platt", "p_iso"]
res = {"all_games": {m: metrics(ev.home_win, ev[m]) for m in models}}
evm = ev[ev.p_mkt.notna() & ev.p_mkt_prior.notna()]
res["games_with_market"] = {m: metrics(evm.home_win, evm[m]) for m in models + ["p_mkt", "p_mkt_prior"]}
res["seasons"] = [int(ev.season.min()), int(ev.season.max())]
r3 = ev[ev.season >= last - 2]; r3m = r3[r3.p_mkt.notna() & r3.p_mkt_prior.notna()]
res["last3_all"] = {m: metrics(r3.home_win, r3[m]) for m in ["p_lr_base", "p_avg", "p_stack"]}
res["last3_market_games"] = {m: metrics(r3m.home_win, r3m[m]) for m in ["p_avg", "p_mkt", "p_mkt_prior"]}
# betting check for the market-prior model: bet when it moves >= 3 pts off the de-vigged market
from common import bet_sim
res["bet_mkt_prior"] = bet_sim(evm, "p_mkt_prior", edges=(0.0, 0.02, 0.03, 0.05)).round(4).to_dict("records")
res["bet_stack"] = bet_sim(evm, "p_stack", edges=(0.0, 0.03, 0.05, 0.08)).round(4).to_dict("records")
res["tuned_lgb_params_last"] = {k: v for k, v in tuned[max(tuned)].items() if k in ("n_estimators", "num_leaves", "min_child_samples")}
oot.to_parquet(f"{D}/{sport}_experiment_preds.parquet")
json.dump(res, open(f"{R}/{sport}_experiments.json", "w"), indent=1, default=str)
def fmt(d): return {k: (round(v["acc"], 4), round(v["logloss"], 4), round(v["brier"], 4), v["n"]) for k, v in d.items()}
for k in ["all_games", "games_with_market", "last3_all", "last3_market_games"]:
    print(k, "(acc, logloss, brier, n)"); [print("  ", a, b) for a, b in fmt(res[k]).items()]
print("bet mkt_prior", res["bet_mkt_prior"]); print("bet stack", res["bet_stack"]); print(res["tuned_lgb_params_last"])
