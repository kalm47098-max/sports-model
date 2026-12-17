"""Rolling-origin backtest: each season is predicted by models trained only on earlier seasons."""
import sys, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from common import rolling_backtest, metrics, calibration_table, bet_sim

sport = sys.argv[1]
import os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f"{BASE}/data"; R = f"{BASE}/reports"
if sport == "nba":
    from nba_features import FEATURES
    df = pd.read_parquet(f"{D}/nba_features.parquet"); tests = list(range(2016, 2028)); min_train = 2006
    df = df[df.has_box | ~df.done]
else:
    from nfl_features import FEATURES
    df = pd.read_parquet(f"{D}/nfl_features.parquet"); tests = list(range(2014, 2027)); min_train = 2002
df = df.dropna(subset=[f for f in FEATURES]).copy()
pred = rolling_backtest(df, FEATURES, tests, min_train)
pred.to_parquet(f"{D}/{sport}_backtest_preds.parquet")

out = []
cols = ["p_elo", "p_logistic", "p_lightgbm", "p_ens", "p_mkt", "p_blend"]
for s, x in pred.groupby("season"):
    row = {"season": s}
    for c in ["p_elo", "p_ens"]:
        mm = metrics(x.home_win, x[c]); row[c + "_acc"] = mm["acc"]; row[c + "_ll"] = mm["logloss"]
    xm = x[x.p_mkt.notna()]
    if len(xm):
        for c in ["p_ens", "p_mkt", "p_blend"]:
            mm = metrics(xm.home_win, xm[c]); row[c + "_acc_mktgames"] = mm["acc"]; row[c + "_ll_mktgames"] = mm["logloss"]
    row["n"] = len(x); row["n_mkt"] = len(xm)
    out.append(row)
by_season = pd.DataFrame(out).round(4)
print(by_season.to_string())

summary = {}
for name, x in {"all_test_seasons": pred, "last_3_seasons": pred[pred.season >= max(tests) - 2]}.items():
    summary[name] = {c: metrics(x.home_win, x[c]) for c in ["p_elo", "p_logistic", "p_lightgbm", "p_ens"]}
    xm = x[x.p_mkt.notna() & x.p_blend.notna()]
    summary[name + "_games_with_market"] = {c: metrics(xm.home_win, xm[c]) for c in ["p_ens", "p_mkt", "p_blend"]}
print(json.dumps(summary, indent=1))
xm = pred[pred.p_mkt.notna()]
print("calibration, ensemble"); print(calibration_table(pred.home_win, pred.p_ens))
print("calibration, market"); print(calibration_table(xm.home_win, xm.p_mkt))
print("bet sim vs vigged market price, ensemble"); bs = bet_sim(xm, "p_ens"); print(bs.round(3))
print("bet sim, blend"); bs2 = bet_sim(xm[xm.p_blend.notna()], "p_blend"); print(bs2.round(3))
# ablation with logistic regression: with vs without lineup / qb features
extra = [f for f in FEATURES if f.startswith("lineup") or f.startswith("qb")]
if extra:
    base = [f for f in FEATURES if f not in extra]
    lls = {}
    for nm, feats in (("without", base), ("with", FEATURES)):
        ps = []
        for s in tests:
            tr = df[(df.season < s) & (df.season >= min_train) & df.done]; te = df[(df.season == s) & df.done]
            if te.empty: continue
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(tr[feats], tr.home_win)
            ps.append(pd.DataFrame(dict(y=te.home_win, p=m.predict_proba(te[feats])[:, 1])))
        ps = pd.concat(ps); lls[nm] = metrics(ps.y, ps.p)
    print("ablation (logistic) lineup/qb features:", json.dumps(lls))
    summary["ablation_" + "_".join(extra)] = lls
m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)).fit(df[df.done][FEATURES], df[df.done].home_win)
coef = dict(zip(FEATURES, np.round(m[-1].coef_[0], 3))); print("standardized logistic coefficients:", coef)
summary["coefficients"] = {k: float(v) for k, v in coef.items()}
summary["blend_coef_market_model_by_season"] = pred.attrs.get("blend_coef", {})
by_season.to_csv(f"{R}/{sport}_by_season.csv", index=False)
json.dump(summary, open(f"{R}/{sport}_summary.json", "w"), indent=1, default=str)
bs.to_csv(f"{R}/{sport}_betsim_ensemble.csv", index=False); bs2.to_csv(f"{R}/{sport}_betsim_blend.csv", index=False)
