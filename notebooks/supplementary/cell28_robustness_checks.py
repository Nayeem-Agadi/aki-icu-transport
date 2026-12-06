# Supplementary robustness analyses requested by the statistics reviewer
import numpy as np, pandas as pd
from scipy.special import logit, expit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
print("=== E1 stability rule sensitivity (Cell 21 draws) + Monte Carlo SE")
s = sim[sim.method != "no update"].copy()
s["loose"] = s.CITL.abs().le(0.2) & s.slope.between(0.8, 1.2)
g = s.groupby(["direction", "method", "n"]).agg(strict=("stable", "mean"), loose=("loose", "mean"), reps=("rep", "count"))
g["strict_MCSE"] = np.sqrt(g.strict * (1 - g.strict) / g.reps); g["loose_MCSE"] = np.sqrt(g.loose * (1 - g.loose) / g.reps)
print((g * [100, 100, 1, 100, 100]).round(1).to_string())
print("=== E2 O/E ratio (observed / mean predicted), GBM")
for train, test in [("A", "B"), ("B", "A")]:
    yt = y_all[hosp == test].to_numpy(); p = pred[(train, "Gradient boosting")]
    print(train, "->", test, "as trained O/E", round(yt.mean() / p.mean(), 3), "| obs %", round(yt.mean()*100, 2), "pred %", round(p.mean()*100, 2))
print("=== E3 stronger LR comparators (splines; penalty by log-loss) vs creat-only and GBM, 1000 paired bootstraps")
cols = models["Logistic regression"][0]
def lr_spline(): return make_pipeline(Cap(), SimpleImputer(strategy="median"), StandardScaler(),
                      SplineTransformer(n_knots=4, degree=3), LogisticRegressionCV(Cs=10, cv=5, scoring="neg_log_loss", max_iter=5000))
def lr_ll(): return make_pipeline(Cap(), SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegressionCV(Cs=10, cv=5, scoring="neg_log_loss", max_iter=5000))
rb = np.random.default_rng(99); rows = []
for train, test in [("A", "B"), ("B", "A")]:
    tr, te = hosp == train, hosp == test; yt = y_all[te].to_numpy()
    P = {"Creatinine only": pred[(train, "Creatinine only")], "Gradient boosting": pred[(train, "Gradient boosting")],
         "LR (original)": pred[(train, "Logistic regression")]}
    for nm, f in [("LR log-loss", lr_ll), ("LR splines log-loss", lr_spline)]:
        P[nm] = f().fit(X.loc[tr, cols], y_all[tr]).predict_proba(X.loc[te, cols])[:, 1]
    idx = rb.integers(0, len(yt), (1000, len(yt)))
    B = {k: np.array([roc_auc_score(yt[i], v[i]) for i in idx]) for k, v in P.items()}
    for k, v in P.items():
        c = calib(yt, v)
        dc, dg = B[k] - B["Creatinine only"], B["Gradient boosting"] - B[k]
        rows.append((f"{train}->{test}", k, roc_auc_score(yt, v), *np.percentile(B[k], [2.5, 97.5]),
                     *np.percentile(dc, [50, 2.5, 97.5]), *np.percentile(dg, [50, 2.5, 97.5]), c[0], c[1], c[2]))
r = pd.DataFrame(rows, columns=["dir", "model", "AUROC", "lo", "hi", "gain_vs_creat", "gc_lo", "gc_hi", "GBM_minus_model", "gg_lo", "gg_hi", "CITL", "slope", "Brier"])
print(r.round(3).to_string())
r.to_csv("paper/extra_lr.csv", index=False); g.to_csv("paper/extra_stability.csv")
