import numpy as np, pandas as pd
from scipy.special import logit, expit
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
def nb(y, p, t): return ((p >= t) & (y == 1)).mean() - ((p >= t) & (y == 0)).mean() * t / (1 - t)
TH = [0.05, 0.10, 0.15, 0.20, 0.30]
rng = np.random.default_rng(7)
print("=== E4 net benefit per 100 patients at thresholds, GBM minus creat-only, as trained (full cohort) and recalibrated (held-out ev)")
for train, test in [("A", "B"), ("B", "A")]:
    yt = y_all[hosp == test].to_numpy(); N = len(yt)
    small = np.zeros(N, bool); small[np.random.default_rng(1).choice(N, 500, replace=False)] = True; ev = ~small
    for lab, pg, pb, msk in [("as trained", pred[(train, "Gradient boosting")], pred[(train, "Creatinine only")], np.ones(N, bool)),
                             ("recalibrated", pred[(train, "Gradient boosting", "recal")], pred[(train, "Creatinine only", "recal")], ev)]:
        y, g, b = yt[msk], pg[msk], pb[msk]; n = len(y)
        idx = rng.integers(0, n, (1000, n))
        for t in TH:
            d = (nb(y, g, t) - nb(y, b, t)) * 100
            bs = np.array([(nb(y[i], g[i], t) - nb(y[i], b[i], t)) * 100 for i in idx])
            treat_all = (y.mean() - (1 - y.mean()) * t / (1 - t)) * 100
            print(f"{train}->{test} {lab:12s} t={t:.2f} NB_GBM={nb(y,g,t)*100:6.2f} NB_creat={nb(y,b,t)*100:6.2f} treat_all={treat_all:6.2f} gain={d:5.2f} ({np.percentile(bs,2.5):5.2f} to {np.percentile(bs,97.5):5.2f})")
print("=== E5 oracle recalibration (full cohort, in-sample ceiling) and incidence-only intercept update (no patient labels, known local incidence)")
for train, test in [("A", "B"), ("B", "A")]:
    yt = y_all[hosp == test].to_numpy(); p0 = pred[(train, "Gradient boosting")]; lp = logit(np.clip(p0, 1e-6, 1-1e-6))
    m = LogisticRegression(C=1e6).fit(lp[:, None], yt); po = m.predict_proba(lp[:, None])[:, 1]
    a = brentq(lambda a: expit(lp + a).mean() - yt.mean(), -10, 10); pi = expit(lp + a)
    for lab, p in [("as trained", p0), ("oracle int+slope", po), ("incidence-only intercept", pi)]:
        c = calib(yt, p); print(f"{train}->{test} {lab:26s} CITL={c[0]:6.3f} slope={c[1]:.3f} Brier={c[2]:.4f} mean_pred%={c[3]:.2f} obs%={c[4]:.2f}")
    print(f"   oracle coefficients a={m.intercept_[0]:.3f} b={m.coef_[0,0]:.3f}; incidence shift a={a:.3f}")
    # events per local sample size
    for n in [200, 500, 1000, 2000]: print(f"   expected AKI events in n={n}: {n*yt.mean():.0f}")
