# Stage >=2 AKI outcome and calibration in the S4 (deployment) population
import numpy as np, pandas as pd
from scipy.special import logit, expit
from scipy.optimize import brentq
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score, brier_score_loss
B = 1000; rng = np.random.default_rng(2026)
def spline_lr(): return make_pipeline(Cap(), SimpleImputer(strategy="median"), StandardScaler(),
                      SplineTransformer(n_knots=4, degree=3), LogisticRegressionCV(Cs=10, cv=5, scoring="neg_log_loss", max_iter=5000))
MODELS = {"Creatinine only": (BASE, lambda: clone(models["Creatinine only"][1])),
          "Spline LR": (list(X.columns), spline_lr),
          "Gradient boosting": (list(X.columns), lambda: clone(models["Gradient boosting"][1]))}
def cal(y, p):
    lp = logit(np.clip(p, 1e-6, 1 - 1e-6))
    citl = brentq(lambda a: expit(lp + a).mean() - y.mean(), -15, 15)
    slope = LogisticRegression(C=1e6).fit(lp[:, None], y).coef_[0, 0]
    return citl, slope, y.mean() / p.mean(), brier_score_loss(y, p)
def ci(a): return np.nanpercentile(a, [2.5, 97.5])
def evaluate(label, Xs, ys, hs, models_to_fit=MODELS, fixed_preds=None):
    rows = []
    for train, test in [("A", "B"), ("B", "A")]:
        tr, te = (hs == train).to_numpy(), (hs == test).to_numpy()
        yt = ys[te].to_numpy(); P = {}
        if fixed_preds is not None: P = fixed_preds[train]
        else:
            for m, (cols, f) in models_to_fit.items():
                P[m] = f().fit(Xs.loc[tr, cols], ys[tr]).predict_proba(Xs.loc[te, cols])[:, 1]
        idx = rng.integers(0, len(yt), (B, len(yt)))
        base_b = np.array([roc_auc_score(yt[i], P["Creatinine only"][i]) for i in idx]) if "Creatinine only" in P else None
        for m, p in P.items():
            ab = np.array([roc_auc_score(yt[i], p[i]) for i in idx])
            cb = np.array([cal(yt[i], p[i]) for i in idx[:500]])
            c = cal(yt, p)
            g = (ab - base_b) if base_b is not None else np.full(B, np.nan)
            rows.append(dict(analysis=label, direction=f"{train} → {test}", model=m, n=len(yt), events=int(yt.sum()),
                 inc=round(yt.mean()*100, 2), mean_pred=round(p.mean()*100, 2),
                 AUROC=roc_auc_score(yt, p), AUROC_lo=ci(ab)[0], AUROC_hi=ci(ab)[1],
                 gain=roc_auc_score(yt, p) - (roc_auc_score(yt, P["Creatinine only"]) if base_b is not None else np.nan),
                 gain_lo=ci(g)[0], gain_hi=ci(g)[1],
                 CITL=c[0], CITL_lo=ci(cb[:, 0])[0], CITL_hi=ci(cb[:, 0])[1],
                 slope=c[1], slope_lo=ci(cb[:, 1])[0], slope_hi=ci(cb[:, 1])[1],
                 OE=c[2], OE_lo=ci(cb[:, 2])[0], OE_hi=ci(cb[:, 2])[1], Brier=c[3]))
            # incidence-only intercept shift (no patient-level outcomes)
            lp = logit(np.clip(p, 1e-6, 1 - 1e-6)); a = brentq(lambda a: expit(lp + a).mean() - yt.mean(), -15, 15)
            rows[-1]["Brier_incidence_shift"] = brier_score_loss(yt, expit(lp + a))
            mo = LogisticRegression(C=1e6).fit(lp[:, None], yt); rows[-1]["Brier_oracle"] = brier_score_loss(yt, mo.predict_proba(lp[:, None])[:, 1])
    return rows

# ---------- Stage >=2 label ----------
cr = df.Creatinine; prev = df.groupby("patient").Creatinine.shift(1)
g = prev.groupby(df.patient)
low48 = g.rolling(48, min_periods=1).min().reset_index(level=0, drop=True)
low7d = g.rolling(168, min_periods=1).min().reset_index(level=0, drop=True)
ratio = (cr / low7d).round(2); rise = (cr - low48).round(2)
st2 = (ratio >= 2.0) | ((cr >= 4.0) & ((rise >= 0.3) | (ratio >= 1.5)))
on2 = df[st2.fillna(False)].groupby("patient").ICULOS.min()
pt2 = pt.copy(); pt2["s2_13_36"] = pt2.index.isin(on2[(on2 > 12) & (on2 <= 36)].index)
keep2 = (pt2.first_hour <= 12) & (pt2.stay > 12) & ~pt2.aki_by12 & ((pt2.stay >= 36) | pt2.s2_13_36)
c2 = pt2[keep2]; X2 = X_all.reindex(c2.index); y2 = c2.s2_13_36.astype(int); h2 = c2.hospital
print(f"STAGE2 cohort n={len(c2)} events={y2.sum()} ({y2.mean():.2%}); A {y2[h2=='A'].sum()} ({y2[h2=='A'].mean():.2%}), B {y2[h2=='B'].sum()} ({y2[h2=='B'].mean():.2%})")
print("STAGE2 cohort vs main cohort overlap:", len(set(c2.index) & set(cohort.index)), "| stage>=2 cases also any-AKI cases in main:", int((y2.reindex(cohort.index).fillna(0).astype(bool) & cohort.y.astype(bool)).sum()))
rows = evaluate("Stage >=2 AKI", X2, y2, h2)

# ---------- S4: deployment population (everyone eligible at hour 12, early leavers = no AKI) ----------
early = pt[(pt.first_hour <= 12) & (pt.stay > 12) & ~pt.aki_by12].index
X4 = X_all.reindex(early); y4 = pt.loc[early, "aki_13_36"].astype(int); h4 = pt.loc[early, "hospital"]
print(f"S4 population n={len(y4)} events={y4.sum()} ({y4.mean():.2%}); A {y4[h4=='A'].mean():.2%}, B {y4[h4=='B'].mean():.2%}")
# (a) main-cohort models, as trained, applied to the receiving hospital's S4 population
fixed = {}
for train in ["A", "B"]:
    tr = (hosp == train).to_numpy(); te4 = (h4 != train).to_numpy(); fixed[train] = {}
    for m, (cols, f) in MODELS.items():
        fixed[train][m] = f().fit(X.loc[tr, cols], y_all[tr]).predict_proba(X4.loc[te4, cols])[:, 1]
rows += evaluate("S4a: main-cohort model applied to S4 population", X4, y4, h4, fixed_preds=fixed)
# (b) models trained on the S4 population
rows += evaluate("S4b: model trained and tested on S4 population", X4, y4, h4)
res = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(res.round(3).to_string())
res.to_csv("paper/extra3_stage2_s4.csv", index=False)
