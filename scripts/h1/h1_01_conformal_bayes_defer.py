# Cell H1-1. Can a new hospital trust the alert with few local patients?
#  (a) Conformal sets: calibrated at the training hospital vs with 500 local patients, plain vs Mondrian (per class)
#  (b) Bayesian recalibration (Laplace approximation, prior centred on "no update") vs plain logistic recalibration
#  (c) Defer rule: patients whose conformal set is {no AKI, AKI} go to a clinician instead of an automatic decision
# Rules fixed before running: alpha = 0.10 (90% target); 200 repeats; local n in 50,100,200,500,1000;
# "stable" calibration = CITL within +/-0.1 AND slope 0.9-1.1 on the held-out local patients (same as Cell 21).
import os, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
ROOT = Path(__file__).resolve().parents[2]; os.chdir(ROOT)
OUT = Path("results/tables"); OUT.mkdir(parents=True, exist_ok=True)
d = pd.read_parquet("data/processed/h1_features.parquet")
FEAT = [c for c in d.columns if c not in ("y", "hospital")]
ALPHA, REPS, NS = 0.10, 200, [50, 100, 200, 500, 1000]
gbm = lambda: HistGradientBoostingClassifier(learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=100,
                                             max_iter=1000, early_stopping=True, random_state=0)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
expit = lambda z: 1 / (1 + np.exp(-z))

def cal_stats(y, p):                       # CITL and slope of logit(p) on outcome
    z = logit(p)
    slope = LogisticRegression(C=1e6).fit(z[:, None], y).coef_[0, 0]
    citl = minimize(lambda a: -np.sum(y * (z + a) - np.log1p(np.exp(z + a))), [0.0]).x[0]
    return citl, slope

def bayes_recal(y, z, prior_sd=(0.5, 0.25)):   # MAP + Laplace for (intercept a, slope b) with prior a~N(0,sa), b~N(1,sb)
    sa, sb = prior_sd
    def nlp(t):
        a, b = t; eta = a + b * z
        return -np.sum(y * eta - np.logaddexp(0, eta)) + a**2 / (2 * sa**2) + (b - 1)**2 / (2 * sb**2)
    return minimize(nlp, [0.0, 1.0], method="BFGS").x

def freq_recal(y, z):
    m = LogisticRegression(C=1e6).fit(z[:, None], y); return np.array([m.intercept_[0], m.coef_[0, 0]])

def conf_q(scores, alpha):                 # split-conformal quantile with finite-sample correction
    n = len(scores); k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else np.sort(scores)[k - 1]

def sets(p, q0, q1):                       # LAC scores: s = 1 - p_label; label in set if s <= q
    inc0, inc1 = (p <= q0), ((1 - p) <= q1)
    return inc0, inc1

rows_conf, rows_cal, rows_defer = [], [], []
for train, test in [("A", "B"), ("B", "A")]:
    tr, te = d[d.hospital == train], d[d.hospital == test]
    fit_tr, hold_tr = train_test_split(tr, test_size=0.2, stratify=tr.y, random_state=0)
    m = gbm().fit(fit_tr[FEAT], fit_tr.y)
    p_hold, p_te = m.predict_proba(hold_tr[FEAT])[:, 1], m.predict_proba(te[FEAT])[:, 1]
    y_hold, y_te = hold_tr.y.to_numpy(), te.y.to_numpy()
    s_hold = np.where(y_hold == 1, 1 - p_hold, p_hold)
    # source-calibrated conformal (no local data): one set of thresholds, evaluated on the whole new hospital
    q_src = conf_q(s_hold, ALPHA); q0s, q1s = conf_q(p_hold[y_hold == 0], ALPHA), conf_q(1 - p_hold[y_hold == 1], ALPHA)
    rng = np.random.default_rng(1)
    for n in NS:
        for r in range(REPS):
            idx = rng.permutation(len(te)); c, e = idx[:n], idx[n:]
            yc, pc, ye, pe = y_te[c], p_te[c], y_te[e], p_te[e]
            if yc.sum() < 2: continue
            sc = np.where(yc == 1, 1 - pc, pc)
            variants = {"source, plain": (q_src, q_src), "source, Mondrian": (q0s, q1s),
                        "local, plain": (conf_q(sc, ALPHA),) * 2,
                        "local, Mondrian": (conf_q(pc[yc == 0], ALPHA), conf_q(1 - pc[yc == 1], ALPHA))}
            for v, (q0, q1) in variants.items():
                i0, i1 = sets(pe, q0, q1); cov = np.where(ye == 1, i1, i0)
                rows_conf.append((f"{train}→{test}", n, r, v, cov.mean(), cov[ye == 1].mean(), cov[ye == 0].mean(),
                                  (i0 & i1).mean(), (i0 & ~i1).mean(), (~i0 & i1).mean(), (~i0 & ~i1).mean()))
                if v == "local, Mondrian" and n == 500:
                    both, flag, clear = i0 & i1, ~i0 & i1, i0 & ~i1
                    auto = ~both
                    rows_defer.append((f"{train}→{test}", r, both.mean(), ye[both].mean() if both.any() else np.nan,
                                       flag.mean(), ye[flag].mean() if flag.any() else np.nan,
                                       clear.mean(), ye[clear].mean() if clear.any() else np.nan,
                                       ye[flag].sum() / ye.sum(), (ye[flag].sum() + ye[both].sum()) / ye.sum(),
                                       roc_auc_score(ye[auto], pe[auto]) if ye[auto].min() != ye[auto].max() else np.nan))
            zc, ze = logit(pc), logit(pe)
            for meth, f in [("logistic (Cell 21)", lambda: freq_recal(yc, zc)),
                            ("Bayes prior sd 0.5/0.25", lambda: bayes_recal(yc, zc, (0.5, 0.25))),
                            ("Bayes prior sd 1/0.5", lambda: bayes_recal(yc, zc, (1.0, 0.5))),
                            ("no update", lambda: np.array([0.0, 1.0]))]:
                a, b = f(); pr = expit(a + b * ze)
                citl, slope = cal_stats(ye, pr)
                rows_cal.append((f"{train}→{test}", n, r, meth, citl, slope, np.mean((pr - ye) ** 2),
                                 abs(citl) <= 0.1 and 0.9 <= slope <= 1.1))
    print(train, "done; holdout AUROC", round(roc_auc_score(y_hold, p_hold), 3), "external", round(roc_auc_score(y_te, p_te), 3))

C = pd.DataFrame(rows_conf, columns=["direction", "n_local", "rep", "variant", "coverage", "cov_AKI", "cov_noAKI",
                                     "set_both", "set_no", "set_yes", "set_empty"])
K = pd.DataFrame(rows_cal, columns=["direction", "n_local", "rep", "method", "CITL", "slope", "Brier", "stable"])
D = pd.DataFrame(rows_defer, columns=["direction", "rep", "defer_share", "defer_AKI_rate", "flag_share", "flag_AKI_rate",
                                      "clear_share", "clear_AKI_rate", "AKI_caught_by_flag", "AKI_flag_or_defer", "AUROC_auto"])
for name, t in [("h1_conformal_raw", C), ("h1_bayes_recal_raw", K), ("h1_defer_raw", D)]:
    t.to_parquet(OUT / f"{name}.parquet")
q = lambda s: f"{s.median():.3f} ({s.quantile(.025):.3f} to {s.quantile(.975):.3f})"
cs = C.groupby(["direction", "variant", "n_local"]).agg(cov_AKI=("cov_AKI", q), cov_noAKI=("cov_noAKI", q),
                                                        both=("set_both", "median")).reset_index()
ks = K.groupby(["direction", "method", "n_local"]).agg(pct_stable=("stable", "mean"), CITL=("CITL", q),
                                                       slope=("slope", q)).reset_index()
ds = D.groupby("direction").agg({c: q for c in D.columns if c not in ("direction", "rep")}).T
cs.to_csv(OUT / "h1_conformal_summary.csv", index=False); ks.to_csv(OUT / "h1_bayes_recal_summary.csv", index=False)
ds.to_csv(OUT / "h1_defer_summary.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); pd.set_option("display.max_rows", 200)
print(cs[cs.n_local.isin([100, 500])].to_string()); print(ks.to_string()); print(ds.to_string())
