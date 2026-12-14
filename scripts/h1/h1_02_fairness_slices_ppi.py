# Cell H1-2. Who does the alert fail, and can a new hospital count its AKI cases honestly?
#  (a) Fairness after local recalibration (500 local patients, seed 1): sensitivity, PPV, flag rate at a 20% risk
#      threshold, by age band, sex, ICU type; 1,000 bootstraps, gap vs everyone else.
#  (b) Hidden-subgroup search: a depth-3 tree on the calibration error (y - p) using readable features, found on one
#      half of the new hospital and CONFIRMED on the other half (a slice counts only if O-E CI excludes 0 there).
#  (c) Bootstrap optimism (Harrell) inside the training hospital vs the real external AUROC.
#  (d) Prediction-powered inference (Angelopoulos 2023): AKI rate in the new hospital from n labelled + all unlabelled,
#      vs labelled-only and model-only. 1,000 repeats, 95% CI coverage of the true rate.
import os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor, _tree
ROOT = Path(__file__).resolve().parents[2]; os.chdir(ROOT)
OUT = Path("results/tables")
d = pd.read_parquet("data/processed/h1_features.parquet")
FEAT = [c for c in d.columns if c not in ("y", "hospital")]
gbm = lambda: HistGradientBoostingClassifier(learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=100,
                                             max_iter=1000, early_stopping=True, random_state=0)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
def group_cols(t):
    g = pd.DataFrame(index=t.index)
    g["age"] = pd.cut(t.age, [17, 39, 59, 74, 200], labels=["18-39", "40-59", "60-74", "75+"]).astype(str)
    g["sex"] = np.where(t.male == 1, "male", "female")
    g["icu"] = np.select([t.micu == 1, t.sicu == 1], ["medical", "surgical"], "not recorded")
    return g
THR, B = 0.20, 1000
READ = ["age", "male", "micu", "sicu", "hosp_adm_hours", "Creatinine_last", "BUN_last", "cr_change", "cr_n_tests",
        "MAP_mean", "HR_mean", "Resp_mean", "Temp_mean", "Glucose_last", "Potassium_last", "Hgb_last", "WBC_last",
        "Platelets_last", "FiO2_last"]

fair, slices, opt, ppi = [], [], [], []
for train, test in [("A", "B"), ("B", "A")]:
    tr, te = d[d.hospital == train], d[d.hospital == test].copy()
    m = gbm().fit(tr[FEAT], tr.y); p = m.predict_proba(te[FEAT])[:, 1]
    rng = np.random.default_rng(1); idx = rng.permutation(len(te)); c, e = idx[:500], idx[500:]
    rc = LogisticRegression(C=1e6).fit(logit(p[c])[:, None], te.y.iloc[c])
    pr = rc.predict_proba(logit(p)[:, None])[:, 1]
    ev = te.iloc[e].copy(); ev["p"] = pr[e]; ev["flag"] = ev.p >= THR
    G = group_cols(ev); yv, fv = ev.y.to_numpy(), ev.flag.to_numpy()
    bi = np.random.default_rng(2).integers(0, len(ev), (B, len(ev)))
    for col in G:
        for lvl in sorted(G[col].unique()):
            s = (G[col] == lvl).to_numpy()
            def stats(ii):
                ss, y_, f_ = s[ii], yv[ii], fv[ii]
                sens = lambda mk: f_[mk & (y_ == 1)].mean()
                ppv = lambda mk: y_[mk & f_].mean()
                return sens(ss) - sens(~ss), ppv(ss) - ppv(~ss), f_[ss].mean() - f_[~ss].mean()
            bs = np.array([stats(ii) for ii in bi])
            pt = stats(np.arange(len(ev)))
            fair.append((f"{train}→{test}", col, lvl, int(s.sum()), int(yv[s].sum()), fv[s & (yv == 1)].mean(),
                         yv[s & fv].mean(), *[f"{pt[k]:+.3f} ({np.nanpercentile(bs[:, k], 2.5):+.3f} to {np.nanpercentile(bs[:, k], 97.5):+.3f})" for k in range(3)],
                         any((np.nanpercentile(bs[:, k], 2.5) > 0) or (np.nanpercentile(bs[:, k], 97.5) < 0) for k in range(2))))
    # (b) hidden subgroups
    half = np.random.default_rng(3).random(len(ev)) < 0.5
    Xr = ev[READ].fillna(ev[READ].median()); res = (ev.y - ev.p).to_numpy()
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=300, random_state=0).fit(Xr[half], res[half])
    T = tree.tree_
    def rules(node=0, path=()):
        if T.children_left[node] == _tree.TREE_LEAF: return [(node, " AND ".join(path))]
        f, t = READ[T.feature[node]], T.threshold[node]
        return rules(T.children_left[node], path + (f"{f} <= {t:.2f}",)) + rules(T.children_right[node], path + (f"{f} > {t:.2f}",))
    leaf = tree.apply(Xr)
    for node, rule in rules():
        s2 = (~half) & (leaf == node); r2 = res[s2]
        bs = [r2[np.random.default_rng(10 + k).integers(0, len(r2), len(r2))].mean() for k in range(B)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        slices.append((f"{train}→{test}", rule, int(((half) & (leaf == node)).sum()), int(s2.sum()),
                       res[half & (leaf == node)].mean(), r2.mean(), lo, hi, (lo > 0) or (hi < 0),
                       ev.y.to_numpy()[s2].mean(), ev.p.to_numpy()[s2].mean()))
    # (c) bootstrap optimism inside the training hospital (50 bootstraps: each refits the GBM)
    app = roc_auc_score(tr.y, m.predict_proba(tr[FEAT])[:, 1]); o = []
    for k in range(50):
        ii = np.random.default_rng(100 + k).integers(0, len(tr), len(tr)); mb = gbm().fit(tr[FEAT].iloc[ii], tr.y.iloc[ii])
        o.append(roc_auc_score(tr.y.iloc[ii], mb.predict_proba(tr[FEAT].iloc[ii])[:, 1]) - roc_auc_score(tr.y, mb.predict_proba(tr[FEAT])[:, 1]))
    opt.append((f"{train}→{test}", app, np.mean(o), app - np.mean(o), roc_auc_score(te.y, p)))
    # (d) PPI for the AKI rate
    yt, truth = te.y.to_numpy(), te.y.mean()
    for n in [100, 200, 500]:
        for r in range(1000):
            j = np.random.default_rng(1000 * n + r).permutation(len(te)); L, U = j[:n], j[n:]
            cl = yt[L].mean(); cl_se = yt[L].std(ddof=1) / np.sqrt(n)
            mo = p.mean()
            rect = yt[L] - p[L]; pp = p[U].mean() + rect.mean()
            pp_se = np.sqrt(p[U].var(ddof=1) / len(U) + rect.var(ddof=1) / n)
            for meth, est, se in [("labelled only", cl, cl_se), ("model only", mo, 0.0), ("PPI", pp, pp_se)]:
                ppi.append((f"{train}→{test}", n, r, meth, est, est - 1.96 * se, est + 1.96 * se, truth))
    print(train, "done")

F = pd.DataFrame(fair, columns=["direction", "by", "group", "n", "aki", "sensitivity", "PPV", "sens_gap (95% CI)",
                                "PPV_gap (95% CI)", "flag_rate_gap (95% CI)", "flagged"])
S = pd.DataFrame(slices, columns=["direction", "slice", "n_find", "n_confirm", "O_minus_E_find", "O_minus_E_confirm",
                                  "lo", "hi", "confirmed", "observed_rate", "predicted_rate"])
O = pd.DataFrame(opt, columns=["direction", "apparent_AUROC", "optimism", "corrected_internal_AUROC", "external_AUROC"])
P = pd.DataFrame(ppi, columns=["direction", "n_labelled", "rep", "method", "est", "lo", "hi", "truth"])
P["covered"] = (P.lo <= P.truth) & (P.truth <= P.hi); P["width"] = P.hi - P.lo; P["abs_err"] = (P.est - P.truth).abs()
Ps = P.groupby(["direction", "n_labelled", "method"]).agg(truth=("truth", "first"), median_est=("est", "median"),
     coverage=("covered", "mean"), median_CI_width=("width", "median"), mean_abs_err=("abs_err", "mean")).reset_index()
F.to_csv(OUT / "h1_fairness.csv", index=False); S.to_csv(OUT / "h1_hidden_slices.csv", index=False)
O.to_csv(OUT / "h1_optimism.csv", index=False); Ps.to_csv(OUT / "h1_ppi_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); pd.set_option("display.max_colwidth", 90)
print(F.to_string()); print(S.round(3).to_string()); print(O.round(3).to_string()); print(Ps.round(4).to_string())
