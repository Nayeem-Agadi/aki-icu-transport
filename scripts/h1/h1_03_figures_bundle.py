# Cell H1-3. Figures for the write-up, and the model bundle the demo app loads.
# Bundle = GBM trained on hospital A, recalibrated + Mondrian-conformal thresholds from 500 hospital-B patients (seed 1),
# demo patients = the other hospital-B patients (never used for fitting).
import os, json
from pathlib import Path
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
ROOT = Path(__file__).resolve().parents[2]; os.chdir(ROOT)
OUT, FIG, MOD = Path("results/tables"), Path("results/figures"), Path("models"); FIG.mkdir(parents=True, exist_ok=True); MOD.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#EEEEEE",
                     "figure.dpi": 110, "savefig.dpi": 200})
COL, GREY, RED = {"A→B": "#2563EB", "B→A": "#F97316"}, "#6B7280", "#DC2626"

# Fig 1: share of AKI patients whose conformal set contains "AKI", by method and local n
C = pd.read_parquet(OUT / "h1_conformal_raw.parquet")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, dr in zip(axes, ["A→B", "B→A"]):
    for v, ls, off in [("local, Mondrian", "-", 0.035), ("source, Mondrian", "--", -0.035), ("local, plain", ":", 0)]:
        s = C[(C.direction == dr) & (C.variant == v)].groupby("n_local").cov_AKI
        md, lo, hi = s.median(), s.quantile(.025), s.quantile(.975)
        ax.plot(md.index, md, ls, color=COL[dr], lw=2.2); ax.fill_between(md.index, lo, hi, color=COL[dr], alpha=0.08)
        ax.text(md.index[-1] * 1.05, md.iloc[-1] + off, v, color=COL[dr], fontsize=9, va="center")
    ax.axhline(0.9, color=RED, lw=1); ax.text(50, 0.92, "90% target", color=RED, fontsize=9)
    ax.set_xscale("log"); ax.set_xlim(40, 4000); ax.set_title(dr, color=COL[dr]); ax.set_xlabel("Local patients used to calibrate")
axes[0].set_ylabel("AKI patients covered"); fig.suptitle("Plain conformal misses most AKI patients; per-class (Mondrian) fixes it",
                                                         x=0.01, ha="left", fontweight="bold")
plt.tight_layout(); plt.savefig(FIG / "h1_fig1_conformal.png", bbox_inches="tight"); plt.close()

# Fig 2: calibration slope range by local n, plain vs Bayesian recalibration
K = pd.read_parquet(OUT / "h1_bayes_recal_raw.parquet")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, dr in zip(axes, ["A→B", "B→A"]):
    for j, (meth, c) in enumerate([("logistic (Cell 21)", GREY), ("Bayes prior sd 0.5/0.25", COL[dr])]):
        s = K[(K.direction == dr) & (K.method == meth)].groupby("n_local").slope
        x = np.arange(len(s.groups)) + (j - 0.5) * 0.25
        ax.vlines(x, s.quantile(.025), s.quantile(.975), color=c, lw=4); ax.scatter(x, s.median(), color="white", edgecolor=c, zorder=3)
    ax.axhspan(0.9, 1.1, color="#DCFCE7", zorder=0); ax.set_xticks(range(5), sorted(K.n_local.unique()))
    ax.set_title(dr, color=COL[dr]); ax.set_xlabel("Local patients"); ax.set_ylim(0, 3)
    ax.text(0.02, 0.95, "grey = plain refit", color=GREY, transform=ax.transAxes, fontsize=9)
    ax.text(0.02, 0.88, "colour = Bayesian, prior centred on no change", color=COL[dr], transform=ax.transAxes, fontsize=9)
axes[0].set_ylabel("Calibration slope (95% of repeats)")
fig.suptitle("A sceptical prior stops wild recalibration with few local patients", x=0.01, ha="left", fontweight="bold")
plt.tight_layout(); plt.savefig(FIG / "h1_fig2_bayes.png", bbox_inches="tight"); plt.close()

# Fig 3: sensitivity gap by group (both directions)
F = pd.read_csv(OUT / "h1_fairness.csv")
F["gap"] = F["sens_gap (95% CI)"].str.extract(r"^([+-][\d.]+)").astype(float)
F[["lo", "hi"]] = F["sens_gap (95% CI)"].str.extract(r"\(([+-][\d.]+) to ([+-][\d.]+)\)").astype(float)
labs = F[F.direction == "A→B"][["by", "group"]].apply(lambda r: f"{r.by}: {r.group}", axis=1).tolist()
fig, ax = plt.subplots(figsize=(9, 5.2)); y = np.arange(len(labs))
for k, dr in enumerate(["A→B", "B→A"]):
    t = F[F.direction == dr]; yy = y + (k - 0.5) * 0.3
    ax.hlines(yy, t.lo, t.hi, color=COL[dr], lw=3); ax.scatter(t.gap, yy, color=COL[dr], zorder=3)
ax.axvline(0, color=GREY, lw=1); ax.set_yticks(y, labs); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("Sensitivity at 20% risk: group minus everyone else")
ax.text(0.0, 1.02, "A→B", color=COL["A→B"], fontweight="bold", transform=ax.transAxes)
ax.text(0.10, 1.02, "B→A", color=COL["B→A"], fontweight="bold", transform=ax.transAxes)
ax.set_title("Patients 75+ get fewer alerts in both directions", pad=28)
plt.savefig(FIG / "h1_fig3_fairness.png", bbox_inches="tight"); plt.close()

# Bundle for the demo
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
d = pd.read_parquet("data/processed/h1_features.parquet"); FEAT = [c for c in d.columns if c not in ("y", "hospital")]
tr, te = d[d.hospital == "A"], d[d.hospital == "B"]
m = HistGradientBoostingClassifier(learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=100, max_iter=1000,
                                   early_stopping=True, random_state=0).fit(tr[FEAT], tr.y)
p = m.predict_proba(te[FEAT])[:, 1]; idx = np.random.default_rng(1).permutation(len(te)); c, e = idx[:500], idx[500:]
rc = LogisticRegression(C=1e6).fit(logit(p[c])[:, None], te.y.iloc[c]); yc, pc = te.y.to_numpy()[c], p[c]
def q(s, a=0.10):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a))); return float(np.sort(s)[min(k, n) - 1])
bundle = {"model": m, "features": FEAT, "recal": (float(rc.intercept_[0]), float(rc.coef_[0, 0])),
          "q0": q(pc[yc == 0]), "q1": q(1 - pc[yc == 1]), "alpha": 0.10, "threshold": 0.20}
joblib.dump(bundle, MOD / "h1_alert_A_to_B.joblib", compress=3)
te.iloc[e].sample(300, random_state=0).to_parquet(MOD / "h1_demo_patients_B.parquet")
print("bundle saved", {k: v for k, v in bundle.items() if k not in ("model", "features")})
