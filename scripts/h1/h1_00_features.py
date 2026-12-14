# H1 step 0. Rebuild the exact Cell 16 feature table (24,648 patients) from the raw files, by running
# the notebook's own cells 2-16 (no copy-paste drift). Saves data/processed/h1_features.parquet.
import json, os
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]; os.chdir(ROOT)
nb = json.load(open(ROOT / "notebooks/aki_icu_transport.ipynb"))
src = lambda i: "".join(nb["cells"][i]["source"])

load = src(2)
load = "\n".join(l for l in load.splitlines() if not l.startswith(("from google", "files.upload", "!unzip")))
load = load.replace('Path("physionet2019")', 'Path("data/raw/physionet2019")').replace('Path("figures")', 'Path("data/_scratch")')
code = [load] + [src(i) for i in (4, 6, 14, 16, 18, 32)]
g = {"display": print, "__name__": "__main__"}
plt.show = lambda *a, **k: plt.close("all")
Path("data/_scratch").mkdir(parents=True, exist_ok=True)
for c in code:
    exec(c, g)
X, y, hosp = g["X"], g["y_all"], g["hosp"]
assert len(X) == 24648, f"cohort size {len(X)} (expected 24,648)"
out = X.copy(); out["y"] = y.astype(int); out["hospital"] = hosp
out.to_parquet("data/processed/h1_features.parquet")
print("Saved", out.shape, "AKI rate", round(out.y.mean(), 4), out.hospital.value_counts().to_dict())
