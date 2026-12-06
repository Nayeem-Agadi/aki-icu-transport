"""Run the whole notebook outside Colab, top to bottom.

Usage:
    python scripts/run_local.py --data path/to/physionet2019

The data folder must contain training_setA/ and training_setB/ (the .psv files from
PhysioNet Challenge 2019). The script swaps Cell 1's Colab upload for a local loader,
then runs Cells 2 to 27 in one namespace. Figures go to results/figures/, tables to
tables/, models to models/ (all relative to the folder you run it from).
"""
import argparse, json, sys, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="folder holding training_setA/ and training_setB/")
ap.add_argument("--notebook", default=str(Path(__file__).resolve().parents[1] / "notebooks" / "aki_icu_transport.ipynb"))
ap.add_argument("--quiet", action="store_true", help="hide cell output, show progress only")
args = ap.parse_args()

nb = json.load(open(args.notebook))
code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

cell1 = f'''
import pandas as pd, numpy as np, matplotlib as mpl, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
RAW, FIG = Path({str(Path(args.data).resolve())!r}), Path("results/figures"); FIG.mkdir(parents=True, exist_ok=True)
parts = []
for h, folder in [("A", "training_setA"), ("B", "training_setB")]:
    for f in sorted((RAW / folder).glob("*.psv")):
        d = pd.read_csv(f, sep="|"); d.insert(0, "patient", f.stem); d.insert(1, "hospital", h); parts.append(d)
raw = pd.concat(parts, ignore_index=True)
print(raw.shape)   # expect (1552210, 43)
'''
cells = [cell1] + [c.replace("!pip -q install shap", "pass") for c in code[1:]]

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
g = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x)}
plt.show = lambda *a, **k: plt.close("all")
for n, src in enumerate(cells, 1):
    t = time.time(); print(f"\n######## Cell {n}", flush=True)
    if args.quiet: sys.stdout = open("/dev/null", "w")
    try:
        exec(compile(src, f"cell{n}", "exec"), g)
    finally:
        sys.stdout = sys.__stdout__
    print(f"[cell {n} done {time.time() - t:.0f}s]", flush=True)
