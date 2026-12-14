# H1 demo: a kidney (AKI) alert that says when it is unsure.  Run:  .venv/bin/streamlit run app/h1_app.py
# Model trained at hospital A; recalibrated and conformal-calibrated on 500 hospital-B patients.
# Demo patients are other hospital-B patients that were never used for fitting. Research demo, not for clinical use.
from pathlib import Path
import numpy as np, pandas as pd, joblib, streamlit as st
ROOT = Path(__file__).resolve().parents[1]
B = joblib.load(ROOT / "models/h1_alert_A_to_B.joblib")
P = pd.read_parquet(ROOT / "models/h1_demo_patients_B.parquet")
m, FEAT, (a, b), q0, q1 = B["model"], B["features"], B["recal"], B["q0"], B["q1"]
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

st.set_page_config(page_title="AKI alert that knows when it is unsure", layout="wide")
st.title("Kidney injury alert that says when it is unsure")
st.caption("Research demo on open PhysioNet 2019 ICU data. Not for clinical use.")
st.markdown("At ICU hour 12, predicts **acute kidney injury in hours 13 to 36**. "
            "The alert only decides on its own when the evidence is clear; otherwise it hands over to a clinician. "
            "Rule from 500 local patients: at least 90% of AKI patients get 'flag' or 'clinician review'.")

i = st.selectbox("Pick a hospital-B patient", range(len(P)), format_func=lambda k: f"Patient {P.index[k]}")
x = P.iloc[[i]][FEAT]
p_raw = float(m.predict_proba(x)[:, 1][0]); risk = 1 / (1 + np.exp(-(a + b * logit(p_raw))))
inc0, inc1 = p_raw <= q0, (1 - p_raw) <= q1
decision = ("Clinician review: model unsure" if inc0 and inc1 else "Flag: high AKI risk" if inc1 else
            "Clear: low AKI risk" if inc0 else "No confident answer (empty set): clinician review")
c1, c2, c3 = st.columns(3)
c1.metric("Recalibrated risk", f"{risk:.0%}")
c2.metric("Decision", decision.split(":")[0]); c2.caption(decision)
c3.metric("Actual outcome (hidden in real use)", "AKI" if P.y.iloc[i] == 1 else "No AKI")

st.subheader("What pushed this patient's risk up or down")
try:
    import shap
    sv = shap.TreeExplainer(m).shap_values(x)
    sv = sv[1] if isinstance(sv, list) else sv
    t = pd.DataFrame({"feature": FEAT, "value": x.iloc[0].values, "push (log-odds)": np.ravel(sv)})
    t = t.reindex(t["push (log-odds)"].abs().sort_values(ascending=False).index).head(8)
    st.bar_chart(t.set_index("feature")["push (log-odds)"]); st.dataframe(t.round(3), hide_index=True)
except Exception as e:
    st.info(f"SHAP explanation unavailable: {e}")

with st.expander("How well does this work, and for whom? (from the H1 analysis)"):
    st.markdown("""
- External AUROC about 0.80 (A to B) and 0.78 (B to A). Internal validation promised about 0.84: moving hospitals costs 0.04 to 0.06.
- About half of patients get 'clinician review'. Patients the alert clears have a 2 to 4% AKI rate; flagged patients 35 to 43%.
- Patients aged 75+ get fewer correct alerts in both directions. Surgical-ICU patients with low blood pressure were under-predicted (B to A).
- Calibration needs local patients: even 1,000 do not give reliably stable calibration.
""")
