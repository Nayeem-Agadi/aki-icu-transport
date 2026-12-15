<div align="center">

# Does an ICU kidney-injury model survive a move to a new hospital?

**Two-way external validation and local recalibration of machine-learning models for acute kidney injury in intensive care**

[![Python](docs/badges/python.svg)](https://www.python.org/)
[![scikit-learn](docs/badges/scikit.svg)](https://scikit-learn.org/)
[![SHAP](docs/badges/shap.svg)](https://github.com/shap/shap)
[![Reporting: TRIPOD+AI](docs/badges/reporting.svg)](https://www.tripod-statement.org/)
[![Data: PhysioNet](docs/badges/data.svg)](https://physionet.org/content/challenge-2019/1.0.0/)
[![License: MIT](docs/badges/license.svg)](LICENSE)

*Transportability, local recalibration and deployment safeguards for an intensive care unit acute kidney injury prediction model: a two-way external validation study.*<br>
Nayeem Agadi, 2026

<a href="https://nayeem-agadi.github.io/paper/"><img src="docs/badges/paper.svg" alt="Read the research paper"></a>

[Read online](https://nayeem-agadi.github.io/paper/) · [Download PDF](paper/Agadi_2026_AKI_transportability.pdf)

</div>

---

## TL;DR

> A model trained in one hospital **ranks patients well** in another hospital, but its **risk numbers are wrong** there: too high in one direction, too low in the other. Most of that error is a difference in AKI rates between the hospitals, so **aligning the model to local incidence fixes most of it**. A precise full recalibration needed **more than 2,000 local patients**, far more than the few hundred often used.

<p align="center">
  <img src="docs/figures/c18_calibration.png" width="820" alt="Calibration curves of the gradient boosting model in the receiving hospital, as trained and after local recalibration, for both directions of transfer.">
</p>
<p align="center"><sub><b>Calibration in the receiving hospital.</b> Red: the model as trained. Green: after recalibration on 500 local patients. The dashed line is perfect calibration.</sub></p>

## Why this matters

Acute kidney injury (AKI) is common in intensive care and is linked to longer stays, dialysis and death. Many AKI prediction models have been published, but few are tested outside the hospital that built them. A hospital that adopts a model built elsewhere needs to know two things:

1. **Does it still rank patients correctly?** (discrimination)
2. **Can its predicted risks be taken at face value?** (calibration) If not, how much local data does it take to fix them?

This study answers both, in both directions, on open data that anyone can download.

## Study design

```mermaid
flowchart LR
    A["PhysioNet/CinC 2019<br/>2 US hospital systems<br/>40,314 adult ICU stays"] --> B["Eligible adults<br/>ICU > 12 h, no AKI by hour 12<br/>n = 24,648"]
    B --> C["Features from<br/>ICU hours 1–12<br/>vitals, labs, test flags"]
    C --> D["Train in hospital A"]
    C --> E["Train in hospital B"]
    D -- "applied unchanged" --> F["Test in hospital B"]
    E -- "applied unchanged" --> G["Test in hospital A"]
    F --> H["AUROC · calibration · net benefit<br/>SHAP · subgroups<br/>recalibration on 50–2,000 local patients"]
    G --> H
```

<p align="center"><img src="docs/figures/c9_cohort_flow.png" width="820" alt="Study design and participant flow from 40,314 adult ICU stays to 24,648 eligible patients."></p>

| | |
|---|---|
| **Prediction time** | ICU hour 12 |
| **Outcome** | First KDIGO creatinine-defined AKI in hours 13 to 36 |
| **Cohort** | 24,648 patients: hospital A 12,771 (14.5% AKI), hospital B 11,877 (10.1% AKI) |
| **Models** | Creatinine-only logistic regression (clinical baseline) · penalised logistic regression · histogram gradient boosting |
| **Validation** | Train on A → test on B, and train on B → test on A. The test hospital is never used for fitting or tuning |
| **Uncertainty** | 1,000 bootstrap resamples for every confidence interval |
| **Reporting** | TRIPOD+AI checklist ([`results/tables/TRIPODAI_checklist.csv`](results/tables/TRIPODAI_checklist.csv)) |

## Key findings

| Gradient boosting, external hospital (95% CI) | A → B | B → A |
|---|:---:|:---:|
| **AUROC** | 0.797 (0.783–0.810) | 0.777 (0.766–0.789) |
| **AUROC gain over creatinine alone** | +0.031 (0.021–0.041) | +0.054 (0.045–0.064) |
| **Calibration-in-the-large, as trained** | −0.399 (over-predicts) | +0.431 (under-predicts) |
| **Calibration slope, as trained** | 0.881 (0.832–0.931) | 1.095 (1.039–1.156) |
| **Net benefit gain at 10–30% thresholds, per 100 patients** | 1.01 (0.76–1.26) | 1.78 (1.56–2.00) |

1. **Discrimination travels.** Gradient boosting beats creatinine alone in both directions. The margin is real but modest, and a spline logistic regression comes within 0.003 AUROC of it.
2. **Calibration does not.** As trained, the model over-predicts risk in one hospital (observed/expected 0.76) and under-predicts in the other (1.39).
3. **Most of the miscalibration is a base-rate difference.** Shifting the intercept to local AKI incidence recovers almost all of the Brier-score gain of full recalibration (0.0771 vs 0.0768 for A → B; 0.1035 vs 0.1033 for B → A).
4. **Precise recalibration needs more data than expected.** With 500 local patients only 25–31% of recalibrations met a strict stability rule, and 54–65% with 2,000. Estimating the slope to ±0.1 takes about 2,700–4,600 patients.
5. **Surgical ICU patients are a weak spot.** They have lower AUROC and under-predicted risk in both directions.
6. **The result is robust.** The gain over creatinine holds in four sensitivity analyses, and the same calibration pattern appears for stage ≥2 AKI (AUROC 0.885 and 0.884).

<table>
<tr>
<td width="50%"><img src="docs/figures/c17_auroc.png" alt="External AUROC of each model in both directions."><br><sub><b>External AUROC</b> for each model and direction.</sub></td>
<td width="50%"><img src="docs/figures/c19_decision_curve.png" alt="Decision curves for recalibrated gradient boosting and creatinine-only models."><br><sub><b>Decision curves.</b> Net benefit against treat-all and treat-none.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/figures/c21_recal_sample_size.png" alt="Recalibration stability by number of local patients."><br><sub><b>How many local patients?</b> Calibration after recalibration on 50 to 2,000 patients, 200 repetitions each.</sub></td>
<td width="50%"><img src="docs/figures/c23_subgroups.png" alt="Subgroup forest plots by age, sex and ICU type."><br><sub><b>Subgroups.</b> AUROC and calibration by age, sex and ICU type.</sub></td>
</tr>
<tr>
<td colspan="2"><img src="docs/figures/c22_shap.png" alt="SHAP summary of the most important predictors."><br><sub><b>What drives predictions (SHAP).</b> The last creatinine value contributes most. Models trained in the two hospitals rely on largely the same predictors (rank correlation 0.86).</sub></td>
</tr>
</table>

## Part 2: making the alert trustworthy at a new hospital

A good model is not yet a safe alert. Part 2 takes the same gradient boosting model, unchanged, and asks what a hospital would need before switching it on: honest uncertainty, stable recalibration from few local patients, fair performance across groups, and a way to find blind spots. Full write-up, model card and audit table: [`H1_TRUSTWORTHY_ALERT.md`](H1_TRUSTWORTHY_ALERT.md).

| Question | Method | Finding (A → B / B → A) |
|---|---|---|
| **Does a 90% uncertainty guarantee hold for AKI patients?** | Conformal prediction sets, 500 local patients | Plain sets cover only 26% / 31% of AKI patients. Per-class (Mondrian) sets fix it: 91.7% / 90.8% |
| **Can recalibration be stable with few local patients?** | Bayesian logistic recalibration, prior centred on no change | Slope range at n = 50: 0.73–1.16 vs 0.09–2.69 for a plain refit (A → B); 0.89–1.37 vs 0.45–4.61 (B → A) |
| **How often can the alert decide on its own?** | Clear / flag / clinician review from the conformal sets | About half of patients go to clinician review (49% / 53%). Cleared patients have 2.3% / 4.1% AKI |
| **Does internal validation over-promise?** | Bootstrap optimism correction | AUROC 0.842 / 0.840 at the training hospital vs 0.797 / 0.777 at the other |
| **Who gets worse alerts?** | Sensitivity and PPV gaps at 20% risk, 1,000 bootstraps | Patients aged 75+ in both directions: sensitivity −0.108 (−0.176 to −0.040) / −0.059 (−0.107 to −0.008) |
| **Are there hidden blind spots?** | Depth-3 tree on calibration error, found on one half and confirmed on the other | Surgical ICU, creatinine tested, MAP ≤ 76.6 (B → A): observed AKI 28.5% vs predicted 16.1% |
| **Can we count AKI cases without labelling everyone?** | Prediction-powered inference | Valid intervals (93–96% coverage) with 13–15% fewer labelled patients |

<table>
<tr>
<td colspan="2"><img src="docs/figures/h1_fig1_conformal.png" alt="Coverage of AKI patients by conformal prediction sets against the number of local calibration patients."><br><sub><b>Uncertainty that holds for AKI patients.</b> Plain conformal sets miss most AKI patients; per-class (Mondrian) sets meet the 90% target at every sample size tested.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/figures/h1_fig2_bayes.png" alt="Calibration slope after plain and Bayesian recalibration by number of local patients."><br><sub><b>Stable recalibration.</b> A sceptical prior keeps the calibration slope near 1 with 50 to 200 local patients. Grey: plain refit.</sub></td>
<td width="50%"><img src="docs/figures/h1_fig3_fairness.png" alt="Sensitivity gap by age, sex and ICU type for both directions."><br><sub><b>Who the alert misses.</b> Sensitivity gap at 20% risk, group minus everyone else, with 95% CI.</sub></td>
</tr>
</table>

**Try the alert.** [`app/h1_app.py`](app/h1_app.py) is a Streamlit demo: pick a hospital-B patient and see the recalibrated risk, the decision (clear, flag or clinician review) and the SHAP drivers. It uses the bundle in [`models/h1_alert_A_to_B.joblib`](models/h1_alert_A_to_B.joblib) and 300 hospital-B patients never used for fitting.

```bash
streamlit run app/h1_app.py
```

## What a hospital should take from this

- **Expect to recalibrate.** A good AUROC from another hospital does not mean the risk numbers are right for your patients.
- **Start with local incidence.** Aligning the model's average risk with your AKI rate fixes most of the miscalibration.
- **Treat small-sample updates as provisional.** A precise full recalibration needed more than 2,000 local patients; keep monitoring calibration after go-live.
- **Check subgroups.** Surgical ICU patients were consistently the hardest group here, and patients aged 75+ got fewer correct alerts.
- **Let the alert say "not sure".** With a 90% guarantee for AKI patients, about half of patients still need a clinician's judgement.

## Reproduce it

The data are open (no credentialing) but are **not** stored in this repository.

1. Download `training_setA` and `training_setB` from [PhysioNet](https://physionet.org/content/challenge-2019/1.0.0/).
2. Run it one of two ways.

**Google Colab (as used for the analysis).** Open [`notebooks/aki_icu_transport.ipynb`](notebooks/aki_icu_transport.ipynb), zip both folders into `physionet2019.zip`, upload it when Cell 1 asks, and run all cells (about 15–20 minutes). Then run the cells in [`notebooks/supplementary/`](notebooks/supplementary/) in the same session.

**Locally.**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_local.py --data path/to/physionet2019 --quiet
```

**Part 2.** Put the data in `data/raw/physionet2019/`, then run the four scripts in order. The first rebuilds the exact feature table from the notebook's own cells.

```bash
for s in scripts/h1/h1_0*.py; do python "$s"; done
```

### Use the fitted models

[`models/`](models/) holds six fitted models (three model types × two training hospitals) and a [model card](models/model_card.json) listing each model's features, training set and external AUROC.

```python
import joblib
m = joblib.load("models/gradient_boosting_trained_on_A.joblib")
risk = m.predict_proba(X[features])[:, 1]   # features: see model_card.json
```

> [!WARNING]
> These are research artefacts, not clinical tools. Load them with the scikit-learn version named in the model card, and recalibrate on local patients before any use.

## Repository map

| Path | Contents |
|---|---|
| [`notebooks/aki_icu_transport.ipynb`](notebooks/aki_icu_transport.ipynb) | Full analysis, Cells 1–27 |
| [`notebooks/supplementary/`](notebooks/supplementary/) | Cells 28–30: spline logistic regression, stability rules, net benefit by threshold, stage ≥2 AKI |
| [`scripts/run_local.py`](scripts/run_local.py) | Runs the notebook outside Colab |
| [`PROTOCOL.md`](PROTOCOL.md) | Analysis plan written before modelling, and every deviation from it |
| [`AUDIT.md`](AUDIT.md) | Self-audit of the pipeline and sensitivity analyses |
| [`models/`](models/) | Fitted models, Part 2 alert bundle, demo patients and model card |
| [`results/tables/`](results/tables/) | All result tables (CSV) |
| [`results/figures/`](results/figures/) | All figures (PNG) |
| [`H1_TRUSTWORTHY_ALERT.md`](H1_TRUSTWORTHY_ALERT.md) | Part 2 write-up, model card and algorithmic audit |
| [`scripts/h1/`](scripts/h1/) | Part 2 analysis: conformal sets, Bayesian recalibration, deferral, fairness, hidden slices, prediction-powered inference |
| [`app/h1_app.py`](app/h1_app.py) | Streamlit demo of the Part 2 alert |

## Limitations

- AKI is defined by creatinine only. Urine output and dialysis data are not available, and baseline creatinine comes from ICU values.
- 22% of records start after ICU hour 1, so "hour 12" means hour 12 of the record.
- Patients with no creatinine test in hours 13–36 count as "no AKI". Restricting to tested patients does not change the conclusion.
- Two hospital systems from one country, with no dates, so temporal drift cannot be assessed.
- The analysis plan was written before modelling but **not registered**. [`PROTOCOL.md`](PROTOCOL.md) lists every deviation.

## Citation

If you use this code, please cite the paper above (see [`CITATION.cff`](CITATION.cff)) and the data source:

> Reyna MA, Josef CS, Jeter R, et al. Early prediction of sepsis from clinical data: the PhysioNet/Computing in Cardiology Challenge 2019. *Crit Care Med.* 2020;48(2):210–217.

## License

Code: [MIT](LICENSE). Data: see the [PhysioNet project page](https://physionet.org/content/challenge-2019/1.0.0/) for its licence.
