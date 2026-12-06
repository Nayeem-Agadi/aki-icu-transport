# Does an ICU acute kidney injury model travel between hospitals?

Predicting creatinine-defined acute kidney injury (AKI) in ICU hours 13 to 36 from the first 12 hours of data, with two-way external validation across two hospitals in a public dataset.

**Paper:** *Transportability of machine-learning models for acute kidney injury in the intensive care unit: a two-way external validation and local recalibration study.* Nayeem Agadi. Manuscript in preparation, 2026.

## Question

At ICU hour 12, can routine vitals and labs predict who develops AKI (KDIGO creatinine criteria) in hours 13 to 36 better than creatinine alone? Does that hold when a model trained in one hospital is tested, untouched, in the other?

## Data

- **Source:** PhysioNet/Computing in Cardiology Challenge 2019 training sets A and B (Reyna et al., *Crit Care Med* 2020). The two sets come from two US hospital systems. Hourly records, 40 clinical variables.
- **Access:** open, no credentialing. Download `training_setA` and `training_setB` from <https://physionet.org/content/challenge-2019/1.0.0/>. **The data are not in this repository.**
- **Cohort:** adults in the ICU for more than 12 hours with data in hours 1 to 12 and no AKI by hour 12. n = 24,648. Hospital A 12,771 (14.5% AKI), hospital B 11,877 (10.1% AKI).
- **Outcome:** first KDIGO creatinine AKI (rise of at least 0.3 mg/dL within 48 h, or at least 1.5 times the lowest value in 7 days) in hours 13 to 36. Urine output and dialysis data are not available.

## Methods in brief

- Features from hours 1 to 12 only: last, min, max, mean and count per variable, creatinine change, and "was tested" flags.
- Three models:
  - creatinine-only logistic regression (clinical baseline)
  - logistic regression on all features
  - histogram gradient boosting
- Train on A and test on B, then train on B and test on A. The test hospital is never used for fitting or tuning.
- Evaluation:
  - AUROC, with a paired bootstrap for the gain over the creatinine-only model
  - calibration (calibration-in-the-large, slope, Brier), as trained and after logistic recalibration on 500 local patients
  - decision curves
  - SHAP
  - subgroups by age, sex and ICU type
  - a recalibration sample-size curve
  - sensitivity analyses
  - TRIPOD+AI checklist
- 1,000 bootstrap resamples for all final CIs.

## Main results (gradient boosting, external hospital, 95% CI)

| | A → B | B → A |
|---|---|---|
| AUROC | 0.797 (0.783 to 0.810) | 0.777 (0.766 to 0.789) |
| AUROC gain vs creatinine only | +0.031 (0.021 to 0.041) | +0.054 (0.045 to 0.064) |
| Calibration slope, as trained | 0.881 (0.832 to 0.931) | 1.095 (1.039 to 1.156) |
| Calibration-in-the-large, as trained | −0.399 (−0.471 to −0.336) | +0.431 (0.378 to 0.485) |
| Net benefit gain at 10–30% thresholds, per 100 patients | 1.01 (0.76 to 1.26) | 1.78 (1.56 to 2.00) |

- **Discrimination:** gradient boosting beats creatinine alone in both directions. The margin is modest.
- **Calibration:** risk is mis-calibrated in the new hospital as trained: over-predicted A → B and under-predicted B → A.
- **Recalibration:** with up to 2,000 local patients, no sample size gave stable calibration in at least 95% of draws (Cell 21). A hospital adopting the model should expect to recalibrate on more local data than that.
- **Subgroups:** surgical ICU patients have lower AUROC and under-predicted risk in both directions (Cell 23).
- **Robustness:** the result survives four sensitivity analyses (Cell 20; see [AUDIT.md](AUDIT.md)).
- **Supplementary analyses** (Cells 28 to 30, `notebooks/supplementary/`): a spline logistic regression performs close to gradient boosting; looser stability rules with Monte Carlo errors; net benefit by threshold; a stage ≥2 AKI outcome and the deployment (S4) population.

Full tables: `results/tables/`. Figures: `results/figures/`.

## How to run

**Colab (as used for the analysis):** open `notebooks/aki_icu_transport.ipynb` in Google Colab. Zip `training_setA/` and `training_setB/` into `physionet2019.zip`, upload it when Cell 1 asks, then run all cells. The full run takes about 15 to 20 minutes.

**Locally:**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_local.py --data path/to/physionet2019 --quiet
```

## Using the saved models

`models/` holds the six fitted models (three model types × two training hospitals) and `model_card.json`. The card gives each model's features, training set and external AUROC.

```python
import joblib
m = joblib.load("models/gradient_boosting_trained_on_A.joblib")
risk = m.predict_proba(X[features])[:, 1]   # features: see model_card.json
```

Some important conditions:

- Load the models with the scikit-learn version named in the card.
- The files load with plain scikit-learn. No custom code is needed.
- The models are as trained: recalibrate on local patients before use.
- They are research artefacts, not clinical tools.

## Limitations

- Creatinine-only AKI definition. Baseline creatinine comes from ICU values only.
- 22% of records start after ICU hour 1, so "hour 12" is hour 12 of the record.
- Patients with no creatinine test in hours 13 to 36 count as "no AKI". A sensitivity analysis restricted to tested patients does not change the conclusion.
- Two hospitals from one country. The data carry no dates, so collection years and temporal drift cannot be assessed.
- The analysis plan was written before modelling but **not registered**. See [PROTOCOL.md](PROTOCOL.md) for the plan and every deviation from it.

## Repository

| Path | What |
|---|---|
| `notebooks/aki_icu_transport.ipynb` | the full analysis, Cells 1 to 27 |
| `notebooks/supplementary/` | Cells 28 to 30: run after Cell 27 in the same session |
| `scripts/run_local.py` | runs the notebook outside Colab |
| `PROTOCOL.md` | analysis plan and deviations |
| `AUDIT.md` | self-audit of the pipeline and sensitivity analyses |
| `models/` | fitted models and model card |
| `results/` | final tables and figures |

## Citation

If you use this code, please cite the paper above and the data source: Reyna MA, et al. Early prediction of sepsis from clinical data: the PhysioNet/Computing in Cardiology Challenge 2019. *Crit Care Med.* 2020;48(2):210–217.

## Licence

Code: MIT (see `LICENSE`). Data: see the PhysioNet project page for its licence.
