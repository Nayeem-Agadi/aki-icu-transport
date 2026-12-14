# H1: a kidney injury alert a hospital could trust

**Data:** PhysioNet 2019, 24,648 ICU patients, two hospitals (A 12,771, B 11,877), AKI in hours 13 to 36 = 12.4%.

**Design:** train at one hospital, test at the other, in both directions. Model: the gradient boosting model from the main analysis, unchanged.

**Repeats:** 200 for the conformal and recalibration analyses, 1,000 for the case counts.

**Code:** [`scripts/h1/`](scripts/h1/). **Results:** `results/tables/h1_*`. **Figures:** `results/figures/h1_*`. **Demo:** [`app/h1_app.py`](app/h1_app.py).

## Headline findings

1. **Plain conformal prediction fails AKI patients.** With 500 local patients it covers only 26% (A→B) and 31% (B→A) of AKI cases against a 90% target, because AKI is rare.
   - The per-class (Mondrian) version fixes this: 91.7% and 90.8%.
2. **Calibrating at the training hospital is nearly enough for coverage.** Per-class sets calibrated only at the training hospital reach 88.3% (A→B) and 91.4% (B→A). Shift hurts the calibration of the risk, much less the ranking.
3. **A sceptical Bayesian prior stops wild recalibration with few local patients.** At 50 local patients, the 95% range of the calibration slope is:
   - A→B: 0.73 to 1.16, against 0.09 to 2.69 for plain logistic recalibration.
   - B→A: 0.89 to 1.37, against 0.45 to 4.61.
   - The cost is a pull toward "no change" at very small n.
   - Neither method gives reliably stable calibration even at 1,000 patients (stable in 44% vs 40% of repeats A→B, 49% vs 47% B→A).
4. **The honest alert can decide on its own for only about half of patients.** With a 90% guarantee for AKI patients and 500 local patients:

   | | A→B | B→A |
   |---|---|---|
   | Sent to clinician review | 49% | 53% |
   | Flagged | 13% (35% get AKI) | 15% (43% get AKI) |
   | Cleared | 38% (2.3% get AKI) | 33% (4.1% get AKI) |
   | AKI cases flagged or sent to review | 91.7% | 90.8% |

5. **Internal validation over-promises.**

   | | A→B | B→A |
   |---|---|---|
   | Optimism-corrected AUROC at the training hospital | 0.842 | 0.840 |
   | Real AUROC at the other hospital | 0.797 | 0.777 |

6. **Patients aged 75+ get fewer correct alerts, in both directions.** At a 20% risk threshold, compared with everyone else:
   - Sensitivity is lower: -0.108 (95% CI -0.176 to -0.040) A→B, and -0.059 (-0.107 to -0.008) B→A.
   - PPV is also lower in both directions.
   - Sex: no gap A→B. A small gap B→A (female -0.046, CI -0.093 to -0.004).
7. **A hidden-subgroup search found a clinically sensible blind spot.**
   - Method: a depth-3 tree on calibration error. Slices were found on one half of the new hospital and confirmed on the other half.
   - Finding (B→A): surgical-ICU patients with creatinine tested and mean arterial pressure 76.6 or below. Observed AKI 28.5%, predicted 16.1%, O-E +0.124 (CI 0.092 to 0.155).
   - This matches Cell 23 of the main analysis (surgical ICU under-predicted).
   - Caveat: 13 slices were tested, so about 0.7 false positives are expected.
8. **Prediction-powered case counts help, but only modestly.**
   - The model's own average is badly biased: 13.3% vs a true 10.0% (A→B), and 10.5% vs 14.5% (B→A). Its 95% interval never covers the truth.
   - Adding a small labelled sample (prediction-powered inference) gives valid intervals: 93 to 96% coverage.
   - These intervals are 6 to 8% narrower than labelled-only, which means about 13 to 15% fewer labelled patients for the same precision.

## Medical algorithmic audit (after Liu et al. 2022)

| Failure mode | Test | Finding | Action |
|---|---|---|---|
| Moving hospitals | Train one, test other, both ways | AUROC 0.84 internal → 0.78 to 0.80 external | Report external only as the main result |
| Miscalibration at new site | Recalibration curve, Bayesian vs plain | Needs local patients; prior helps at small n | Require a local recalibration step and audit |
| Overconfident yes/no | Conformal sets | Plain sets miss AKI patients | Use per-class sets and a clinician-review band |
| Unequal benefit | Sensitivity, PPV by age, sex, ICU | 75+ worse both ways | Flag in model card; monitor by age |
| Unknown blind spots | Hidden-subgroup search, find and confirm | Surgical ICU with low MAP under-predicted | Add to monitoring; candidate for a surgical-specific update |
| Wrong case counts | Prediction-powered inference | Model-only counts biased | Count with a small labelled audit sample |
| Over-promising | Bootstrap optimism | 0.04 to 0.06 drop | State the drop in the model card |

## Model card (short)

- **Use:** research only. At ICU hour 12, estimates the risk of KDIGO-creatinine AKI in hours 13 to 36.
- **Not for:** clinical decisions, patients with AKI by hour 12, non-ICU settings.
- **Inputs:** 42 features from hours 1 to 12, all routine:
  - vitals (mean, minimum, maximum)
  - last lab values
  - creatinine trend
  - which tests were done
  - age, sex, ICU type, time from hospital admission
- **Model:** scikit-learn HistGradientBoosting, trained at hospital A. Logistic recalibration plus per-class conformal thresholds, both from 500 hospital-B patients. File: `models/h1_alert_A_to_B.joblib`.
- **Performance:** external AUROC 0.797 (A→B) and 0.777 (B→A). See findings 3 to 8 above.
- **Known limits:**
  - Only two hospitals, both US, and the data do not say which hospitals they are.
  - Creatinine-only AKI definition (no urine output), with only ICU creatinine as the baseline.
  - Patients with no creatinine test in hours 13 to 36 are counted as no AKI.
  - Weaker for patients aged 75+ and for surgical-ICU patients with low blood pressure.

## TRIPOD+AI update

- **Item 22 (shareable model):** met. Model bundle and demo are in this repository.
- **Item 18f (code repository):** met by this repository.
- **Item 18c (public protocol):** still open.

## Not done, on purpose

- **Clinical-score baseline:** no validated adult ICU AKI score fits these variables. Creatinine-only logistic regression stays the baseline.

## Demo

Run in the project folder:

```
.venv/bin/streamlit run app/h1_app.py
```

- Pick a hospital-B patient. The app shows the recalibrated risk, the decision (clear, flag or clinician review), and the top SHAP drivers.
- Tested: the server starts and the page loads. On the 300 demo patients: 45% cleared, 18% flagged, 37% sent to review.
