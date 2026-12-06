# Analysis plan and deviations

## Status of this plan

This plan was written on 2 December 2026, before any model was fitted. It was **not registered**. It was kept as an internal document and made public with the code only after the analysis was finished. Readers should weigh it accordingly: it records our intentions, but nothing outside this repository can confirm when it was written.

## The plan as written (verbatim)

> **AKI raw-data analysis plan (CRISP-DM), agreed 2 Dec 2026**
>
> Question: from the first 12 ICU hours, predict creatinine-defined AKI (KDIGO) in hours 13-36, and test whether the model works in another hospital.
>
> | Phase | Cells | What | Why |
> |---|---|---|---|
> | Data understanding | 1-5 | load, dictionary, missingness, plausible values, patient-level view (stay length, age, sex, creatinine over time) | know the data before touching it |
> | Data preparation | 6 | clean: impossible values to blank, drop EtCO2 and SepsisLabel, adults only | errors and leakage out first |
> | | 7 | KDIGO creatinine label: rise >=0.3 mg/dL in 48h or >=1.5x lowest in 7 days; first AKI hour | standard definition (no urine output: limitation) |
> | | 8 | cohort: in ICU >12h, no AKI by hour 12, outcome window 13-36h, flow diagram | landmark design, avoids predicting what is already known |
> | | 9 | features from hours 1-12 only: last/min/max/mean/count per variable, creatinine change | no future information (leakage guard) |
> | Modelling | 10-11 | creatinine-only logistic regression (baseline), logistic regression, gradient boosting; tune inside training hospital only | baseline shows added value; GBM handles missing data |
> | Evaluation | 12-15 | train A test B and B test A: AUROC + bootstrap CI, calibration, decision curves, SHAP, subgroups (age, sex, ICU type), small-sample recalibration | external validation is the paper's contribution |
> | Reporting | 16 | TRIPOD+AI checklist, figures, GitHub repo, paper update | publishable and reproducible |
>
> Rules: decide definitions before seeing results; never use information after hour 12; keep the second hospital untouched until final testing.

The cell numbers in the plan are planning steps. The notebook's cell numbers differ, because EDA and checks were added as separate cells.

## Deviations from the plan

| # | Plan said | What we did | Why | Effect |
|---|---|---|---|---|
| 1 | Cohort: in ICU > 12 h | Also required data in hours 1 to 12 (49 patients removed) | Found in self-audit: these patients had empty features | Results moved by 0.001 or less |
| 2 | Tune inside the training hospital | Gradient-boosting settings were fixed in advance, not tuned | Oversight | Cell 24 tuned afterwards inside each training hospital (5-fold CV, 18 settings). External AUROC: tuned minus fixed = +0.004 (A → B) and +0.005 (B → A). Conclusions unchanged |
| 3 | "Better than creatinine only" judged by AUROC CIs (implicit: non-overlap) | Paired bootstrap of the AUROC difference, plus higher net benefit at 10–30%, in both directions | CI overlap is a weak, non-standard test. The paired difference is the standard test and is stricter for correlated predictions | Rule met. A stricter version (net-benefit gain CI above 0) also met |
| 4 | Feature set decided before seeing results | 6 tests were dropped after looking at recording rates in **both** hospitals, so the test hospital influenced design | Some tests were rarely recorded in one hospital | Cell 20 S3 adds them back: gain +0.035 / +0.054 vs +0.031 / +0.054. Conclusion holds |
| 5 | Small-sample recalibration | Recalibration on one random draw of 500 patients was unstable. We added a sample-size curve (50 to 2,000 patients, 200 draws each) | One draw flipped the sign of calibration-in-the-large | Cell 21: no n ≤ 2,000 gives stable calibration in ≥ 95% of draws |
| 6 | Subgroups | First version flagged subgroups whose calibration-in-the-large differed from 0. Replaced with a paired bootstrap of subgroup minus overall, and a subgroup counts only if flagged in both directions | The first rule flagged almost everything, because overall calibration was itself off | Surgical ICU and "ICU type not recorded" replicate in both directions |
| 7 | Not in plan | Added sensitivity analyses (Cell 20), sample-size precision check (Cell 26), saved models (Cell 27) | Robustness and reporting (TRIPOD+AI items 10, 18f, 22) | See README and AUDIT.md |
