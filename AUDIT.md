# Self-audit of the pipeline

We reviewed the pipeline after the first full run (Cells 1 to 19) and before writing up. The review found one data bug, which was fixed, and several design choices. Each design choice was checked with a sensitivity analysis or disclosed. Final numbers are in the README (Cell 24, 1,000 bootstrap resamples).

## Findings

| # | Cell | Finding | Type | Action and result |
|---|---|---|---|---|
| 1 | 9 (cohort) | 49 patients had no records in hours 1 to 12 but were kept, with empty features | Bug | Fixed: new step "Has data in hours 1-12". Cohort is now 24,648. Results moved by 0.001 or less |
| 2 | 9 (outcome) | Patients with no creatinine test in hours 13 to 36 count as "no AKI" (3.5% in A, 10.7% in B) | Design risk | Checked (S1): restricted to tested patients, gain +0.036 / +0.058. Conclusion holds |
| 3 | 16 (features) | 6 tests were dropped after looking at both hospitals' recording rates | Mild leakage | Checked (S3): added back, gain +0.035 / +0.054. Conclusion holds |
| 4 | 9 (cohort) | Excluding the 13,974 patients who left before hour 12 could inflate results | Design risk | Checked (S4): kept as "no AKI", gain +0.040 / +0.059 |
| 5 | 16 (features) | "Was tested" flags add nothing for gradient boosting, because trees already use missingness | Redundant | Kept for logistic regression. S2 confirms identical AUROC |
| 6 | 18 (recalibration) | Recalibration used one random draw of 500 patients. The B → A calibration-in-the-large flipped sign between runs | Weak | Cell 21: sample-size curve with 200 draws per n |
| 7 | 17 (models) | Gradient-boosting settings fixed in advance, not tuned as planned | Deviation | Cell 24: tuning check inside the training hospital. Conclusions unchanged |
| 8 | 18–19 | No CIs on calibration; net-benefit bootstrap used 200 resamples | Reporting | Cell 24: CIs on all metrics, 1,000 resamples |
| 9 | 8 (label) | Baseline creatinine from ICU values only; no urine output or dialysis data | Limitation | Stated |
| 10 | 1–9 | 22% of records start after ICU hour 1, so "hour 12" is hour 12 of the record | Limitation | Stated |
| 11 | 17 | "Better" test changed from CI overlap to a paired bootstrap difference | Change to plan | Disclosed in PROTOCOL.md |

## Sensitivity analyses (Cell 20)

Gain is the gradient-boosting AUROC minus the creatinine-only AUROC in the external hospital.

| Scenario | n | AKI % | Creatinine-only AUROC (A → B / B → A) | Boosting AUROC | Gain (A → B / B → A) |
|---|---|---|---|---|---|
| S0 Main | 24,648 | 12.4 | 0.767 / 0.723 | 0.797 / 0.777 | +0.031 / +0.054 |
| S1 Creatinine tested in hours 13 to 36 | 22,931 | 13.3 | 0.760 / 0.724 | 0.796 / 0.782 | +0.036 / +0.058 |
| S2 No "was tested" flags | 24,648 | 12.4 | same | same | same |
| S3 Dropped tests added back | 24,648 | 12.4 | 0.767 / 0.723 | 0.802 / 0.777 | +0.035 / +0.054 |
| S4 Early leavers kept as no AKI | 38,617 | 7.9 | 0.776 / 0.731 | 0.815 / 0.791 | +0.040 / +0.059 |

## Other checks

- **Tuning (Cell 24):** the best cross-validated setting (15 leaves) beat the fixed setting by 0.0035 (A) and 0.0054 (B) CV AUROC. In the external hospital, tuned minus fixed was +0.004 and +0.005.
- **Sample size (Cell 26):** each test hospital met the precision targets, following Riley et al. 2021. The CI-width targets were AUROC ≤ 0.10, slope ≤ 0.20 and O/E ≤ 0.20, in both directions.
- **SHAP stability (Cell 22):**
  - Feature-importance ranks agree between the A-trained and B-trained models: Spearman rho 0.86, and 8 of the top 10 features are shared.
  - Care-process features rank 36 to 40 of 42.
