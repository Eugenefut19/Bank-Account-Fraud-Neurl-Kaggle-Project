# Bank Account Fraud Detection: ML Pipeline, Risk Scorecard & Fraud Rulesets

An end-to-end fraud-detection case study on 1,000,000 online bank-account applications (NeurIPS 2022 *Bank Account Fraud* dataset).

**What this notebook covers**

| Section | What happens |
|---|---|
| 1. Data understanding | Fraud rate overall, by month, device OS and session length; feature engineering decisions |
| 2. Modelling | Stratified splits, a shared preprocessing pipeline, 4 learners (baseline → harsher → tree models), cross-validation, XGBoost tuning, and a **risk score sheet** |
| 3. Model comparison ("ML Ops") | PR-AUC / ROC-AUC, approval-vs-fraud-catch map, calibration, threshold stability, age analysis, fraud-rate and feature-drift monitoring |
| 4. Production design | Ghost mode → staged A/B rollout → retraining and promotion |
| 5. Fraud rulesets | Transparent business rules built from raw application attributes, with accept/reject counts and a head-to-head against the model |

**Tech stack:** Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn
