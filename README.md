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


## Project context

### The dataset
[Bank Account Fraud (BAF), NeurIPS 2022](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) is a large, privacy-preserving, **synthetic** dataset generated from real-world online bank-account-opening applications. This notebook uses only `Base.csv`:

- **1,000,000 applications** collected over **8 months** (`month` = 0 to 7)
- **~30 features**: applicant details (income, age bracket, employment, housing), contact and identity signals (email/name similarity, phone validity), behavioural and device signals (session length, device OS, keep-alive session), velocity counters (how many applications recently came from the same ZIP / branch / birth date / device), and an internal `credit_risk_score`
- **Target `fraud_bool`**: `1` if the account was opened fraudulently, `0` otherwise
- **Heavily imbalanced**: only **~1.1%** of applications are fraud

### The kind of fraud we are predicting
This is **application (account-opening) fraud**: someone applies for a bank account with a stolen or fabricated identity, or as a mule account, and the bank only learns it was fraudulent later. The model has to make a decision **at application time**, using only what is known when the form is submitted.

### Why it matters
Every application gets an automated **approve / decline** decision, and both mistakes cost money:

- **Approve a fraudster** → direct fraud losses, chargebacks, and mule accounts used to move stolen funds.
- **Decline a good customer (a *false decline*)** → lost lifetime value (this notebook values one lost good customer at **$150**, see `GOOD_CUSTOMER_VALUE`) and a frustrated customer.

So the goal is never "maximise accuracy" (predicting "not fraud" for everyone is 98.9% accurate and useless). The goal is the **trade-off between approval rate and fraud catch rate**, and we track both for every model and policy.

### Key terms used throughout
| Term | Meaning |
|---|---|
| **Approval rate** | % of applications accepted (account opened) |
| **Fraud catch rate** (recall) | % of all fraud that we reject |
| **False decline rate** | % of *good* customers we wrongly reject |
| **PR-AUC** (average precision) | Ranking quality across all thresholds; the right headline metric when fraud is ~1% of data |
| **Policy** | A rule for how many applications to reject, from lenient (reject few) to strict (reject many) |

### How to run
The next cells download `Base.csv` (~560 MB) with `kagglehub`; Kaggle credentials are needed on the first download. If that is a problem, download the zip manually from the dataset page and point `path` at the folder.
