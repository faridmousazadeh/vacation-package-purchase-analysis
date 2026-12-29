# Vacation Package Purchase Prediction — Reproducible ML Analysis

## Quick tour for reviewers

This reproducible ML portfolio project compares four classifiers and two feature sets for vacation package purchases, using a 3,910-customer training set and a 978-customer holdout. Its key value is the evaluation design: train-only preprocessing, stratified cross-validation, explicit feature-timing assumptions and multiple metrics for an imbalanced outcome.

**Illustrative holdout results:** the expanded-feature Random Forest achieved 83.64% accuracy, 0.7871 ROC AUC and 0.4511 positive-class recall. The no-purchase baseline achieved 81.19% accuracy and zero positive recall. The expanded feature set includes age and income; it is an analytical comparison, not a recommendation for operational targeting.

- [Python analysis pipeline](src/Vacation_Package_Portfolio_Rebuild.py)
- [Saved aggregate metrics](results/Vacation_Package_Portfolio_Rebuild_Results.json)
- [Methodology and limitations](docs/methodology-and-limitations.md)

The data itself is excluded and future performance is not guaranteed.

## Overview

This project examines whether customer attributes in the supplied local project dataset are associated with vacation-package purchase behavior. The prediction target is `ProdTaken_X`: `1` means a package was purchased and `0` means no purchase was recorded. The dataset contains 4,888 observations.

For this analysis, the prediction point is defined analytically as immediately before the first sales pitch. This is an assumption: the supplied CSV has no timestamps or data dictionary that establish when each feature became available.

## Dataset & Provenance

- Dataset filename: `ourdata.csv` (4,888 rows × 36 columns).
- Project source materials identify the Kaggle Holiday Package Purchase Prediction dataset. The local CSV cannot be independently verified as an exact copy of the original Kaggle dataset.
- SHA-256: `590370797fc64ec7c5762e3d311d14462fe6296fe7e0b571e77656efdad29a13`.
- Raw customer-level data is intentionally not included in this repository. Reuse or redistribution rights for the source data have not been independently verified.

## Modeling Approach

A single customer-level, stratified 80/20 train/test split was reused across both feature sets and all models, with random seed `687`:

- Training set: 3,910 customers.
- Test set: 978 customers.
- CustomerID overlap between the sets: 0.
- Five-fold stratified cross-validation was used on training data for model selection, scoring candidates by balanced accuracy.
- Imputation, encoding, and scaling were fitted within training folds. The final test set was held out from tuning and feature selection and used only for final evaluation.

## Feature Sets

### Model A — Conservative Pre-Pitch

- `CityTier_X`
- `NumberOfTrips_X`
- `OwnCar_X`
- `PreferredPropertyStar_X`

### Model B — Expanded Pre-Pitch

Model A plus:

- `Age_X`
- `MonthlyIncome_X`

Model B is an analytical comparison. Age and income may be sensitive attributes or proxies and should not be used as a basis for operational targeting recommendations. `Age_X` has 226 missing values; `MonthlyIncome_X` has none. Both fields are passed through median imputation inside the training-only preprocessing pipeline.

## Excluded Features

- `CustomerID`: identifier, not a customer attribute for prediction.
- `ProductPitched_*`: pitch-related information falls outside the assumed pre-first-pitch information boundary.
- `DurationOfPitch_X`, `NumberOfFollowups_X`, `PitchSatisfactionScore_X`: describe the interaction during or after a pitch.
- `Designation_*`: excluded as requested; several indicators exactly duplicate corresponding `ProductPitched_*` indicators, and their timing is not established as pre-pitch.
- `Passport_X`: potentially sensitive or proxy-like, with unverified pre-pitch availability.
- `TypeofContact_*`: contact type may only be known once contact begins; timing is unverified.
- `NumberOfPersonVisiting_X`, `NumberOfChildrenVisiting_X`: may be established during qualification or booking; pre-pitch availability is unverified.

## Models

Four classifiers were evaluated on both feature sets: Logistic Regression, Decision Tree, Random Forest, and RBF SVM.

## Evaluation

The holdout evaluation reports Accuracy, Recall/Sensitivity, Specificity, Precision, F1, Balanced Accuracy, ROC AUC, and Confusion Matrix. ROC AUC uses the positive-class probability for Logistic Regression, Decision Tree, and Random Forest, and the decision-function score for RBF SVM. Classification uses the default 0.5 probability cutoff for the first three models and a zero decision-function cutoff for RBF SVM.

The target is imbalanced: 920 of 4,888 observations (18.82%) are purchases. Accuracy alone can therefore obscure how often purchasers are identified.

## Results

Metric values below are the exact decimal values recorded in the results JSON. Confusion matrices are shown as TN / FP / FN / TP. The tables are presented without model rankings or selection.

### Model A — Conservative Pre-Pitch

| Model | Accuracy | Recall | Specificity | Precision | F1 | Balanced Accuracy | ROC AUC | Confusion (TN/FP/FN/TP) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.5644171779141104 | 0.592391304347826 | 0.5579345088161209 | 0.23695652173913043 | 0.3385093167701863 | 0.5751629065819734 | 0.5640571952688644 | 443 / 351 / 75 / 109 |
| Decision Tree | 0.558282208588957 | 0.5869565217391305 | 0.5516372795969773 | 0.23275862068965517 | 0.3333333333333333 | 0.5692969006680539 | 0.5670209998904829 | 438 / 356 / 76 / 108 |
| Random Forest | 0.6094069529652352 | 0.44565217391304346 | 0.6473551637279596 | 0.2265193370165746 | 0.30036630036630035 | 0.5465036688205016 | 0.5773224455152777 | 514 / 280 / 102 / 82 |
| RBF SVM | 0.5674846625766872 | 0.5815217391304348 | 0.5642317380352645 | 0.23620309050772628 | 0.3359497645211931 | 0.5728767385828497 | 0.5850570857518345 | 448 / 346 / 77 / 107 |

### Model B — Expanded Pre-Pitch

| Model | Accuracy | Recall | Specificity | Precision | F1 | Balanced Accuracy | ROC AUC | Confusion (TN/FP/FN/TP) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.6278118609406953 | 0.5543478260869565 | 0.6448362720403022 | 0.265625 | 0.3591549295774648 | 0.5995920490636294 | 0.627621563903187 | 512 / 282 / 82 / 102 |
| Decision Tree | 0.679959100204499 | 0.5543478260869565 | 0.7090680100755667 | 0.3063063063063063 | 0.3945841392649903 | 0.6317079180812617 | 0.6903645548132735 | 563 / 231 / 82 / 102 |
| Random Forest | 0.83640081799591 | 0.45108695652173914 | 0.9256926952141058 | 0.5845070422535211 | 0.50920245398773 | 0.6883898258679224 | 0.787119428321104 | 735 / 59 / 101 / 83 |
| RBF SVM | 0.6820040899795501 | 0.5978260869565217 | 0.7015113350125944 | 0.3170028818443804 | 0.4143126177024482 | 0.649668710984558 | 0.7047694666520643 | 557 / 237 / 74 / 110 |

The test-set majority-class baseline predicts no purchase for every customer: **0.8118609406952966 accuracy** (81.19%), with TN 794 / FP 0 / FN 184 / TP 0. For example, the Model B Random Forest produced 83.64% accuracy on the holdout set but identified 45.11% of actual purchasers, illustrating the difference between overall accuracy and positive-class recall.

## Leakage & Data Quality

No direct target leakage was detected in the selected feature sets. Preprocessing leakage was avoided by fitting transformations only within training folds. The dataset contains 226 missing `Age_X` values, 251 missing `DurationOfPitch_X` values, and 45 missing `NumberOfFollowups_X` values; missing values in excluded fields were not used by the models.

Four `Designation_*` columns exactly match corresponding `ProductPitched_*` indicators. Those feature families were excluded. Because the data has no timestamps or data dictionary, a decision-time mismatch for the retained fields cannot be ruled out.

## Responsible Use & Limitations

This is an educational portfolio analysis, not a production targeting system. It supports no causal conclusions, ROI claims, deployment claims, or claim of future performance. Age and income may raise fairness and proxy concerns; CityTier and OwnCar may also act as proxies. The assumed prediction timing is not verified by the dataset. Source provenance and reuse rights are not independently verified, and results are specific to this dataset and split. No fairness assessment or deployment evaluation was performed.

## Reproducibility

The analysis script uses Python 3.14.4, pandas 3.0.3, NumPy 2.4.4, and scikit-learn 1.8.0, with random seed `687`. Aggregate results are stored in `results/Vacation_Package_Portfolio_Rebuild_Results.json`; the JSON records the dataset hash and run environment. No customer-level records are stored in this portfolio folder.

To rerun locally, obtain the authorized source CSV and place it beside the script as `src/ourdata.csv`. This repository does not provide the dataset.

## Repository Structure

```text
vacation-package-purchase-analysis/
├── README.md
├── src/
│   └── Vacation_Package_Portfolio_Rebuild.py
├── results/
│   └── Vacation_Package_Portfolio_Rebuild_Results.json
└── docs/
    └── methodology-and-limitations.md
```

## Skills Demonstrated

Python; pandas; scikit-learn; supervised learning; classification; feature engineering and selection; stratified train/test methodology; cross-validation; model evaluation; data leakage prevention; reproducible analysis; responsible machine learning.

## Academic Context

IST 687 — Applied Data Science  
Syracuse University

## Author

Farid Mousazadeh  
M.S. Applied Data Science  
Syracuse University

