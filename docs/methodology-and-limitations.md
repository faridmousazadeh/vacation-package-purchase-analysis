# Methodology and Limitations

## 1. Dataset Profile and Provenance

The analysis reads `ourdata.csv`, a local project file with 4,888 rows and 36 columns. The target is `ProdTaken_X` (`1` = purchase, `0` = no purchase). The full target distribution is 3,968 non-purchases (81.18%) and 920 purchases (18.82%). `CustomerID` is unique for all 4,888 rows, and the source contains no duplicate full rows.

The project source materials identify the Kaggle Holiday Package Purchase Prediction dataset. The local CSV has not been independently verified as an exact copy of that dataset. Its SHA-256 identifier is `590370797fc64ec7c5762e3d311d14462fe6296fe7e0b571e77656efdad29a13`. Data reuse and redistribution rights have not been independently verified. The portfolio package excludes the raw CSV and all customer-level rows.

## 2. Prediction Point

The prediction point is defined for this analysis as immediately before the first sales pitch. This is an analytical assumption, not a property established by the file: there are no timestamps or data-dictionary documentation confirming when each variable is collected. Retained predictors therefore cannot be proven to be available at that exact decision point.

## 3. Feature Sets and Selection

### Model A — Conservative Pre-Pitch

`CityTier_X`, `NumberOfTrips_X`, `OwnCar_X`, and `PreferredPropertyStar_X`.

### Model B — Expanded Pre-Pitch

All Model A features plus `Age_X` and `MonthlyIncome_X`. Model B is included as an analytical comparison. Age and income may be sensitive attributes or proxies; no operational targeting recommendations are made from them. CityTier and OwnCar can also act as proxies. These concerns were not resolved by the aggregate model evaluation.

### Excluded Variables

- `CustomerID`: an identifier rather than a customer attribute for this prediction task.
- `ProductPitched_*`: pitch-related data is outside the assumed information boundary immediately before the first pitch.
- `DurationOfPitch_X`: duration of an interaction, unavailable before it occurs.
- `NumberOfFollowups_X`: follow-up count that depends on later contact activity.
- `PitchSatisfactionScore_X`: satisfaction with the pitch, observed during or after that pitch.
- `Designation_*`: excluded as requested; four designation indicators exactly equal their corresponding product-pitched indicators, and their pre-pitch timing is unverified.
- `Passport_X`: potentially sensitive or proxy-like and not verified as available before the pitch.
- `TypeofContact_*`: timing relative to the pre-pitch point is unverified.
- `NumberOfPersonVisiting_X` and `NumberOfChildrenVisiting_X`: may be collected during qualification or booking; timing is unverified.

The selection was fixed by the approved feature definitions. No feature selection was performed against the full dataset or test set.

## 4. Train/Test Split

The script creates one stratified 80/20 split with `random_state=687` and reuses the indices for every model and both feature sets:

- Train: 3,910 rows (3,174 non-purchases; 736 purchases).
- Test: 978 rows (794 non-purchases; 184 purchases).
- Customer IDs appearing in both sets: 0.

All customers have a unique ID in this file, so the row-level stratified split also keeps each customer in only one partition. The test set is used only for final evaluation.

## 5. Cross-Validation and Tuning

Each model/feature-set combination is tuned using five-fold `StratifiedKFold` on the training partition, shuffled with seed `687`. The selection score is balanced accuracy. The `GridSearchCV` pipeline refits its selected candidate on all training rows. The test partition does not participate in tuning or feature selection.

The searched parameter grids are:

- Logistic Regression: `C` = 0.1, 1, 10.
- Decision Tree: `max_depth` = 3, 5, or unrestricted; `min_samples_leaf` = 10 or 30.
- Random Forest: `max_features` = `sqrt`; `min_samples_leaf` = 2, 5, or 10; 150 trees.
- RBF SVM: `C` = 0.1, 1, 10; `gamma` = `scale` or 0.1.

Class weights are used for all four estimators. Full selected parameters and training-only cross-validation scores are recorded in the aggregate JSON results.

## 6. Preprocessing

Preprocessing is part of each scikit-learn pipeline, so fitting occurs separately within each cross-validation training fold and is then refitted on the full training partition. The holdout is only transformed using parameters learned from training data.

- `CityTier_X`, `OwnCar_X`, and `PreferredPropertyStar_X` are treated as categorical and one-hot encoded after most-frequent-value imputation.
- Numeric inputs use median imputation with missingness indicators. Logistic Regression and RBF SVM also use numeric scaling; tree models do not.
- Model B includes median imputation for both `Age_X` and `MonthlyIncome_X`. There are 226 missing `Age_X` values (about 4.62% of rows) and no missing `MonthlyIncome_X` values. The imputer is still inside the pipeline; it is never fitted on the full dataset before splitting.
- No target rows are removed for missing predictor values.

## 7. Models and Evaluation

The evaluated classifiers are Logistic Regression, Decision Tree, Random Forest, and RBF SVM. The test set reports Accuracy, positive-class Recall/Sensitivity, Specificity, Precision, F1, Balanced Accuracy, ROC AUC, and a confusion matrix with labels ordered as 0 then 1.

ROC AUC uses predicted positive-class probabilities for Logistic Regression, Decision Tree, and Random Forest. RBF SVM uses the decision-function score. Predicted labels use the estimator's standard prediction rule: a 0.5 positive-class probability cutoff for Logistic Regression, Decision Tree, and Random Forest, and a zero decision-function cutoff for RBF SVM.

The majority-class baseline is calculated from the test labels: always predict class 0. This yields accuracy 0.8118609406952966 (81.19%) and confusion counts TN=794, FP=0, FN=184, TP=0. Since purchases are the minority class, accuracy alone does not describe purchase identification; recall, specificity, precision, F1, balanced accuracy, ROC AUC, and confusion counts provide additional views.

## 8. Data-Quality and Leakage Checks

The selected feature sets do not include `CustomerID`, pitch variables, or the identified designation/product indicators. No direct target leakage was detected in the selected feature sets. Train/test customer overlap is zero, and preprocessing is fitted within training folds. These checks do not prove the absence of all leakage: without timestamps or a data dictionary, retained feature availability at the assumed prediction time remains uncertain.

The full CSV has 226 missing values in `Age_X`, 251 in `DurationOfPitch_X`, and 45 in `NumberOfFollowups_X`. The latter two are excluded features. Four exact column pairs were observed:

- `DesignationExecutive_X` and `ProductPitchedBasic_X`
- `DesignationVP_X` and `ProductPitchedKing_X`
- `DesignationManager_X` and `ProductPitchedDeluxe_X`
- `DesignationAVP_X` and `ProductPitchedSuperDeluxe_X`

Each pair is equal for all rows in the local file. These variables are excluded. The CSV also has zero duplicate full rows and 4,888 unique `CustomerID` values.

## 9. Limitations and Responsible Use

This is an educational and portfolio analysis, not a production targeting system. Model outputs describe associations in one local dataset and one holdout split; they do not establish causality, business ROI, deployment performance, fairness, or future generalization. No fairness evaluation or deployment assessment was performed. Age and income may be sensitive or proxy variables; CityTier and OwnCar may also act as proxies. The project makes no operational targeting recommendation based on these fields.

The pre-pitch prediction point is assumed, not verified. Local dataset lineage to the cited Kaggle source is not independently verified, and reuse rights have not been confirmed. Results are specific to the supplied CSV and the fixed split. Class weights and the stated model-specific classification rules are analysis choices, not operationally optimized thresholds.

## 10. Reproducibility and Artifacts

The validated run used Python 3.14.4, pandas 3.0.3, NumPy 2.4.4, and scikit-learn 1.8.0. The split and cross-validation use seed `687`. The results JSON records the source file hash, environment, aggregate metrics, confusion matrices, selected training-CV parameters, and train-fitted feature summaries. It contains no customer-level records.

The source script expects an authorized copy of `ourdata.csv` alongside itself as `src/ourdata.csv`. That file is intentionally not distributed in this portfolio package. The source file and exact versions of the listed Python packages are needed to reproduce the numerical run.
