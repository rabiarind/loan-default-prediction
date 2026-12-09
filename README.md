# Loan Default Prediction Using Machine Learning

## Project Overview

This project develops a machine learning-based system to predict whether a credit card customer is likely to default on their payment. It uses customer demographic information, credit limits, repayment history, bill statements, and previous payment amounts to identify potential default risk.

The project compares multiple machine learning algorithms and applies hyperparameter tuning and prediction threshold optimization to improve default detection.

## Dataset

**Dataset:** Default of Credit Card Clients  
**Source:** UCI Machine Learning Repository  
**Original Records:** 30,000  
**Original Features:** 23 input features and 1 target variable  
**Records After Cleaning:** 29,965

The target variable is `DEFAULT`:

- `0` – No Default
- `1` – Default

### Data Preprocessing

The following preprocessing steps were performed:

- Renamed original dataset columns into meaningful feature names.
- Handled unusual education category values by merging categories 0, 5, and 6 into category 4.
- Merged the unusual marriage category 0 into category 3.
- Removed 35 duplicate records.
- Checked for missing values.
- Separated input features and target variable.
- Applied an 80/20 stratified train-test split.
- Standardized numerical features using StandardScaler.
- Encoded categorical features using OneHotEncoder.

The final dataset contained 29,965 records and 23 input features.

## Exploratory Data Analysis

Exploratory analysis examined:

- Default and non-default class distribution.
- Average credit limits across default groups.
- Customer age groups and default rates.
- Repayment status and default behavior.
- Correlation between numerical features and the target variable.

The dataset showed a class imbalance, with approximately 77.87% non-default cases and 22.13% default cases.

Repayment status variables showed relatively stronger positive correlations with default status than most other features.

## Machine Learning Models

The following models were trained and evaluated:

1. Logistic Regression
2. Random Forest Classifier
3. XGBoost Classifier
4. Tuned XGBoost Classifier

GridSearchCV with 3-fold cross-validation was used to tune XGBoost hyperparameters.

### Best XGBoost Parameters

| Parameter | Value |
|---|---:|
| n_estimators | 300 |
| max_depth | 3 |
| learning_rate | 0.05 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |

Best cross-validation F1 score: **0.4802**

## Model Performance

The following table presents the
