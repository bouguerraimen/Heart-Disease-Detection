# Machine Learning Project: Heart Disease Detection

A mini machine learning project that predicts whether a patient has heart disease.

## Stack

- **Environment:** Google Colab
- **Language:** Python
- **Libraries:** pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## Dataset

- **Source:** UCI Heart Disease dataset
- **Size:** 303 rows, 13 features and 1 target column (`target`: 0 = no disease, 1 = disease)

## Description

I loaded the dataset and explored it with pandas to check for potential problems such as correlated features, class imbalance and missing values.

The dataset was already clean, so the only preprocessing step was feature scaling, to put all values on the same scale.

I then trained a Logistic Regression model to predict the presence of heart disease.

## Methodology

1. Data exploration: `head()`, `info()`, `describe()`, `isnull().sum()`, `duplicated()`, `value_counts()` and a correlation heatmap
2. Train/test split: 80% / 20%, with `stratify` to keep class proportions and `random_state=42` for reproducibility
3. Scaling with `StandardScaler` (fitted on the training set only, to avoid data leakage)
4. Training a Logistic Regression model
5. Evaluation on the test set

## Results

- **Accuracy:** 78%


- Add precision, recall and ROC-AUC metrics

> **Disclaimer:** this is an educational project and must not be used for real medical diagnosis.
