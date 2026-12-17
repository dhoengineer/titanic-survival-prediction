# Titanic Survival Prediction

A machine learning project that predicts whether a Titanic passenger survived, built with scikit-learn.

## Dataset
[Titanic (OpenML)](https://www.openml.org/d/40945), 1,309 passengers. The data is downloaded with `fetch_openml`, so an internet connection is required.

## Features
- Numeric: `age`, `fare`
- Categorical: `sex`, `embarked`, `pclass`

`boat` and `body` are excluded to avoid data leakage.

## Workflow
1. Exploratory data analysis
2. Train/test split (80/20, stratified)
3. Preprocessing with `Pipeline` and `ColumnTransformer`
4. Comparison of Dummy, Logistic Regression, and Random Forest (5-fold CV)
5. Tuning with `GridSearchCV`
6. Evaluation: classification report, confusion matrix, ROC curve, permutation importance

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook titanic_survival_project.ipynb
```
You can also upload the notebook to Google Colab.
