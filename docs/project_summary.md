# Project Summary

## Objective

Predict whether a loan is likely to default using borrower, loan, and credit profile features.

## Approach

The project compares multiple supervised learning models:

- Logistic Regression
- Random Forest
- Gradient Boosting
- Neural-network / MLP classifier

The workflow evaluates classification and ranking quality with ROC-AUC, PR-AUC, accuracy, F1, and confusion-matrix counts.

## Key Result

The saved metrics show Random Forest as the strongest model:

- ROC-AUC: 0.9746
- PR-AUC: 0.9298
- Accuracy @ 0.5: 0.9266
- F1 @ 0.5: 0.8364

Gradient Boosting performed nearly as well, making both tree-based models strong candidates for this dataset.

## Monitoring

The `monitoring/` folder provides a batch drift-monitoring workflow. It can compare a reference data window against a current data window and produce drift reports using PSI and statistical checks.

## Repository Cleanup

This GitHub-ready version excludes the raw 166 MB dataset and large saved model binaries. It preserves the cleaned dataset, model metrics, notebooks, scripts, figures, and executive report.
