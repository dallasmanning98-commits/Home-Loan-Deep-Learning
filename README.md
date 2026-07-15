# Home Loan Default Prediction

This repository contains a deep-learning and machine-learning capstone project for predicting home loan default risk from Lending Club style loan data.

The project compares several supervised models, evaluates borrower default classification performance, and includes a lightweight drift-monitoring workflow for future batches of loan data.

## Highlights

- Cleaned loan dataset and data dictionary
- Exploratory notebooks for default prediction
- Classical ML and neural-network model comparison
- ROC-AUC, PR-AUC, confusion matrix, and F1 evaluation
- Batch drift monitoring utilities for production-style model checks
- Executive report and saved evaluation figures

## Model Results

| Model | ROC-AUC | PR-AUC | Accuracy @ 0.5 | F1 @ 0.5 |
| --- | ---: | ---: | ---: | ---: |
| RandomForest | 0.9746 | 0.9298 | 0.9266 | 0.8364 |
| GradientBoosting | 0.9725 | 0.9251 | 0.9252 | 0.8197 |
| LogisticRegression | 0.9562 | 0.8634 | 0.8993 | 0.7673 |
| NeuralNet_MLPClassifier | 0.9363 | 0.8295 | 0.8787 | 0.7457 |

Random Forest performed best on the saved metrics, with Gradient Boosting close behind. The neural-network baseline was useful, but the tree-based models gave stronger ranking and classification performance on this dataset.

## Project Structure

```text
home-loan-deep-learning/
├── data/
│   ├── Data_Dictionary.csv
│   ├── README.md
│   └── loan_data_cleaned.csv
├── docs/
│   ├── Executive_Report.pdf
│   └── project_summary.md
├── figures/
│   ├── class_balance.png
│   ├── pr_curves.png
│   └── roc_curves.png
├── monitoring/
│   ├── README_MONITORING.md
│   ├── build_reference_profile.py
│   ├── drift_utils.py
│   └── monitor_drift.py
├── notebooks/
│   ├── home_loan_default_prediction_deep_learning.ipynb
│   └── lendingclub_default_prediction.ipynb
├── outputs/
│   ├── model_metrics.csv
│   └── model_metrics.json
├── src/
│   ├── preprocess.py
│   ├── train_keras.py
│   └── train_models.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

Create a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For macOS/Linux:

```bash
source .venv/bin/activate
```

## Run the Neural Network Script

```bash
python src/train_keras.py --csv data/loan_data_cleaned.csv --target loan_status --epochs 20
```

If your target column uses a different name, replace `loan_status` with the correct binary default target column from the dataset.

## Run Notebooks

```bash
jupyter notebook
```

Open the notebooks in the `notebooks/` folder.

## Drift Monitoring

See `monitoring/README_MONITORING.md` for the batch drift workflow. The monitoring scripts calculate feature and score drift using PSI and statistical tests.

## GitHub Notes

The original 166 MB raw loan CSV and large saved model binaries are intentionally excluded from Git. The repository keeps the cleaned dataset, metrics, code, notebooks, figures, and report so the project remains readable and lightweight.
