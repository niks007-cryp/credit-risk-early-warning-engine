# Credit Risk Early-Warning Engine

A reproducible, API-key-free machine-learning prototype for identifying higher-risk credit applications and turning model probabilities into operational risk bands.

## Problem
Lenders need to identify potentially risky borrowers before losses occur. A probability score by itself is not enough, so this project adds a cost-sensitive decision threshold and an analyst-facing risk output.

## What the system does

- Generates a deterministic synthetic lending portfolio for reproducible development.
- Trains a class-weighted Logistic Regression model.
- Uses numerical scaling and categorical one-hot encoding in a single sklearn pipeline.
- Evaluates ROC-AUC, PR-AUC and Brier score.
- Selects a decision threshold using explicit false-negative vs false-positive costs.
- Produces LOW / MEDIUM / HIGH risk bands for operational review.
- Includes unit tests and GitHub Actions CI.

## Architecture

`portfolio data -> preprocessing -> classification model -> default probability -> cost-sensitive threshold -> risk output`

## Run locally

```bash
python -m venv .venv
pip install -r requirements.txt
PYTHONPATH=src python src/train.py
PYTHONPATH=src python src/predict.py
PYTHONPATH=src pytest -q
```

Training creates `artifacts/model.joblib` and refreshes `artifacts/metrics.json`.

## Verified evaluation

The implementation was run locally with seed `42`, a stratified 75/25 train/holdout split, and 3 automated tests. The holdout contained 750 records.

| Metric | Holdout |
|---|---:|
| ROC-AUC | 0.6547 |
| PR-AUC | 0.4288 |
| Brier score | 0.2289 |
| Risk threshold | 0.285 |
| Recall for defaults | 94.07% |
| Precision for defaults | 33.89% |
| False-positive rate | 84.24% |

The threshold deliberately favors recall because the example cost function assigns a higher cost to missed defaults. That creates many false positives; a real lender would tune the threshold to loss economics, review capacity and policy constraints.

## Why synthetic data?

This repository does not redistribute customer data. The generator creates a realistic lending schema with controlled relationships between utilization, delinquency, leverage, employment stability and default risk. This makes the project reproducible while keeping the code ready for an approved internal dataset.

## Limitations

This is a portfolio-risk prototype, not a regulated credit-decisioning system. Production use would require approved data, calibration, fairness testing, model governance, monitoring and independent validation. The synthetic results must not be interpreted as real-world default-rate estimates.
