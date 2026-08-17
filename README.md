# Credit Risk Early-Warning Engine

A reproducible, API-key-free machine-learning prototype for identifying higher-risk credit applications and turning model probabilities into operational risk bands.

## Problem
Lenders need to identify potentially risky borrowers before losses occur. A probability score by itself is not enough, so this project adds a cost-sensitive decision threshold and analyst-facing risk drivers.

## Solution
- Reproducible synthetic lending portfolio generator
- Class-weighted Logistic Regression baseline
- Numerical scaling + categorical one-hot encoding
- ROC-AUC, PR-AUC and Brier score evaluation
- Cost-sensitive threshold selection
- LOW / MEDIUM / HIGH risk bands
- Model-driver explanations for analyst review
- Saved model and evaluation metadata
- Unit tests

## Run

```bash
python -m venv .venv
pip install -r requirements.txt
PYTHONPATH=src python src/train.py
PYTHONPATH=src python src/predict.py
pytest -q
```

## Architecture

`portfolio data -> preprocessing -> model -> default probability -> cost-sensitive threshold -> risk band + drivers`

## Data
This repository does not redistribute customer data. The generator creates a realistic synthetic portfolio with relationships between utilization, delinquency, leverage, employment stability and default risk. It is intended for engineering/evaluation demonstration, not real credit approval.

## Important limitation
This is a portfolio-risk prototype, not a regulated credit-decisioning system. Production use would require approved internal data, calibration, fairness testing, model governance, monitoring and validation.
