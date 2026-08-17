import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

NUMERIC = ["age", "income", "loan_amount", "term_months", "utilization", "delinquencies", "employment_years", "existing_loans"]
CATEGORICAL = ["employment_type", "housing", "purpose"]

def make_data(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 70, n)
    income = rng.lognormal(10.8, .55, n)
    loan_amount = rng.lognormal(8.6, .65, n)
    term = rng.choice([12, 24, 36, 48, 60], n)
    utilization = np.clip(rng.beta(2.4, 2, n), 0, 1)
    delin = rng.poisson(.55, n)
    employment = np.clip(rng.exponential(5, n), 0, 25)
    loans = rng.poisson(1.4, n)
    emp = rng.choice(["salaried", "self_employed", "contract"], n, p=[.62, .25, .13])
    housing = rng.choice(["own", "rent", "mortgage"], n, p=[.38, .43, .19])
    purpose = rng.choice(["personal", "auto", "education", "home_improvement"], n)
    logit = (-2.2 + 1.8 * utilization + .42 * delin + .18 * loans
             + .000015 * loan_amount - .000002 * income - .035 * employment
             + .003 * np.maximum(0, 35 - age) + .22 * (emp == "contract")
             + .18 * (housing == "rent") + .12 * (purpose == "personal"))
    p = 1 / (1 + np.exp(-logit))
    y = rng.binomial(1, p)
    return pd.DataFrame({"age": age, "income": income, "loan_amount": loan_amount,
        "term_months": term, "utilization": utilization, "delinquencies": delin,
        "employment_years": employment, "existing_loans": loans, "employment_type": emp,
        "housing": housing, "purpose": purpose, "default": y})

def make_pipeline():
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
    ])
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=1500, class_weight="balanced"))])
