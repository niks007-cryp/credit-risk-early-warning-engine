import joblib
import pandas as pd

def risk_band(probability):
    if probability >= 0.65:
        return "HIGH"
    if probability >= 0.35:
        return "MEDIUM"
    return "LOW"

def predict(row, model_path="artifacts/model.joblib"):
    model = joblib.load(model_path)
    x = pd.DataFrame([row])
    probability = float(model.predict_proba(x)[0, 1])
    return {"default_probability": probability, "risk_band": risk_band(probability)}

if __name__ == "__main__":
    sample = {"age": 31, "income": 42000, "loan_amount": 18000, "term_months": 48,
              "utilization": .82, "delinquencies": 2, "employment_years": 1,
              "existing_loans": 3, "employment_type": "contract", "housing": "rent", "purpose": "personal"}
    print(predict(sample))
