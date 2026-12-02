import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")
model = joblib.load("models/churn_model.joblib")


class CustomerProfile(BaseModel):
    tenure_months: int = Field(..., ge=0, le=120)
    monthly_charges_inr: float = Field(..., gt=0)
    total_charges_inr: float = Field(..., ge=0)
    contract_type: str
    internet_service: str
    tech_support: str
    payment_method: str
    support_tickets_last_6m: int = Field(..., ge=0)


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/predict")
def predict_churn(customer: CustomerProfile):
    df = pd.DataFrame([customer.model_dump()])
    prob = float(model.predict_proba(df)[0, 1])
    risk_tier = "High Risk" if prob >= 0.65 else ("Medium Risk" if prob >= 0.35 else "Low Risk")
    return {
        "churn_probability": round(prob, 4),
        "churn_predicted": prob >= 0.5,
        "risk_tier": risk_tier,
    }