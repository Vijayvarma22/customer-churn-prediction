import os
import numpy as np
import pandas as pd


def create_churn_dataset(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure = rng.integers(1, 72, size=n_samples)
    monthly_charges = np.round(rng.uniform(299, 2499, size=n_samples), 2)
    total_charges = np.round(tenure * monthly_charges * rng.uniform(0.92, 1.05, size=n_samples), 2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n_samples, p=[0.55, 0.25, 0.20])
    internet_service = rng.choice(["Fiber optic", "DSL", "No"], size=n_samples, p=[0.48, 0.34, 0.18])
    tech_support = rng.choice(["Yes", "No"], size=n_samples, p=[0.35, 0.65])
    payment_method = rng.choice(
        ["UPI / Auto-Pay", "Credit Card", "Electronic Check", "Bank Transfer"],
        size=n_samples,
        p=[0.30, 0.25, 0.30, 0.15],
    )
    support_tickets = rng.poisson(lam=1.6, size=n_samples)

    # Realistic churn probability drivers
    logit = (
        -1.2
        - 0.035 * tenure
        + 0.0007 * monthly_charges
        + np.where(contract == "Month-to-month", 1.15, np.where(contract == "One year", 0.25, -0.6))
        + np.where(internet_service == "Fiber optic", 0.45, 0.0)
        + np.where(tech_support == "No", 0.4, -0.25)
        + np.where(payment_method == "Electronic Check", 0.5, -0.15)
        + 0.28 * support_tickets
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = (rng.uniform(0, 1, size=n_samples) < prob).astype(int)

    return pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_charges_inr": monthly_charges,
            "total_charges_inr": total_charges,
            "contract_type": contract,
            "internet_service": internet_service,
            "tech_support": tech_support,
            "payment_method": payment_method,
            "support_tickets_last_6m": support_tickets,
            "churn": churn,
        }
    )


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = create_churn_dataset()
    df.to_csv("data/customer_churn.csv", index=False)
    print(f"Saved data/customer_churn.csv with shape {df.shape} | Churn rate: {df['churn'].mean():.2%}")