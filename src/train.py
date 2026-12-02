import json
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLS = ["tenure_months", "monthly_charges_inr", "total_charges_inr", "support_tickets_last_6m"]
CATEGORICAL_COLS = ["contract_type", "internet_service", "tech_support", "payment_method"]


def train_pipeline(data_path: str = "data/customer_churn.csv") -> None:
    df = pd.read_csv(data_path)
    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                GradientBoostingClassifier(
                    n_estimators=200, learning_rate=0.08, max_depth=4, random_state=42
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, probs)

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["classifier"].feature_importances_
    top_features = sorted(
        zip(feature_names, importances), key=lambda x: x[1], reverse=True
    )[:8]

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, "models/churn_model.joblib")

    metrics = {
        "roc_auc": round(float(roc_auc), 4),
        "top_features": [{"feature": f, "importance": round(float(imp), 4)} for f, imp in top_features],
        "report": classification_report(y_test, preds, output_dict=True),
    }
    with open("models/metrics.json", "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)

    print(f"Model saved to models/churn_model.joblib | ROC-AUC: {roc_auc:.4f}")
    print("\nTop Churn Drivers:")
    for item in metrics["top_features"]:
        print(f"  - {item['feature']}: {item['importance']:.4f}")


if __name__ == "__main__":
    train_pipeline()