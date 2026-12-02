import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Intelligence", layout="wide")
model = joblib.load("models/churn_model.joblib")

with open("models/metrics.json", encoding="utf-8") as fp:
    metrics = json.load(fp)

st.title("Customer Churn Prediction & Retention Dashboard")
st.caption(f"Model ROC-AUC Score: **{metrics['roc_auc']}**")

tab1, tab2 = st.tabs(["Single Customer Simulator", "Batch CSV Scoring"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        tenure = st.slider("Tenure (Months)", 1, 72, 12)
        monthly = st.number_input("Monthly Charges (INR)", 200.0, 5000.0, 1299.0)
        total = st.number_input("Total Charges (INR)", 200.0, 300000.0, float(tenure * monthly))
        tickets = st.slider("Support Tickets (Last 6 Months)", 0, 10, 2)
    with col2:
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        support = st.selectbox("Tech Support", ["No", "Yes"])
        payment = st.selectbox(
            "Payment Method", ["Electronic Check", "UPI / Auto-Pay", "Credit Card", "Bank Transfer"]
        )

    if st.button("Analyze Churn Risk", type="primary"):
        row = pd.DataFrame(
            [
                {
                    "tenure_months": tenure,
                    "monthly_charges_inr": monthly,
                    "total_charges_inr": total,
                    "contract_type": contract,
                    "internet_service": internet,
                    "tech_support": support,
                    "payment_method": payment,
                    "support_tickets_last_6m": tickets,
                }
            ]
        )
        prob = float(model.predict_proba(row)[0, 1])
        st.metric("Churn Probability", f"{prob:.1%}")
        if prob >= 0.65:
            st.error("High Churn Risk — Recommend immediate retention offer or annual plan upgrade.")
        elif prob >= 0.35:
            st.warning("Moderate Risk — Proactive check-in recommended.")
        else:
            st.success("Low Risk — Customer profile is stable.")

    st.subheader("Key Churn Drivers")
    st.bar_chart(pd.DataFrame(metrics["top_features"]).set_index("feature"))

with tab2:
    uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        batch_df["churn_probability"] = model.predict_proba(batch_df)[:, 1].round(4)
        batch_df["predicted_churn"] = (batch_df["churn_probability"] >= 0.5).astype(int)
        st.dataframe(batch_df.head(50), use_container_width=True)
        st.download_button(
            "Download Predictions CSV",
            batch_df.to_csv(index=False),
            file_name="churn_predictions.csv",
            mime="text/csv",
        )