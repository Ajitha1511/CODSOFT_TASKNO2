
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection System")
st.write("Machine Learning Based Fraud Detection Dashboard")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("dataset/creditcard.csv")

df = load_data()

# Dashboard metrics
total = len(df)
fraud = int(df["Class"].sum())
legitimate = total - fraud

st.subheader("Transaction Overview")

c1, c2, c3 = st.columns(3)

c1.metric("Total Transactions", f"{total:,}")
c2.metric("Legitimate Transactions", f"{legitimate:,}")
c3.metric("Fraudulent Transactions", f"{fraud:,}")

# Fraud distribution
st.subheader("Fraud Distribution")

fig, ax = plt.subplots()
sns.countplot(data=df, x="Class", ax=ax)
ax.set_xticks([0, 1], ["Legitimate", "Fraud"])
ax.set_xlabel("Transaction Type")
ax.set_ylabel("Number of Transactions")
st.pyplot(fig)
plt.close(fig)

# Model selection
st.subheader("Fraud Prediction")

model_name = st.selectbox(
    "Choose Machine Learning Model",
    ["Logistic Regression", "Decision Tree", "Random Forest"]
)

model_files = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Decision Tree": "models/decision_tree.pkl",
    "Random Forest": "models/random_forest.pkl"
}

model_path = model_files[model_name]

if os.path.exists(model_path):
    model = joblib.load(model_path)

    # Select transaction from dataset
    transaction_index = st.number_input(
        "Select Transaction Row",
        min_value=0,
        max_value=len(df)-1,
        value=0,
        step=1
    )

    if st.button("Predict Transaction"):
        transaction = df.iloc[[int(transaction_index)]]
        X = transaction.drop(columns=["Class"])
        actual = int(transaction["Class"].iloc[0])

        prediction = int(model.predict(X)[0])

        st.write("### Prediction Result")

        if prediction == 1:
            st.error("⚠️ Fraudulent Transaction")
        else:
            st.success("✅ Legitimate Transaction")

        st.write("Actual Class:", "Fraud" if actual == 1 else "Legitimate")

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(X)[0][1]
            st.metric("Predicted Fraud Probability", f"{probability:.2%}")
else:
    st.warning("Model file not found. Please train your models first.")

# Model comparison
st.subheader("Model Performance Comparison")

comparison_path = "results/model_comparison.csv"

if os.path.exists(comparison_path):
    results = pd.read_csv(comparison_path)
    st.dataframe(results, use_container_width=True)
else:
    st.info("Run evaluate_models.py to generate model comparison results.")

st.caption("Internship Project | Credit Card Fraud Detection Using Machine Learning")


